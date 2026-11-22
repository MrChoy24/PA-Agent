"""守护进程心跳文件：用于容器健康检查，不依赖任何外网请求。

背景（2026-11-20）：原来的 ``--health-check`` 会真的拉一次行情，于是把
「本机网络/代理抖动」也算成「守护进程不健康」——代理握手超时一次，容器就
翻成 unhealthy，Docker 的自动重启策略与运维告警全被噪声淹没。

改成心跳之后，健康检查只回答一个问题：**这个进程还在活着、还在跑 tick 吗**。
外网是否通畅由业务日志（行情重试、LLM 失败）体现，不该由 HEALTHCHECK 判死。

文件内容是一个小 JSON::

    {"pid": 123, "ts": 1795200000.0, "phase": "idle", "rounds": 42, "analyses": 7}

写入用「临时文件 → fsync → os.replace」，临时名带 pid + uuid —— 守护进程与
健康检查进程可能同时碰这个文件，固定 ``.tmp`` 名会互相踩掉。读侧容忍坏文件：
解析失败只报「心跳文件损坏」，不能让健康检查自己抛异常。
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from pa_agent.config.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

#: 心跳文件路径（可被 env 覆盖，测试与多实例都用得上）。
HEARTBEAT_PATH_ENV = "PA_AGENT_HEARTBEAT_PATH"
#: 心跳最大允许年龄（秒）。默认 180 秒 = 6 个写入周期，容忍宿主机卡顿。
HEARTBEAT_MAX_AGE_ENV = "PA_AGENT_HEARTBEAT_MAX_AGE_S"
#: 写入周期（秒）。容器 HEALTHCHECK 的 interval 应大于它。
HEARTBEAT_INTERVAL_ENV = "PA_AGENT_HEARTBEAT_INTERVAL_S"

DEFAULT_MAX_AGE_S = 180.0
DEFAULT_INTERVAL_S = 30.0


def _env_float(name: str, default: float) -> float:
    """读正浮点 env；非法/非正数回落默认值并留一条 warning。"""
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("环境变量 %s=%r 不是数字，按默认 %s 处理", name, raw, default)
        return default
    if value <= 0:
        logger.warning("环境变量 %s=%r 必须为正数，按默认 %s 处理", name, raw, default)
        return default
    return value


def heartbeat_interval_s() -> float:
    """心跳写入周期（秒）。"""
    return _env_float(HEARTBEAT_INTERVAL_ENV, DEFAULT_INTERVAL_S)


def heartbeat_max_age_s() -> float:
    """心跳被判过期的阈值（秒）。"""
    return _env_float(HEARTBEAT_MAX_AGE_ENV, DEFAULT_MAX_AGE_S)


def default_heartbeat_path() -> Path:
    """``logs/daemon.heartbeat.json``（容器内即 /app/logs）。"""
    override = str(os.environ.get(HEARTBEAT_PATH_ENV, "") or "").strip()
    if override:
        return Path(override)
    return PROJECT_ROOT / "logs" / "daemon.heartbeat.json"


def write_heartbeat(
    path: Path | None = None,
    *,
    phase: str = "idle",
    rounds: int = 0,
    analyses: int = 0,
) -> None:
    """原子写一次心跳；任何失败只 warning，绝不影响主循环。"""
    target = path or default_heartbeat_path()
    payload = {
        "pid": os.getpid(),
        "ts": time.time(),
        "phase": str(phase or "idle"),
        "rounds": int(rounds),
        "analyses": int(analyses),
    }
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        logger.warning("心跳文件写入失败（忽略）：%s", exc)
        try:
            tmp.unlink()
        except OSError:
            pass


def read_heartbeat(path: Path | None = None) -> dict[str, Any] | None:
    """读心跳；不存在 / 坏 JSON / 非 dict 都返回 None。"""
    target = path or default_heartbeat_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def check_heartbeat(
    path: Path | None = None,
    *,
    max_age_s: float | None = None,
    now: float | None = None,
) -> tuple[bool, list[str]]:
    """纯本地健康判断：心跳新鲜 + 记录的进程还在。"""
    target = path or default_heartbeat_path()
    limit = float(max_age_s) if max_age_s is not None else heartbeat_max_age_s()
    current = float(now) if now is not None else time.time()
    problems: list[str] = []

    if not target.exists():
        return False, [
            f"心跳文件不存在（{target}）：守护进程可能还没启动或已退出"
        ]

    data = read_heartbeat(target)
    if data is None:
        return False, [f"心跳文件损坏，无法解析（{target}）"]

    try:
        ts = float(data.get("ts") or 0.0)
        pid = int(data.get("pid") or 0)
    except (TypeError, ValueError):
        return False, [f"心跳文件字段非法（{target}）"]

    age = current - ts
    if ts <= 0 or age > limit:
        problems.append(
            f"心跳已过期 {max(0.0, age):.0f} 秒（阈值 {limit:.0f} 秒，pid={pid}）："
            "守护进程可能卡死或已被 kill"
        )
    # 复用 instance_lock 的跨平台实现：Windows 上 os.kill(pid, 0) 会真的
    # TerminateProcess，绝不能在这里直接用。
    from pa_agent.util.instance_lock import _pid_alive

    if pid <= 0 or not _pid_alive(pid):
        problems.append(f"心跳记录的进程 pid={pid} 已不存在：守护进程已退出")

    return (not problems), problems
