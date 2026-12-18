"""持仓变化监控：把交易所侧的止盈/止损成交变成可见事件（2026-11-22 新增）。

为什么需要
----------
守护进程只盯自己挂出的未成交委托（pending 补偿链路）。仓位已经建立之后，
止盈/止损在交易所侧触发时，程序既不写流水、也不推钉钉 —— 2026-11-22 实测：
两笔止盈（0.58 张 @1706.28 / 0.58 张 @1713.49）全部静默成交，约 +1.08 USDT
的盈亏只能靠事后对账成交明细才被发现；每天 08:00-18:00 容器停机的窗口更是
完全看不到（11-20 09:53 那笔 TP1 就是这么漏掉的）。

做法
----
每轮把当前持仓压成一份快照（key = 品种:方向，value 含张数与入场均价），与上一份
快照比对，产出四类事件：开仓 / 加仓 / 减仓 / 平仓。事件写
trade_records/position_events.jsonl（走 filelock.append_line）并推钉钉。

快照落盘到 logs/position_snapshot.json，重启后第一次比对直接接着停机前那份 ——
停机期间被 TP/SL 打掉的仓位会在开机第一轮补报，这正是定时启停窗口里最需要的
信息。首次运行（磁盘上也没有快照）只建基线不推事件，否则会把既有仓位当成
「刚开仓」误报。

这里只做纯逻辑（快照 / 比对 / 文案），不 import 交易层与通知层：查持仓、写流水、
推钉钉都在 runner 侧做，方便单测。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from pa_agent.config.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

#: 快照文件路径（env 可覆盖，测试与多实例都用得上）。
SNAPSHOT_PATH_ENV = "PA_AGENT_POSITION_SNAPSHOT_PATH"
#: 监控节流（秒）。0 = 关闭监控。
WATCH_INTERVAL_ENV = "PA_AGENT_POSITION_WATCH_S"
#: 事件流水路径（env 可覆盖）。
EVENTS_PATH_ENV = "PA_AGENT_POSITION_EVENTS_PATH"

DEFAULT_INTERVAL_S = 60.0

KIND_OPENED = "opened"
KIND_INCREASED = "increased"
KIND_REDUCED = "reduced"
KIND_CLOSED = "closed"

_KIND_LABELS = {
    KIND_OPENED: "开仓",
    KIND_INCREASED: "加仓",
    KIND_REDUCED: "减仓",
    KIND_CLOSED: "平仓",
}
#: 事件类型 → (标题图标, 标题标签)，一眼看出平仓 / 减仓 / 开仓。
_KIND_TITLES = {
    KIND_OPENED: ("📈", "[PA 开仓]"),
    KIND_INCREASED: ("➕", "[PA 加仓]"),
    KIND_REDUCED: ("🎯", "[PA 减仓]"),
    KIND_CLOSED: ("🏁", "[PA 平仓]"),
}
_SIDE_LABELS = {"long": "多", "short": "空"}
_SIDE_EMOJI = {"long": "🟢", "short": "🔴"}
#: 事件类型 → 简短一句话备注（去掉冗长括号解释）。
_KIND_NOTES = {
    KIND_OPENED: "新开仓位（程序自动下单或人工开仓）",
    KIND_INCREASED: "同向加仓，持仓均价已更新",
    KIND_REDUCED: "部分平仓（可能触发 TP1）",
    KIND_CLOSED: "仓位已清空（TP/SL 触发或手动平仓）",
}

#: 张数比较容差：contracts 由字符串转 float，不同轮询之间会有浮点抖动
#: （例如 1.1700000000000002），直接 != 比较会凭空造出「减仓」事件。
_CONTRACTS_EPS = 1e-9
_CONTRACTS_REL = 1e-6


def _env_float(name: str, default: float, *, allow_zero: bool = False) -> float:
    """读 env 浮点数；非法值回落默认，负数恒判非法。"""
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("环境变量 %s=%r 不是数字，按默认 %s 处理", name, raw, default)
        return default
    if value < 0 or (value == 0 and not allow_zero):
        logger.warning("环境变量 %s=%r 取值非法，按默认 %s 处理", name, raw, default)
        return default
    return value


def watch_interval_s() -> float:
    """监控周期（秒）；0 表示关闭监控。"""
    return _env_float(WATCH_INTERVAL_ENV, DEFAULT_INTERVAL_S, allow_zero=True)


def default_snapshot_path() -> Path:
    """logs/position_snapshot.json（容器内即 /app/logs）。"""
    override = str(os.environ.get(SNAPSHOT_PATH_ENV, "") or "").strip()
    if override:
        return Path(override)
    return PROJECT_ROOT / "logs" / "position_snapshot.json"


def events_path() -> Path:
    """trade_records/position_events.jsonl（容器内即 /app/trade_records）。"""
    override = str(os.environ.get(EVENTS_PATH_ENV, "") or "").strip()
    if override:
        return Path(override)
    return PROJECT_ROOT / "trade_records" / "position_events.jsonl"


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def position_key(symbol: Any, position_side: Any) -> str:
    """快照键：品种:方向（方向统一小写）。"""
    return f"{str(symbol or '').strip()}:{str(position_side or '').strip().lower()}"


def snapshot_from_positions(positions: Iterable[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """把交易所返回的持仓列表压成快照；0 张 / 字段缺失的条目一律丢弃。"""
    snapshot: dict[str, dict[str, Any]] = {}
    for pos in positions or []:
        if not isinstance(pos, Mapping):
            continue
        symbol = str(pos.get("symbol") or "").strip()
        side = str(pos.get("position_side") or "").strip().lower()
        if not symbol or side not in _SIDE_LABELS:
            continue
        contracts = _as_float(pos.get("contracts"))
        if contracts <= 0:
            continue
        snapshot[position_key(symbol, side)] = {
            "symbol": symbol,
            "position_side": side,
            "contracts": contracts,
            "entry_price": _as_float(pos.get("entry_price")),
            "mark_price": _as_float(pos.get("mark_price")),
            "unrealized_pnl": _as_float(pos.get("unrealized_pnl")),
        }
    return snapshot


def write_snapshot(snapshot: Mapping[str, Any], path: Path | None = None) -> None:
    """原子写快照；任何失败只 warning，绝不影响主循环。"""
    target = path or default_snapshot_path()
    payload = {
        "ts": _now(),
        "pid": os.getpid(),
        "positions": dict(snapshot or {}),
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
        logger.warning("持仓快照写入失败（忽略）：%s", exc)
        try:
            tmp.unlink()
        except OSError:
            pass


def read_snapshot(path: Path | None = None) -> dict[str, dict[str, Any]] | None:
    """读快照；不存在 / 坏 JSON / 结构不对都返回 None（当作「没有基线」）。"""
    target = path or default_snapshot_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    positions = raw.get("positions")
    if not isinstance(positions, dict):
        return None
    clean: dict[str, dict[str, Any]] = {}
    for key, value in positions.items():
        if isinstance(value, Mapping):
            clean[str(key)] = dict(value)
    return clean


def _now() -> float:
    import time

    return time.time()


def _same_contracts(before: float, after: float) -> bool:
    return abs(after - before) <= max(_CONTRACTS_EPS, abs(after) * _CONTRACTS_REL)


def diff_snapshots(
    previous: Mapping[str, Mapping[str, Any]] | None,
    current: Mapping[str, Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """比对两份快照，返回事件列表（无变化返回空列表）。

    事件字段：kind / key / symbol / position_side / previous_contracts /
    current_contracts / delta_contracts / entry_price。张数无实质变化（浮点抖动）
    的条目直接跳过。
    """
    events: list[dict[str, Any]] = []
    prev = previous or {}
    cur = current or {}
    for key in sorted(set(prev) | set(cur)):
        before = prev.get(key) or {}
        after = cur.get(key) or {}
        before_qty = _as_float(before.get("contracts"))
        after_qty = _as_float(after.get("contracts"))
        if _same_contracts(before_qty, after_qty):
            continue
        if before_qty <= 0:
            kind = KIND_OPENED
        elif after_qty <= 0:
            kind = KIND_CLOSED
        elif after_qty > before_qty:
            kind = KIND_INCREASED
        else:
            kind = KIND_REDUCED
        # 平仓时 after 是空的，只能从 before 取品种/方向/入场价。
        source = after or before
        events.append(
            {
                "kind": kind,
                "key": str(key),
                "symbol": str(source.get("symbol") or "").strip(),
                "position_side": str(source.get("position_side") or "").strip().lower(),
                "previous_contracts": before_qty,
                "current_contracts": after_qty,
                "delta_contracts": after_qty - before_qty,
                "entry_price": _as_float(source.get("entry_price")),
            }
        )
    return events


def _fmt_qty(value: float) -> str:
    return f"{value:g}"


def _fmt_price(value: float) -> str:
    return f"{value:g}" if value > 0 else "—"


def format_event(event: Mapping[str, Any], *, ts_text: str | None = None) -> tuple[str, str]:
    """把一条事件变成钉钉 markdown 的（标题, 正文）."""
    kind = str(event.get("kind") or "")
    icon, tag = _KIND_TITLES.get(kind, ("🔔", f"[PA {_KIND_LABELS.get(kind, kind)}]"))
    symbol = str(event.get("symbol") or "—")
    side_raw = str(event.get("position_side") or "").lower()
    side = _SIDE_LABELS.get(side_raw, side_raw or "—")
    side_emoji = _SIDE_EMOJI.get(side_raw, "")
    before = _as_float(event.get("previous_contracts"))
    after = _as_float(event.get("current_contracts"))
    delta = _as_float(event.get("delta_contracts"))
    title = f"{icon} {tag} {symbol} {side_emoji}{side}"

    entry_line = f"- **入场均价**：{_fmt_price(_as_float(event.get('entry_price')))}"
    mark = _as_float(event.get("mark_price"))
    if mark > 0:
        entry_line += f"　**参考价**：{_fmt_price(mark)}"

    lines = [
        f"- **张数**：{_fmt_qty(before)} → **{_fmt_qty(after)}**（{delta:+g} 张）",
        entry_line,
        f"- **备注**：{_KIND_NOTES.get(kind, '持仓发生变化')}",
    ]
    if ts_text:
        lines.append(f"> 时间：{ts_text}")
    return title, "\n".join(lines)


def event_record(event: Mapping[str, Any], *, ts_text: str) -> dict[str, Any]:
    """写流水用的记录（在事件上补 ts / source）。"""
    record = dict(event or {})
    record["ts"] = ts_text
    record["source"] = "position-watch"
    return record

