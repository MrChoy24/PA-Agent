"""仓位保护巡检：有持仓却没有任何止损条件单时告警（2026-11-27）。

为什么需要
----------
补偿链路（_resume_one_pending）只盯「自己挂出但还没确认成交」的委托，失败
重试有上限：连续 6 次补挂不上就落 gave-up 并只推一次钉钉，之后**再也不会
回头复查**。2026-11-26 在一台客户机上实测到完整链路：限价单成交后止损一直挂
不上，重试耗尽 → 日志写「已放弃自动重试」→ 容器重启后补偿链彻底不再看这个
仓位，仓位一直裸着，直到有人手工翻日志。持仓变化监控只看张数变化，不看保护单
是否还在，同样发现不了。

做法
----
每轮（默认 300 秒节流）读一次账户持仓，再按品种查在挂条件单：

* 有持仓、且该品种没有任何带止损触发价的条件单 → 产出一条 finding；
* 条件单查询失败（None）→ 该品种本轮跳过，**不误报**（查询抖动不能当无保护）；
* 告警按「品种:方向」去重，同一仓位默认 1 小时只推一次，避免每轮刷屏。

这里只做判定 / 文案 / 去重纯逻辑：查持仓、查条件单、推钉钉都在 runner 侧，
方便单测（与 position_watch 同一套路）。
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from pa_agent.config.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

#: 巡检节流（秒）。0 = 关闭巡检。
AUDIT_INTERVAL_ENV = "PA_AGENT_PROTECTION_AUDIT_S"
#: 去重状态文件路径（env 可覆盖，测试与多实例都用得上）。
STATE_PATH_ENV = "PA_AGENT_PROTECTION_AUDIT_PATH"

DEFAULT_INTERVAL_S = 300.0
#: 同一仓位重复告警的最短间隔（秒）。
ALERT_COOLDOWN_S = 3600.0

_SIDE_LABELS = {"long": "多", "short": "空"}


def _env_float(name: str, default: float, *, allow_zero: bool = False) -> float:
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


def audit_interval_s() -> float:
    """巡检周期（秒）；0 表示关闭。"""
    return _env_float(AUDIT_INTERVAL_ENV, DEFAULT_INTERVAL_S, allow_zero=True)


def default_state_path() -> Path:
    """logs/protection_audit.json（容器内即 /app/logs）。"""
    override = str(os.environ.get(STATE_PATH_ENV, "") or "").strip()
    if override:
        return Path(override)
    return PROJECT_ROOT / "logs" / "protection_audit.json"


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _row_text(row: Mapping[str, Any], *names: str) -> str:
    for name in names:
        text = str(row.get(name) or "").strip()
        if text:
            return text
    return ""


def has_stop_order(rows: Iterable[Mapping[str, Any]] | None) -> bool:
    """在挂条件单里是否至少有一条带止损触发价。

    OKX 的条件单用 slTriggerPx（止盈是 tpTriggerPx）；Binance 的
    /fapi/v1/openAlgoOrders 用 triggerPrice + type 里带 STOP。
    只认「带价位」的那一种 —— 一条只有止盈的腿不能算保护：价格反向走时
    止盈永远不会触发。
    """
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        if _as_float(row.get("slTriggerPx")) > 0:
            return True
        kind = _row_text(row, "ordType", "type").lower()
        trigger = _as_float(row.get("triggerPrice")) or _as_float(row.get("stopPrice"))
        if trigger > 0 and ("stop" in kind or kind in ("sl", "stop_loss", "stop_market")):
            return True
    return False


def has_take_profit_order(rows: Iterable[Mapping[str, Any]] | None) -> bool:
    """在挂条件单里是否至少有一条带止盈触发价（只用于补充文案）。"""
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        if _as_float(row.get("tpTriggerPx")) > 0:
            return True
        kind = _row_text(row, "ordType", "type").lower()
        trigger = _as_float(row.get("triggerPrice")) or _as_float(row.get("price"))
        if trigger > 0 and "take" in kind:
            return True
    return False


def unprotected_positions(
    positions: Iterable[Mapping[str, Any]] | None,
    algo_by_symbol: Mapping[str, Iterable[Mapping[str, Any]] | None] | None,
) -> list[dict[str, Any]]:
    """挑出「有持仓但零止损单」的仓位。

    algo_by_symbol 的值是**该品种在挂条件单列表**：None 表示查询失败，
    该品种直接跳过（宁可漏报一次，也不能因为一次网络抖动就误报裸仓）。
    """
    finding: list[dict[str, Any]] = []
    queries = algo_by_symbol or {}
    for pos in positions or []:
        if not isinstance(pos, Mapping):
            continue
        symbol = str(pos.get("symbol") or "").strip()
        side = str(pos.get("position_side") or "").strip().lower()
        contracts = _as_float(pos.get("contracts"))
        if not symbol or side not in _SIDE_LABELS or contracts <= 0:
            continue
        if symbol not in queries:
            # 没查过这个品种（调用方漏了）：同样按「不知道」处理，不报警。
            continue
        rows = queries.get(symbol)
        if rows is None:
            continue
        if has_stop_order(rows):
            continue
        finding.append(
            {
                "symbol": symbol,
                "position_side": side,
                "contracts": contracts,
                "entry_price": _as_float(pos.get("entry_price")),
                "mark_price": _as_float(pos.get("mark_price")),
                "unrealized_pnl": _as_float(pos.get("unrealized_pnl")),
                "has_take_profit": has_take_profit_order(rows),
            }
        )
    return finding


def finding_key(item: Mapping[str, Any]) -> str:
    """去重键：品种:方向（与持仓快照同一个形状）。"""
    symbol = str(item.get("symbol") or "").strip()
    side = str(item.get("position_side") or "").strip().lower()
    return symbol + ":" + side


def load_state(path: Path | None = None) -> dict[str, float]:
    """读去重状态；不存在 / 坏 JSON 都返回空表（当作没告警过）。"""
    target = path or default_state_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    found = raw.get("alerts") if isinstance(raw, Mapping) else None
    if not isinstance(found, Mapping):
        return {}
    state: dict[str, float] = {}
    for key, value in found.items():
        try:
            state[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return state


def save_state(state: Mapping[str, float], path: Path | None = None) -> None:
    """原子写去重状态；任何失败只 warning，绝不影响主循环。"""
    target = path or default_state_path()
    payload = {"alerts": {str(k): float(v) for k, v in (state or {}).items()}}
    tmp = target.with_name(target.name + "." + str(os.getpid()) + "." + uuid4().hex[:8] + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        logger.warning("保护巡检状态写入失败（忽略）：%s", exc)
        try:
            tmp.unlink()
        except OSError:
            pass


def should_alert(
    item: Mapping[str, Any],
    state: Mapping[str, float],
    *,
    now: float | None = None,
    cooldown_s: float = ALERT_COOLDOWN_S,
) -> bool:
    """该仓位是否该推告警：没推过，或离上次已超过 cooldown_s。"""
    moment = time.time() if now is None else float(now)
    last = (state or {}).get(finding_key(item))
    # 没有记录 / 记录值非法（0 或负数）都当「从没告警过」——不能拿 0 当时间戳，
    # 否则 epoch 到现在的差值在测试或伪造 now 下会误判成「还在冷却」。
    if last is None:
        return True
    last_value = float(last or 0.0)
    if last_value <= 0.0:
        return True
    return moment - last_value >= max(0.0, float(cooldown_s))


def format_alert(items: Iterable[Mapping[str, Any]], *, ts_text: str = "") -> tuple[str, str]:
    """告警文案（钉钉 markdown）。返回 (title, body)。"""
    rows = [it for it in items or [] if isinstance(it, Mapping)]
    symbols = "、".join(str(it.get("symbol") or "") for it in rows) or "未知品种"
    title = "⚠️ 仓位保护巡检：" + str(len(rows)) + " 个持仓没有止损"
    lines = [
        "#### ⚠️ 有持仓但没有任何止损条件单（" + symbols + "）",
        "- **检查时间**：" + (ts_text or time.strftime("%Y-%m-%d %H:%M:%S")),
        "- **风险**：价格反向波动时不会自动止损，亏损没有上限保护。",
    ]
    for it in rows:
        side = _SIDE_LABELS.get(
            str(it.get("position_side") or ""), str(it.get("position_side") or "")
        )
        lines.append(
            "- **" + str(it.get("symbol")) + "** " + side + " " + str(it.get("contracts")) + " 张"
            "（均价 " + str(it.get("entry_price")) + "，标记 " + str(it.get("mark_price"))
            + "，浮盈 " + str(it.get("unrealized_pnl")) + "）"
            + ("：只挂着止盈，没有止损" if it.get("has_take_profit") else "：止盈止损都没有")
        )
    lines.append("- **处置**：立即人工补挂止损，或撤单/平仓；程序不会自动替这笔仓位补挂。")
    return title, "\n".join(lines)
