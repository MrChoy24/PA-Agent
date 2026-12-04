"""TP1 成交后把剩余腿的止损移到保本价（2026-11-28 新增）。

为什么需要
----------
仓位建立时挂的是「止损一条（closeFraction=1 全平）+ TP1 / TP2 两条分批止盈」。
TP1 成交后持仓只剩一半，但止损仍停在最初的风险价 —— 价格从 TP1 回落时，
已经落袋的那一半利润会被剩下这半仓吐回去。2026-11-27 的 XAU 就是典型：
TP1 卖掉 25/41 张（+0.23%），剩 16 张回落到 -0.14% 打止损，整笔毛利 +0.024
被 0.103 的手续费吃光，净亏 0.079。

做法
----
挂保护单时把这一仓的「原始总数量、入场均价、止损触发价」记进状态文件；
之后每轮比对交易所的真实持仓：

* 持仓数量 < 记录的总数量（说明至少一段止盈已经成交，止损被触发时持仓会直接归零，
  不会留下「数量变小」的中间态），且
* 场上那条同方向止损仍停在比入场价更松的一侧，且
* 现价已经离开入场价至少 min_profit_pct（默认 0.05%），

就把止损改成入场价（按 tick 对齐）。改动走 place_protections 的
「价位不一致 → 撤旧重建」路径，因此天然幂等：价位已经是保本价时直接跳过。

这里只做纯逻辑与状态读写，不 import 交易层：查持仓、撤单重挂都在
AutoTrader 里做，方便单测。

边界
----
* 「保本」= 入场均价，不含手续费。真实保本点还要再高（多）约 0.07%，
  这是刻意的：把止损抬到含费价位会让触发距离过近，横盘时反而容易被扫。
* 现价没有离开入场价时不动。把止损放在现价错误的一侧，OKX 会直接拒单，
  而且那一刻移过去等于立刻认亏。
* 状态文件是单进程假设（守护进程按品种串行 tick）。多进程同时写会互相
  覆盖，真要那样必须先加文件锁。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from pa_agent.config.paths import PROJECT_ROOT
from pa_agent.trading.common import POSITION_LONG, normalize_position_side, to_float

logger = logging.getLogger(__name__)

#: 状态文件路径（env 可覆盖，测试与多实例都用得上）。
STATE_PATH_ENV = "PA_AGENT_BREAKEVEN_STATE_PATH"
#: 检查周期（秒）。0 = 关闭。
INTERVAL_ENV = "PA_AGENT_BREAKEVEN_S"
#: 现价必须离开入场价多少百分比才允许把止损抬到保本（默认 0.05%）。
MIN_PROFIT_PCT_ENV = "PA_AGENT_BREAKEVEN_MIN_PROFIT_PCT"

DEFAULT_INTERVAL_S = 60.0
DEFAULT_MIN_PROFIT_PCT = 0.05

ACTION_MOVE = "move"
ACTION_HOLD = "hold"

#: 数量比较容差：size 由张数 × ctVal 反算，不同轮询间会带 1e-17 尾巴。
_SIZE_EPS = 1e-9
_SIZE_REL = 1e-6

_SYMBOL_SUFFIXES = ("-SWAP", "-PERP", "-FUTURES")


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


def breakeven_interval_s() -> float:
    """检查周期（秒）；0 表示关闭。"""
    return _env_float(INTERVAL_ENV, DEFAULT_INTERVAL_S, allow_zero=True)


def min_profit_pct() -> float:
    """现价必须离开入场价的最小百分比。"""
    return _env_float(MIN_PROFIT_PCT_ENV, DEFAULT_MIN_PROFIT_PCT, allow_zero=True)


def default_state_path() -> Path:
    raw = str(os.environ.get(STATE_PATH_ENV, "") or "").strip()
    if raw:
        return Path(raw)
    return Path(PROJECT_ROOT) / "logs" / "breakeven_state.json"


def canonical_symbol(symbol: Any) -> str:
    """ETH-USDT-SWAP / eth/usdt / ETHUSDT 统一成 ETHUSDT。"""
    text = str(symbol or "").strip().upper()
    for suffix in _SYMBOL_SUFFIXES:
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    return text.replace("-", "").replace("/", "").replace("_", "")


def state_key(symbol: Any, position_side: Any) -> str:
    side = normalize_position_side(position_side)
    return f"{canonical_symbol(symbol)}:{side.upper()}"


def load_state(path: str | Path | None = None) -> dict[str, dict]:
    """读状态文件；不存在或损坏返回空字典（绝不抛异常）。"""
    target = Path(path) if path else default_state_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        logger.warning("保本止损状态文件损坏（%s），按空状态处理", exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def save_state(state: Mapping[str, Any], path: str | Path | None = None) -> bool:
    """原子写状态文件（临时名带 pid + uuid）；失败只 warning，返回 False。"""
    target = Path(path) if path else default_state_path()
    tmp = target.with_name(
        f"{target.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(
            json.dumps(dict(state), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return True
    except OSError as exc:
        logger.warning("写保本止损状态失败（%s）: %s", target, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def upsert_baseline(
    state: dict[str, dict],
    *,
    symbol: Any,
    position_side: Any,
    entry_price: Any,
    total_qty: Any,
    stop_price: Any,
    tp1_qty: Any = 0.0,
    now: float | None = None,
) -> str:
    """记录（或刷新）这一仓的原始基线；返回状态键。"""
    side = normalize_position_side(position_side)
    key = state_key(symbol, side)
    record = state.get(key)
    if not isinstance(record, dict):
        record = {}
    record.update(
        {
            "symbol": canonical_symbol(symbol),
            "position_side": side,
            "entry_price": to_float(entry_price, 0.0),
            "total_qty": to_float(total_qty, 0.0),
            "stop_price": to_float(stop_price, 0.0),
            "tp1_qty": to_float(tp1_qty, 0.0),
            "updated_at": float(now if now is not None else 0.0),
        }
    )
    state[key] = record
    return key


def drop_position(state: dict[str, dict], symbol: Any, position_side: Any) -> bool:
    """仓位已平：删掉这条基线，返回是否有改动。"""
    key = state_key(symbol, position_side)
    if key in state:
        del state[key]
        return True
    return False


def align_price(price: Any, tick: Any) -> float:
    """把触发价对齐到最近一档 tick；tick 缺失时原样返回（保留 8 位小数）。"""
    px = to_float(price, 0.0)
    step = to_float(tick, 0.0)
    if px <= 0:
        return 0.0
    if step <= 0:
        return round(px, 8)
    try:
        steps = round(px / step)
        return round(steps * step, 8)
    except (TypeError, ValueError, ZeroDivisionError):
        return round(px, 8)


def breakeven_price(
    record: Mapping[str, Any],
    *,
    entry_price: Any = 0.0,
    tick: Any = 0.0,
) -> float:
    """保本价：优先用交易所回填的持仓均价，其次用基线里记的入场价。"""
    entry = to_float(entry_price, 0.0) or to_float(record.get("entry_price"), 0.0)
    return align_price(entry, tick)


def decide(
    record: Mapping[str, Any] | None,
    *,
    size: Any,
    entry_price: Any = 0.0,
    stop_rows: Iterable[Mapping[str, Any]] | None = None,
    last_price: Any = 0.0,
    tick: Any = 0.0,
    profit_pct: float | None = None,
) -> dict[str, Any]:
    """判断这一轮要不要把止损移到保本价。

    返回 {"action": "move"|"hold", "target_price": float, "reason": str}。
    reason 是给人看的中文短句，写日志用。
    """

    def _hold(reason: str) -> dict[str, Any]:
        return {"action": ACTION_HOLD, "target_price": 0.0, "reason": reason}

    rec: Mapping[str, Any] = record if isinstance(record, Mapping) else {}
    qty = to_float(size, 0.0)
    if qty <= 0:
        return _hold("没有持仓")
    base_total = to_float(rec.get("total_qty"), 0.0)
    if base_total <= 0:
        return _hold("没有基线记录")
    tol = max(_SIZE_EPS, base_total * _SIZE_REL)
    if qty >= base_total - tol:
        return _hold("持仓没有减少（TP1 还没成交）")

    side = normalize_position_side(rec.get("position_side") or POSITION_LONG)
    is_long = side == POSITION_LONG
    target = breakeven_price(rec, entry_price=entry_price, tick=tick)
    if target <= 0:
        return _hold("入场价缺失")

    rows = [r for r in (stop_rows or ()) if isinstance(r, Mapping)]
    stop_px = [to_float(r.get("slTriggerPx"), 0.0) for r in rows]
    stop_px = [px for px in stop_px if px > 0]
    if not stop_px:
        return _hold("场上没有止损单")
    slack = max(to_float(tick, 0.0), 1e-12)
    if is_long and any(px >= target - slack for px in stop_px):
        return _hold("止损已在保本或更好")
    if not is_long and any(px <= target + slack for px in stop_px):
        return _hold("止损已在保本或更好")

    price = to_float(last_price, 0.0)
    if price <= 0:
        return _hold("取不到现价")
    pct = min_profit_pct() if profit_pct is None else to_float(profit_pct, 0.0)
    if pct < 0:
        pct = 0.0
    if is_long:
        if price < target * (1 + pct / 100.0):
            return _hold("现价还没离开入场价(需 +%.2f%%)" % pct)
    else:
        if price > target * (1 - pct / 100.0):
            return _hold("现价还没离开入场价(需 -%.2f%%)" % pct)

    return {"action": ACTION_MOVE, "target_price": target, "reason": "TP1 已成交"}
