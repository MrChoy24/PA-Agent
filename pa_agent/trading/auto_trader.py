"""自动下单编排：把「阶段二决策」变成一次经过风控阉割的下单尝试。

本模块**不导入 GUI**、不导入 PyQt：为了复用「这条决策是不是一个下单
机会」的判定，这里按 :mod:`pa_agent.gui.order_opportunity` 的规则重新
实现了一个最小版本（``order_type`` 属于 限价单/突破单/市价单）。

默认行为是最保守的：``enabled=False`` + ``dry_run=True`` —— 即使被
调用，也只是把**打算下的单**写进日志并返回 ``reason="dry-run"``。

风控闸门顺序（任一不通过即返回 ``executed=False`` 及其原因）：

1. ``enabled`` 为假 → ``disabled``
2. ``trade_confidence`` 低于 ``min_confidence`` → ``low-confidence``
3. 决策里没有下单意图 → ``no-order``
4. 要求止损但决策缺止损 → ``no-stop-loss``
5. 交易对不在白名单（白名单非空时） → ``symbol-not-allowed``
6. 当日成交/下单次数已达上限 → ``daily-limit``
7. 名义金额超过上限 → 收敛到 ``max_notional_usdt``（记为 ``clamped``，继续）
8. **杠杆夹取**（第 7 步之后、dry-run 之前）：``leverage`` 夹到 ``[1,125]``
   并据此重算名义金额 / 保证金；现货强制 ``leverage=1``
9. ``dry_run`` → 不发单，返回 ``executed=True, reason="dry-run"`` 与拟下单结果
10. 否则真正调用交易所客户端；失败不抛异常，只返回 ``ok=False`` 的结果

每次 :meth:`AutoTrader.evaluate` 都会尝试向 ``log_path`` 追加一行 JSON，
写日志失败只记录日志、绝不抛异常。

下单参数（对应交易终端的「下单参数」面板）全部来自 ``settings``，
缺省值保持原有的现货行为：

========================  ===========================================  ==========
键                      含义                                         默认值
========================  ===========================================  ==========
``market_type``         ``spot`` / ``futures``                       ``spot``
``leverage``            杠杆倍数（自动夹到 1~125）                    ``1``
``margin_per_trade_usdt`` 每单保证金；>0 时名义金额 = 保证金 × 杠杆   ``0.0``
                        （逐仓专用，且**仍受 ``max_notional_usdt`` 封顶**）
``order_type``          ``MARKET`` / ``LIMIT``（决策里没有可用值时）  ``MARKET``
``margin_mode``         ``isolated`` / ``cross``                     ``isolated``
``position_side``       ``long`` / ``short``；留空则由决策方向推导     ``""``
========================  ===========================================  ==========

Usage:
    trader = AutoTrader({"enabled": True, "dry_run": True, "min_confidence": 60})
    outcome = trader.evaluate(decision, symbol="BTCUSDT", timeframe="15m")
    print(outcome.executed, outcome.reason)

    # 合约：每单 10 USDT 保证金、20 倍杠杆、逐仓、跟随决策方向
    futures = AutoTrader({
        "enabled": True, "dry_run": True,
        "market_type": "futures", "leverage": 20,
        "margin_per_trade_usdt": 10.0, "margin_mode": "isolated",
    })
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import re
import threading
import time
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pa_agent.data.crypto_common import normalize_neutral, to_okx_inst_id
from pa_agent.trading import breakeven as breakeven_rules
from pa_agent.trading.binance_trader import BinanceTrader
from pa_agent.trading.common import (
    DEFAULT_MAX_PRICE_DEVIATION_PCT,
    MARKET_FUTURES,
    MARKET_SPOT,
    MARGIN_CROSS,
    MARGIN_ISOLATED,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    ORDER_TYPE_TRIGGER,
    POSITION_LONG,
    POSITION_SHORT,
    PROTECT_STOP_LOSS,
    PROTECT_TAKE_PROFIT_1,
    PROTECT_TAKE_PROFIT_2,
    ProtectionOrder,
    TradeResult,
    clamp_leverage,
    format_decimal,
    normalize_margin_mode,
    normalize_market_type,
    normalize_order_type,
    normalize_position_side,
    plan_protections,
    protection_label,
    to_float,
    to_text,
)
from pa_agent.trading.okx_trader import OKXTrader, to_okx_swap_inst_id
from pa_agent.util import filelock


def _log_tail_digest(path: Path, size: int) -> bytes:
    """取日志尾部 4KB 的短指纹，给 _last_pending_trigger 的缓存当键用。

    (mtime_ns, size) 在 Windows 上分辨不出「同一毫秒内重写成同样长度」的改动，
    只靠它会把上一轮的结果当成本轮内容返回。尾部指纹能识别追加与改写，
    代价是每次调用多读 4KB；读失败时返回空 bytes（视为内容已变，宁可重扫）。
    """
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, size - 4096))
            return hashlib.blake2b(handle.read(), digest_size=8).digest()
    except OSError:
        return b""


logger = logging.getLogger(__name__)

# 与 pa_agent.gui.order_opportunity.ORDER_OPPORTUNITY_TYPES 保持一致
# （不能 import gui：那是 PyQt 层）
ORDER_OPPORTUNITY_TYPES: frozenset[str] = frozenset({"限价单", "突破单", "市价单"})

_DEFAULT_LOG_PATH = os.path.join("trade_records", "auto_orders.jsonl")

#: 成交价与决策入场价的默认容忍偏差（bps = 万分之一）。
#: 15 USDT 量级实测滑点约 0.0002 USDT（≈0.1 bps），30 bps 足够宽松；
#: 它只触发日志告警，不会拒单或平仓。
DEFAULT_MAX_SLIPPAGE_BPS = 30.0

#: 「等回踩 / 等反弹」的等待单能容忍挂单价距现价多远 —— 以**止损距离**
#: （也就是这笔交易愿意承担的风险）为单位。
#:
#: 为什么要单独定一条：价差护栏（``max_price_deviation_pct``）的原意是
#: 「行情源与下单所的价格跑偏了就别下单」。但限价单本来就可以挂在现价的
#: 另一侧等回踩 —— 做多挂在现价下方、做空挂在现价上方，这个差距是**策略
#: 设计的一部分**，不是行情异常。2026-11-15~16 实测有 4 笔这种等待单被
#: 0.6% 的护栏拦掉，等于变相禁止「在边界挂单等回踩」这一价格行为核心做法。
#:
#: 所以等待单改看「挂单价离现价是不是远到离谱」：超过 3 倍风险距离，说明
#: 决策价很可能算错了（或行情在这几分钟里彻底走坏），仍然要拦。
MAX_PENDING_STOP_MULT = 3.0

#: 补挂保护单连续失败多少次后放弃自动重试（并推一条「仓位裸奔」告警）。
#: 3 次足够扛住一次网络抖动（每轮间隔 120 秒，共 6 分钟），又不会在
#: 权限/参数这类「重试永远不会成功」的错误上无限打接口。
_RESUME_MAX_ATTEMPTS = 3
#: _last_pending_trigger 的扫描上限（行）。正常流水远小于它；设上限只是
#: 防止异常膨胀的日志把每轮 120 秒的补偿检查拖成 IO 瓶颈。
_PENDING_SCAN_LIMIT = 20000

#: JSONL 里存的 kind 就是 PROTECT_* 常量本身，这里只是显式声明依赖，
#: 已经打过「真实下单模式」告警的组合；同一个进程里只喊一次。
#: 守护进程每 20 秒就会新建一个 AutoTrader 做「待触发补偿」检查，
#: 不去重的话这条 WARNING 会把整个日志刷满（实测 100 行里 34 行是它）。
_LIVE_WARNED: set[tuple[str, str, int, float]] = set()

#: 避免以后有人改了常量值却忘了同步读取端。
PENDING_KIND_ALIASES: dict[str, str] = {
    PROTECT_STOP_LOSS: PROTECT_STOP_LOSS,
    PROTECT_TAKE_PROFIT_1: PROTECT_TAKE_PROFIT_1,
    PROTECT_TAKE_PROFIT_2: PROTECT_TAKE_PROFIT_2,
}

# 归一化后的交易对形状：BTCUSDT / 1000SHIBUSDT / ETHUSDT
_SYMBOL_RE = re.compile(r"^[0-9A-Z]{5,24}$")

# 方向 → 交易所 side
_BUY_WORDS: frozenset[str] = frozenset(
    {"buy", "long", "做多", "多头", "看多", "bullish", "买", "买入"}
)
_SELL_WORDS: frozenset[str] = frozenset(
    {"sell", "short", "做空", "空头", "看空", "bearish", "卖", "卖出"}
)

# 查单连续几次「查不到」才允许退回「看持仓」兜底。查不到 ≠ 未成交，更 ≠ 已成交：
# 2026-11-17 04:10 事故就是查单失败被当成已成交，把上一笔多单的止盈挂到了旧仓上，
# 5 秒后旧仓被那两条止盈打掉，还给钉钉发了「已成交」回报。3 次 ≈ 6 分钟，够一次抖动恢复。
_RESUME_UNKNOWN_LIMIT = 3
_RESUME_MAX_PENDING = 5

# C 方案（2026-11-19）：最近 15 分钟内还有「挂出未成交 / 成交未补挂」的单子时，
# 守护进程把补偿检查从 120 秒收紧到 5 秒。窗口只覆盖「刚挂出去」这段时间，
# 陈旧的单子仍按常规频率查，免得为了一笔几小时前的挂单一直高频打接口。
_PENDING_WATCH_WINDOW_S = 900.0
# 陈旧待办结案（2026-11-20 告警降噪）：一条 pending 记录「成交一直确认不了、
# 账户里又没有对应持仓」超过这个小时数就落 expired 终态，不再每 120 秒重查
# 交易所、也不再每轮重推一条钉钉。2026-11-19 线上实测：11-17 05:34 的旧单
# 从 13:50 一直吵到 22:37（3 条告警）。仍在 live 的挂单走「尚未成交，继续
# 等待」分支，不会因为年龄被结案。0 = 关闭结案（永远观察）。
# env: PA_AGENT_PENDING_TTL_HOURS
_PENDING_STALE_TTL_H = 48.0
#: 已确认成交、但连续这么多轮都看不到对应持仓（被止损/止盈/手工平掉）→ 结案。
#: 6 轮 ≈ 12 分钟（常规 120 秒档），足够扛住交易所持仓接口的短暂滞后。
_RESUME_FLAT_LIMIT = 6

def _pending_ttl_hours() -> float:
    """陈旧待办结案阈值（小时）：env 覆盖，非法值/负数回落默认值。"""
    raw = str(os.environ.get("PA_AGENT_PENDING_TTL_HOURS", "") or "").strip()
    if not raw:
        return _PENDING_STALE_TTL_H
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "PA_AGENT_PENDING_TTL_HOURS=%r 不是数字，用默认 %.0f 小时",
            raw,
            _PENDING_STALE_TTL_H,
        )
        return _PENDING_STALE_TTL_H
    if value < 0:
        logger.warning("PA_AGENT_PENDING_TTL_HOURS=%r 为负数，用默认值" % raw)
        return _PENDING_STALE_TTL_H
    return value

#: 触发单（计划委托）拿不到持仓开仓时间时，退一步用「持仓均价 vs 触发价」
#: 判断这个仓是不是本单开的：相差在这个百分比内才认。太松会把同方向的旧仓
#: 认成本单成交（2026-11-17 事故），太紧会让真成交的仓永远对不上。
_TRIGGER_PRICE_TOLERANCE_PCT = 2.0

# order_status 取值（写进 JSONL，供上层统计）
_STATUS_FILLED = "filled"
_STATUS_PENDING = "pending"
_STATUS_REJECTED = "rejected"
_STATUS_DRY_RUN = "dry-run"
_STATUS_SKIPPED = "skipped"

# 交易所回报里代表「这笔委托已经成交」的 state。
# ``partially_filled`` 也算：分批成交时持仓已经出现，保护单该按已成交部分挂。
_FILLED_ORDER_STATES: frozenset[str] = frozenset({"filled", "partially_filled"})

# 委托已经死掉、不会再成交的 state。没成交的这类要停止补偿（否则每轮白查一次），
# 但**有部分成交**的要照常补挂 —— 那部分仓位是真实存在的。
_CLOSED_ORDER_STATES: frozenset[str] = frozenset({"canceled", "cancelled", "expired"})

# 持仓方向里表示「没有方向信息」的取值。净持仓模式下 OKX 回 ``posSide="net"``，
# 而 ``normalize_position_side`` 对任何不认识的词都会回落成 ``long`` —— 直接拿去
# 跟订单方向对账，就会把「信息缺失」误判成「做多持仓」，进而拒绝这笔单自己的仓。
# 这些词一律当作「未知」，让调用方走「以订单方向为准」的分支。
_NEUTRAL_SIDE_WORDS: frozenset[str] = frozenset(
    {"", "net", "both", "none", "unknown", "n/a", "-", "—"}
)


@dataclass(frozen=True)
class AutoTradeOutcome:
    """一次自动下单评估的结果。

    ``executed=True`` 包含 dry-run（只记录、不真正发单）与真实成交提交。

    合约相关字段带默认值，现货调用方（含既有测试）不需要关心：
    ``leverage`` 是实际使用的杠杆（现货恒为 1），``notional_usdt`` 是名义
    金额，``margin_usdt`` 是每单保证金（= 名义金额 / 杠杆）。
    """

    executed: bool
    dry_run: bool
    reason: str
    result: TradeResult | None = None
    leverage: int = 1
    notional_usdt: float = 0.0
    margin_usdt: float = 0.0


def _parse_confidence(decision: Mapping[str, Any]) -> int | None:
    """Extract ``trade_confidence`` as a 0-100 int, or ``None`` if absent/invalid."""
    raw = decision.get("trade_confidence")
    if raw is None or raw == "":
        return None
    try:
        return max(0, min(100, int(float(str(raw).strip()))))
    except (ValueError, TypeError):
        return None


def _diagnosis_direction(decision: Mapping[str, Any]) -> str:
    """阶段一诊断方向（bearish / neutral / bullish），取不到时返回空串。

    优先读 diagnosis_summary.direction（daemon 与 GUI 的 inner 决策里都带这个
    字典，见 merge_stage2_for_panels），其次读决策自身的 diagnosis_direction /
    direction。都没有时返回空串 —— Gate 3.5 会把「读不到方向」按 fail-closed
    处理（拒绝做多），因为这条闸门的存在意义就是不许在趋势不明时逆势开多。
    """
    summary = decision.get("diagnosis_summary")
    if isinstance(summary, Mapping):
        raw = summary.get("direction")
        if raw:
            return str(raw).strip().lower()
    for key in ("diagnosis_direction", "direction"):
        raw = decision.get(key)
        if raw:
            return str(raw).strip().lower()
    return ""


def _waits_for_price(
    order_type: str,
    side: str,
    price: float,
    venue_price: float,
) -> bool:
    """这张单挂上去之后，是会**立即成交**还是要等价格回来？

    - ``MARKET``：一定立即成交，价差护栏照常生效。
    - ``TRIGGER``（突破单 / 计划委托）：设计上就是等价格穿到触发价才进场，
      当前价与触发价的差距不构成风险，跳过。
    - ``LIMIT``：看挂单价与现价的关系。做多挂在**现价之上**会立刻吃掉（
      等于市价），挂在现价之下就得等回踩；做空对称。只有「等待」那一侧
      才跳过价差校验。

    取不到现价（``venue_price <= 0``）时返回 ``False``，让调用方保持原有
    的保守行为。
    """
    if order_type == ORDER_TYPE_MARKET:
        return False
    if order_type == ORDER_TYPE_TRIGGER:
        return True
    if venue_price <= 0 or price <= 0:
        return False
    if side == "BUY":
        return price < venue_price
    if side == "SELL":
        return price > venue_price
    return False


def _decide_side(decision: Mapping[str, Any]) -> str:
    """Map decision direction to a neutral ``BUY``/``SELL`` (``""`` if unknown)."""
    raw = decision.get("order_direction")
    if not raw:
        raw = decision.get("direction")
    text = str(raw or "").strip().lower()
    if not text:
        return ""
    if text in _BUY_WORDS:
        return "BUY"
    if text in _SELL_WORDS:
        return "SELL"
    # 「偏多/看跌」等复合写法
    for word in _BUY_WORDS:
        if word in text:
            return "BUY"
    for word in _SELL_WORDS:
        if word in text:
            return "SELL"
    return ""


def _decide_order_type(decision: Mapping[str, Any]) -> str:
    """Map 中文下单方式 to ``MARKET``/``LIMIT``/``TRIGGER``.

    突破单走 ``TRIGGER``（计划委托）：决策算出 entry_price 时价格可能还没到，
    分析本身又要跑几分钟；追市价滑点不可控，挂限价又常在突破瞬间不成交，
    所以先把触发价挂上去，等它被穿再按市价入场。
    ``""`` 表示这不是一个下单决策。
    """
    raw = str(decision.get("order_type") or "").strip()
    if raw == "市价单":
        return "MARKET"
    if raw == "突破单":
        return "TRIGGER"
    if raw == "限价单":
        return "LIMIT"
    return ""


def _has_stop_loss(decision: Mapping[str, Any]) -> bool:
    """True when the decision carries a usable stop-loss price."""
    for key in ("stop_loss_price", "stop_loss"):
        if key not in decision:
            continue
        if to_float(decision.get(key), 0.0) > 0:
            return True
    return False


class AutoTrader:
    """把决策转成下单动作的安全封装（默认禁用 + 试运行）。

    ``settings`` 是一个普通 dict，支持的键见模块文档；缺省值即最保守配置。
    额外的连接凭据键（``api_key`` / ``api_secret`` / ``passphrase`` /
    ``testnet`` / ``demo`` / ``timeout_s``）会被透传给交易所客户端，
    这样上层可以只构造一个 dict 就完成配置。

    新增的「下单参数面板」键（``market_type`` / ``leverage`` /
    ``margin_per_trade_usdt`` / ``order_type`` / ``margin_mode`` /
    ``position_side``）同样有默认值，不传时行为与旧版完全一致。
    """

    def __init__(
        self,
        settings: Mapping[str, Any] | None = None,
        venue: str = "binance",
    ) -> None:
        opts: dict[str, Any] = dict(settings or {})

        self.enabled: bool = bool(opts.get("enabled", False))
        self.dry_run: bool = bool(opts.get("dry_run", True))
        self.min_confidence: int = int(to_float(opts.get("min_confidence"), 60))
        self.max_notional_usdt: float = to_float(opts.get("max_notional_usdt"), 50.0)
        self.max_daily_orders: int = int(to_float(opts.get("max_daily_orders"), 10))
        #: 同时持仓上限（0 = 不限制）。2026-11-25 新增：多品种后需要按「有持仓的
        #: 品种数」收敛总敞口，只数当日下单次数管不住这一点。
        self.max_open_positions: int = int(to_float(opts.get("max_open_positions"), 0))
        #: 计划盈亏比下限（|止盈 - 入场| / |入场 - 止损|）；0 = 关闭。见 Gate 4.6。
        #: 2026-11-26 新增：回放显示盈亏比约 1.0 的信号整体为负，提到 1.2 后转正。
        self.min_planned_rr: float = max(
            0.0, to_float(opts.get("min_planned_rr"), 0.0)
        )
        #: True = 禁止逆势做多（2026-12-04）。只有阶段一诊断方向 bullish 才放行
        #: 做多；bearish / neutral / 读不到方向时拒绝做多。做空不受影响。
        #: 依据 ETHUSDT 1h 439 根两阶段回放的机械执行回测：做多 88 笔合计 -38.8R
        #: （胜率 27%），而「顺 bearish 诊断做空」80 笔 +29.7R —— 逆势多单是最大
        #: 的单一亏损来源。默认关闭，避免改变存量部署的行为；只从 settings.json
        #: 读，不给环境变量通道（与 min_confidence / min_planned_rr 同属硬风控）。
        self.block_counter_trend_long: bool = bool(
            opts.get("block_counter_trend_long", False)
        )
        #: 方向一致性硬闸：诊断 neutral 或方向与诊断相反时不开仓（见 Gate 3.6）。
        self.require_direction_consistency: bool = bool(
            opts.get("require_direction_consistency", False)
        )
        #: ATR 倍数止损（见 _apply_atr_stop）。0 = 关闭，行为与旧版完全一致。
        self.stop_atr_mult: float = max(
            0.0, to_float(opts.get("stop_atr_mult"), 0.0)
        )
        self.atr_stop_max_mult: float = max(
            0.0, to_float(opts.get("atr_stop_max_mult"), 2.0)
        )
        self.atr_stop_max_pct: float = max(
            0.0, to_float(opts.get("atr_stop_max_pct"), 0.03)
        )
        #: True = 按「旧止损距离/新止损距离」缩小名义，保持单笔风险金额不变。
        self.atr_stop_risk_normalize: bool = bool(
            opts.get("atr_stop_risk_normalize", True)
        )
        #: 本轮 ATR 名义缩放系数（1.0 = 不缩放），由 _apply_atr_stop 写入。
        self._atr_size_scale: float = 1.0
        self.allowed_symbols: tuple[str, ...] = tuple(
            text
            for text in (self._neutral_symbol(s) for s in (opts.get("allowed_symbols") or ()))
            if text
        )
        self.require_stop_loss: bool = bool(opts.get("require_stop_loss", True))
        self.log_path: str = str(opts.get("log_path") or _DEFAULT_LOG_PATH)
        self.venue: str = (venue or "binance").strip().lower()

        # ── 下单参数面板 ──
        self.market_type: str = normalize_market_type(opts.get("market_type"))
        # 注意：这里先按原始值夹取，evaluate 里还会再夹一次（Gate 8）
        self.leverage: int = clamp_leverage(opts.get("leverage"))
        self.margin_per_trade_usdt: float = to_float(
            opts.get("margin_per_trade_usdt"), 0.0
        )
        # 决策没有给出下单方式时的兜底类型
        self.order_type: str = normalize_order_type(opts.get("order_type"))
        self.margin_mode: str = normalize_margin_mode(opts.get("margin_mode"))
        # ── 与 .env 的 PA_DAEMON_MARGIN_MODE 严格对齐 ──────────────────
        # settings.json 和 .env 是两份互不相关的配置：守护进程启动时
        # ``daemon/config.py`` 会把 env 覆盖套到 settings 上，但 GUI、诊断
        # 脚本、以及任何直接构造 AutoTrader 的调用点都拿不到那一步 ——
        # 于是同一个账户上会出现「下单用 cross、挂保护单用 isolated」。
        # OKX 直接回 51023 Position doesn't exist，保护单一条都挂不上，
        # 仓位裸奔（2026-11-17 线上事故，事后靠人工补挂）。
        # 这里在构造时再对齐一次：无论谁构造 AutoTrader，tdMode 都取
        # .env 里那份唯一权威值。与 config.py 的合法值判断保持一致，
        # 非法值只告警不生效，避免把配置写坏变成「静默改行为」。
        env_margin_mode = (
            str(os.environ.get("PA_DAEMON_MARGIN_MODE", "") or "").strip().lower()
        )
        if env_margin_mode:
            if env_margin_mode in (MARGIN_ISOLATED, MARGIN_CROSS):
                if env_margin_mode != self.margin_mode:
                    logger.info(
                        "自动交易：保证金模式按 PA_DAEMON_MARGIN_MODE 对齐为 %s"
                        "（settings.json 里是 %s）",
                        env_margin_mode,
                        self.margin_mode,
                    )
                self.margin_mode = env_margin_mode
            else:
                logger.warning(
                    "环境变量 PA_DAEMON_MARGIN_MODE=%r 无效（只能是 isolated / "
                    "cross），已忽略",
                    env_margin_mode,
                )
        # 显式配置的方向（留空 = 跟随决策：做多→long，做空→short）
        raw_position_side = to_text(opts.get("position_side"))
        self.position_side: str = (
            normalize_position_side(raw_position_side) if raw_position_side else ""
        )

        # ── 跨所价差保护 ──
        # 行情源与下单所不是同一家时（如 Binance 行情 + OKX 下单），
        # 决策里的 entry_price 来自行情源；下单前比一下下单所的真实价格。
        # <=0 表示关闭该校验。
        deviation = to_float(
            opts.get("max_price_deviation_pct"), DEFAULT_MAX_PRICE_DEVIATION_PCT
        )
        self.max_price_deviation_pct: float = max(0.0, deviation)

        # ── 同向未成交挂单去重（撤旧挂新） ──
        # 2026-11-21 实测：19:05 与 19:34 两轮分析各挂一笔 buy long 限价单
        # （1635.08 / 1632.63，价差 0.15%，各 200 USDT），合计名义 400 USDT
        # = 单笔上限的 2 倍。只要行情跌到 1635 附近，两笔会接连成交，仓位
        # 直接翻倍 —— Gate 链原来只有「同向持仓拦截」，没有「同向挂单去重」。
        # True = 下单前把同向未成交的旧挂单撤掉（撤不掉就放弃本次开仓）。
        self.dedupe_pending_orders: bool = bool(
            opts.get("dedupe_pending_orders", True)
        )
        # ── 开仓后立刻挂保护单（止损 / TP1 / TP2） ──
        # True = 开仓成交后马上把这三个价提交给交易所（条件单），
        # 这样本程序崩了、容器重启、服务器断连都不影响止盈止损生效。
        self.protect_after_entry: bool = bool(opts.get("protect_after_entry", True))
        # TP1 拿多少比例（0~1）；剩下的给 TP2。止损永远全量。
        self.tp1_fraction: float = to_float(opts.get("tp1_fraction"), 0.5)
        # TP1 成交后把剩余腿的止损抬到保本价（2026-11-28）。默认开。
        self.move_stop_to_breakeven: bool = bool(
            opts.get("move_stop_to_breakeven", True)
        )

        # ── 滑点告警 ──
        # 成交均价与决策入场价相差超过这个 bps（万分之一）就告警。
        # 刻意**只告警不拒绝**：拒单会让已经成交的仓位裸奔，
        # 而滑点本身是市场条件，不是配置错误。<=0 关闭。
        self.max_slippage_bps: float = to_float(
            opts.get("max_slippage_bps"), DEFAULT_MAX_SLIPPAGE_BPS
        )

        # 交易客户端凭据（可选）
        self._api_key: str = str(opts.get("api_key") or "")
        self._api_secret: str = str(opts.get("api_secret") or "")
        self._passphrase: str = str(opts.get("passphrase") or "")

        #: 最近一次「突破单触发后补挂保护单」的明细（供上层推送实盘成交回报）。
        #: 只在 resume_pending_trigger 真正补挂成功时被覆盖；None 表示没有新事件。
        self.last_resume_report: dict[str, Any] | None = None
        #: 补挂失败时的明细（供上层推「保护单没挂上」告警）。只在值得打扰
        #: 用户的那一刻被写入（首次失败 / 放弃重试），成功一次就清空。
        self.last_resume_failure: dict[str, Any] | None = None
        #: order_id → 连续失败次数。用于「重试 N 次后放弃」并避免每 120 秒
        #: 报一次警（补挂是周期任务，失败会一直重来）。
        self._resume_fail_counts: dict[str, int] = {}
        #: order_id → 连续「查不到成交状态」次数。与失败计数分开：查不到不是
        #: 挂单失败，不该吃掉重试预算，也更不能被当成「已成交」。
        self._resume_unknown_counts: dict[str, int] = {}
        #: order_id → 连续「已成交但查不到持仓」轮数。用来给「仓早就平掉、
        #: 流水还挂着」的陈旧记录结案（连续 _RESUME_FLAT_LIMIT 轮才落终态，
        #: 避免交易所持仓接口短暂滞后时误判）。
        self._resume_flat_counts: dict[str, int] = {}
        #: 进程内下单互斥锁。instance_lock 只防「两个进程」同时下单，
        #: 挡不住同一进程里 GUI 线程与守护线程各调一次 evaluate ——
        #: 「查当日次数 → 下单 → 写流水」不是原子的，两次并发评估会各自
        #: 认为「还没到上限」，真金白银地多下一单。这里用非阻塞锁：
        #: 抢不到就立刻返回 busy，绝不排队（排队会把下单推迟到行情变了之后）。
        self._order_lock = threading.RLock()
        # 待补挂记录的扫描缓存：(mtime_ns, size) -> 结果。C 方案把补偿检查
        # 提到 5 秒一轮，每轮都对几千行 JSONL 全量解析太浪费；文件没变就直接
        # 复用上次结果（追加一行会改 size/mtime，缓存自动失效）。
        self._pending_scan_cache: (
            tuple[tuple[int, int, bytes], list[dict[str, Any]]] | None
        ) = None
        self._testnet: bool = bool(opts.get("testnet", False))
        self._demo: bool = bool(opts.get("demo", False))
        self._timeout_s: float = to_float(opts.get("timeout_s"), 10.0)

        self._trader = None   # 延迟创建，避免未配置凭据时也建连接

        # ── 真实资金保护 ──
        # 走到上面的 dry_run=False 说明会真的下单。这条日志的意义是：
        # 任何时候翻日志都能一眼看出「这次跑的是实盘」。
        # 另外 PA_AGENT_FORCE_DRY_RUN=1 可以把任何配置强制拉回试运行，
        # 用于「只想验证一遍流程、不想碰钱」的场景（测试/冒烟/回归）。
        if os.environ.get("PA_AGENT_FORCE_DRY_RUN", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            if not self.dry_run:
                logger.warning(
                    "环境变量 PA_AGENT_FORCE_DRY_RUN 生效：自动交易已从【真实下单】"
                    "强制改为试运行（原配置 dry_run=False）"
                )
            self.dry_run = True
        if not self.dry_run and self.enabled:
            # 每个「venue + 市场 + 杠杆 + 上限」组合每进程只喊一次：
            # 这条是给翻日志的人看的，不是每轮心跳。
            _warn_key = (
                str(self.venue),
                str(self.market_type),
                int(self.leverage),
                float(self.max_notional_usdt),
            )
            if _warn_key not in _LIVE_WARNED:
                _LIVE_WARNED.add(_warn_key)
                logger.warning(
                    "自动交易以【真实下单】模式启动：venue=%s 市场=%s 杠杆=%sx "
                    "单笔上限 %s USDT —— 会动用真实资金。只想验证流程请设 "
                    "PA_AGENT_FORCE_DRY_RUN=1 或把 dry_run 改回 true。",
                    self.venue,
                    self.market_type,
                    self.leverage,
                    self.max_notional_usdt,
                )

    # ── 交易所客户端 ──────────────────────────────────────────────────────────

    def _client(self):
        """Lazily build the venue client (``None`` for an unsupported venue)."""
        if self._trader is not None:
            return self._trader
        try:
            if self.venue == "okx":
                self._trader = OKXTrader(
                    api_key=self._api_key,
                    api_secret=self._api_secret,
                    passphrase=self._passphrase,
                    demo=self._demo,
                    timeout_s=self._timeout_s,
                    market_type=self.market_type,
                    leverage=self.leverage,
                    margin_mode=self.margin_mode,
                )
            elif self.venue == "binance":
                self._trader = BinanceTrader(
                    api_key=self._api_key,
                    api_secret=self._api_secret,
                    testnet=self._testnet,
                    timeout_s=self._timeout_s,
                    market_type=self.market_type,
                    leverage=self.leverage,
                    margin_mode=self.margin_mode,
                )
            else:
                logger.warning("AutoTrader: 未知交易所 venue=%r", self.venue)
                return None
        except Exception as exc:  # noqa: BLE001 — 构造失败也不能抛
            logger.warning("AutoTrader: 创建 %s 客户端失败: %s", self.venue, exc)
            return None
        return self._trader

    def _symbol_for_venue(self, symbol: str) -> str:
        """Neutral → venue-specific symbol form（合约必须带 -SWAP）。

        2026-11-17 模拟盘实测缺陷：这里以前无论现货还是合约都返回
        ETH-USDT（现货 id），于是两件事同时错：

        1. GET /api/v5/trade/order 拿现货 id 查合约委托，OKX 回
           51603 Order does not exist → _order_fill_info 拿到空 state →
           _pending_order_fill 判 known=False → 补偿链路白等 3 轮
           （6 分钟）才敢按持仓兜底，仓位一直裸奔。
        2. /market/ticker 用现货 id 取到的是**现货价**。实测同一时刻
           现货 1854.29 / 合约 1827.13，差 1.5%，而价差护栏
           max_price_deviation_pct=0.7 直接把它当「决策价失效」拒单；
           市价单的数量换算也会按现货价算，名义金额偏离。

        所以合约必须用 to_okx_swap_inst_id；现货维持原样。
        """
        neutral = self._neutral_symbol(symbol)
        if not neutral:
            return ""
        if self.venue == "okx":
            if self.market_type == MARKET_FUTURES:
                return to_okx_swap_inst_id(neutral)
            return to_okx_inst_id(neutral)
        return neutral

    @staticmethod
    def _neutral_symbol(symbol: Any) -> str:
        """``BTC/USDT`` / ``btc-usdt`` / ``None`` → ``BTCUSDT``（失败返回 ``""``）。"""
        try:
            return normalize_neutral(to_text(symbol))
        except Exception as exc:  # noqa: BLE001 — 归一化失败不能抛
            logger.warning("AutoTrader 交易对归一化失败（%r）: %s", symbol, exc)
            return ""

    # ── 跨所价差保护 ──────────────────────────────────────────────────────────

    def _venue_reference_price(self, symbol: str, *, force: bool = False) -> float:
        """下单交易所的公开最新价；取不到返回 ``0.0``（调用方按「无法校验」处理）。

        ``force=True`` 时即使价差护栏关着也去取价 —— 数量换算需要真实价，
        和「要不要拦单」是两件独立的事。
        """
        if self.max_price_deviation_pct <= 0 and not force:
            return 0.0
        client = self._client()
        if client is None:
            return 0.0
        try:
            return float(client.last_price(self._symbol_for_venue(symbol)))
        except Exception as exc:  # noqa: BLE001 — 取价失败不能抛
            logger.debug("AutoTrader 取 %s 参考价失败: %s", self.venue, exc)
            return 0.0

    # ── 预期成交价与止损重锚（2026-11-23 裸奔事故） ─────────────────────────

    def _expected_fill_price(
        self,
        order_type: str,
        side: str,
        plan_price: float,
        venue_price: float,
    ) -> float:
        """这单大概率会以什么价成交 —— 保护单几何必须按**这个价**校验。

        限价单有两种命运：价格还没到、真在等回踩时，成交价≈挂单价；
        价格已经穿过挂单价时，一发出就以**更优的现价**立即成交。

        后者正是 2026-11-23 那次裸奔：决策价 1723.58、实际成交 1719.69，
        而止损给的是 1720.08 —— 在交易所眼里「止损已经翻到入场价上方」，
        随母单附带的 attachAlgoOrds 被拒；成交后本地几何校验又把它判成
        「触发价没有低于入场价」直接丢弃，于是仓位上只剩两条止盈，
        向下没有任何东西接住。

        取不到现价时退回挂单价，与改动前的行为完全一致。
        """
        planned = to_float(plan_price, 0.0)
        live = to_float(venue_price, 0.0)
        if planned <= 0:
            return 0.0
        if live <= 0:
            return planned
        if _waits_for_price(order_type, side, planned, live):
            return planned
        return live

    @staticmethod
    def _reanchor_stop_price(
        *,
        position_side: Any,
        plan_entry: float,
        stop_price: Any,
        fill_price: float,
    ) -> float:
        """成交价越过止损时，按**原风险距离**把止损重锚到正确的一侧。

        关键在「保距离、不保绝对价」：模型给的 1720.08 表达的语义是
        「亏 3.50 点就走」，锚点从决策价 1723.58 换成成交价 1719.69 之后，
        等风险的价位是 1716.19 —— 而不是把 1720.08 原样搬过去
        （搬过去在交易所看来已经是「入场即止盈」的位置，必然挂不上）。

        无法重锚（缺价 / 风险距离为 0 / 方向不合法）时返回 ``0.0``，
        由调用方保留原值。
        """
        side = normalize_position_side(position_side)
        if side not in (POSITION_LONG, POSITION_SHORT):
            return 0.0
        entry = to_float(plan_entry, 0.0)
        stop = to_float(stop_price, 0.0)
        fill = to_float(fill_price, 0.0)
        if entry <= 0 or stop <= 0 or fill <= 0:
            return 0.0
        risk = abs(entry - stop)
        if risk <= 0:
            return 0.0
        anchored = fill - risk if side == POSITION_LONG else fill + risk
        if anchored <= 0:
            return 0.0
        # 浮点减法会留下 1722.8100000000002 这种尾巴：日志、记录、
        # 以及成交后补挂时的价位都直接读这个值，先抹到 8 位小数
        # （真正的 tick 对齐由交易层的 floor_to_precision 负责）。
        return round(anchored, 8)

    def _protection_problems(
        self,
        decision: Mapping[str, Any],
        *,
        position_side: str,
        entry_price: float,
    ) -> list[str]:
        """按给定入场价校验三条保护腿，返回「给了价却方向矛盾」的说明。

        缺价（决策没给 TP2）不算矛盾 —— 那种情况只会少挂一条腿、不会裸奔，
        而且 STAGE2 契约里 TP2 本来就是可选的，所以用
        ``to_float(px, 0.0) > 0`` 把「没给价」的腿过滤掉。
        """
        if entry_price <= 0:
            return []
        return [
            f"{protection_label(kind)}: {problem}"
            for kind, px, _qty, problem in plan_protections(
                position_side=position_side,
                entry_price=entry_price,
                stop_loss=decision.get(
                    "stop_loss_price", decision.get("stop_loss")
                ),
                take_profit_1=decision.get("take_profit_price"),
                take_profit_2=decision.get("take_profit_price_2"),
                total_qty=1.0,
                tp1_fraction=self.tp1_fraction,
            )
            if problem and to_float(px, 0.0) > 0
        ]

    # ── 开仓后的保护单（止损 / TP1 / TP2） ────────────────────────────────

    def _slippage_bps(self, decision_price: float, fill_price: float) -> float | None:
        """成交价相对决策入场价的偏差（bps = 万分之一）；不可算时返回 None。

        只做**告警**用，不参与任何拒单/平仓判断：滑点是市场条件，
        不是配置错误，而单一旦成交就必须把保护单挂上去。
        负值表示成交更有利（买得更低/卖得更高），不告警。
        """
        if self.max_slippage_bps <= 0:
            return None
        base = to_float(decision_price, 0.0)
        got = to_float(fill_price, 0.0)
        if base <= 0 or got <= 0:
            return None
        return (got - base) / base * 10_000.0

    def _held_position(
        self, client: Any, venue_symbol: str, position_side: str
    ) -> tuple[float, float]:
        """查这个方向的**整个持仓** ``(数量, 均价)``；查不到返回 ``(0, 0)``。

        为什么要查：开仓后的保护单必须覆盖「整个仓位」，而不是只覆盖
        本笔成交。加仓时如果按本笔数量挂止盈，场上会出现「持仓 0.2 ETH、
        两段止盈加起来只有 0.1 ETH」—— 一半仓位没有止盈（2026-11-14
        模拟盘实测）。均价同理：几何校验的基准应是整个持仓的成本，
        不是最后一次成交价，否则止损会被算得比实际更松。

        查询失败一律返回 0，由调用方退回「只用本笔成交」的旧行为。
        """
        qty, avg, _mode = self._held_position_detail(
            client, venue_symbol, position_side
        )
        return qty, avg

    def _held_position_detail(
        self, client: Any, venue_symbol: str, position_side: str
    ) -> tuple[float, float, str]:
        """一次查出 ``(数量, 均价, 保证金模式)``；查不到返回 ``(0, 0, "")``。

        挂保护单同时需要这三样：数量与均价用来重建「覆盖整个持仓」的计划，
        保证金模式用来填 ``tdMode``（必须与这个仓当初开的模式一致，否则
        OKX 回 51023 Position doesn't exist —— 2026-11-17 线上事故）。
        合并成一次查询是为了少打一轮交易所接口：``list_positions()`` 是
        带签名的私有接口，有频率限制。
        """
        try:
            ok, _msg, positions = (
                client.list_positions()
                if hasattr(client, "list_positions")
                else (False, "", [])
            )
        except Exception as exc:  # noqa: BLE001 — 查持仓失败不能影响挂保护单
            logger.debug("AutoTrader 查询持仓失败: %s", exc)
            return 0.0, 0.0, ""
        if not ok:
            return 0.0, 0.0, ""
        for item in positions or ():
            if not isinstance(item, dict):
                continue
            if not self._position_matches(
                str(item.get("symbol", "") or ""), venue_symbol
            ):
                continue
            if normalize_position_side(
                str(item.get("position_side") or position_side)
            ) != normalize_position_side(position_side):
                continue
            # size 是**基础币**数量：Binance 原生就是，OKX 侧由
            # ``get_positions()`` 把张数乘 ctVal 换算过来（2026-11-17 修）。
            # 若哪天有人把它改回张数，下面的保护单数量会整倍放大。
            size = to_float(item.get("size"), 0.0)
            avg = to_float(item.get("entry_price"), 0.0)
            mode = str(item.get("margin_mode") or "").strip().lower()
            if mode not in (MARGIN_ISOLATED, MARGIN_CROSS):
                mode = ""
            if size > 0:
                return size, avg, mode
        return 0.0, 0.0, ""

    def _place_protections(
        self,
        client: Any,
        *,
        venue_symbol: str,
        decision: Mapping[str, Any],
        position_side: str,
        entry_price: float,
        qty: float,
        attach_covers_stop: bool = False,
    ) -> tuple[ProtectionOrder, ...]:
        """开仓成交后立刻把止损 / TP1 / TP2 挂到交易所侧。

        这一步存在的意义就是「不依赖本程序」：挂上之后即使容器被删除、
        服务器断电，交易所也会在触发价自己执行止盈止损。

        任何异常都被吞掉并降级成一条失败记录 —— 保护单挂不上不能反过来
        让已经成交的开仓失败。
        """
        if not self.protect_after_entry:
            return ()
        if not qty or qty <= 0:
            logger.warning("自动交易：成交数量为空，无法挂保护单")
            return ()

        fill_qty = qty

        # 保护单要覆盖**整个持仓**：加仓时本笔只成交了一半，若按本笔数量
        # 挂止盈，剩下那一半就没有止盈；均价也应取整个持仓的成本价。
        # 查不到持仓（网络抖动 / 现货）时退回本笔成交的旧行为。
        held_qty, held_avg, held_mode = self._held_position_detail(
            client, venue_symbol, position_side
        )
        if held_qty > 0:
            if held_qty > qty + 1e-9:
                logger.info(
                    "自动交易：%s 本次成交 %s，累计持仓 %s —— "
                    "保护单按整个持仓重建",
                    venue_symbol,
                    format_decimal(qty),
                    format_decimal(held_qty),
                )
            qty = held_qty
            if held_avg > 0:
                entry_price = held_avg

        plans = plan_protections(
            position_side=position_side,
            entry_price=entry_price,
            stop_loss=decision.get("stop_loss_price", decision.get("stop_loss")),
            take_profit_1=decision.get("take_profit_price"),
            take_profit_2=decision.get("take_profit_price_2"),
            total_qty=qty,
            tp1_fraction=self.tp1_fraction,
        )
        # 第二道兜底（2026-11-23 裸奔事故）：成交价如果已经越过决策给的止损，
        # ``plan_protections`` 会把止损腿判成「触发价没有低于入场价」直接丢弃，
        # 于是仓位上只剩两条止盈 —— 单边保护，跌下去没有任何东西接住。
        # 这里按**原风险距离**把它重锚到正确的一侧再挂：宁可止损位挪一点，
        # 也绝不允许仓位裸奔。Gate 4.5 已经用预计成交价拦过一遍，能走到
        # 这里说明当时没算准（取不到现价、或成交价偏离更大），必须再兜一次。
        _stop_problem = next(
            (
                problem
                for kind, _px, _q, problem in plans
                if kind == PROTECT_STOP_LOSS and problem
            ),
            "",
        )
        if _stop_problem:
            _fixed_stop = self._reanchor_stop_price(
                position_side=position_side,
                plan_entry=self._entry_price(decision, 0.0),
                stop_price=decision.get(
                    "stop_loss_price", decision.get("stop_loss")
                ),
                fill_price=entry_price,
            )
            if _fixed_stop > 0:
                logger.warning(
                    "自动交易：%s 成交价 %s 已越过原止损（%s）—— "
                    "按原风险距离把止损重锚到 %s 后照常挂出"
                    "（绝不允许仓位裸奔）",
                    venue_symbol,
                    format_decimal(entry_price),
                    _stop_problem,
                    format_decimal(_fixed_stop),
                )
                plans = plan_protections(
                    position_side=position_side,
                    entry_price=entry_price,
                    stop_loss=_fixed_stop,
                    take_profit_1=decision.get("take_profit_price"),
                    take_profit_2=decision.get("take_profit_price_2"),
                    total_qty=qty,
                    tp1_fraction=self.tp1_fraction,
                )
        # tdMode 用持仓自己的 mgnMode（见 ``_held_position_detail`` 的说明）；
        # 查不到时传 None，让客户端退回实例默认值。
        #
        # 母单已随单附带止损时（attachAlgoOrds，成交瞬间由交易所激活）不能再
        # 补挂一条固定张数的止损：两条会并存成「一仓两个止损」，
        # 而 ``place_protections`` 见到两条同向止损会判成「价位不匹配」把两条
        # 一起撤掉再重挂，中间留出无保护窗口（2026-12-15 实盘：attach 腿
        # 4186505597375229953 与补挂腿 4186505134860939270 同时挂在 ETH 仓上）。
        # 只有加仓（本仓已比这笔成交大）才需要按新均价重建止损，那时 attach
        # 腿只覆盖本次成交量、必须换掉。
        place_plans: tuple = plans
        if attach_covers_stop and held_qty <= fill_qty + 1e-9:
            place_plans = tuple(p for p in plans if p[0] != PROTECT_STOP_LOSS)
            logger.info(
                "自动交易：%s 止损已随母单附带，本次只补挂止盈（不重复挂止损）",
                venue_symbol,
            )
        orders: tuple[ProtectionOrder, ...] = ()
        if place_plans:
            try:
                orders = client.place_protections(
                    venue_symbol,
                    position_side=position_side,
                    plans=place_plans,
                    market_type=self.market_type,
                    margin_mode=held_mode or None,
                )
            except Exception as exc:  # noqa: BLE001 — 绝不能让保护单拖垮开仓
                logger.exception("自动交易：挂保护单异常")
                return tuple(
                    ProtectionOrder(
                        kind=kind,
                        trigger_price=round(to_float(price, 0.0), 8),
                        qty=round(to_float(leg_qty, 0.0), 8),
                        message=f"挂保护单异常: {exc}",
                    )
                    for kind, price, leg_qty, _problem in plans
                )
            orders = tuple(orders or ())
        # 记下这一仓的原始止损 / 总张数：TP1 成交后靠它判断「已经减仓」。
        self._remember_breakeven_baseline(
            venue_symbol=venue_symbol,
            position_side=position_side,
            entry_price=entry_price,
            qty=qty,
            plans=plans,
        )
        for order in orders:
            if order.ok:
                logger.info("自动交易：%s %s", venue_symbol, order.describe())
            else:
                logger.warning("自动交易：%s %s", venue_symbol, order.describe())
        return orders

    # ── TP1 后保本止损（2026-11-28）─────────────────────────────────────────

    def _tick_size(self, client: Any, venue_symbol: str) -> float:
        """取合约最小价格变动；取不到返回 0（对齐函数会原样返回）。"""
        rules_fn = getattr(client, "_instrument_rules", None)
        if not callable(rules_fn):
            return 0.0
        try:
            rules = rules_fn(venue_symbol, "SWAP")
        except Exception as exc:  # noqa: BLE001 — 取规则失败只影响对齐精度
            logger.debug("AutoTrader：取 %s 合约规则失败: %s", venue_symbol, exc)
            return 0.0
        if not isinstance(rules, Mapping):
            return 0.0
        return to_float(rules.get("tick"), 0.0)

    def _remember_breakeven_baseline(
        self,
        *,
        venue_symbol: str,
        position_side: str,
        entry_price: float,
        qty: float,
        plans: Any,
    ) -> None:
        """把这一仓的「原始止损 + 总张数」记进状态文件，供 TP1 成交后比对。

        plans 是 plan_protections 的形状 (kind, trigger_price, qty, problem)；
        带 problem 的腿本来就挂不出去，不参与判断。写失败只 debug ——
        记不下基线最多是「这一轮不保本」，绝不能让开仓流程变脆。
        """
        if not self.move_stop_to_breakeven:
            return
        stop_px = 0.0
        tp1_qty = 0.0
        for kind, price, leg_qty, problem in plans or ():
            if str(problem or "").strip():
                continue
            if kind == PROTECT_STOP_LOSS and stop_px <= 0:
                stop_px = to_float(price, 0.0)
            elif kind == PROTECT_TAKE_PROFIT_1:
                tp1_qty = to_float(leg_qty, 0.0)
        if stop_px <= 0 or to_float(qty, 0.0) <= 0 or to_float(entry_price, 0.0) <= 0:
            return
        try:
            path = breakeven_rules.default_state_path()
            state = breakeven_rules.load_state(path)
            key = breakeven_rules.upsert_baseline(
                state,
                symbol=venue_symbol,
                position_side=position_side,
                entry_price=entry_price,
                total_qty=qty,
                stop_price=stop_px,
                tp1_qty=tp1_qty,
                now=time.time(),
            )
            breakeven_rules.save_state(state, path)
            logger.info(
                "自动交易：%s 记录保本基线（键 %s，原始止损 %s，总张数 %s）",
                venue_symbol,
                key,
                format_decimal(stop_px),
                format_decimal(qty),
            )
        except Exception as exc:  # noqa: BLE001 — 记录失败不影响主链路
            logger.debug("AutoTrader：记录保本基线失败: %s", exc)

    def sync_protection_breakeven(self, symbol: str) -> tuple[bool, str]:
        """TP1 成交后，把剩余仓位那条止损抬到保本价（绝不抛异常、绝不开仓）。

        判断全在 pa_agent.trading.breakeven.decide 里（纯逻辑、有单测），
        这里只负责取交易所的真实状态并执行：持仓 → 基线比对 → 在挂止损 →
        现价 → 调 place_protections（价位不一致时它自己撤旧重建，已经是
        保本价时它自己跳过，所以调用是幂等的）。

        失败时会把止损回滚到原来的价位，避免出现「旧止损被撤掉、新止损
        没挂上」的裸奔窗口。返回 (是否改动, 说明)。
        """
        if not self.move_stop_to_breakeven:
            return False, ""
        client = self._client()
        if client is None:
            return False, ""
        venue_symbol = self._symbol_for_venue(symbol)
        if not venue_symbol:
            return False, ""
        path = breakeven_rules.default_state_path()
        try:
            state = breakeven_rules.load_state(path)
            ok, _msg, positions = (
                client.list_positions()
                if callable(getattr(client, "list_positions", None))
                else (False, "", [])
            )
            if not ok:
                return False, ""
            held: dict[str, Any] | None = None
            side = POSITION_LONG
            for item in positions or ():
                if not isinstance(item, dict):
                    continue
                if not self._position_matches(str(item.get("symbol") or ""), venue_symbol):
                    continue
                if to_float(item.get("size"), 0.0) <= 0:
                    continue
                held = item
                side = normalize_position_side(
                    str(item.get("position_side") or POSITION_LONG)
                )
                break
            if held is None:
                # 仓位已经不在：清掉基线，避免下次开仓时把旧记录当成新仓。
                changed = breakeven_rules.drop_position(state, venue_symbol, POSITION_LONG)
                changed = (
                    breakeven_rules.drop_position(state, venue_symbol, POSITION_SHORT)
                    or changed
                )
                if changed:
                    breakeven_rules.save_state(state, path)
                return False, ""
            key = breakeven_rules.state_key(venue_symbol, side)
            record = state.get(key)
            if not isinstance(record, dict):
                return False, ""
            algo_fn = getattr(client, "list_algo_orders", None)
            if not callable(algo_fn):
                # Binance 侧没有条件单查询接口（换 venue 前必修），这里直接跳过。
                return False, ""
            algo_ok, _algo_msg, rows = algo_fn(venue_symbol)
            if not algo_ok:
                logger.debug("AutoTrader：%s 查在挂条件单失败，跳过保本检查", venue_symbol)
                return False, ""
            stop_rows = [
                r
                for r in (rows or ())
                if isinstance(r, dict) and str(r.get("slTriggerPx") or "").strip()
            ]
            last_price = 0.0
            try:
                last_price = float(client.last_price(venue_symbol))
            except Exception as exc:  # noqa: BLE001 — 取价失败就当「这一轮先不动」
                logger.debug("AutoTrader：%s 取现价失败: %s", venue_symbol, exc)
            decision = breakeven_rules.decide(
                record,
                size=to_float(held.get("size"), 0.0),
                entry_price=to_float(held.get("entry_price"), 0.0),
                stop_rows=stop_rows,
                last_price=last_price,
                tick=self._tick_size(client, venue_symbol),
            )
            if str(decision.get("action")) != breakeven_rules.ACTION_MOVE:
                logger.debug(
                    "AutoTrader：%s 保本检查不动手（%s）",
                    venue_symbol,
                    decision.get("reason"),
                )
                return False, ""
            target_px = to_float(decision.get("target_price"), 0.0)
            qty = to_float(held.get("size"), 0.0)
            if target_px <= 0 or qty <= 0:
                return False, ""
            old_px = to_float(record.get("stop_price"), 0.0)
            mode = str(held.get("margin_mode") or "").strip().lower() or None
            plans = [(PROTECT_STOP_LOSS, target_px, qty, "")]
            orders = client.place_protections(
                venue_symbol,
                position_side=side,
                plans=plans,
                market_type=self.market_type,
                margin_mode=mode,
                replace_on_mismatch=True,
            )
            moved = bool(orders) and bool(orders[0].ok)
            if moved:
                record["stop_price"] = target_px
                record["updated_at"] = time.time()
                state[key] = record
                breakeven_rules.save_state(state, path)
                message = (
                    f"{venue_symbol} TP1 已成交，止损已移到保本价 "
                    f"{format_decimal(target_px)}"
                )
                logger.info("自动交易：%s", message)
                return True, message
            fail_msg = orders[0].message if orders else "没有返回保护单结果"
            restored = False
            if old_px > 0:
                try:
                    rollback = client.place_protections(
                        venue_symbol,
                        position_side=side,
                        plans=[(PROTECT_STOP_LOSS, old_px, qty, "")],
                        market_type=self.market_type,
                        margin_mode=mode,
                        replace_on_mismatch=True,
                    )
                    restored = bool(rollback) and bool(rollback[0].ok)
                except Exception as exc:  # noqa: BLE001 — 回滚失败要显式告警
                    logger.warning("自动交易：%s 回滚保本改动异常: %s", venue_symbol, exc)
            message = (
                f"{venue_symbol} 保本止损没挂上（{fail_msg}）"
                + (f"，已回滚到原止损 {format_decimal(old_px)}" if restored else "，请人工核对止损")
            )
            logger.warning("自动交易：%s", message)
            return False, message
        except Exception as exc:  # noqa: BLE001 — 巡检绝不影响主循环
            logger.warning("自动交易：保本止损检查失败（%s）: %s", venue_symbol, exc)
            return False, ""

    @staticmethod
    def _looks_like_symbol(neutral: str) -> bool:
        """``BTCUSDT`` 这种「≥5 位大写字母数字」才认为是交易对。"""
        return bool(_SYMBOL_RE.match(neutral or ""))

    def resume_pending_trigger(self) -> tuple[bool, str]:
        """遍历所有未结案的委托，逐笔补挂保护单。

        每轮重新判定：上一轮留下的「裸奔告警」不能无条件沿用，否则仓位
        已经平掉、或者保护单已在别的路径补齐之后，守护进程还会每 120 秒
        推一次同样的告警（2026-11-17 审计 P1-4）。返回签名保持
        (handled, message)，已有调用方不需要改。
        """
        try:
            pendings = self._pending_triggers()
            self.last_resume_failure = None
            if not pendings:
                # 没有待办了：把按订单累积的计数一并清掉，避免内存里
                # 长期留着一堆早已结案的 order_id。
                self._resume_unknown_counts.clear()
                self._resume_fail_counts.clear()
                self._resume_flat_counts.clear()
                return False, ""
            handled_any = False
            messages: list[str] = []
            for pending in pendings[:_RESUME_MAX_PENDING]:
                handled, message = self._resume_one_pending(pending)
                if handled:
                    handled_any = True
                if message:
                    messages.append(message)
            return handled_any, "；".join(messages)
        except Exception as exc:  # noqa: BLE001 — 补偿逻辑绝不能影响主循环
            logger.warning("AutoTrader 补挂保护单失败: %s", exc)
            return False, ""

    def _resume_one_pending(self, pending: dict[str, Any]) -> tuple[bool, str]:
        """检查上一条「突破单计划委托」是否已触发，触发则补挂保护单。

        背景：计划委托挂上去时还没有持仓，当时的保护单价位已经写进
        `trade_records/auto_orders.jsonl` 的 `protection_plan` 字段
        （盘中改不动，也不依赖进程内存）。但**触发成交是交易所侧的异步动作**，
        本程序可能在那一刻正忙着分析别的、或者已经重启——
        这个函数就是那个补偿点：由调用方每轮轮询调用一次。

        返回 `(handled, message)`：`handled=False` 表示「这笔没有补挂成功」。
        绝不抛异常，也不撤单、不平仓。单笔逻辑，由 resume_pending_trigger()
        遍历所有未结案委托后逐笔调用。
        """
        try:
            neutral = self._neutral_symbol(pending.get("symbol", ""))
            if not neutral:
                return False, ""
            # 失败计数的键：同一条 pending 记录（order_id 相同）算同一件事。
            order_key = str(pending.get("order_id") or "") or str(
                pending.get("ts") or ""
            )
            plans = pending.get("protection_plan") or []
            if not plans:
                self._mark_trigger_resumed(pending, "no-plan")
                return False, ""

            client = self._client()
            if client is None:
                return False, ""

            venue_symbol = self._symbol_for_venue(neutral)

            # ── 第一道闸门：这笔单自己成交了吗 ──────────────────────────
            # 只看「账户里有没有同 symbol 的持仓」远远不够。2026-11-17 事故：
            # 一笔 buy 限价单一直 state=live、accFillSz=0，而账户里早有一笔
            # 方向相反的空头仓位；补偿逻辑把它当成了本单成交，拿多单的保护
            # 计划去给空头挂单 —— 止损 1800.63 低于现价、止盈 1832.69 高于
            # 现价，三条腿全被拒（51277/51278），三次后落 gave-up。结果：
            # 那笔多单日后真成交时会**永远**没人补挂保护单。
            # 所以必须先按 order_id 回查这笔订单本身的成交状态；没成交就只等，
            # 不挂单、也不计失败次数（等多久都不算错）。
            order_id_text = str(pending.get("order_id") or "")
            # 突破单（计划委托）的 order_id 是交易所侧的**条件单 id**，
            # GET /api/v5/trade/order 查不到它（51603）；触发后真正的成交单
            # 是另起的一个 ordId。这类记录只能靠「持仓出现且方向一致」判断，
            # 否则会白等 3 轮，触发后 6 分钟里完全没有保护单。
            only_position_evidence = bool(
                pending.get("pending_trigger") and not pending.get("pending_fill")
            )
            order_fill = (
                None
                if only_position_evidence
                else self._pending_order_fill(client, venue_symbol, order_id_text)
            )
            # 只有**交易所确认成交**才允许往下走。查不到 ≠ 已成交：
            # 2026-11-17 04:10 那笔 buy 限价单（1816.42，现价 1823）从没成交，
            # 查单失败后旧逻辑退回「看持仓」，把账户里上一笔多头（0.55 张）
            # 当成它成交，按旧仓均价 1816.66 补挂了三条保护单 —— 止盈 1824.14
            # 5 秒后就把**旧仓**平了，钉钉还推了「已成交」回报。
            fill_confirmed = False
            if order_fill is not None and not bool(order_fill.get("known", True)):
                unknown_count = self._resume_unknown_counts.get(order_key, 0) + 1
                self._resume_unknown_counts[order_key] = unknown_count
                if unknown_count < _RESUME_UNKNOWN_LIMIT:
                    logger.warning(
                        "自动交易：%s 无法确认委托 %s 的成交状态（第 %d/%d 次），"
                        "本轮不挂保护单，下轮再查",
                        venue_symbol,
                        order_id_text,
                        unknown_count,
                        _RESUME_UNKNOWN_LIMIT,
                    )
                    return False, ""
                # 连续查不到：退回「看持仓」兜底，但 fill_confirmed 保持 False，
                # 成交回报会改发「未确认成交」的核对提示，绝不宣称已成交。
                logger.warning(
                    "自动交易：%s 连续 %d 次查不到委托 %s 的成交状态，"
                    "改按当前持仓判断（不宣称已成交）",
                    venue_symbol,
                    unknown_count,
                    order_id_text,
                )
            elif order_fill is not None:
                self._resume_unknown_counts.pop(order_key, None)
                fill_state = str(order_fill.get("state") or "")
                fill_sz = to_float(order_fill.get("fill_sz"), 0.0)
                if not self._order_is_filled(fill_state, fill_sz):
                    if fill_state.strip().lower() in _CLOSED_ORDER_STATES:
                        # 撤单 / 过期且一笔都没成交 → 这笔委托永远不会成交，
                        # 没必要每轮再查一次；落终态标记，补偿链路收工。
                        self._mark_trigger_resumed(pending, "order-closed")
                        logger.info(
                            "自动交易：%s 委托 %s 已结束（state=%s，无成交），"
                            "不再等待补挂",
                            venue_symbol,
                            pending.get("order_id", ""),
                            fill_state,
                        )
                        return False, ""
                    logger.debug(
                        "自动交易：%s 委托 %s 尚未成交（state=%s fillSz=%s），继续等待",
                        venue_symbol,
                        pending.get("order_id", ""),
                        fill_state or "—",
                        format_decimal(fill_sz) or "0",
                    )
                    return False, ""
                # 交易所确认成交：只有这种状态才允许挂保护单 / 发成交回报。
                fill_confirmed = True

            pos_ok, _pos_msg, positions = (
                client.list_positions()
                if hasattr(client, "list_positions")
                else (False, "", [])
            )
            if not pos_ok:
                return False, ""
            # ── 第二道闸门：方向以「这笔订单自己」为准 ──────────────────
            # 优先级：订单自己的 side（buy→long / sell→short）＞ 交易所持仓
            # 方向 ＞ 流水里的 position_side。持仓方向只在这笔单确实对应那个
            # 仓时才可用 —— 否则就是把别人的仓位当成自己的，挂上去必被拒。
            order_side = self._order_position_side(pending)
            held = 0.0
            fill_price = 0.0
            held_symbol = venue_symbol
            held_side = ""
            held_margin_mode = ""
            held_opened_at = 0.0
            other_side = ""
            # 持仓返回的是交易所原始 id（OKX 是 ``ETH-USDT-SWAP``），
            # 而 _symbol_for_venue 只给到 ``ETH-USDT``，不能直接 == 比较。
            for item in positions:
                raw_symbol = str(item.get("symbol", "") or "")
                if not self._position_matches(raw_symbol, venue_symbol):
                    continue
                side_norm = self._position_side_of(item)
                # 方向对不上 = 账户里的**别的仓**（例如本单是 buy 多单，
                # 而持仓是上一笔留下的空头）。绝不能拿它的方向/数量去挂
                # 本单的保护单：价位与方向矛盾时交易所会整条拒绝。
                if order_side and side_norm and side_norm != order_side:
                    other_side = side_norm
                    continue
                # 用持仓自己的 instId（OKX 是 ETH-USDT-SWAP）去挂保护单，
                # 而不是推导出来的 ETH-USDT —— 后者是现货 id，会挂错市场。
                held_symbol = raw_symbol or venue_symbol
                held = to_float(item.get("size"), 0.0)
                # 实际成交均价：决策价只是触发价，用它做几何校验会误判。
                fill_price = to_float(item.get("entry_price"), 0.0)
                held_side = side_norm
                held_margin_mode = str(item.get("margin_mode") or "")
                held_opened_at = to_float(item.get("opened_at"), 0.0)
                break
            # 条件单（计划委托）没有可回查的成交单：order_id 是 algoId，
            # GET /trade/order 查不到。只能用持仓当证据 —— 但「有持仓」本身
            # 不是证据，账户里可能本来就有同方向的旧仓。见 _trigger_position_evidence。
            if only_position_evidence and held > 0:
                evidence = self._trigger_position_evidence(
                    pending, held, fill_price, held_opened_at
                )
                if evidence:
                    fill_confirmed = True
                else:
                    unknown_count = self._resume_unknown_counts.get(order_key, 0) + 1
                    self._resume_unknown_counts[order_key] = unknown_count
                    if unknown_count < _RESUME_UNKNOWN_LIMIT:
                        logger.warning(
                            "自动交易：%s 触发单 %s 的持仓无法与这条记录对应（第 %d/%d 次），本轮不挂保护单",
                            venue_symbol,
                            order_id_text or "—",
                            unknown_count,
                            _RESUME_UNKNOWN_LIMIT,
                        )
                        return False, ""
                    logger.warning(
                        "自动交易：%s 连续 %d 次无法把持仓对应到触发单 %s，改按当前持仓补挂（不宣称已成交）",
                        venue_symbol,
                        unknown_count,
                        order_id_text or "—",
                    )
            if held <= 0:
                if order_side and other_side:
                    # 只观察到方向相反的持仓：说明本单还没成交（或成交后
                    # 已平掉）。等它自己的仓出现，不挂单、不计失败次数。
                    logger.warning(
                        "自动交易：%s 委托 %s 方向为 %s，但交易所只有 %s 持仓"
                        "（不是这笔单开的仓），先不挂保护单",
                        venue_symbol,
                        pending.get("order_id", ""),
                        order_side,
                        other_side,
                    )
                # 成交已确认、却连续多轮看不到对应持仓 = 这个仓已经平掉
                # （止损/止盈/手工），保护单没有意义；再查下去只是每轮白打
                # 交易所。落终态，别让一笔早已平掉的仓位永远留在待办里。
                if fill_confirmed:
                    flat = self._resume_flat_counts.get(order_key, 0) + 1
                    self._resume_flat_counts[order_key] = flat
                    if flat >= _RESUME_FLAT_LIMIT:
                        self._resume_flat_counts.pop(order_key, None)
                        self._resume_unknown_counts.pop(order_key, None)
                        self._mark_trigger_resumed(pending, "position-closed")
                        logger.info(
                            "自动交易：%s 委托 %s 已成交但连续 %d 轮无持仓，"
                            "保护单不再需要，结案",
                            venue_symbol,
                            pending.get("order_id", ""),
                            flat,
                        )
                    return False, ""
                # 成交状态一直确认不了、记录又放得太久 = 陈旧待办
                # （2026-11-19：11-17 05:34 的旧单成交未确认，每 120 秒重查
                # 一次交易所、每次重试都推一条钉钉，一直吵到 22:37 才结案）。
                # 超过 TTL 落 expired 终态，不再重试。
                age_h = self._pending_age_hours(pending)
                ttl_h = _pending_ttl_hours()
                if ttl_h > 0 and age_h >= ttl_h:
                    self._resume_fail_counts.pop(order_key, None)
                    self._resume_unknown_counts.pop(order_key, None)
                    self._mark_trigger_resumed(pending, "expired")
                    logger.warning(
                        "自动交易：%s 委托 %s 已搁置 %.1f 小时仍无法确认成交、"
                        "账户也没有对应持仓，结案不再重试",
                        venue_symbol,
                        pending.get("order_id", ""),
                        age_h,
                    )
                    return False, ""
                # 还没成交（或者已经手动平掉）→ 什么都不做
                return False, ""

            position_side = (
                order_side
                or held_side
                or str(pending.get("position_side") or POSITION_LONG)
            )
            if fill_price <= 0:
                fill_price = to_float(pending.get("trigger_price"), 0.0)
            if fill_price <= 0 and order_fill is not None:
                # 持仓还没回填均价时，用订单自己的 avgPx 兜底。
                fill_price = to_float(order_fill.get("avg_px"), 0.0)

            tuple_plans = [
                (
                    PENDING_KIND_ALIASES.get(str(p.get("kind")), str(p.get("kind"))),
                    to_float(p.get("trigger_price"), 0.0),
                    to_float(p.get("qty"), 0.0),
                    str(p.get("problem") or ""),
                )
                for p in plans
                if isinstance(p, dict)
            ]
            # 母单随单附带止损时（attach_sent>0），止损已在成交瞬间由交易所
            # 激活，补挂计划里的那条止损必须去掉 —— 否则它与 attach 腿并存成
            # 一仓两个止损，而 ``place_protections`` 见两条同向止损会判成
            # 「价位不匹配」把两条一起撤掉重挂，中间留出无保护窗口
            # （2026-12-15 实盘：ETH 仓上 attach 腿 4186505597375229953 与补挂
            # 腿 4186505134860939270 同时挂着）。基线仍按原计划记，保本止损
            # 要知道这一仓的原始止损价。
            attach_stop_px = 0.0
            baseline_plans = tuple_plans
            if int(to_float(pending.get("attach_sent"), 0.0)) > 0:
                attach_stop_px = next(
                    (p[1] for p in tuple_plans if p[0] == PROTECT_STOP_LOSS and not p[3]),
                    0.0,
                )
                tuple_plans = [p for p in tuple_plans if p[0] != PROTECT_STOP_LOSS]
                logger.info(
                    "自动交易：%s 止损已随母单附带（%s），补挂只补止盈腿",
                    held_symbol,
                    format_decimal(attach_stop_px) or "—",
                )
            # tdMode 必须与这个仓真实使用的保证金模式一致。实例默认值来自
            # settings.json / PA_DAEMON_MARGIN_MODE，与「这个仓当初怎么开的」
            # 未必相同：2026-11-17 线上持仓是 cross，程序发 isolated，OKX
            # 直接回 51023 Position doesn't exist，三条腿全挂不上。
            # 持仓自己报的 mgnMode 是唯一可靠来源，拿不到才退回实例默认值。
            held_margin_mode = str(held_margin_mode or "").strip().lower()
            if held_margin_mode not in (MARGIN_ISOLATED, MARGIN_CROSS):
                held_margin_mode = ""
            protections = (
                client.place_protections(
                    held_symbol,
                    position_side=position_side,
                    plans=tuple_plans,
                    market_type=self.market_type,
                    # 补偿场景（成交后才补挂）：场上不应已有保护单，
                    # 若真有也说明是别的路径挂的，不该在这里撤别人的单。
                    replace_on_mismatch=False,
                    margin_mode=held_margin_mode or None,
                )
                if tuple_plans
                else []
            )
            if attach_stop_px > 0:
                protections = [
                    ProtectionOrder(
                        kind=PROTECT_STOP_LOSS,
                        ok=True,
                        trigger_price=round(attach_stop_px, 8),
                        qty=round(to_float(held, 0.0), 8),
                        message="随母单附带（attachAlgoOrds），成交瞬间生效",
                    )
                ] + list(protections)
            # 补偿路径同样要记基线：这一仓是从流水的 protection_plan 补挂的，
            # 之后 TP1 成交一样要把剩余腿的止损抬到保本。
            self._remember_breakeven_baseline(
                venue_symbol=held_symbol,
                position_side=position_side,
                entry_price=fill_price,
                qty=held,
                plans=baseline_plans,
            )
            total = len(protections)
            ok_count = sum(1 for o in protections if o.ok)
            # 计划本身就有问题的腿（缺价 / 方向矛盾）永远挂不上，把它算进
            # 「缺腿」只会白重试三次再误报 gave-up，这里先扣掉。
            deliverable = total - sum(
                1 for _k, _p, _q, _pb in tuple_plans if str(_pb or "").strip()
            )
            logger.info(
                "自动交易：%s（%s 持仓 %s，成交均价 %s），补挂保护单 %d/%d 条",
                (
                    "限价单已成交"
                    if pending.get("pending_fill")
                    else "突破单已触发"
                )
                if fill_confirmed
                else "按当前持仓补挂（本单成交未确认）",
                held_symbol, format_decimal(held), format_decimal(fill_price),
                ok_count, total,
            )
            if total <= 0 or ok_count <= 0:
                # 一条都没挂上 = 仓位仍在裸奔。**绝不能**落 trigger-resumed
                # 标记：那会让 _last_pending_trigger() 把这单当成「已补挂」，
                # 之后每轮都不再重试，仓位永远没有止损（2026-11-16 事故：
                # 3/3 全失败也被标记 resumed，事后只是靠人工发现）。
                attempts = self._resume_fail_counts.get(order_key, 0) + 1
                self._resume_fail_counts[order_key] = attempts
                if attempts >= _RESUME_MAX_ATTEMPTS:
                    # 连续失败达到上限：放弃自动重试并标记，避免无限打接口
                    # （每次都要查持仓 + 下单，失败通常是权限/参数问题）。
                    # 保留失败明细给上层推告警，别静默吞掉。
                    # 走到 gave-up 之前已经确认过订单成交，所以这里是终态。
                    self._mark_trigger_resumed(
                        pending, "gave-up", protections, fill_confirmed=fill_confirmed
                    )
                    self.last_resume_failure = self._resume_failure_payload(
                        pending,
                        pending.get("symbol", ""),
                        held_symbol,
                        position_side,
                        fill_price,
                        held,
                        protections,
                        attempts,
                        final=True,
                    )
                    logger.error(
                        "自动交易：%s 保护单连续 %d 次全部挂失败，已放弃自动重试"
                        "（仓位裸奔，请立即人工挂止损/止盈）",
                        held_symbol,
                        attempts,
                    )
                    return False, ""
                self.last_resume_failure = self._resume_failure_payload(
                    pending,
                    pending.get("symbol", ""),
                    held_symbol,
                    position_side,
                    fill_price,
                    held,
                    protections,
                    attempts,
                    final=False,
                )
                logger.warning(
                    "自动交易：%s 保护单 0/%d 条挂上（第 %d/%d 次），"
                    "下一轮继续重试",
                    held_symbol,
                    total,
                    attempts,
                    _RESUME_MAX_ATTEMPTS,
                )
                return False, ""
            # 只挂上一部分腿 = 这个仓位仍然缺保护，**不能**落终态标记。
            # 2026-11-17 线上事故：多头新仓要挂 1808.70 的止损，场上还挂着
            # 上一笔的 1809.18，旧逻辑回一句「同价位已有止损条件单在场」
            # 就把止损腿记成 ok=True，于是 2/3 条被当成「补挂成功」落了
            # trigger-resumed —— _last_pending_trigger() 从此认为这单已处理，
            # 真正成交时止损永远补不上（用户当场看到「新成交的单子又没有
            # 止盈止损」）。缺腿必须和全失败一样继续重试，并推告警。
            if ok_count < deliverable:
                attempts = self._resume_fail_counts.get(order_key, 0) + 1
                self._resume_fail_counts[order_key] = attempts
                final = attempts >= _RESUME_MAX_ATTEMPTS
                self.last_resume_failure = self._resume_failure_payload(
                    pending,
                    pending.get("symbol", ""),
                    held_symbol,
                    position_side,
                    fill_price,
                    held,
                    protections,
                    attempts,
                    final=final,
                )
                if final:
                    self._mark_trigger_resumed(
                        pending, "gave-up", protections, fill_confirmed=fill_confirmed
                    )
                    logger.error(
                        "自动交易：%s 保护单连续 %d 次只挂上 %d/%d 条，"
                        "已放弃自动重试（仓位保护不完整，请立即人工补挂）",
                        held_symbol,
                        attempts,
                        ok_count,
                        total,
                    )
                else:
                    logger.warning(
                        "自动交易：%s 保护单只挂上 %d/%d 条（第 %d/%d 次），"
                        "缺的腿下一轮继续补",
                        held_symbol,
                        ok_count,
                        total,
                        attempts,
                        _RESUME_MAX_ATTEMPTS,
                    )
                return False, ""
            # 全部腿都在场 → 记一次成功，清掉失败计数与待报警状态
            self._resume_fail_counts.pop(order_key, None)
            self._resume_flat_counts.pop(order_key, None)
            self.last_resume_failure = None
            self._mark_trigger_resumed(
                pending,
                "resumed",
                protections,
                fill_confirmed=fill_confirmed,
            )
            # 留一份本次补挂的明细给上层做通知（返回值签名保持不变，
            # 已有 7 处调用方按 (handled, message) 解包）。
            self.last_resume_report = {
                "symbol": held_symbol,
                "position_side": position_side,
                "entry_price": fill_price,
                "qty": held,
                "protections": tuple(protections),
                "ok_count": ok_count,
                #: 这笔委托是否**已被交易所确认成交**。False 时上层只能发
                #: 「保护单已补挂、未确认成交」的核对提示，不能发成交回报。
                "fill_confirmed": fill_confirmed,
                "trigger_price": to_float(pending.get("trigger_price"), 0.0),
                "order_id": str(pending.get("order_id") or ""),
                "executed_at": str(pending.get("ts") or ""),
                "notional_usdt": to_float(pending.get("notional_usdt"), 0.0),
                "margin_usdt": to_float(pending.get("margin_usdt"), 0.0),
                "market_type": str(pending.get("market_type") or self.market_type),
                "margin_mode": str(pending.get("margin_mode") or self.margin_mode),
                "leverage": int(to_float(pending.get("leverage"), self.leverage)),
                "order_type": str(pending.get("order_type") or ORDER_TYPE_TRIGGER),
            }
            return True, f"补挂保护单 {ok_count}/{len(protections)} 条"
        except Exception as exc:  # noqa: BLE001 — 补偿逻辑绝不能影响主循环
            logger.warning("AutoTrader 补挂保护单失败: %s", exc)
            return False, ""

    @staticmethod
    def _position_matches(position_symbol: str, venue_symbol: str) -> bool:
        """持仓的 instId 是否属于这个交易对。

        OKX 合约的 instId 是 ``ETH-USDT-SWAP``，现货是 ``ETH-USDT``，
        而 ``_symbol_for_venue`` 只产出 ``ETH-USDT``；Binance 两者相同。
        所以按「前缀 + 分隔符」比较，避免把 ``ETH-USDT`` 误判成 ``ETH-USDTX``。
        """
        left = (position_symbol or "").strip().upper()
        right = (venue_symbol or "").strip().upper()
        if not left or not right:
            return False
        if left == right:
            return True
        return left.startswith(right + "-")

    @staticmethod
    def _order_position_side(pending: Mapping[str, Any]) -> str:
        """订单自己的方向（``buy`` → long，``sell`` → short）。

        为什么以订单为准：``side`` 是这笔委托的固有属性，不会被账户里别的
        仓位污染。2026-11-17 事故里正是「账户里有一笔方向相反的老仓」，
        让补偿逻辑把多单的止损（低于现价）当成空头止损去挂，交易所直接
        报 51278 拒绝；三次失败后落 gave-up，多单真成交时反而没人补挂。
        """
        raw = str(pending.get("side") or "").strip().lower()
        if raw in ("buy", "b", "long", "open_long"):
            return POSITION_LONG
        if raw in ("sell", "s", "short", "open_short"):
            return POSITION_SHORT
        return ""

    @staticmethod
    def _position_side_of(item: Mapping[str, Any]) -> str:
        """持仓行的方向；``net`` 这类「没有方向」的取值返回空串。

        不能用 ``normalize_position_side`` 直接判：它对 ``net`` / None 都会
        回落成 long，会把「信息缺失」误当成「做多持仓」，从而永远匹配不上
        空单自己的仓。
        """
        raw = str(item.get("position_side") or "").strip().lower()
        if raw in _NEUTRAL_SIDE_WORDS:
            return ""
        return normalize_position_side(raw)

    @staticmethod
    def _order_is_filled(state: str, fill_sz: float) -> bool:
        """交易所回报是否代表「已经有成交、有仓可挂保护单」。

        ``fill_sz > 0`` 是硬证据：即使 state 已经是 canceled（分批成交后被撤），
        那部分仓位也是真实存在的，必须照常补挂。没有成交数量时只信
        ``state == "filled"`` —— 宁可多等一轮，也不能在还没成交时去挂
        保护单（交易所侧没有持仓，三条腿必然全被拒）。
        """
        state_l = str(state or "").strip().lower()
        if fill_sz > 0:
            return state_l in _FILLED_ORDER_STATES or state_l in _CLOSED_ORDER_STATES
        return state_l == "filled"

    def _trigger_position_evidence(
        self,
        pending: Mapping[str, Any],
        held: float,
        entry_price: float,
        opened_at: float = 0.0,
    ) -> bool:
        """触发单（计划委托）只能靠持仓当证据 —— 但持仓必须**对得上**。

        2026-11-17 审计（P0-3）：旧代码是「方向一致且持仓 > 0 就算这笔单
        成交了」。账户里本来就有一笔同方向旧仓时，这个判据立刻成立 ——
        于是旧仓被当成新仓，保护单挂到旧仓上（止盈五秒就把旧仓平了），
        而新仓成交后没有任何人补挂保护单。

        这里只承认两种能对上的证据：

        * **持仓开仓时间**（``opened_at``，交易所给的毫秒/秒时间戳）不早于
          这条记录写下的时间——说明这个仓是在挂出触发单之后才出现的；
        * 拿不到时间时退一步：**持仓均价落在触发价附近**（与记录里的
          ``trigger_price`` 相差不超过 ``_TRIGGER_PRICE_TOLERANCE_PCT``）。

        两样都拿不到（老流水没有 trigger_price、交易所不回 uTime）时
        返回 False，让调用方按「无法确认」处理：宁可多等两轮，也不要把
        别人的仓当自己的成交。
        """
        recorded_ts = self._record_timestamp(pending.get("ts"))
        if recorded_ts > 0 and opened_at > 0:
            # 交易所时间戳可能是秒或毫秒，统一到秒比较。
            opened_s = opened_at / 1000.0 if opened_at > 1e11 else opened_at
            if opened_s + 1.0 >= recorded_ts:
                return True
            logger.warning(
                "自动交易：%s 当前持仓开仓于 %s，早于本记录 %s —— 这不是本单开的仓",
                pending.get("symbol", ""),
                datetime.fromtimestamp(opened_s, tz=timezone.utc).isoformat(
                    timespec="seconds"
                ),
                pending.get("ts", ""),
            )
            return False
        trigger_price = to_float(pending.get("trigger_price"), 0.0)
        if trigger_price > 0 and entry_price > 0:
            diff_pct = abs(entry_price - trigger_price) / trigger_price * 100.0
            return diff_pct <= _TRIGGER_PRICE_TOLERANCE_PCT
        return False

    @staticmethod
    def _record_timestamp(value: Any) -> float:
        """流水里的 ``ts``（ISO 字符串）→ epoch 秒；解析不了返回 0。"""
        text = to_text(value).strip()
        if not text:
            return 0.0
        try:
            return datetime.fromisoformat(text).timestamp()
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _pending_age_hours(cls, pending: Mapping[str, Any]) -> float:
        """这条 pending 记录写下多久了（小时）；时间读不出来按 0 处理。"""
        ts = cls._record_timestamp(pending.get("ts"))
        if ts <= 0:
            return 0.0
        return max(0.0, datetime.now(timezone.utc).timestamp() - ts) / 3600.0

    def _pending_order_fill(
        self, client: Any, venue_symbol: str, order_id: str
    ) -> dict[str, Any] | None:
        """回查**这笔委托自己**的成交状态。

        返回 ``{"state": str, "fill_sz": float, "avg_px": float, "known": bool}``。
        ``known=False`` 表示「这次查不到」（网络失败 / 刚挂上交易所还没回单）——
        调用方**绝不能**把它当成已成交，只能等下一轮或退回「看持仓」兜底。
        客户端没有查单方法时（Binance 等）才返回 ``None``，让旧行为继续生效。
        """
        if not order_id:
            return None
        query = getattr(client, "_order_fill_info", None)
        if not callable(query):
            return None
        info: Any = None
        try:
            info = query(venue_symbol, order_id)
        except Exception as exc:  # noqa: BLE001 — 查单失败绝不能拖垮补挂
            logger.debug("自动交易：查询委托 %s 成交状态失败：%s", order_id, exc)
        state = ""
        fill_sz = 0.0
        avg_px = 0.0
        if isinstance(info, dict):
            state = str(info.get("state") or "").strip().lower()
            fill_sz = to_float(info.get("fill_sz"), 0.0)
            avg_px = to_float(info.get("avg_px"), 0.0)
        return {
            "state": state,
            "fill_sz": fill_sz,
            "avg_px": avg_px,
            # 查不到（网络失败 / 刚挂上交易所还没回单）时 known=False，
            # 调用方据此「等一轮」或「按持仓兜底但不宣称成交」。
            "known": bool(state) or fill_sz > 0,
        }

    def _pending_triggers(self) -> list[dict[str, Any]]:
        """所有「已挂出但还没补挂完」的委托记录，新的在前。

        2026-11-19 线上事故：旧实现（只返回最新一条 pending）在
        11-19 01:03 那笔触发单补挂完成后，把 11-18 22:06 挂出的另一笔
        限价单永久忽略了 —— 它 12:01 成交后仓位一直裸奔。同一账户里
        可能同时挂着多笔尚未成交的委托，补偿链路必须逐笔结案。
        """
        try:
            path = Path(os.path.abspath(self.log_path))
            if not path.exists():
                return []
            file_stat = path.stat()
            # 缓存键带尾部指纹：Windows mtime 只有毫秒分辨率，
            # 同长同 mtime 的改写会被旧缓存吞掉（测试实测）。
            cache_key = (
                file_stat.st_mtime_ns,
                file_stat.st_size,
                _log_tail_digest(path, file_stat.st_size),
            )
            cached = self._pending_scan_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        window = lines if len(lines) <= _PENDING_SCAN_LIMIT else lines[-_PENDING_SCAN_LIMIT:]
        resolved: set[str] = set()
        found: list[dict[str, Any]] = []
        seen: set[str] = set()
        for line in reversed(window):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "trigger-resumed":
                oid = str(item.get("order_id") or "")
                status = str(item.get("status") or "")
                # 旧版 gave-up 行没有 fill_confirmed：不算终态，继续观察。
                if status == "gave-up" and not item.get("fill_confirmed"):
                    continue
                # partial = 只挂上一部分腿，仓位仍缺保护，不算结案。
                if status == "partial":
                    continue
                if oid:
                    resolved.add(oid)
                continue
            if not (item.get("pending_trigger") or item.get("pending_fill")):
                continue
            key = str(item.get("order_id") or "") or str(item.get("ts") or "")
            if key in seen:
                continue
            seen.add(key)
            found.append(item)
        out = [
            item
            for item in found
            if (str(item.get("order_id") or "") or str(item.get("ts") or "")) not in resolved
        ]
        self._pending_scan_cache = (cache_key, out)
        return out

    def _last_pending_trigger(self) -> dict[str, Any] | None:
        """最新一条「还没补挂完」的记录（只关心有没有待办的调用方用）。"""
        pendings = self._pending_triggers()
        return pendings[0] if pendings else None

    def pending_watch_active(self) -> bool:
        """最近是否有一笔「已挂出但还没成交 / 还没补挂」的单子（C 方案用）。

        守护进程据此把补偿检查从 120 秒收紧到 5 秒：限价单从成交到挂上
        保护单的窗口越短越好，但没必要为了一笔几小时前的陈单一直高频查。
        记录时间读不出来时按「需要盯」处理（宁可多查几轮）。纯读，不抛异常。
        """
        try:
            pending = self._last_pending_trigger()
            if not pending:
                return False
            ts = self._record_timestamp(pending.get("ts"))
            if ts <= 0:
                return True
            # 用 datetime 而不是 time.time()：本模块没导 time，少一个名字就少
            # 一个「被 except 吞掉、永远判 False」的坑。
            return (datetime.now(timezone.utc).timestamp() - ts) <= _PENDING_WATCH_WINDOW_S
        except Exception:  # noqa: BLE001
            return False

    def _mark_trigger_resumed(
        self,
        pending: dict[str, Any],
        status: str,
        protections: Any = None,
        *,
        fill_confirmed: bool = False,
    ) -> None:
        """在 JSONL 末尾追加一条「已补挂」记录（不改原行，保持流水不可变）。"""
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": "trigger-resumed",
            "status": status,
            "venue": self.venue,
            "symbol": pending.get("symbol", ""),
            "order_id": pending.get("order_id", ""),
            "trigger_resumed": True,
            # 「当时是否已确认这笔订单成交」：只有确认过成交的 gave-up 才是
            # 终态。旧版记录没有这个字段，说明当时还没做成交校验，可能是
            # 误警（2026-11-17 事故），必须允许补偿链路重新观察。
            "fill_confirmed": bool(fill_confirmed),
        }
        if protections is not None:
            record["protections"] = [
                {
                    "kind": o.kind,
                    "ok": o.ok,
                    "trigger_price": o.trigger_price,
                    "qty": o.qty,
                    "order_id": o.order_id,
                    "message": o.message,
                }
                for o in protections
            ]
        self._log_record(record)

    def _resume_failure_payload(
        self,
        pending: dict[str, Any],
        symbol: str,
        venue_symbol: str,
        position_side: str,
        entry_price: float,
        qty: float,
        protections: Any,
        attempts: int,
        *,
        final: bool,
    ) -> dict[str, Any]:
        """把「保护单一条都没挂上」的现场整理成一个 dict 交给通知层。

        为什么需要它：2026-11-16 线上事故里，限价单成交后三条保护单全被
        交易所拒掉（51023 Position doesn't exist 等），程序照样写了
        trigger-resumed 并当成功返回，钉钉一条消息都没有——仓位裸奔
        近 10 分钟才靠人肉看盘发现。补偿失败必须是一个能推出去的事件，
        而不只是一行 WARNING 日志。

        只读，不写盘、不下单：真正的流水记录由 _mark_trigger_resumed 负责；
        这里只是给上层（守护进程 -> 钉钉）一份可读的失败明细。
        """
        reasons: list[str] = []
        items: list[dict[str, Any]] = []
        for item in protections or ():
            kind = str(getattr(item, "kind", "") or "")
            ok = bool(getattr(item, "ok", False))
            message = str(getattr(item, "message", "") or "").strip()
            items.append(
                {
                    "kind": kind,
                    "ok": ok,
                    "trigger_price": getattr(item, "trigger_price", 0.0),
                    "qty": getattr(item, "qty", 0.0),
                    "message": message,
                }
            )
            if not ok:
                label = protection_label(kind)
                reasons.append(f"{label}: {message}" if message else label)
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": "protection-failed",
            "venue": self.venue,
            "symbol": symbol or str(pending.get("symbol") or ""),
            "venue_symbol": venue_symbol,
            "order_id": str(pending.get("order_id") or ""),
            "position_side": position_side,
            "entry_price": entry_price,
            "qty": qty,
            "protections": tuple(items),
            "total": len(items),
            "reasons": reasons,
            "attempts": attempts,
            "first": attempts <= 1,
            "final": bool(final),
            "market_type": self.market_type,
            "margin_mode": self.margin_mode,
        }

    def close(self) -> None:
        """释放底层 HTTP 连接（可重复调用）。"""
        if self._trader is not None:
            try:
                self._trader.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("AutoTrader close failed: %s", exc)
            finally:
                self._trader = None

    # ── 日志 / 计数 ───────────────────────────────────────────────────────────

    def _apply_atr_stop(
        self,
        decision: Mapping[str, Any],
        atr: float | None,
        last_price: float | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Gate 4.4：把止损放宽到 max(模型止损, k×ATR14)，TP 按原 RR 同比外扩。

        只放宽、绝不收紧；任何一环取不到（无 ATR / 缺价 / 止损为 0）都原样返回，
        并在 note 里写明原因 —— 绝不让一个缺失指标挡住整笔下单。
        """
        out = dict(decision)
        atr_v = to_float(atr, 0.0)
        if not math.isfinite(atr_v) or atr_v <= 0:
            return out, {"atr_stop": "skipped:no-atr"}
        entry = self._entry_price(out, last_price)
        sl = to_float(out.get("stop_loss_price"), 0.0)
        tp = to_float(out.get("take_profit_price"), 0.0)
        if entry <= 0 or sl <= 0 or tp <= 0:
            return out, {"atr_stop": "skipped:missing-price"}
        old = abs(entry - sl)
        if old <= 1e-12:
            return out, {"atr_stop": "skipped:zero-stop"}

        want = self.stop_atr_mult * atr_v
        cap_parts: list[float] = []
        if self.atr_stop_max_mult > 0:
            cap_parts.append(self.atr_stop_max_mult * atr_v)
        if self.atr_stop_max_pct > 0:
            cap_parts.append(self.atr_stop_max_pct * entry)
        cap = min(cap_parts) if cap_parts else want
        # 关键：cap 只能限制「放宽后的距离」，绝不能把止损收紧到原距离以内。
        new = max(old, min(want, cap))
        if new <= old + 1e-12:
            return out, {
                "atr_stop": "kept:model-wider",
                "atr14": round(atr_v, 8),
                "sl_atr_ratio": round(old / atr_v, 4),
            }

        short = sl > entry
        sign = 1.0 if short else -1.0
        rr = abs(tp - entry) / old
        scale = old / new
        out["stop_loss_price"] = entry + sign * new
        out.pop("stop_loss", None)
        out["take_profit_price"] = entry + (tp - entry) * (new / old)
        tp2 = to_float(out.get("take_profit_price_2"), 0.0)
        if tp2 > 0:
            out["take_profit_price_2"] = entry + (tp2 - entry) * (new / old)
        if self.atr_stop_risk_normalize:
            self._atr_size_scale = scale
        return out, {
            "atr_stop": "widened",
            "atr14": round(atr_v, 8),
            "sl_dist_old": round(old, 8),
            "sl_dist_new": round(new, 8),
            "atr_cap_hit": bool(want > cap + 1e-12),
            "plan_rr": round(rr, 3),
            "atr_size_scale": round(
                scale if self.atr_stop_risk_normalize else 1.0, 3
            ),
        }

    def _planned_metrics(
        self,
        decision: dict[str, Any],
        *,
        atr: float | None,
        last_price: float | None,
    ) -> dict[str, Any]:
        """P0.3：把「决策当时」的计划度量摊平进流水（只读，不参与判断）。

        为什么要在这里写：离线归因只能拿成交价反推止损距离，还要靠
        「建仓前 240 分钟内最近一条决策」这种启发式去配订单 —— 100 条持仓
        里能配上 48 笔。写在这里以后，一条流水自带当时的入场/止损/止盈、
        止损距离、SL/ATR、计划盈亏比，配对与反推都省掉。

        约定：取不到的一律写 0（不写 null），下游按 0 = 未知处理；
        risk_usdt / risk_pct_of_notional 要等规模算出来，由
        _fill_risk_metrics 在 finish() 里补。
        """
        d = decision if isinstance(decision, dict) else {}
        entry = to_float(d.get("entry_price"), 0.0) or to_float(last_price, 0.0)
        sl = to_float(d.get("stop_loss_price", d.get("stop_loss")), 0.0)
        tp1 = to_float(d.get("take_profit_price"), 0.0)
        tp2 = to_float(d.get("take_profit_price_2"), 0.0)
        sl_dist = abs(entry - sl) if entry > 0 and sl > 0 else 0.0
        rr = (abs(tp1 - entry) / sl_dist) if (tp1 > 0 and sl_dist > 0) else 0.0
        atr_v = to_float(atr, 0.0)
        return {
            "entry_price_planned": entry,
            "stop_loss_price": sl,
            "take_profit_price": tp1,
            "take_profit_price_2": tp2,
            "sl_distance": round(sl_dist, 8),
            "atr_at_signal": round(atr_v, 8) if atr_v > 0 else 0.0,
            "sl_atr_ratio": (
                round(sl_dist / atr_v, 4) if (atr_v > 0 and sl_dist > 0) else 0.0
            ),
            "planned_rr": round(rr, 4),
            "confidence": _parse_confidence(d) or 0,
            "risk_usdt": 0.0,
            "risk_pct_of_notional": 0.0,
        }

    @staticmethod
    def _fill_risk_metrics(record: dict[str, Any]) -> None:
        """用最终名义把止损风险折算成 USDT（名义 × 止损距离占比）。

        不乘 ctVal：名义本身就是「张数 × ctVal × 价」，用价格占比折算
        对现货/合约都成立，也不会因品种面值不同而算错。
        """
        entry = to_float(record.get("entry_price_planned"), 0.0)
        notional = to_float(record.get("notional_usdt"), 0.0)
        sl_dist = to_float(record.get("sl_distance"), 0.0)
        if entry > 0 and notional > 0 and sl_dist > 0:
            frac = min(sl_dist / entry, 1.0)
            record["risk_usdt"] = round(frac * notional, 4)
            record["risk_pct_of_notional"] = round(frac * 100.0, 3)

    def _log_record(self, record: dict[str, Any]) -> None:
        """Append one JSON line; never raises.

        走 :func:`pa_agent.util.filelock.append_line`：加跨进程锁并 ``fsync``。
        自动下单流水是「谁在什么时候开了什么仓」的唯一凭据，
        GUI 与守护进程同时运行时不能出现两行交织的半截 JSON。
        """
        try:
            path = os.path.abspath(self.log_path)
            line = json.dumps(record, ensure_ascii=False, default=str)
            filelock.append_line(path, line)
        except Exception as exc:  # noqa: BLE001 — 日志失败不影响交易流程
            logger.warning("AutoTrader 写日志失败（%s）: %s", self.log_path, exc)

    # ── 同向未成交挂单去重（撤旧挂新） ─────────────────────────────────────

    def _cancel_same_side_pendings(
        self,
        client: Any,
        venue_symbol: str,
        side: str,
        position_side: str,
        symbol: str,
    ) -> tuple[list[str], str]:
        """撤掉同向未成交的普通挂单，返回 (已撤 ordId 列表, 错误文本)。

        为什么需要：Gate 链只有「同向持仓拦截」，没有「同向挂单去重」。
        2026-11-21 19:05 与 19:34 两轮分析各挂一笔 buy long 限价单
        （1635.08 / 1632.63，价差 0.15%，各 200 USDT = 上限）。价格一旦跌到
        1635 附近两笔会接连成交，名义直接翻倍到 400 USDT。

        边界（刻意保守）：
        - 只处理普通挂单（orders-pending）。计划委托是 algo 单，走
          order-algo-pending，不在这里动。
        - 只撤 accFillSz == 0 的整单。已部分成交的撤掉会留下没人管的裸仓，
          只告警不撤。
        - 跳过 reduceOnly（平仓单，不是开仓意图）与 posSide 不一致的腿。
        - 查询失败重试一次仍失败、或任一撤单失败 → 返回错误文本，调用方
          必须放弃本次开仓：无法确认是否叠加时，宁可错过一次信号，也不能
          把名义翻倍。
        """
        if not self.dedupe_pending_orders:
            return [], ""
        lister = getattr(client, "list_open_orders", None)
        canceller = getattr(client, "cancel_order", None)
        if not callable(lister) or not callable(canceller):
            return [], ""
        want = str(side or "").strip().lower()
        if want not in ("buy", "sell"):
            return [], ""

        orders: list[dict[str, Any]] | None = None
        last_error = ""
        for _attempt in (1, 2):
            result = None
            try:
                result = lister(venue_symbol)
            except Exception as exc:  # noqa: BLE001 — 查询失败不能抛
                last_error = str(exc)
                continue
            if result is None or not getattr(result, "ok", False):
                last_error = (
                    str(getattr(result, "message", "") or "")
                    or "查询未成交挂单失败"
                )
                continue
            raw = getattr(result, "raw", None)
            rows = raw.get("orders") if isinstance(raw, dict) else None
            orders = [row for row in (rows or ()) if isinstance(row, dict)]
            break
        if orders is None:
            return [], last_error or "查询未成交挂单失败"

        cancelled: list[str] = []
        for order in orders:
            if str(order.get("side") or "").strip().lower() != want:
                continue
            if str(order.get("reduceOnly") or "").strip().lower() in ("true", "1"):
                continue
            order_pos = str(order.get("posSide") or "").strip().lower()
            if position_side and order_pos and order_pos != position_side:
                continue
            oid = str(order.get("ordId") or "")
            if not oid:
                continue
            filled = to_float(order.get("accFillSz"), 0.0)
            if filled > 0:
                logger.warning(
                    "自动交易：同向旧挂单 %s 已部分成交 %s 张，不撤"
                    "（撤掉会留下无人管理的仓位），本次新单若成交名义会叠加，"
                    "请人工确认",
                    oid,
                    format_decimal(filled),
                )
                continue
            cancel_result = None
            try:
                cancel_result = canceller(venue_symbol, oid)
            except Exception as exc:  # noqa: BLE001 — 撤单异常按失败处理
                return cancelled, f"撤单异常（{oid}）：{exc}"
            if cancel_result is None or not getattr(cancel_result, "ok", False):
                message = str(getattr(cancel_result, "message", "") or "") or "撤单失败"
                return cancelled, f"撤单失败（{oid}）：{message}"
            cancelled.append(oid)
            self._mark_order_superseded(oid, symbol, order)
            logger.info(
                "自动交易：已撤掉同向未成交旧挂单 %s（%s %s @ %s），改为挂新单",
                oid,
                want,
                venue_symbol,
                format_decimal(to_float(order.get("px"), 0.0)),
            )
        return cancelled, ""

    def _mark_order_superseded(
        self, order_id: str, symbol: str, order: Mapping[str, Any]
    ) -> None:
        """给被撤掉的旧挂单落一条终态流水，避免补偿链路一直盯着它。

        _pending_triggers() 认 kind=trigger-resumed 且 status 不是 partial /
        gave-up 的记录为结案；这里用 order-closed（撤单且零成交），语义与
        「过期/撤单结案」一致，不会再触发任何补挂动作。
        """
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": "trigger-resumed",
            "status": "order-closed",
            "venue": self.venue,
            "symbol": str(symbol or ""),
            "order_id": str(order_id or ""),
            "trigger_resumed": True,
            "fill_confirmed": False,
            "superseded": True,
            "cancelled_price": to_float(order.get("px"), 0.0),
            "message": "同向未成交挂单被新一轮信号取代（撤旧挂新，零成交）",
        }
        self._log_record(record)

    def _open_position_symbols(self) -> set[str] | None:
        """当前持有非零仓位的品种集合（neutral 形式）；查询失败返回 None。

        2026-11-25 新增，给 Gate 5.5 用。返回 None 而不是空集合，是为了让调用方
        区分「真的没仓位」和「查不到仓位」—— 后者必须拒绝开仓。
        """
        client = self._client()
        if client is None:
            return None
        lister = getattr(client, "list_positions", None)
        if not callable(lister):
            logger.warning("AutoTrader: %s 客户端没有 list_positions，按未知处理", self.venue)
            return None
        try:
            ok, msg, positions = lister()
        except Exception as exc:  # noqa: BLE001 — 查询异常不能把开仓流程带崩
            logger.warning("AutoTrader: 查询持仓异常（%s）", exc)
            return None
        if not ok:
            logger.warning("AutoTrader: 查询持仓失败（%s）", msg)
            return None
        held: set[str] = set()
        for item in positions or ():
            if not isinstance(item, dict):
                continue
            if to_float(item.get("size"), 0.0) == 0.0:
                continue
            neutral = self._neutral_symbol(item.get("symbol"))
            if neutral:
                held.add(neutral)
        return held

    def _count_today_orders(self) -> int:
        """Count today's executed (non-dry-run) records in the log file.

        兼容两类历史行：新增的 ``order_status`` 字段缺失时回落到
        ``executed``/``dry_run`` 两个老字段判断（老文件照常可读）。
        """
        try:
            path = os.path.abspath(self.log_path)
            if not os.path.isfile(path):
                return 0
            today = datetime.now(timezone.utc).astimezone().date()
            count = 0
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or not line.startswith("{"):
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:  # noqa: BLE001
                        continue
                    if not isinstance(item, dict):
                        continue
                    status = str(item.get("order_status", "") or "")
                    if status:
                        if status in (_STATUS_DRY_RUN, _STATUS_SKIPPED, _STATUS_REJECTED):
                            continue
                    else:
                        if item.get("dry_run"):
                            continue
                        if not item.get("executed"):
                            continue
                    ts = str(item.get("ts", "") or "")
                    if len(ts) >= 10:
                        if ts[:10] != today.isoformat():
                            continue
                    count += 1
            return count
        except Exception as exc:  # noqa: BLE001
            logger.warning("AutoTrader 读取历史订单失败: %s", exc)
            return 0

    # ── 决策 → 下单参数 ───────────────────────────────────────────────────────

    @staticmethod
    def _notional_from_decision(decision: Mapping[str, Any]) -> float:
        """Best-effort intended notional in USDT (``0`` when unstated)."""
        for key in (
            "notional_usdt",
            "position_size_usdt",
            "order_notional_usdt",
            "amount_usdt",
        ):
            value = to_float(decision.get(key), 0.0)
            if value > 0:
                return value
        return 0.0

    @staticmethod
    def _entry_price(decision: Mapping[str, Any], last_price: float | None) -> float:
        """Limit price from the decision, else the caller's last price."""
        for key in ("entry_price", "limit_price", "price"):
            value = to_float(decision.get(key), 0.0)
            if value > 0:
                return value
        return to_float(last_price, 0.0)

    def _resolve_position_side(self, side: str) -> str:
        """本次下单对应的持仓方向，**以下单方向为准**。

        2026-11-17 自检（O6）：旧实现优先返回面板配置的 ``self.position_side``。
        面板配的是「做多」而本次决策做空时，流水里会记成 long；补偿链路
        ``resume_pending_trigger()`` 正是按这行给新仓挂保护单，方向一反，
        止损/止盈全挂到反向，OKX 回 51280 / 51279 拒单，仓位裸奔。
        面板方向与本次下单不一致时只告警，绝不拿它当持仓方向。
        """
        derived = POSITION_SHORT if side == "SELL" else POSITION_LONG
        if self.position_side and self.position_side != derived:
            logger.warning(
                "自动交易：面板配置方向 %s 与本次决策方向 %s 不一致，"
                "流水按实际下单方向记录（保护单方向以真实持仓为准）",
                self.position_side,
                derived,
            )
        return derived

    @staticmethod
    def _order_status(outcome: "AutoTradeOutcome", result: TradeResult | None) -> str:
        """Map an outcome to one of the five ``order_status`` values."""
        if outcome.dry_run:
            return _STATUS_DRY_RUN
        if not outcome.executed:
            return _STATUS_REJECTED if result is not None else _STATUS_SKIPPED
        if result is not None:
            raw_status = ""
            try:
                raw_status = str((result.raw or {}).get("status", "") or "").upper()
            except Exception:  # noqa: BLE001 — raw 可能是任意对象
                raw_status = ""
            if raw_status and raw_status != "FILLED":
                return _STATUS_PENDING
        return _STATUS_FILLED

    # ── 主流程 ────────────────────────────────────────────────────────────────

    def evaluate(
        self,
        decision: dict,
        *,
        symbol: str,
        timeframe: str,
        last_price: float | None = None,
        atr: float | None = None,
    ) -> AutoTradeOutcome:
        """串行化的下单入口（同一实例同一时刻只允许一次评估）。

        真正的风控链在 :meth:`_evaluate`。这里只负责加一把非阻塞锁：
        抢不到锁说明另一次评估正在下单，直接返回 ``busy`` —— 绝不排队，
        也绝不并发。2026-11-17 审计发现 ``_evaluate`` 全函数没有任何锁，
        「查当日次数 → 下单 → 写流水」三步之间可以被另一个线程插入，
        结果两边都认为「还没到上限」，同一根 K 线开出两单。
        """
        if not self._order_lock.acquire(blocking=False):
            logger.warning(
                "自动交易：上一次下单评估还没结束，本轮跳过（%s %s）",
                symbol,
                timeframe,
            )
            return AutoTradeOutcome(
                executed=False,
                dry_run=self.dry_run,
                reason="busy: 已有一次下单评估在进行中，本轮跳过",
            )
        try:
            return self._evaluate(
                decision,
                symbol=symbol,
                timeframe=timeframe,
                last_price=last_price,
                atr=atr,
            )
        finally:
            self._order_lock.release()

    def _evaluate(
        self,
        decision: dict,
        *,
        symbol: str,
        timeframe: str,
        last_price: float | None = None,
        atr: float | None = None,
    ) -> AutoTradeOutcome:
        """Run the gate chain and (unless dry-run) submit one order.

        永远不会抛异常：任何内部错误都降级成 ``executed=False`` 的结果。
        """
        # Gate 4.4 — ATR 倍数止损：先改写几何，再走 Gate 4.5 / 4.6。
        # 0 = 关闭；_atr_size_scale 留给后面的名义计算做风险归一。
        self._atr_size_scale = 1.0
        atr_note: dict[str, Any] = {}
        if self.stop_atr_mult > 0:
            decision, atr_note = self._apply_atr_stop(decision, atr, last_price)
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "venue": self.venue,
            "symbol": str(symbol or ""),
            "timeframe": str(timeframe or ""),
            "dry_run": self.dry_run,
            "executed": False,
            "reason": "",
            "order_id": "",
            "side": "",
            "order_type": "",
            "qty": 0.0,
            "price": 0.0,
            "message": "",
            # ── 下单参数面板快照（新增字段，老字段保持不变） ──
            "market_type": self.market_type,
            "leverage": self.leverage,
            "margin_usdt": 0.0,
            "notional_usdt": 0.0,
            # 兜底方向：真正的方向要等 Gate 9/10 算出 notional/qty 之后才能
            # 确定（见下面 record["position_side"] = position_side 那一行）。
            # 早期拒单分支（Gate 1~8）根本没算方向，这里只能给面板默认值。
            "position_side": self.position_side or POSITION_LONG,
            "margin_mode": self.margin_mode,
            "order_status": _STATUS_SKIPPED,
            # ── P0.3 计划度量（只记录，不参与任何 Gate 判断；取不到给 0） ──
            **self._planned_metrics(decision, atr=atr, last_price=last_price),
            **atr_note,
        }

        def finish(outcome: AutoTradeOutcome, message: str = "") -> AutoTradeOutcome:
            result = outcome.result
            record["executed"] = outcome.executed
            record["reason"] = outcome.reason
            record["message"] = message or (result.message if result else "")
            if result is not None:
                record["order_id"] = result.order_id
                record["side"] = result.side
                record["order_type"] = result.order_type
                record["qty"] = result.qty
                record["price"] = result.price
            record["leverage"] = outcome.leverage
            record["margin_usdt"] = outcome.margin_usdt
            record["notional_usdt"] = outcome.notional_usdt
            record["order_status"] = self._order_status(outcome, result)
            self._fill_risk_metrics(record)
            self._log_record(record)
            return outcome

        try:
            # Gate 1 — 功能开关
            if not self.enabled:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="disabled: 自动下单未启用（enabled=False）",
                    )
                )

            if not isinstance(decision, dict):
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="no-order: 决策不是字典",
                    )
                )

            # Gate 2 — 置信度
            confidence = _parse_confidence(decision)
            if confidence is None:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="low-confidence: 决策缺少 trade_confidence",
                    )
                )
            if confidence < self.min_confidence:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=(
                            f"low-confidence: trade_confidence={confidence} "
                            f"< min_confidence={self.min_confidence}"
                        ),
                    )
                )

            # Gate 3 — 是否存在下单意图
            order_type_cn = str(decision.get("order_type") or "").strip()
            side = _decide_side(decision)
            order_type = _decide_order_type(decision)
            if order_type_cn not in ORDER_OPPORTUNITY_TYPES or not order_type or not side:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=(
                            f"no-order: order_type={order_type_cn or '—'}, "
                            f"direction={decision.get('order_direction') or '—'}"
                        ),
                    )
                )

            # Gate 3.5 — 禁止逆势做多（2026-12-04）
            #
            # 依据 ETHUSDT 1h 439 根两阶段回放的机械执行回测：做多 88 笔合计
            # -38.8R（胜率 27%），而「顺 bearish 诊断做空」80 笔 +29.7R。方向与
            # 阶段一诊断不一致的多单是最大的单一亏损来源，所以在开仓前拦掉。
            # 只拦「做多」：做空方向在回测里整体为正（bearish 空 +29.7R），不在
            # 此处收紧；neutral 也按逆势处理（neutral 做多 40 笔 -20.9R）。
            if self.block_counter_trend_long and side == "BUY":
                _diag = _diagnosis_direction(decision)
                if _diag != "bullish":
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=(
                                "counter-trend-long: 逆势做多被禁止"
                                f"（诊断方向={_diag or '未知'}，仅 bullish 放行）"
                            ),
                        )
                    )

            # Gate 3.6 — 方向一致性（2026-12-04）
            #
            # 同一份 439 根回放里，neutral 方向的两格合计 -38.1R（neutral 做多
            # 40 笔 -20.9R、neutral 做空 56 笔 -17.2R），是 Gate 3.5 之后剩下的
            # 主要亏损来源；只有「bullish 做多 / bearish 做空」两格合计为正。
            # 所以开关打开时：neutral 一律不开仓，方向与诊断相反也不开仓；
            # 读不到诊断方向时 fail-closed 拒绝 —— 方向链路一旦断了，宁可整轮
            # 不开仓，也不要按「方向未知」去赌。
            if self.require_direction_consistency:
                _diag36 = _diagnosis_direction(decision)
                if _diag36 == "neutral":
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason="direction-inconsistent: 阶段一诊断方向为 neutral，不开仓（require_direction_consistency=True）",
                        )
                    )
                if _diag36 not in ("bearish", "bullish"):
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=f"direction-inconsistent: 读不到有效诊断方向（{_diag36 or '未知'}），不开仓",
                        )
                    )
                if (side == "BUY" and _diag36 != "bullish") or (
                    side == "SELL" and _diag36 != "bearish"
                ):
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=f"direction-inconsistent: 下单方向与诊断方向相反（{side} vs {_diag36}），不开仓",
                        )
                    )

            # Gate 4 — 止损（合约加杠杆时更严格，这里不做任何放宽）
            if self.require_stop_loss and not _has_stop_loss(decision):
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="no-stop-loss: 决策未给出有效 stop_loss_price（require_stop_loss=True）",
                    )
                )

            # Gate 4.5 — 保护单几何是否成立（有止损时无条件校验）
            #
            # 只在「挂保护单」这一步校验是不够的（2026-11-14 模拟盘实测）：
            # 做多却给了止损在上方、止盈在下方时，开仓照常成交，三条腿全被
            # 交易所拒掉 —— 仓位就这么裸奔了，而这恰恰是最该拦住的情况。
            # 所以在开仓之前就用同一套 plan_protections 判一次。
            if _has_stop_loss(decision):
                _probe_side = (
                    self._resolve_position_side(_decide_side(decision) or "BUY")
                    if self.market_type == MARKET_FUTURES
                    else POSITION_LONG
                )
                _probe_plan = self._entry_price(decision, last_price)
                if _probe_plan > 0:
                    _raw_stop = decision.get(
                        "stop_loss_price", decision.get("stop_loss")
                    )
                    _bad = self._protection_problems(
                        decision,
                        position_side=_probe_side,
                        entry_price=_probe_plan,
                    )
                    if _bad:
                        return finish(
                            AutoTradeOutcome(
                                executed=False,
                                dry_run=self.dry_run,
                                reason=(
                                    "invalid-protection: 止盈止损价位与开仓方向"
                                    "矛盾，开仓后保护单必然挂不上 —— "
                                    + "；".join(_bad)
                                ),
                            )
                        )

                    # 决策本身自洽之后，再看**实际会成交在哪个价**。
                    # 限价/突破单可能一发出就被现价穿掉（价格早就越过了
                    # 挂单价），此时止损会翻到成交价的另一侧、必然挂不上
                    # —— 2026-11-23 那次仓位裸奔 23 分钟就是这么来的。
                    # 取现价要花一次请求，所以只在「本来就会取价」时取：
                    # 试运行必须全程离线（绝不碰交易所），价差护栏关掉时
                    # 也要遵守「不取价」的既有契约 —— 这两种情况交给
                    # ``_place_protections`` 拿真实成交价兜底。
                    _probe_live = 0.0
                    if (
                        order_type in (ORDER_TYPE_LIMIT, ORDER_TYPE_TRIGGER)
                        and not self.dry_run
                        and self.max_price_deviation_pct > 0
                    ):
                        _probe_live = self._venue_reference_price(symbol, force=True)
                    _probe_price = self._expected_fill_price(
                        order_type, side, _probe_plan, _probe_live
                    )
                    if _probe_price > 0 and abs(_probe_price - _probe_plan) > 1e-12:
                        _reanchored = self._reanchor_stop_price(
                            position_side=_probe_side,
                            plan_entry=_probe_plan,
                            stop_price=_raw_stop,
                            fill_price=_probe_price,
                        )
                        if _reanchored > 0:
                            logger.warning(
                                "自动交易：%s 决策价 %s 但预计以 %s 成交 —— "
                                "止损按原风险距离重锚 %s → %s"
                                "（否则成交后止损会翻到入场价另一侧，挂不上）",
                                symbol,
                                format_decimal(_probe_plan),
                                format_decimal(_probe_price),
                                format_decimal(to_float(_raw_stop, 0.0)),
                                format_decimal(_reanchored),
                            )
                            decision = dict(decision)
                            decision["stop_loss_price"] = _reanchored
                            decision.pop("stop_loss", None)
                        _bad = self._protection_problems(
                            decision,
                            position_side=_probe_side,
                            entry_price=_probe_price,
                        )
                        if _bad:
                            return finish(
                                AutoTradeOutcome(
                                    executed=False,
                                    dry_run=self.dry_run,
                                    reason=(
                                        "invalid-protection: 按预计成交价 "
                                        f"{format_decimal(_probe_price)} 重算后"
                                        "保护单仍然挂不上 —— " + "；".join(_bad)
                                    ),
                                )
                            )

            # Gate 4.6 — 计划盈亏比（2026-11-26 新增）
            #
            # 回放 111 条历史决策（2026-11-14~11-26，串行单仓、150 USDT 名义、
            # 含 0.07% 手续费）显示：盈亏比卡在 1.0 的 60 条整体为负，把它提到
            # 1.2 后净额由 -5.23 转为 +2.40、回撤由 -14.31 收窄到 -3.88。
            # 这里只按决策自己给的 TP1/SL 判一次，不看后续成交价 —— 决策开了
            # 多宽的几何，就按多宽的门槛放行或拦下。
            # 缺价（没给 TP 或 SL）不算失败：Gate 4 只管止损，TP2 本就可选，
            # 拿不到目标价时按「无法评估」放行，交给后续保护单逻辑。
            if self.min_planned_rr > 0:
                _rr_entry = self._entry_price(decision, last_price)
                _rr_tp = to_float(decision.get("take_profit_price"), 0.0)
                _rr_sl = to_float(decision.get("stop_loss_price"), 0.0)
                _rr_span = abs(_rr_entry - _rr_sl)
                if _rr_entry > 0 and _rr_tp > 0 and _rr_sl > 0 and _rr_span > 1e-12:
                    _rr = abs(_rr_tp - _rr_entry) / _rr_span
                    if _rr + 1e-9 < self.min_planned_rr:
                        return finish(
                            AutoTradeOutcome(
                                executed=False,
                                dry_run=self.dry_run,
                                reason=(
                                    "min-plan-rr: 计划盈亏比 "
                                    f"{_rr:.2f} 低于 min_planned_rr="
                                    f"{self.min_planned_rr:g}，不下单"
                                ),
                            )
                        )

            # Gate 5 — 白名单
            neutral = self._neutral_symbol(symbol)
            if not neutral:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="invalid-symbol: 交易对为空",
                    )
                )
            if not self._looks_like_symbol(neutral):
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=f"invalid-symbol: {neutral!r} 不是有效交易对",
                    )
                )
            if self.allowed_symbols and neutral not in self.allowed_symbols:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=f"symbol-not-allowed: {neutral} 不在白名单 {list(self.allowed_symbols)}",
                    )
                )

            # Gate 5.5 — 同时持仓数量上限（2026-11-25）
            # max_open_positions 按「有持仓的品种数」计：客户要求 5 个品种最多同时
            # 挂 5 个仓位。0 = 关闭。试运行必须全程离线、连交易所都不查，所以
            # dry_run 时直接跳过 —— 否则试运行会因为没有真实凭据而误拒。
            if self.max_open_positions > 0 and not self.dry_run:
                held = self._open_position_symbols()
                if held is None:
                    # 查询失败按「未知」处理：宁可这一轮不开仓，也不要在一个
                    # 已经满仓的账户上继续加单。
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=(
                                "position-check-failed: 查询持仓失败，"
                                f"按未知处理并拒绝开仓（max_open_positions={self.max_open_positions}）"
                            ),
                        )
                    )
                if neutral in held:
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=(
                                f"position-exists: {neutral} 已有持仓，"
                                f"不再加仓（max_open_positions={self.max_open_positions}）"
                            ),
                        )
                    )
                if len(held) >= self.max_open_positions:
                    return finish(
                        AutoTradeOutcome(
                            executed=False,
                            dry_run=self.dry_run,
                            reason=(
                                f"position-limit: 已有 {len(held)} 个持仓"
                                f"（{','.join(sorted(held))}），达到上限 "
                                f"{self.max_open_positions}"
                            ),
                        )
                    )

            # Gate 6 — 当日次数
            today_count = self._count_today_orders()
            if self.max_daily_orders > 0 and today_count >= self.max_daily_orders:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=(
                            f"daily-limit: 今日已下单 {today_count} 笔，"
                            f"达到 max_daily_orders={self.max_daily_orders}"
                        ),
                    )
                )

            # Gate 7 — 名义金额上限（超额收敛，不拒绝）
            price = self._entry_price(decision, last_price)
            if price <= 0:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="no-price: 决策与 last_price 都没有可用价格",
                    )
                )

            # Gate 8 — 跨所价差保护
            # 分析用的行情可能来自另一家交易所（如 Binance 行情 + OKX 下单），
            # 决策价格与下单所真实价格偏离过大时，宁可不下单。
            #
            # 但「偏离」的语义只对**会立即成交的单**成立。限价单挂到现价的
            # 另一侧等回踩/等反弹、突破单等价格穿触发价，这两种差距是策略
            # 设计的一部分（见 _waits_for_price 的注释与 2026-11-15~16 的
            # 实测记录），用同一个百分比去卡等于变相禁止挂等待单 —— 所以
            # 等待单改看「挂单价离现价是否远到离谱」，以风险距离为尺子。
            venue_price = self._venue_reference_price(symbol)
            if self.max_price_deviation_pct > 0 and venue_price > 0:
                if _waits_for_price(order_type, side, price, venue_price):
                    stop_price = to_float(
                        decision.get(
                            "stop_loss_price", decision.get("stop_loss")
                        ),
                        0.0,
                    )
                    risk = abs(price - stop_price) if stop_price > 0 else 0.0
                    gap = abs(venue_price - price)
                    if risk > 0 and gap > risk * MAX_PENDING_STOP_MULT:
                        return finish(
                            AutoTradeOutcome(
                                executed=False,
                                dry_run=self.dry_run,
                                reason=(
                                    f"price-deviation-pending: 下单所 {self.venue} "
                                    f"最新价 {format_decimal(venue_price)} 与等待单"
                                    f"挂单价 {format_decimal(price)} 相差 "
                                    f"{format_decimal(gap)}，超过风险距离 "
                                    f"{format_decimal(risk)} 的 "
                                    f"{MAX_PENDING_STOP_MULT:g} 倍 —— 决策价可能已失效"
                                ),
                            )
                        )
                    logger.info(
                        "自动交易：%s 挂的是等待成交的 %s（挂 %s，现价 %s，"
                        "相差 %.2f%%），价差护栏不适用，改看风险距离 %.2f 倍上限",
                        symbol,
                        order_type,
                        format_decimal(price),
                        format_decimal(venue_price),
                        gap / price * 100.0 if price > 0 else 0.0,
                        MAX_PENDING_STOP_MULT,
                    )
                else:
                    deviation_pct = abs(venue_price - price) / price * 100.0
                    if deviation_pct > self.max_price_deviation_pct:
                        return finish(
                            AutoTradeOutcome(
                                executed=False,
                                dry_run=self.dry_run,
                                reason=(
                                    f"price-deviation: 下单所 {self.venue} 最新价 "
                                    f"{format_decimal(venue_price)} 与决策价 "
                                    f"{format_decimal(price)} 偏离 "
                                    f"{deviation_pct:.2f}% > "
                                    f"max_price_deviation_pct={self.max_price_deviation_pct}%"
                                ),
                            )
                        )

            is_futures = self.market_type == MARKET_FUTURES
            # 全仓（cross）没有「每单固定保证金」概念：保证金来自整个账户可用余额，
            # 所以必须忽略 margin_per_trade_usdt，只按决策给出的名义或单笔上限走。
            is_cross = is_futures and self.margin_mode == MARGIN_CROSS
            use_margin = is_futures and not is_cross and self.margin_per_trade_usdt > 0
            notional = self._notional_from_decision(decision)
            clamped = False
            _atr_size_scale = (
                self._atr_size_scale
                if self.atr_stop_risk_normalize and 0.0 < self._atr_size_scale < 1.0
                else 1.0
            )
            if use_margin:
                # 逐仓 + 面板填了「每单保证金」：名义 = 保证金 × 杠杆。
                # 但**仍然受 max_notional_usdt 封顶**：否则「每单保证金 100 ×
                # 125 倍」会算出 12500 USDT 的名义，配置里那个 15 USDT 的上限
                # 形同虚设（2026-11-14 自检 P1-2）。收敛后保证金同步反推，
                # 日志与实际占用保持一致。
                notional = self.margin_per_trade_usdt * float(self.leverage)
                if self.max_notional_usdt > 0 and notional > self.max_notional_usdt:
                    logger.warning(
                        "自动交易：逐仓名义金额 %.2f USDT（保证金 %.2f × %sx）"
                        "超过单笔上限 %.2f USDT，已收敛到上限",
                        notional,
                        self.margin_per_trade_usdt,
                        self.leverage,
                        self.max_notional_usdt,
                    )
                    notional = self.max_notional_usdt
                    clamped = True
            else:
                # 现货 / 全仓 / 无保证金：用决策名义，缺省落上限，再被上限收敛
                if notional <= 0:
                    notional = self.max_notional_usdt
                if self.max_notional_usdt > 0 and notional > self.max_notional_usdt:
                    notional = self.max_notional_usdt
                    clamped = True
            # ATR 风险归一：只缩名义，不缩止损；cross 也走这条。
            if _atr_size_scale < 1.0:
                notional *= _atr_size_scale
            if notional <= 0:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason="notional-invalid: 名义金额上限配置为 0，无法下单",
                    )
                )

            # Gate 8.5 — 杠杆夹取（金额收敛之后、dry-run 之前）
            # 编号沿用历史：Gate 8 已用于「跨所价差保护」，这里不重排
            # 其余 Gate 编号（审计 P1-8：此前两处都写成 Gate 8）。
            # 现货没有杠杆概念，强制 1；合约夹到 [1,125]
            leverage = clamp_leverage(self.leverage) if is_futures else 1
            # 全仓：保证金不由我们指定，由交易所按「名义 ÷ 杠杆」从账户扣，
            # 这里只给出「预计占用保证金」用于日志与历史记录展示。
            margin_usdt = notional / float(leverage) if leverage > 0 else notional
            if use_margin and not clamped:
                # 逐仓以面板保证金为准，避免夹取杠杆后出现浮点漂移；
                # 这里同步乘以 ATR 风险归一系数，不能把前面缩小的名义又还原。
                margin_usdt = self.margin_per_trade_usdt * _atr_size_scale
                notional = margin_usdt * float(leverage)
            # 被上限收敛过的情况不再回推：此时应保持不变式
            # 名义 ≤ max_notional_usdt，保证金 = 名义 ÷ 杠杆（由上面那行算出）。

            # 数量按**下单所的真实价**算，不是决策价。
            # 分析耗时几分钟，市价单成交价早已不是决策里的 entry_price：
            # 用 2000 算出来的数量拿到 2005 成交，名义金额就超了 0.25%，
            # 杠杆越高、金额越大，偏差越明显。
            # 限价单不受影响 —— 它的成交价不会高于（买入）/低于（卖出）限价。
            sizing_price = price
            if order_type == ORDER_TYPE_MARKET:
                sizing_market = self._venue_reference_price(symbol, force=True)
                if sizing_market > 0:
                    sizing_price = sizing_market
                else:
                    logger.warning(
                        "自动交易：取不到 %s 的实时价，数量仍按决策价 %s 换算"
                        "（成交价可能偏离，名义金额会有偏差）",
                        self.venue,
                        format_decimal(price),
                    )
            qty = notional / sizing_price
            venue_symbol = self._symbol_for_venue(neutral)
            order_price = (
                price
                if order_type in (ORDER_TYPE_LIMIT, ORDER_TYPE_TRIGGER)
                else None
            )
            position_side = self._resolve_position_side(side) if is_futures else POSITION_LONG
            # 流水里的方向必须是**本次决策**的方向。面板没指定方向时
            # （self.position_side 为空=跟随决策）上面初始化会落到
            # POSITION_LONG，于是做空的单子在流水里被记成 long；事后
            # resume_pending_trigger() 就是按这行去挂保护单的，方向一反，
            # 止损/止盈全部挂到反向，交易所直接拒绝（2026-11-16 线上事故）。
            record["position_side"] = position_side

            # 试运行也要展示「开仓后会挂哪几条保护单」，否则用户没法在
            # dry_run 阶段确认止盈止损价位是否会被正确提交。
            planned_protections = (
                plan_protections(
                    position_side=position_side,
                    entry_price=price,
                    stop_loss=decision.get("stop_loss_price", decision.get("stop_loss")),
                    take_profit_1=decision.get("take_profit_price"),
                    take_profit_2=decision.get("take_profit_price_2"),
                    total_qty=qty,
                    tp1_fraction=self.tp1_fraction,
                )
                if self.protect_after_entry
                else []
            )
            # 第 4 个元素是 problem（空串 = 这条腿可挂），只预览可挂的那几条
            protect_preview = "".join(
                f"，{protection_label(kind)}@{format_decimal(trigger)}"
                for kind, trigger, _leg_qty, problem in planned_protections
                if not problem
            )

            # Gate 9 — 试运行：不发单，但返回拟下单结果
            if self.dry_run:
                intended = TradeResult(
                    ok=True,
                    venue=self.venue,
                    order_id="",
                    symbol=venue_symbol,
                    side=side if self.venue == "binance" else side.lower(),
                    order_type=order_type if self.venue == "binance" else order_type.lower(),
                    qty=round(qty, 8),
                    price=round(price, 8),
                    message=(
                        f"[dry-run] 拟提交 {self.venue} "
                        f"{'合约' if is_futures else '现货'} {order_type} {side} "
                        f"{venue_symbol}，名义 ≈ {format_decimal(notional)} USDT"
                        + (
                            (
                                f"，{leverage}x 全仓，预计占用保证金 ≈ "
                                f"{format_decimal(margin_usdt)} USDT（由账户可用余额扣），方向 {position_side}"
                                if is_cross
                                else f"，{leverage}x {self.margin_mode}，保证金 ≈ "
                                f"{format_decimal(margin_usdt)} USDT，方向 {position_side}"
                            )
                            if is_futures
                            else ""
                        )
                        + ("（已收敛到 max_notional_usdt）" if clamped else "")
                        + (
                            f"；突破单将以计划委托挂出，触发价 {format_decimal(price)}，"
                            "触发后按市价成交"
                            if order_type == ORDER_TYPE_TRIGGER
                            else ""
                        )
                        + (
                            f"；开仓后将挂保护单{protect_preview}"
                            if protect_preview
                            else ""
                        )
                    ),
                    raw={
                        "notional_usdt": round(notional, 8),
                        "clamped": clamped,
                        "confidence": confidence,
                        "timeframe": str(timeframe or ""),
                        "stop_loss_price": to_float(
                            decision.get("stop_loss_price", decision.get("stop_loss")), 0.0
                        ),
                        "market_type": self.market_type,
                        "leverage": leverage,
                        "margin_usdt": round(margin_usdt, 8),
                        "position_side": position_side,
                        "margin_mode": self.margin_mode,
                    },
                    market_type=self.market_type,
                    leverage=leverage,
                    margin_usdt=round(margin_usdt, 8),
                    notional_usdt=round(notional, 8),
                    position_side=position_side,
                    margin_mode=self.margin_mode if is_futures else MARGIN_ISOLATED,
                )
                reason = "dry-run"
                if clamped:
                    reason = "dry-run (notional-clamped)"
                return finish(
                    AutoTradeOutcome(
                        executed=True,
                        dry_run=True,
                        reason=reason,
                        result=intended,
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    )
                )

            # Gate 10 — 真实下单
            client = self._client()
            if client is None:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=False,
                        reason=f"unsupported-venue: {self.venue}",
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    )
                )

            # A 方案：止损/止盈随母单一起提交，成交瞬间由交易所激活。
            # 只有合约的限价/市价母单支持（计划委托会被 OKX 51000 拒），
            # 且 attach 的计划必须与「成交后补挂」一致，否则宁可不带。
            attach_legs: list[tuple[str, float, float]] = []
            if (
                self.venue == "okx"
                and self.protect_after_entry
                and self.market_type == MARKET_FUTURES
                and order_type in (ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET)
            ):
                attach_legs = [
                    (kind, to_float(trigger, 0.0), to_float(leg_qty, 0.0))
                    for kind, trigger, leg_qty, problem in planned_protections
                    if not problem
                    and to_float(trigger, 0.0) > 0
                    and to_float(leg_qty, 0.0) > 0
                ]

            # Gate 10.5 — 同向未成交挂单撤旧挂新。
            # 撤不掉（查不清 / 撤单被拒）就放弃本次开仓：无法确认是否叠加时，
            # 宁可错过一次信号，也不能让两笔同向挂单把名义翻倍。
            superseded_orders, dedupe_error = self._cancel_same_side_pendings(
                client, venue_symbol, side.lower(), position_side, neutral
            )
            if dedupe_error:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=False,
                        reason=f"pending-dedupe: {dedupe_error}",
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    ),
                    message=(
                        f"同向旧挂单没能撤掉（{dedupe_error}），本次放弃开仓，"
                        "避免重复挂单把名义翻倍"
                    ),
                )
            if superseded_orders:
                record["superseded_orders"] = list(superseded_orders)
                self.last_superseded_orders = tuple(superseded_orders)

            try:
                if self.venue == "okx":
                    result = client.place_order(
                        venue_symbol,
                        side.lower(),
                        order_type.lower(),
                        notional_usdt=notional,
                        quantity=qty,
                        price=order_price,
                        market_type=self.market_type,
                        leverage=leverage,
                        margin_mode=self.margin_mode,
                        position_side=position_side,
                        # 计划委托的触发价就是决策里的入场价
                        trigger_price=order_price,
                        attach_legs=attach_legs or None,
                    )
                else:
                    # Binance 没有计划委托：突破单只能退化成市价（由客户端
                    # 的 STOP_MARKET 语义覆盖），这里显式传原类型，
                    # 让客户端按自己的口径处理并把自己的 message 返回来。
                    result = client.place_order(
                        venue_symbol,
                        side,
                        ORDER_TYPE_MARKET if order_type == ORDER_TYPE_TRIGGER else order_type,
                        notional_usdt=notional,
                        quantity=qty,
                        price=(
                            None if order_type == ORDER_TYPE_TRIGGER else order_price
                        ),
                        market_type=self.market_type,
                        leverage=leverage,
                        margin_mode=self.margin_mode,
                        position_side=position_side,
                    )
            except Exception as exc:  # noqa: BLE001 — 客户端应内部收敛，这里兜底
                logger.exception("AutoTrader 下单异常")
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=False,
                        reason=f"client-error: {exc}",
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    ),
                    message=f"下单异常: {exc}",
                )

            if result is None or not getattr(result, "ok", False):
                message = getattr(result, "message", "") or "下单失败"
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=False,
                        reason=f"order-rejected: {message}",
                        result=result,
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    )
                )

            # 母单是否真的附带了保护单（attachAlgoOrds）。>0 表示交易所侧
            # 已经在成交瞬间激活了止损/止盈，下面不必再补挂一遍。
            attach_sent = 0
            _raw = getattr(result, "raw", None)
            if isinstance(_raw, dict):
                attach_sent = int(to_float(_raw.get("attach_sent"), 0.0))

            # 计划委托只是挂上去等触发，此刻还没有持仓 —— 绝不能去挂保护单，
            # 那会挂到一个不存在的仓位上。等真正触发成交后，下一轮分析
            # （或人工）再补挂；这条状态如实写进记录，便于事后核对。
            pending_trigger = bool(
                isinstance(getattr(result, "raw", None), dict)
                and result.raw.get("pending")
            )
            if pending_trigger:
                record["pending_trigger"] = True
                record["trigger_price"] = to_float(order_price, 0.0)
                # 把「触发后该挂哪几条保护单」一并存下来：本程序的记忆里
                # 只有这里知道决策的止盈止损价，进程重启后靠它补挂。
                record["protection_plan"] = [
                    {
                        "kind": kind,
                        "trigger_price": trigger,
                        "qty": leg_qty,
                        "problem": problem,
                    }
                    for kind, trigger, leg_qty, problem in planned_protections
                ]
                if attach_sent:
                    record["attach_sent"] = attach_sent
                logger.info(
                    "自动交易：%s 突破单已挂计划委托（触发价 %s），"
                    "触发成交后再挂保护单",
                    venue_symbol,
                    format_decimal(to_float(order_price, 0.0)),
                )
                return finish(
                    AutoTradeOutcome(
                        executed=True,
                        dry_run=False,
                        reason="pending-trigger",
                        result=result,
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    ),
                    message=f"计划委托已挂，等待触发（触发价 {format_decimal(to_float(order_price, 0.0))}）",
                )

            # 限价单只是挂上去，此刻还没有持仓（交易所回 state=live、
            # accFillSz=0）。这时去挂保护单，交易所必然报「没有持仓」，
            # 三条腿全失败；而限价单几分钟后成交时，之前**没有任何东西**
            # 会回来补挂 —— 仓位就这么裸奔（2026-11-14 模拟盘实测）。
            # 所以这里和计划委托走同一条补偿链路：先登记，成交后由
            # resume_pending_trigger() 查持仓再补挂。
            if not bool(getattr(result, "filled", True)):
                record["pending_fill"] = True
                record["trigger_price"] = to_float(order_price, 0.0)
                record["protection_plan"] = [
                    {
                        "kind": kind,
                        "trigger_price": trigger,
                        "qty": leg_qty,
                        "problem": problem,
                    }
                    for kind, trigger, leg_qty, problem in planned_protections
                ]
                if attach_sent:
                    record["attach_sent"] = attach_sent
                    logger.info(
                        "自动交易：%s 止损已随母单附带（%d 条），成交瞬间生效；"
                        "止盈仍由成交后补挂",
                        venue_symbol,
                        attach_sent,
                    )
                logger.info(
                    "自动交易：%s 限价单已挂但尚未成交（ordId=%s），"
                    "成交后下一轮再补挂保护单",
                    venue_symbol,
                    getattr(result, "order_id", "") or "—",
                )
                return finish(
                    AutoTradeOutcome(
                        executed=True,
                        dry_run=False,
                        reason="pending-fill",
                        result=result,
                        leverage=leverage,
                        notional_usdt=round(notional, 8),
                        margin_usdt=round(margin_usdt, 8),
                    ),
                    message=(
                        "限价单已挂出，等待成交（成交后自动补挂止损/止盈）"
                    ),
                )

            # 开仓已成交 → 立刻把止损 / TP1 / TP2 挂到交易所侧。
            # 这一步是「程序挂了也能止盈止损」的关键，失败只告警不回滚开仓。
            fill_price = to_float(getattr(result, "price", 0.0), 0.0) or price
            fill_qty = to_float(getattr(result, "qty", 0.0), 0.0) or qty

            # 滑点核对：成交均价 vs 决策入场价。
            # 只告警不拒绝 —— 单已经成交了，拒单只会让仓位裸奔。
            slip_bps = self._slippage_bps(price, fill_price)
            if slip_bps is not None:
                record["slippage_bps"] = round(slip_bps, 2)
                if slip_bps > self.max_slippage_bps:
                    logger.warning(
                        "自动交易：%s 滑点偏大 —— 决策入场价 %s，实际成交 %s，"
                        "偏差 %.1f bps（阈值 %.0f bps）。"
                        "若经常触发，考虑改用突破单（计划委托）或压低单笔金额。",
                        venue_symbol,
                        format_decimal(price),
                        format_decimal(fill_price),
                        slip_bps,
                        self.max_slippage_bps,
                    )
            if attach_sent > 0:
                # 2026-11-20：attach 现在只附带止损（带单账户不允许一次附带多条
                # TP，51078）。止损已在成交瞬间生效，但两条止盈还得在这里补挂 ——
                # 决策时计划的 TP1/TP2 一条都不能少。
                #
                # 补挂走的是 _place_protections 的正常幂等路径：先查在挂条件单，
                # 止损价位一致就保留（不重复挂、也不撤掉重建），只补缺的止盈腿。
                # 查不到（网络抖动按「没有在挂单」处理）时 OKX 会用 51088 拒掉
                # 第二条止损，由客户端自愈分支撤旧重建。
                record["attach_sent"] = attach_sent
                logger.info(
                    "自动交易：%s 成交，止损已随母单附带（%d 条，成交瞬间生效），"
                    "止盈按计划补挂",
                    venue_symbol,
                    attach_sent,
                )
                protect_orders = self._place_protections(
                    client,
                    venue_symbol=venue_symbol,
                    decision=decision,
                    position_side=position_side,
                    entry_price=fill_price,
                    qty=fill_qty,
                    attach_covers_stop=True,
                )
                # 补挂结果里若没有「止损已就位」的记录，补一条如实描述 attach 的
                # 视图：止损确实在交易所侧，不该因为补挂查询没回显就报失败。
                if attach_legs and not any(
                    o.ok and o.kind == PROTECT_STOP_LOSS for o in protect_orders
                ):
                    protect_orders = tuple(
                        ProtectionOrder(
                            kind=kind,
                            ok=True,
                            trigger_price=round(to_float(trigger, 0.0), 8),
                            qty=round(to_float(leg_qty, 0.0), 8),
                            message="随母单附带（attachAlgoOrds），成交瞬间生效",
                        )
                        for kind, trigger, leg_qty in attach_legs
                    ) + tuple(protect_orders)
            else:
                protect_orders = self._place_protections(
                    client,
                    venue_symbol=venue_symbol,
                    decision=decision,
                    position_side=position_side,
                    entry_price=fill_price,
                    qty=fill_qty,
                )
            if protect_orders:
                record["protections"] = [
                    {
                        "kind": o.kind,
                        "ok": o.ok,
                        "trigger_price": o.trigger_price,
                        "qty": o.qty,
                        "order_id": o.order_id,
                        "message": o.message,
                    }
                    for o in protect_orders
                ]
                result = dataclass_replace(result, protections=protect_orders)

            return finish(
                AutoTradeOutcome(
                    executed=True,
                    dry_run=False,
                    reason="submitted",
                    result=result,
                    leverage=leverage,
                    notional_usdt=round(notional, 8),
                    margin_usdt=round(margin_usdt, 8),
                )
            )

        except Exception as exc:  # noqa: BLE001 — evaluate 绝不抛异常
            logger.exception("AutoTrader.evaluate 未预期异常")
            try:
                return finish(
                    AutoTradeOutcome(
                        executed=False,
                        dry_run=self.dry_run,
                        reason=f"internal-error: {exc}",
                    )
                )
            except Exception:  # pragma: no cover — finish 本身也失败
                return AutoTradeOutcome(
                    executed=False,
                    dry_run=self.dry_run,
                    reason=f"internal-error: {exc}",
                )


__all__ = [
    "AutoTradeOutcome",
    "AutoTrader",
    "DEFAULT_MAX_SLIPPAGE_BPS",
    "ORDER_OPPORTUNITY_TYPES",
]
