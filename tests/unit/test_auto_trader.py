"""Unit tests for the auto-trading gate chain (pure unit, no network)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader
from pa_agent.trading.common import TradeResult, floor_to_step, format_decimal


def _opts(**overrides: Any) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "enabled": True,
        "dry_run": True,
        "min_confidence": 60,
        "max_notional_usdt": 50.0,
        "max_daily_orders": 10,
        "allowed_symbols": (),
        "require_stop_loss": True,
    }
    opts.update(overrides)
    return opts


def _decision(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 60000.0,
        "stop_loss_price": 58000.0,
        "take_profit_price": 64000.0,
    }
    dec.update(overrides)
    return dec


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "auto_orders.jsonl"


def _trader(log_path: Path, **overrides: Any) -> AutoTrader:
    return AutoTrader(_opts(log_path=str(log_path), **overrides), venue="binance")


# ── Gate 1: 总开关 ───────────────────────────────────────────────────────────
def test_disabled_blocks_everything(log_path: Path) -> None:
    out = _trader(log_path, enabled=False).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("disabled")


# ── Gate 2: 置信度 ───────────────────────────────────────────────────────────
def test_low_confidence_is_rejected(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(trade_confidence=10), symbol="BTCUSDT", timeframe="15m"
    )
    assert out.executed is False
    assert out.reason.startswith("low-confidence")


def test_missing_confidence_is_rejected(log_path: Path) -> None:
    dec = _decision()
    dec.pop("trade_confidence")
    out = _trader(log_path).evaluate(dec, symbol="BTCUSDT", timeframe="15m")
    assert out.executed is False
    assert "trade_confidence" in out.reason


# ── Gate 3: 下单意图 ─────────────────────────────────────────────────────────
def test_no_order_type_is_rejected(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(order_type="不下单"), symbol="BTCUSDT", timeframe="15m"
    )
    assert out.executed is False
    assert out.reason.startswith("no-order")


def test_unknown_direction_is_rejected(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(order_direction="观望"), symbol="BTCUSDT", timeframe="15m"
    )
    assert out.executed is False
    assert out.reason.startswith("no-order")


# ── Gate 4: 止损 ─────────────────────────────────────────────────────────────
def test_missing_stop_loss_is_rejected(log_path: Path) -> None:
    dec = _decision()
    dec.pop("stop_loss_price")
    out = _trader(log_path).evaluate(dec, symbol="BTCUSDT", timeframe="15m")
    assert out.executed is False
    assert out.reason.startswith("no-stop-loss")


def test_stop_loss_not_required_when_disabled(log_path: Path) -> None:
    dec = _decision()
    dec.pop("stop_loss_price")
    out = _trader(log_path, require_stop_loss=False).evaluate(
        dec, symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


# ── Gate 5: 白名单 ───────────────────────────────────────────────────────────
def test_symbol_outside_whitelist_is_rejected(log_path: Path) -> None:
    out = _trader(log_path, allowed_symbols=["ETHUSDT"]).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("symbol-not-allowed")


def test_whitelisted_symbol_passes(log_path: Path) -> None:
    out = _trader(log_path, allowed_symbols=["BTCUSDT"]).evaluate(
        _decision(), symbol="btc/usdt", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


# ── Gate 6: 每日次数 ─────────────────────────────────────────────────────────
def test_daily_limit_counts_only_real_orders(log_path: Path) -> None:
    # dry-run 不计入当日已下单数，避免试运行把自己锁死
    trader = _trader(log_path, max_daily_orders=1)
    for _ in range(5):
        out = trader.evaluate(
            _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
        )
        assert out.executed is True


# ── Gate 7/8: 金额收敛 + dry-run ─────────────────────────────────────────────
def test_notional_is_clamped_not_rejected(log_path: Path) -> None:
    out = _trader(log_path, max_notional_usdt=30.0).evaluate(
        _decision(entry_price=60000.0, position_size_usdt=900.0),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is True
    assert out.result is not None
    assert out.result.qty * 60000.0 <= 30.5


def test_dry_run_never_calls_exchange(log_path: Path) -> None:
    trader = _trader(log_path)
    trader._trader = None  # 确保没有客户端被创建
    out = trader.evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True and out.dry_run is True
    assert trader._trader is None


def test_every_call_appends_a_log_line(log_path: Path) -> None:
    trader = _trader(log_path)
    trader.evaluate(_decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0)
    trader.evaluate(_decision(trade_confidence=1), symbol="BTCUSDT", timeframe="15m")
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["symbol"] == "BTCUSDT" and first["dry_run"] is True


# ── 鲁棒性 ───────────────────────────────────────────────────────────────────
def test_never_raises_on_garbage_input(log_path: Path) -> None:
    trader = _trader(log_path)
    for bad in (None, {}, {"order_type": None}, {"trade_confidence": "abc"}):
        out = trader.evaluate(bad, symbol="BTCUSDT", timeframe="15m")
        assert out.executed is False


def test_bad_symbol_shape_is_rejected(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(), symbol="!!!", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False


# ── 跨所价差保护 ─────────────────────────────────────────────────────────────
class _FakePriceClient:
    """最小替身：只实现 ``last_price``（AutoTrader 只调这一个方法）。"""

    def __init__(self, price: float) -> None:
        self.price = price
        self.calls = 0

    def last_price(self, symbol: str, market: str | None = None) -> float:
        self.calls += 1
        return self.price


def _trader_with_price(log_path: Path, price: float, **overrides: Any) -> Any:
    trader = AutoTrader(
        _opts(log_path=str(log_path), **overrides), venue="okx"
    )
    trader._trader = _FakePriceClient(price)
    return trader


def test_price_deviation_within_limit_passes(log_path: Path) -> None:
    # 76000 → 76004，偏离 0.005%，低于默认 0.3% 容忍度
    trader = _trader_with_price(log_path, 76004.0, max_price_deviation_pct=0.3)
    out = trader.evaluate(
        # 入场价改成 76000 时，止盈也必须跟着上移，否则 Gate 4.5 会以
        # 「止盈在入场价下方」拦单 —— 那是另一个测试的职责。
        _decision(entry_price=76000.0, take_profit_price=80000.0),
        symbol="BTCUSDT",
        timeframe="15m",
    )
    assert out.executed is True, out.reason


def test_market_order_beyond_limit_blocks(log_path: Path) -> None:
    # 市价单一定立即成交，所以 76000 → 77000（偏离 1.32%）照旧必须拦。
    trader = _trader_with_price(log_path, 77000.0, max_price_deviation_pct=0.3)
    out = trader.evaluate(
        # 入场价改成 76000 时，止盈也必须跟着上移，否则 Gate 4.5 会以
        # 「止盈在入场价下方」拦单 —— 那是另一个测试的职责。
        _decision(
            order_type="市价单",
            entry_price=76000.0,
            take_profit_price=80000.0,
        ),
        symbol="BTCUSDT",
        timeframe="15m",
    )
    assert out.executed is False
    assert out.reason.startswith("price-deviation")


def test_price_deviation_disabled_when_zero(log_path: Path) -> None:
    client = _FakePriceClient(99999.0)
    trader = AutoTrader(
        _opts(log_path=str(log_path), max_price_deviation_pct=0.0), venue="okx"
    )
    trader._trader = client
    out = trader.evaluate(
        # 入场价改成 76000 时，止盈也必须跟着上移，否则 Gate 4.5 会以
        # 「止盈在入场价下方」拦单 —— 那是另一个测试的职责。
        _decision(entry_price=76000.0, take_profit_price=80000.0),
        symbol="BTCUSDT",
        timeframe="15m",
    )
    assert out.executed is True
    assert client.calls == 0, "关闭校验时不应发起取价请求"


def test_price_deviation_skipped_when_price_unavailable(log_path: Path) -> None:
    # 交易所取不到价（离线/接口异常）时不能误拦单
    trader = _trader_with_price(log_path, 0.0, max_price_deviation_pct=0.3)
    out = trader.evaluate(
        # 入场价改成 76000 时，止盈也必须跟着上移，否则 Gate 4.5 会以
        # 「止盈在入场价下方」拦单 —— 那是另一个测试的职责。
        _decision(entry_price=76000.0, take_profit_price=80000.0),
        symbol="BTCUSDT",
        timeframe="15m",
    )
    assert out.executed is True, out.reason


def test_price_deviation_defaults_to_off(log_path: Path) -> None:
    # 交易层默认关闭（0.0），保证单测与老调用方完全离线、行为不变
    trader = AutoTrader(_opts(log_path=str(log_path)), venue="okx")
    assert trader.max_price_deviation_pct == 0.0


# ── 方案 A：只有「会立即成交的单」才看价差，等待单看风险距离 ─────────────────
#
# 背景（2026-11-15~16 实测）：做多限价单按价格行为挂在支撑上方、等回踩到
# 才成交，这个「挂单价低于现价」的差距是策略本身，不是行情跑偏。原实现拿
# 挂单价与现价直接比 0.6%，把 4 笔这类等待单全拦了。现在改成：
#   市价单      → 照旧按百分比比（立即成交，价差就是真实成本）
#   突破单      → 跳过（本来就等触发价）
#   限价单      → 挂在会立即成交的那一侧时照旧比；挂在另一侧（等回踩/等反弹）
#                 才跳过，改校验「挂单价距现价是否超过风险距离的 3 倍」


def test_waiting_limit_buy_is_not_blocked_by_deviation(log_path: Path) -> None:
    # 做多限价单挂在现价 1930 下方 1900 —— 等回踩，差距 1.58% 远超 0.6%
    trader = _trader_with_price(log_path, 1930.0, max_price_deviation_pct=0.6)
    out = trader.evaluate(
        _decision(
            entry_price=1900.0,
            stop_loss_price=1880.0,
            take_profit_price=1940.0,
        ),
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is True, out.reason


def test_waiting_limit_sell_is_not_blocked_by_deviation(log_path: Path) -> None:
    # 做空限价单挂在现价 1900 上方 1930 —— 等反弹。
    # 必须走合约：现货只有做多，Gate 4.5 会把做空的止盈止损判成方向矛盾。
    trader = _trader_with_price(
        log_path, 1900.0, max_price_deviation_pct=0.6, market_type="futures"
    )
    out = trader.evaluate(
        _decision(
            order_direction="做空",
            entry_price=1930.0,
            stop_loss_price=1950.0,
            take_profit_price=1890.0,
        ),
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is True, out.reason


def test_marketable_limit_buy_is_still_checked(log_path: Path) -> None:
    # 做多限价单挂到现价 1900 **上方** 1930：挂上去就会成交，等同市价，
    # 价差护栏必须继续生效。
    trader = _trader_with_price(log_path, 1900.0, max_price_deviation_pct=0.6)
    out = trader.evaluate(
        _decision(
            entry_price=1930.0,
            stop_loss_price=1910.0,
            take_profit_price=1970.0,
        ),
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is False
    assert out.reason.startswith("price-deviation")


def test_trigger_order_skips_deviation(log_path: Path) -> None:
    # 突破单本来就是「等价格穿到触发价」，与现价的差距不构成风险
    trader = _trader_with_price(
        log_path, 1900.0, max_price_deviation_pct=0.6, market_type="futures"
    )
    out = trader.evaluate(
        _decision(
            order_type="突破单",
            entry_price=1930.0,
            stop_loss_price=1910.0,
            take_profit_price=1970.0,
        ),
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is True, out.reason


def test_waiting_order_far_beyond_risk_distance_is_blocked(log_path: Path) -> None:
    # 挂 1900、现价 2000，差距 100；而风险距离只有 10（1900-1890）。
    # 100 > 10×3，说明决策价多半已失效，仍要拦。
    trader = _trader_with_price(log_path, 2000.0, max_price_deviation_pct=0.6)
    out = trader.evaluate(
        _decision(
            entry_price=1900.0,
            stop_loss_price=1890.0,
            take_profit_price=1940.0,
        ),
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is False
    assert out.reason.startswith("price-deviation-pending")


def test_waiting_order_without_stop_is_not_blocked(log_path: Path) -> None:
    # 没有止损就没有风险距离可量，此时不做二次判定（交给 Gate 4 的白名单
    # 与 require_stop_loss 管），不能因为量不出来就拒单。
    dec = _decision(
        entry_price=1900.0,
        take_profit_price=1940.0,
    )
    dec.pop("stop_loss_price")
    trader = _trader_with_price(
        log_path, 2000.0, max_price_deviation_pct=0.6, require_stop_loss=False
    )
    out = trader.evaluate(
        dec,
        symbol="ETHUSDT",
        timeframe="30m",
    )
    assert out.executed is True, out.reason


# ── 工具函数 ─────────────────────────────────────────────────────────────────
def test_floor_to_step_rounds_down() -> None:
    assert floor_to_step(0.000123456, 1e-05) == pytest.approx(0.00012)


def test_format_decimal_strips_trailing_zeros() -> None:
    assert format_decimal(1e-05) == "0.00001"
    assert format_decimal(1.5) == "1.5"


def test_trade_result_defaults() -> None:
    r = TradeResult(ok=False, message="boom")
    assert r.ok is False and r.qty == 0.0 and r.raw == {}


# ── P1-2（2026-11-14）：逐仓名义金额也必须受 max_notional_usdt 封顶 ──────────
@pytest.mark.parametrize(
    ("margin", "leverage", "cap"),
    [
        (15.0, 10, 20.0),   # 150 → 20
        (100.0, 10, 20.0),  # 1000 → 20
        (100.0, 125, 20.0),  # 12500 → 20（旧实现会真按 12500 下单）
        (10.0, 10, 15.0),   # 100 → 15（当前线上配置的形状）
    ],
)
def test_isolated_margin_notional_is_capped(
    log_path: Path, margin: float, leverage: int, cap: float
) -> None:
    """逐仓「每单保证金 × 杠杆」不得突破 max_notional_usdt。"""
    trader = _trader(
        log_path,
        market_type="futures",
        margin_mode="isolated",
        margin_per_trade_usdt=margin,
        leverage=leverage,
        max_notional_usdt=cap,
    )
    trader._venue_reference_price = lambda symbol, force=False: 60000.0  # type: ignore[assignment]
    out = trader.evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True
    assert out.result is not None
    raw = out.result.raw or {}
    assert raw["notional_usdt"] == pytest.approx(cap)
    assert raw["clamped"] is True
    # 保证金同步反推，不能还报「面板保证金」
    assert raw["margin_usdt"] == pytest.approx(cap / leverage)
    assert "已收敛到 max_notional_usdt" in out.result.message
    assert out.result.qty * 60000.0 <= cap * 1.001


def test_isolated_margin_below_cap_is_untouched(log_path: Path) -> None:
    """没超上限时逐仓仍按「保证金 × 杠杆」走，且不标记 clamped。"""
    trader = _trader(
        log_path,
        market_type="futures",
        margin_mode="isolated",
        margin_per_trade_usdt=1.0,
        leverage=10,
        max_notional_usdt=20.0,
    )
    trader._venue_reference_price = lambda symbol, force=False: 60000.0  # type: ignore[assignment]
    out = trader.evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    raw = (out.result.raw if out.result else {}) or {}
    assert raw["notional_usdt"] == pytest.approx(10.0)
    assert raw["margin_usdt"] == pytest.approx(1.0)
    assert raw["clamped"] is False


def test_position_side_follows_the_order_direction_not_the_panel() -> None:
    """O6：面板配「做多」而本次决策做空时，流水必须记 short。

    补偿链路按流水里的 position_side 给新仓挂保护单；方向记反了，
    止损/止盈会挂到反向，OKX 回 51280 / 51279 拒单，仓位裸奔。
    """
    trader = AutoTrader(_opts(), venue="okx")
    trader.position_side = "long"

    assert trader._resolve_position_side("SELL") == "short"
    assert trader._resolve_position_side("BUY") == "long"


# ── P0.3 计划度量字段 ────────────────────────────────────────────────────────
def _last_record(log_path: Path) -> dict[str, Any]:
    line = log_path.read_text(encoding="utf-8").strip().splitlines()[-1]
    return json.loads(line)


def test_record_contains_planned_metrics(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0, atr=1000.0
    )
    assert out.executed is True
    rec = _last_record(log_path)
    assert rec["entry_price_planned"] == 60000.0
    assert rec["stop_loss_price"] == 58000.0
    assert rec["take_profit_price"] == 64000.0
    assert rec["sl_distance"] == 2000.0
    assert rec["atr_at_signal"] == 1000.0
    assert rec["sl_atr_ratio"] == 2.0
    assert rec["planned_rr"] == 2.0
    assert rec["confidence"] == 75
    assert "risk_usdt" in rec and "risk_pct_of_notional" in rec
    if rec["notional_usdt"] > 0:
        assert rec["risk_usdt"] > 0
        assert 0 < rec["risk_pct_of_notional"] < 100


def test_record_metrics_zero_when_atr_missing(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True
    rec = _last_record(log_path)
    assert rec["atr_at_signal"] == 0.0
    assert rec["sl_atr_ratio"] == 0.0
    assert rec["planned_rr"] == 2.0
