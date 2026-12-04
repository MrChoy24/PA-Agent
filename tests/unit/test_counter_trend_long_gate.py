"""Gate 3.5 禁止逆势做多（block_counter_trend_long）的单测（纯单元，不联网）。

背景：ETHUSDT 1h 439 根两阶段回放的机械执行回测显示，做多 88 笔合计 -38.8R
（胜率 27%），而顺 bearish 诊断做空 80 笔 +29.7R；逆势多单是最大单一亏损源。
这里守住五个边界：默认关闭、bearish/neutral 拦下、bullish 放行、方向缺失按
fail-closed 拦下、做空完全不受影响。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader


def _opts(**overrides: Any) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "enabled": True,
        "dry_run": True,
        "min_confidence": 60,
        "max_notional_usdt": 50.0,
        "max_daily_orders": 10,
        "allowed_symbols": (),
        "require_stop_loss": True,
        "block_counter_trend_long": True,
        "market_type": "futures",
        "margin_per_trade_usdt": 10.0,
        "leverage": 1,
    }
    opts.update(overrides)
    return opts


def _long(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 60000.0,
        "stop_loss_price": 59000.0,
        "take_profit_price": 62500.0,
    }
    dec.update(overrides)
    return dec


def _short(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做空",
        "entry_price": 60000.0,
        "stop_loss_price": 61000.0,
        "take_profit_price": 57500.0,
    }
    dec.update(overrides)
    return dec


def _diag(direction: str) -> dict[str, Any]:
    return {"diagnosis_summary": {"direction": direction}}


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "auto_orders.jsonl"


def _trader(log_path: Path, **overrides: Any) -> AutoTrader:
    return AutoTrader(_opts(log_path=str(log_path), **overrides), venue="binance")


def test_disabled_by_default_allows_long(log_path: Path) -> None:
    trader = _trader(log_path, block_counter_trend_long=False)
    out = trader.evaluate(
        _long(**_diag("bearish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_bearish_diagnosis_blocks_long(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _long(**_diag("bearish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("counter-trend-long")


def test_neutral_diagnosis_blocks_long(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _long(**_diag("neutral")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("counter-trend-long")


def test_bullish_diagnosis_allows_long(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _long(**_diag("bullish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_missing_direction_blocks_long(log_path: Path) -> None:
    # 读不到诊断方向 → fail-closed，不许在趋势不明时开多
    out = _trader(log_path).evaluate(
        _long(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("counter-trend-long")


def test_short_untouched_by_gate(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _short(**_diag("bearish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_short_without_diagnosis_also_passes(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _short(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True
