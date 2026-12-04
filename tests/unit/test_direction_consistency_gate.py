"""Gate 3.6 方向一致性（require_direction_consistency）的单测（纯单元，不联网）。

依据 ETHUSDT 1h 439 根回放：neutral 两格合计 -38.1R（多 40 笔 -20.9R、空 56 笔
-17.2R），只有「bullish 做多 / bearish 做空」为正。这里守住六个边界：默认关闭、
neutral 多空都拦、方向与诊断相反拦、方向缺失 fail-closed、两格正期望放行。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader


def _opts(log_path: str) -> dict[str, Any]:
    return {
        "enabled": True,
        "dry_run": True,
        "min_confidence": 60,
        "max_notional_usdt": 50.0,
        "max_daily_orders": 10,
        "allowed_symbols": (),
        "require_stop_loss": True,
        "block_counter_trend_long": False,
        "require_direction_consistency": True,
        "market_type": "futures",
        "margin_per_trade_usdt": 10.0,
        "leverage": 1,
        "log_path": log_path,
    }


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


def _diag(direction: str | None) -> dict[str, Any]:
    if direction is None:
        return {}
    return {"diagnosis_summary": {"direction": direction}}


@pytest.fixture()
def log_path(tmp_path: Path) -> str:
    return str(tmp_path / "auto_orders.jsonl")


def test_disabled_by_default(log_path: str) -> None:
    opts = _opts(log_path)
    opts["require_direction_consistency"] = False
    trader = AutoTrader(opts, venue="binance")
    out = trader.evaluate(_long(**_diag("neutral")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0)
    assert out.executed is True


def test_neutral_long_blocked(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _long(**_diag("neutral")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("direction-inconsistent")
    assert "neutral" in out.reason


def test_neutral_short_blocked(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _short(**_diag("neutral")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("direction-inconsistent")


def test_bearish_long_blocked(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _long(**_diag("bearish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert "相反" in out.reason


def test_bullish_short_blocked(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _short(**_diag("bullish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert "相反" in out.reason


def test_bearish_short_passes(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _short(**_diag("bearish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_bullish_long_passes(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _long(**_diag("bullish")), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_missing_direction_fails_closed(log_path: str) -> None:
    out = AutoTrader(_opts(log_path), venue="binance").evaluate(
        _short(**_diag(None)), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("direction-inconsistent")
