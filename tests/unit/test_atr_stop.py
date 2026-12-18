"""Unit tests for the ATR A-case stop/TP rewrite and size normalization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader


def _trader(**overrides: Any) -> AutoTrader:
    opts: dict[str, Any] = {
        "enabled": True,
        "dry_run": True,
        "min_confidence": 60,
        "max_notional_usdt": 150.0,
        "max_daily_orders": 10,
        "allowed_symbols": (),
        "require_stop_loss": True,
        "market_type": "futures",
        "margin_mode": "cross",
        "leverage": 10,
        "margin_per_trade_usdt": 10.0,
        "stop_atr_mult": 1.25,
        "atr_stop_max_mult": 2.0,
        "atr_stop_max_pct": 0.03,
        "atr_stop_risk_normalize": True,
    }
    opts.update(overrides)
    return AutoTrader(opts, venue="binance")


def _long(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 1600.0,
        "stop_loss_price": 1592.0,
        "take_profit_price": 1620.0,
        "take_profit_price_2": 1640.0,
    }
    dec.update(overrides)
    return dec


def _short(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做空",
        "entry_price": 1600.0,
        "stop_loss_price": 1608.0,
        "take_profit_price": 1580.0,
        "take_profit_price_2": 1560.0,
    }
    dec.update(overrides)
    return dec


def test_long_widens_stop_and_scales_tp_preserving_rr() -> None:
    trader = _trader()
    out, note = trader._apply_atr_stop(_long(), 16.0, 1600.0)

    assert out["stop_loss_price"] == pytest.approx(1580.0)
    assert out["take_profit_price"] == pytest.approx(1650.0)
    assert out["take_profit_price_2"] == pytest.approx(1700.0)
    old_rr = abs(1620.0 - 1600.0) / abs(1600.0 - 1592.0)
    new_rr = abs(out["take_profit_price"] - 1600.0) / abs(1600.0 - out["stop_loss_price"])
    assert new_rr == pytest.approx(old_rr)
    assert note["atr_stop"] == "widened"
    assert note["atr_size_scale"] == pytest.approx(0.4)
    assert trader._atr_size_scale == pytest.approx(0.4)


def test_short_widens_on_the_correct_side_and_preserves_rr() -> None:
    trader = _trader()
    out, note = trader._apply_atr_stop(_short(), 16.0, 1600.0)

    assert out["stop_loss_price"] == pytest.approx(1620.0)
    assert out["take_profit_price"] == pytest.approx(1550.0)
    assert out["take_profit_price_2"] == pytest.approx(1500.0)
    old_rr = abs(1580.0 - 1600.0) / abs(1608.0 - 1600.0)
    new_rr = abs(out["take_profit_price"] - 1600.0) / abs(out["stop_loss_price"] - 1600.0)
    assert new_rr == pytest.approx(old_rr)
    assert note["atr_stop"] == "widened"
    assert trader._atr_size_scale == pytest.approx(0.4)


def test_model_stop_wider_than_atr_is_kept() -> None:
    trader = _trader()
    out, note = trader._apply_atr_stop(_long(stop_loss_price=1570.0), 16.0, 1600.0)

    assert out["stop_loss_price"] == pytest.approx(1570.0)
    assert note["atr_stop"] == "kept:model-wider"
    assert trader._atr_size_scale == pytest.approx(1.0)


def test_missing_atr_is_a_noop() -> None:
    trader = _trader()
    out, note = trader._apply_atr_stop(_long(), None, 1600.0)

    assert out["stop_loss_price"] == pytest.approx(1592.0)
    assert note["atr_stop"] == "skipped:no-atr"
    assert trader._atr_size_scale == pytest.approx(1.0)


def test_cap_limits_atr_distance_and_never_tightens_original() -> None:
    trader = _trader(stop_atr_mult=2.0, atr_stop_max_mult=1.0)
    out, note = trader._apply_atr_stop(_long(), 16.0, 1600.0)

    # want=32, cap=16, old=8 -> 16
    assert out["stop_loss_price"] == pytest.approx(1584.0)
    assert note["atr_cap_hit"] is True
    assert trader._atr_size_scale == pytest.approx(0.5)

    # cap below original must not tighten
    trader2 = _trader(stop_atr_mult=2.0, atr_stop_max_mult=0.25)
    out2, note2 = trader2._apply_atr_stop(_long(), 16.0, 1600.0)
    assert out2["stop_loss_price"] == pytest.approx(1592.0)
    assert note2["atr_stop"] == "kept:model-wider"


def test_risk_normalize_false_keeps_full_size() -> None:
    trader = _trader(atr_stop_risk_normalize=False)
    out, note = trader._apply_atr_stop(_long(), 16.0, 1600.0)

    assert out["stop_loss_price"] == pytest.approx(1580.0)
    assert note["atr_size_scale"] == 1.0
    assert trader._atr_size_scale == pytest.approx(1.0)


def test_dry_run_apply_uses_atr_scaled_notional_and_logs_note(tmp_path: Path) -> None:
    log_path = tmp_path / "auto_orders.jsonl"
    trader = _trader(log_path=str(log_path))
    out = trader.evaluate(
        _long(),
        symbol="ETHUSDT",
        timeframe="1h",
        last_price=1600.0,
        atr=16.0,
    )

    assert out.executed is True
    assert out.reason == "dry-run"
    row = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["atr_stop"] == "widened"
    assert row["notional_usdt"] == pytest.approx(60.0)
    assert row["risk_usdt"] == pytest.approx(0.75)
