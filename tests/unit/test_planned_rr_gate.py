"""Gate 4.6 计划盈亏比门槛的单测（纯单元，不联网）。

背景：回放 111 条历史决策（2026-11-14~11-26，串行单仓、150 USDT 名义、含
0.07% 手续费）显示，盈亏比卡在 1.0 的 60 条整体为负；把下限提到 1.2 后净额
由 -5.23 转为 +2.40。这里守住四个边界：拦下、放行、关闭、空单符号、缺价。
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
        "min_planned_rr": 1.2,
    }
    opts.update(overrides)
    return opts


def _decision(**overrides: Any) -> dict[str, Any]:
    # 默认几何：入场 60000 / 止损 59000 / 止盈 62500 → 盈亏比 2.5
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


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "auto_orders.jsonl"


def _trader(log_path: Path, **overrides: Any) -> AutoTrader:
    return AutoTrader(_opts(log_path=str(log_path), **overrides), venue="binance")


def test_rr_below_threshold_is_rejected(log_path: Path) -> None:
    # 入场 60000 / 止损 59000 / 止盈 60500 → 盈亏比 0.5
    out = _trader(log_path).evaluate(
        _decision(take_profit_price=60500.0),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is False
    assert out.reason.startswith("min-plan-rr")


def test_rr_above_threshold_passes(log_path: Path) -> None:
    out = _trader(log_path).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_exact_threshold_passes(log_path: Path) -> None:
    # |61200 - 60000| / |60000 - 59000| = 1.2，浮点相等不能被拦
    out = _trader(log_path).evaluate(
        _decision(take_profit_price=61200.0),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is True


def test_zero_disables_the_gate(log_path: Path) -> None:
    out = _trader(log_path, min_planned_rr=0.0).evaluate(
        _decision(take_profit_price=60500.0),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is True


def test_short_rr_uses_absolute_distance(log_path: Path) -> None:
    # 做空：入场 60000 / 止损 62000 / 止盈 56000 → 盈亏比 2.0，必须放行。
    # 若用带符号的 (tp - entry)，这里会算成负数并把所有空单误杀。
    # 必须走合约：现货只有做多，Gate 4.5 会把做空的保护单判成方向矛盾。
    out = _trader(log_path, market_type="futures").evaluate(
        _decision(
            order_direction="做空",
            entry_price=60000.0,
            stop_loss_price=62000.0,
            take_profit_price=56000.0,
        ),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is True


def test_short_rr_below_threshold_is_rejected(log_path: Path) -> None:
    # 做空：入场 60000 / 止损 62000 / 止盈 59000 → 盈亏比 0.5
    out = _trader(log_path, market_type="futures").evaluate(
        _decision(
            order_direction="做空",
            entry_price=60000.0,
            stop_loss_price=62000.0,
            take_profit_price=59000.0,
        ),
        symbol="BTCUSDT",
        timeframe="15m",
        last_price=60000.0,
    )
    assert out.executed is False
    assert out.reason.startswith("min-plan-rr")


def test_missing_take_profit_is_not_blocked(log_path: Path) -> None:
    # 无法评估盈亏比时放行，交给后续保护单逻辑；缺止损仍由 Gate 4 拦。
    dec = _decision()
    dec.pop("take_profit_price")
    out = _trader(log_path).evaluate(
        dec, symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is True


def test_missing_stop_loss_still_blocked_by_gate_4(log_path: Path) -> None:
    dec = _decision()
    dec.pop("stop_loss_price")
    out = _trader(log_path).evaluate(
        dec, symbol="BTCUSDT", timeframe="15m", last_price=60000.0
    )
    assert out.executed is False
    assert out.reason.startswith("no-stop-loss")
