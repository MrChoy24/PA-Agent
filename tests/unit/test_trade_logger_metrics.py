"""P0.3：交易 CSV 必须记录决策当时的 ATR / 止损距离 / 计划盈亏比。"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

from pa_agent.records import trade_logger


class _Frame:
    """最小可用的 KlineFrame 替身：只要 bars / indicators / timeframe。"""

    bars: list = []
    timeframe = "30m"
    snapshot_ts_local_ms = None
    indicators = SimpleNamespace(ema20=(), atr14=(1234.5,))


def test_csv_row_has_planned_metrics(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(trade_logger, "_TRADE_RECORDS_DIR", tmp_path)
    dec = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": "60000",
        "stop_loss_price": "58000",
        "take_profit_price": "64000",
        "trade_confidence": "75",
    }
    trade_logger.save_trade_record(
        decision_inner=dec,
        stage2_full={},
        stage1_diagnosis=None,
        frame=_Frame(),
        meta_symbol="BTCUSDT",
        meta_timeframe="30m",
        decision_stance="balanced",
        model_name="test-model",
    )
    path = tmp_path / "BTCUSDT_30m.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    row = rows[-1]
    assert float(row["atr_at_signal"]) == 1234.5
    assert float(row["sl_distance"]) == 2000.0
    assert float(row["sl_atr_ratio"]) == pytest.approx(2000 / 1234.5, rel=1e-3)
    assert float(row["planned_rr"]) == 2.0


def test_csv_metrics_blank_without_frame(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(trade_logger, "_TRADE_RECORDS_DIR", tmp_path)
    trade_logger.save_trade_record(
        decision_inner={"entry_price": "60000", "stop_loss_price": "58000"},
        stage2_full={},
        stage1_diagnosis=None,
        frame=None,
        meta_symbol="ETHUSDT",
        meta_timeframe="30m",
        decision_stance="balanced",
        model_name="test-model",
    )
    with (tmp_path / "ETHUSDT_30m.csv").open(encoding="utf-8-sig") as f:
        row = list(csv.DictReader(f))[-1]
    assert row["atr_at_signal"] == ""
    assert row["sl_atr_ratio"] == ""
    assert float(row["sl_distance"]) == 2000.0
