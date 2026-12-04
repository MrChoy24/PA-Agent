"""TP1 成交后剩余腿止损移到保本价（2026-11-28 新增）。

这里只测纯逻辑与 AutoTrader 的编排：查持仓 / 查条件单 / 撤旧重挂用的是假客户端，
不碰任何真实交易所接口。
"""
from __future__ import annotations

import json

import pytest

from pa_agent.trading import breakeven
from pa_agent.trading.auto_trader import AutoTrader
from pa_agent.trading.common import (
    POSITION_LONG,
    POSITION_SHORT,
    PROTECT_STOP_LOSS,
    ProtectionOrder,
)

_SYMBOL = "ETHUSDT"
_INST = "ETH-USDT-SWAP"


def _opts(**over: object) -> dict:
    opts: dict = {
        "enabled": True,
        "dry_run": False,
        "market_type": "futures",
        "protect_after_entry": True,
        "move_stop_to_breakeven": True,
    }
    opts.update(over)
    return opts


def _record(**over: object) -> dict:
    rec = {
        "symbol": "ETHUSDT",
        "position_side": POSITION_LONG,
        "entry_price": 100.0,
        "total_qty": 1.0,
        "stop_price": 95.0,
        "tp1_qty": 0.5,
        "updated_at": 0.0,
    }
    rec.update(over)
    return rec


def _stop_row(price: float) -> dict:
    return {"algoId": "1", "slTriggerPx": str(price), "state": "live"}


class _Client:
    """最小可用的假客户端：持仓 / 条件单 / 现价 / 挂保护单。"""

    def __init__(self, *, positions=None, algo_rows=None, last_price=101.0,
                 protection_results=None, algo_ok=True):
        self.positions = list(positions if positions is not None else [])
        self.algo_rows = list(algo_rows if algo_rows is not None else [])
        self.last_price_value = last_price
        self.protection_results = list(protection_results or [])
        self.algo_ok = algo_ok
        self.plan_calls: list[dict] = []

    def _instrument_rules(self, inst_id: str, inst_type: str = "SWAP") -> dict:
        return {"tick": 0.01, "step": 0.1}

    def list_positions(self):
        return True, "ok", list(self.positions)

    def list_algo_orders(self, inst_id: str):
        return self.algo_ok, "ok", list(self.algo_rows)

    def last_price(self, inst_id: str) -> float:
        return self.last_price_value

    def place_protections(self, inst_id, *, position_side, plans, market_type=None,
                          margin_mode=None, replace_on_mismatch=True):
        self.plan_calls.append(
            {
                "inst_id": inst_id,
                "position_side": position_side,
                "plans": list(plans),
                "margin_mode": margin_mode,
                "replace_on_mismatch": replace_on_mismatch,
            }
        )
        if self.protection_results:
            out = self.protection_results.pop(0)
            if isinstance(out, Exception):
                raise out
            return out
        return [
            ProtectionOrder(
                kind=str(kind), ok=True, trigger_price=float(px), qty=float(qty)
            )
            for kind, px, qty, _problem in plans
        ]


def _position(size=0.5, entry=100.0, side="long", margin_mode="cross"):
    return {
        "symbol": _INST,
        "position_side": side,
        "size": size,
        "entry_price": entry,
        "mark_price": 101.0,
        "margin_mode": margin_mode,
        "contracts": size / 0.1,
    }


@pytest.fixture()
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "breakeven_state.json"
    monkeypatch.setenv(breakeven.STATE_PATH_ENV, str(path))
    return path


def test_canonical_symbol_and_state_key():
    assert breakeven.canonical_symbol("ETH-USDT-SWAP") == "ETHUSDT"
    assert breakeven.canonical_symbol("ethusdt") == "ETHUSDT"
    assert breakeven.canonical_symbol("eth/usdt") == "ETHUSDT"
    assert breakeven.state_key("ETH-USDT-SWAP", "long") == "ETHUSDT:LONG"
    assert breakeven.state_key("ETHUSDT", "SHORT") == "ETHUSDT:SHORT"


def test_align_price():
    assert breakeven.align_price(1696.1634, 0.01) == 1696.16
    assert breakeven.align_price(3573.6, 0.1) == 3573.6
    assert breakeven.align_price(1.0055, 0.0001) == 1.0055
    assert breakeven.align_price(100.0, 0) == 100.0
    assert breakeven.align_price(0, 0.01) == 0.0


def test_load_state_handles_missing_and_corrupt(tmp_path):
    path = tmp_path / "x.json"
    assert breakeven.load_state(path) == {}
    path.write_text("{not json", encoding="utf-8")
    assert breakeven.load_state(path) == {}
    path.write_text("[1,2,3]", encoding="utf-8")
    assert breakeven.load_state(path) == {}


def test_state_roundtrip(state_file):
    state: dict = {}
    key = breakeven.upsert_baseline(
        state, symbol=_INST, position_side=POSITION_LONG, entry_price=100.0,
        total_qty=1.0, stop_price=95.0, tp1_qty=0.5, now=123.0,
    )
    assert key == "ETHUSDT:LONG"
    assert breakeven.save_state(state, state_file) is True
    loaded = breakeven.load_state(state_file)
    assert loaded["ETHUSDT:LONG"]["stop_price"] == 95.0
    assert loaded["ETHUSDT:LONG"]["total_qty"] == 1.0
    assert breakeven.drop_position(loaded, _INST, POSITION_LONG) is True
    assert breakeven.drop_position(loaded, _INST, POSITION_LONG) is False


def test_decide_holds_without_baseline():
    out = breakeven.decide(None, size=0.5, stop_rows=[_stop_row(95.0)], last_price=101.0)
    assert out["action"] == breakeven.ACTION_HOLD


def test_decide_holds_when_position_not_reduced():
    out = breakeven.decide(
        _record(), size=1.0, stop_rows=[_stop_row(95.0)], last_price=101.0
    )
    assert out["action"] == breakeven.ACTION_HOLD
    assert "TP1" in out["reason"]


def test_decide_moves_long_after_partial_take_profit():
    out = breakeven.decide(
        _record(), size=0.5, entry_price=100.0, stop_rows=[_stop_row(95.0)],
        last_price=101.0, tick=0.01,
    )
    assert out["action"] == breakeven.ACTION_MOVE
    assert out["target_price"] == 100.0


def test_decide_skips_when_stop_already_breakeven():
    out = breakeven.decide(
        _record(), size=0.5, stop_rows=[_stop_row(100.0)], last_price=105.0, tick=0.01
    )
    assert out["action"] == breakeven.ACTION_HOLD
    assert "保本" in out["reason"]


def test_decide_skips_when_price_has_not_left_entry():
    out = breakeven.decide(
        _record(), size=0.5, stop_rows=[_stop_row(95.0)], last_price=100.01, tick=0.01
    )
    assert out["action"] == breakeven.ACTION_HOLD
    assert "现价" in out["reason"]


def test_decide_moves_short_after_partial_take_profit():
    rec = _record(position_side=POSITION_SHORT, stop_price=105.0)
    out = breakeven.decide(
        rec, size=0.5, stop_rows=[_stop_row(105.0)], last_price=99.0, tick=0.01
    )
    assert out["action"] == breakeven.ACTION_MOVE
    assert out["target_price"] == 100.0


def test_decide_holds_when_no_stop_on_exchange():
    out = breakeven.decide(_record(), size=0.5, stop_rows=[], last_price=101.0)
    assert out["action"] == breakeven.ACTION_HOLD
    assert "止损" in out["reason"]


def test_sync_moves_stop_and_updates_state(state_file):
    state = {"ETHUSDT:LONG": _record()}
    breakeven.save_state(state, state_file)
    client = _Client(positions=[_position()], algo_rows=[_stop_row(95.0)])
    trader = AutoTrader(_opts(), venue="okx")
    trader._trader = client

    moved, message = trader.sync_protection_breakeven(_SYMBOL)

    assert moved is True
    assert "保本价" in message
    assert len(client.plan_calls) == 1
    call = client.plan_calls[0]
    assert call["inst_id"] == _INST
    assert call["plans"] == [(PROTECT_STOP_LOSS, 100.0, 0.5, "")]
    assert call["replace_on_mismatch"] is True
    assert call["margin_mode"] == "cross"
    assert breakeven.load_state(state_file)["ETHUSDT:LONG"]["stop_price"] == 100.0


def test_sync_rolls_back_when_move_fails(state_file):
    state = {"ETHUSDT:LONG": _record()}
    breakeven.save_state(state, state_file)
    client = _Client(
        positions=[_position()],
        algo_rows=[_stop_row(95.0)],
        protection_results=[
            [ProtectionOrder(kind=PROTECT_STOP_LOSS, ok=False, message="51088")],
            [ProtectionOrder(kind=PROTECT_STOP_LOSS, ok=True, trigger_price=95.0)],
        ],
    )
    trader = AutoTrader(_opts(), venue="okx")
    trader._trader = client

    moved, message = trader.sync_protection_breakeven(_SYMBOL)

    assert moved is False
    assert "回滚" in message
    assert len(client.plan_calls) == 2
    assert client.plan_calls[1]["plans"] == [(PROTECT_STOP_LOSS, 95.0, 0.5, "")]
    assert breakeven.load_state(state_file)["ETHUSDT:LONG"]["stop_price"] == 95.0


def test_sync_drops_baseline_when_flat(state_file):
    breakeven.save_state({"ETHUSDT:LONG": _record()}, state_file)
    client = _Client(positions=[])
    trader = AutoTrader(_opts(), venue="okx")
    trader._trader = client

    moved, message = trader.sync_protection_breakeven(_SYMBOL)

    assert moved is False
    assert message == ""
    assert breakeven.load_state(state_file) == {}
    assert client.plan_calls == []


def test_sync_respects_switch(state_file):
    breakeven.save_state({"ETHUSDT:LONG": _record()}, state_file)
    client = _Client(positions=[_position()], algo_rows=[_stop_row(95.0)])
    trader = AutoTrader(_opts(move_stop_to_breakeven=False), venue="okx")
    trader._trader = client

    moved, message = trader.sync_protection_breakeven(_SYMBOL)

    assert moved is False
    assert client.plan_calls == []


def test_sync_skips_when_algo_query_fails(state_file):
    breakeven.save_state({"ETHUSDT:LONG": _record()}, state_file)
    client = _Client(positions=[_position()], algo_rows=[], algo_ok=False)
    trader = AutoTrader(_opts(), venue="okx")
    trader._trader = client

    moved, message = trader.sync_protection_breakeven(_SYMBOL)

    assert moved is False
    assert client.plan_calls == []


def test_runner_exposes_breakeven_entry(monkeypatch):
    from pa_agent.daemon.runner import DaemonRunner

    assert hasattr(DaemonRunner, "sync_breakeven_stop")
    assert hasattr(DaemonRunner, "_sync_breakeven_stop")

    monkeypatch.delenv(breakeven.INTERVAL_ENV, raising=False)
    assert breakeven.breakeven_interval_s() == breakeven.DEFAULT_INTERVAL_S
    monkeypatch.setenv(breakeven.INTERVAL_ENV, "0")
    assert breakeven.breakeven_interval_s() == 0.0


def test_settings_default_enabled():
    from pa_agent.config.settings import AutoTradeSettings

    assert AutoTradeSettings().move_stop_to_breakeven is True


def test_place_protections_records_baseline(state_file):
    client = _Client(positions=[_position(size=1.0)], algo_rows=[])
    trader = AutoTrader(_opts(), venue="okx")
    trader._trader = client

    trader._place_protections(
        client,
        venue_symbol=_INST,
        decision={
            "stop_loss_price": 95.0,
            "take_profit_price": 110.0,
            "take_profit_price_2": 120.0,
        },
        position_side=POSITION_LONG,
        entry_price=100.0,
        qty=1.0,
    )

    loaded = breakeven.load_state(state_file)
    rec = loaded["ETHUSDT:LONG"]
    assert rec["stop_price"] == 95.0
    assert rec["total_qty"] == 1.0
    assert rec["entry_price"] == 100.0
    assert rec["tp1_qty"] == 0.5
