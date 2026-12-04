"""仓位保护巡检（pa_agent/daemon/protection_audit.py）单元测试。"""
from __future__ import annotations

import json

import pytest

from pa_agent.daemon import protection_audit as audit


def _pos(symbol="ETH-USDT-SWAP", side="long", contracts="1.0", entry="1600"):
    return {
        "symbol": symbol,
        "position_side": side,
        "contracts": contracts,
        "entry_price": entry,
        "mark_price": "1590",
        "unrealized_pnl": "-0.1",
    }


def test_has_stop_order_okx_sl_trigger():
    assert audit.has_stop_order([{"slTriggerPx": "1590", "tpTriggerPx": ""}]) is True


def test_has_stop_order_rejects_take_profit_only():
    # 只有止盈腿不能算保护：价格反向时它永远不会触发。
    assert audit.has_stop_order([{"tpTriggerPx": "1700", "slTriggerPx": ""}]) is False
    assert audit.has_stop_order([]) is False
    assert audit.has_stop_order(None) is False


def test_has_stop_order_binance_trigger_price():
    assert (
        audit.has_stop_order([{"type": "STOP_MARKET", "triggerPrice": "1590"}]) is True
    )
    assert audit.has_stop_order([{"type": "TAKE_PROFIT_MARKET", "triggerPrice": "1700"}]) is False


def test_unprotected_positions_flags_bare_position():
    findings = audit.unprotected_positions(
        [_pos()], {"ETH-USDT-SWAP": [{"tpTriggerPx": "1700"}]}
    )
    assert len(findings) == 1
    assert findings[0]["symbol"] == "ETH-USDT-SWAP"
    assert findings[0]["position_side"] == "long"
    assert findings[0]["has_take_profit"] is True


def test_unprotected_positions_keeps_protected_position():
    findings = audit.unprotected_positions(
        [_pos()], {"ETH-USDT-SWAP": [{"slTriggerPx": "1590"}]}
    )
    assert findings == []


def test_unprotected_positions_skips_failed_query():
    # 查询失败（None）= 不知道，不能当裸仓误报。
    assert audit.unprotected_positions([_pos()], {"ETH-USDT-SWAP": None}) == []
    # 完全没查过的品种同样跳过。
    assert audit.unprotected_positions([_pos()], {}) == []


def test_unprotected_positions_ignores_flat_and_empty_side():
    assert audit.unprotected_positions([_pos(contracts="0")], {"ETH-USDT-SWAP": []}) == []
    assert audit.unprotected_positions([_pos(side="")], {"ETH-USDT-SWAP": []}) == []


def test_should_alert_cooldown():
    item = _pos()
    assert audit.should_alert(item, {}, now=1000.0) is True
    assert audit.should_alert(item, {"ETH-USDT-SWAP:long": 1000.0}, now=1200.0) is False
    assert audit.should_alert(item, {"ETH-USDT-SWAP:long": 1000.0}, now=1000.0 + 3601) is True


def test_state_roundtrip(tmp_path):
    path = tmp_path / "audit.json"
    audit.save_state({"ETH-USDT-SWAP:long": 123.5}, path)
    assert audit.load_state(path) == {"ETH-USDT-SWAP:long": 123.5}
    assert json.loads(path.read_text(encoding="utf-8"))["alerts"]["ETH-USDT-SWAP:long"] == 123.5
    # 坏文件按「没告警过」处理，不让巡检挂掉。
    path.write_text("{not json", encoding="utf-8")
    assert audit.load_state(path) == {}


def test_audit_interval_env(monkeypatch):
    monkeypatch.setenv(audit.AUDIT_INTERVAL_ENV, "0")
    assert audit.audit_interval_s() == 0
    monkeypatch.setenv(audit.AUDIT_INTERVAL_ENV, "120")
    assert audit.audit_interval_s() == 120
    monkeypatch.setenv(audit.AUDIT_INTERVAL_ENV, "bogus")
    assert audit.audit_interval_s() == audit.DEFAULT_INTERVAL_S
    monkeypatch.delenv(audit.AUDIT_INTERVAL_ENV)
    assert audit.audit_interval_s() == audit.DEFAULT_INTERVAL_S


def test_format_alert_mentions_symbol_and_action():
    title, body = audit.format_alert([_pos()], ts_text="2026-11-27T01:00:00+08:00")
    assert "1 个持仓没有止损" in title
    assert "ETH-USDT-SWAP" in body
    assert "人工补挂止损" in body
    assert "2026-11-27T01:00:00+08:00" in body


def test_runner_exposes_audit_entry():
    from pa_agent.daemon.runner import DaemonRunner

    assert callable(getattr(DaemonRunner, "audit_protections", None))
    assert callable(getattr(DaemonRunner, "_audit_protections_impl", None))
