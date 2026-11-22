"""多笔待成交委托的补偿跟踪（2026-11-19 线上事故回归）。

背景：`_last_pending_trigger()` 只返回「最新一条」pending 记录，更早的
live 挂单在更新的 pending 结案之后会被永久忽略 —— 11-18 22:06 挂出的
空单在 11-19 12:01 成交后没有任何补挂，仓位一直裸奔。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pa_agent.trading.auto_trader import AutoTrader


def _opts(log_path: Path) -> dict[str, Any]:
    return {
        "enabled": True,
        "dry_run": False,
        "min_confidence": 60,
        "max_notional_usdt": 100.0,
        "max_daily_orders": 0,
        "require_stop_loss": True,
        "market_type": "futures",
        "margin_mode": "cross",
        "leverage": 10,
        "log_path": str(log_path),
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _pending(order_id: str, ts: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ts": ts,
        "order_id": order_id,
        "symbol": "ETHUSDT",
        "pending_fill": True,
        "protection_plan": [
            {"kind": "stop_loss", "trigger_price": 1810.21, "qty": 1.11},
        ],
    }
    row.update(extra)
    return row


def _resumed(order_id: str, status: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"kind": "trigger-resumed", "order_id": order_id, "status": status}
    row.update(extra)
    return row


def test_older_live_order_is_still_tracked_after_a_newer_one_is_resolved(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write(
        log,
        [
            _pending("A", "2026-11-18T22:06:20+08:00"),
            _pending("B", "2026-11-19T01:03:00+08:00", pending_fill=False, pending_trigger=True),
            _resumed("B", "resumed", fill_confirmed=True),
        ],
    )
    trader = AutoTrader(_opts(log), venue="okx")
    assert [item["order_id"] for item in trader._pending_triggers()] == ["A"]
    assert trader._last_pending_trigger()["order_id"] == "A"


def test_partial_resolution_keeps_the_order_pending(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write(log, [_pending("B", "2026-11-19T01:03:00+08:00"), _resumed("B", "partial")])
    trader = AutoTrader(_opts(log), venue="okx")
    assert [item["order_id"] for item in trader._pending_triggers()] == ["B"]


def test_gave_up_without_fill_confirmation_is_not_terminal(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write(log, [_pending("A", "2026-11-18T22:06:20+08:00"), _resumed("A", "gave-up")])
    trader = AutoTrader(_opts(log), venue="okx")
    assert [item["order_id"] for item in trader._pending_triggers()] == ["A"]


def test_resume_runs_once_per_pending_record(tmp_path: Path, monkeypatch: Any) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write(log, [_pending("A", "2026-11-18T22:06:20+08:00"), _pending("B", "2026-11-19T01:03:00+08:00")])
    trader = AutoTrader(_opts(log), venue="okx")
    calls: list[str] = []

    def fake_resume(pending: dict[str, Any]) -> tuple[bool, str]:
        calls.append(str(pending["order_id"]))
        if pending["order_id"] == "A":
            return True, "A 补挂 3/3"
        return False, ""

    monkeypatch.setattr(trader, "_resume_one_pending", fake_resume)
    handled, message = trader.resume_pending_trigger()
    # 新的在前：B（11-19）优先于 A（11-18）
    assert calls == ["B", "A"]
    assert handled is True
    assert message == "A 补挂 3/3"


def test_no_pending_clears_the_attempt_counters(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    log.write_text("", encoding="utf-8")
    trader = AutoTrader(_opts(log), venue="okx")
    trader._resume_unknown_counts["old"] = 2
    trader._resume_fail_counts["old"] = 1
    assert trader.resume_pending_trigger() == (False, "")
    assert trader._resume_unknown_counts == {}
    assert trader._resume_fail_counts == {}