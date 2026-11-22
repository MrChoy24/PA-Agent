"""补偿链路告警降噪（2026-11-20）：陈旧待办结案 + 钉钉失败告警去重。

背景：2026-11-19 线上，11-17 05:34 的一笔旧 pending 记录成交一直确认不了，
补偿链路每 120 秒重查一次、每次重试 attempts +1 就换一个告警指纹，
22:33:46 / 22:35:44 / 22:37:44 连推三条「仓位裸奔」，最后落 gave-up。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pa_agent.daemon.runner import DaemonRunner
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


def _write_pending(log_path: Path, *, hours_old: float, order_id: str = "OLD-1") -> None:
    ts = datetime.now(timezone.utc) - timedelta(hours=hours_old)
    record = {
        "ts": ts.isoformat(),
        "venue": "okx",
        "symbol": "ETHUSDT",
        "order_id": order_id,
        "pending_fill": True,
        "side": "buy",
        "position_side": "long",
        "trigger_price": 2000.0,
        "protection_plan": [
            {"kind": "stop_loss", "trigger_price": 1990.0, "qty": 0.04, "problem": ""},
        ],
    }
    log_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


class _FlatClient:
    """订单成交状态可配、账户永远没有持仓（仓位早被平掉）。"""

    def __init__(self, *, state: str = "", fill_sz: float = 0.0) -> None:
        self._state = state
        self._fill_sz = fill_sz
        self.fill_queries = 0

    def list_positions(self):
        return True, "OKX 持仓 0 个", []

    def _order_fill_info(self, inst_id: str, ord_id: str, *, retries: int = 3):
        self.fill_queries += 1
        return {"state": self._state, "fill_sz": self._fill_sz, "avg_px": 0.0}


def test_unknown_fill_state_is_closed_after_the_ttl(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write_pending(log, hours_old=72.0)
    trader = AutoTrader(_opts(log), venue="okx")
    client = _FlatClient(state="", fill_sz=0.0)
    trader._trader = client

    # 前两轮只是「查不到」白等，第三轮越过 unknown 阈值后按 TTL 结案。
    assert trader.resume_pending_trigger() == (False, "")
    assert trader.resume_pending_trigger() == (False, "")
    assert trader.resume_pending_trigger() == (False, "")

    assert trader._pending_triggers() == [], "超过 TTL 的陈旧待办必须落终态"
    assert trader._resume_unknown_counts == {}
    assert trader._resume_fail_counts == {}


def test_fresh_unknown_fill_state_keeps_waiting(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write_pending(log, hours_old=1.0)
    trader = AutoTrader(_opts(log), venue="okx")
    trader._trader = _FlatClient(state="", fill_sz=0.0)

    for _ in range(4):
        assert trader.resume_pending_trigger() == (False, "")

    assert [row["order_id"] for row in trader._pending_triggers()] == ["OLD-1"], (
        "新鲜记录不能被 TTL 误杀，必须继续等成交"
    )


def test_filled_order_whose_position_is_gone_is_closed(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    _write_pending(log, hours_old=2.0)
    trader = AutoTrader(_opts(log), venue="okx")
    client = _FlatClient(state="filled", fill_sz=0.04)
    trader._trader = client

    for _ in range(5):
        assert trader.resume_pending_trigger() == (False, "")
        assert [row["order_id"] for row in trader._pending_triggers()] == ["OLD-1"]

    # 第 6 轮连续无持仓 → 仓位早平掉了，保护单不再需要
    assert trader.resume_pending_trigger() == (False, "")
    assert trader._pending_triggers() == []
    assert trader._resume_flat_counts == {}


def test_ttl_zero_disables_the_expiry(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("PA_AGENT_PENDING_TTL_HOURS", "0")
    log = tmp_path / "auto_orders.jsonl"
    _write_pending(log, hours_old=720.0)
    trader = AutoTrader(_opts(log), venue="okx")
    trader._trader = _FlatClient(state="", fill_sz=0.0)

    for _ in range(4):
        trader.resume_pending_trigger()

    assert [row["order_id"] for row in trader._pending_triggers()] == ["OLD-1"]


class _Pusher:
    def __init__(self) -> None:
        self.reports: list[dict[str, Any]] = []

    def __call__(self, trader: Any) -> None:
        self.reports.append(dict(trader.last_resume_failure))


def _runner() -> DaemonRunner:
    runner = DaemonRunner.__new__(DaemonRunner)
    runner._resume_failure_fingerprint = False
    return runner


def _report(**overrides: Any) -> dict[str, Any]:
    report = {
        "order_id": "4105803477362151424",
        "symbol": "ETHUSDT",
        "position_side": "long",
        "attempts": 1,
        "final": False,
        "reasons": ["stop_loss: OKX 错误 1 51088"],
    }
    report.update(overrides)
    return report


def test_failure_alert_is_pushed_at_most_twice_per_order() -> None:
    runner = _runner()
    push = _Pusher()
    runner._notify_protection_failure = push
    trader = SimpleNamespace(last_resume_failure=None)

    for attempts, reasons in ((1, ["1/3"]), (2, ["2/3"]), (3, ["3/3"])):
        trader.last_resume_failure = _report(attempts=attempts, reasons=reasons)
        runner._notify_protection_failure_once(trader)

    assert len(push.reports) == 1, "重试中 attempts 递增不该重复推送"

    trader.last_resume_failure = _report(attempts=3, final=True, reasons=["3/3 已放弃"])
    runner._notify_protection_failure_once(trader)
    runner._notify_protection_failure_once(trader)

    assert len(push.reports) == 2, "终态再推一条，同一终态不重复"
    assert push.reports[1]["final"] is True


def test_a_different_order_is_a_different_alert() -> None:
    runner = _runner()
    push = _Pusher()
    runner._notify_protection_failure = push
    trader = SimpleNamespace(last_resume_failure=_report())
    runner._notify_protection_failure_once(trader)

    trader.last_resume_failure = _report(order_id="OTHER-2")
    runner._notify_protection_failure_once(trader)

    assert len(push.reports) == 2
