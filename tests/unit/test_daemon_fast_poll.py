"""C 方案：待办单期间轮询提速（2026-11-19 新增）。

为什么单独测这一个点：attach 把「成交到挂保护单」的延迟压到 0，但限价单成交那一笔
（attach 已带保护单的情况除外）仍要靠补偿链路发现；补偿检查挂在 tick 里，
tick 又按 poll_interval_s 睡 20 秒 —— 只改补偿节流的间隔是没用的。
"""

from __future__ import annotations

from typing import Any

import pytest

from pa_agent.daemon import runner as runner_module
from pa_agent.daemon.runner import (
    DaemonRunner,
    _RESUME_CHECK_FAST_INTERVAL_S,
    _RESUME_CHECK_INTERVAL_S,
)


class _FakeTrader:
    def __init__(self) -> None:
        self.pending: dict[str, Any] | None = {"order_id": "1"}
        self.watch_active = True
        self.resume_calls = 0
        self.last_resume_failure = None

    def _last_pending_trigger(self):
        return self.pending

    def pending_watch_active(self) -> bool:
        return self.watch_active

    def resume_pending_trigger(self):
        self.resume_calls += 1
        return (False, "")


class _Stop:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def wait(self, remaining: float) -> bool:
        self.waits.append(remaining)
        return False


class _Cfg:
    poll_interval_s = 20.0


def _bare_runner(trader: _FakeTrader) -> DaemonRunner:
    runner = DaemonRunner.__new__(DaemonRunner)
    runner._auto_trader = lambda require_enabled=False: trader  # type: ignore[method-assign]
    runner._resume_checked_at = 0.0
    runner._resume_failure_fingerprint = None
    runner._notify_protection_failure_once = lambda t: None  # type: ignore[method-assign]
    runner._notify_trigger_resumed = lambda t: None  # type: ignore[method-assign]
    return runner


@pytest.fixture()
def clock(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: now["t"])
    return now


def test_fresh_pending_is_checked_every_five_seconds(clock):
    trader = _FakeTrader()
    runner = _bare_runner(trader)

    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1000.0

    clock["t"] += _RESUME_CHECK_FAST_INTERVAL_S + 1.0
    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1006.0

    # 只过了 3 秒：5 秒档的下一次检查还没到，不许每轮都打交易所接口。
    clock["t"] += 3.0
    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1006.0


def test_stale_pending_falls_back_to_the_slow_interval(clock):
    trader = _FakeTrader()
    trader.watch_active = False
    runner = _bare_runner(trader)

    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1000.0

    clock["t"] += 30.0
    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1000.0

    clock["t"] += 100.0
    runner._resume_pending_trigger()
    assert runner._resume_checked_at == 1130.0
    assert runner._resume_checked_at - 1000.0 >= _RESUME_CHECK_INTERVAL_S


def test_no_pending_clears_the_failure_fingerprint(clock):
    trader = _FakeTrader()
    trader.pending = None
    trader.watch_active = False
    runner = _bare_runner(trader)
    runner._resume_failure_fingerprint = "abc"

    runner._resume_pending_trigger()

    assert runner._resume_failure_fingerprint is None
    assert trader.resume_calls == 0


def test_sleep_shrinks_to_five_seconds_while_watching(clock):
    trader = _FakeTrader()
    runner = _bare_runner(trader)
    runner._cfg = _Cfg()
    runner._stop = _Stop()

    # 已经跑了 1 秒：5 秒档只剩 4 秒，而不是 20 秒档的 19 秒。
    runner._sleep_until_next_poll(999.0)
    assert runner._stop.waits == [pytest.approx(4.0)]

    trader.watch_active = False
    runner._stop.waits.clear()
    runner._sleep_until_next_poll(999.0)
    assert runner._stop.waits == [pytest.approx(19.0)]


def test_fast_poll_survives_a_broken_trader() -> None:
    class _Broken:
        def pending_watch_active(self):
            raise RuntimeError("boom")

    runner = DaemonRunner.__new__(DaemonRunner)
    runner._auto_trader = lambda require_enabled=False: _Broken()  # type: ignore[method-assign]

    assert runner._fast_poll_due() is False


def test_fast_poll_is_false_when_auto_trade_is_unavailable() -> None:
    runner = DaemonRunner.__new__(DaemonRunner)
    runner._auto_trader = lambda require_enabled=False: None  # type: ignore[method-assign]

    assert runner._fast_poll_due() is False


def test_fast_poll_due_reads_the_trader_flag() -> None:
    trader = _FakeTrader()
    runner = _bare_runner(trader)

    assert runner._fast_poll_due() is True
    trader.watch_active = False
    assert runner._fast_poll_due() is False
