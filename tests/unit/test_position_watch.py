"""持仓变化监控（2026-11-22）：把交易所侧的止盈/止损成交变成可见事件。

背景：容器只盯自己挂出但还没成交的委托，仓位建立之后 TP/SL 在交易所侧触发
既不写流水也不推钉钉 —— 11-22 两笔止盈（净 +1.08 USDT）只能靠事后对账成交
明细发现，每天 08:00-18:00 的停机窗口更是完全看不到。这里比对持仓快照，产出
开仓 / 加仓 / 减仓 / 平仓四类事件，写流水并推钉钉。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa_agent.daemon import position_watch as pw
from pa_agent.daemon.runner import DaemonRunner


def _pos(
    symbol: str = "ETHUSDT",
    side: str = "long",
    contracts: float = 1.17,
    entry: float = 1699.4,
    mark: float = 1710.0,
    pnl: float = 1.2,
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "position_side": side,
        "contracts": contracts,
        "entry_price": entry,
        "mark_price": mark,
        "unrealized_pnl": pnl,
    }


def test_snapshot_keeps_only_live_positions() -> None:
    snapshot = pw.snapshot_from_positions(
        [
            _pos(),
            _pos(side="short", contracts=0.0),
            {"symbol": "", "position_side": "long", "contracts": 1.0},
            {"symbol": "BTCUSDT", "position_side": "net", "contracts": 1.0},
            {"symbol": "BTCUSDT", "position_side": "long", "contracts": "abc"},
        ]
    )
    assert list(snapshot) == ["ETHUSDT:long"]
    entry = snapshot["ETHUSDT:long"]
    assert entry["contracts"] == 1.17
    assert entry["entry_price"] == 1699.4


@pytest.mark.parametrize(
    "before_qty, after_qty, kind",
    [
        (None, 1.17, pw.KIND_OPENED),
        (1.0, 1.17, pw.KIND_INCREASED),
        (1.17, 0.58, pw.KIND_REDUCED),
        (0.57, None, pw.KIND_CLOSED),
    ],
)
def test_diff_reports_each_transition(
    before_qty: float | None, after_qty: float | None, kind: str
) -> None:
    key = "ETHUSDT:long"
    before = {key: _pos(contracts=before_qty)} if before_qty is not None else {}
    after = {key: _pos(contracts=after_qty)} if after_qty is not None else {}
    events = pw.diff_snapshots(before, after)
    assert len(events) == 1
    event = events[0]
    assert event["kind"] == kind
    assert event["symbol"] == "ETHUSDT"
    assert event["position_side"] == "long"
    assert event["previous_contracts"] == (before_qty or 0.0)
    assert event["current_contracts"] == (after_qty or 0.0)
    assert event["delta_contracts"] == pytest.approx((after_qty or 0.0) - (before_qty or 0.0))
    assert event["entry_price"] == 1699.4, "平仓时入场价只能从旧快照取"


def test_float_jitter_is_not_an_event() -> None:
    before = {"k": _pos(contracts=1.17)}
    after = {"k": _pos(contracts=1.1700000000000002)}
    assert pw.diff_snapshots(before, after) == []


def test_format_event_marks_closed_position() -> None:
    event = pw.diff_snapshots({"k": _pos(contracts=0.57)}, {})[0]
    title, body = pw.format_event(event, ts_text="2026-11-22T23:10:00+08:00")
    assert title == "🏁 [PA 平仓] ETHUSDT 🟢多"
    assert "**张数**：0.57 → **0**（-0.57 张）" in body
    assert "**入场均价**：1699.4" in body
    assert "**备注**：仓位已清空（TP/SL 触发或手动平仓）" in body
    assert "> 时间：2026-11-22T23:10:00+08:00" in body


@pytest.mark.parametrize(
    "before_qty, after_qty, expected_title, expected_note",
    [
        (0.0, 1.17, "📈 [PA 开仓] ETHUSDT 🟢多", "新开仓位"),
        (1.0, 1.17, "➕ [PA 加仓] ETHUSDT 🟢多", "同向加仓"),
        (1.17, 0.58, "🎯 [PA 减仓] ETHUSDT 🟢多", "部分平仓"),
        (0.57, 0.0, "🏁 [PA 平仓] ETHUSDT 🟢多", "仓位已清空"),
    ],
)
def test_format_event_titles_and_notes_for_every_kind(
    before_qty: float,
    after_qty: float,
    expected_title: str,
    expected_note: str,
) -> None:
    before = {"ETHUSDT:long": _pos(contracts=before_qty)} if before_qty > 0 else {}
    after = {"ETHUSDT:long": _pos(contracts=after_qty)} if after_qty > 0 else {}
    event = pw.diff_snapshots(before, after)[0]
    title, body = pw.format_event(event)
    assert title == expected_title
    assert expected_note in body
    assert "**张数**：" in body and "**入场均价**：" in body
    assert "时间：" not in body


def test_format_event_shows_mark_price_only_when_present() -> None:
    event = pw.diff_snapshots({"k": _pos(contracts=0.57)}, {})[0]
    assert "参考价" not in pw.format_event(event)[1]

    with_mark = dict(event, mark_price=1712.5)
    body = pw.format_event(with_mark)[1]
    assert "**入场均价**：1699.4　**参考价**：1712.5" in body


def test_position_watch_does_not_import_trading_or_qt() -> None:
    import ast
    import io

    tree = ast.parse(io.open(pw.__file__, encoding="utf-8").read())
    forbidden = ("pa_agent.trading", "PyQt", "pa_agent.gui")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert not any(name.startswith(prefix) for prefix in forbidden), name


def test_snapshot_roundtrip_without_temp_leaks(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "snap.json"
    snapshot = pw.snapshot_from_positions([_pos()])
    pw.write_snapshot(snapshot, path)

    assert pw.read_snapshot(path) == snapshot
    assert [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"] == []


def test_read_snapshot_tolerates_broken_json(tmp_path: Path) -> None:
    path = tmp_path / "snap.json"
    path.write_text("{not json", encoding="utf-8")
    assert pw.read_snapshot(path) is None
    assert pw.read_snapshot(tmp_path / "missing.json") is None


def test_read_snapshot_rejects_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "snap.json"
    path.write_text(json.dumps(["a"]), encoding="utf-8")
    assert pw.read_snapshot(path) is None
    path.write_text(json.dumps({"positions": [1, 2]}), encoding="utf-8")
    assert pw.read_snapshot(path) is None


def test_env_overrides_paths_and_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap = tmp_path / "a.json"
    events = tmp_path / "b.jsonl"
    monkeypatch.setenv(pw.SNAPSHOT_PATH_ENV, str(snap))
    monkeypatch.setenv(pw.EVENTS_PATH_ENV, str(events))
    monkeypatch.setenv(pw.WATCH_INTERVAL_ENV, "0")
    assert pw.default_snapshot_path() == snap
    assert pw.events_path() == events
    assert pw.watch_interval_s() == 0.0, "0 表示关闭，不能被当成非法值回落默认"

    monkeypatch.setenv(pw.WATCH_INTERVAL_ENV, "abc")
    assert pw.watch_interval_s() == pw.DEFAULT_INTERVAL_S
    monkeypatch.setenv(pw.WATCH_INTERVAL_ENV, "-5")
    assert pw.watch_interval_s() == pw.DEFAULT_INTERVAL_S


def test_event_record_carries_ts_and_source() -> None:
    record = pw.event_record({"kind": pw.KIND_OPENED, "symbol": "ETHUSDT"}, ts_text="T")
    assert record["ts"] == "T"
    assert record["source"] == "position-watch"
    assert record["kind"] == pw.KIND_OPENED


# ── runner 侧接线 ────────────────────────────────────────────────────────────


class _FakeClient:
    """底层交易所客户端（只有它才有 list_positions）。"""

    def __init__(self, positions: list[dict[str, object]], *, ok: bool = True, message: str = "") -> None:
        self.positions = list(positions)
        self.ok = ok
        self.message = message
        self.calls = 0

    def list_positions(self):
        self.calls += 1
        return self.ok, self.message, list(self.positions)


class _FakeTrader:
    """Provider 包装层：故意**不**暴露 list_positions。

    2026-11-22 实测踩坑：runner 里对 AutoTrader 直接 getattr(trader,
    "list_positions") 拿到 None，静默退出，三轮 tick 既没有快照也没有任何日志。
    所以这里不让 FakeTrader 有 list_positions —— 谁改回直取，测试立刻红。
    """

    def __init__(self, positions: list[dict[str, object]], *, ok: bool = True, message: str = "") -> None:
        self.client = _FakeClient(positions, ok=ok, message=message)

    def _client(self) -> _FakeClient:
        return self.client


def _bare_runner(trader: _FakeTrader) -> DaemonRunner:
    runner = DaemonRunner.__new__(DaemonRunner)
    runner._cfg = SimpleNamespace(settings=None)  # type: ignore[assignment]
    runner._position_checked_at = 0.0
    runner._position_snapshot = None
    runner._auto_trader = lambda **kwargs: trader  # type: ignore[method-assign]
    return runner


def _patch_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, interval: str = "60"
) -> tuple[Path, Path, list[tuple[str, str]]]:
    snap = tmp_path / "logs" / "snap.json"
    events = tmp_path / "trade" / "events.jsonl"
    monkeypatch.setenv(pw.SNAPSHOT_PATH_ENV, str(snap))
    monkeypatch.setenv(pw.EVENTS_PATH_ENV, str(events))
    monkeypatch.setenv(pw.WATCH_INTERVAL_ENV, interval)
    pushed: list[tuple[str, str]] = []
    from pa_agent.notify import dingtalk_notifier

    monkeypatch.setattr(
        dingtalk_notifier,
        "send_markdown",
        lambda title, content, **kwargs: pushed.append((title, content)) or True,
    )
    return snap, events, pushed


def test_first_run_only_builds_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap, events, pushed = _patch_env(monkeypatch, tmp_path)
    runner = _bare_runner(_FakeTrader([_pos()]))
    runner._watch_positions()

    assert pushed == [], "首次运行不该把既有仓位报成刚开仓"
    assert not events.exists()
    assert pw.read_snapshot(snap) is not None


def test_change_pushes_event_and_writes_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap, events, pushed = _patch_env(monkeypatch, tmp_path)
    trader = _FakeTrader([_pos()])
    runner = _bare_runner(trader)
    runner._watch_positions()
    assert pushed == []

    runner._position_checked_at = 0.0
    trader.client.positions = [_pos(contracts=0.58)]
    runner._watch_positions()

    assert len(pushed) == 1
    assert "减仓" in pushed[0][0]
    records = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["kind"] == pw.KIND_REDUCED
    assert records[0]["source"] == "position-watch"


def test_restart_compares_against_disk_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap, events, pushed = _patch_env(monkeypatch, tmp_path)
    pw.write_snapshot(pw.snapshot_from_positions([_pos(contracts=1.17)]), snap)

    runner = _bare_runner(_FakeTrader([]))
    runner._watch_positions()

    assert len(pushed) == 1
    assert "🏁 [PA 平仓]" in pushed[0][0]
    assert "1.17 → **0**" in pushed[0][1], "停机期间被 TP/SL 打掉的仓位必须在开机第一轮补报"
    assert events.exists()


def test_throttle_skips_within_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_env(monkeypatch, tmp_path)
    trader = _FakeTrader([_pos()])
    runner = _bare_runner(trader)
    runner._watch_positions()
    runner._watch_positions()

    assert trader.client.calls == 1


def test_zero_interval_disables_watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_env(monkeypatch, tmp_path, interval="0")
    trader = _FakeTrader([_pos()])
    runner = _bare_runner(trader)
    runner._watch_positions()

    assert trader.client.calls == 0


def test_query_failure_is_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap, events, pushed = _patch_env(monkeypatch, tmp_path)
    runner = _bare_runner(_FakeTrader([], ok=False, message="boom"))
    runner._watch_positions()

    assert pushed == []
    assert pw.read_snapshot(snap) is None, "查询失败不能把空持仓写成基线"


def test_unexpected_exception_is_swallowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_env(monkeypatch, tmp_path)
    trader = _FakeTrader([_pos()])
    trader.client.list_positions = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    runner = _bare_runner(trader)
    runner._watch_positions()  # 不得抛出

