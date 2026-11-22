"""守护进程心跳（2026-11-20）：健康检查不再依赖外网。

原来的 healthcheck 会真的拉一次行情，代理握手超时一次容器就翻 unhealthy；
心跳只回答「进程还在跑 tick 吗」—— 文件新鲜 + 记录的 pid 还活着。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from pa_agent.daemon import heartbeat as hb
from pa_agent.daemon.runner import DaemonRunner


def test_write_then_read_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "daemon.heartbeat.json"
    hb.write_heartbeat(path, phase="tick", rounds=3, analyses=1)

    data = hb.read_heartbeat(path)
    assert data is not None
    assert data["pid"] == os.getpid()
    assert data["phase"] == "tick"
    assert data["rounds"] == 3
    assert data["analyses"] == 1
    assert abs(float(data["ts"]) - time.time()) < 30.0
    # 原子写留下的临时文件必须清理干净，否则 logs/ 会越积越多
    assert [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"] == []


def test_fresh_heartbeat_is_healthy(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    hb.write_heartbeat(path)

    ok, problems = hb.check_heartbeat(path)
    assert ok is True
    assert problems == []


def test_missing_file_is_reported(tmp_path: Path) -> None:
    ok, problems = hb.check_heartbeat(tmp_path / "nope.json")
    assert ok is False
    assert len(problems) == 1
    assert "不存在" in problems[0]


def test_corrupt_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    path.write_text("{not json", encoding="utf-8")
    ok, problems = hb.check_heartbeat(path)
    assert ok is False
    assert "损坏" in problems[0]


def test_non_dict_payload_is_treated_as_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    path.write_text("[]", encoding="utf-8")
    assert hb.read_heartbeat(path) is None
    ok, problems = hb.check_heartbeat(path)
    assert ok is False
    assert "损坏" in problems[0]


def test_stale_heartbeat_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    hb.write_heartbeat(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["ts"] = time.time() - 3600
    path.write_text(json.dumps(data), encoding="utf-8")

    ok, problems = hb.check_heartbeat(path)
    assert ok is False
    assert any("过期" in item for item in problems)


def test_dead_pid_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """心跳新、但记录的那个进程已经不在了 —— 容器该被判红。

    走 instance_lock._pid_alive：Windows 上 os.kill(pid, 0) 会真的杀人。
    """
    monkeypatch.setattr(
        "pa_agent.util.instance_lock._pid_alive", lambda pid: False, raising=True
    )
    path = tmp_path / "hb.json"
    hb.write_heartbeat(path)

    ok, problems = hb.check_heartbeat(path)
    assert ok is False
    assert any("已不存在" in item for item in problems)


def test_env_overrides_path_and_thresholds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "custom.json"
    monkeypatch.setenv(hb.HEARTBEAT_PATH_ENV, str(path))
    monkeypatch.setenv(hb.HEARTBEAT_MAX_AGE_ENV, "5")
    monkeypatch.setenv(hb.HEARTBEAT_INTERVAL_ENV, "2")

    assert hb.default_heartbeat_path() == path
    assert hb.heartbeat_max_age_s() == pytest.approx(5.0)
    assert hb.heartbeat_interval_s() == pytest.approx(2.0)

    hb.write_heartbeat()  # 不传 path，落到 env 指定位置
    assert path.exists()


@pytest.mark.parametrize("bad", ["", "abc", "0", "-3"])
def test_invalid_env_falls_back_to_defaults(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(hb.HEARTBEAT_MAX_AGE_ENV, bad)
    monkeypatch.setenv(hb.HEARTBEAT_INTERVAL_ENV, bad)
    assert hb.heartbeat_max_age_s() == hb.DEFAULT_MAX_AGE_S
    assert hb.heartbeat_interval_s() == hb.DEFAULT_INTERVAL_S


def test_write_failure_never_raises(tmp_path: Path) -> None:
    """logs 不可写时只能 warning —— 心跳挂掉不该把守护进程带崩。"""
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x", encoding="utf-8")
    hb.write_heartbeat(blocker / "hb.json")  # 不该抛异常


class _BareRunner:
    pass


def _bare_runner() -> DaemonRunner:
    runner = DaemonRunner.__new__(DaemonRunner)
    runner._rounds = 2
    runner._analyses = 1
    runner._heartbeat_stop = threading.Event()
    runner._heartbeat_thread = None
    runner._heartbeat_phase = "tick"
    return runner


def test_start_writes_immediately_then_stop_records_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(hb, "write_heartbeat", lambda **kw: calls.append(kw))
    monkeypatch.setattr(hb, "heartbeat_interval_s", lambda: 60.0)

    runner = _bare_runner()
    runner._start_heartbeat()
    assert calls and calls[0]["phase"] == "tick", "启动时必须先同步写一次"
    assert calls[0]["rounds"] == 2
    thread = runner._heartbeat_thread
    assert thread is not None and thread.is_alive()

    runner.request_stop = lambda *a: None  # type: ignore[method-assign]
    runner._stop_heartbeat()
    assert calls[-1]["phase"] == "stopped"
    assert runner._heartbeat_phase == "stopped"
    assert runner._heartbeat_thread is not None
    assert not runner._heartbeat_thread.is_alive()


def test_start_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(hb, "write_heartbeat", lambda **kw: calls.append(kw))
    monkeypatch.setattr(hb, "heartbeat_interval_s", lambda: 60.0)

    runner = _bare_runner()
    runner._start_heartbeat()
    first = runner._heartbeat_thread
    runner._start_heartbeat()
    assert runner._heartbeat_thread is first, "重复调用不该起第二个线程"
    runner._stop_heartbeat()

