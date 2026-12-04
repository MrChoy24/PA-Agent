"""单品种周期覆盖（2026-11-28 第一期，settings.json 的 symbol_overrides）纯单测。

覆盖四块：
1. 品种归一键：ETH-USDT-SWAP / ethusdt / ETH_USDT 都要能对上同一项配置。
2. Settings 反序列化：timeframe 统一小写、bar_count 默认 0（= 用全局）。
3. MultiSymbolRunner 逐品种应用覆盖；无法识别的周期只回落、不许抛异常。
4. 状态文件记录周期：周期变了旧的「最后一根已分析 K 线」必须作废，
   否则从 30m 改成 4h 后会一直跳过这根 4h K 线。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pa_agent.config.settings import (
    Settings,
    normalize_symbol_key,
    resolve_symbol_override,
)
from pa_agent.daemon.config import DaemonConfig


def _config(**overrides: Any) -> DaemonConfig:
    cfg = DaemonConfig(
        settings=Settings(),
        settings_path=Path("config/settings.json"),
        symbol="ETHUSDT",
        timeframe="30m",
        data_source="okx",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


# ── 1. 归一键 ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ETHUSDT", "ETHUSDT"),
        ("ethusdt", "ETHUSDT"),
        ("ETH-USDT-SWAP", "ETHUSDT"),
        ("ETH_USDT", "ETHUSDT"),
        ("BTCUSDT_PERP", "BTCUSDT"),
        ("  sol-usdt  ", "SOLUSDT"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_symbol_key(raw: Any, expected: str) -> None:
    assert normalize_symbol_key(raw) == expected


# ── 2. Settings 反序列化与解析 ───────────────────────────────────────────────


def test_symbol_overrides_are_parsed_and_resolved() -> None:
    settings = Settings.model_validate(
        {
            "symbol_overrides": {
                "ETH-USDT-SWAP": {"timeframe": "1H ", "bar_count": 300},
                "solusdt": {"timeframe": "4h"},
            }
        }
    )

    eth = resolve_symbol_override(settings, "ETHUSDT")
    assert eth is not None
    assert eth.timeframe == "1h"  # 统一小写去空白
    assert eth.bar_count == 300

    sol = resolve_symbol_override(settings, "SOL-USDT-SWAP")
    assert sol is not None
    assert sol.timeframe == "4h"
    assert sol.bar_count == 0  # 0 = 用全局

    assert resolve_symbol_override(settings, "BTCUSDT") is None


def test_symbol_overrides_ignore_unknown_fields() -> None:
    """写错的键不能把整份配置炸掉（extra=ignore），但也只认这两个字段。"""
    settings = Settings.model_validate(
        {
            "symbol_overrides": {
                "ETHUSDT": {"timeframe": "1h", "leverage": 20, "foo": "bar"},
            }
        }
    )
    eth = resolve_symbol_override(settings, "ETHUSDT")
    assert eth is not None
    assert eth.timeframe == "1h"
    assert not hasattr(eth, "leverage")


def test_default_settings_have_no_overrides() -> None:
    settings = Settings()
    assert settings.symbol_overrides == {}
    assert resolve_symbol_override(settings, "ETHUSDT") is None
    assert resolve_symbol_override(None, "ETHUSDT") is None


# ── 3. MultiSymbolRunner 应用覆盖 ───────────────────────────────────────────


def _build_runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: dict[str, Any], symbols: tuple[str, ...]):
    import pa_agent.daemon.multi_runner as mr

    created: list[DaemonConfig] = []

    class FakeRunner:
        def __init__(self, config: DaemonConfig, **_kwargs: Any) -> None:
            created.append(config)
            self._rounds = 0
            self._analyses = 0

        def build(self) -> None:
            return None

        def tick(self, **_kwargs: Any) -> Any:
            from pa_agent.daemon.runner import AnalysisOutcome

            return AnalysisOutcome(ran=False, reason="skip")

    monkeypatch.setattr(mr, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(mr, "DaemonRunner", FakeRunner)

    settings = Settings.model_validate({"symbol_overrides": overrides})
    runner = mr.MultiSymbolRunner(_config(settings=settings, symbols=symbols))
    return runner, created


def test_runner_applies_per_symbol_timeframe_and_bar_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _config(timeframe="30m", bar_count=100, symbols=("ETHUSDT", "BTCUSDT"))
    import pa_agent.daemon.multi_runner as mr

    created: list[DaemonConfig] = []

    class FakeRunner:
        def __init__(self, config: DaemonConfig, **_kwargs: Any) -> None:
            created.append(config)
            self._rounds = 0
            self._analyses = 0

    monkeypatch.setattr(mr, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(mr, "DaemonRunner", FakeRunner)
    cfg.settings = Settings.model_validate(
        {"symbol_overrides": {"ETHUSDT": {"timeframe": "1h", "bar_count": 300}}}
    )

    mr.MultiSymbolRunner(cfg)

    by_symbol = {c.symbol: c for c in created}
    assert by_symbol["ETHUSDT"].timeframe == "1h"
    assert by_symbol["ETHUSDT"].bar_count == 300
    # 未配置的品种保持全局值
    assert by_symbol["BTCUSDT"].timeframe == "30m"
    assert by_symbol["BTCUSDT"].bar_count == 100
    assert by_symbol["ETHUSDT"].symbols == ("ETHUSDT",)


def test_runner_falls_back_on_unknown_timeframe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """一个品种写错周期只回落全局，不许让整个守护进程起不来。"""
    cfg = _config(timeframe="30m", symbols=("ETHUSDT",))
    import pa_agent.daemon.multi_runner as mr

    created: list[DaemonConfig] = []

    class FakeRunner:
        def __init__(self, config: DaemonConfig, **_kwargs: Any) -> None:
            created.append(config)
            self._rounds = 0
            self._analyses = 0

    monkeypatch.setattr(mr, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(mr, "DaemonRunner", FakeRunner)
    cfg.settings = Settings.model_validate(
        {"symbol_overrides": {"ETHUSDT": {"timeframe": "7x"}}}
    )

    mr.MultiSymbolRunner(cfg)

    assert [c.timeframe for c in created] == ["30m"]


def test_runner_without_overrides_keeps_global(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner, created = _build_runner(monkeypatch, tmp_path, {}, ("ETHUSDT",))
    assert [c.timeframe for c in created] == ["30m"]
    assert runner is not None


# ── 4. 状态文件记录周期 ─────────────────────────────────────────────────────


def _state_runner(tmp_path: Path, timeframe: str):
    from pa_agent.daemon.runner import DaemonRunner

    obj = DaemonRunner.__new__(DaemonRunner)
    obj._cfg = _config(timeframe=timeframe)
    obj._state_path = tmp_path / "daemon_state_ETHUSDT.json"
    obj._last_analyzed_bar_ts = 0.0
    return obj


def test_state_file_ignores_ts_when_timeframe_changed(tmp_path: Path) -> None:
    path = tmp_path / "daemon_state_ETHUSDT.json"
    path.write_text(
        json.dumps({"last_analyzed_bar_ts": 1000.0, "timeframe": "30m"}),
        encoding="utf-8",
    )
    runner = _state_runner(tmp_path, "4h")
    assert runner._load_state_bar_ts() is None


def test_state_file_accepts_ts_for_same_timeframe(tmp_path: Path) -> None:
    path = tmp_path / "daemon_state_ETHUSDT.json"
    path.write_text(
        json.dumps({"last_analyzed_bar_ts": 1000.0, "timeframe": "30m"}),
        encoding="utf-8",
    )
    assert _state_runner(tmp_path, "30m")._load_state_bar_ts() == 1000.0


def test_state_file_without_timeframe_stays_compatible(tmp_path: Path) -> None:
    """旧版本写的状态文件没有 timeframe 字段，必须照常可用。"""
    path = tmp_path / "daemon_state_ETHUSDT.json"
    path.write_text(json.dumps({"last_analyzed_bar_ts": 500.0}), encoding="utf-8")
    assert _state_runner(tmp_path, "4h")._load_state_bar_ts() == 500.0


def test_save_state_records_timeframe(tmp_path: Path) -> None:
    runner = _state_runner(tmp_path, "1h")
    runner._last_analyzed_bar_ts = 123.0
    runner._save_state()
    payload = json.loads((tmp_path / "daemon_state_ETHUSDT.json").read_text(encoding="utf-8"))
    assert payload["last_analyzed_bar_ts"] == 123.0
    assert payload["timeframe"] == "1h"
