"""多品种守护 + 同时持仓上限（2026-11-25）的纯单测，不联网。

覆盖三块：
1. DaemonConfig 从逗号分隔的 PA_DAEMON_SYMBOL 解析品种列表（去重/大写/上限）。
2. MultiSymbolRunner 给每个品种建独立 Runner 与独立状态文件，心跳交给外层。
3. AutoTrader Gate 5.5：持仓数达到上限 / 已有同品种持仓 / 查询失败都必须拒单，
   而 dry_run 时完全不查交易所（试运行保持离线）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pa_agent.config.settings import Settings
from pa_agent.daemon.config import ConfigError, DaemonConfig, config_from_args


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PA_DAEMON_DATA_SOURCE", "PA_DAEMON_SYMBOL", "PA_DAEMON_TIMEFRAME"):
        monkeypatch.delenv(name, raising=False)


def _config(**overrides: Any) -> DaemonConfig:
    cfg = DaemonConfig(
        settings=Settings(),
        settings_path=Path("config/settings.json"),
        symbol="BTCUSDT",
        timeframe="30m",
        data_source="binance",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


# ── 1. 配置解析 ──────────────────────────────────────────────────────────────


def test_symbol_list_is_split_deduped_and_uppercased(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("PA_DAEMON_SYMBOL", "btcusdt, ethusdt ,BTCUSDT,solusdt")

    cfg = DaemonConfig.from_env(settings_path=tmp_path / "settings.json")

    assert cfg.symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    # symbol 保持向后兼容：始终等于列表第一个
    assert cfg.symbol == "BTCUSDT"
    assert "symbols=3:BTCUSDT,ETHUSDT,SOLUSDT" in cfg.describe()


def test_single_symbol_describe_stays_legacy_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("PA_DAEMON_SYMBOL", "BTCUSDT")

    cfg = DaemonConfig.from_env(settings_path=tmp_path / "settings.json")

    assert cfg.symbols == ("BTCUSDT",)
    assert "symbol=BTCUSDT" in cfg.describe()
    assert "symbols=" not in cfg.describe()


def test_too_many_symbols_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("PA_DAEMON_SYMBOL", ",".join(f"SYM{i}USDT" for i in range(9)))

    with pytest.raises(ConfigError):
        DaemonConfig.from_env(settings_path=tmp_path / "settings.json")


def test_validate_falls_back_to_single_symbol() -> None:
    """旧代码只传 symbol 构造时，validate() 要把 symbols 补齐，不能启动失败。"""
    cfg = _config()
    cfg.validate()

    assert cfg.symbols == ("BTCUSDT",)
    assert cfg.symbol == "BTCUSDT"


def test_argparse_without_symbol_flag_keeps_full_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """没写 --symbol 时 argparse 仍会在 overrides 里放一个 symbol=None。

    2026-11-25 回归：早先的判据是 `if "symbol" in overrides`，会把 env 里的
    5 个品种整条塌成 symbol=BTCUSDT，容器起来只盯一个品种。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("PA_DAEMON_SYMBOL", "BTCUSDT,ETHUSDT,SOLUSDT")
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(Settings().model_dump(), ensure_ascii=False), encoding="utf-8"
    )

    cfg, _ = config_from_args(["--settings", str(settings_path)])

    assert cfg.symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert cfg.symbol == "BTCUSDT"


# ── 2. 多品种调度器 ──────────────────────────────────────────────────────────


def test_multi_runner_builds_one_runner_per_symbol_with_own_state_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pa_agent.daemon.multi_runner as mr

    created: list[tuple[str, Path, bool, bool]] = []

    class FakeRunner:
        def __init__(
            self,
            config: DaemonConfig,
            *,
            state_path: Any = None,
            heartbeat_enabled: bool = True,
            position_watch: bool = True,
        ) -> None:
            created.append((config.symbol, Path(state_path), heartbeat_enabled, position_watch))
            self._rounds = 0
            self._analyses = 0

        def build(self) -> None:
            return None

        def tick(self, *, force: bool = False) -> Any:
            from pa_agent.daemon.runner import AnalysisOutcome

            return AnalysisOutcome(ran=False, reason=f"skip:{force}")

        def prune_pending_records(self) -> None:
            return None

    monkeypatch.setattr(mr, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(mr, "DaemonRunner", FakeRunner)

    cfg = _config(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"))
    runner = mr.MultiSymbolRunner(cfg)

    assert [s for s, _p, _h, _w in created] == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    # 每品种独立状态文件，否则「最后一根已分析 K 线」会互相覆盖
    assert len({p for _s, p, _h, _w in created}) == 3
    assert all(p.name.startswith("daemon_state_") for _s, p, _h, _w in created)
    # 心跳由外层统一写，子 Runner 一律关闭
    assert all(hb is False for _s, _p, hb, _w in created)
    # 持仓快照是整账户视角：子 Runner 一律不比对，由调度器一轮跑一次
    assert all(pw is False for _s, _p, _h, pw in created)


def test_multi_runner_tick_all_isolates_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pa_agent.daemon.multi_runner as mr
    from pa_agent.daemon.runner import AnalysisOutcome

    class FlakyRunner:
        def __init__(
            self,
            config: DaemonConfig,
            *,
            state_path: Any = None,
            heartbeat_enabled: bool = True,
            position_watch: bool = True,
        ) -> None:
            self.symbol = config.symbol
            self._rounds = 0
            self._analyses = 0
            self.watched = 0
            self.audited = 0

        def tick(self, *, force: bool = False) -> AnalysisOutcome:
            if self.symbol == "ETHUSDT":
                raise RuntimeError("boom")
            return AnalysisOutcome(ran=True, reason="ok")

        def prune_pending_records(self) -> None:
            return None

        def watch_positions(self) -> None:
            self.watched += 1

        def audit_protections(self) -> None:
            self.audited += 1

    monkeypatch.setattr(mr, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(mr, "DaemonRunner", FlakyRunner)

    runner = mr.MultiSymbolRunner(_config(symbols=("BTCUSDT", "ETHUSDT")))
    results = runner.tick_all(force=True)

    assert [s for s, _o in results] == ["BTCUSDT", "ETHUSDT"]
    assert results[0][1].ran is True
    # 一个品种炸了不能让整轮停掉，错误被收敛成 ran=False
    assert results[1][1].ran is False
    assert "boom" in results[1][1].reason
    # 持仓快照只由第一个品种统一比对一次，否则同一笔成交会被 5 个品种各报一遍
    assert [r.watched for _s, r in runner._runners] == [1, 0]
    # 保护单巡检同样是整账户视角，也只能跑一次（2026-11-27 D8）
    assert [r.audited for _s, r in runner._runners] == [1, 0]


def test_watch_positions_wrapper_bypasses_sub_runner_switch() -> None:
    from pa_agent.daemon.runner import DaemonRunner

    runner = DaemonRunner.__new__(DaemonRunner)
    runner._position_watch_enabled = False
    calls: list[int] = []
    runner._watch_positions_impl = lambda: calls.append(1)  # type: ignore[method-assign]

    runner._watch_positions()  # 子 Runner 的每轮调用：必须什么都不做
    assert calls == []
    runner.watch_positions()  # 调度器的整账户调用：必须真的跑
    assert calls == [1]


# ── 3. Gate 5.5：同时持仓上限 ────────────────────────────────────────────────


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "auto_orders.jsonl"


class _FakeClient:
    def __init__(self, result: tuple[bool, str, list[dict]]) -> None:
        self.result = result
        self.calls = 0

    def list_positions(self) -> tuple[bool, str, list[dict]]:
        self.calls += 1
        return self.result


class _ExplodingClient:
    def list_positions(self) -> tuple[bool, str, list[dict]]:
        raise AssertionError("dry_run 不应该查交易所持仓")


def _opts(log_path: Path, **overrides: Any) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "enabled": True,
        "dry_run": False,
        "min_confidence": 60,
        "max_notional_usdt": 50.0,
        "max_daily_orders": 10,
        "allowed_symbols": (),
        "require_stop_loss": True,
        "market_type": "spot",
        "max_open_positions": 1,
    }
    opts.update(overrides)
    opts.setdefault("log_path", str(log_path))
    return opts


def _decision() -> dict[str, Any]:
    return {
        "trade_confidence": 75,
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 60000.0,
        "stop_loss_price": 58000.0,
        "take_profit_price": 64000.0,
    }


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """跨所价差闸门是唯一会在 evaluate() 里发网络请求的地方，钉死为 0（放行）。"""
    import pa_agent.trading.auto_trader as auto_trader

    monkeypatch.setattr(
        auto_trader.AutoTrader, "_venue_reference_price", lambda self, symbol: 0.0
    )


def _trader(log_path: Path, client: Any, **overrides: Any) -> Any:
    from pa_agent.trading.auto_trader import AutoTrader

    trader = AutoTrader(_opts(log_path, **overrides), venue="binance")
    trader._trader = client  # 直接塞假客户端：_client() 会原样返回
    return trader


def test_position_limit_blocks_another_symbol(log_path: Path) -> None:
    client = _FakeClient((True, "ok", [{"symbol": "ETHUSDT", "size": 0.5}]))
    out = _trader(log_path, client, max_open_positions=1).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="30m", last_price=60000.0
    )

    assert out.executed is False
    assert out.reason.startswith("position-limit")
    assert client.calls == 1


def test_existing_position_blocks_add_on(log_path: Path) -> None:
    client = _FakeClient((True, "ok", [{"symbol": "BTCUSDT", "size": 0.01}]))
    out = _trader(log_path, client, max_open_positions=5).evaluate(
        _decision(), symbol="btc/usdt", timeframe="30m", last_price=60000.0
    )

    assert out.executed is False
    assert out.reason.startswith("position-exists")


def test_position_query_failure_is_fail_closed(log_path: Path) -> None:
    client = _FakeClient((False, "network down", []))
    out = _trader(log_path, client, max_open_positions=5).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="30m", last_price=60000.0
    )

    assert out.executed is False
    assert out.reason.startswith("position-check-failed")


def test_gate_is_skipped_in_dry_run(log_path: Path) -> None:
    out = _trader(log_path, _ExplodingClient(), max_open_positions=1, dry_run=True).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="30m", last_price=60000.0
    )

    # 试运行必须全程离线：不但不下单，连持仓都不查
    assert out.executed is True


def test_zero_means_unlimited_and_never_queries(log_path: Path) -> None:
    out = _trader(log_path, _ExplodingClient(), max_open_positions=0, dry_run=True).evaluate(
        _decision(), symbol="BTCUSDT", timeframe="30m", last_price=60000.0
    )

    assert out.executed is True
