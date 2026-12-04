"""影子分析采集逻辑的单元测试（不触网、不下单）。"""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa_agent.ai.json_validator import Ok, ValidationError
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.shadow import runner
from pa_agent.shadow.config import DUMMY_API_KEY, ShadowConfig, shadow_config, shadow_settings


class _Validator:
    def __init__(self, results=None):
        self.calls = []
        self._results = list(results or [])

    def validate(self, stage, text, **kwargs):
        self.calls.append((stage, text, kwargs))
        result = self._results.pop(0) if self._results else Ok({})
        if isinstance(result, Exception):
            raise result
        return result


def _attempt(model: str = "m", *, error: str = "", status=None) -> dict:
    return {
        "provider": "kilo",
        "model": model,
        "ok": not error,
        "error": error,
        "latency_ms": 100.0,
        "http_status": status,
    }


def _record(*, s1=None, s2=None, exception=None, decision=None):
    return SimpleNamespace(
        meta=SimpleNamespace(decision_stance="balanced"),
        stage1_response=s1,
        stage2_response=s2,
        stage1_diagnosis={"trend": "up"},
        stage2_decision=decision,
        exception=exception,
    )


def test_extract_metrics_counts_calls_and_429() -> None:
    record = _record(
        s1={"content": "{}", "reasoning_content": "", "latency_ms": 120.0,
            "fallback_attempts": [_attempt("b", error="Error code: 429 - limit", status=429)]},
        s2={"content": "{}", "reasoning_content": "", "latency_ms": 300.0,
            "fallback_attempts": [_attempt("a")]},
        decision={"decision": {"order_type": "不下单", "trade_confidence": 42}},
    )
    validator = _Validator()

    row = runner.extract_metrics(
        record, validator=validator, frame=None, cfg=ShadowConfig(), round_ms=1234.0
    )

    assert row["ok"] is True
    assert row["stage1_strict"] is True
    assert row["stage2_strict"] is True
    assert row["calls"] == 2
    assert row["http_429"] == 1
    assert row["models"] == ["a", "b"]
    assert row["stage1_ms"] == 120.0
    assert row["stage2_ms"] == 300.0
    assert row["round_ms"] == 1234.0
    assert row["order_type"] == "不下单"
    assert row["trade_confidence"] == 42


def test_extract_metrics_keeps_strict_failure_detail() -> None:
    record = _record(
        s1={"content": "{}"},
        s2={"content": "{}"},
        decision={"decision": {"order_type": "限价单"}, "trade_confidence": 60},
    )
    validator = _Validator(
        [
            Ok({}),
            ValidationError(category="c", stage="stage2", raw_text="{}", message="方向矛盾"),
        ]
    )

    row = runner.extract_metrics(
        record, validator=validator, frame=None, cfg=ShadowConfig(), round_ms=10.0
    )

    assert row["stage2_strict"] is False
    assert "方向矛盾" in row["strict_detail"]
    assert row["ok"] is True  # 生产链路接受（lite 契约），影子只记录严格判定


def test_extract_metrics_without_stage2_response() -> None:
    record = _record(s1={"content": "{}"}, exception={"category": "c", "message": "bad json"})
    row = runner.extract_metrics(
        record, validator=_Validator(), frame=None, cfg=ShadowConfig(), round_ms=5.0
    )
    assert row["stage2_strict"] is None
    assert row["ok"] is False
    assert row["error"] == "bad json"


def test_strict_check_handles_missing_text_and_validator_crash() -> None:
    assert runner.strict_check(_Validator(), "stage2", None, None) == (None, "no response")
    assert runner.strict_check(_Validator(), "stage2", {"content": "  "}, None)[0] is False

    class _Boom:
        def validate(self, *args, **kwargs):
            raise RuntimeError("boom")

    passed, detail = runner.strict_check(_Boom(), "stage2", {"content": "{}"}, None)
    assert passed is False
    assert "RuntimeError: boom" in detail


def test_shadow_settings_disables_paid_fallbacks() -> None:
    live = Settings(
        provider=AIProviderSettings(
            model="DeepSeek-V4.1-Flash",
            base_url="https://api.scnet.cn/api/llm/v1",
            api_key="live-key",
            fallbacks=[AIProviderSettings(model="ideastead")],
            backup_glm_api_key="glm-key",
            backup_glm_enabled=True,
        )
    )
    cfg = ShadowConfig(base_url="https://token.sensenova.cn/v1")

    shadow = shadow_settings(live, cfg)

    assert shadow.provider.base_url == "https://token.sensenova.cn/v1"
    assert shadow.provider.api_key == DUMMY_API_KEY
    assert shadow.provider.fallbacks == []
    assert shadow.provider.backup_glm_api_key == ""
    assert shadow.provider.backup_glm_enabled is False
    # 原配置一份都不能改
    assert live.provider.api_key == "live-key"
    assert len(live.provider.fallbacks) == 1
    assert live.provider.backup_glm_enabled is True


def test_shadow_config_env_overrides(monkeypatch) -> None:
    live = Settings()
    monkeypatch.setenv("PA_AGENT_SHADOW_SYMBOL", "BTCUSDT")
    monkeypatch.setenv("PA_AGENT_SHADOW_TIMEFRAME", "1h")
    monkeypatch.setenv("PA_AGENT_SHADOW_BARS", "20")
    monkeypatch.setenv("PA_AGENT_SHADOW_ROUNDS", "9")
    monkeypatch.setenv("PA_AGENT_SHADOW_TIMEOUT_S", "120")
    monkeypatch.setenv("PA_AGENT_SHADOW_DIR", "D:/tmp/shadow-out")

    cfg = shadow_config(live)

    assert cfg.symbol == "BTCUSDT"
    assert cfg.timeframe == "1h"
    assert cfg.bars == 30  # 夹到下限
    assert cfg.rounds == 4  # 夹到上限
    assert cfg.timeout_s == 120.0
    assert str(cfg.out_dir).endswith("shadow-out")


def test_shadow_config_ignores_invalid_env(monkeypatch) -> None:
    live = Settings()
    monkeypatch.setenv("PA_AGENT_SHADOW_ROUNDS", "abc")
    monkeypatch.setenv("PA_AGENT_SHADOW_GAP_S", "")
    monkeypatch.setenv("PA_AGENT_SHADOW_BARS", "-5")
    cfg = shadow_config(live)
    assert cfg.rounds == 1
    assert cfg.gap_s == 0.0
    assert cfg.bars == 30


def test_write_round_appends_jsonl(tmp_path) -> None:
    cfg = replace(ShadowConfig(), out_dir=tmp_path)
    row = {"ts": "2026-11-24T21:05:00+0800", "calls": 2}
    assert runner.write_round(row, cfg) is True
    assert runner.write_round(row, cfg) is True
    text = cfg.rounds_path.read_text(encoding="utf-8")
    assert text.count("\n") == 2
    assert '"calls": 2' in text


def test_shadow_package_never_touches_trading_or_pending() -> None:
    shadow_dir = Path(__file__).resolve().parents[2] / "pa_agent" / "shadow"
    sources = sorted(shadow_dir.glob("*.py"))
    assert sources, "影子包文件缺失"
    for path in sources:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        modules = set()
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)
            elif isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Name):
                names.add(node.id)
        assert not any(m == "pa_agent.trading" or m.startswith("pa_agent.trading.")
                       for m in modules), path.name
        assert "AutoTrader" not in names, path.name
        assert "OKXTrader" not in names, path.name
        # 允许文档字符串提到这一点；真正的路径字符串常量一律不许出现
        paths = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.rstrip("/").endswith("records/pending")
        ]
        assert paths == [], path.name
    runner_source = (shadow_dir / "runner.py").read_text(encoding="utf-8")
    assert "append_line" in runner_source
