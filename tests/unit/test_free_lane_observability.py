"""免费车道的可观测性：HTTP 状态码与窗口闸门 env 覆盖。"""
from __future__ import annotations

import pytest

from pa_agent.ai import sensenova_fallback as sf


def test_http_status_from_error_recognises_status() -> None:
    assert sf.http_status_from_error(RuntimeError("Error code: 429 - slow down")) == 429
    assert sf.http_status_from_error(RuntimeError("HTTP 503 Service Unavailable")) == 503
    assert sf.http_status_from_error(RuntimeError("410 ModelDeprecated")) == 410
    assert sf.http_status_from_error(RuntimeError("connection reset by peer")) is None


def test_prompt_window_is_env_overridable(monkeypatch) -> None:
    messages = [{"role": "user", "content": "x" * 400_000}]  # 约 10 万 tokens

    monkeypatch.delenv("PA_AGENT_FREE_CONTEXT_WINDOW_TOKENS", raising=False)
    monkeypatch.delenv("PA_AGENT_FREE_OUTPUT_BUDGET_TOKENS", raising=False)
    assert sf.prompt_exceeds_free_window(messages) is True

    monkeypatch.setenv("PA_AGENT_FREE_CONTEXT_WINDOW_TOKENS", "400000")
    monkeypatch.setenv("PA_AGENT_FREE_OUTPUT_BUDGET_TOKENS", "32768")
    assert sf.prompt_exceeds_free_window(messages) is False


def test_failed_attempt_records_http_status(monkeypatch) -> None:
    monkeypatch.setattr(sf, "_PROMPT_TOO_LARGE_UNTIL", 0.0)

    def _boom(*args, **kwargs):
        raise RuntimeError("Error code: 429 - FreeUsageLimitError")

    monkeypatch.setattr(sf, "call_free_candidate", _boom)
    candidate = sf.FreeCandidate(provider="kilo", model="probe-model", base_url="https://x.test/v1")

    outcome = sf.run_free_stage_fallback(
        messages=[{"role": "user", "content": "hi"}],
        validate=lambda reply: None,
        primary_api_key="placeholder",
        candidates=[candidate],
    )

    assert isinstance(outcome, sf.FreeStageFailure)
    assert outcome.attempts, "失败尝试必须被记录"
    assert outcome.attempts[0].http_status == 429
