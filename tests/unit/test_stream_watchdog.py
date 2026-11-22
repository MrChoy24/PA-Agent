"""2026-11-19 线上事故回归：流式请求挂住时必须有看门狗兜底。"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pa_agent.ai.deepseek_client import DeepSeekClient
from pa_agent.config.settings import AIProviderSettings


def _settings() -> AIProviderSettings:
    s = AIProviderSettings()
    s.api_key = "sk-test-1234abcd"
    s.model = "glm-5.3-flash"
    s.base_url = "https://open.bigmodel.cn/api/paas/v4"
    return s


def _chunk(text: str):
    delta = SimpleNamespace(reasoning_content=None, content=text)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=None)],
        usage=None,
        id="c",
        model="m",
    )


class _BlockingStream:
    """迭代阻塞在 Event 上；close() 之后让 __next__ 抛错——模拟静默挂死的 SSE。"""

    def __init__(self) -> None:
        self._closed = threading.Event()
        self.closed_called = False

    def __iter__(self):
        return self

    def __next__(self):
        self._closed.wait()
        raise RuntimeError("stream closed by watchdog")

    def close(self) -> None:
        self.closed_called = True
        self._closed.set()


class _SlowStream:
    """每 delay 秒吐一个 chunk，用于验证活跃流不会被空闲阈值误杀。"""

    def __init__(self, count: int, delay: float) -> None:
        self._count = count
        self._delay = delay
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed or self._count <= 0:
            raise StopIteration
        time.sleep(self._delay)
        self._count -= 1
        return _chunk("x")

    def close(self) -> None:
        self._closed = True


def _run(stream, **kwargs):
    class _Completions:
        def create(self, **kw):
            return stream

    class _FakeOpenAI:
        def __init__(self, **kw):
            self.chat = MagicMock(completions=_Completions())

    client = DeepSeekClient(_settings())
    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        return client.stream_chat([{"role": "user", "content": "hi"}], **kwargs)


def test_idle_watchdog_aborts_a_silent_stream(monkeypatch):
    monkeypatch.setenv("PA_AGENT_STREAM_IDLE_TIMEOUT_S", "0.5")
    monkeypatch.setenv("PA_AGENT_STREAM_TOTAL_TIMEOUT_S", "60")
    stream = _BlockingStream()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="stream stalled"):
        _run(stream)
    assert time.monotonic() - started < 10
    assert stream.closed_called is True


def test_total_watchdog_caps_a_stream_that_never_ends(monkeypatch):
    monkeypatch.setenv("PA_AGENT_STREAM_IDLE_TIMEOUT_S", "30")
    monkeypatch.setenv("PA_AGENT_STREAM_TOTAL_TIMEOUT_S", "1.0")
    stream = _SlowStream(count=100, delay=0.2)
    with pytest.raises(RuntimeError, match="stream stalled"):
        _run(stream)


def test_active_stream_is_not_killed_by_the_idle_limit(monkeypatch):
    monkeypatch.setenv("PA_AGENT_STREAM_IDLE_TIMEOUT_S", "1.0")
    monkeypatch.setenv("PA_AGENT_STREAM_TOTAL_TIMEOUT_S", "30")
    stream = _SlowStream(count=4, delay=0.2)
    reply = _run(stream)
    assert reply.content == "xxxx"


def test_watchdog_is_disabled_by_default_for_short_streams(monkeypatch):
    monkeypatch.delenv("PA_AGENT_STREAM_IDLE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("PA_AGENT_STREAM_TOTAL_TIMEOUT_S", raising=False)
    stream = _SlowStream(count=3, delay=0.05)
    reply = _run(stream)
    assert reply.content == "xxx"