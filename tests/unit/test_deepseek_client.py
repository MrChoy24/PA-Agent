"""Unit tests for DeepSeekClient (task 6.5)."""
from __future__ import annotations

import sys
import pytest
from unittest.mock import MagicMock, patch, call
from pa_agent.config.settings import AIProviderSettings
from pa_agent.ai.deepseek_client import (
    DeepSeekClient,
    AIReply,
    AIUsage,
    CancelledError,
    _completion_max_tokens,
    _is_deepseek_model,
    _openclaw_agent_request_extra,
)


def _make_settings(api_key: str = "sk-test-1234abcd") -> AIProviderSettings:
    s = AIProviderSettings()
    s.api_key = api_key
    return s


def _make_mock_response(content: str = "hello", reasoning: str = "thinking...") -> MagicMock:
    msg = MagicMock()
    msg.content = content
    msg.reasoning_content = reasoning
    choice = MagicMock()
    choice.message = msg
    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 50
    usage.total_tokens = 150
    usage.prompt_tokens_details = MagicMock()
    usage.prompt_tokens_details.cached_tokens = 20
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    resp.id = "req-abc123"
    resp.model = "deepseek-v4-pro"
    return resp


def test_chat_does_not_send_forbidden_params():
    """chat() must never pass temperature/top_p/presence_penalty/frequency_penalty."""
    settings = _make_settings()
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        reply = client.chat([{"role": "user", "content": "hi"}])

    call_kwargs = mock_openai.return_value.chat.completions.create.call_args
    kwargs = call_kwargs.kwargs if call_kwargs.kwargs else {}
    all_kwargs = {**(call_kwargs.args[0] if call_kwargs.args else {}), **kwargs}

    for forbidden in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
        assert forbidden not in all_kwargs, f"Forbidden param '{forbidden}' was sent to API"


def test_chat_extra_body_thinking_enabled():
    """DeepSeek v4+ uses thinking.type=adaptive + output_config.effort."""
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    settings.thinking = True
    settings.reasoning_effort = "max"
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    call_kwargs = mock_openai.return_value.chat.completions.create.call_args
    kwargs = call_kwargs.kwargs
    assert kwargs["extra_body"]["thinking"]["type"] == "adaptive"
    assert kwargs["extra_body"]["output_config"]["effort"] == "max"
    assert kwargs["reasoning_effort"] == "max"


def test_completion_max_tokens_deepseek_cap():
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    assert _completion_max_tokens(settings, extra_body={}, effort="max") == 384_000


def test_sensenova_thinking_uses_enabled_disabled_not_adaptive():
    """SenseNova (token.sensenova.cn) 网关只接受 thinking.type 的
    enabled/disabled/auto，不接受 DeepSeek 原生的 adaptive。
    即使用户模型名是 deepseek-v4-flash，参数格式也随 SenseNova 网关。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://token.sensenova.cn/api/llm/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"

    # 开启思考 → enabled
    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="high")
    assert extra["thinking"]["type"] == "enabled"
    assert "adaptive" not in str(extra)
    assert "output_config" not in extra
    assert effort == "high"

    # 关闭思考 → disabled
    extra2, effort2 = _resolve_thinking_params(settings, thinking=False, reasoning_effort="high")
    assert extra2["thinking"]["type"] == "disabled"
    assert effort2 is None


def test_codearts_thinking_uses_enabled_disabled_not_adaptive():
    """CodeArts 流式路径拒收 DeepSeek 原生的 adaptive（119 实测 400），
    必须改用它接受的 enabled/disabled，且不发送 output_config。
    模型名仍含 deepseek，不能落到 DeepSeek 原生分支。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "http://172.17.0.1:3425/v1"
    settings.model = "codearts/deepseek-v4.1-flash-1017"
    settings.thinking = True
    settings.reasoning_effort = "high"

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="high")
    assert extra == {"thinking": {"type": "enabled"}}
    assert "adaptive" not in str(extra)
    assert "output_config" not in extra
    assert effort == "high"

    extra2, effort2 = _resolve_thinking_params(settings, thinking=False, reasoning_effort="high")
    assert extra2 == {"thinking": {"type": "disabled"}}
    assert effort2 is None


def test_completion_max_tokens_unknown_gateway_global_cap():
    settings = _make_settings()
    settings.base_url = "https://api.example-proxy.com/v1"
    settings.model = "some-model"
    assert _completion_max_tokens(settings, extra_body={}, effort="max") == 384_000


def test_completion_max_tokens_bai_caps_at_8192():
    """B.AI (api.b.ai) 网关的 deepseek-v4-flash completion 上限为 8192，
    不能套用默认的 384000，否则上游 400。"""
    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    assert _completion_max_tokens(settings, extra_body={}, effort="high") == 8_192


def test_bai_thinking_uses_deepseek_adaptive_not_enabled():
    """B.AI deepseek-v4-flash 用 DeepSeek 原生 thinking 格式
    （thinking.type=adaptive + output_config.effort），即 thinkingFormat=deepseek，
    不是 SenseNova 那种 enabled。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="high")
    assert extra["thinking"]["type"] == "adaptive"
    assert extra["output_config"]["effort"] == "high"
    assert effort == "high"

    extra2, effort2 = _resolve_thinking_params(settings, thinking=False, reasoning_effort="high")
    assert extra2["thinking"]["type"] == "disabled"
    assert "output_config" not in extra2
    assert effort2 is None


def test_bai_max_effort_clamped_to_high():
    """B.AI 声明的 reasoningEfforts 只有 low/medium/high；把 max 夹到 high。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="max")
    assert extra["output_config"]["effort"] == "high"
    assert effort == "high"


def test_bai_chat_sends_capped_max_tokens():
    settings = _make_settings()
    settings.base_url = "https://api.b.ai/v1"
    settings.model = "deepseek-v4-flash"
    settings.thinking = True
    settings.reasoning_effort = "high"
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["max_tokens"] == 8_192
    assert kwargs["extra_body"]["thinking"]["type"] == "adaptive"
    assert kwargs["extra_body"]["output_config"]["effort"] == "high"


def test_completion_max_tokens_packy_claude_cap():
    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    extra_body = {"thinking": {"type": "enabled", "budget_tokens": 127_999}}
    assert _completion_max_tokens(settings, extra_body=extra_body, effort="max") == 128_000


def test_packy_hoists_system_message_to_extra_body():
    from pa_agent.ai.deepseek_client import _prepare_chat_messages

    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
    ]
    api_msgs, system = _prepare_chat_messages(settings, msgs)
    assert system == "SYS"
    assert api_msgs == [{"role": "user", "content": "USR"}]


def test_packy_claude_thinking_uses_budget_not_reasoning_effort():
    settings = _make_settings()
    settings.base_url = "https://www.packyapi.com/v1"
    settings.model = "claude-sonnet-4-6"
    settings.thinking = True
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    extra, effort = _resolve_thinking_params(settings, thinking=True, reasoning_effort="max")
    assert effort is None
    assert extra["thinking"]["type"] == "enabled"
    assert extra["thinking"]["budget_tokens"] == 127_999


def test_chat_sends_max_tokens_when_thinking():
    settings = _make_settings()
    settings.base_url = "https://api.deepseek.com"
    settings.model = "deepseek-v4-pro"
    settings.thinking = True
    settings.reasoning_effort = "medium"
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["max_tokens"] == 384_000


def test_chat_yunwu_opus_47_sends_adaptive_thinking():
    settings = _make_settings()
    settings.base_url = "https://yunwu.ai/v1"
    settings.model = "claude-opus-4-7"
    settings.thinking = True
    settings.reasoning_effort = "high"
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["thinking"] == {"type": "adaptive"}
    assert kwargs["extra_body"]["output_config"] == {"effort": "high"}
    assert kwargs["reasoning_effort"] == "high"


def test_chat_yunwu_thinking_off_sends_nothing():
    settings = _make_settings()
    settings.base_url = "https://yunwu.ai/v1"
    settings.model = "claude-opus-4-7"
    settings.thinking = False
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert "extra_body" not in kwargs
    assert "reasoning_effort" not in kwargs


def test_chat_cancel_token_raises():
    """If cancel_token is set, chat() raises CancelledError before calling API."""
    from pa_agent.util.threading import CancelToken
    settings = _make_settings()
    client = DeepSeekClient(settings)

    token = CancelToken()
    token.set()

    mock_openai = MagicMock()
    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        with pytest.raises(CancelledError):
            client.chat([{"role": "user", "content": "hi"}], cancel_token=token)

    # API must NOT have been called
    mock_openai.return_value.chat.completions.create.assert_not_called()


def test_chat_no_plaintext_key_in_logs(caplog):
    """API key must not appear in log output."""
    import logging
    settings = _make_settings(api_key="sk-super-secret-9999")
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with caplog.at_level(logging.DEBUG, logger="pa_agent.ai.deepseek_client"):
        with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
            client.chat([{"role": "user", "content": "hi"}])

    for record in caplog.records:
        assert "sk-super-secret-9999" not in record.getMessage(), (
            f"Plaintext API key found in log: {record.getMessage()}"
        )


def test_chat_returns_aireply_fields():
    """chat() returns an AIReply with all expected fields populated."""
    settings = _make_settings()
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response(content="answer", reasoning="thought")
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        reply = client.chat([{"role": "user", "content": "hi"}])

    assert isinstance(reply, AIReply)
    assert reply.content == "answer"
    assert reply.reasoning_content == "thought"
    assert reply.usage.prompt_tokens == 100
    assert reply.usage.completion_tokens == 50
    assert reply.request_id == "req-abc123"
    assert reply.latency_ms >= 0


def test_openclaw_is_not_treated_as_deepseek_model() -> None:
    assert _is_deepseek_model("openclaw") is False
    assert _is_deepseek_model("deepseek-v4-pro") is True


def test_openclaw_agent_request_includes_tool_choice_none() -> None:
    settings = _make_settings()
    settings.model = "openclaw"
    settings.base_url = "http://127.0.0.1:58579/v1"
    with patch("pa_agent.ai.qclaw_connector.detect_qclaw", return_value=True):
        assert _openclaw_agent_request_extra(settings) == {"tool_choice": "none"}


def test_stream_chat_passes_tool_choice_none_for_openclaw() -> None:
    settings = _make_settings()
    settings.model = "openclaw"
    settings.base_url = "http://127.0.0.1:58579/v1"
    settings.thinking = False
    client = DeepSeekClient(settings)

    mock_openai = MagicMock()
    mock_stream = iter([])

    def _create(**kwargs):
        mock_openai.last_kwargs = kwargs
        return mock_stream

    mock_openai.return_value.chat.completions.create.side_effect = _create

    with patch("pa_agent.ai.qclaw_connector.detect_qclaw", return_value=True):
        with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
            try:
                client.stream_chat([{"role": "user", "content": "hi"}])
            except Exception:
                pass

    extra = mock_openai.last_kwargs.get("extra_body") or {}
    assert extra.get("tool_choice") == "none"


def test_mimo_chat_sends_enable_thinking_extra_body() -> None:
    settings = _make_settings()
    settings.base_url = "https://api.xiaomimimo.com/v1"
    settings.model = "mimo-v2-flash"
    settings.thinking = True
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert kwargs["max_tokens"] == 65_536


def test_mimo_chat_patches_tool_call_messages_before_send() -> None:
    settings = _make_settings()
    settings.base_url = "https://api.xiaomimimo.com/v1"
    settings.model = "mimo-v2.5-pro"
    settings.thinking = False
    client = DeepSeekClient(settings)

    mock_resp = _make_mock_response()
    mock_openai = MagicMock()
    mock_openai.return_value.chat.completions.create.return_value = mock_resp

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
    ]

    with patch("pa_agent.ai.deepseek_client._OpenAI", mock_openai):
        client.chat(messages)

    sent_messages = mock_openai.return_value.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[1]["reasoning_content"] == ""


def test_openai_client_is_reused_across_calls():
    """同一 (base_url, api_key) 不该每次请求都重建 client（TLS + DNS 全重来）。"""
    settings = _make_settings()
    client = DeepSeekClient(settings)

    created: list[dict] = []

    class _Completions:
        def create(self, **kwargs):
            return _make_mock_response()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.chat = MagicMock(completions=_Completions())

    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        client.chat([{"role": "user", "content": "hi"}])
        client.chat([{"role": "user", "content": "hi again"}])

    assert len(created) == 1, created


def test_openai_client_cache_is_keyed_by_credentials():
    """换 api_key 必须拿到新 client，不能复用旧凭据的连接。"""
    client = DeepSeekClient(_make_settings(api_key="sk-one"))

    created: list[dict] = []

    class _Completions:
        def create(self, **kwargs):
            return _make_mock_response()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.chat = MagicMock(completions=_Completions())

    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        client.chat([{"role": "user", "content": "hi"}])
        client.update_provider(_make_settings(api_key="sk-two"))
        client.chat([{"role": "user", "content": "hi"}])

    assert len(created) == 2, created
    assert {c["api_key"] for c in created} == {"sk-one", "sk-two"}


# ---------------------------------------------------------------------------
# NVIDIA NIM (integrate.api.nvidia.com)
# ---------------------------------------------------------------------------

_NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"


def _nvidia_settings(model: str = "stepfun-ai/step-5-preview") -> AIProviderSettings:
    return AIProviderSettings(
        model=model,
        base_url=_NVIDIA_BASE,
        api_key="nvapi-test",
        thinking=True,
        reasoning_effort="low",
    )


def test_is_nvidia_matches_only_its_own_gateway():
    from pa_agent.ai.deepseek_client import _is_nvidia

    assert _is_nvidia(_NVIDIA_BASE) is True
    assert _is_nvidia("https://open.bigmodel.cn/api/paas/v4") is False
    assert _is_nvidia("https://api.scnet.cn/api/llm/v1") is False
    assert _is_nvidia("https://api.deepseek.com") is False


def test_nvidia_max_tokens_is_capped_below_the_silent_timeout():
    """384000 会让 NVIDIA 请求挂到客户端超时，必须夹到 65536。"""
    from pa_agent.ai.deepseek_client import (
        _NVIDIA_MAX_OUTPUT_TOKENS,
        _provider_max_output_tokens,
    )

    assert _provider_max_output_tokens(_nvidia_settings()) == _NVIDIA_MAX_OUTPUT_TOKENS
    assert _NVIDIA_MAX_OUTPUT_TOKENS == 65_536


@pytest.mark.parametrize(
    "model",
    [
        "stepfun-ai/step-5-preview",
        "z-ai/glm-5.3-flash",
        "deepseek-ai/deepseek-v4.1-flash",
        "mistralai/mistral-large-4-1t-a52b",
    ],
)
def test_nvidia_never_sends_thinking_field(model: str):
    """NVIDIA 不认 thinking（传 adaptive 直接 400），任何模型都不能带。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    extra, effort = _resolve_thinking_params(
        _nvidia_settings(model), thinking=True, reasoning_effort="low"
    )
    assert extra == {}
    assert effort == "low"

    extra_off, effort_off = _resolve_thinking_params(
        _nvidia_settings(model), thinking=False, reasoning_effort="low"
    )
    assert extra_off == {}
    assert effort_off is None


def test_nvidia_model_name_containing_deepseek_still_takes_the_nvidia_branch():
    """NVIDIA 上 deepseek-v4.1-flash 的名字含 deepseek，不能被 DeepSeek 原生分支抢走。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    settings = _nvidia_settings("deepseek-ai/deepseek-v4.1-flash")
    extra, effort = _resolve_thinking_params(
        settings, thinking=True, reasoning_effort="high"
    )
    # DeepSeek 原生分支会返回 thinking.adaptive + output_config，这里必须为空。
    assert "thinking" not in extra
    assert "output_config" not in extra
    assert extra == {}
    assert effort == "high"


def test_nvidia_clamps_max_effort_to_high():
    """上游没有 max，夹到 high（与 bigmodel / ark 一致）。"""
    from pa_agent.ai.deepseek_client import _resolve_thinking_params

    _, effort = _resolve_thinking_params(
        _nvidia_settings(), thinking=True, reasoning_effort="max"
    )
    assert effort == "high"


def test_nvidia_stage2_uses_prefix_chain():
    """NVIDIA 没有 cached_tokens，但链式仍能省掉一次 30 万字符重发。"""
    from pa_agent.ai.deepseek_client import supports_kv_prefix_chain

    assert supports_kv_prefix_chain(_nvidia_settings()) is True


def test_stream_chat_keeps_content_on_chunks_that_also_carry_reasoning():
    """同一个 chunk 里既有 reasoning_content 又有 content 时，正文不能被丢掉。

    实测 NVIDIA NIM 的 stepfun-ai/step-5-preview 就长这样：早期 chunk 只给
    reasoning，之后某些 chunk 两个字段同时出现，最后才纯 content。旧实现用
    ``elif delta.content``，会把那些混合 chunk 的正文整段丢掉，结果 JSON 从
    中间开始（``"reasoning":"测试"}...``），解析必然失败。
    """
    from types import SimpleNamespace

    settings = AIProviderSettings(
        model="stepfun-ai/step-5-preview",
        base_url=_NVIDIA_BASE,
        api_key="nvapi-test",
        thinking=True,
        reasoning_effort="low",
    )
    client = DeepSeekClient(settings)

    def _chunk(*, reasoning=None, content=None):
        delta = SimpleNamespace(reasoning_content=reasoning, content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=None)],
            usage=None,
            id="chunk",
            model="stepfun-ai/step-5-preview",
        )

    chunks = [
        _chunk(reasoning="思考中…"),                                  # 只有 reasoning
        _chunk(reasoning="继续", content='{"decision":'),             # 混合：旧实现丢内容
        _chunk(reasoning="再想", content='"order_type":"不下单"'),     # 混合：旧实现丢内容
        _chunk(content="}"),                                         # 只有 content
    ]

    seen: list[str] = []

    class _Completions:
        def create(self, **kwargs):
            return iter(chunks)

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = MagicMock(completions=_Completions())

    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        reply = client.stream_chat(
            [{"role": "user", "content": "hi"}],
            on_content_token=seen.append,
        )

    expected = '{"decision":' + '"order_type":"不下单"' + "}"
    assert reply.content == expected, reply.content
    # 混合 chunk 的正文必须既进 reply.content 也触发 on_content_token
    assert '"decision":' in seen or any('"decision"' in s for s in seen)
    assert "".join(seen) == reply.content


def test_stream_chat_rejects_provider_content_filter():
    """finish_reason=content_filter 是服务商内容审核拦断，不能当正常回复。

    拿到的同样是半截 JSON；错误文本必须带 truncated 且写明 content_filter，
    否则上层会把它当普通回复送去校验、再按 JSON 失败重试三次。
    """
    from types import SimpleNamespace

    settings = AIProviderSettings(
        model="stepfun-ai/step-5-preview",
        base_url=_NVIDIA_BASE,
        api_key="nvapi-test",
        thinking=True,
    )
    client = DeepSeekClient(settings)

    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content=None, content='{"decision":'),
                    finish_reason=None,
                )
            ],
            usage=None,
            id="c1",
            model="m",
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content=None, content=None),
                    finish_reason="content_filter",
                )
            ],
            usage=None,
            id="c2",
            model="m",
        ),
    ]

    class _Completions:
        def create(self, **kwargs):
            return iter(chunks)

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = MagicMock(completions=_Completions())

    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        with pytest.raises(RuntimeError) as excinfo:
            client.stream_chat([{"role": "user", "content": "hi"}])

    message = str(excinfo.value)
    assert "truncated" in message, message
    assert "content_filter" in message, message


def test_stream_chat_still_separates_pure_reasoning_chunks():
    """纯 reasoning 的 chunk 不能被误当正文塞进 content。"""
    from types import SimpleNamespace

    settings = AIProviderSettings(
        model="stepfun-ai/step-5-preview",
        base_url=_NVIDIA_BASE,
        api_key="nvapi-test",
        thinking=True,
    )
    client = DeepSeekClient(settings)

    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content="只有思考", content=None),
                    finish_reason=None,
                )
            ],
            usage=None,
            id="c",
            model="m",
        )
    ]

    class _Completions:
        def create(self, **kwargs):
            return iter(chunks)

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = MagicMock(completions=_Completions())

    with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
        reply = client.stream_chat([{"role": "user", "content": "hi"}])

    assert reply.reasoning_content == "只有思考"
    assert reply.content == ""

# ── 硅基流动：明知不回传 reasoning_content，不能刷告警 ───────────────────────


def test_is_siliconflow_recognises_the_gateway():
    """api.siliconflow.cn 要被认出来，别的网关不能误判。"""
    from pa_agent.ai.deepseek_client import _is_siliconflow

    assert _is_siliconflow("https://api.siliconflow.cn/v1") is True
    assert _is_siliconflow("https://api.siliconflow.cn") is True
    assert _is_siliconflow("HTTPS://API.SILICONFLOW.CN/V1") is True
    assert _is_siliconflow("https://api.scnet.cn/api/llm/v1") is False
    assert _is_siliconflow("https://open.bigmodel.cn/api/paas/v4") is False
    assert _is_siliconflow("") is False


def test_provider_returns_reasoning_excludes_only_siliconflow():
    """只有硅基流动被排除；其他网关保持「会回传」，别把真信号一起关掉。"""
    from pa_agent.ai.deepseek_client import _provider_returns_reasoning

    siliconflow = AIProviderSettings(
        model="deepseek-ai/DeepSeek-V4-Flash",
        base_url="https://api.siliconflow.cn/v1",
    )
    others = [
        AIProviderSettings(model="GLM-5.3-Flash", base_url="https://api.scnet.cn/api/llm/v1"),
        AIProviderSettings(
            model="glm-4.7-flash", base_url="https://open.bigmodel.cn/api/paas/v4"
        ),
        AIProviderSettings(
            model="deepseek-v4-flash", base_url="https://api.deepseek.com"
        ),
    ]
    assert _provider_returns_reasoning(siliconflow) is False
    for settings in others:
        assert _provider_returns_reasoning(settings) is True


def _content_only_chunks() -> list:
    """硅基流动的真实形态：delta 只有 content / role，永无 reasoning_content。"""
    from types import SimpleNamespace

    def _chunk(content):
        delta = SimpleNamespace(reasoning_content=None, content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=None)],
            usage=None,
            id="chunk",
            model="m",
        )

    return [_chunk('{"order_type"'), _chunk(':"不下单"}')]


def _short_warns(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if "reasoning_content is very short" in r.getMessage()
    ]


def test_siliconflow_short_reasoning_does_not_warn(caplog):
    """正面用例：thinking 开着、reasoning 为空，硅基流动不许告警。

    真实场景见 pa-agent 2026-11-15 的运行日志 —— 一天 21 条
    「reasoning_content is very short (0 chars)」，全是这个网关的必然产物。

    这里**不能**把 ``stream_chat`` 换掉：那样连要测的告警逻辑一起 mock 了，
    不管代码怎么写都会通过。只换底层 OpenAI 客户端，让真实流程跑完。
    """
    import logging

    settings = AIProviderSettings(
        model="deepseek-ai/DeepSeek-V4-Flash",
        base_url="https://api.siliconflow.cn/v1",
        api_key="sk-test-1234abcd",
        thinking=True,
    )
    client = DeepSeekClient(settings)

    class _Completions:
        def create(self, **kwargs):
            return iter(_content_only_chunks())

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = MagicMock(completions=_Completions())

    with caplog.at_level(logging.WARNING):
        with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
            reply = client.stream_chat([{"role": "user", "content": "hi"}])

    # 先确认真的走到了告警那一段之后：正文必须收全
    assert reply.content == '{"order_type":"不下单"}'
    assert reply.reasoning_content == ""
    assert _short_warns(caplog) == [], f"硅基流动不该报这条告警：{_short_warns(caplog)}"


def test_other_gateways_still_warn_on_short_reasoning(caplog):
    """反向对照：同样的 chunk 打非硅基流动网关，告警必须照常出现。

    没有这条，上一个用例的「不告警」可能只是告警逻辑被整体关掉了。
    """
    import logging

    settings = AIProviderSettings(
        model="GLM-5.3-Flash",
        base_url="https://api.scnet.cn/api/llm/v1",
        api_key="sk-test-1234abcd",
        thinking=True,
    )
    client = DeepSeekClient(settings)

    class _Completions:
        def create(self, **kwargs):
            return iter(_content_only_chunks())

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = MagicMock(completions=_Completions())

    with caplog.at_level(logging.WARNING):
        with patch("pa_agent.ai.deepseek_client._OpenAI", _FakeOpenAI):
            client.stream_chat([{"role": "user", "content": "hi"}])

    warns = _short_warns(caplog)
    assert len(warns) == 1, f"非硅基流动网关应当告警一次，实际 {len(warns)} 条"
