"""DeepSeek AI client (OpenAI-compatible API)."""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from pa_agent.util.threading import CancelToken

from pa_agent.config.settings import AIProviderSettings
from pa_agent.ai.rate_limit import call_with_rate_limit_backoff, is_rate_limit_error
from pa_agent.ai.sensenova_fallback import is_sensenova_fallback_eligible
from pa_agent.util.mask_secret import mask_secret
from pa_agent.ai.mimo_compat import (
    ReasoningCache,
    is_mimo_provider,
    mimo_max_output_tokens,
    patch_messages_for_mimo,
    resolve_mimo_thinking_extra_body,
    response_message_dict,
    store_reasoning_from_response,
)

# ``openai`` pulls in ~520 submodules (~0.6 s of cold-import work).  Importing it
# at module scope made every GUI start pay that cost even though the first API
# call may never happen, so the import is deferred to first use below.
_OpenAI: Any = None
_OPENAI_IMPORT_ERROR: BaseException | None = None
_OPENAI_IMPORT_ATTEMPTED = False


def _load_openai() -> Any:
    """Import ``openai.OpenAI`` lazily and return the class.

    Raises ``RuntimeError`` when the package is missing, matching the previous
    module-level import behaviour.
    """
    global _OpenAI, _OPENAI_IMPORT_ERROR, _OPENAI_IMPORT_ATTEMPTED
    if _OpenAI is not None:
        return _OpenAI
    if not _OPENAI_IMPORT_ATTEMPTED:
        _OPENAI_IMPORT_ATTEMPTED = True
        try:
            from openai import OpenAI as _ChatOpenAI  # type: ignore[import]
        except ImportError as exc:
            _OPENAI_IMPORT_ERROR = exc
        else:
            _OpenAI = _ChatOpenAI
    if _OpenAI is None:
        raise RuntimeError("openai package is not installed") from _OPENAI_IMPORT_ERROR
    return _OpenAI


logger = logging.getLogger(__name__)

_MIMO_REASONING_CACHE = ReasoningCache()

_STREAM_IDLE_TIMEOUT_ENV = "PA_AGENT_STREAM_IDLE_TIMEOUT_S"
_STREAM_TOTAL_TIMEOUT_ENV = "PA_AGENT_STREAM_TOTAL_TIMEOUT_S"


def _stream_timeout_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("bad value for %s=%r, falling back to %s seconds", name, raw, default)
        return default
    if value <= 0:
        logger.warning("non-positive value for %s=%r, falling back to %s seconds", name, raw, default)
        return default
    return value


@dataclass
class AIUsage:
    """Token usage from a single API call."""
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of prompt tokens served from KV cache (0.0–1.0).

        DeepSeek 硬盘缓存命中率。值越高，费用越低。
        0.0 = 无缓存命中；1.0 = 全部命中缓存。
        """
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cached_prompt_tokens / self.prompt_tokens

    @property
    def cache_miss_tokens(self) -> int:
        """Prompt tokens that were NOT served from cache (billed at full rate)."""
        return max(0, self.prompt_tokens - self.cached_prompt_tokens)


@dataclass
class AIReply:
    """Structured response from a single AI API call."""
    content: str
    reasoning_content: str
    raw: dict[str, Any]          # full raw response dict for debug tab
    usage: AIUsage
    request_id: str
    latency_ms: float


class CancelledError(Exception):
    """Raised when a cancel_token is set before or during an API call."""


def _is_deepseek_native(base_url: str) -> bool:
    return "deepseek.com" in (base_url or "").lower()


def _is_deepseek_model(model: str) -> bool:
    """True for DeepSeek model ids; excludes QClaw/WorkBuddy/TRAE/Qoder Agent aliases."""
    m = (model or "").lower()
    if m in ("openclaw", "openclaw_wb", "openclaw_twc", "openclaw_qc"):
        return False
    if m.startswith("openclaw/") or m.startswith("openclaw_wb/") or m.startswith("openclaw_twc/") or m.startswith("openclaw_qc/"):
        return False
    return "deepseek" in m


def _is_codearts_model(model: str) -> bool:
    """True for CodeArts gateway model ids (e.g. codearts/deepseek-v4.1-flash-1017).

    CodeArts is an OpenAI-compatible gateway, not native DeepSeek. Its upstream
    rejects DeepSeek's thinking.type=adaptive on the streaming path with a
    generic 400, while accepting enabled / disabled; it also does not need
    output_config. Model ids are provider-qualified as codearts/<id>.
    """
    return (model or "").strip().lower().startswith("codearts/")


def _is_qclaw_openclaw_agent(settings: AIProviderSettings) -> bool:
    """True when requests go through QClaw's public-gateway OpenClaw Agent."""
    from pa_agent.ai.qclaw_connector import detect_qclaw, is_openclaw_model

    if not detect_qclaw():
        return False
    model = settings.model or ""
    return is_openclaw_model(model)


def _openclaw_agent_request_extra(settings: AIProviderSettings) -> dict[str, Any]:
    """Ask QClaw/WorkBuddy Agent to answer in-chat only (no exec/write tool loop)."""
    if _is_qclaw_openclaw_agent(settings) or _is_workbuddy_agent(settings):
        return {"tool_choice": "none"}
    return {}


def _is_workbuddy_agent(settings: AIProviderSettings) -> bool:
    """True when requests go through WorkBuddy's model route."""
    from pa_agent.ai.workbuddy_connector import is_workbuddy_route

    return is_workbuddy_route(settings)


def _is_openclaw_agent_model(model: str) -> bool:
    """True for QClaw/WorkBuddy/TRAE/Qoder OpenClaw Agent model aliases."""
    m = (model or "").lower()
    return (
        m in ("openclaw", "openclaw_wb", "openclaw_twc", "openclaw_qc")
        or m.startswith("openclaw/")
        or m.startswith("openclaw_wb/")
        or m.startswith("openclaw_twc/")
        or m.startswith("openclaw_qc/")
    )


def supports_kv_prefix_chain(settings: AIProviderSettings | None) -> bool:
    """Whether Stage 2 may chain after Stage 1 messages for DeepSeek KV prefix cache.

    OpenClaw Agent routes misread ``system + stage1_user + stage2_user`` as a
    finished chat and reply with prose menus; those providers stay standalone.
    """
    if settings is None:
        return True
    if _is_qclaw_openclaw_agent(settings) or _is_workbuddy_agent(settings):
        return False
    if _is_openclaw_agent_model(settings.model):
        return False
    # B.AI 代理真实 DeepSeek 模型，同样支持 KV prefix cache（两级推理链）。
    # NVIDIA NIM 没有 cached_tokens（实测恒 0），但链式仍值得：
    # stage2 直接复用 stage1 已发的 K 线表，省掉一次 30 万字符的重发。
    return (
        _is_deepseek_native(settings.base_url)
        or _is_bai(settings.base_url)
        or _is_nvidia(settings.base_url)
        or _is_deepseek_model(settings.model)
    )


def _extract_cached_prompt_tokens(usage: Any) -> int:
    """Read KV-cache hit count from provider usage (DeepSeek or OpenAI-compat)."""
    if usage is None:
        return 0
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if hit is not None:
        return int(hit or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", 0)
        if cached:
            return int(cached)
    return 0


def _effective_api_model(settings: AIProviderSettings) -> str:
    """Model id sent to the upstream API (resolve provider aliases)."""
    if _is_ark(settings.base_url):
        # 方舟：deepseek-flash 等习惯名自动翻译成真实模型 ID。
        from pa_agent.ai.ark_gateway import resolve_ark_model

        return resolve_ark_model(settings.model)
    if _is_workbuddy_agent(settings):
        from pa_agent.ai.workbuddy_connector import resolve_workbuddy_api_model

        return resolve_workbuddy_api_model(settings.model)
    return settings.model


def _workbuddy_agent_request_extra(settings: AIProviderSettings) -> dict[str, Any]:
    """Add WorkBuddy-specific request parameters.

    Returns empty dict if not using WorkBuddy agent route.
    WorkBuddy uses the same tool_choice: none strategy as QClaw.
    """
    return _openclaw_agent_request_extra(settings)


def _is_kkai_openai_proxy(base_url: str) -> bool:
    """KKAI (api.kkone.vip) OpenAI-compatible gateway."""
    url = (base_url or "").lower()
    return "kkone.vip" in url


def _is_packyapi(base_url: str) -> bool:
    return "packyapi.com" in (base_url or "").lower()


def _is_minimax(base_url: str) -> bool:
    """MiniMax (api.minimax.io) OpenAI-compatible gateway."""
    url = (base_url or "").lower()
    return "minimax.io" in url or "minimax.com" in url


def _is_sensenova(base_url: str) -> bool:
    """SenseNova (token.sensenova.cn) OpenAI-compatible gateway.

    Provides deepseek-v4-flash 等 DeepSeek 模型的免费代理；其 max_tokens 上限为
    384000（低于默认 _PRACTICAL_UNLIMITED_MAX_TOKENS），需单独限流以避免 400。
    """
    return "sensenova.cn" in (base_url or "").lower()


def _is_bai(base_url: str) -> bool:
    """B.AI (api.b.ai) OpenAI-compatible gateway.

    B.AI 提供 deepseek-v4-flash 与 deepseek-v4-flash-vision-exp 等真实 DeepSeek
    推理模型。与 DSH 内置的 B.AI 路由一致：
      - thinking 请求格式用 DeepSeek 原生风格（thinking.type=adaptive +
        output_config.effort），即 thinkingFormat=deepseek；
      - max_tokens 上限极低（官方路由配 8192），远超默认 _GLOBAL_MAX_OUTPUT_TOKENS
        （384000）会直接 400；
      - 多轮对话必须回传 assistant 消息的 reasoning_content。
    注意：检测 base_url 优先于 _is_deepseek_model —— 通过 B.AI 代理调用
    deepseek 模型时，限流与格式随网关而非 DeepSeek 原生。
    """
    return "b.ai" in (base_url or "").lower()


def _is_ark(base_url: str) -> bool:
    """火山方舟 Ark (ark.cn-beijing.volces.com) OpenAI-compatible gateway.

    与 DSH 侧实测一致（2026-11）：
      - ``thinking.type`` 只认 ``enabled`` / ``disabled``，不接受 DeepSeek 原生的
        ``adaptive``；即使模型名含 deepseek，也必须按网关格式发送。
      - 思考强度用 ``reasoning_effort``（low / medium / high，无 max）。
      - ``max_tokens`` 上限按模型不同（豆包等为 262144），项目默认 384000 会 400。
      - 部分模型（如 Kimi-K3.1-Pro）只接受 ``temperature=1``，关闭思考时
        项目注入的 ``temperature=0`` 会被拒，因此 Ark 一律不发送 temperature。
    注意：检测 base_url 优先于 _is_deepseek_model —— 格式随网关而非模型。
    """
    url = (base_url or "").lower()
    return "volces.com" in url or "volcengine" in url


def _is_bigmodel(base_url: str) -> bool:
    """智谱 BigModel (open.bigmodel.cn) OpenAI-compatible gateway.

    2026-11 实测：
      - ``max_tokens`` 只接受 [1, 131072]，项目默认 384000 会直接 400
        （``1210 max_tokens参数非法：限制数值范围[1,131072]``）；
      - ``thinking.type`` 认 ``enabled`` / ``disabled``；关闭思考后 glm-5
        从 2.4s 降到 0.9s，因此按 thought 开关显式下发；
      - 不排斥 ``temperature``（与方舟不同）。
    注意：检测 base_url 优先于 _is_deepseek_model —— 格式随网关而非模型。
    """
    return "bigmodel.cn" in (base_url or "").lower()


def _is_scnet(base_url: str) -> bool:
    """超算互联网 (api.scnet.cn) OpenAI-compatible gateway.

    2026-11 实测：
      - ``max_tokens`` 到 384000 都不报错，无需限流；
      - GLM 系模型（GLM-5.3-Flash）不带 ``thinking`` 会返回空正文
        （``finish_reason=length`` 且 content 为空），必须显式下发
        ``thinking.type``；DeepSeek 系模型带不带都正常。
    """
    return "scnet.cn" in (base_url or "").lower()


def _is_nvidia(base_url: str) -> bool:
    """NVIDIA NIM (integrate.api.nvidia.com) OpenAI-compatible gateway.

    2026-11 实测（stepfun-ai/step-5-preview / mistral-large-4-1t-a52b /
    z-ai/glm-5.3-flash / deepseek-ai/deepseek-v4.1-flash）：
      - 不认 ``thinking``（传 ``{"type":"adaptive"}`` 直接 400），也不认
        ``extra_body``；模型名里带 ``deepseek`` 时项目会走 DeepSeek 原生
        分支发 thinking，因此这里必须提前拦下；
      - 接受 ``temperature`` / ``reasoning_effort`` / ``top_p``；
      - ``max_tokens`` 到 65536 正常，384000 会挂到超时；
      - stream 走标准 SSE，``stream_options.include_usage`` 也支持。
    ``cached_tokens`` 恒为 0，没有可用的隐式前缀缓存，所以 stage2 不做链式。
    """
    return "nvidia.com" in (base_url or "").lower()


def _is_siliconflow(base_url: str) -> bool:
    """硅基流动 (api.siliconflow.cn) OpenAI-compatible gateway.

    2026-11 实测（deepseek-ai/DeepSeek-V4-Flash）：
      - ``max_tokens`` 到 384000 都 200，无需限流；
      - 接受 ``thinking.type=adaptive`` + ``output_config.effort``；
      - **流式 delta 只有 ``content`` / ``role``，永不出
        ``reasoning_content``** —— 即使明说在想。所以下面「思考内容过短」
        的告警在这个网关下是必然误报，必须排除，否则每轮分析刷一条。
        注意：不传 thinking 时正文会把思考尾巴漏成 ``200</think>200``，
        但那是**非流式**的行为；项目走 stream_chat，正文干净。
    """
    return "siliconflow.cn" in (base_url or "").lower()


def _provider_returns_reasoning(settings: AIProviderSettings) -> bool:
    """该网关是否会把思考内容放在 ``reasoning_content`` 里回传。

    目前只有硅基流动明确**不**回传（见 ``_is_siliconflow`` 的实测记录）。
    别的网关保持原行为 —— 宁可多一条告警，也不要漏掉「思考没生效」
    这种能解释正文质量问题的信号。
    """
    return not _is_siliconflow(settings.base_url)


# Packy claude-officially returns 400 if max_tokens exceeds model output cap.
_PACKY_CLAUDE_MAX_OUTPUT_TOKENS = 128_000
# DeepSeek API: max_tokens must be in [1, 393216].
_DEEPSEEK_MAX_OUTPUT_TOKENS = 393_216
# SenseNova API: max_tokens is model-specific (per /v1/models max_output_length).
# glm-5.2: [1, 131072]; deepseek-v4-flash / sensenova-*-flash-lite: [1, 65536].
# Global gateway hard cap observed on several OpenAI-compatible proxies (incl. SenseNova).
_GLOBAL_MAX_OUTPUT_TOKENS = 384_000
_SENSENOVA_GLM_MAX_OUTPUT_TOKENS = 131_072
_SENSENOVA_DEFAULT_MAX_OUTPUT_TOKENS = 65_536
# B.AI (api.b.ai) 网关：deepseek-v4-flash 的 completion 上限（官方路由配 8192）。
# 超过此值 B.AI 会返回 400，因此单独限流。
_BAI_MAX_OUTPUT_TOKENS = 8_192
# 火山方舟 Ark：模型级上限不同（豆包 Seed-2.1 为 262144），统一取较安全的 32768。
# 实测两阶段最长输出约 14k tokens，32768 足够且不会触发 400。
_ARK_MAX_OUTPUT_TOKENS = 32_768
# 智谱 BigModel (open.bigmodel.cn)：max_tokens 只接受 [1, 131072]，
# 默认 384000 会直接 400（code 1210）。实测 glm-5 在 131072 下正常。
_BIGMODEL_MAX_OUTPUT_TOKENS = 131_072
# NVIDIA NIM (integrate.api.nvidia.com)：max_tokens 实测到 65536 仍 200，
# 但 384000 会让请求挂到客户端超时（120s 无响应），因此按中等值限流。
_NVIDIA_MAX_OUTPUT_TOKENS = 65_536


def _model_uses_claude_adaptive(model: str) -> bool:
    """Claude models that require thinking.type=adaptive (not budget_tokens)."""
    m = (model or "").lower()
    return any(
        token in m
        for token in (
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
        )
    )


_EFFORT_TO_ADAPTIVE_OUTPUT: dict[str, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max",
    "xhigh": "max",
}


def _adaptive_output_effort(reasoning_effort: str | None) -> str:
    key = (reasoning_effort or "medium").strip().lower()
    return _EFFORT_TO_ADAPTIVE_OUTPUT.get(key, "medium")


# Sent to OpenAI-compatible gateways; upstream may clamp below these values.
_PRACTICAL_UNLIMITED_MAX_TOKENS = _GLOBAL_MAX_OUTPUT_TOKENS
# Anthropic-style thinking requires budget_tokens < max_tokens.
_PRACTICAL_UNLIMITED_THINKING_BUDGET = _GLOBAL_MAX_OUTPUT_TOKENS - 1


def _effort_budget_tokens(effort: str | None, *, max_output: int) -> int:
    """Thinking budget; must stay below max_output (Anthropic/Packy rule)."""
    del effort  # reserved for future per-effort tuning
    return min(_PRACTICAL_UNLIMITED_THINKING_BUDGET, max(1024, max_output - 1))


def _thinking_enabled(extra_body: dict[str, Any], effort: str | None) -> bool:
    if extra_body:
        if extra_body.get("chat_template_kwargs", {}).get("enable_thinking"):
            return True
        return extra_body.get("thinking", {}).get("type") in ("enabled", "adaptive")
    return effort is not None and effort != "none"


def _packy_anthropic_messages_api(settings: AIProviderSettings) -> bool:
    """Packy claude-officially uses Anthropic Messages API (no role=system in messages)."""
    return _is_packyapi(settings.base_url) and "claude" in (settings.model or "").lower()


def _is_mimo(settings: AIProviderSettings) -> bool:
    return is_mimo_provider(settings.base_url, settings.model)


def _prepare_chat_messages(
    settings: AIProviderSettings,
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Hoist system turns to top-level ``system`` for Anthropic-native Packy routes."""
    if not _packy_anthropic_messages_api(settings):
        return messages, None
    system_parts: list[str] = []
    api_messages: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            text = msg.get("content", "")
            if isinstance(text, str) and text.strip():
                system_parts.append(text)
            continue
        api_messages.append(msg)
    system_param = "\n\n".join(system_parts) if system_parts else None
    return api_messages, system_param


def _prepare_api_messages(
    settings: AIProviderSettings,
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Normalize messages for the active provider before API submission."""
    api_messages, system_param = _prepare_chat_messages(settings, messages)
    if _is_mimo(settings):
        api_messages = patch_messages_for_mimo(
            api_messages,
            model=settings.model,
            reasoning_cache=_MIMO_REASONING_CACHE,
        )
    return api_messages, system_param


def _provider_max_output_tokens(settings: AIProviderSettings) -> int:
    """Per-gateway completion cap (max_tokens); avoids 400 from provider limits."""
    model = (settings.model or "").lower()
    if _is_packyapi(settings.base_url) and "claude" in model:
        cap = _PACKY_CLAUDE_MAX_OUTPUT_TOKENS
    elif _is_deepseek_native(settings.base_url):
        cap = _DEEPSEEK_MAX_OUTPUT_TOKENS
    elif _is_sensenova(settings.base_url):
        _smodel = (settings.model or "").lower()
        if "glm" in _smodel:
            cap = _SENSENOVA_GLM_MAX_OUTPUT_TOKENS
        else:
            cap = _SENSENOVA_DEFAULT_MAX_OUTPUT_TOKENS
    elif _is_bai(settings.base_url):
        # B.AI deepseek-v4-flash 等模型的 completion 上限很低（官方配 8192）。
        # 检测 base_url 优先于 _is_deepseek_model，因为走 B.AI 网关时格式随网关。
        cap = _BAI_MAX_OUTPUT_TOKENS
    elif _is_ark(settings.base_url):
        # 火山方舟：默认 384000 超过模型上限（如豆包 262144），会直接 400。
        cap = _ARK_MAX_OUTPUT_TOKENS
    elif _is_bigmodel(settings.base_url):
        # 智谱 BigModel：上限 131072，超出直接 400（code 1210）。
        cap = _BIGMODEL_MAX_OUTPUT_TOKENS
    elif _is_nvidia(settings.base_url):
        # NVIDIA NIM：384000 会挂到客户端超时，65536 实测正常。
        cap = _NVIDIA_MAX_OUTPUT_TOKENS
    elif _is_mimo(settings):
        cap = mimo_max_output_tokens(settings.model)
    else:
        cap = _PRACTICAL_UNLIMITED_MAX_TOKENS
    return min(cap, _GLOBAL_MAX_OUTPUT_TOKENS)


def _completion_max_tokens(
    settings: AIProviderSettings,
    *,
    extra_body: dict[str, Any],
    effort: str | None,
) -> int:
    """Total completion budget (thinking + content) for OpenAI-compatible APIs."""
    del effort, extra_body
    return _provider_max_output_tokens(settings)


def _resolve_thinking_params(
    settings: AIProviderSettings,
    *,
    thinking: bool | None,
    reasoning_effort: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Return (extra_body, reasoning_effort) for chat.completions.create."""
    _thinking = thinking if thinking is not None else settings.thinking
    _effort = reasoning_effort if reasoning_effort is not None else settings.reasoning_effort
    model = settings.model or ""

    if _is_sensenova(settings.base_url):
        # SenseNova (token.sensenova.cn) 是商汤日日新网关，位于 OpenAI 兼容
        # 代理，支持 deepseek-v4-flash 等模型。其 thinking.type 只接受
        # "enabled" / "disabled" / "auto"，不接受 DeepSeek 原生的 "adaptive"。
        # 注意：检测 base_url 优先于 _is_deepseek_model，因为用户通过
        # SenseNova 代理调用 deepseek 模型时，参数格式随网关而非 DeepSeek 原生。
        if _thinking:
            extra_body = {"thinking": {"type": "enabled"}}
            return extra_body, _effort or "medium"
        else:
            extra_body = {"thinking": {"type": "disabled"}}
            return extra_body, None

    if _is_bai(settings.base_url):
        # B.AI (api.b.ai) 网关代理真实 DeepSeek 推理模型（deepseek-v4-flash 等），
        # thinking 请求格式用 DeepSeek 原生风格（thinkingFormat=deepseek）：
        # thinking.type=adaptive + output_config.effort。
        # B.AI 声明的 reasoningEfforts 只有 low/medium/high（无 max），
        # 把 "max" 夹到 "high" 以免上游 400。
        # 注意：检测 base_url 优先于 _is_deepseek_model。
        _effort = _adaptive_output_effort(_effort)
        if _effort == "max":
            _effort = "high"
        if _thinking:
            extra_body = {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": _effort},
            }
            return extra_body, _effort
        else:
            extra_body = {
                "thinking": {"type": "disabled"},
            }
            return extra_body, None

    if _is_ark(settings.base_url):
        # 火山方舟：thinking.type 只认 enabled/disabled（不接受 adaptive），
        # 强度用 reasoning_effort；上游只支持 low/medium/high。
        # 不论设置里选的是什么，方舟一律用 low（实测 low 比 high/max 快数倍，
        # 且关闭思考时正文冗长、反而更慢）。
        if _thinking:
            from pa_agent.ai.ark_gateway import ARK_THINKING_EFFORT

            return {"thinking": {"type": "enabled"}}, ARK_THINKING_EFFORT
        return {"thinking": {"type": "disabled"}}, None

    if _is_bigmodel(settings.base_url) or _is_scnet(settings.base_url):
        # 智谱 BigModel / 超算互联网：两者都认 thinking.type = enabled / disabled。
        # - BigModel 不开 thinking 更快（glm-5 实测 0.9s vs 2.4s），但仍按设置走；
        # - 超算的 GLM 系模型**必须**开 thinking，否则返回空正文
        #   （finish_reason=length 且 content 为空），因此强制开启。
        # 强度用 reasoning_effort；上游没有 max，夹到 high。
        force_on = _is_scnet(settings.base_url) and "glm" in model.lower()
        if _thinking or force_on:
            _effort_text = _adaptive_output_effort(_effort)
            if _effort_text == "max":
                _effort_text = "high"
            return {"thinking": {"type": "enabled"}}, _effort_text
        return {"thinking": {"type": "disabled"}}, None

    if _is_nvidia(settings.base_url):
        # NVIDIA NIM 不认 thinking 字段（传了直接 400 Bad Request）。
        # 它只接受 reasoning_effort，且该网关下模型名常含 deepseek，
        # 必须在这里拦下，否则会落到下面的 DeepSeek 原生分支。
        if _thinking:
            _effort_text = _adaptive_output_effort(_effort)
            if _effort_text == "max":
                _effort_text = "high"
            return {}, _effort_text
        return {}, None

    if _is_codearts_model(model):
        # CodeArts 上游在流式路径拒收 DeepSeek 原生的 adaptive（实测 119 magpie
        # 网关 stream + adaptive -> 400，非流式反而接受），只认 enabled/disabled；
        # 它也不需要 output_config，这里按自身格式返回。
        if _thinking:
            return {"thinking": {"type": "enabled"}}, _effort or "medium"
        return {"thinking": {"type": "disabled"}}, None

    if _is_deepseek_native(settings.base_url) or _is_deepseek_model(model):
        # DeepSeek v4+ requires thinking.type=adaptive + output_config.effort;
        # the old "enabled"/"disabled" values are no longer accepted.
        # Also covers DeepSeek models proxied through non-native gateways (e.g. QClaw).
        if _thinking:
            extra_body: dict[str, Any] = {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": _adaptive_output_effort(_effort)},
            }
            return extra_body, _effort or "medium"
        else:
            extra_body = {
                "thinking": {"type": "disabled"},
            }
            return extra_body, None

    if _is_minimax(settings.base_url):
        # MiniMax (api.minimax.io):
        # - thinking.type only accepts "adaptive" (on) or "disabled" (off); no budget_tokens
        # - reasoning_split=True exposes thinking via reasoning_content / reasoning_details
        # - M2.x cannot disable thinking; "disabled" is accepted but ignored
        if _thinking:
            extra_body = {
                "thinking": {"type": "adaptive"},
                "reasoning_split": True,
            }
        else:
            extra_body = {
                "thinking": {"type": "disabled"},
                "reasoning_split": True,
            }
        # MiniMax does not use reasoning_effort
        return extra_body, None

    if _is_mimo(settings):
        # MiMo: DeepSeek-style reasoning via chat_template_kwargs.enable_thinking
        return resolve_mimo_thinking_extra_body(thinking=_thinking), (
            _effort or "medium" if _thinking else None
        )

    if not _thinking:
        return {}, None

    max_out = _completion_max_tokens(
        settings, extra_body={}, effort=_effort
    )

    if _is_packyapi(settings.base_url) and "claude" in model.lower():
        # Packy (e.g. claude-officially): budget_tokens only; reasoning_effort rejected.
        budget = _effort_budget_tokens(_effort, max_output=max_out)
        return (
            {"thinking": {"type": "enabled", "budget_tokens": budget}},
            None,
        )

    if _is_kkai_openai_proxy(settings.base_url):
        # KKAI claude-opus-4-5: reasoning_effort -> 503 paprika_mode on some routes.
        budget = _effort_budget_tokens(_effort, max_output=max_out)
        return (
            {"thinking": {"type": "enabled", "budget_tokens": budget}},
            None,
        )

    if _model_uses_claude_adaptive(model):
        # Yunwu / New-API style gateways: Opus 4.7+ needs adaptive thinking.
        return (
            {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": _adaptive_output_effort(_effort)},
            },
            _effort or "medium",
        )

    if "claude" in model.lower():
        budget = _effort_budget_tokens(_effort, max_output=max_out)
        return (
            {"thinking": {"type": "enabled", "budget_tokens": budget}},
            _effort or "medium",
        )

    # Other models on OpenAI-compatible proxies (o-series, deepseek-reasoner, etc.)
    return {}, _effort or "medium"


class DeepSeekClient:
    """Thin wrapper around the OpenAI-compatible DeepSeek API."""

    def __init__(self, settings: AIProviderSettings, logger_: logging.Logger | None = None) -> None:
        self._settings = settings
        self._log = logger_ or logger
        # openai.OpenAI 内部持有一个 httpx.Client（连接池 + TLS 会话）。每次请求
        # 都新建的话，TLS 握手与 DNS 解析都要重来一遍，而本项目一轮分析会连发
        # 好几次（stage1 / stage2 / 重试 / 降级）。按 (base_url, api_key) 复用。
        self._clients: dict[tuple[str, str, int], Any] = {}

    def _client_for(self, openai_cls: Any, kwargs: dict[str, Any]) -> Any:
        """Return a cached ``OpenAI`` client for these connection parameters."""
        key = (
            str(kwargs.get("base_url") or ""),
            str(kwargs.get("api_key") or ""),
            int(kwargs.get("max_retries", 2) or 0),
        )
        cached = self._clients.get(key)
        if cached is not None:
            return cached
        client = openai_cls(**kwargs)
        # 候选链最多十几条，缓存上限留一点余量，避免长期运行堆积连接池。
        if len(self._clients) >= 24:
            self._clients.clear()
        self._clients[key] = client
        return client

    def update_provider(self, settings: AIProviderSettings) -> None:
        """Replace in-memory provider settings (e.g. after QClaw auto-fallback)."""
        self._settings = settings

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        context_window: int | None = None,
        cancel_token: "CancelToken | None" = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        """Send *messages* to the DeepSeek API and return a structured reply.

        Raises CancelledError if cancel_token is set before the call.
        Never sends temperature/top_p/presence_penalty/frequency_penalty.
        """
        # Check cancellation before making the network call
        if cancel_token is not None and cancel_token.is_set():
            raise CancelledError("Request cancelled before API call")

        extra_body, _effort = _resolve_thinking_params(
            self._settings, thinking=thinking, reasoning_effort=reasoning_effort
        )
        extra_body = {**extra_body, **_openclaw_agent_request_extra(self._settings)}
        api_messages, system_param = _prepare_api_messages(self._settings, messages)
        if system_param:
            extra_body = {**extra_body, "system": system_param}
        _thinking_on = _thinking_enabled(extra_body, _effort)
        _max_tokens = _completion_max_tokens(
            self._settings, extra_body=extra_body, effort=_effort
        )

        masked_key = mask_secret(self._settings.api_key)
        self._log.debug(
            "DeepSeekClient.chat: model=%s thinking=%s effort=%s max_tokens=%s "
            "system_hoisted=%s key=...%s msgs=%d",
            self._settings.model,
            _thinking_on,
            _effort,
            _max_tokens,
            bool(system_param),
            masked_key[-4:] if len(masked_key) >= 4 else "****",
            len(api_messages),
        )
        from pa_agent.ai.model_trace import mark as _trace_mark, record as _trace_record

        _trace_model = _effective_api_model(self._settings)
        _trace_record(_trace_model, self._settings.base_url)

        openai_cls = _load_openai()

        _openai_kwargs: dict[str, Any] = {
            "base_url": self._settings.base_url,
            "api_key": self._settings.api_key,
        }
        # SenseNova free-fallback path: fail fast on 429/transient SDK retries
        # so the orchestrator can rotate free candidates without long waits.
        _sensenova_fast_fail = is_sensenova_fallback_eligible(self._settings.base_url)
        if _sensenova_fast_fail:
            _openai_kwargs["max_retries"] = 0
        client = self._client_for(openai_cls, _openai_kwargs)

        t0 = time.monotonic()
        create_kwargs: dict[str, Any] = {
            "model": _effective_api_model(self._settings),
            "messages": api_messages,
            "timeout": timeout_s,
            "max_tokens": _max_tokens,
        }
        if extra_body:
            create_kwargs["extra_body"] = extra_body
        if _effort is not None:
            create_kwargs["reasoning_effort"] = _effort
        # When thinking mode is OFF, set temperature=0 for maximum instruction-following
        # fidelity and JSON format compliance.  Thinking mode is incompatible with
        # temperature (DeepSeek/Anthropic spec), so we only inject it when safe.
        # 火山方舟部分模型（如 Kimi-K3.1-Pro）只接受 temperature=1，因此不发送该参数。
        if not _thinking_on and not _is_ark(self._settings.base_url):
            create_kwargs["temperature"] = 0
        _rl_kwargs: dict[str, Any] = {
            "log": self._log,
            "stage_label": "DeepSeek",
            "cancel_token": cancel_token,
        }
        if _sensenova_fast_fail:
            _rl_kwargs["max_retries"] = 0
        try:
            response = call_with_rate_limit_backoff(
                lambda: client.chat.completions.create(
                    **create_kwargs,
                    # IMPORTANT: do NOT add temperature, top_p, presence_penalty,
                    # frequency_penalty — they are incompatible with thinking mode.
                ),
                **_rl_kwargs,
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            self._log.error("DeepSeekClient API error after %.0f ms: %s", latency_ms, exc)
            _trace_mark(_trace_model, ok=False)
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        _trace_mark(_trace_model, ok=True)

        msg = response.choices[0].message
        content = msg.content or ""
        reasoning_content = getattr(msg, "reasoning_content", None) or ""
        # MiniMax with reasoning_split=True may also use reasoning_details
        if not reasoning_content:
            details = getattr(msg, "reasoning_details", None)
            if details:
                parts = []
                for detail in details:
                    t = detail.get("text") if isinstance(detail, dict) else getattr(detail, "text", None)
                    if t:
                        parts.append(t)
                reasoning_content = "".join(parts)

        if _is_mimo(self._settings):
            store_reasoning_from_response(
                api_messages,
                response_message_dict(content, reasoning_content, msg),
                _MIMO_REASONING_CACHE,
            )

        # Build usage
        u = response.usage
        usage = AIUsage(
            prompt_tokens=getattr(u, "prompt_tokens", 0),
            cached_prompt_tokens=_extract_cached_prompt_tokens(u),
            completion_tokens=getattr(u, "completion_tokens", 0),
            total_tokens=getattr(u, "total_tokens", 0),
        )

        request_id = getattr(response, "id", "") or ""

        # Build raw dict for debug tab — mask API key if it somehow appears
        raw: dict[str, Any] = {
            "id": request_id,
            "model": getattr(response, "model", ""),
            "content": content,
            "reasoning_content": reasoning_content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "cached_prompt_tokens": usage.cached_prompt_tokens,
                "cache_miss_tokens": usage.cache_miss_tokens,
                "cache_hit_rate_pct": round(usage.cache_hit_rate * 100, 1),
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            "latency_ms": latency_ms,
        }

        self._log.debug(
            "DeepSeekClient.chat done: latency=%.0f ms tokens=%d/%d",
            latency_ms, usage.prompt_tokens, usage.completion_tokens,
        )

        # Log KV-cache hit rate so operators can monitor savings.
        # DeepSeek硬盘缓存：prompt_cache_hit_tokens 是命中缓存的 token 数。
        if usage.prompt_tokens > 0:
            hit_rate = usage.cached_prompt_tokens / usage.prompt_tokens * 100
            self._log.info(
                "KV-cache: hit=%d miss=%d total_prompt=%d hit_rate=%.1f%%",
                usage.cached_prompt_tokens,
                usage.prompt_tokens - usage.cached_prompt_tokens,
                usage.prompt_tokens,
                hit_rate,
            )

        return AIReply(
            content=content,
            reasoning_content=reasoning_content,
            raw=raw,
            usage=usage,
            request_id=request_id,
            latency_ms=latency_ms,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Callable[[str], None] | None = None,
        on_content_token: Callable[[str], None] | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: "CancelToken | None" = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        """Stream *messages* to the DeepSeek API, calling callbacks per token.

        Follows the official DeepSeek streaming example exactly:
        - reasoning_content tokens arrive first (thinking phase)
        - content tokens arrive after (answer phase)
        - delta.reasoning_content is None (not empty string) when absent

        Parameters
        ----------
        on_reasoning_token:
            Called with each reasoning/thinking token chunk as it arrives.
        on_content_token:
            Called with each content token chunk as it arrives.

        Returns the same AIReply as chat() once the stream is complete.
        Raises CancelledError if cancel_token is set before or during the call.
        """
        if cancel_token is not None and cancel_token.is_set():
            raise CancelledError("Request cancelled before API call")

        from pa_agent.ai.qoder_connector import is_openclaw_qc_model
        from pa_agent.ai.trae_connector import is_openclaw_twc_model

        if is_openclaw_twc_model(self._settings.model):
            raise RuntimeError(
                "模型 openclaw_twc 必须使用 TRAE Work CN 路由，但当前仍在使用 DeepSeekClient。"
                "请在「AI 模型」设置中重新保存，或重启应用后再分析。"
            )
        if is_openclaw_qc_model(self._settings.model):
            raise RuntimeError(
                "模型 openclaw_qc 必须使用 Qoder CN 路由，但当前仍在使用 DeepSeekClient。"
                "请在「AI 模型」设置中重新保存，或重启应用后再分析。"
            )

        extra_body, _effort = _resolve_thinking_params(
            self._settings, thinking=thinking, reasoning_effort=reasoning_effort
        )
        extra_body = {**extra_body, **_openclaw_agent_request_extra(self._settings)}
        api_messages, system_param = _prepare_api_messages(self._settings, messages)
        if system_param:
            extra_body = {**extra_body, "system": system_param}
        _thinking_on = _thinking_enabled(extra_body, _effort)
        _max_tokens = _completion_max_tokens(
            self._settings, extra_body=extra_body, effort=_effort
        )

        self._log.info(
            "DeepSeekClient.stream_chat: model=%s thinking=%s reasoning_effort=%s "
            "max_tokens=%s system_hoisted=%s msgs=%d",
            self._settings.model,
            _thinking_on,
            _effort,
            _max_tokens,
            bool(system_param),
            len(api_messages),
        )
        # 工具栏「实际模型」徽标的数据源：这里才是真正发出去的模型名
        # （方舟会先把别名翻译成真实 ID），失败时置 False 让界面显示降级过程。
        from pa_agent.ai.model_trace import mark as _trace_mark, record as _trace_record

        _trace_model = _effective_api_model(self._settings)
        _trace_record(_trace_model, self._settings.base_url)

        openai_cls = _load_openai()

        _openai_kwargs: dict[str, Any] = {
            "base_url": self._settings.base_url,
            "api_key": self._settings.api_key,
        }
        _sensenova_fast_fail = is_sensenova_fallback_eligible(self._settings.base_url)
        if _sensenova_fast_fail:
            _openai_kwargs["max_retries"] = 0
        client = self._client_for(openai_cls, _openai_kwargs)

        t0 = time.monotonic()
        reasoning_content = ""
        content = ""
        request_id = ""
        model_name = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cached_tokens = 0

        _stream_idle_limit = _stream_timeout_from_env(_STREAM_IDLE_TIMEOUT_ENV, 600.0)
        _stream_total_limit = _stream_timeout_from_env(_STREAM_TOTAL_TIMEOUT_ENV, 1800.0)
        _stream_stop = threading.Event()
        _stream_activity = {"last": time.monotonic(), "abort": ""}

        try:
            # Build kwargs with stream_options to get usage in the final chunk.
            # Some providers may not support it; if the create() call itself
            # rejects stream_options we retry without it.
            stream_kwargs: dict[str, Any] = {
                "model": _effective_api_model(self._settings),
                "messages": api_messages,
                "timeout": timeout_s,
                "max_tokens": _max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if extra_body:
                stream_kwargs["extra_body"] = extra_body
            if _effort is not None:
                stream_kwargs["reasoning_effort"] = _effort

            def _create_stream() -> Any:
                try:
                    return client.chat.completions.create(**stream_kwargs)
                except Exception as _exc:  # noqa: BLE001
                    # Rate-limit must bubble up so backoff can retry the same call
                    # (don't silently downgrade to no-stream_options).
                    # SenseNova: backoff max_retries=0 below, so a 429 fails fast
                    # and the orchestrator can rotate free candidates.
                    if is_rate_limit_error(_exc):
                        raise
                    # Retry without stream_options if provider rejects it
                    self._log.debug("stream_options not supported; retrying without it")
                    kwargs_no_so = dict(stream_kwargs)
                    kwargs_no_so.pop("stream_options", None)
                    return client.chat.completions.create(**kwargs_no_so)

            _rl_kwargs: dict[str, Any] = {
                "log": self._log,
                "stage_label": "DeepSeek",
                "cancel_token": cancel_token,
            }
            if _sensenova_fast_fail:
                _rl_kwargs["max_retries"] = 0
            stream = call_with_rate_limit_backoff(
                _create_stream,
                **_rl_kwargs,
            )

            # 2026-11-19 线上事故：网关挂住后 SSE 既无数据也不断开，openai/httpx
            # 的 timeout 对「连接已建立但静默」的流不生效，整个 tick 永久阻塞
            # （守护进程 27 分钟既没补偿也没分析）。这里加应用层看门狗：
            # 空闲或总时长超限就从另一个线程关掉流，主循环立刻失败退出。
            def _watch_stream() -> None:
                while not _stream_stop.wait(1.0):
                    now = time.monotonic()
                    idle = now - _stream_activity["last"]
                    total = now - t0
                    if idle < _stream_idle_limit and total < _stream_total_limit:
                        continue
                    _stream_activity["abort"] = (
                        "idle %.0fs (limit %.0fs)" % (idle, _stream_idle_limit)
                        if idle >= _stream_idle_limit
                        else "total %.0fs (limit %.0fs)" % (total, _stream_total_limit)
                    )
                    self._log.warning(
                        "DeepSeekClient stream watchdog fired: %s - closing stream",
                        _stream_activity["abort"],
                    )
                    try:
                        stream.close()
                    except Exception:  # noqa: BLE001 - close() failure must not keep the watchdog alive
                        pass
                    return

            threading.Thread(
                target=_watch_stream, name="pa-stream-watchdog", daemon=True
            ).start()

            finish_reason: str | None = None
            for chunk in stream:
                _stream_activity["last"] = time.monotonic()
                # Check cancellation on each chunk
                if cancel_token is not None and cancel_token.is_set():
                    raise CancelledError("Request cancelled during streaming")

                # Extract usage from the final chunk (stream_options)
                if hasattr(chunk, "usage") and chunk.usage is not None:
                    u = chunk.usage
                    prompt_tokens = getattr(u, "prompt_tokens", 0) or prompt_tokens
                    completion_tokens = getattr(u, "completion_tokens", 0) or completion_tokens
                    total_tokens = getattr(u, "total_tokens", 0) or total_tokens
                    cached_tokens = _extract_cached_prompt_tokens(u) or cached_tokens

                if not getattr(chunk, "choices", None):
                    continue

                request_id = request_id or (getattr(chunk, "id", "") or "")
                model_name = model_name or (getattr(chunk, "model", "") or "")

                choice0 = chunk.choices[0]
                # 2026-11-17 审计 P1-2：流式从不读 finish_reason，于是
                # 「thinking 把 max_tokens 吃满、content 为空」被当成普通空
                # 输出交给校验器，白白重试 3 轮；上层也没法按「截断不可重试」
                # 切到备用通道（sensenova_fallback 已经有这套语义）。
                _finish = getattr(choice0, "finish_reason", None)
                if _finish:
                    finish_reason = str(_finish)
                delta = getattr(choice0, "delta", None)
                if delta is None:
                    continue

                # Official pattern: reasoning_content is None when absent, not ""
                # reasoning_content arrives first (thinking phase), then content
                # MiniMax with reasoning_split=True uses delta.reasoning_details[].text
                # instead of delta.reasoning_content.
                r = getattr(delta, "reasoning_content", None)
                if not r:
                    # MiniMax streaming: reasoning_details is a list of dicts
                    details = getattr(delta, "reasoning_details", None)
                    if details:
                        for detail in details:
                            t = detail.get("text") if isinstance(detail, dict) else getattr(detail, "text", None)
                            if t:
                                r = (r or "") + t
                if r:
                    reasoning_content += r
                    if on_reasoning_token is not None:
                        on_reasoning_token(r)
                # 不要用 elif：部分网关（实测 NVIDIA NIM 的 step-5-preview）
                # 会在同一个 chunk 里同时给出 reasoning_content 和 content，
                # 用 elif 会把这一段正文整段丢掉，导致 JSON 从中间开始。
                _delta_content = getattr(delta, "content", None)
                if _delta_content:
                    content += _delta_content
                    if on_content_token is not None:
                        on_content_token(_delta_content)

            if _stream_activity["abort"]:
                raise RuntimeError(
                    "%s: stream stalled - %s"
                    % (self._settings.model, _stream_activity["abort"])
                )

        except CancelledError:
            raise
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            self._log.error("DeepSeekClient stream error after %.0f ms: %s", latency_ms, exc)
            _trace_mark(_trace_model, ok=False)
            if _stream_activity["abort"]:
                raise RuntimeError(
                    "%s: stream stalled - %s"
                    % (self._settings.model, _stream_activity["abort"])
                ) from exc
            raise
        finally:
            _stream_stop.set()

        latency_ms = (time.monotonic() - t0) * 1000
        if finish_reason in ("length", "content_filter"):
            # length：被 max_tokens 截断（最常见是 thinking 吃满预算、正文为空）。
            # content_filter：被服务商的内容审核拦断，拿到的同样是半截输出。
            # 两者都要抛 RuntimeError，让编排层按「截断不可重试」切备用通道，
            # 而不是把半截 JSON / 空正文送去校验再重试三次；错误文本带
            # truncated，上层 _retryable_call_error() 据此判定不可重试。
            _trace_mark(_trace_model, ok=False)
            _filtered = finish_reason == "content_filter"
            self._log.warning(
                "DeepSeekClient stream %s (finish_reason=%s, content_chars=%d "
                "reasoning_chars=%d model=%s base_url=%s)",
                
                "blocked by provider content filter" if _filtered else "truncated by max_tokens",
                finish_reason,
                len(content),
                len(reasoning_content),
                model_name or self._settings.model,
                self._settings.base_url,
            )
            raise RuntimeError(
                f"{self._settings.model}: truncated (finish_reason={finish_reason})"
            )
        _trace_mark(_trace_model, ok=True)

        usage = AIUsage(
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        raw: dict[str, Any] = {
            "id": request_id,
            "model": model_name,
            "content": content,
            "reasoning_content": reasoning_content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "cached_prompt_tokens": usage.cached_prompt_tokens,
                "cache_miss_tokens": usage.cache_miss_tokens,
                "cache_hit_rate_pct": round(usage.cache_hit_rate * 100, 1),
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
        }

        self._log.info(
            "DeepSeekClient.stream_chat done: latency=%.0f ms "
            "reasoning_chars=%d content_chars=%d deepseek_thinking=%s effort=%s",
            latency_ms,
            len(reasoning_content),
            len(content),
            _thinking_on,
            _effort,
        )

        # Log KV-cache hit rate for stream calls as well.
        if usage.prompt_tokens > 0:
            hit_rate = usage.cached_prompt_tokens / usage.prompt_tokens * 100
            self._log.info(
                "KV-cache: hit=%d miss=%d total_prompt=%d hit_rate=%.1f%%",
                usage.cached_prompt_tokens,
                usage.prompt_tokens - usage.cached_prompt_tokens,
                usage.prompt_tokens,
                hit_rate,
            )
        if not content.strip():
            self._log.warning(
                "API returned empty content (model=%s base_url=%s). "
                "Check 原始 tab Raw Response; for KKAI/Claude ensure model ID and token group match.",
                self._settings.model,
                self._settings.base_url,
            )
        from pa_agent.ai.glm_flash_lite import is_glm_flash
        # 注意 _provider_returns_reasoning：硅基流动的流式响应根本不带
        # reasoning_content，真去告警就是每轮一条必然误报（实测 21 条/天）。
        if (
            _thinking_on
            and len(reasoning_content) < 80
            and not is_glm_flash(self._settings)
            and _provider_returns_reasoning(self._settings)
        ):
            self._log.warning(
                "Thinking enabled but reasoning_content is very short (%d chars). "
                "For KKAI/Claude use reasoning_effort (not DeepSeek extra_body); "
                "check model ID, token group, and reasoning_effort=%s.",
                len(reasoning_content),
                _effort,
            )

        if _is_mimo(self._settings):
            store_reasoning_from_response(
                api_messages,
                {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning_content,
                },
                _MIMO_REASONING_CACHE,
            )

        return AIReply(
            content=content,
            reasoning_content=reasoning_content,
            raw=raw,
            usage=usage,
            request_id=request_id,
            latency_ms=latency_ms,
        )
