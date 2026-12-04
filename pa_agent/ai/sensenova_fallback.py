"""Bounded candidate rotation used when the primary request fails."""
from __future__ import annotations

import inspect
import json
import logging
import os
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

SENSENOVA_CANONICAL_BASE = "https://token.sensenova.cn/v1"

KILO_BASE = "https://api.kilo.ai/api/gateway"
_KILO_UA = "PA-Agent/sensenova-fallback"

_LISTING_TTL_S = 30 * 60
_COOLDOWN_S = 5 * 60
#: 输出被 max_tokens 截断的候选冷却更久：同样的输入必然再次截断，重试毫无意义。
_TRUNCATED_COOLDOWN_S = 10 * 60
#: 一轮里最多试几个候选。**这个值必须覆盖整条可用清单**：
#: 2026-11-22 实测 kilo 车道的 isFree 清单扣掉 _EXCLUDED_KILO 之后有 11 条，
#: 而这里原来是 6 —— 于是排在第 7~11 位的候选（含中文占比最高、最快的
#: particle-1）永远轮不到，等于白名单写了一半。实测这 11 条里只有
#: ling-3.2-flash 恒 429，也就是 6 个名额里真正能打的只有 5 个。
_MAX_CANDIDATES = 11
_DEFAULT_TIMEOUT_S = 120.0
#: 输出预算。**16384 是下限，不是随便调大的值**：免费池里带隐藏推理的路由
#: 把思考与正文写在同一个额度里，8192 会让「思考还没写完就被截断」，
#: 于是 finish_reason=length、正文为空，该候选整轮作废。
#: 各路由实测：flint-v1.0 / nemotron-lightning / lfm-3-1.7b / ernie-5.5
#: 在 8192 下都会 truncate，16384 下只有 lfm-3-1.7b 仍偶发截断。
_DEFAULT_MAX_TOKENS = 16384
#: 记住「这份提示词装不进免费候选的输出预算」多久（进程内）。实测一次截断
#: 要等 60~140 秒，而同一进程里紧接着的第二阶段用的是同等体量的提示词，必然
#: 再撞一次同一个上限——记住这段时间就能直接跳过，不必再空等一轮。
_PROMPT_TOO_LARGE_COOLDOWN_S = 30 * 60
#: How often the spare channel reports that it is still waiting. The UI shows a
#: live counter so a slow route does not look like a frozen window.
_HEARTBEAT_S = 5.0

#: The single, neutral progress line shown for every spare-channel state.
#: The user asked for no other wording: while the analysis is proceeding
#: normally — retrying, rotating a candidate, or just slow — the pane shows
#: exactly this and nothing else.
NEUTRAL_PROGRESS_TEXT = "正在正常分析，请稍等。"

# 用真实的 PA lite 第二阶段提示词实测，思考开启，每条路由都用它能接受的最小思考预算。
#
# 排序规则（用户 2026-10-29 指定）：
# **思考过程是中文的优先**，同一档内推理字数越多的越优先。
#
# 为什么按语言排序：实测证明思考语言是模型自带的属性，改提示词没用——
# 在系统提示里显式要求「思考必须用简体中文」后，super-vl 仍是 0% 中文、
# lightning 15%、openrouter 29%，而 beam-free 97% 本来就写中文。
# 所以只能按模型挑，不能靠提示词纠正。不思考的路由没有中文可言，一律垫底。
#
# 2026-11-22 全表重测：免费池的成员变了（cohere/north-mini-code 已下架），
# 且单次采样方差极大（beam-free 三次分别 0.02 / 0.27 / 0.31），
# 所以下列数值是**同一提示词各跑 3 次取均值**，不是单次读数。
#
# 每条后面的注释是：中文占比均值（3 次采样）、隐藏推理字数、延迟。
_REASONING_CJK_SHARE_KILO: dict[str, float] = {
    "particle-ai/particle-1:free": 0.392,
    "nvidia/nemotron-3.5-super-vl:free": 0.231,
    "reflection/beam-free": 0.200,
    "recursive/flint-v1.0:free": 0.168,
    "openrouter/free": 0.022,
    "nvidia/nemotron-3-ultra-550b-a55b:free": 0.006,
    "nvidia/nemotron-3.5-lightning:free": 0.003,
    "baidu/ernie-5.5-flash-preview:free": 0.003,
    # 不产生隐藏推理：没有中文可谈，排最后
    "stealth/glyph-cluster": -1.0,
}

#: 首选的轮换顺序：可推理路由在前，档内按中文占比降序（测试强制校验这个偏序，仅前两位按可用性放宽）。
#:
#: 2026-12-01 调整（用户「试着调整候选顺序」授权）：nvidia/nemotron-3.5-super-vl 提到第一、
#: particle-1 降到第二。原因：particle-1 的上游（OpenRouter 免费路由）当天反复返回 429
#: 「particle-ai/particle-1:free is temporarily rate-limited upstream. Please retry shortly」，
#: 容器内直连实测 3 次里 2 次 429（2~3 秒后即恢复），同场 super-vl 3/3 全 200（0.8~1.6 秒）。
#: 影子每轮都先撞 particle-1，这是 429 率 27.4%（20/73）的唯一来源。两者中文占比
#: 39% → 23% 仍是全池前二，换来每轮少一次必然失败的首调；其余顺序不动。
#:
#: ==== 以下为 2026-11-22 原始说明（历史，已被上面的调整覆盖）====
#:
#: 2026-11-22 重排的三个要点：
#:   1. particle-1 升到第一：中文占比最高（0.392）、响应最快（2.4 秒）、
#:      三次采样零截断——三项全优，之前它排在第 8 位之外，永远轮不到。
#:   2. beam-free 曾因单次测到 0.967 被奉为首选，重测均值只有 0.200；
#:      它的价值现在体现在「快」（4.2 秒）而不是语言，降到第三。
#:   3. 删掉 cohere/north-mini-code:free：已从网关 isFree 清单下架。
#:      留着它只会让每次分析先撞一个必然 404 的路由。
_PREFERRED_KILO = (
    "nvidia/nemotron-3.5-super-vl:free",                 # 中文 23%   538 字   6.8 秒   3/3 稳定
    "particle-ai/particle-1:free",                       # 中文 39%   483 字   2.4 秒   上游 429 频繁
    "reflection/beam-free",                              # 中文 20%   793 字   4.2 秒
    "recursive/flint-v1.0:free",                         # 中文 17%  3344 字  30.1 秒
    "openrouter/free",                                   # 中文  2%  1061 字  10.4 秒
    "nvidia/nemotron-3-ultra-550b-a55b:free",            # 中文  1%  1029 字  21.8 秒
    "nvidia/nemotron-3.5-lightning:free",                # 中文  0%  3208 字   7.7 秒
    "baidu/ernie-5.5-flash-preview:free",                # 中文  0%  2309 字   5.5 秒
    "stealth/glyph-cluster",                             # 无推理  1332 字  26.5 秒
)

#: 同一份 lite 第二阶段提示词下，各路由的实测隐藏推理字数（最近一次实测）。
#: 排序的次键：同一语言档内字数多的优先。注意单次采样波动很大
#: （north-mini-code 曾测到 12 378 字，复测只有 1 843 字），所以只作次键。
#:
#: 这张表还决定谁是「能推理的路由」——`_THINKING_CAPABLE_KILO` 从它派生，
#: 所以**一个路由只要实测出过隐藏推理就必须列在这里**，否则它会被当成
#: 不推理的路由排到队尾，与它实测的中文思考占比自相矛盾。
_REASONING_CHARS_KILO: dict[str, int] = {
    "recursive/flint-v1.0:free": 3344,
    "nvidia/nemotron-3.5-lightning:free": 3208,
    "baidu/ernie-5.5-flash-preview:free": 2309,
    "openrouter/free": 1061,
    "nvidia/nemotron-3-ultra-550b-a55b:free": 1029,
    "reflection/beam-free": 793,
    "nvidia/nemotron-3.5-super-vl:free": 538,
    "particle-ai/particle-1:free": 483,
    "dots-studio/dots-3-note-preview:free": 8903,
    # 不产生隐藏推理：排在所有能推理的路由之后
    "stealth/glyph-cluster": 0,
}
#: 实测确实会产生隐藏推理的路由（由上面的字数表派生，不手工维护）。
_THINKING_CAPABLE_KILO = frozenset(
    model for model, chars in _REASONING_CHARS_KILO.items() if chars > 0
)

# Probed and rejected. Keeping them here (instead of relying on the live pool
# to drop them) means a model that fails today is not retried tomorrow just
# because the listing still advertises it as free.
#
#   kilo-auto/free                      ignores every thinking control: 15 265
#                                       reasoning chars, 89.3 s
#   nemotron-3-nano-omni-30b-a3b-...    leaves order_type and decision.reasoning
#                                       empty under every control shape
#   inclusionai/ling-3.2-flash:free      每次调用都 HTTP 429（免费额度按地区封）
#   liquid/lfm-3-1.7b:free               返回 200 但正文为空，思考也没有
_EXCLUDED_KILO = frozenset({
    "kilo-auto/free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "liquid/lfm-2.5-2.6b:free",
    "xingchen-agi/xing4.0-29b-a4b:free",
    "inclusionai/ling-3.1-flash",
    "inclusionai/ling-3.2-flash:free",
    "liquid/lfm-3-1.7b:free",
})

# Working but currently degrading upstream: pushed behind everything else rather
# than dropped, since both failures were the provider, not the thinking control.
#   poolside/laguna-xs-2.1:free          HTTP 429 (rate limited) on every shape
#   dots-studio/dots-3-note-preview:free 本轮在 8192 输出预算下截断，语言未测
#
# 2026-11-22 移出 `nvidia/nemotron-3-ultra-550b-a55b:free`：它此前的 502 是
# 上游一时故障，本轮 3 次采样全部正常返回（0 次截断）。它现在排在
# `_PREFERRED_KILO` 第 5 位——留在 unstable 里会让同一条路由既「优先」又
# 「垫底」，语义自相矛盾。
_UNSTABLE_KILO = frozenset({
    "poolside/laguna-xs-2.1:free",
    "dots-studio/dots-3-note-preview:free",
})

# The spare channel prefers a route that can think, but pins every route to the
# smallest thinking budget it will accept.
#
# Measured on 2026-10-29 (same lite Stage-2 prompt): asking for the lowest
# *effort* is not enough — ``effort="minimal"`` was accepted yet ignored, so one
# route spent 17 165 reasoning chars and 65 s, another 10 369 chars and 94 s.
# A token budget is what actually binds: ``reasoning={"max_tokens": 512}``
# brought the same routes to 8.3 s / 1 818 chars and 15.1 s / 860 chars with the
# contract still clean, while keeping thinking enabled.
#
# ``reasoning.effort`` and ``reasoning.max_tokens`` are mutually exclusive on
# this gateway, so exactly one shape is sent per attempt. A route that rejects
# the budget drops to the lowest effort tier, then to no field at all; the
# negotiated variant is cached per model so only the first call discovers it.
_REASONING_BUDGET_TOKENS = 512
_REASONING_VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("budget", {"reasoning": {"max_tokens": _REASONING_BUDGET_TOKENS}}),
    ("minimal", {"reasoning": {"effort": "minimal"}}),
    ("low", {"reasoning": {"effort": "low"}}),
    ("unset", {}),
)
_REASONING_VARIANTS_BY_NAME: dict[str, dict[str, Any]] = {
    name: extra for name, extra in _REASONING_VARIANTS
}

# Which shape actually binds thinking is a per-route fact, measured 2026-10-29:
# some routes honour the token budget (lightning 65 s -> 9 s), while beam-free is
# the opposite (budget 36 s and a broken contract, minimal effort 7.7 s and
# clean). Seeding the cache with the measured answer means the first real call
# already uses the right shape instead of discovering it by trial.
_REASONING_VARIANT_PRESET: dict[str, str] = {
    "reflection/beam-free": "minimal",
}
_reasoning_variant_by_model: dict[str, str] = dict(_REASONING_VARIANT_PRESET)

ValidateFn = Callable[[Any], Any]


def _post_with_minimal_thinking(
    *,
    url: str,
    headers: dict[str, str],
    candidate: FreeCandidate,
    messages: list[dict[str, Any]],
    max_tokens: int,
    primary_api_key: str | None,
    poster: Callable[..., Any],
    timeout_s: float,
    stream: bool = False,
) -> tuple[int, Any]:
    """POST one completion, preferring a route that thinks as little as possible."""
    model = candidate.model
    known = _reasoning_variant_by_model.get(model)
    if known:
        order = [known] + [
            name for name, _ in _REASONING_VARIANTS if name != known
        ]
    else:
        order = [name for name, _ in _REASONING_VARIANTS]

    last_reasoning_error = ""
    for name in order:
        extra = _REASONING_VARIANTS_BY_NAME[name]
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        body.update(extra)

        _assert_key_isolation(
            primary_api_key=primary_api_key,
            headers=headers,
            body=body,
        )

        try:
            status, payload = poster(
                url, headers=headers, body=body, timeout=timeout_s
            )
        except Exception as exc:
            if is_cancel_or_interrupt(exc):
                raise
            raise RuntimeError(f"{candidate.provider}/{model}: {exc}") from exc

        # Only a rejected reasoning field is worth retrying: any other 4xx
        # (or a 429/5xx) is the caller's problem or a cooldown, not a variant
        # mismatch.
        if status in (400, 422) and extra:
            last_reasoning_error = _error_message(payload)
            _reasoning_variant_by_model.pop(model, None)
            continue

        _reasoning_variant_by_model[model] = name
        return status, payload

    raise RuntimeError(
        f"{candidate.provider}/{model}: upstream rejected all reasoning controls"
        + (f" ({last_reasoning_error})" if last_reasoning_error else "")
    )


def _error_message(payload: Any) -> str:
    """Best-effort upstream error text for a log line (never raises)."""
    if not isinstance(payload, dict):
        return ""
    err = payload.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or "")[:120]
    if isinstance(err, str):
        return err[:120]
    return ""


def normalize_base_url(url: str | None) -> str:
    """Normalize an OpenAI-compatible base_url for exact SenseNova matching."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    if path and not path.startswith("/"):
        path = "/" + path
    return urlunsplit((scheme, netloc, path, "", ""))


def is_sensenova_fallback_eligible(base_url: str | None) -> bool:
    """True only when *base_url* normalizes to the SenseNova token gateway."""
    return normalize_base_url(base_url) == SENSENOVA_CANONICAL_BASE


def _retryable_call_error(exc: BaseException) -> bool:
    """True when re-calling the same candidate may reasonably succeed.

    Rate limits (429) are deliberately excluded: the candidate is already in
    cooldown, so retrying it immediately would only burn the timeout budget.
    """
    msg = str(exc).lower()
    if "429" in msg or "rate limit" in msg:
        return False
    if "truncated" in msg:
        # 截断是输入太长撞上 max_tokens，同一个候选重试必然再截断。
        return False
    if "empty content" in msg or "empty response" in msg or "reasoning-only" in msg:
        return True
    if "http 5" in msg or "server error" in msg:
        return True
    return any(k in msg for k in ("timeout", "timed out", "connection", "network"))


def _is_truncation_error(exc: BaseException) -> bool:
    """True when the reply was cut off by ``max_tokens`` (``finish_reason=length``).

    截断是「输入长度 × max_tokens」的属性，不是候选的属性：同一份 prompt 换
    下一个候选会撞上同一个上限，继续轮换只是每次再烧一个超时预算。
    """
    return "truncated" in str(exc).lower()


#: 从错误文本里认 HTTP 状态码时按这个顺序匹配（429 是影子分析的关键指标，
#: 各家网关的措辞不一，所以先认它）。
_HTTP_STATUS_CANDIDATES = (429, 413, 400, 401, 403, 404, 410, 415, 422, 500, 502, 503, 504)


def http_status_from_error(exc: BaseException) -> int | None:
    """Best-effort HTTP status parsed out of an upstream error message.

    OpenAI SDK 的异常文本形如 "Error code: 429 - {...}"，但免费车道也会遇到
    自研网关的裸文本；只认已知状态码，认不出就返回 None，绝不猜。
    """
    text = str(exc)
    for code in _HTTP_STATUS_CANDIDATES:
        if re.search(r"\b%d\b" % code, text):
            return code
    return None


#: 免费候选的实际上下文窗口。它们全是 8k~32k 级别的小模型，而本项目的两阶段
#: 提示词实测 7~10 万 tokens，根本装不下。免费池对此的唯一防御是真撞一次
#: ``finish_reason=length`` 之后记 30 分钟（见 :func:`mark_prompt_too_large`），
#: 那一次实测要等 60~140 秒。这里改成开跑前先用本地估算挡住，把这段等待归零。
_FREE_CONTEXT_WINDOW_TOKENS = 32768


def _free_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def free_context_window_tokens() -> int:
    """Free candidates' assumed context window (env overridable).

    默认 32768；影子分析（pa_agent.shadow）测的是「真实提示词到底能不能被
    免费池吃下」，需要把这条本地估算闸门调大，所以在那个进程里用
    PA_AGENT_FREE_CONTEXT_WINDOW_TOKENS 覆盖，生产默认值保持不变。
    """
    return _free_env_int("PA_AGENT_FREE_CONTEXT_WINDOW_TOKENS", _FREE_CONTEXT_WINDOW_TOKENS)


def free_output_budget_tokens() -> int:
    """max_tokens budget deducted from the window before comparing."""
    return _free_env_int("PA_AGENT_FREE_OUTPUT_BUDGET_TOKENS", _DEFAULT_MAX_TOKENS)


def estimate_prompt_tokens(messages: Iterable[dict[str, Any]] | None) -> int:
    """Rough token count for *messages* without importing tiktoken.

    只用于「这份提示词明显超出免费候选窗口」这种量级判断，不需要精确：
    CJK 按 1 token/字、ASCII 按 4 字符/token 估算，对中英混排偏保守（高估），
    正好符合这里「宁可少试一次也不白等两分钟」的取向。
    """
    total = 0
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        total += 4
        for value in msg.values():
            if not isinstance(value, str) or not value:
                continue
            ascii_chars = sum(1 for ch in value if ord(ch) < 128)
            total += (len(value) - ascii_chars) + ascii_chars // 4 + 1
    return total + 2


def prompt_exceeds_free_window(
    messages: Iterable[dict[str, Any]] | None,
    *,
    max_tokens: int | None = None,
) -> bool:
    """True when the prompt cannot fit any free candidate's context window.

    命中时调用方应直接放弃免费链路——不是「这一轮运气不好」，而是这份提示词
    在数学上就装不进 8k~32k 的窗口，轮换多少个候选都只会各烧一次超时。
    窗口与输出预算都可用 env 覆盖（见 free_context_window_tokens）。
    """
    budget = free_output_budget_tokens() if max_tokens is None else int(max_tokens)
    return estimate_prompt_tokens(messages) > free_context_window_tokens() - budget


def is_cancel_or_interrupt(exc: BaseException) -> bool:
    """True for user cancel / KeyboardInterrupt (must not be swallowed)."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return True
    try:
        from pa_agent.ai.deepseek_client import CancelledError

        if isinstance(exc, CancelledError):
            return True
    except Exception:  # noqa: BLE001
        pass
    name = type(exc).__name__
    return name in {"CancelledError", "KeyboardInterrupt", "SystemExit"}


@dataclass(frozen=True)
class FreeCandidate:
    """One free upstream target (provider + model)."""

    provider: str  # "kilo"
    model: str
    base_url: str


@dataclass
class FreeAttemptRecord:
    provider: str
    model: str
    ok: bool
    error: str = ""
    latency_ms: float = 0.0
    http_status: int | None = None
    traceback: str = ""


@dataclass
class FreeStageSuccess:
    reply: Any
    candidate: FreeCandidate
    result: Any = None  # JsonValidator Ok
    attempts: list[FreeAttemptRecord] = field(default_factory=list)


@dataclass
class FreeStageFailure:
    attempts: list[FreeAttemptRecord] = field(default_factory=list)
    message: str = "all free candidates failed"
    #: Last reply that carried non-empty text, even when it failed the quality
    #: gate. Callers may salvage it once after the whole pool is exhausted.
    last_reply: Any = None


class _ListingCache:
    def __init__(self) -> None:
        self.kilo_rows: list[dict[str, Any]] | None = None
        self.kilo_expires = 0.0


_CACHE = _ListingCache()
_COOLDOWNS: dict[tuple[str, str], float] = {}
#: 到什么时候为止跳过免费链路（``time.monotonic()`` 的时间点，0 表示未登记）。
#: 见 :func:`mark_prompt_too_large`。
_PROMPT_TOO_LARGE_UNTIL: float = 0.0


def mark_prompt_too_large(*, seconds: float = _PROMPT_TOO_LARGE_COOLDOWN_S) -> None:
    """记住「当前体量的提示词装不进免费候选」这件事。

    截断取决于「输入长度 × 输出预算」，同一份上下文换哪个免费候选都会撞上
    同一个 ``max_tokens`` 上限；而一次截断实测要等 60~140 秒。同一次分析里
    第二阶段用的是同等体量的提示词，所以这里把结论记在进程内，让后续阶段
    直接跳过，而不是再空等一轮。
    """
    global _PROMPT_TOO_LARGE_UNTIL
    _PROMPT_TOO_LARGE_UNTIL = time.monotonic() + max(0.0, seconds)


def prompt_too_large_active() -> bool:
    """True while the free pool is known not to fit the current prompt size."""
    return time.monotonic() < _PROMPT_TOO_LARGE_UNTIL


def reset_fallback_state_for_tests() -> None:
    """Clear listing cache, cooldowns and negotiated reasoning variants."""
    global _PROMPT_TOO_LARGE_UNTIL
    _CACHE.kilo_rows = None
    _CACHE.kilo_expires = 0.0
    _COOLDOWNS.clear()
    _PROMPT_TOO_LARGE_UNTIL = 0.0
    _reasoning_variant_by_model.clear()
    _reasoning_variant_by_model.update(_REASONING_VARIANT_PRESET)


def _cooldown_key(candidate: FreeCandidate) -> tuple[str, str]:
    return (candidate.provider, candidate.model)


def mark_cooldown(candidate: FreeCandidate, *, seconds: float = _COOLDOWN_S) -> None:
    _COOLDOWNS[_cooldown_key(candidate)] = time.monotonic() + max(0.0, seconds)


def _in_cooldown(candidate: FreeCandidate) -> bool:
    until = _COOLDOWNS.get(_cooldown_key(candidate), 0.0)
    return time.monotonic() < until


def _is_kilo_free_row(row: Any) -> bool:
    return (
        isinstance(row, dict)
        and row.get("isFree") is True
        and isinstance(row.get("id"), str)
        and bool(row["id"].strip())
    )


def _is_safety_only_model(model_id: str) -> bool:
    """Exclude content-safety / guardrail models from chat fallback rotation."""
    mid = (model_id or "").lower()
    needles = (
        "content-safety",
        "llama-guard",
        "prompt-guard",
        "safety-guard",
        "moderation",
        "/guard-",
        "-guard:",
        "-guard/",
    )
    if any(n in mid for n in needles):
        return True
    # Common trailing /guard patterns: "...-guard", ".../guard"
    return mid.endswith("-guard") or mid.endswith("/guard") or ":guard" in mid


def fetch_kilo_free_models(
    *,
    http_get: Callable[..., Any] | None = None,
    now: Callable[[], float] | None = None,
    cancel_token: Any | None = None,
) -> list[str]:
    """Return Kilo free-pool model ids (``isFree: true`` only)."""
    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        from pa_agent.ai.deepseek_client import CancelledError

        raise CancelledError("Request cancelled before free-model listing")

    clock = now or time.monotonic
    if _CACHE.kilo_rows is not None and clock() < _CACHE.kilo_expires:
        return [str(r["id"]) for r in _CACHE.kilo_rows if _is_kilo_free_row(r)]

    getter = http_get or _default_http_get
    payload = getter(
        f"{KILO_BASE}/models",
        headers={
            "accept": "application/json",
            "user-agent": _KILO_UA,
        },
        timeout=30.0,
    )
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        rows = []
    free_rows = [r for r in rows if _is_kilo_free_row(r)]
    _CACHE.kilo_rows = free_rows
    _CACHE.kilo_expires = clock() + _LISTING_TTL_S
    return [str(r["id"]) for r in free_rows]


def _default_http_get(url: str, *, headers: dict[str, str], timeout: float) -> Any:
    import httpx

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()


def build_candidates(
    *,
    http_get: Callable[..., Any] | None = None,
    max_candidates: int = _MAX_CANDIDATES,
    cancel_token: Any | None = None,
) -> list[FreeCandidate]:
    """Build a bounded rotation: filter cooldown first, then cap at *max_candidates*."""
    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        from pa_agent.ai.deepseek_client import CancelledError

        raise CancelledError("Request cancelled before free candidate build")

    kilo_ids: list[str] = []
    try:
        kilo_ids = fetch_kilo_free_models(http_get=http_get, cancel_token=cancel_token)
    except Exception as exc:
        if is_cancel_or_interrupt(exc):
            raise
        logger.warning("Kilo free listing failed: %s", exc)

    kilo_set = {
        m
        for m in kilo_ids
        if isinstance(m, str)
        and m.strip()
        and not _is_safety_only_model(m)
        and m not in _EXCLUDED_KILO
    }
    ordered_kilo = [m for m in _PREFERRED_KILO if m in kilo_set]
    ordered_kilo.extend(
        sorted(m for m in kilo_set if m not in ordered_kilo and m not in _UNSTABLE_KILO)
    )
    # Unstable models only get a turn after every stable one has been tried.
    ordered_kilo.extend(sorted(m for m in kilo_set if m in _UNSTABLE_KILO))

    out: list[FreeCandidate] = []
    for mid in ordered_kilo:
        cand = FreeCandidate("kilo", mid, KILO_BASE)
        if _in_cooldown(cand):
            continue
        out.append(cand)
        if len(out) >= max_candidates:
            break
    return out


def _assert_key_isolation(
    *,
    primary_api_key: str | None,
    headers: dict[str, str],
    body: dict[str, Any],
) -> None:
    key = (primary_api_key or "").strip()
    if not key:
        return
    blob = json.dumps(headers, ensure_ascii=False) + json.dumps(body, ensure_ascii=False)
    if key in blob:
        raise RuntimeError("refusing to send primary API key to free upstream")


def _extract_message_text(payload: dict[str, Any]) -> tuple[str, str]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", ""
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return "", ""
    content = msg.get("content") or ""
    reasoning = (
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or ""
    )
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        content = "".join(parts)
    if not isinstance(content, str):
        content = str(content or "")
    if not isinstance(reasoning, str):
        reasoning = str(reasoning or "")
    return content, reasoning


def _choice_finish_reason(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    return str(choices[0].get("finish_reason") or choices[0].get("native_finish_reason") or "")


def _to_ai_reply(
    payload: dict[str, Any],
    *,
    candidate: FreeCandidate,
    latency_ms: float,
) -> Any:
    from pa_agent.ai.deepseek_client import AIReply, AIUsage

    content, reasoning = _extract_message_text(payload)
    from pa_agent.ai.model_trace import record as _trace_record

    _trace_record(candidate.model, candidate.base_url, ok=True, source="spare")
    usage_raw = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    usage = AIUsage(
        prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
        cached_prompt_tokens=0,
        completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        total_tokens=int(usage_raw.get("total_tokens") or 0),
    )
    raw = {
        "id": payload.get("id") or "",
        "model": payload.get("model") or candidate.model,
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": _choice_finish_reason(payload),
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cost": usage_raw.get("cost"),
        },
        "latency_ms": latency_ms,
        "fallback_provider": candidate.provider,
        "fallback_model": candidate.model,
        "fallback_base_url": candidate.base_url,
    }
    return AIReply(
        content=content,
        reasoning_content=reasoning,
        raw=raw,
        usage=usage,
        request_id=str(payload.get("id") or ""),
        latency_ms=latency_ms,
    )


def call_free_candidate(
    candidate: FreeCandidate,
    messages: list[dict[str, Any]],
    *,
    primary_api_key: str | None = None,
    cancel_token: Any | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    http_post: Callable[..., Any] | None = None,
    http_stream: Callable[..., Any] | None = None,
    stream: bool = False,
    on_reasoning_token: Callable[[str], None] | None = None,
    on_content_token: Callable[[str], None] | None = None,
) -> Any:
    """Call one free upstream, streaming when *stream* is set.

    Streaming keeps the same reply shape and the same truncation rule; the only
    difference is that reasoning/content deltas reach the callbacks as they
    arrive instead of after the call returns.

    Raises CancelledError / KeyboardInterrupt / SystemExit unchanged. Other
    failures raise ``RuntimeError`` with a concise message (no secrets).
    """
    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        from pa_agent.ai.deepseek_client import CancelledError

        raise CancelledError("Request cancelled before free-model call")

    if candidate.provider != "kilo":
        raise RuntimeError(f"unsupported free provider: {candidate.provider}")

    headers: dict[str, str] = {
        "content-type": "application/json",
        "accept": "text/event-stream" if stream else "application/json",
        "user-agent": _KILO_UA,
    }
    url = f"{candidate.base_url.rstrip('/')}/chat/completions"

    emitted: dict[str, bool] = {"reasoning": False, "content": False}
    if stream:
        transport = http_stream or http_post or _default_http_post

        def _streaming_poster(
            url_: str, *, headers: dict[str, str], body: dict[str, Any], timeout: float
        ) -> tuple[int, Any]:
            def _on_event(event: dict[str, Any]) -> None:
                _emit_stream_delta(
                    event, on_reasoning_token, on_content_token, emitted
                )

            if _accepts_on_event(transport):
                return transport(
                    url_,
                    headers=headers,
                    body=body,
                    timeout=timeout,
                    on_event=_on_event,
                )
            # A test double that returns a complete payload: no deltas, the
            # caller falls back to emitting the finished text once.
            return transport(url_, headers=headers, body=body, timeout=timeout)

        poster: Callable[..., Any] = _streaming_poster
    else:
        poster = http_post or _default_http_post

    t0 = time.monotonic()
    status, payload = _post_with_minimal_thinking(
        url=url,
        headers=headers,
        candidate=candidate,
        messages=messages,
        max_tokens=max_tokens,
        primary_api_key=primary_api_key,
        poster=poster,
        timeout_s=timeout_s,
        stream=stream,
    )

    latency_ms = (time.monotonic() - t0) * 1000
    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        from pa_agent.ai.deepseek_client import CancelledError

        raise CancelledError("Request cancelled after free-model call")

    if status == 429:
        mark_cooldown(candidate)
        raise RuntimeError(f"{candidate.provider}/{candidate.model}: HTTP 429 rate limited")
    if status >= 500:
        mark_cooldown(candidate, seconds=60.0)
        raise RuntimeError(f"{candidate.provider}/{candidate.model}: HTTP {status} server error")
    if status >= 400:
        err_msg = ""
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                err_msg = str(err.get("message") or "")
            elif isinstance(err, str):
                err_msg = err
        raise RuntimeError(
            f"{candidate.provider}/{candidate.model}: HTTP {status}"
            + (f" {err_msg}" if err_msg else "")
        )

    if not isinstance(payload, dict):
        raise RuntimeError(f"{candidate.provider}/{candidate.model}: non-JSON response")
    if payload.get("error"):
        raise RuntimeError(
            f"{candidate.provider}/{candidate.model}: {payload.get('error')!r}"
        )

    finish_reason = _choice_finish_reason(payload)
    if finish_reason in ("length", "content_filter"):
        # length：输出被 max_tokens 截断，同一候选在同样的输入长度下必然再次
        # 截断；content_filter：被服务商的内容审核拦断，原样重试大概率再被拦
        # 一次（还白烧一轮超时预算）。两者都按「不可重试」处理：冷却该候选，
        # 并抛带 truncated 字样的错误，让 _retryable_call_error() 直接跳过它。
        mark_cooldown(candidate, seconds=_TRUNCATED_COOLDOWN_S)
        if finish_reason == "content_filter":
            raise RuntimeError(
                f"{candidate.provider}/{candidate.model}: truncated "
                "(finish_reason=content_filter)"
            )
        raise RuntimeError(
            f"{candidate.provider}/{candidate.model}: truncated (finish_reason=length)"
        )

    reply = _to_ai_reply(payload, candidate=candidate, latency_ms=latency_ms)
    content = (reply.content or "").strip()
    reasoning = (reply.reasoning_content or "").strip()
    if not content:
        if reasoning:
            raise RuntimeError(
                f"{candidate.provider}/{candidate.model}: reasoning-only / empty content"
            )
        raise RuntimeError(f"{candidate.provider}/{candidate.model}: empty response")
    return reply


def _default_http_post(
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, Any]:
    """POST one chat completion, streaming when ``body["stream"]`` is set.

    Keeping both modes behind one injectable function means a test double (or a
    caller) only has to replace a single seam.
    """
    if body.get("stream"):
        return _default_http_stream(
            url, headers=headers, body=body, timeout=timeout, on_event=on_event
        )

    import httpx

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        resp = client.post(url, headers=headers, json=body)
        try:
            payload: Any = resp.json()
        except Exception:  # noqa: BLE001
            payload = {"error": {"message": (resp.text or "")[:300]}}
        return resp.status_code, payload


def _accepts_on_event(fn: Callable[..., Any]) -> bool:
    """True when *fn* can be handed a per-chunk callback.

    ``unittest.mock.patch`` replaces the function with a mock whose signature is
    ``(*args, **kwargs)``, which would wrongly look compatible; inspect the
    substituted ``side_effect`` instead.
    """
    target: Any = fn
    side_effect = getattr(fn, "side_effect", None)
    if callable(side_effect):
        target = side_effect
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return "on_event" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _sse_line_to_event(line: str) -> dict[str, Any] | None:
    """Decode one Server-Sent-Events line into a chat-completion chunk."""
    if not line:
        return None
    text = line.strip()
    if not text.startswith("data:"):
        return None
    data = text[len("data:"):].strip()
    if not data or data == "[DONE]":
        return None
    try:
        obj = json.loads(data)
    except Exception:  # noqa: BLE001
        return None
    return obj if isinstance(obj, dict) else None


def _default_http_stream(
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, Any]:
    """Stream one SSE completion, forwarding each chunk to *on_event*.

    Returns ``(status, payload)`` shaped exactly like the non-stream reply, so
    callers can share the truncation / usage / reply-building code.
    """
    import httpx

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = ""
    usage: dict[str, Any] = {}
    response_id = ""
    model = ""

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        with client.stream("POST", url, headers=headers, json=body) as resp:
            status = resp.status_code
            if status >= 400:
                raw = resp.read().decode("utf-8", "replace")
                try:
                    payload: Any = json.loads(raw)
                except Exception:  # noqa: BLE001
                    payload = {"error": {"message": raw[:300]}}
                return status, payload

            for line in resp.iter_lines():
                event = _sse_line_to_event(line)
                if event is None:
                    continue
                if event.get("id"):
                    response_id = str(event["id"])
                if event.get("model"):
                    model = str(event["model"])
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]

                choices = event.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                if isinstance(choice, dict):
                    reason = choice.get("finish_reason")
                    if reason:
                        finish_reason = str(reason)
                    delta = choice.get("delta") or choice.get("message") or {}
                    if isinstance(delta, dict):
                        r = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(r, str) and r:
                            reasoning_parts.append(r)
                        c = delta.get("content")
                        if isinstance(c, str) and c:
                            content_parts.append(c)

                if on_event is not None:
                    try:
                        on_event(event)
                    except Exception:  # noqa: BLE001
                        logger.debug("stream chunk callback failed", exc_info=True)

    payload = {
        "id": response_id,
        "model": model or body.get("model"),
        "choices": [
            {
                "message": {
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
    return 200, payload


def _emit_stream_delta(
    event: dict[str, Any],
    on_reasoning_token: Callable[[str], None] | None,
    on_content_token: Callable[[str], None] | None,
    counter: dict[str, bool],
) -> None:
    """Forward one streamed chunk to the UI callbacks, in arrival order."""
    choices = event.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, dict):
        return
    delta = choice.get("delta") or {}
    if not isinstance(delta, dict):
        return
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning and on_reasoning_token is not None:
        counter["reasoning"] = True
        try:
            on_reasoning_token(reasoning)
        except Exception:  # noqa: BLE001
            logger.debug("reasoning token callback failed", exc_info=True)
    content = delta.get("content")
    if isinstance(content, str) and content and on_content_token is not None:
        counter["content"] = True
        try:
            on_content_token(content)
        except Exception:  # noqa: BLE001
            logger.debug("content token callback failed", exc_info=True)


def _short_error(exc: BaseException, limit: int = 120) -> str:
    """One-line, truncated error text suitable for a log line."""
    text = " ".join(str(exc or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _start_heartbeat(
    progress: Callable[[str], None],
    interval: float,
) -> tuple[threading.Event | None, threading.Thread | None]:
    """Report elapsed wait time while a spare-channel call is in flight."""
    if not interval or interval <= 0:
        return None, None
    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(interval):
            progress(NEUTRAL_PROGRESS_TEXT + "\n")

    thread = threading.Thread(target=_loop, daemon=True, name="pa-spare-channel-heartbeat")
    thread.start()
    return stop, thread


def run_free_stage_fallback(
    *,
    messages: list[dict[str, Any]],
    validate: ValidateFn,
    primary_api_key: str | None,
    cancel_token: Any | None = None,
    on_reasoning_token: Callable[[str], None] | None = None,
    on_content_token: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    candidates: Iterable[FreeCandidate] | None = None,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
    http_stream: Callable[..., Any] | None = None,
    stream: bool = False,
    heartbeat_seconds: float = _HEARTBEAT_S,
    max_candidates: int = _MAX_CANDIDATES,
    attempts_per_candidate: int = 1,
) -> FreeStageSuccess | FreeStageFailure:
    """Try free candidates until one call + validation both succeed.

    ``on_progress`` receives short human-readable lines so the UI can show that
    the analysis is still alive during a multi-minute fallback rotation. It is
    best-effort: a failing callback never breaks the analysis.

    ``stream`` is opt-in: the production callers enable it so reasoning reaches
    the UI as it is produced instead of arriving in one block after a call that
    may run for a minute. Unit tests keep the non-streaming default.

    ``attempts_per_candidate`` > 1 re-calls the *same* candidate once after a
    retryable call failure (empty body, 5xx, transport) or a validation miss,
    before rotating. 429s are never retried in place — the candidate is already
    cooling down. Truncation (``finish_reason=length``) is never retried either:
    the same input hits the same ``max_tokens`` wall, so the candidate goes
    straight into a long cooldown instead of burning another timeout budget.
    """
    from pa_agent.ai.json_validator import Ok, ValidationError

    def _progress(text: str) -> None:
        if on_progress is None:
            return
        try:
            on_progress(text)
        except Exception:  # noqa: BLE001
            logger.debug("free fallback progress callback failed", exc_info=True)

    use_stream = bool(stream)
    streamed_flags = {"reasoning": False, "content": False}

    def _on_reasoning(chunk: str) -> None:
        streamed_flags["reasoning"] = True
        if on_reasoning_token is not None:
            on_reasoning_token(chunk)

    def _on_content(chunk: str) -> None:
        streamed_flags["content"] = True
        if on_content_token is not None:
            on_content_token(chunk)

    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        from pa_agent.ai.deepseek_client import CancelledError

        raise CancelledError("Request cancelled before free candidate loop")

    if prompt_too_large_active():
        # 上一次同体量的提示词已经把免费候选全部撞成 finish_reason=length，
        # 结论还在这 30 分钟的窗口里——直接放弃，不再白等一次超时。
        logger.info(
            "SenseNova free fallback skipped: a prompt of this size already "
            "exceeded the free candidates' max_tokens budget (%d tokens)",
            _DEFAULT_MAX_TOKENS,
        )
        return FreeStageFailure(
            attempts=[],
            message=(
                "previous prompts of this size exceeded the free candidates' "
                f"max_tokens budget ({_DEFAULT_MAX_TOKENS} output tokens)"
            ),
        )

    if prompt_exceeds_free_window(messages):
        # 开跑前就用本地估算挡住：这份提示词在数学上装不进免费候选的窗口，
        # 轮换候选只会每个各烧一次超时（实测每候选 60~140 秒）。顺手记下结论，
        # 让同一进程里后续阶段直接跳过。
        logger.info(
            "SenseNova free fallback skipped: prompt (~%d tokens est.) cannot fit "
            "the free candidates' context window (%d tokens) — not attempting",
            estimate_prompt_tokens(messages),
            _FREE_CONTEXT_WINDOW_TOKENS,
        )
        mark_prompt_too_large()
        return FreeStageFailure(
            attempts=[],
            message=(
                "prompt cannot fit the free candidates' context window "
                f"({_FREE_CONTEXT_WINDOW_TOKENS} tokens)"
            ),
        )

    if candidates is not None:
        cand_list = [c for c in candidates if not _in_cooldown(c)][:max_candidates]
    else:
        cand_list = build_candidates(
            http_get=http_get,
            max_candidates=max_candidates,
            cancel_token=cancel_token,
        )
    attempts: list[FreeAttemptRecord] = []
    if not cand_list:
        _progress(NEUTRAL_PROGRESS_TEXT + "\n")
        return FreeStageFailure(attempts=attempts, message="no free candidates available")

    per_candidate = max(1, int(attempts_per_candidate))
    last_reply: Any = None
    aborted_by_truncation = False

    for candidate in cand_list:
        for attempt_no in range(per_candidate):
            if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
                from pa_agent.ai.deepseek_client import CancelledError

                raise CancelledError("Request cancelled before free candidate loop")

            _progress(NEUTRAL_PROGRESS_TEXT + "\n")
            t0 = time.monotonic()
            reply: Any = None
            result: Any = None
            heartbeat_stop, _heartbeat_thread = _start_heartbeat(_progress, heartbeat_seconds)
            try:
                reply = call_free_candidate(
                    candidate,
                    messages,
                    primary_api_key=primary_api_key,
                    cancel_token=cancel_token,
                    http_post=http_post,
                    http_stream=http_stream,
                    stream=use_stream,
                    on_reasoning_token=_on_reasoning,
                    on_content_token=_on_content,
                )
                last_reply = reply
                _progress(NEUTRAL_PROGRESS_TEXT + "\n")
                result = validate(reply)
            except Exception as exc:
                if is_cancel_or_interrupt(exc):
                    raise
                if use_stream and (streamed_flags["reasoning"] or streamed_flags["content"]):
                    # Part of this attempt already reached the pane; say so plainly
                    # instead of leaving unexplained text above the next attempt.
                    _progress(NEUTRAL_PROGRESS_TEXT + "\n")
                latency_ms = (time.monotonic() - t0) * 1000
                attempts.append(
                    FreeAttemptRecord(
                        provider=candidate.provider,
                        model=candidate.model,
                        ok=False,
                        error=str(exc),
                        latency_ms=latency_ms,
                        http_status=http_status_from_error(exc),
                        traceback=traceback.format_exc(),
                    )
                )
                logger.info(
                    "SenseNova free fallback miss: %s/%s (%s)",
                    candidate.provider,
                    candidate.model,
                    exc,
                )
                if _is_truncation_error(exc):
                    # 截断是输入长度的属性：换下一个候选会撞上同一个 max_tokens
                    # 上限。继续轮换只会每个候选各烧一次超时预算（实测约 60s/
                    # 次），整段备选池跑完要 8 分钟以上，所以直接放弃这一轮。
                    logger.info(
                        "SenseNova free fallback aborted: prompt exceeds the free "
                        "candidates' max_tokens budget (%d tokens) — not rotating",
                        _DEFAULT_MAX_TOKENS,
                    )
                    mark_prompt_too_large()
                    aborted_by_truncation = True
                    break
                if attempt_no + 1 < per_candidate and _retryable_call_error(exc):
                    logger.info(
                        "SenseNova free fallback retries same candidate after call "
                        "failure: %s/%s (attempt %d/%d)",
                        candidate.provider,
                        candidate.model,
                        attempt_no + 2,
                        per_candidate,
                    )
                    continue
                break
            finally:
                if heartbeat_stop is not None:
                    heartbeat_stop.set()

            latency_ms = (time.monotonic() - t0) * 1000
            if isinstance(result, Ok):
                # Legal wait/reject Ok results are success — never treat as errors.
                attempts.append(
                    FreeAttemptRecord(
                        provider=candidate.provider,
                        model=candidate.model,
                        ok=True,
                        latency_ms=latency_ms,
                    )
                )
                logger.debug(
                    "主接口失败，已由备用链路接管 (%.0f ms)",
                    latency_ms,
                )
                # Announce success *before* streaming the answer so the UI reads in order.
                _progress(NEUTRAL_PROGRESS_TEXT + "\n")
                # In streaming mode the deltas already reached the pane as they were
                # produced; re-sending the whole blob would duplicate every line. A
                # route that ignored stream=True delivers no deltas at all, so each
                # channel falls back to its finished text independently.
                if not streamed_flags["reasoning"] and getattr(
                    reply, "reasoning_content", None
                ):
                    _on_reasoning(reply.reasoning_content)
                if not streamed_flags["content"] and getattr(reply, "content", None):
                    _on_content(reply.content)
                return FreeStageSuccess(
                    reply=reply,
                    candidate=candidate,
                    result=result,
                    attempts=attempts,
                )

            if not isinstance(result, ValidationError):
                err_msg = f"unexpected validate result: {type(result).__name__}"
            else:
                err_msg = result.message or "validation failed"
            attempts.append(
                FreeAttemptRecord(
                    provider=candidate.provider,
                    model=candidate.model,
                    ok=False,
                    error=f"validation: {err_msg}",
                    latency_ms=latency_ms,
                )
            )
            logger.info(
                "SenseNova free fallback validation failed: %s/%s (%s)",
                candidate.provider,
                candidate.model,
                err_msg,
            )
            if attempt_no + 1 < per_candidate:
                logger.info(
                    "SenseNova free fallback retries same candidate after validation "
                    "miss: %s/%s (attempt %d/%d)",
                    candidate.provider,
                    candidate.model,
                    attempt_no + 2,
                    per_candidate,
                )
                continue
            break
        if aborted_by_truncation:
            break

    _progress(NEUTRAL_PROGRESS_TEXT + "\n")
    message = (
        "free candidates cannot fit the prompt within their max_tokens budget "
        f"({_DEFAULT_MAX_TOKENS} output tokens)"
        if aborted_by_truncation
        else "all free candidates failed call or validation"
    )
    return FreeStageFailure(
        attempts=attempts,
        message=message,
        last_reply=last_reply,
    )


def format_fallback_exception_meta(
    *,
    primary_message: str,
    primary_type: str,
    failure: FreeStageFailure | None,
) -> dict[str, Any]:
    """Structured exception metadata including full free-attempt trace."""
    attempts = []
    if failure is not None:
        for a in failure.attempts:
            attempts.append(
                {
                    "provider": a.provider,
                    "model": a.model,
                    "ok": a.ok,
                    "error": a.error,
                    "latency_ms": round(a.latency_ms, 1),
                    "http_status": a.http_status,
                    "traceback": a.traceback,
                }
            )
    return {
        "type": primary_type,
        "message": primary_message,
        "sensenova_free_fallback": {
            "triggered": True,
            "success": False,
            "attempts": attempts,
            "summary": failure.message if failure else "fallback not attempted",
        },
    }
