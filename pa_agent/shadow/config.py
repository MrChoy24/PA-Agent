"""影子分析（shadow）的运行参数与影子专用 AI 设置。

影子分析只做一件事：让真实的两阶段提示词走一遍免费的公开模型池（kilo），
把能不能用、贵不贵、稳不稳四个数记下来，供是否切换主模型的决策使用。
它不构造 AutoTrader，不碰 records/pending，不产生任何交易。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pa_agent.config.paths import LOGS_DIR
from pa_agent.config.settings import Settings, load_settings

#: 影子车道必须命中「主通道失败后走免费池」这条分支，因此把 base_url 指成
#: SenseNova 的规范地址（is_sensenova_fallback_eligible 只认这一个值）。
#: 这个地址下主调用会用一把假 Key 快速失败（_sensenova_fast_fail 让 SDK 不重试），
#: 失败后立刻进免费车道，所以真正的调用全部发生在免费池上。
SHADOW_BASE_URL = "https://token.sensenova.cn/v1"

#: 影子专用假 Key：只为满足客户端构造，不会发往任何真实厂商。
DUMMY_API_KEY = "shadow-lane-placeholder"

DEFAULT_ROUNDS = 1
MAX_ROUNDS = 4
DEFAULT_TIMEOUT_S = 900.0


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    value = value.strip() if isinstance(value, str) else ""
    return value or default


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.environ.get(name)
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


@dataclass(frozen=True)
class ShadowConfig:
    """一轮影子分析需要的全部参数。"""

    rounds: int = DEFAULT_ROUNDS
    gap_s: float = 0.0
    timeout_s: float = DEFAULT_TIMEOUT_S
    symbol: str = "ETHUSDT"
    timeframe: str = "30m"
    bars: int = 100
    data_source: str = "okx"
    base_url: str = SHADOW_BASE_URL
    out_dir: Path = LOGS_DIR / "shadow"
    keep_records: bool = False

    @property
    def rounds_path(self) -> Path:
        return self.out_dir / "rounds.jsonl"


def shadow_config(settings: Settings | None = None) -> ShadowConfig:
    """Read the shadow knobs from env, falling back to the live settings."""
    if settings is None:
        from pa_agent.config.paths import SETTINGS_JSON_PATH

        settings = load_settings(SETTINGS_JSON_PATH)
    # 影子要测「真实提示词能不能被免费池吃下」，不能被生产用的 32k 本地估算闸门
    # 提前判死（那会让 calls 永远是 0）。只在本进程放大，生产默认值不变。
    os.environ.setdefault("PA_AGENT_FREE_CONTEXT_WINDOW_TOKENS", "2000000")
    os.environ.setdefault("PA_AGENT_FREE_OUTPUT_BUDGET_TOKENS", "64000")
    general = settings.general
    return ShadowConfig(
        rounds=_env_int("PA_AGENT_SHADOW_ROUNDS", DEFAULT_ROUNDS, minimum=1, maximum=MAX_ROUNDS),
        gap_s=_env_float("PA_AGENT_SHADOW_GAP_S", 0.0, minimum=0.0),
        timeout_s=_env_float("PA_AGENT_SHADOW_TIMEOUT_S", DEFAULT_TIMEOUT_S, minimum=30.0),
        symbol=_env_str("PA_AGENT_SHADOW_SYMBOL", str(general.last_symbol or "ETHUSDT")),
        timeframe=_env_str("PA_AGENT_SHADOW_TIMEFRAME", str(general.last_timeframe or "30m")),
        bars=_env_int(
            "PA_AGENT_SHADOW_BARS",
            int(general.analysis_bar_count or 100),
            minimum=30,
            maximum=1000,
        ),
        data_source=_env_str(
            "PA_AGENT_SHADOW_DATA_SOURCE", str(getattr(general, "last_data_source", "okx") or "okx")
        ),
        base_url=_env_str("PA_AGENT_SHADOW_BASE_URL", SHADOW_BASE_URL),
        out_dir=Path(_env_str("PA_AGENT_SHADOW_DIR", str(LOGS_DIR / "shadow"))),
        keep_records=_env_str("PA_AGENT_SHADOW_KEEP_RECORDS", "0") in {"1", "true", "yes"},
    )


def shadow_settings(settings: Settings, cfg: ShadowConfig) -> Settings:
    """Copy the live settings and swap in the shadow provider.

    关键点：必须同时清空 fallbacks 与 GLM 备用，否则主调用失败后会先走
    ideastead / NVIDIA 这类付费备用链，影子就不再是一轮纯免费池的观测。
    其余字段（validation / prompt / general）保持原样，保证校验强度与生产一致。
    """
    provider = settings.provider.model_copy(deep=True)
    provider.model = "shadow/free-pool"
    provider.base_url = cfg.base_url
    provider.api_key = DUMMY_API_KEY
    provider.api_key_encrypted = ""
    provider.fallbacks = []
    provider.shadow_lane = True
    provider.backup_glm_api_key = ""
    provider.backup_glm_enabled = False
    return settings.model_copy(update={"provider": provider})


__all__ = [
    "DEFAULT_ROUNDS",
    "DUMMY_API_KEY",
    "MAX_ROUNDS",
    "SHADOW_BASE_URL",
    "ShadowConfig",
    "shadow_config",
    "shadow_settings",
]
