"""kilo 免费池影子分析（只观测，不交易）。"""
from pa_agent.shadow.config import ShadowConfig, shadow_config, shadow_settings
from pa_agent.shadow.report import format_report, load_rounds, summarize
from pa_agent.shadow.runner import extract_metrics, run_one_round, run_rounds

__all__ = [
    "ShadowConfig",
    "extract_metrics",
    "format_report",
    "load_rounds",
    "run_one_round",
    "run_rounds",
    "shadow_config",
    "shadow_settings",
    "summarize",
]
