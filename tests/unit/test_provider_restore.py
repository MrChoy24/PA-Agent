"""每轮分析开头「拨回主通道」的回归（D3）。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from pa_agent.ai import fallback_health
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator

MAIN = ("https://main.example/v1", "main-model")
BACKUP = ("https://backup.example/v1", "backup-model")


@pytest.fixture(autouse=True)
def _clean_health():
    fallback_health.reset()
    yield
    fallback_health.reset()


def _provider(model: str, base_url: str) -> AIProviderSettings:
    return AIProviderSettings(model=model, base_url=base_url, api_key="k")


def _orchestrator() -> tuple[TwoStageOrchestrator, Settings]:
    settings = Settings()
    settings.provider = _provider(MAIN[1], MAIN[0])
    o = TwoStageOrchestrator(
        client=MagicMock(),
        assembler=MagicMock(),
        router=lambda _: [],
        validator=MagicMock(),
        pending_writer=MagicMock(),
        exp_reader=MagicMock(),
        settings=settings,
    )
    return o, settings


def test_restore_back_to_primary_when_healthy():
    o, settings = _orchestrator()
    backup = _provider(BACKUP[1], BACKUP[0])
    # 上一轮降级后的残留状态
    o._active_provider = backup
    o._last_provider = backup
    o._on_fallback_provider = True

    o._restore_provider_for_new_run()

    o._client.update_provider.assert_called_once_with(settings.provider)
    assert o._active_provider is None
    assert o._last_provider is settings.provider
    assert o._on_fallback_provider is False


def test_restore_keeps_last_backup_while_primary_cools_down():
    o, settings = _orchestrator()
    backup = _provider(BACKUP[1], BACKUP[0])
    fallback_health.mark_failed(settings.provider, cooldown_s=600.0)
    o._last_provider = backup

    o._restore_provider_for_new_run()

    o._client.update_provider.assert_called_once_with(backup)
    assert o._active_provider is backup
    assert o._on_fallback_provider is True  # 跨网关，校验按备用口径放宽


def test_restore_falls_back_to_primary_when_everything_cools():
    o, settings = _orchestrator()
    backup = _provider(BACKUP[1], BACKUP[0])
    fallback_health.mark_failed(settings.provider, cooldown_s=600.0)
    fallback_health.mark_failed(backup, cooldown_s=600.0)
    o._last_provider = backup

    o._restore_provider_for_new_run()

    # 全都在冷却期也必须拨回主通道：不能无限期停在备用上。
    o._client.update_provider.assert_called_once_with(settings.provider)
    assert o._active_provider is None
    assert o._on_fallback_provider is False


def test_restore_tolerates_update_failure():
    o, _settings = _orchestrator()
    o._client.update_provider.side_effect = RuntimeError("boom")
    o._last_provider = "stale"

    o._restore_provider_for_new_run()  # 不抛异常

    assert o._last_provider == "stale"
