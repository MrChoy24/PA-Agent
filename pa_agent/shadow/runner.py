"""跑一轮影子分析并落一条指标记录。

调用链与守护进程完全一致（TwoStageOrchestrator + PromptAssembler + JsonValidator），
唯一差别是 provider 指向免费的公开模型池，且不构造 AutoTrader —— 影子轮次
永远不下单。每轮结束把指标追加到 logs/shadow/rounds.jsonl。
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pa_agent.config.paths import EXPERIENCE_DIR, PROMPT_DIR, SETTINGS_JSON_PATH
from pa_agent.config.settings import Settings, load_settings
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, build_analysis_frame
from pa_agent.shadow.config import ShadowConfig, shadow_config, shadow_settings
from pa_agent.util.filelock import append_line
from pa_agent.util.threading import CancelToken

logger = logging.getLogger(__name__)

#: 429 在错误文本里的几种写法（各家网关措辞不同，宁可多认几条）。
_RATE_LIMIT_HINTS = (
    "429",
    "rate limit",
    "ratelimit",
    "too many requests",
    "freeusage",
    "free usage limit",
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _ensure_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("影子目录不可创建 %s: %s", path, exc)
    return path


def _raw_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _attempts(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = raw.get("fallback_attempts")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


@contextmanager
def _capture_free_pool_calls() -> Iterator[list[dict[str, Any]]]:
    """Record every free-pool candidate call made during one round.

    The stage payloads normally carry fallback_attempts, but the spare-channel
    success path returns before that meta reaches record.stage1_response — a
    round can show calls=0 even though both stages really did call the pool
    (2026-12-05 21:48: 116 s + 80 s of stage time, zero attempts). The recorder is
    process-local, restores the module attribute on exit, and never changes what
    the pool does.
    """
    from pa_agent.ai import sensenova_fallback

    original = getattr(sensenova_fallback, "run_free_stage_fallback", None)
    rows: list[dict[str, Any]] = []
    if not callable(original):
        yield rows
        return

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        outcome = original(*args, **kwargs)
        try:
            for attempt in getattr(outcome, "attempts", None) or []:
                rows.append(
                    {
                        "provider": getattr(attempt, "provider", ""),
                        "model": getattr(attempt, "model", ""),
                        "ok": getattr(attempt, "ok", None),
                        "error": getattr(attempt, "error", ""),
                        "latency_ms": round(
                            float(getattr(attempt, "latency_ms", 0.0) or 0.0), 1
                        ),
                        "http_status": getattr(attempt, "http_status", None),
                    }
                )
        except Exception as exc:  # noqa: BLE001 - 指标采集失败不能影响本轮
            logger.debug("影子免费池调用记录失败（忽略）：%s", exc)
        return outcome

    sensenova_fallback.run_free_stage_fallback = _wrapped
    try:
        yield rows
    finally:
        sensenova_fallback.run_free_stage_fallback = original


def _status_of(attempt: dict[str, Any]) -> int | None:
    try:
        return int(attempt.get("http_status"))
    except (TypeError, ValueError):
        return None


def _is_rate_limited(attempt: dict[str, Any]) -> bool:
    if _status_of(attempt) == 429:
        return True
    text = str(attempt.get("error") or "").lower()
    return any(hint in text for hint in _RATE_LIMIT_HINTS)


def _latency_ms(raw: dict[str, Any]) -> float:
    try:
        return float(raw.get("latency_ms") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def strict_check(
    validator: Any,
    stage: str,
    raw: Any,
    frame: Any,
    *,
    stage1_json: Any = None,
    stance: Any = None,
) -> tuple[bool | None, str]:
    """Re-run the production validator in strict mode on the model text.

    Returns (passed, detail). None means there was no model text to check
    (the stage never produced a reply), which must not be counted as a pass.
    """
    from pa_agent.ai.json_validator import Ok, coalesce_model_json_text

    if not isinstance(raw, dict):
        return None, "no response"
    text = coalesce_model_json_text(
        str(raw.get("content") or ""),
        str(raw.get("reasoning_content") or ""),
    )
    if not text.strip():
        return False, "empty model text"
    try:
        result = validator.validate(
            stage,
            text,
            kline_frame=frame,
            stage1_json=stage1_json,
            decision_stance=stance,
        )
    except Exception as exc:  # noqa: BLE001 - 影子不能因为校验异常丢掉这一轮
        return False, f"{type(exc).__name__}: {exc}"
    if isinstance(result, Ok):
        return True, ""
    message = getattr(result, "message", None) or str(result)
    return False, str(message)[:400]


def extract_metrics(
    record: Any,
    *,
    validator: Any,
    frame: Any,
    cfg: ShadowConfig,
    round_ms: float,
    observed: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Turn an AnalysisRecord into one JSONL row."""
    stage1_value = getattr(record, "stage1_response", None)
    stage2_value = getattr(record, "stage2_response", None)
    stage1_raw = _raw_dict(stage1_value)
    stage2_raw = _raw_dict(stage2_value)
    attempts = _attempts(stage1_raw) + _attempts(stage2_raw)
    if observed:
        # 进程内记录覆盖 stage payload：备用通道成功时 meta 会丢，
        # 且校验重试的多次调用只保留最后一次 attempts。
        attempts = [row for row in observed if isinstance(row, dict)]

    meta = getattr(record, "meta", None)
    stance = getattr(meta, "decision_stance", None) if meta is not None else None
    stage1_json = getattr(record, "stage1_diagnosis", None)

    stage1_strict, stage1_detail = strict_check(
        validator, "stage1", stage1_value, frame, stage1_json=None
    )
    stage2_strict, stage2_detail = strict_check(
        validator,
        "stage2",
        stage2_value,
        frame,
        stage1_json=stage1_json,
        stance=stance,
    )

    decision = _raw_dict(getattr(record, "stage2_decision", None))
    order = _raw_dict(decision.get("decision"))
    exception = getattr(record, "exception", None)
    error = ""
    if isinstance(exception, dict):
        error = str(exception.get("message") or exception.get("category") or exception)[:400]
    elif exception:
        error = str(exception)[:400]

    models = sorted({str(a.get("model") or "") for a in attempts if a.get("model")})
    providers = sorted({str(a.get("provider") or "") for a in attempts if a.get("provider")})

    return {
        "ts": _now_iso(),
        "symbol": cfg.symbol,
        "timeframe": cfg.timeframe,
        "bars": cfg.bars,
        "ok": not error and bool(decision),
        "stage1_strict": stage1_strict,
        "stage2_strict": stage2_strict,
        "strict_detail": stage2_detail or stage1_detail,
        "calls": len(attempts),
        "http_429": sum(1 for a in attempts if _is_rate_limited(a)),
        "models": models,
        "providers": providers,
        "stage1_ms": round(_latency_ms(stage1_raw), 1),
        "stage2_ms": round(_latency_ms(stage2_raw), 1),
        "round_ms": round(round_ms, 1),
        "order_type": str(order.get("order_type") or decision.get("order_type") or ""),
        "trade_confidence": order.get("trade_confidence", decision.get("trade_confidence")),
        "error": error,
    }


def _build_stack(shadow_settings_value: Settings, pending_dir: Path) -> dict[str, Any]:
    """Assemble the same objects the daemon builds, minus the trading side."""
    from pa_agent.ai.client_factory import create_ai_client
    from pa_agent.ai.json_validator import JsonValidator
    from pa_agent.ai.prompt_assembler import PromptAssembler
    from pa_agent.ai.router import route_strategy_files
    from pa_agent.daemon.event_bus import LoggingEventBus
    from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
    from pa_agent.records.experience_reader import ExperienceReader
    from pa_agent.records.pending_writer import PendingWriter

    provider = shadow_settings_value.provider
    client = create_ai_client(provider, logger_=logger)
    exp_reader = ExperienceReader(experience_dir=EXPERIENCE_DIR, logger=logger)
    assembler = PromptAssembler(
        prompt_dir=PROMPT_DIR,
        experience_reader=exp_reader,
        prompt_settings=shadow_settings_value.prompt,
    )
    validator = JsonValidator(shadow_settings_value.validation)
    pending_writer = PendingWriter(
        pending_dir=pending_dir,
        event_bus=LoggingEventBus(),
        logger=logger,
        api_key=provider.api_key,
    )
    orchestrator = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        validator=validator,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=shadow_settings_value,
        config_writable=False,
    )
    return {"orchestrator": orchestrator, "validator": validator, "client": client}


@contextmanager
def _open_frame(cfg: ShadowConfig) -> Iterator[Any]:
    from pa_agent.data.factory import create_data_source

    source = create_data_source(cfg.data_source)
    try:
        source.connect()
        source.subscribe(cfg.symbol, cfg.timeframe)
        needed = cfg.bars + INDICATOR_WARMUP_BARS + 5
        bars = source.latest_snapshot(needed)
        yield build_analysis_frame(bars, cfg.bars, cfg.symbol, cfg.timeframe)
    finally:
        try:
            source.disconnect()
        except Exception as exc:  # noqa: BLE001 - 断开失败不影响已取得的指标
            logger.debug("影子数据源断开失败（忽略）：%s", exc)


def run_one_round(cfg: ShadowConfig | None = None, settings: Settings | None = None) -> dict[str, Any]:
    """Run one shadow round, append its row, and return that row."""
    if settings is None:
        settings = load_settings(SETTINGS_JSON_PATH)
    if cfg is None:
        cfg = shadow_config(settings)

    _ensure_dir(cfg.out_dir)
    tmp_root = Path(
        tempfile.mkdtemp(prefix="pending-", dir=str(_ensure_dir(cfg.out_dir / "tmp")))
    )
    stack = _build_stack(shadow_settings(settings, cfg), tmp_root)

    token = CancelToken()
    timer = threading.Timer(cfg.timeout_s, token.set)
    timer.daemon = True
    started = time.monotonic()
    record: Any = None
    frame: Any = None
    error = ""
    observed: list[dict[str, Any]] = []

    try:
        with _capture_free_pool_calls() as captured:
            observed = captured
            with _open_frame(cfg) as opened:
                frame = opened
                if frame is None:
                    raise RuntimeError("行情不足：无法构造 K 线帧")
                timer.start()
                record = stack["orchestrator"].submit(
                    frame, token, lambda _event: None
                )
    except Exception as exc:  # noqa: BLE001 - 单轮失败要落盘，不能吞掉整次调用
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("影子轮次失败：%s", error)
    finally:
        timer.cancel()
        round_ms = (time.monotonic() - started) * 1000.0
        if record is None:
            metrics: dict[str, Any] = {
                "ts": _now_iso(),
                "symbol": cfg.symbol,
                "timeframe": cfg.timeframe,
                "bars": cfg.bars,
                "ok": False,
                "stage1_strict": None,
                "stage2_strict": None,
                "strict_detail": "",
                "calls": len(observed),
                "http_429": sum(1 for row in observed if _is_rate_limited(row)),
                "models": sorted(
                    {str(row.get("model") or "") for row in observed if row.get("model")}
                ),
                "providers": sorted(
                    {str(row.get("provider") or "") for row in observed if row.get("provider")}
                ),
                "stage1_ms": 0.0,
                "stage2_ms": 0.0,
                "round_ms": round(round_ms, 1),
                "order_type": "",
                "trade_confidence": None,
                "error": error or "no record",
            }
        else:
            metrics = extract_metrics(
                record,
                validator=stack["validator"],
                frame=frame,
                cfg=cfg,
                round_ms=round_ms,
                observed=observed,
            )
            if error and not metrics.get("error"):
                metrics["error"] = error
        metrics["config"] = {
            "timeout_s": cfg.timeout_s,
            "base_url": cfg.base_url,
        }
        write_round(metrics, cfg)
        if not cfg.keep_records:
            shutil.rmtree(tmp_root, ignore_errors=True)

    return metrics


def write_round(metrics: dict[str, Any], cfg: ShadowConfig) -> bool:
    """Append one metrics row through the shared locked-append helper."""
    ok = append_line(str(cfg.rounds_path), json.dumps(metrics, ensure_ascii=False))
    if not ok:
        logger.warning("影子指标写入失败：%s", cfg.rounds_path)
    return ok


def run_rounds(
    rounds: int | None = None,
    gap_s: float | None = None,
    cfg: ShadowConfig | None = None,
) -> list[dict[str, Any]]:
    """Run *rounds* rounds in this process.

    生产环境由 systemd 每次单独起一个进程（免费候选的冷却与 listing 缓存
    都是进程级的，同进程连跑会人为放大 429），这里的多轮只用于手工调试。
    """
    if cfg is None:
        cfg = shadow_config()
    count = max(1, int(rounds if rounds is not None else cfg.rounds))
    gap = max(0.0, float(gap_s if gap_s is not None else cfg.gap_s))
    if count > 1:
        logger.warning(
            "同进程连跑 %d 轮会继承免费候选的进程级冷却，指标偏悲观；"
            "生产请每轮单独起进程",
            count,
        )
    rows: list[dict[str, Any]] = []
    for index in range(count):
        rows.append(run_one_round(cfg))
        if index + 1 < count and gap > 0:
            time.sleep(gap)
    return rows


__all__ = [
    "extract_metrics",
    "run_one_round",
    "run_rounds",
    "strict_check",
    "write_round",
]
