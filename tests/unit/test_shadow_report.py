"""影子分析指标聚合的单元测试。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from pa_agent.shadow import report as rp


def _row(
    ts: str = "2026-11-24T21:05:00+0800",
    *,
    strict: bool | None = True,
    calls: int = 2,
    hits: int = 0,
    ms: float = 60_000.0,
) -> dict:
    return {
        "ts": ts,
        "stage2_strict": strict,
        "calls": calls,
        "http_429": hits,
        "round_ms": ms,
    }


def test_summary_reports_each_threshold() -> None:
    rows = [
        _row(strict=True, calls=2, hits=0, ms=40_000),
        _row(strict=True, calls=2, hits=0, ms=60_000),
        _row(strict=True, calls=2, hits=1, ms=80_000),
        _row(strict=False, calls=0, hits=0, ms=200_000),
    ]
    summary = rp.summarize(rows)

    assert summary["rounds"] == 4
    assert summary["strict_pass"] == 3
    assert summary["strict_pass_rate"] == pytest.approx(0.75)
    assert summary["attempts"] == 6
    assert summary["http_429"] == 1
    assert summary["rate_429"] == pytest.approx(1 / 6)
    assert summary["avg_calls"] == pytest.approx(1.5)
    assert summary["zero_call_rounds"] == 1
    assert summary["p95_ms"] == pytest.approx(200_000)
    assert summary["checks"] == {
        "strict_pass_rate": False,
        "rate_429": False,
        "avg_calls": True,
        "p95_ms": False,
    }
    assert summary["enough_samples"] is False
    assert summary["ready"] is False


def test_summary_ready_only_with_enough_samples() -> None:
    rows = [_row(strict=True, calls=2, hits=0, ms=60_000) for _ in range(12)]
    summary = rp.summarize(rows)
    assert summary["enough_samples"] is True
    assert all(summary["checks"].values())
    assert summary["ready"] is True

    small = rp.summarize(rows[:4])
    assert small["enough_samples"] is False
    assert small["ready"] is False


def test_summary_groups_by_day() -> None:
    rows = [
        _row("2026-11-24T21:05:00+0800", strict=True, calls=2, ms=50_000),
        _row("2026-11-24T21:45:00+0800", strict=False, calls=1, ms=70_000),
        _row("2026-11-25T21:05:00+0800", strict=True, calls=2, hits=1, ms=90_000),
    ]
    daily = rp.summarize(rows)["daily"]
    assert [d["day"] for d in daily] == ["2026-11-24", "2026-11-25"]
    assert daily[0]["rounds"] == 2
    assert daily[0]["strict_pass"] == 1
    assert daily[1]["http_429"] == 1


def test_load_rounds_skips_broken_and_old_rows(tmp_path) -> None:
    path = tmp_path / "rounds.jsonl"
    now = datetime(2026, 11, 24, 21, 0, tzinfo=timezone.utc)
    fresh = _row((now - timedelta(days=1)).isoformat())
    old = _row((now - timedelta(days=30)).isoformat())
    path.write_text(
        "\n".join([json.dumps(fresh), "not json", json.dumps(old), ""]),
        encoding="utf-8",
    )
    rows = rp.load_rounds(path, days=14, now=now)
    assert [r["ts"] for r in rows] == [fresh["ts"]]


def test_load_rounds_missing_file_returns_empty(tmp_path) -> None:
    assert rp.load_rounds(tmp_path / "absent.jsonl", days=7) == []


def test_format_report_marks_conclusion() -> None:
    ready = rp.format_report(
        rp.summarize([_row(strict=True, calls=2, ms=60_000) for _ in range(12)]), days=14
    )
    assert "严格校验通过率" in ready
    assert "四项全达标" in ready

    thin = rp.format_report(rp.summarize([_row()]), days=14)
    assert "样本不足" in thin

    assert "暂无数据" in rp.format_report({}, days=14)
