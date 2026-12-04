"""影子分析指标聚合与达标判定。

四项判据（用户 2026-11-24 指定）：
  1. 严格校验通过率 >= 90%
  2. 429 触发率 < 5%
  3. 每轮平均调用次数 <= 2
  4. P95 单轮耗时 < 120 秒
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

MIN_STRICT_PASS_RATE = 0.90
MAX_RATE_429 = 0.05
MAX_AVG_CALLS = 2.0
MAX_P95_MS = 120_000.0
#: 少于这个轮次先不下结论（一天 3 轮 x 3 天起才算有形状）。
MIN_ROUNDS_FOR_VERDICT = 10


def _parse_ts(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def load_rounds(
    path: Path | str,
    *,
    days: int | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Read rounds.jsonl, skipping unparsable lines and (optionally) old rows."""
    target = Path(path)
    if not target.exists():
        return []
    cutoff = None
    if days is not None and days > 0:
        anchor = now or datetime.now(timezone.utc)
        cutoff = anchor - timedelta(days=days)
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        if cutoff is not None:
            ts = _parse_ts(row.get("ts"))
            if ts is not None and ts < cutoff:
                continue
        rows.append(row)
    return rows


def _percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def summarize(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rows into the four numbers plus their verdicts."""
    total = len(rounds)
    strict_pass = sum(1 for r in rounds if r.get("stage2_strict") is True)
    strict_checked = sum(1 for r in rounds if r.get("stage2_strict") is not None)
    attempts = sum(int(r.get("calls") or 0) for r in rounds)
    hits = sum(int(r.get("http_429") or 0) for r in rounds)
    zero_call_rounds = sum(1 for r in rounds if int(r.get("calls") or 0) == 0)

    strict_rate = (strict_pass / total) if total else 0.0
    rate_429 = (hits / attempts) if attempts else 0.0
    avg_calls = (attempts / total) if total else 0.0
    durations = [float(r.get("round_ms") or 0.0) for r in rounds]
    p95_ms = _percentile(durations, 95)
    p50_ms = _percentile(durations, 50)

    by_day: dict[str, dict[str, Any]] = {}
    for row in rounds:
        day = str(row.get("ts") or "")[:10] or "unknown"
        bucket = by_day.setdefault(
            day, {"rounds": 0, "strict_pass": 0, "calls": 0, "http_429": 0, "durations": []}
        )
        bucket["rounds"] += 1
        bucket["strict_pass"] += 1 if row.get("stage2_strict") is True else 0
        bucket["calls"] += int(row.get("calls") or 0)
        bucket["http_429"] += int(row.get("http_429") or 0)
        bucket["durations"].append(float(row.get("round_ms") or 0.0))
    daily = [
        {
            "day": day,
            "rounds": data["rounds"],
            "strict_pass": data["strict_pass"],
            "calls": data["calls"],
            "http_429": data["http_429"],
            "p95_ms": _percentile(data["durations"], 95),
        }
        for day, data in sorted(by_day.items())
    ]

    checks = {
        "strict_pass_rate": strict_rate >= MIN_STRICT_PASS_RATE,
        "rate_429": rate_429 < MAX_RATE_429,
        "avg_calls": avg_calls <= MAX_AVG_CALLS,
        "p95_ms": p95_ms < MAX_P95_MS,
    }
    enough = total >= MIN_ROUNDS_FOR_VERDICT
    return {
        "rounds": total,
        "strict_checked": strict_checked,
        "strict_pass": strict_pass,
        "strict_pass_rate": strict_rate,
        "attempts": attempts,
        "http_429": hits,
        "rate_429": rate_429,
        "avg_calls": avg_calls,
        "zero_call_rounds": zero_call_rounds,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "checks": checks,
        "enough_samples": enough,
        "ready": enough and all(checks.values()),
        "daily": daily,
    }


def _mark(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def format_report(summary: dict[str, Any], *, days: int | None = None) -> str:
    if not summary or not summary.get("rounds"):
        return "影子分析：暂无数据（logs/shadow/rounds.jsonl 为空）"

    lines = [
        "影子分析四数（窗口：最近 %s 天）" % (days if days else "全部"),
        "轮次：%d（严格校验可评 %d 轮，零调用 %d 轮）"
        % (summary["rounds"], summary["strict_checked"], summary["zero_call_rounds"]),
        "",
        "%-22s %-12s %-8s %s" % ("指标", "实测", "门槛", "判定"),
        "%-22s %-12s %-8s %s"
        % (
            "严格校验通过率",
            "%.1f%%" % (summary["strict_pass_rate"] * 100),
            ">= 90%",
            _mark(summary["checks"]["strict_pass_rate"]),
        ),
        "%-22s %-12s %-8s %s"
        % (
            "429 触发率",
            "%.1f%%" % (summary["rate_429"] * 100),
            "< 5%",
            _mark(summary["checks"]["rate_429"]),
        ),
        "%-22s %-12s %-8s %s"
        % (
            "每轮平均调用",
            "%.2f" % summary["avg_calls"],
            "<= 2",
            _mark(summary["checks"]["avg_calls"]),
        ),
        "%-22s %-12s %-8s %s"
        % (
            "P95 单轮耗时",
            "%.1fs" % (summary["p95_ms"] / 1000.0),
            "< 120s",
            _mark(summary["checks"]["p95_ms"]),
        ),
        "",
        "P50 单轮耗时：%.1fs｜累计调用 %d 次，其中 429 %d 次"
        % (summary["p50_ms"] / 1000.0, summary["attempts"], summary["http_429"]),
    ]
    if not summary["enough_samples"]:
        lines.append(
            "结论：样本不足（%d/%d 轮），先继续跑，暂不下结论"
            % (summary["rounds"], MIN_ROUNDS_FOR_VERDICT)
        )
    elif summary["ready"]:
        lines.append("结论：四项全达标，可以进入「是否切主模型」的讨论")
    else:
        failed = [name for name, ok in summary["checks"].items() if not ok]
        lines.append("结论：未达标（未过：%s）" % ", ".join(failed))

    if summary["daily"]:
        lines.extend(["", "按天："])
        for day in summary["daily"]:
            lines.append(
                "  %s  轮次 %d  严格通过 %d  调用 %d  429 %d  P95 %.1fs"
                % (
                    day["day"],
                    day["rounds"],
                    day["strict_pass"],
                    day["calls"],
                    day["http_429"],
                    day["p95_ms"] / 1000.0,
                )
            )
    return "\n".join(lines)


__all__ = [
    "MAX_AVG_CALLS",
    "MAX_P95_MS",
    "MAX_RATE_429",
    "MIN_ROUNDS_FOR_VERDICT",
    "MIN_STRICT_PASS_RATE",
    "format_report",
    "load_rounds",
    "summarize",
]
