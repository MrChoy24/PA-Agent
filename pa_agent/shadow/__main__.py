"""CLI：python -m pa_agent.shadow [--report] [--days N] [--rounds N] [--json]"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from pa_agent.shadow.config import shadow_config
from pa_agent.shadow.report import format_report, load_rounds, summarize
from pa_agent.shadow.runner import run_rounds


def _setup_logging() -> None:
    level_name = os.environ.get("PA_AGENT_SHADOW_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pa_agent.shadow",
        description="用免费模型池跑一轮真实两阶段分析，只落指标，不下单。",
    )
    parser.add_argument("--report", action="store_true", help="只读已有指标并打表，不跑新轮次")
    parser.add_argument("--days", type=int, default=14, help="报表窗口天数（默认 14）")
    parser.add_argument("--rounds", type=int, default=None, help="本次进程连跑几轮（默认 1）")
    parser.add_argument("--gap-seconds", type=float, default=None, help="连跑时的间隔秒数")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    parser.add_argument("--dir", default="", help="指标目录（默认取自 PA_AGENT_SHADOW_DIR）")
    args = parser.parse_args(argv)

    _setup_logging()
    cfg = shadow_config()
    if args.dir.strip():
        cfg = replace(cfg, out_dir=Path(args.dir).expanduser())

    if args.report:
        rows = load_rounds(cfg.rounds_path, days=args.days)
        summary = summarize(rows)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(format_report(summary, days=args.days))
        return 0

    started = time.monotonic()
    rows = run_rounds(rounds=args.rounds, gap_s=args.gap_seconds, cfg=cfg)
    elapsed = time.monotonic() - started
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(
                "%s  strict=%s  calls=%s  429=%s  round=%.1fs  order=%s  error=%s"
                % (
                    row.get("ts"),
                    row.get("stage2_strict"),
                    row.get("calls"),
                    row.get("http_429"),
                    float(row.get("round_ms") or 0.0) / 1000.0,
                    row.get("order_type") or "-",
                    row.get("error") or "-",
                )
            )
        print("指标写入：%s（本轮进程共 %.1fs）" % (cfg.rounds_path, elapsed))
        print("查看累计四数：python -m pa_agent.shadow --report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
