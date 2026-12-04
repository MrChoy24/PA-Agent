"""CLI entry point for the headless daemon.

    python -m pa_agent.daemon --health-check    # 自检，退出码 0 = 健康
    python -m pa_agent.daemon --once            # 跑一轮就退出（冒烟）
    python -m pa_agent.daemon                   # 常驻

Also usable from the installed console script ``pa-daemon``.
"""
from __future__ import annotations

import logging
import sys

from pa_agent.daemon.config import ConfigError, DaemonConfig, config_from_args

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    try:
        cfg, args = config_from_args(argv)
    except ConfigError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2

    # Logging must be configured after we know the level, but before build().
    from pa_agent.util.logging import configure_logging

    try:
        configure_logging(api_key=cfg.settings.provider.api_key)
    except Exception as exc:  # noqa: BLE001 - logging is best-effort on servers
        print(f"[警告] 日志初始化失败：{exc}", file=sys.stderr)
    _apply_log_level(cfg.log_level)

    # 2026-11-25：单进程多品种。PA_DAEMON_SYMBOL 逗号分隔多个品种时改由
    # MultiSymbolRunner 调度（每个品种一个 DaemonRunner），单品种保持原路径。
    multi = len(getattr(cfg, "symbols", ()) or ()) > 1
    if multi:
        from pa_agent.daemon.multi_runner import MultiSymbolRunner

        runner = MultiSymbolRunner(cfg)
        print(f"[启动] 多品种模式：{', '.join(cfg.symbols)}")
    else:
        from pa_agent.daemon.runner import DaemonRunner

        runner = DaemonRunner(cfg)
    runner.install_signal_handlers()

    if getattr(args, "health_check", False):
        ok, problems = runner.health_check()
        runner.print_health(ok, problems)
        return 0 if ok else 1

    # 单实例保护：与 GUI 共用 settings.json，同时运行会导致重复下单。
    # 只做本机互斥（GUI 在本机、daemon 在服务器时各自一把锁，互不干扰）。
    from pa_agent.util import instance_lock

    try:
        # acquire() 在构造时就把占用检查做完，异常在这里当场抛出。
        # （早期版本用 @contextmanager，异常只在 __enter__() 里抛，
        #  这个 try/except 完全接不住 —— 2026-11-14 服务器日志里
        #  每 61 秒一屏 traceback 就是这么来的。）
        lock_ctx = instance_lock.acquire(
            "daemon", path=cfg.settings_path.parent / instance_lock.LOCK_FILE_NAME
        )
    except RuntimeError as exc:
        logger.error("启动被拒绝：%s", exc)
        print(f"[启动失败] {exc}", file=sys.stderr)
        return 1

    try:
        try:
            runner.build()
        except Exception as exc:  # noqa: BLE001
            logger.error("启动失败：%s", exc)
            print(f"[启动失败] {exc}", file=sys.stderr)
            return 1

        if getattr(args, "dry_run_trade", False):
            # 2026-11-17 审计 P0-2：以前这里只改内存里的
            # cfg.settings.auto_trade.dry_run。而 _reload_if_settings_changed()
            # 只要 settings.json 的 mtime 一变，就会用磁盘上的新对象整体替换
            # settings —— dry_run 变回 false，运维以为在试运行，实际在真实下单。
            # 改成把「命令行强制试运行」记进 runner，每次重载后重新施加。
            runner.force_dry_run()

        try:
            if getattr(args, "once", False):
                if multi:
                    # 多品种冒烟：每个品种各跑一轮，只要有一个成功就算通过。
                    any_ran = False
                    for symbol, outcome in runner.tick_all(force=True):
                        print(f"[once] {symbol} ran={outcome.ran} reason={outcome.reason}")
                        decision = outcome.decision or {}
                        if decision:
                            print(
                                f"[once] {symbol} order_type={decision.get('order_type', '—')} "
                                f"confidence={decision.get('trade_confidence', '—')} "
                                f"direction={decision.get('direction', '—')}"
                            )
                        if outcome.trade_reason:
                            print(f"[once] {symbol} 自动交易：{outcome.trade_reason}")
                        any_ran = any_ran or bool(outcome.ran)
                    return 0 if any_ran else 3
                outcome = runner.tick(force=True)
                print(f"[once] ran={outcome.ran} reason={outcome.reason}")
                if outcome.decision:
                    d = outcome.decision
                    print(
                        f"[once] order_type={d.get('order_type', '—')} "
                        f"confidence={d.get('trade_confidence', '—')} "
                        f"direction={d.get('direction', '—')}"
                    )
                    if outcome.notified:
                        print(f"[once] 已推送：{', '.join(outcome.notified)}")
                    if outcome.trade_reason:
                        print(f"[once] 自动交易：{outcome.trade_reason}")
                return 0 if outcome.ran else 3
            runner.run_forever()
            return 0
        finally:
            runner.shutdown()
    finally:
        lock_ctx.release()


def _apply_log_level(level_name: str) -> None:
    level = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        # Keep the file handler verbose; only raise the console threshold.
        if isinstance(handler, logging.StreamHandler) and not hasattr(
            handler, "baseFilename"
        ):
            handler.setLevel(level)
    logging.getLogger("pa_agent").setLevel(level)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
