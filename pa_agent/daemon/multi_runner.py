"""多品种守护调度器：一个进程里轮流跑 N 个 DaemonRunner（2026-11-25）。

背景：原守护进程一次只认一个品种（PA_DAEMON_SYMBOL 单值），客户要求
BTC/ETH/SOL/BNB/XAUT 五个合约品种同时盯，但机器只有 4G 内存 —— 起 5 个
容器不划算。所以在进程内做一层调度：每个品种仍由一个 DaemonRunner 负责
（行情连接、冷却、状态文件、流水各自独立），外层循环按轮询间隔依次 tick。

设计要点：

* 不做线程池：5 路 AI 分析并发会把 DeepSeek 打到限频，而且客户机只有
  2 个 vCPU。顺序 tick 让每轮分析互不抢占，代价是总周期变长 —— 轮询间隔
  与「冷却」都按单品种算，这里只在两次完整循环之间睡 poll_interval。
* 状态文件按品种分开：records/state/daemon_state_<SYMBOL>.json。
  共用一个文件会互相覆盖「最后一根已分析 K 线」，导致重复分析同一根 K 线。
* 心跳只写一份：5 个 Runner 各写会互相踩踏，健康检查看到乱跳的 rounds。
  这里聚合所有 Runner 的计数，由外层线程统一写。
* 单实例锁与信号处理仍在外层：见 pa_agent/daemon/__main__.py。
"""
from __future__ import annotations

import logging
import re
import signal
import threading
import time
from dataclasses import replace
from typing import Any

from pa_agent.config.paths import PROJECT_ROOT
from pa_agent.config.settings import resolve_symbol_override
from pa_agent.daemon.config import DaemonConfig
from pa_agent.daemon.runner import AnalysisOutcome, DaemonRunner
from pa_agent.data.bar_close_wait import timeframe_to_seconds

logger = logging.getLogger(__name__)

#: 每品种状态文件目录（与单品种的 DAEMON_STATE_PATH 同目录）。
STATE_DIR = PROJECT_ROOT / "records" / "state"

#: 单个品种一轮出错后的退避上限（秒），与 DaemonRunner 内部一致。
_MAX_BACKOFF_S = 300.0
_ERROR_BACKOFF_S = 15.0


def _safe_name(symbol: str) -> str:
    """把交易对变成可用于文件名的片段（BTCUSDT / ETH-USDT-SWAP 都安全）。"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(symbol or "").strip()) or "SYMBOL"


class MultiSymbolRunner:
    """把多个品种的 DaemonRunner 收进一个进程统一调度。"""

    def __init__(self, config: DaemonConfig) -> None:
        self._cfg = config
        self._stop = threading.Event()
        self._started: set[str] = set()
        self._consecutive_errors = 0
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_phase = "starting"

        symbols = tuple(getattr(config, "symbols", ()) or (config.symbol,))
        self._runners: list[tuple[str, DaemonRunner]] = []
        for symbol in symbols:
            sub_cfg = replace(config, symbol=symbol, symbols=(symbol,))
            sub_cfg = self._apply_symbol_override(sub_cfg, symbol, config)
            state_path = STATE_DIR / f"daemon_state_{_safe_name(symbol)}.json"
            runner = DaemonRunner(
                sub_cfg,
                state_path=state_path,
                # 心跳由本类统一写，子 Runner 不再各写一份。
                heartbeat_enabled=False,
                # 持仓快照是整账户视角：多品种各比对一次会把同一笔成交报 N 遍。
                position_watch=False,
            )
            self._runners.append((symbol, runner))

    @staticmethod
    def _apply_symbol_override(
        sub_cfg: DaemonConfig, symbol: str, config: DaemonConfig
    ) -> DaemonConfig:
        """把 settings.json 的 symbol_overrides 应用到该品种的子配置（2026-11-28）。

        第一期只认 `timeframe` 与 `bar_count`：周期逐品种不同是正常需求
        （ETH 看 30m、BTC 看 4h），而交易参数仍然全局一份。无法识别的周期
        不抛异常、只 warning 并沿全局值 —— 一个品种的错配置不值得让整个守护
        进程起不来（其余品种还能正常跑）。
        """
        override = resolve_symbol_override(getattr(sub_cfg, "settings", None), symbol)
        if override is None:
            return sub_cfg
        timeframe = str(getattr(override, "timeframe", "") or "").strip().lower()
        if timeframe and timeframe != sub_cfg.timeframe:
            if timeframe_to_seconds(timeframe) is None:
                logger.warning(
                    "品种 %s 的 symbol_overrides.timeframe=%r 无法识别，沿用全局周期 %s",
                    symbol,
                    timeframe,
                    sub_cfg.timeframe,
                )
            else:
                logger.info(
                    "品种 %s 使用独立周期 %s（全局 %s）", symbol, timeframe, config.timeframe
                )
                sub_cfg = replace(sub_cfg, timeframe=timeframe)
        bars = int(getattr(override, "bar_count", 0) or 0)
        if bars > 0 and bars != sub_cfg.bar_count:
            logger.info("品种 %s 使用独立 K 线根数 %d（全局 %d）", symbol, bars, config.bar_count)
            sub_cfg = replace(sub_cfg, bar_count=bars)
        return sub_cfg

    # ── lifecycle ────────────────────────────────────────────────────────────

    def request_stop(self, *_args: Any) -> None:
        """信号处理器：让所有品种都停下（并中断正在跑的那一轮分析）。"""
        if not self._stop.is_set():
            logger.info("收到停止信号，等待当前轮询结束…")
        self._stop.set()
        for _symbol, runner in self._runners:
            try:
                runner.request_stop()
            except Exception:  # noqa: BLE001 — 停止流程绝不能再抛
                logger.debug("子 Runner 停止失败（忽略）", exc_info=True)

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def install_signal_handlers(self) -> None:
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                signal.signal(sig, self.request_stop)
            except (ValueError, OSError):  # 非主线程 / 平台不支持
                logger.debug("无法安装 %s 处理器（忽略）", sig_name)

    def build(self) -> None:
        """逐个建行情源与分析栈；部分失败仍启动其余品种，全失败才报错。"""
        built = 0
        errors: list[str] = []
        for symbol, runner in self._runners:
            try:
                runner.build()
                built += 1
            except Exception as exc:  # noqa: BLE001 — 一个品种失败不该拖死全局
                errors.append(f"{symbol}: {exc}")
                logger.error("品种 %s 初始化失败：%s", symbol, exc)
        if built == 0:
            raise RuntimeError("所有品种的数据源都初始化失败：" + "；".join(errors))
        logger.info("多品种启动：成功 %d / 共 %d 个品种", built, len(self._runners))

    def force_dry_run(self) -> None:
        """把强制试运行下发到每个子 Runner（--dry-run-trade）。"""
        for _symbol, runner in self._runners:
            try:
                runner.force_dry_run()
            except Exception as exc:  # noqa: BLE001
                logger.warning("子 Runner 强制试运行失败（忽略）：%s", exc)

    def shutdown(self) -> None:
        self._stop_heartbeat()
        for _symbol, runner in self._runners:
            try:
                runner.shutdown()
            except Exception:  # noqa: BLE001 — 关闭阶段只记录
                logger.debug("子 Runner 关闭失败（忽略）", exc_info=True)

    # ── tick ─────────────────────────────────────────────────────────────────

    def tick_all(self, *, force: bool = False) -> list[tuple[str, AnalysisOutcome]]:
        """按顺序 tick 所有品种，返回 (品种, 结果) 列表（出错也继续下一个）。"""
        results: list[tuple[str, AnalysisOutcome]] = []
        for symbol, runner in self._runners:
            if self._stop.is_set():
                break
            force_one = force or (self._cfg.analyze_on_start and symbol not in self._started)
            try:
                outcome = runner.tick(force=force_one)
            except Exception as exc:  # noqa: BLE001 — 单个品种异常不能停掉整轮
                logger.exception("品种 %s 轮询异常：%s", symbol, exc)
                results.append((symbol, AnalysisOutcome(ran=False, reason=f"error: {exc}")))
                continue
            finally:
                self._started.add(symbol)
            if outcome.ran:
                self._consecutive_errors = 0
            results.append((symbol, outcome))
        # 持仓变化监控放在整轮结束之后、只跑一次（见 DaemonRunner(position_watch=)）。
        self._watch_positions_once()
        return results

    def _watch_positions_once(self) -> None:
        """整账户的持仓快照比对 + 保护单巡检，一轮各做一次（不分品种）。"""
        for _symbol, runner in self._runners:
            watcher = getattr(runner, "watch_positions", None)
            if callable(watcher):
                try:
                    watcher()
                except Exception as exc:  # noqa: BLE001 — 监控失败不能拖垮主循环
                    logger.warning("持仓变化监控异常（忽略）：%s", exc)
            auditor = getattr(runner, "audit_protections", None)
            if callable(auditor):
                try:
                    auditor()
                except Exception as exc:  # noqa: BLE001 — 巡检失败也不能拖垮主循环
                    logger.warning("仓位保护巡检异常（忽略）：%s", exc)
            return

    def tick(self, *, force: bool = False) -> AnalysisOutcome:
        """兼容单 Runner 的调用形状（--once 的单品种路径仍用它）。"""
        results = self.tick_all(force=force)
        for _symbol, outcome in results:
            if outcome.ran:
                return outcome
        return results[0][1] if results else AnalysisOutcome(ran=False, reason="no-symbols")

    def run_forever(self) -> None:
        cfg = self._cfg
        logger.info("守护进程启动（多品种）：%s", cfg.describe())
        _sources = cfg.describe_sources()
        if _sources:
            logger.info("%s", _sources)
        if cfg.auto_trade_enabled():
            auto = cfg.settings.auto_trade
            if bool(getattr(auto, "dry_run", True)):
                logger.warning(
                    "自动交易已启用，但处于【试运行】模式：只记录不下单。"
                    "（同时持仓上限 max_open_positions=%s）",
                    getattr(auto, "max_open_positions", 0),
                )
            else:
                # 0 = 不限：直接打「0 单」会让人误以为禁止下单，这里转成文字。
                daily = int(getattr(auto, "max_daily_orders", 0) or 0)
                daily_text = f"每日 {daily} 单" if daily > 0 else "每日不限单"
                logger.warning(
                    "自动交易已启用，且为【真实下单】模式（venue=%s，单笔上限 %s USDT，"
                    "%s，同时持仓上限 %s）。",
                    getattr(auto, "venue", "binance"),
                    getattr(auto, "max_notional_usdt", 0),
                    daily_text,
                    getattr(auto, "max_open_positions", 0),
                )

        self._start_heartbeat()
        for _symbol, runner in self._runners:
            runner.prune_pending_records()

        while not self._stop.is_set():
            started = time.monotonic()
            self._heartbeat_phase = "tick"
            try:
                self.tick_all()
                self._heartbeat_phase = "idle"
                slept = self._sleep_until_next_cycle(started)
            except Exception as exc:  # noqa: BLE001 — 主循环永不退出
                self._consecutive_errors += 1
                delay = min(_MAX_BACKOFF_S, _ERROR_BACKOFF_S * self._consecutive_errors)
                logger.exception(
                    "多品种轮询异常（第 %d 次）：%s；%.0fs 后重试",
                    self._consecutive_errors,
                    exc,
                    delay,
                )
                slept = self._stop.wait(delay)
            if slept and self._stop.is_set():
                break
            for _symbol, runner in self._runners:
                runner.prune_pending_records()

        self._stop_heartbeat()
        logger.info("守护进程已停止（品种 %d 个）", len(self._runners))

    def _sleep_until_next_cycle(self, started_monotonic: float) -> bool:
        """睡到下一个轮询间隔；全部品种跑完可能已超时，则至少歇 1 秒。"""
        elapsed = time.monotonic() - started_monotonic
        interval = float(getattr(self._cfg, "poll_interval_s", 20.0) or 20.0)
        remaining = max(1.0, interval - elapsed)
        return bool(self._stop.wait(remaining))

    # ── heartbeat ────────────────────────────────────────────────────────────

    @staticmethod
    def _count(runner: DaemonRunner, name: str) -> int:
        try:
            return int(getattr(runner, name, 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _totals(self) -> tuple[int, int]:
        rounds = sum(self._count(r, "_rounds") for _s, r in self._runners)
        analyses = sum(self._count(r, "_analyses") for _s, r in self._runners)
        return rounds, analyses

    def _write_heartbeat(self, phase: str) -> None:
        from pa_agent.daemon.heartbeat import write_heartbeat

        rounds, analyses = self._totals()
        try:
            write_heartbeat(phase=phase, rounds=rounds, analyses=analyses)
        except Exception as exc:  # noqa: BLE001 — 心跳不能拖垮主循环
            logger.debug("心跳写入异常（忽略）：%s", exc)

    def _start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        from pa_agent.daemon.heartbeat import heartbeat_interval_s

        self._heartbeat_stop.clear()
        self._write_heartbeat(self._heartbeat_phase)

        def _loop() -> None:
            while not self._heartbeat_stop.is_set():
                self._write_heartbeat(self._heartbeat_phase)
                self._heartbeat_stop.wait(heartbeat_interval_s())

        thread = threading.Thread(target=_loop, name="pa-daemon-heartbeat", daemon=True)
        self._heartbeat_thread = thread
        thread.start()

    def _stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        self._heartbeat_phase = "stopped"
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._write_heartbeat("stopped")

    # ── health ───────────────────────────────────────────────────────────────

    def health_check(self) -> tuple[bool, list[str]]:
        """复用单品种自检（配置 + 心跳），品种列表由 describe() 呈现。"""
        if not self._runners:
            return False, ["没有配置任何品种"]
        return self._runners[0][1].health_check()

    def print_health(self, ok: bool, problems: list[str]) -> None:
        if not self._runners:
            print("没有配置任何品种")
            return
        self._runners[0][1].print_health(ok, problems)
        if len(self._runners) > 1:
            print("  · 监控品种：" + ", ".join(s for s, _r in self._runners))
