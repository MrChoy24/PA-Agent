"""Headless analysis runner: poll → snapshot → two-stage analysis → notify → trade.

The desktop GUI does the same work inside ``pa_agent/gui/main_window.py``, but it
is entangled with widgets.  This module re-implements only the *orchestration*
(never the analysis itself):

    main loop
      └─ for each poll tick
           ├─ data_source.latest_snapshot(bar_count + warmup)
           ├─ detect a newly closed bar (bar_close_wait helpers)
           ├─ build_analysis_frame(bars)          # closed bars only
           ├─ TwoStageOrchestrator.submit(frame)  # the real engine
           ├─ prepare_stage2_for_ui(...)          # same payload the GUI renders
           ├─ save_trade_record / DingTalk / PushPlus
           └─ AutoTrader.evaluate(...)            # honours dry_run + all gates

Nothing here imports PyQt6, so the whole thing runs on a server with no display.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pa_agent.config.paths import (
    EXPERIENCE_DIR,
    PROJECT_ROOT,
    PROMPT_DIR,
    RECORDS_PENDING_DIR,
)
from pa_agent.daemon.config import DaemonConfig
from pa_agent.daemon.event_bus import LoggingEventBus
from pa_agent.data.base import DataSourceError, DataSourceTransientError, KlineBar
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, build_analysis_frame

logger = logging.getLogger(__name__)

#: How long to wait before retrying after a transient data-source failure.
#: 待触发补偿的检查间隔。它不是实时任务，20 秒一次的 tick 不必每轮都查 ——
#: 每轮都读日志文件 + 打交易所接口，既浪费一次 TLS 握手，也把实盘告警刷满日志。
_RESUME_CHECK_INTERVAL_S = 120.0
# C 方案（2026-11-19）：最近 15 分钟内有「挂出未成交 / 成交未补挂」的单子时，
# 补偿检查收紧到 5 秒一轮。成交到保护单挂上是裸奔窗口，越短越好；
# 窗口外仍按 120 秒查，免得为陈旧挂单一直高频打私有接口。
_RESUME_CHECK_FAST_INTERVAL_S = 5.0
_PENDING_WATCH_WINDOW_S = 900.0

#: 守护进程的本地状态文件（2026-11-17 审计 P1-8）。
#: 只存「已经分析过的最后一根已收盘 K 线时间」这类重启后必须延续的状态：
#: 忘了它的后果是重启后把同一根 K 线再分析一次，而 evaluate() 里没有
#: 「已有持仓就不再开仓」的检查，可能在同一根 K 线上开出第二笔同向仓位。
DAEMON_STATE_PATH = PROJECT_ROOT / "records" / "state" / "daemon_state.json"

#: records/pending 自动清理的检查间隔（2026-11-17 用户指示）。
#: 目录每天约新增 37MB，按保留期（默认 14 天、至少保留最新 200 个）
#: 定期删旧文件；每小时最多检查一次，实际删除很便宜。
RECORDS_PRUNE_INTERVAL_S = 3600.0

_ERROR_BACKOFF_S = 15.0
#: Cap for the exponential backoff after repeated failures.
_MAX_BACKOFF_S = 300.0


@dataclass(slots=True)
class AnalysisOutcome:
    """Result of one analysis round (for logging / health checks)."""

    ran: bool
    reason: str = ""
    bar_ts_open: float | None = None
    decision: dict | None = None
    stage1: dict | None = None
    had_order: bool = False
    notified: list[str] = field(default_factory=list)
    trade_reason: str = ""


class DaemonRunner:
    """Owns the poll loop and the analysis pipeline for one symbol/timeframe."""

    def __init__(
        self,
        config: DaemonConfig,
        *,
        state_path: Any = None,
        heartbeat_enabled: bool = True,
        position_watch: bool = True,
    ) -> None:
        self._cfg = config
        #: 多品种模式下每个 Runner 必须写自己的状态文件，否则「最后一根已分析
        #: K 线」会互相覆盖 —— BTC 分析完把 ETH 的时间戳冲掉，ETH 下一轮又
        #: 重复分析同一根 K 线。None = 沿用模块常量（单品种的默认行为）。
        self._state_path = Path(state_path) if state_path else None
        #: 多品种模式心跳由 MultiSymbolRunner 统一写一份，各 Runner 不再各写，
        #: 否则 5 个线程抢同一个心跳文件，健康检查会看到乱跳的 rounds。
        self._heartbeat_enabled = bool(heartbeat_enabled)
        #: 持仓快照（position_watch）是「整账户」视角、不分品种。多品种模式下
        #: 若每个 Runner 各比对一次，同一笔成交会被 5 个品种各报一遍（2026-11-25
        #: 实盘前发现）。所以子 Runner 一律关闭，由 MultiSymbolRunner 统一跑一次。
        self._position_watch_enabled = bool(position_watch)
        self._stop = threading.Event()
        self._source: Any = None
        self._orchestrator: Any = None
        self._pending_writer: Any = None
        self._exp_reader: Any = None
        #: 当前这一轮分析的取消令牌。停止信号要能中断正在跑的 AI 请求，
        #: 否则 docker stop 的宽限期一到就只能 SIGKILL（会留下部分记录）。
        self._cancel_token: Any = None
        #: 已经分析过的最后一根「已收盘」K 线（ts_open，毫秒）。
        #: 2026-11-17 审计 P1-8：初值从本地状态文件读回 —— Gate 1 只在内存里
        #: 比较，重启后内存清空，同一根 K 线会被重新分析一次。
        self._last_analyzed_bar_ts: float | None = self._load_state_bar_ts()
        self._last_analysis_monotonic: float = 0.0
        self._consecutive_errors = 0
        self._rounds = 0
        self._analyses = 0
        self._last_outcome: AnalysisOutcome | None = None
        #: 复用的 AutoTrader 与它的配置指纹（配置变了才重建）。
        self._auto_trader_cached: Any = None
        self._auto_trader_key: Any = None
        #: 上次做「待触发补偿」检查的时间（monotonic 秒）。
        self._resume_checked_at: float = 0.0
        #: 上次做「有持仓但零保护单」巡检的时间（monotonic 秒，整账户一轮一次）。
        self._protection_audit_at: float = 0.0
        # TP1 保本止损上一次检查的 monotonic 时刻（节流用）
        self._breakeven_checked_at: float = 0.0
        #: 上次看到的 settings.json 修改时间（热重载用）。
        self._settings_mtime: float = self._current_mtime()
        #: 命令行 --dry-run-trade 的强制项（2026-11-17 审计 P0-2）。
        #: 热重载会用磁盘上的新对象**整体替换** settings，只在内存里改一次
        #: dry_run 是留不住的 —— 只要有人保存了一次 settings.json，dry_run
        #: 就变回 false，运维以为在试运行、实际已经在真实下单。所以强制项
        #: 单独记住，每次重载后重新施加。
        self._force_dry_run: bool = False
        #: 上一次已推送的「保护单未挂上」失败指纹（2026-11-17 审计 P1-4）。
        #: auto_trader.last_resume_failure 只在补挂成功路径清空，其余早退分支
        #: （持仓已平 / 计划为空 / 查单失败）都不清 —— 直接按它推送会每 120 秒
        #: 重复推同一条旧告警。这里在 runner 侧按指纹去重。
        self._resume_failure_fingerprint: str | None = None
        #: 上次清理 records/pending 的单调时钟（2026-11-17 保留期）。
        self._last_records_prune_ts: float = 0.0
        #: 持仓变化监控（2026-11-22）：仓位建立后止盈/止损在交易所侧触发时，
        #: 程序既不会写流水也不会推钉钉；这里每轮按节流比对一次持仓快照，
        #: 把开仓 / 加仓 / 减仓 / 平仓变成可见事件。
        self._position_checked_at: float = 0.0
        self._position_snapshot: dict[str, dict] | None = None
        #: 心跳（2026-11-20）：健康检查改成读这个文件，不再打外网拉行情。
        #: phase 由主循环更新，心跳线程只负责按周期把当前状态落到磁盘。
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_phase = "starting"

    # ── lifecycle ────────────────────────────────────────────────────────────

    def request_stop(self, *_args: Any) -> None:
        """Signal handler target: ask the loop to finish the current tick."""
        if not self._stop.is_set():
            logger.info("收到停止信号，等待当前轮询结束…")
        self._stop.set()
        # 正在跑的 AI 分析可能要好几分钟；只置 _stop 是没用的（tick 期间不检查它），
        # 必须把这一轮的 cancel_token 也点掉，让请求立刻中断并落盘已有结果。
        token = self._cancel_token
        if token is not None and not token.is_set():
            logger.info("已请求中断当前分析…")
            try:
                token.set()
            except Exception:  # noqa: BLE001 - 停止流程绝不能再抛
                logger.debug("取消令牌置位失败（忽略）", exc_info=True)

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
            except (ValueError, OSError):  # not in main thread / unsupported
                logger.debug("无法安装 %s 处理器（忽略）", sig_name)

    # ── setup ────────────────────────────────────────────────────────────────

    def build(self) -> None:
        """Create the data source and the analysis stack. Raises ConfigError on bad setup."""
        from pa_agent.config.settings import provider_api_key_configured
        from pa_agent.data.factory import create_data_source

        cfg = self._cfg

        if not provider_api_key_configured(cfg.settings):
            raise RuntimeError(
                "AI API Key 未配置：请在 config/settings.json 的 provider.api_key 填写，"
                "或在服务器上设置环境变量 DEEPSEEK_API_KEY / OPENAI_API_KEY。"
            )

        logger.info("连接数据源 %s …", cfg.data_source)
        source = create_data_source(cfg.data_source)
        try:
            source.connect()
        except DataSourceError as exc:
            raise RuntimeError(f"数据源连接失败：{exc}") from exc
        source.subscribe(cfg.symbol, cfg.timeframe)
        self._source = source
        logger.info("数据源就绪：%s", type(source).__name__)

        # Warm the Binance symbol cache in the background: list_symbols() is
        # then free, and this keeps the very first snapshot from blocking on
        # the exchangeInfo round-trip.
        warm = getattr(source, "warm_symbols_cache", None)
        if callable(warm):
            def _warm() -> None:
                try:
                    warm()
                except Exception as exc:  # noqa: BLE001 - cosmetic only
                    logger.debug("预热交易对缓存失败：%s", exc)

            threading.Thread(target=_warm, name="symbol-warmup", daemon=True).start()

        self._build_orchestrator()

    def _build_orchestrator(self) -> None:
        """Assemble the exact same objects ``AppContext.bootstrap`` builds for the GUI."""
        from pa_agent.ai.client_factory import create_ai_client
        from pa_agent.ai.json_validator import JsonValidator
        from pa_agent.ai.prompt_assembler import PromptAssembler
        from pa_agent.ai.router import route_strategy_files
        from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
        from pa_agent.records.experience_reader import ExperienceReader
        from pa_agent.records.pending_writer import PendingWriter

        settings = self._cfg.settings
        bus = LoggingEventBus()

        client = create_ai_client(settings.provider, logger_=logger)
        exp_reader = ExperienceReader(experience_dir=EXPERIENCE_DIR, logger=logger)
        assembler = PromptAssembler(
            prompt_dir=PROMPT_DIR,
            experience_reader=exp_reader,
            prompt_settings=settings.prompt,
        )
        validator = JsonValidator(settings.validation)
        pending_writer = PendingWriter(
            pending_dir=RECORDS_PENDING_DIR,
            event_bus=bus,
            logger=logger,
            api_key=settings.provider.api_key,
        )
        self._pending_writer = pending_writer
        self._exp_reader = exp_reader
        self._orchestrator = TwoStageOrchestrator(
            client=client,
            assembler=assembler,
            router=route_strategy_files,
            validator=validator,
            pending_writer=pending_writer,
            exp_reader=exp_reader,
            settings=settings,
            # 守护进程不回写 settings.json：它是 GUI 与 daemon 共用的唯一配置源，
            # 而 daemon 手里是启动快照 —— 降级时回写会把用户在 GUI 里刚改的
            # 杠杆/保证金/风控参数整份抹掉。只读模式下降级仍生效，只是不落盘。
            config_writable=False,
        )
        logger.info("分析引擎就绪（provider=%s）", settings.provider.model)

    def shutdown(self) -> None:
        if self._source is not None:
            try:
                self._source.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.debug("断开数据源时出错（忽略）：%s", exc)
            self._source = None

    # ── settings hot reload ──────────────────────────────────────────────────

    def _current_mtime(self) -> float:
        """settings.json 的修改时间；读不到时返回 0.0。"""
        try:
            return float(self._cfg.settings_path.stat().st_mtime)
        except (OSError, AttributeError, ValueError):
            return 0.0

    # ── 本地状态（重启后必须延续的少量状态） ────────────────────────────────

    def _state_file(self) -> Path:
        """本地状态文件路径（模块级常量；测试 monkeypatch 它即可换目录）。

        多品种模式下由构造参数 ``state_path`` 指定每品种独立文件。
        """
        state_path = getattr(self, "_state_path", None)
        if state_path is not None:
            return Path(state_path)
        return Path(DAEMON_STATE_PATH)

    def _load_state_bar_ts(self) -> float | None:
        """从状态文件读回「最后一根已分析 K 线」的时间戳。

        2026-11-17 审计 P1-8：这个值原本只存在内存里，守护进程一重启就丢，
        于是重启后的第一轮会把**同一根已收盘 K 线**再分析一次。分析链本身
        没有「已有持仓就不再开仓」的检查，于是可能在同一根 K 线上开出第二笔
        同向仓位，敞口直接翻倍。
        """
        try:
            raw = json.loads(self._state_file().read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(raw, dict):
            return None
        # 2026-11-28 单品种周期覆盖：状态文件记了周期，周期一变旧的
        # 「最后一根已分析 K 线」就不可比（30m 的 ts 比 4h 的边界新，
        # 会一直跳过 4h 的分析）。缺字段的旧文件按兼容处理、照常使用。
        stored_tf = str(raw.get("timeframe") or "").strip().lower()
        current_tf = str(getattr(self._cfg, "timeframe", "") or "").strip().lower()
        if stored_tf and current_tf and stored_tf != current_tf:
            logger.info(
                "状态文件记录的周期 %s 与当前 %s 不同，忽略旧的已分析时间戳",
                stored_tf,
                current_tf,
            )
            return None
        try:
            ts = float(raw.get("last_analyzed_bar_ts"))
        except (TypeError, ValueError):
            return None
        return ts if ts > 0 else None

    def _save_state(self) -> None:
        """把当前状态原子写盘（tmp + os.replace，写坏不会留下半行）。

        写盘失败只记日志：状态文件丢了的后果是「重启后可能重复分析一根 K 线」，
        比让它把 tick 打断更轻。
        """
        path = self._state_file()
        payload = {
            "last_analyzed_bar_ts": self._last_analyzed_bar_ts,
            # 周期必须落盘：只存 ts 的话，把某品种从 30m 改成 4h 后
            # 旧 ts 更新，恢复后会一直跳过这根 4h K 线。
            "timeframe": str(getattr(self._cfg, "timeframe", "") or "").strip().lower(),
            "updated_at": int(time.time()),
        }
        tmp = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("守护进程状态文件写入失败（忽略）：%s", exc)
            try:
                tmp.unlink()
            except OSError:
                pass

    def force_dry_run(self) -> None:
        """把自动交易强制锁在试运行（--dry-run-trade 用）。

        2026-11-17 审计 P0-2：命令行开关必须**记住**，并在每次配置热重载之后
        重新施加。旧实现只在启动时改一次内存里的 settings.auto_trade.dry_run，
        而 _reload_if_settings_changed() 会用磁盘上的新对象整体替换 settings ——
        只要有人保存了一次 settings.json，dry_run 就变回 false。
        """
        self._force_dry_run = True
        self._apply_forced_dry_run(self._cfg.settings)
        logger.warning("--dry-run-trade 生效：自动交易强制走试运行（热重载后依然生效）")

    def _apply_forced_dry_run(self, settings: Any) -> None:
        """把强制试运行施加到一份 settings 上（幂等；重载后必须再调一次）。"""
        if not self._force_dry_run:
            return
        auto = getattr(settings, "auto_trade", None)
        if auto is None:
            return
        if not bool(getattr(auto, "dry_run", True)):
            logger.warning(
                "配置里 dry_run=False，但 --dry-run-trade 强制项仍在生效：本次仍按试运行跑"
            )
        auto.dry_run = True

    def _reload_if_settings_changed(self) -> bool:
        """配置文件被外部改过就重新加载 + 重建分析引擎。

        用户在 GUI / 编辑器里改完参数（杠杆、保证金、模型、风控阈值），
        跑在服务器上的 daemon 不该等到重启才生效 —— 但也不能真的每轮都
        重新读盘解析一遍。所以只在 mtime 变化时才真正动作。

        Returns ``True`` 表示这次真的重载了。
        """
        mtime = self._current_mtime()
        if mtime <= 0 or mtime == self._settings_mtime:
            return False

        from pa_agent.config.settings import ConfigReloadError, reload_settings

        try:
            # reload_settings 会重跑 load_settings，并把 .env 覆盖重新套一遍，
            # 保证热重载后的值与「重启一次」完全等价。
            new_settings = reload_settings(self._cfg.settings_path)
        except ConfigReloadError as exc:
            # 用户可能正写到一半（编辑器保存瞬间、或者手滑写坏 JSON）。
            # 不退出、不重试狂刷：记一条日志，下一轮 mtime 还会变，自然会再来。
            logger.warning("配置文件已改动但读取失败，继续使用当前配置：%s", exc)
            self._settings_mtime = mtime
            return False
        except Exception as exc:  # noqa: BLE001 - 热重载绝不能让进程挂掉
            logger.warning("配置热重载失败，继续使用当前配置：%s", exc)
            self._settings_mtime = mtime
            return False

        old = self._cfg.settings
        self._cfg.settings = new_settings
        self._settings_mtime = mtime

        # .env 里的自动交易覆盖要重新套一遍，否则改 .env 不生效。
        from pa_agent.daemon.config import apply_all_env_overrides

        apply_all_env_overrides(new_settings)
        # 2026-11-17 审计 P0-2：强制项必须在**每次**重载之后重新施加，
        # 否则磁盘上的 dry_run=False 会把命令行开关覆盖掉。
        self._apply_forced_dry_run(new_settings)

        logger.info(
            "配置已热重载（%s）：模型 %s → %s，杠杆 %s → %s，单笔上限 %s → %s USDT",
            self._cfg.settings_path.name,
            old.provider.model,
            new_settings.provider.model,
            getattr(old.auto_trade, "leverage", "—"),
            getattr(new_settings.auto_trade, "leverage", "—"),
            getattr(old.auto_trade, "max_notional_usdt", "—"),
            getattr(new_settings.auto_trade, "max_notional_usdt", "—"),
        )

        # 分析引擎持有 settings 的引用（provider / prompt / validation 都在里面），
        # 换了一份新对象就必须重建，否则新值不会生效。
        try:
            self._build_orchestrator()
        except Exception as exc:  # noqa: BLE001
            logger.error("配置已重新加载，但重建分析引擎失败：%s", exc, exc_info=True)
        # AutoTrader 的配置指纹也会变，清掉缓存让它按新配置重建。
        self._auto_trader_cached = None
        self._auto_trader_key = None
        return True

    # ── heartbeat ────────────────────────────────────────────────────────────

    def _start_heartbeat(self) -> None:
        """启动守护心跳线程（2026-11-20）。

        容器 HEALTHCHECK 现在读这个心跳文件，不再真的拉一次行情 —— 之前
        「代理握手超时」会把容器判成 unhealthy，而进程其实活得好好的。
        线程是 daemon：主循环退出时随进程一起收掉，不会拖住 docker stop。
        """
        if not getattr(self, "_heartbeat_enabled", True):
            return
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        from pa_agent.daemon.heartbeat import write_heartbeat

        self._heartbeat_stop.clear()
        try:
            write_heartbeat(
                phase=self._heartbeat_phase,
                rounds=self._rounds,
                analyses=self._analyses,
            )
        except Exception as exc:  # noqa: BLE001 — 心跳不能拖垮启动
            logger.warning("心跳首次写入失败（不影响运行）：%s", exc)

        thread = threading.Thread(
            target=self._heartbeat_loop, name="pa-daemon-heartbeat", daemon=True
        )
        self._heartbeat_thread = thread
        thread.start()

    def _stop_heartbeat(self) -> None:
        """让心跳线程退出并写最后一次 phase=stopped。"""
        self._heartbeat_stop.set()
        self._heartbeat_phase = "stopped"
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        try:
            from pa_agent.daemon.heartbeat import write_heartbeat

            write_heartbeat(
                phase="stopped", rounds=self._rounds, analyses=self._analyses
            )
        except Exception:  # noqa: BLE001 — 退出路径不再告警
            pass

    def _heartbeat_loop(self) -> None:
        """按周期写心跳；任何异常都只记 debug，绝不让线程死掉。"""
        from pa_agent.daemon.heartbeat import heartbeat_interval_s, write_heartbeat

        while not self._heartbeat_stop.is_set():
            try:
                write_heartbeat(
                    phase=self._heartbeat_phase,
                    rounds=self._rounds,
                    analyses=self._analyses,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("心跳写入异常（忽略）：%s", exc)
            self._heartbeat_stop.wait(heartbeat_interval_s())

    # ── main loop ────────────────────────────────────────────────────────────

    def run_forever(self) -> None:
        cfg = self._cfg
        logger.info("守护进程启动：%s", cfg.describe())
        # 紧跟一行「这些值是从哪来的」：用户改 .env 不生效时，第一眼就能看出
        # 是容器没读到变量（显示 settings/default），还是被别处覆盖了。
        _sources = cfg.describe_sources()
        if _sources:
            logger.info("%s", _sources)
        if cfg.auto_trade_enabled():
            auto = cfg.settings.auto_trade
            if bool(getattr(auto, "dry_run", True)):
                logger.warning("自动交易已启用，但处于【试运行】模式：只记录不下单。")
            else:
                logger.warning(
                    "自动交易已启用，且为【真实下单】模式（venue=%s，单笔上限 %s USDT，每日 %s 单）。",
                    getattr(auto, "venue", "binance"),
                    getattr(auto, "max_notional_usdt", 0),
                    getattr(auto, "max_daily_orders", 0),
                )

        self._start_heartbeat()
        self._prune_pending_records()
        while not self._stop.is_set():
            started = time.monotonic()
            self._heartbeat_phase = "tick"
            try:
                outcome = self.tick(force=cfg.analyze_on_start and self._analyses == 0)
                self._prune_pending_records()
                if outcome.ran:
                    self._consecutive_errors = 0
                self._heartbeat_phase = "idle"
                slept = self._sleep_until_next_poll(started)
            except DataSourceTransientError as exc:
                self._consecutive_errors += 1
                delay = min(_MAX_BACKOFF_S, _ERROR_BACKOFF_S * self._consecutive_errors)
                logger.warning("行情暂时不可用（第 %d 次）：%s；%.0fs 后重试", self._consecutive_errors, exc, delay)
                slept = self._stop.wait(delay)
            except Exception as exc:  # noqa: BLE001 - the loop must never die
                self._consecutive_errors += 1
                delay = min(_MAX_BACKOFF_S, _ERROR_BACKOFF_S * self._consecutive_errors)
                logger.exception("轮询异常（第 %d 次）：%s；%.0fs 后重试", self._consecutive_errors, exc, delay)
                slept = self._stop.wait(delay)
            if slept and self._stop.is_set():
                break

        self._stop_heartbeat()
        logger.info("守护进程已停止（共轮询 %d 次，分析 %d 次）", self._rounds, self._analyses)

    def prune_pending_records(self) -> None:
        """多品种调度器用：让每个品种各自按节流（1 小时）清理一次 records/pending。"""
        self._prune_pending_records()

    def _prune_pending_records(self) -> None:
        """按保留期清理 records/pending（间隔见 ``RECORDS_PRUNE_INTERVAL_S``）。

        2026-11-17 用户指示：pending 每天新增约 37MB，无限增长会撑满容器
        磁盘。策略见 :mod:`pa_agent.records.retention` —— 只删超期的
        ``*.json`` / ``*.followups.jsonl``，且永远保留最新若干个。
        清理失败只告警，绝不影响分析 / 交易主链路。
        """
        now = time.monotonic()
        if (
            self._last_records_prune_ts
            and now - self._last_records_prune_ts < RECORDS_PRUNE_INTERVAL_S
        ):
            return
        self._last_records_prune_ts = now
        try:
            from pa_agent.records.retention import prune_pending

            prune_pending(PROJECT_ROOT / "records" / "pending")
        except Exception as exc:  # noqa: BLE001 — 维护动作不能拖垮守护进程
            logger.warning("records/pending 清理失败（不影响交易）：%s", exc)

    def _sleep_until_next_poll(self, started_monotonic: float) -> bool:
        """Sleep for the remainder of the poll interval. Returns True if interrupted.

        C 方案（2026-11-19）：最近有一笔「挂出未成交 / 成交未补挂」的单子时，
        整个轮询间隔也压到 5 秒。只改补偿检查的节流是不够的 —— 检查挂在
        tick 里，tick 本身 20 秒才跑一次，成交仍要等最多 20 秒才被发现。
        这个窗口只覆盖刚挂出去的单子（15 分钟），陈单照常 20 秒一轮。
        """
        elapsed = time.monotonic() - started_monotonic
        interval = self._cfg.poll_interval_s
        if self._fast_poll_due():
            interval = min(interval, _RESUME_CHECK_FAST_INTERVAL_S)
        remaining = max(1.0, interval - elapsed)
        return bool(self._stop.wait(remaining))

    def _fast_poll_due(self) -> bool:
        """是否该为「刚挂出去、还没落实保护单」的单子提速轮询。

        任何异常都按 False（常规频率）处理：提速只是优化，
        不能因为判断失败让主循环变慢或抛异常。
        """
        try:
            trader = self._auto_trader(require_enabled=False)
            if trader is None:
                return False
            return bool(trader.pending_watch_active())
        except Exception:  # noqa: BLE001
            return False

    # ── one tick ─────────────────────────────────────────────────────────────

    def tick(self, *, force: bool = False) -> AnalysisOutcome:
        """Poll once and analyse if a new closed bar is available."""
        if self._source is None or self._orchestrator is None:
            raise RuntimeError("runner.build() 尚未调用")

        cfg = self._cfg
        self._rounds += 1

        # 配置热重载：用户在 GUI / 编辑器里改完 settings.json，服务器上的
        # daemon 不必等重启。只在 mtime 变化时才真正重新解析，正常轮询无开销。
        self._reload_if_settings_changed()
        cfg = self._cfg

        # 突破单挂的是计划委托，成交发生在交易所侧、与本次分析无关。
        # 每轮先看一眼「上一条待触发的计划委托有没有成交」，成交了就补挂
        # 止损/TP1/TP2 —— 这是唯一能保证「分析逻辑完全没跑也能补上保护单」的点。
        self._resume_pending_trigger()
        # TP1 保本止损（2026-11-28）：TP1 成交后剩余腿的止损要抬到保本价。
        # 放在补挂之后 —— 刚补挂上去的止损才是这一轮的判断依据。
        self._sync_breakeven_stop()
        # 持仓变化监控（2026-11-22）：仓位建立之后，止盈/止损在交易所侧触发是
        # 完全不可见的（不写流水、不推钉钉，定时停机窗口更是看不到）。这里按
        # 节流比对一次持仓快照，把变化补成事件。
        self._watch_positions()

        needed = cfg.bar_count + INDICATOR_WARMUP_BARS + 5
        bars: list[KlineBar] = list(self._source.latest_snapshot(needed))
        if not bars:
            return AnalysisOutcome(ran=False, reason="交易所返回空K线")

        forming_ts = self._forming_ts(bars)
        newest_closed_ts = self._newest_closed_ts(bars)
        if newest_closed_ts is None:
            return AnalysisOutcome(ran=False, reason="还没有已收盘的K线")

        # Gate 1 — the same closed bar was already analysed.  This covers the
        # "wait for the bar to close" case too: while the newest bar is still
        # forming, the newest *closed* bar does not change, so nothing new can
        # be analysed until it closes and becomes the newest closed bar.
        if cfg.skip_duplicate_bars and not force and newest_closed_ts == self._last_analyzed_bar_ts:
            if forming_ts is not None:
                return AnalysisOutcome(
                    ran=False,
                    reason="等待当前K线收盘（上一根已分析过）",
                    bar_ts_open=newest_closed_ts,
                )
            return AnalysisOutcome(
                ran=False,
                reason="该K线已分析过",
                bar_ts_open=newest_closed_ts,
            )

        # Gate 2 — sanity: does the newest "closed" bar really have time to be
        # closed?  Some exchanges mark a bar closed a few seconds early.
        if cfg.wait_bar_close and not force:
            close_ms = newest_closed_ts + cfg.bar_seconds * 1000
            now_ms = int(time.time() * 1000)
            if now_ms < close_ms - 1000:
                return AnalysisOutcome(
                    ran=False,
                    reason="该K线尚未真正收盘",
                    bar_ts_open=newest_closed_ts,
                )

        # Gate 3 — token-budget cooldown between two analyses.
        cooldown_left = cfg.analysis_cooldown_s - (
            time.monotonic() - self._last_analysis_monotonic
        )
        if not force and self._last_analysis_monotonic > 0 and cooldown_left > 0:
            return AnalysisOutcome(
                ran=False,
                reason=f"冷却中（{cooldown_left:.0f}s）",
                bar_ts_open=newest_closed_ts,
            )

        frame = build_analysis_frame(
            bars,
            cfg.bar_count,
            cfg.symbol,
            cfg.timeframe,
        )
        if frame is None:
            return AnalysisOutcome(
                ran=False,
                reason=f"已收盘K线不足 {cfg.bar_count} 根",
                bar_ts_open=newest_closed_ts,
            )

        return self._run_analysis(frame, bars, newest_closed_ts, force=force)

    def _forming_ts(self, bars: list[KlineBar]) -> float | None:
        from pa_agent.data.bar_close_wait import current_forming_ts

        return current_forming_ts(
            bars,
            self._cfg.timeframe,
            symbol=self._cfg.symbol,
        )

    def _newest_closed_ts(self, bars: list[KlineBar]) -> float | None:
        from pa_agent.data.bar_close_wait import has_forming_bar_at_head

        has_forming = has_forming_bar_at_head(
            bars,
            self._cfg.timeframe,
            symbol=self._cfg.symbol,
        )
        start = 1 if has_forming else 0
        for bar in bars[start:]:
            if bar.closed:
                return float(bar.ts_open)
        return None

    # ── analysis ─────────────────────────────────────────────────────────────

    def _run_analysis(
        self,
        frame: Any,
        bars: list[KlineBar],
        bar_ts_open: float,
        *,
        force: bool,
    ) -> AnalysisOutcome:
        from pa_agent.records.analysis_history import (
            compute_incremental_bar_delta,
            find_latest_successful_record,
        )
        from pa_agent.util.threading import CancelToken, OrchestratorEvent

        cfg = self._cfg
        cancel_token = CancelToken()
        # 交给信号处理器：docker stop 时能中断这一轮，而不是被 SIGKILL 硬切。
        self._cancel_token = cancel_token

        previous_record = None
        incremental_new_bar_count: int | None = None
        if cfg.incremental:
            previous_record = find_latest_successful_record(
                symbol=cfg.symbol,
                timeframe=cfg.timeframe,
            )
            if previous_record is not None:
                delta = compute_incremental_bar_delta(frame, previous_record)
                if delta is not None:
                    if delta.new_count <= cfg.incremental_threshold:
                        incremental_new_bar_count = delta.new_count
                    else:
                        previous_record = None

        logger.info(
            "开始分析 %s %s（%d 根%s）…",
            cfg.symbol,
            cfg.timeframe,
            len(frame.bars),
            f"，增量 {incremental_new_bar_count} 根"
            if incremental_new_bar_count is not None
            else "",
        )

        # 分析进度旁路（B 层，默认关闭）：只挂回调，落盘在后台线程，永不影响主链路。
        from pa_agent.util.progress_sink import begin_round

        progress = begin_round(
            symbol=cfg.symbol, timeframe=cfg.timeframe, bars=len(frame.bars)
        )

        def _on_event(event: OrchestratorEvent) -> None:
            logger.debug("orchestrator event: %s", event.name)

        record = None
        try:
            record = self._orchestrator.submit(
                frame,
                cancel_token,
                _on_event,
                on_stage1_reasoning=progress.stage("stage1"),
                on_stage2_reasoning=progress.stage("stage2"),
                on_stage1_content=progress.content("stage1"),
                on_stage2_content=progress.content("stage2"),
                previous_record=previous_record,
                incremental_new_bar_count=incremental_new_bar_count,
            )
        except Exception as exc:  # noqa: BLE001 - 取消要单独处理，其余照常上报
            progress.close(state="error")
            from pa_agent.ai.deepseek_client import CancelledError
            from pa_agent.ai.sensenova_fallback import is_cancel_or_interrupt

            if cancel_token.is_set() or isinstance(exc, CancelledError) or is_cancel_or_interrupt(exc):
                logger.info("分析已按停止请求中断（已保存到目前的结果）")
                outcome = AnalysisOutcome(
                    ran=False,
                    reason="已取消",
                    bar_ts_open=bar_ts_open,
                )
                self._last_outcome = outcome
                return outcome
            raise
        finally:
            self._cancel_token = None
            progress.close(state="ok")

        self._analyses += 1
        self._last_analysis_monotonic = time.monotonic()
        self._last_analyzed_bar_ts = bar_ts_open
        # 2026-11-17 审计 P1-8：立刻落盘。重启后 Gate 1 靠它判断「这根已经分析过」，
        # 内存里那份随进程消失。
        self._save_state()

        exc = getattr(record, "exception", None)
        if exc:
            logger.warning("分析未成功完成：%s", exc)
            outcome = AnalysisOutcome(
                ran=True,
                reason=f"分析异常：{exc}",
                bar_ts_open=bar_ts_open,
            )
            self._last_outcome = outcome
            return outcome

        stage1 = getattr(record, "stage1_diagnosis", None) or {}
        s2_full = getattr(record, "stage2_decision", None) or {}
        if not s2_full:
            outcome = AnalysisOutcome(
                ran=True,
                reason="模型未给出决策",
                bar_ts_open=bar_ts_open,
                stage1=stage1 if isinstance(stage1, dict) else None,
            )
            self._last_outcome = outcome
            return outcome

        inner = self._prepare_inner(s2_full, stage1)
        had_order = self._has_order(inner)
        logger.info(
            "分析完成：order_type=%s confidence=%s",
            inner.get("order_type", "—"),
            inner.get("trade_confidence", "—"),
        )

        notified: list[str] = []
        if had_order:
            notified = self._post_order_followup(inner, s2_full, stage1, frame)

        # P0.3：把信号棒的 ATR14 带进下单流水（取不到就传 None，不影响下单）
        _atr: float | None = None
        try:
            _arr = list(getattr(getattr(frame, "indicators", None), "atr14", []) or [])
            if _arr:
                _v = float(_arr[0])
                if _v == _v and _v > 0:
                    _atr = _v
        except Exception:  # noqa: BLE001 — 指标缺失不影响交易
            _atr = None
        trade_reason = self._maybe_auto_trade(inner, atr=_atr)

        outcome = AnalysisOutcome(
            ran=True,
            reason="ok",
            bar_ts_open=bar_ts_open,
            decision=inner,
            stage1=stage1 if isinstance(stage1, dict) else None,
            had_order=had_order,
            notified=notified,
            trade_reason=trade_reason,
        )
        self._last_outcome = outcome
        return outcome

    def _prepare_inner(self, s2_full: dict, stage1: Any) -> dict:
        from pa_agent.gui.stage2_payload import prepare_stage2_for_ui

        general = self._cfg.settings.general
        return prepare_stage2_for_ui(
            s2_full if isinstance(s2_full, dict) else {},
            stage1_json=stage1 if isinstance(stage1, dict) else None,
            skip_next_bar=not bool(getattr(general, "enable_next_bar_prediction", False)),
        )

    def _has_order(self, inner: dict) -> bool:
        from pa_agent.gui.order_opportunity import has_order_opportunity

        threshold = int(
            getattr(self._cfg.settings.general, "decision_confidence_threshold", 0) or 0
        )
        return has_order_opportunity(inner, confidence_threshold=threshold)

    # ── notify ───────────────────────────────────────────────────────────────

    def _post_order_followup(
        self,
        inner: dict,
        decision: dict,
        stage1: Any,
        frame: Any,
    ) -> list[str]:
        """Record the trade CSV/chart and push DingTalk + PushPlus. Never raises."""
        cfg = self._cfg
        settings = cfg.settings
        general = settings.general
        sent: list[str] = []

        try:
            from pa_agent.records.trade_logger import save_trade_record

            save_trade_record(
                decision_inner=inner,
                stage2_full=decision,
                stage1_diagnosis=stage1 if isinstance(stage1, dict) else None,
                frame=frame,
                meta_symbol=cfg.symbol,
                meta_timeframe=cfg.timeframe,
                decision_stance=str(getattr(general, "decision_stance", "") or ""),
                model_name=str(getattr(settings.provider, "model", "") or ""),
                structure_flip_cooldown_bars=int(
                    getattr(general, "structure_flip_cooldown_bars", 3) or 3
                ),
            )
            sent.append("trade_record")
        except Exception as exc:  # noqa: BLE001
            logger.warning("交易记录写入失败（不影响主流程）：%s", exc)

        try:
            from pa_agent.notify.dingtalk_notifier import (
                dingtalk_is_active,
                send_order_signal as send_dingtalk_order,
            )

            if dingtalk_is_active(settings):
                if send_dingtalk_order(
                    inner,
                    decision,
                    cfg.symbol,
                    cfg.timeframe,
                    chart_image_path=None,
                    settings=settings,
                ):
                    sent.append("dingtalk")
                else:
                    logger.warning("钉钉推送失败（不影响主流程）")
        except Exception as exc:  # noqa: BLE001
            logger.warning("钉钉通知异常（不影响主流程）：%s", exc)

        try:
            from pa_agent.notify.pushplus_notifier import (
                pushplus_is_active,
                send_order_signal as send_pushplus_order,
            )

            if pushplus_is_active(settings):
                if send_pushplus_order(
                    decision_inner=inner,
                    stage2_full=decision,
                    symbol=cfg.symbol,
                    timeframe=cfg.timeframe,
                    settings=settings,
                ):
                    sent.append("pushplus")
                else:
                    logger.warning("PushPlus 推送失败（不影响主流程）")
        except Exception as exc:  # noqa: BLE001
            logger.warning("PushPlus 通知异常（不影响主流程）：%s", exc)

        return sent

    # ── auto trade ───────────────────────────────────────────────────────────

    def _auto_trade_options(self) -> dict:
        settings = self._cfg.settings
        cfg = getattr(settings, "auto_trade", None)
        opts: dict[str, Any] = {}
        if cfg is not None:
            opts = {
                "enabled": bool(getattr(cfg, "enabled", False)),
                "dry_run": bool(getattr(cfg, "dry_run", True)),
                "min_confidence": int(getattr(cfg, "min_confidence", 60)),
                "max_notional_usdt": float(getattr(cfg, "max_notional_usdt", 50.0)),
                "max_daily_orders": int(getattr(cfg, "max_daily_orders", 10)),
                # 同时持仓上限（2026-11-25）：0 = 不限制，见 auto_trader Gate 5.5
                "max_open_positions": int(getattr(cfg, "max_open_positions", 0) or 0),
                "allowed_symbols": list(getattr(cfg, "allowed_symbols", None) or []),
                "require_stop_loss": bool(getattr(cfg, "require_stop_loss", True)),
                # 计划盈亏比下限（2026-11-26）：0 = 关闭，见 auto_trader Gate 4.6
                "min_planned_rr": float(getattr(cfg, "min_planned_rr", 0.0) or 0.0),
                # TP1 成交后把剩余腿止损移到保本（2026-11-28）
                "move_stop_to_breakeven": bool(
                    getattr(cfg, "move_stop_to_breakeven", True)
                ),
                # ATR 倍数止损（2026-12-09 A 案）：必须显式透传，
                # 否则 AutoTrader 会按默认 0 关闭，settings 里的值等于没写。
                "stop_atr_mult": float(getattr(cfg, "stop_atr_mult", 0.0) or 0.0),
                "atr_stop_max_mult": float(
                    getattr(cfg, "atr_stop_max_mult", 2.0) or 0.0
                ),
                "atr_stop_max_pct": float(
                    getattr(cfg, "atr_stop_max_pct", 0.03) or 0.0
                ),
                "atr_stop_risk_normalize": bool(
                    getattr(cfg, "atr_stop_risk_normalize", True)
                ),
                # 下单参数（与桌面版「下单参数条」共用同一份 settings）
                "market_type": str(getattr(cfg, "market_type", "spot") or "spot"),
                "margin_per_trade_usdt": float(
                    getattr(cfg, "margin_per_trade_usdt", 10.0) or 0.0
                ),
                "leverage": int(getattr(cfg, "leverage", 1) or 1),
                "order_type": str(getattr(cfg, "order_type", "MARKET") or "MARKET"),
                "margin_mode": str(getattr(cfg, "margin_mode", "isolated") or "isolated"),
                "max_price_deviation_pct": float(
                    getattr(cfg, "max_price_deviation_pct", 0.3) or 0.0
                ),
                # 开仓后立刻挂保护单（止损 / TP1 / TP2）到交易所侧
                "protect_after_entry": bool(
                    getattr(cfg, "protect_after_entry", True)
                ),
                "tp1_fraction": float(getattr(cfg, "tp1_fraction", 0.5) or 0.5),
                # 成交价 vs 决策入场价的偏差告警（bps，0 关闭）
                "max_slippage_bps": float(
                    getattr(cfg, "max_slippage_bps", 30.0) or 0.0
                ),
            }
        venue = str(getattr(cfg, "venue", "") or "binance").lower() or "binance"
        opts["venue"] = venue
        creds = getattr(settings, venue, None)
        if creds is not None:
            opts["api_key"] = str(getattr(creds, "api_key", "") or "")
            opts["api_secret"] = str(getattr(creds, "api_secret", "") or "")
            opts["passphrase"] = str(getattr(creds, "passphrase", "") or "")
            opts["demo"] = bool(getattr(creds, "demo", False))
            opts["testnet"] = bool(getattr(creds, "testnet", False))
        return opts

    def _auto_trader(self, *, require_enabled: bool = True):
        """复用一个 AutoTrader（内部再复用交易所连接），配置变了才重建。

        每轮 tick 都新建实例的话，光 ``__init__`` 里的实盘告警就能把日志刷满；
        而且每次都新建 HTTP 连接，白白多一轮 TLS 握手。``_auto_trade_options()``
        的返回值正好可以当缓存键（它是个 dict，转成排序后的元组比较）。
        """
        from pa_agent.trading.auto_trader import AutoTrader

        opts = self._auto_trade_options()
        # 2026-11-17 审计 P1-3：require_enabled=False 供**补偿链路**使用。
        # 用户关掉自动交易只表示「不要再新开仓」；之前已经挂到交易所的限价单 /
        # 计划委托照样会成交，那时仓位已经在场上了，补偿链路必须继续给它补挂
        # 保护单（它不新开仓，所以不该被 enabled 门控）。缓存键与正常路径完全
        # 一致（同一个 opts），不会重复建连。
        if not opts.get("enabled") and require_enabled:
            self._auto_trader_cached = None
            self._auto_trader_key = None
            return None
        venue = str(opts.get("venue") or "binance")
        key = (venue, tuple(sorted((k, repr(v)) for k, v in opts.items())))
        cached = getattr(self, "_auto_trader_cached", None)
        if cached is not None and getattr(self, "_auto_trader_key", None) == key:
            return cached
        trader = AutoTrader(opts, venue=venue)
        self._auto_trader_cached = trader
        self._auto_trader_key = key
        return trader

    def _resume_pending_trigger(self) -> None:
        """若上一条突破单计划委托已成交，补挂保护单（绝不抛异常）。

        默认每 ``_RESUME_CHECK_INTERVAL_S`` 秒才真正查一次：待触发补偿不是实时
        任务，20 秒一次的 tick 不需要每轮都打交易所接口。但最近 15 分钟内有
        待办单时改为 ``_RESUME_CHECK_FAST_INTERVAL_S``（5 秒）—— 成交到挂上
        保护单之间的裸奔窗口越短越好（C 方案，2026-11-19）。
        """
        # 2026-11-17 审计 P1-3：这里**不再**用 auto_trade.enabled 做门控。
        # 用户关掉自动交易只表示「不要再新开仓」，而之前已经挂到交易所的
        # 限价单 / 计划委托照样会成交 —— 那时仓位已经在场上了。旧实现在这里
        # 直接 return，补偿链路一并停摆：仓位裸奔、还没有任何告警。
        now = time.monotonic()
        try:
            # require_enabled=False：补偿链路只给**已存在**的仓位补挂保护单，
            # 不新开仓，所以不受 enabled 门控（2026-11-17 审计 P1-3）。
            trader = self._auto_trader(require_enabled=False)
            if trader is None:
                return
            # 先廉价判断有没有待办（文件没变时命中缓存，几乎零成本），
            # 再决定这一轮用 5 秒还是 120 秒的间隔 —— C 方案的提速点。
            pending = trader._last_pending_trigger()
            fast = bool(pending) and trader.pending_watch_active()
            interval = (
                _RESUME_CHECK_FAST_INTERVAL_S if fast else _RESUME_CHECK_INTERVAL_S
            )
            if now - self._resume_checked_at < interval:
                return
            self._resume_checked_at = now
            if pending is None:
                # 没有待办 = 上一笔已经处理完，清掉失败指纹，
                # 让下一笔真正出问题时还能正常告警（2026-11-17 审计 P1-4）。
                self._resume_failure_fingerprint = None
                return
            handled, message = trader.resume_pending_trigger()
            # 失败告警优先：保护单一条都没挂上时，那句「已补挂」的成功日志
            # 根本不该打出来（2026-11-16 事故里正是它掩盖了裸奔仓位）。
            failure = getattr(trader, "last_resume_failure", None)
            if failure:
                self._notify_protection_failure_once(trader)
            elif handled:
                # 真正补挂成功：清掉指纹，下次再失败要能重新告警。
                self._resume_failure_fingerprint = None
            if handled:
                logger.info("自动交易：突破单触发后已补挂保护单（%s）", message)
                self._notify_trigger_resumed(trader)
        except Exception as exc:  # noqa: BLE001 - 补偿失败不影响主循环
            # 2026-11-17 审计 P1-7：这一行以前是 logger.debug，而生产日志级别
            # 是 INFO —— 读流水 / 查单 / 构造失败全被吞掉，仓位裸奔既没有痕迹
            # 也没有告警。补偿链路本身是安全兜底，它出问题必须能被看见。
            logger.warning(
                "突破单补挂检查失败（%s）：%s", type(exc).__name__, exc, exc_info=True
            )

    def _has_same_side_position(self, trader, decision: dict) -> bool:
        """本 symbol 是否已有**同向**持仓（2026-11-17 审计 P1-8 的第二道闸）。

        为什么要有这一道：分析链里没有「已有持仓就不再开仓」的检查，
        防重复开仓全靠 tick 里的 K 线去重。去重状态一旦丢过（进程重启、
        状态文件没写成功），同一根已收盘 K 线会被再分析一次，同一方向上
        再开一笔，敞口翻倍且两笔各挂一套保护单。

        这里用的是 AutoTrader 的私有方法（_client / _symbol_for_venue /
        _held_position_detail）：AutoTrader 目前没有公开的持仓查询入口，
        而 trading 层的文件不在本次修复范围内（另一层负责）。私有方法签名
        若变动，这里会走 except 分支退回旧行为，不会抛进主循环。
        查询失败时**放行**（只告警）：拒绝开仓等于在网络上抖一下的时候
        静默停掉交易，改动比风险本身更大。
        """
        try:
            from pa_agent.trading.auto_trader import _decide_side

            side = _decide_side(decision)
            if side not in ("BUY", "SELL"):
                return False
            client = trader._client()
            if client is None:
                return False
            venue_symbol = trader._symbol_for_venue(self._cfg.symbol)
            position_side = "long" if side == "BUY" else "short"
            qty, _avg, _mode = trader._held_position_detail(
                client, venue_symbol, position_side
            )
            return qty > 0
        except Exception as exc:  # noqa: BLE001 - 查不到就退回旧行为
            logger.warning("自动交易：查询已有持仓失败（本次不拦截开仓）：%s", exc)
            return False

    def _maybe_auto_trade(self, inner: dict, atr: float | None = None) -> str:
        opts = self._auto_trade_options()
        if not opts.get("enabled"):
            return ""
        try:
            trader = self._auto_trader()
            if trader is None:
                return ""
            # 2026-11-17 审计 P1-8：开仓前再挡一道「本 symbol 已有同向持仓」。
            # 分析链本身没有这条检查，靠 K 线去重挡重复开仓 —— 而 K 线去重
            # 只要状态丢过一次（重启 / 状态文件没写进去）就会失效，后果是
            # 同一根 K 线上开出第二笔同向仓位、敞口直接翻倍。
            if self._has_same_side_position(trader, inner):
                logger.info("自动交易：%s 已有同向持仓，跳过本次开仓", self._cfg.symbol)
                return "skip: 已有同向持仓"
            last_price = None
            close = inner.get("entry_price")
            try:
                if close is not None:
                    last_price = float(close)
            except (TypeError, ValueError):
                last_price = None
            outcome = trader.evaluate(
                inner,
                symbol=self._cfg.symbol,
                timeframe=self._cfg.timeframe,
                last_price=last_price,
                atr=atr,
            )
            logger.info(
                "自动交易：executed=%s dry_run=%s reason=%s",
                outcome.executed,
                outcome.dry_run,
                outcome.reason,
            )
            self._notify_trade_outcome(outcome)
            return f"{outcome.reason}" + ("（试运行）" if outcome.dry_run and outcome.executed else "")
        except Exception as exc:  # noqa: BLE001 - trading must never kill the loop
            logger.warning("自动交易异常（不影响主流程）：%s", exc)
            return f"error: {exc}"

    # ── 实盘成交回报（钉钉） ──────────────────────────────────────────────────

    def _notify_trade_outcome(self, outcome) -> None:
        '''真实成交后把开仓价 / 数量 / 金额 / 保护单结果推到钉钉（绝不抛异常）。

        只推 executed=True 且 dry_run=False 的结果；试运行永远不推。
        '''
        try:
            from pa_agent.notify.trade_report import notify_trade_outcome

            notify_trade_outcome(
                outcome,
                settings=self._cfg.settings,
                venue=str(self._auto_trade_options().get('venue') or ''),
                symbol=self._cfg.symbol,
                timeframe=self._cfg.timeframe,
            )
        except Exception as exc:  # noqa: BLE001 - 通知失败不影响主循环
            logger.warning('实盘成交回报推送异常（忽略）：%s', exc)

    def _notify_trigger_resumed(self, trader) -> None:
        '''突破单触发成交、补挂保护单后推一条成交回报（绝不抛异常）。'''
        try:
            report = getattr(trader, 'last_resume_report', None)
            if not report:
                return
            from pa_agent.notify.trade_report import notify_trigger_resumed

            notify_trigger_resumed(
                report,
                settings=self._cfg.settings,
                venue=str(self._auto_trade_options().get('venue') or ''),
            )
        except Exception as exc:  # noqa: BLE001 - 通知失败不影响主循环
            logger.warning('突破单成交回报推送异常（忽略）：%s', exc)

    def _notify_protection_failure(self, trader) -> None:
        """成交了但保护单没挂上时推一条裸奔告警（绝不抛异常）。

        ``trader.last_resume_failure`` 由 ``resume_pending_trigger()`` 在
        「0 条挂成功」时写入，成功补挂后会清空 —— 所以这里只要有值就说明
        当前确实有一笔仓位没有止损。同一条 pending 记录最多推两条：第
        一次失败一条、放弃重试（终态）一条，按订单号去重（2026-11-20 降噪）。
        """
        try:
            report = getattr(trader, "last_resume_failure", None)
            if not report:
                return
            from pa_agent.notify.trade_report import notify_protection_failure

            notify_protection_failure(
                report,
                settings=self._cfg.settings,
                venue=str(self._auto_trade_options().get("venue") or ""),
            )
        except Exception as exc:  # noqa: BLE001 - 通知失败不影响主循环
            logger.warning("保护单失败告警推送异常（忽略）：%s", exc)

    def _protection_failure_fingerprint(self, report: dict) -> str:
        """把一份 last_resume_failure 压成可比较的指纹（2026-11-17 审计 P1-4）。

        2026-11-20 告警降噪：``attempts`` 不能再算进指纹 —— 每重试一次
        attempts +1 就是一个新指纹，同一笔失败会连推 3 条「仓位裸奔」
        告警（线上实测 22:33:46 / 22:35:44 / 22:37:44）。现在只按
        「哪一笔订单 + 是否终态」去重：第 1 次失败推一条，放弃重试时再
        推一条，同一笔订单最多 2 条。失败原因也不参与比较 —— 同一笔单
        缺的腿在重试之间可能变来变去，那不该被当成新的告警。
        """
        return "|".join(
            [
                str(report.get("order_id") or report.get("symbol") or ""),
                str(report.get("position_side") or ""),
                "final" if report.get("final") else "retry",
            ]
        )

    def _notify_protection_failure_once(self, trader) -> None:
        """同一份失败只推一次（2026-11-17 审计 P1-4）。

        AutoTrader.last_resume_failure 只在补挂成功路径清空，其余早退分支
        （持仓已平 / 计划为空 / 查单失败）都留着上一次的旧值 —— 直接推送
        会每 120 秒重复推同一条「仓位裸奔」告警，而仓位其实早就平掉或补齐了。
        这里按指纹去重：相同就不再推，成功或无事可做时由调用方清空指纹。
        """
        report = getattr(trader, "last_resume_failure", None)
        if not isinstance(report, dict) or not report:
            return
        fingerprint = self._protection_failure_fingerprint(report)
        if fingerprint == self._resume_failure_fingerprint:
            logger.debug("保护单失败告警与上次相同，跳过重复推送：%s", fingerprint)
            return
        self._resume_failure_fingerprint = fingerprint
        self._notify_protection_failure(trader)

    # ── 持仓变化监控（2026-11-22）────────────────────────────────────────────

    def _watch_positions(self) -> None:
        """每轮 tick 的入口：多品种模式下子 Runner 关闭比对（整账户一轮只比一次）。"""
        if not getattr(self, "_position_watch_enabled", True):
            return
        self._watch_positions_impl()
        self._audit_protections_impl()

    def watch_positions(self) -> None:
        """公开入口：整账户比对一次（多品种调度器用，忽略子 Runner 的开关）。"""
        self._watch_positions_impl()

    def _watch_positions_impl(self) -> None:
        """比对持仓快照，把交易所侧的止盈/止损成交变成可见事件（绝不抛异常）。

        守护进程原来只盯自己挂出但还没成交的委托：仓位建立之后，TP/SL 在交易所
        侧触发既不写流水也不推钉钉 —— 2026-11-22 两笔止盈（净 +1.08 USDT）就是
        靠事后对账成交明细才发现的，每天 08:00-18:00 的停机窗口里更是完全看不到。
        """
        try:
            from pa_agent.daemon.position_watch import (
                diff_snapshots,
                read_snapshot,
                snapshot_from_positions,
                watch_interval_s,
                write_snapshot,
            )

            interval = watch_interval_s()
            if interval <= 0:
                return
            now = time.monotonic()
            if self._position_checked_at and now - self._position_checked_at < interval:
                return
            self._position_checked_at = now

            trader = self._auto_trader(require_enabled=False)
            if trader is None:
                return
            # AutoTrader 是包装层，自己不暴露持仓接口：必须先拿底层交易所
            # 客户端（与 _has_same_side_position 同一写法）。直接
            # getattr(trader, "list_positions") 拿到的是 None，会静默退出 ——
            # 2026-11-22 部署后实测三轮 tick 没有任何快照、没有任何日志，就是
            # 这个原因。
            client_getter = getattr(trader, "_client", None)
            if not callable(client_getter):
                return
            client = client_getter()
            lister = getattr(client, "list_positions", None)
            if not callable(lister):
                return
            ok, message, positions = lister()
            if not ok:
                logger.debug("持仓变化监控：查询持仓失败（%s）", message)
                return

            current = snapshot_from_positions(positions)
            previous = self._position_snapshot
            if previous is None:
                # 进程刚起来：先接上停机前那份快照，才能补报停机期间被 TP/SL 打掉
                # 的仓位（每天 08:00-18:00 的定时停机窗口正是最大的盲区）。
                previous = read_snapshot()
            write_snapshot(current)
            self._position_snapshot = current
            if previous is None:
                # 连磁盘上都没有基线：这一份只当基线用，不推事件 —— 否则会把
                # 启动时刻的既有仓位全报成「刚开仓」。
                logger.info("持仓变化监控：已建立初始基线（%d 个持仓）", len(current))
                return

            for event in diff_snapshots(previous, current):
                self._publish_position_event(event)
        except Exception as exc:  # noqa: BLE001 - 监控失败不能拖垮主循环
            logger.warning("持仓变化监控异常（忽略）：%s", exc)

    def _publish_position_event(self, event: dict) -> None:
        """一条持仓变化：写流水 + 推钉钉，两边各自兜底、互不影响。"""
        from datetime import datetime

        from pa_agent.daemon.position_watch import event_record, events_path, format_event

        ts_text = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            logger.info(
                "持仓变化：%s %s（%s → %s 张）",
                event.get("symbol"),
                event.get("kind"),
                event.get("previous_contracts"),
                event.get("current_contracts"),
            )
            from pa_agent.util.filelock import append_line

            record = event_record(event, ts_text=ts_text)
            append_line(str(events_path()), json.dumps(record, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001 - 少一条流水也不能中断
            logger.warning("持仓变化流水写入失败（忽略）：%s", exc)
        try:
            from pa_agent.notify import dingtalk_notifier

            title, body = format_event(event, ts_text=ts_text)
            dingtalk_notifier.send_markdown(
                title, body, settings=self._cfg.settings, order=True
            )
        except Exception as exc:  # noqa: BLE001 - 推送失败不影响主循环
            logger.warning("持仓变化推送异常（忽略）：%s", exc)

    # ── 仓位保护巡检（2026-11-27）──────────────────────────────────────────

    # ── TP1 后保本止损（2026-11-28）─────────────────────────────────────────

    def sync_breakeven_stop(self) -> tuple[bool, str]:
        """公开入口：TP1 已成交的剩余仓位把止损抬到保本价（绝不抛异常）。"""
        return self._sync_breakeven_stop()

    def _sync_breakeven_stop(self) -> tuple[bool, str]:
        """每轮检查一次「这段持仓是否已经部分止盈」。

        判断与执行都在 AutoTrader.sync_protection_breakeven（查持仓、比对基线、
        按 tick 对齐保本价、撤旧止损重挂），Runner 只负责节流与日志。
        """
        try:
            from pa_agent.trading import breakeven as breakeven_rules

            interval = breakeven_rules.breakeven_interval_s()
            if interval <= 0:
                return False, ""
            now = time.monotonic()
            if (
                self._breakeven_checked_at
                and now - self._breakeven_checked_at < interval
            ):
                return False, ""
            trader = self._auto_trader(require_enabled=False)
            if trader is None or not getattr(trader, "enabled", False):
                return False, ""
            self._breakeven_checked_at = now
            moved, message = trader.sync_protection_breakeven(self._cfg.symbol)
            if message:
                if moved:
                    logger.info("保本止损：%s", message)
                else:
                    logger.warning("保本止损：%s", message)
            return moved, message
        except Exception as exc:  # noqa: BLE001 — 巡检有问题也不能拖垮主循环
            logger.warning("保本止损检查失败（不阻塞主循环）: %s", exc)
            return False, ""

    def audit_protections(self) -> None:
        """公开入口：有持仓但零保护单的只读巡检（多品种调度器统一调用一次）。"""
        self._audit_protections_impl()

    def _audit_protections_impl(self) -> None:
        """有持仓却没有任何止损条件单时告警（绝不抛异常、绝不下单）。

        补偿链路重试耗尽（gave-up）之后就再也不会回头复查，容器重启更不会 ——
        仓位会一直裸着而没有任何信号（2026-11-26 在一台客户机上实测到这条完整
        链路）。这里只读持仓 + 在挂条件单，按「品种:方向」去重（默认 1 小时）
        推一次钉钉提醒人工处置，**不替用户补挂**。
        """
        try:
            from pa_agent.daemon import protection_audit as audit

            interval = audit.audit_interval_s()
            if interval <= 0:
                return
            now = time.monotonic()
            if self._protection_audit_at and now - self._protection_audit_at < interval:
                return
            self._protection_audit_at = now

            trader = self._auto_trader(require_enabled=False)
            if trader is None:
                return
            client_getter = getattr(trader, "_client", None)
            if not callable(client_getter):
                return
            client = client_getter()
            lister = getattr(client, "list_positions", None)
            if not callable(lister):
                return
            ok, message, positions = lister()
            if not ok:
                logger.debug("仓位保护巡检：查询持仓失败（%s）", message)
                return
            algo_query = getattr(client, "list_algo_orders", None)
            if not callable(algo_query):
                return
            algo_by_symbol: dict[str, object] = {}
            for pos in positions or []:
                if not isinstance(pos, dict):
                    continue
                symbol = str(pos.get("symbol") or "").strip()
                if not symbol or symbol in algo_by_symbol:
                    continue
                try:
                    qok, _qmsg, rows = algo_query(symbol)
                except Exception as exc:  # noqa: BLE001 - 单个品种查询失败不拖累其余
                    logger.debug("仓位保护巡检：%s 条件单查询异常（%s）", symbol, exc)
                    algo_by_symbol[symbol] = None
                    continue
                # 查询失败记 None：unprotected_positions 会跳过该品种，不误报。
                algo_by_symbol[symbol] = rows if qok else None

            findings = audit.unprotected_positions(positions, algo_by_symbol)
            if not findings:
                return
            for item in findings:
                logger.warning(
                    "仓位保护巡检：%s %s %s 张没有任何止损单（均价 %s）",
                    item.get("symbol"),
                    item.get("position_side"),
                    item.get("contracts"),
                    item.get("entry_price"),
                )
            state = audit.load_state()
            moment = time.time()
            due = [it for it in findings if audit.should_alert(it, state, now=moment)]
            if not due:
                return
            from datetime import datetime

            ts_text = datetime.now().astimezone().isoformat(timespec="seconds")
            title, body = audit.format_alert(due, ts_text=ts_text)
            try:
                from pa_agent.notify import dingtalk_notifier

                dingtalk_notifier.send_markdown(
                    title, body, settings=self._cfg.settings, order=False
                )
            except Exception as exc:  # noqa: BLE001 - 推送失败不影响主循环
                logger.warning("仓位保护巡检推送异常（忽略）：%s", exc)
            for item in due:
                state[audit.finding_key(item)] = moment
            audit.save_state(state)
        except Exception as exc:  # noqa: BLE001 - 巡检失败不能拖垮主循环
            logger.warning("仓位保护巡检异常（忽略）：%s", exc)

    # ── health ───────────────────────────────────────────────────────────────

    def health_check(self) -> tuple[bool, list[str]]:
        """本机配置 + 心跳自检（2026-11-20 起不再依赖外网）。

        旧实现会真的 create_data_source(...) 拉一次行情、再 import 钉钉模块：
        结果是把「代理握手超时」这种外部故障判成容器不健康（线上实测
        ``_ssl.c:994 handshake timed out`` 每 5 分钟翻一次 unhealthy），
        Docker 的重启策略与运维告警全被噪声带跑。

        现在只回答一个问题：**守护进程还活着、还在写心跳吗**。行情是否可用
        由业务日志（行情重试 / LLM 失败）体现，不该由 HEALTHCHECK 判死。
        配置检查保留 —— 它完全是本地判断，且属于「启动前就该发现」的错误。
        """
        problems: list[str] = []
        cfg = self._cfg

        if not cfg.ai_key_configured():
            problems.append("AI API Key 未配置（provider.api_key）")
        if cfg.auto_trade_enabled():
            auto = cfg.settings.auto_trade
            venue = str(getattr(auto, "venue", "binance") or "binance")
            creds = getattr(cfg.settings, venue, None)
            if not str(getattr(creds, "api_key", "") or ""):
                problems.append(f"自动交易已启用，但 {venue} 的 API Key 为空")

        if (
            str(getattr(cfg.settings.dingtalk, "webhook_url", "") or "")
            and not str(getattr(cfg.settings.dingtalk, "secret", "") or "")
        ):
            logger.warning("钉钉 Webhook 已填但未填加签密钥：请确认机器人安全设置允许无加签访问。")

        from pa_agent.daemon.heartbeat import check_heartbeat, default_heartbeat_path

        ok, heartbeat_problems = check_heartbeat()
        if ok:
            logger.info("心跳自检通过：%s", default_heartbeat_path())
        else:
            problems.extend(heartbeat_problems)

        return (not problems), problems

    def print_health(self, ok: bool, problems: list[str]) -> None:
        cfg = self._cfg
        print("=" * 66)
        print(f"PA Agent 守护进程自检  ·  {cfg.describe()}")
        _sources = cfg.describe_sources()
        if _sources:
            print(_sources)
        print("-" * 66)
        if ok:
            print("结果：健康 ✅")
        else:
            print("结果：发现问题 ❌")
            for item in problems:
                print(f"  · {item}")
        if self._last_outcome is not None:
            print(f"最近一次分析：ran={self._last_outcome.ran} reason={self._last_outcome.reason}")
        print("=" * 66)

    # ── read-only introspection (used by tests) ──────────────────────────────

    @property
    def last_outcome(self) -> AnalysisOutcome | None:
        return self._last_outcome

    @property
    def project_root(self):
        return PROJECT_ROOT
