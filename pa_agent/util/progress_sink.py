"""分析进度旁路（补丁 01）：把两阶段分析的分片回调写成可 tail 的进度文件。

设计原则（全部是硬约束，改这个文件前先读完）：

1. 默认关闭 —— 只有 PA_AGENT_PROGRESS_SINK=1 才启用；关闭时 begin_round()
   返回空会话，所有方法是空操作，主链路行为与未打补丁完全一致。
2. 永不抛异常 —— 回调里任何失败都吞掉并计数，绝不把异常抛回 orchestrator：
   抛出去就等于整轮分析失败。
3. 永不阻塞 —— 回调只做一次有界队列 put_nowait，队列满直接丢弃；真正落盘在
   后台线程里批量写，且不做 fsync。实测一轮约 1.1 万分片，逐片 fsync 会多花
   约 19 秒（5.6%），批量 flush 每轮 < 50 ms（0.015%）。
4. 独立文件、独立轮转 —— 不写 logs/ 主日志，也不共用 filelock.append_line
   （它逐行 fsync 且会串行化）。
5. 隐私面 —— thinking 正文只落本机 logs/progress/，面板只读这一段；
   每阶段正文上限 PA_AGENT_PROGRESS_MAX_CHARS（默认 60000 字符）。

产物（默认目录 项目根/logs/progress/，可用 PA_AGENT_PROGRESS_DIR 覆盖）：

- analysis_progress.json   本轮快照（原子写，面板读它拿阶段/耗时/正文尾部）
- analysis_progress.jsonl  增量分片（面板按 offset 增量读，支持拼接）
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_ENABLED_ENV = "PA_AGENT_PROGRESS_SINK"
_DIR_ENV = "PA_AGENT_PROGRESS_DIR"
_MAX_CHARS_ENV = "PA_AGENT_PROGRESS_MAX_CHARS"

_QUEUE_MAX = 8192
_FLUSH_S = 0.4
_MAX_CHARS = 60000
_ROTATE_BYTES = 8 * 1024 * 1024

SNAPSHOT_NAME = "analysis_progress.json"
LIVE_NAME = "analysis_progress.jsonl"

_STAGES = ("stage1", "stage2")
_KINDS = ("reasoning", "content")
_STOP = "__stop__"


def _env_flag(name: str) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _max_chars() -> int:
    try:
        value = int(str(os.environ.get(_MAX_CHARS_ENV, "") or _MAX_CHARS))
    except (TypeError, ValueError):
        return _MAX_CHARS
    return max(1000, value)


def enabled() -> bool:
    """是否启用旁路（读环境变量，永不抛）。"""
    try:
        return _env_flag(_ENABLED_ENV)
    except Exception:  # noqa: BLE001 - 旁路不许影响主链路
        return False


def default_dir() -> Path:
    raw = str(os.environ.get(_DIR_ENV, "") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / "logs" / "progress"


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _ignore(_chunk: Any = None) -> None:
    return None


class _NullSession:
    """关闭态的空会话：所有方法空操作。"""

    enabled = False
    round_id = ""

    def stage(self, name: str) -> Callable[[str], None]:
        return _ignore

    def content(self, name: str) -> Callable[[str], None]:
        return _ignore

    def close(self, state: str = "ok") -> None:
        return None


class _RoundSession:
    """一轮分析的进度会话：回调只入队，落盘在后台线程。"""

    enabled = True

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        bars: int,
        log_dir: Path,
    ) -> None:
        self.round_id = uuid.uuid4().hex[:12]
        self._symbol = str(symbol or "")
        self._timeframe = str(timeframe or "")
        self._bars = int(bars or 0)
        self._dir = log_dir
        self._snap_path = log_dir / SNAPSHOT_NAME
        self._live_path = log_dir / LIVE_NAME

        self._q: "queue.Queue[tuple]" = queue.Queue(maxsize=_QUEUE_MAX)
        self._limit = _max_chars()
        self._lock = threading.Lock()

        self._name = {s: {k: [] for k in _KINDS} for s in _STAGES}
        self._chars = {s: {k: 0 for k in _KINDS} for s in _STAGES}
        self._truncated = {s: {k: False for k in _KINDS} for s in _STAGES}
        self._live = {s: {k: [] for k in _KINDS} for s in _STAGES}
        self._stage = ""
        self._stage_t0 = 0.0
        self._started = time.time()
        self._started_iso = _now_iso()
        self._state = "running"
        self._dropped = 0
        self._errors = 0

        self._thread = threading.Thread(
            target=self._run, name="pa-progress-sink", daemon=True
        )
        self._thread.start()

    # ── 回调（由 orchestrator 在分析线程里同步调用）───────────────────────────

    def stage(self, name: str) -> Callable[[str], None]:
        stage = name if name in _STAGES else "stage1"

        def _cb(chunk: Any = None) -> None:
            self._touch(stage)
            text = chunk if isinstance(chunk, str) else str(chunk or "")
            if text:
                self._push(stage, "reasoning", text)

        return _cb

    def content(self, name: str) -> Callable[[str], None]:
        stage = name if name in _STAGES else "stage1"

        def _cb(chunk: Any = None) -> None:
            self._touch(stage)
            text = chunk if isinstance(chunk, str) else str(chunk or "")
            if text:
                self._push(stage, "content", text)

        return _cb

    def _touch(self, stage: str) -> None:
        try:
            with self._lock:
                if self._stage != stage:
                    self._stage = stage
                    self._stage_t0 = time.time()
        except Exception:  # noqa: BLE001
            self._errors += 1

    def _push(self, stage: str, kind: str, text: str) -> None:
        try:
            self._q.put_nowait((stage, kind, text))
        except Exception:  # noqa: BLE001 - 队满/关闭都只丢弃
            self._dropped += 1

    # ── 后台线程 ──────────────────────────────────────────────────────────────

    def _run(self) -> None:
        last = 0.0
        while True:
            try:
                item = self._q.get()
            except Exception:  # noqa: BLE001
                return
            if item and item[0] == _STOP:
                self._flush()
                return
            self._apply(item)
            now = time.monotonic()
            if now - last >= _FLUSH_S:
                self._flush()
                last = now

    def _apply(self, item: tuple) -> None:
        try:
            stage, kind, text = item
            with self._lock:
                if self._chars[stage][kind] < self._limit:
                    room = self._limit - self._chars[stage][kind]
                    piece = text[:room]
                    self._name[stage][kind].append(piece)
                    self._live[stage][kind].append(piece)
                    self._chars[stage][kind] += len(piece)
                    if len(piece) < len(text):
                        self._truncated[stage][kind] = True
                else:
                    self._truncated[stage][kind] = True
        except Exception:  # noqa: BLE001
            self._errors += 1

    def _snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            snap = {
                "enabled": True,
                "round": self.round_id,
                "symbol": self._symbol,
                "timeframe": self._timeframe,
                "bars": self._bars,
                "started_at": self._started_iso,
                "ts": _now_iso(),
                "elapsed_s": round(max(0.0, now - self._started), 1),
                "state": self._state,
                "stage": self._stage,
                "stage_elapsed_s": (
                    round(max(0.0, now - self._stage_t0), 1) if self._stage_t0 else 0.0
                ),
                "dropped": self._dropped,
                "errors": self._errors,
                "limit_chars": self._limit,
                "stages": {
                    s: {
                        "reasoning_chars": self._chars[s]["reasoning"],
                        "content_chars": self._chars[s]["content"],
                        "truncated": (
                            self._truncated[s]["reasoning"]
                            or self._truncated[s]["content"]
                        ),
                    }
                    for s in _STAGES
                },
                "reasoning": {s: "".join(self._name[s]["reasoning"]) for s in _STAGES},
                "content": {s: "".join(self._name[s]["content"]) for s in _STAGES},
            }
        return snap

    def _flush(self) -> None:
        try:
            snap = self._snapshot()
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            live = {s: {k: "".join(self._live[s][k]) for k in _KINDS} for s in _STAGES}
            for s in _STAGES:
                for k in _KINDS:
                    self._live[s][k] = []
        self._write_snapshot(snap)
        self._append_live(live, snap)

    def _write_snapshot(self, snap: dict) -> None:
        try:
            payload = json.dumps(snap, ensure_ascii=False, separators=(",", ":"))
            tmp = self._snap_path.with_name(
                self._snap_path.name
                + "."
                + str(os.getpid())
                + "."
                + uuid.uuid4().hex[:8]
                + ".tmp"
            )
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._snap_path)
        except Exception:  # noqa: BLE001
            self._errors += 1

    def _append_live(self, live: dict, snap: dict) -> None:
        try:
            lines: list[str] = []
            for s in _STAGES:
                for k in _KINDS:
                    piece = live[s][k]
                    if not piece:
                        continue
                    row = {
                        "ts": snap["ts"],
                        "round": snap["round"],
                        "stage": s,
                        "kind": k,
                        "text": piece,
                    }
                    lines.append(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    )
            if not lines:
                return
            self._rotate_live()
            with self._live_path.open("a", encoding="utf-8") as fh:
                fh.write(chr(10).join(lines) + chr(10))
        except Exception:  # noqa: BLE001
            self._errors += 1

    def _rotate_live(self) -> None:
        try:
            if not self._live_path.exists():
                return
            if self._live_path.stat().st_size <= _ROTATE_BYTES:
                return
            old = self._live_path.with_name(self._live_path.name + ".1")
            os.replace(self._live_path, old)
        except Exception:  # noqa: BLE001
            pass

    # ── 收尾 ──────────────────────────────────────────────────────────────────

    def close(self, state: str = "ok") -> None:
        """标记终态并让后台线程把剩余分片写完（幂等、永不抛）。"""
        try:
            with self._lock:
                if self._state == "running":
                    self._state = str(state or "ok")
            try:
                self._q.put_nowait((_STOP,))
            except Exception:  # noqa: BLE001 - 队满时带超时重试
                try:
                    self._q.put((_STOP,), timeout=5.0)
                except Exception:  # noqa: BLE001
                    self._flush()
                    return
            self._thread.join(timeout=3.0)
        except Exception:  # noqa: BLE001
            pass


def begin_round(
    symbol: str = "",
    timeframe: str = "",
    bars: int = 0,
    *,
    log_dir: str | Path | None = None,
) -> Any:
    """开一轮进度会话；未启用或任何失败都返回空会话（永不抛）。"""
    if not enabled():
        return _NullSession()
    try:
        target = Path(log_dir) if log_dir else default_dir()
        target.mkdir(parents=True, exist_ok=True)
        session = _RoundSession(symbol, timeframe, bars, target)
        session._flush()
        return session
    except Exception:  # noqa: BLE001
        return _NullSession()
