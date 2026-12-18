"""母单附带保护单（attachAlgoOrds，A 方案）与补偿快轮询（C 方案）的回归。

2026-11-19 需求：成交到挂上保护单之间不能有裸奔窗口。
- A：限价/市价母单把**止损**随母单一并提交，成交瞬间由交易所激活；
  计划委托（trigger）不支持，仍走成交后补挂。
  2026-11-20 收窄：本账户是 OKX 带单账户（lead trader），一次附带多条 TP
  必被 51078 拒，于是 attach 只带止损，TP1/TP2 仍由成交后补挂（补挂链路有
  价位 + 张数幂等，不会叠单）。
- C：最近 15 分钟有待办单时，补偿检查从 120 秒收紧到 5 秒。

全部离线，用假 ``_request`` 截获请求体，不发任何网络。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader
from pa_agent.trading.common import (
    PROTECT_STOP_LOSS,
    PROTECT_TAKE_PROFIT_1,
    PROTECT_TAKE_PROFIT_2,
    ProtectionOrder,
    TradeResult,
)
from pa_agent.trading.okx_trader import OKXTrader


def _okx(ct_val: float = 0.1) -> OKXTrader:
    client = OKXTrader(
        api_key="k", api_secret="s", passphrase="p", market_type="futures", leverage=10
    )
    client._instrument_rules = lambda inst_id, inst_type=None: {  # type: ignore[assignment]
        "tick": 0.01,
        "ct_val": ct_val,
        "ct_mult": 1.0,
        "step": 0.01,
        "min_qty": 0.01,
    }
    client._is_long_short_mode = lambda: False  # type: ignore[assignment]
    client._order_fill_info = lambda inst, oid, retries=3: {  # type: ignore[assignment]
        "state": "live",
        "fill_sz": 0.0,
        "avg_px": 0.0,
    }
    return client


def _legs(qty: float = 0.2) -> list[tuple[str, float, float]]:
    return [
        (PROTECT_STOP_LOSS, 1940.0, qty),
        (PROTECT_TAKE_PROFIT_1, 2040.0, qty / 2),
        (PROTECT_TAKE_PROFIT_2, 2080.0, qty / 2),
    ]


# ── A. _build_attach_orders ──────────────────────────────────────────────────


def test_attach_stop_loss_omits_sz_so_it_covers_the_whole_order() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    built = client._build_attach_orders(
        contracts=2.0, tick=0.01, rules=rules,
        legs=[(PROTECT_STOP_LOSS, 1940.004, 0.2)],
    )
    assert built == [{"slTriggerPx": "1940", "slOrdPx": "-1"}]


def test_attach_carries_only_the_stop_loss() -> None:
    """2026-11-20：带单账户 51078，attach 只带止损，止盈留给成交后补挂。"""
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    built = client._build_attach_orders(
        contracts=2.0, tick=0.01, rules=rules, legs=_legs(),
    )
    assert built == [{"slTriggerPx": "1940", "slOrdPx": "-1"}]


def test_attach_with_only_take_profits_produces_nothing() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    built = client._build_attach_orders(
        contracts=2.0, tick=0.01, rules=rules,
        legs=[(PROTECT_TAKE_PROFIT_1, 2040.0, 0.2)],
    )
    # 止盈一律不随母单附带 → 没有止损腿时 attach 为空，成交后仍走补挂
    assert built == []


def test_attach_partial_take_profit_is_left_to_the_fill_path() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    built = client._build_attach_orders(
        contracts=2.0, tick=0.01, rules=rules,
        legs=[(PROTECT_TAKE_PROFIT_1, 2040.0, 0.1)],
    )
    # 半仓止盈更不能靠 attach：省略 sz 会变全平，带 sz 又会被 51078 拒。
    assert built == []


def test_attach_take_profit_sizes_are_never_converted() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    built = client._build_attach_orders(
        contracts=3.0, tick=0.01, rules=rules,
        legs=[
            (PROTECT_TAKE_PROFIT_1, 2040.0, 0.1),
            (PROTECT_TAKE_PROFIT_2, 2080.0, 0.1),
        ],
    )
    # 张数换算整段删除：不管能不能整除，止盈都不进 attachAlgoOrds。
    assert built == []


def test_attach_skips_take_profits_when_the_sizes_cannot_be_split() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    # 两条止盈各要全量（2 张），尾差算成 0 张 → 整组放弃止盈，只留止损
    built = client._build_attach_orders(
        contracts=2.0, tick=0.01, rules=rules,
        legs=[
            (PROTECT_STOP_LOSS, 1900.0, 0.2),
            (PROTECT_TAKE_PROFIT_1, 2040.0, 0.2),
            (PROTECT_TAKE_PROFIT_2, 2080.0, 0.2),
        ],
    )
    assert built == [{"slTriggerPx": "1900", "slOrdPx": "-1"}]


def test_attach_returns_empty_without_any_usable_leg() -> None:
    client = _okx()
    rules = client._instrument_rules("ETH-USDT-SWAP")
    assert client._build_attach_orders(contracts=2.0, tick=0.01, rules=rules, legs=[]) == []
    assert (
        client._build_attach_orders(
            contracts=2.0, tick=0.01, rules=rules,
            legs=[(PROTECT_STOP_LOSS, 0.0, 0.2)],
        )
        == []
    )


# ── B. place_order 把 attach 放进请求体（并且失败不连累下单） ────────────────


def _attach_sender(reject_first: bool = False):
    sent: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []

    def _fake_request(method, path, params=None, body=None, *, signed=True):
        sent.append({"method": method, "path": path, "body": dict(body or {})})
        if method == "POST" and path == "/api/v5/trade/order":
            posts.append(dict(body or {}))
            if reject_first and len(posts) == 1:
                return {
                    "code": "1",
                    "msg": "All operations failed",
                    "data": [{"sCode": "51083", "sMsg": "TP sz error"}],
                }, ""
            return {"code": "0", "data": [{"ordId": "OID-1", "sCode": "0"}]}, ""
        return {"code": "0", "data": [{}]}, ""

    return _fake_request, sent, posts


def test_place_order_sends_attach_algo_ords_without_losing_the_order() -> None:
    client = _okx()
    fake, sent, posts = _attach_sender()
    client._request = fake  # type: ignore[assignment]

    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "limit", quantity=0.2, price=2000.0,
        attach_legs=_legs(),
    )

    assert result.ok is True
    # 只附带止损：带单账户 51078 不允许一次带多条 TP
    assert result.raw.get("attach_sent") == 1
    body = posts[0]
    assert body["attachAlgoOrds"] == [{"slTriggerPx": "1940", "slOrdPx": "-1"}]


def test_attach_rejection_is_retried_without_the_field() -> None:
    client = _okx()
    fake, sent, posts = _attach_sender(reject_first=True)
    client._request = fake  # type: ignore[assignment]

    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "limit", quantity=0.2, price=2000.0,
        attach_legs=_legs(),
    )

    assert result.ok is True, "attach 被拒不能连累下单本身"
    assert result.raw.get("attach_sent") == 0
    assert len(posts) == 2
    assert "attachAlgoOrds" in posts[0]
    assert "attachAlgoOrds" not in posts[1]


def test_explicit_exchange_rejection_is_retried_without_attach() -> None:
    """OKX 明确回 code!=0 时 _request 返回 (None, "OKX 错误 ...")。

    这是「确定没下出去」，必须去掉 attach 重发；否则一笔正常交易会
    因为 attach 的一条腿不合法而整笔丢掉（模拟盘实测 51046）。
    """
    client = _okx()
    posts: list[dict[str, Any]] = []

    def _fake_request(method, path, params=None, body=None, *, signed=True):
        if method == "POST" and path == "/api/v5/trade/order":
            posts.append(dict(body or {}))
            if len(posts) == 1:
                return None, (
                    "OKX 错误 1 All operations failed 51046: "
                    "Your TP price should be higher than the primary order price."
                )
            return {"code": "0", "data": [{"ordId": "OID-2", "sCode": "0"}]}, ""
        return {"code": "0", "data": [{}]}, ""

    client._request = _fake_request  # type: ignore[assignment]
    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "limit", quantity=0.2, price=2000.0,
        attach_legs=_legs(),
    )

    assert result.ok is True
    assert result.raw.get("attach_sent") == 0
    assert len(posts) == 2
    assert "attachAlgoOrds" in posts[0]
    assert "attachAlgoOrds" not in posts[1]


def test_network_failure_is_never_mistaken_for_a_rejection() -> None:
    client = _okx()
    posts: list[dict[str, Any]] = []

    def _fake_request(method, path, params=None, body=None, *, signed=True):
        if method == "POST" and path == "/api/v5/trade/order":
            posts.append(dict(body or {}))
            return None, "OKX 请求失败: timeout —— 请检查网络或代理设置"
        return {"code": "0", "data": [{}]}, ""

    client._request = _fake_request  # type: ignore[assignment]
    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "limit", quantity=0.2, price=2000.0,
        attach_legs=_legs(),
    )

    assert result.ok is False
    assert len(posts) == 1, "网络失败状态未知，重发可能重复下单"


def test_unknown_post_state_is_never_retried() -> None:
    client = _okx()
    calls: list[dict[str, Any]] = []

    def _fake_request(method, path, params=None, body=None, *, signed=True):
        if method == "POST" and path == "/api/v5/trade/order":
            calls.append(dict(body or {}))
            return None, "timed out"
        return {"code": "0", "data": [{}]}, ""

    client._request = _fake_request  # type: ignore[assignment]
    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "limit", quantity=0.2, price=2000.0,
        attach_legs=_legs(),
    )

    assert result.ok is False
    assert len(calls) == 1, "状态未知时重发可能重复下单"


def test_trigger_orders_never_carry_attach_algo_ords() -> None:
    client = _okx()
    fake, sent, posts = _attach_sender()
    client._request = fake  # type: ignore[assignment]

    result = client.place_order(
        "ETH-USDT-SWAP", "buy", "trigger", quantity=0.2, price=2000.0,
        trigger_price=1990.0, attach_legs=_legs(),
    )

    assert result.ok is True
    assert result.raw.get("pending") is True
    algo_posts = [item for item in sent if item["path"] == "/api/v5/trade/order-algo"]
    assert len(algo_posts) == 1
    assert "attachAlgoOrds" not in algo_posts[0]["body"]
    assert posts == []

# ── C. AutoTrader：Gate 10 把 attach 计划传给 okx，成交后不重复补挂 ─────────


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "auto_orders.jsonl"


def _opts(log_path: Path, **overrides: Any) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "enabled": True,
        "dry_run": False,
        "min_confidence": 60,
        "max_notional_usdt": 100.0,
        "max_daily_orders": 0,
        "require_stop_loss": True,
        "market_type": "futures",
        "margin_mode": "cross",
        "leverage": 10,
        "log_path": str(log_path),
    }
    opts.update(overrides)
    return opts


def _decision(**overrides: Any) -> dict[str, Any]:
    dec: dict[str, Any] = {
        "trade_confidence": 80,
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 2000.0,
        "stop_loss_price": 1990.0,
        "take_profit_price": 2010.0,
        "take_profit_price_2": 2020.0,
    }
    dec.update(overrides)
    return dec


class _EntryClient:
    """记录下单与补挂参数；attach 只带止损，止盈仍要补挂。"""

    def __init__(self, *, attach_sent: int = 3, filled: bool = True, venue: str = "okx") -> None:
        self.orders: list[dict[str, Any]] = []
        self.protections: list[dict[str, Any]] = []
        self._attach_sent = attach_sent
        self._filled = filled
        self._venue = venue

    def place_order(self, symbol: str, side: str, order_type: str, **kwargs: Any) -> TradeResult:
        self.orders.append({"symbol": symbol, "side": side, "order_type": order_type, **kwargs})
        raw = {"attach_sent": self._attach_sent} if self._attach_sent else {}
        return TradeResult(
            ok=True,
            venue=self._venue,
            order_id="ENTRY-1",
            symbol=symbol,
            side=side,
            order_type=order_type,
            qty=0.05,
            price=2000.0,
            filled=self._filled,
            message="ok",
            raw=raw,
            market_type="futures",
            leverage=10,
        )

    def place_protections(self, symbol: str, **kwargs: Any) -> list:
        self.protections.append({"symbol": symbol, **kwargs})
        return []


def test_gate_ten_passes_the_attach_plan_for_okx_futures(log_path: Path) -> None:
    trader = AutoTrader(_opts(log_path), venue="okx")
    client = _EntryClient(attach_sent=3, filled=True)
    trader._trader = client

    out = trader.evaluate(_decision(), symbol="ETH-USDT-SWAP", timeframe="30m", last_price=2000.0)

    assert out.executed is True
    legs = client.orders[0].get("attach_legs")
    assert legs and [leg[0] for leg in legs] == [
        PROTECT_STOP_LOSS, PROTECT_TAKE_PROFIT_1, PROTECT_TAKE_PROFIT_2
    ]
    # attach 只带止损 → 止盈仍必须走一次补挂（幂等路径，不撤不重建）
    assert len(client.protections) == 1
    placed = client.protections[0]["plans"]
    assert [p[0] for p in placed] == [PROTECT_TAKE_PROFIT_1, PROTECT_TAKE_PROFIT_2], (
        "止损已随母单附带，补挂不能再挂一条固定张数止损 —— 否则一仓两个止损，"
        "下一次重建时两条会被一起撤掉（2026-12-15 实盘）"
    )
    assert out.result is not None
    assert [p.kind for p in out.result.protections] == [
        PROTECT_STOP_LOSS, PROTECT_TAKE_PROFIT_1, PROTECT_TAKE_PROFIT_2
    ]
    record = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["attach_sent"] == 3
    assert record["protections"][0]["ok"] is True


def test_filled_without_attach_still_places_protections(log_path: Path) -> None:
    trader = AutoTrader(_opts(log_path), venue="okx")
    client = _EntryClient(attach_sent=0, filled=True)
    trader._trader = client

    trader.evaluate(_decision(), symbol="ETH-USDT-SWAP", timeframe="30m", last_price=2000.0)

    assert len(client.protections) == 1, "没有 attach 时必须走成交后补挂"


def test_pending_limit_records_the_attach_count(log_path: Path) -> None:
    trader = AutoTrader(_opts(log_path), venue="okx")
    client = _EntryClient(attach_sent=3, filled=False)
    trader._trader = client

    out = trader.evaluate(_decision(), symbol="ETH-USDT-SWAP", timeframe="30m", last_price=2000.0)

    assert out.reason == "pending-fill"
    record = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["pending_fill"] is True
    assert record["attach_sent"] == 3
    assert client.protections == []


def test_binance_never_receives_attach_legs(log_path: Path) -> None:
    trader = AutoTrader(_opts(log_path), venue="binance")
    client = _EntryClient(attach_sent=0, filled=True, venue="binance")
    trader._trader = client

    trader.evaluate(_decision(), symbol="ETHUSDT", timeframe="30m", last_price=2000.0)

    assert "attach_legs" not in client.orders[0]


# ── D. C 方案：待补挂记录的扫描缓存与快轮询窗口 ────────────────────────────


def _write_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _pending_record(*, ts: str, order_id: str = "1") -> dict[str, Any]:
    return {"kind": "entry", "order_id": order_id, "pending_fill": True, "ts": ts}


def test_pending_scan_reuses_the_cache_until_the_log_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "auto_orders.jsonl"
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    _write_record(log, _pending_record(ts=ts))
    trader = AutoTrader(_opts(log), venue="okx")

    calls = {"n": 0}
    original = Path.read_text

    def counting(self: Path, *args: Any, **kwargs: Any) -> str:
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)

    first = trader._last_pending_trigger()
    second = trader._last_pending_trigger()
    assert first == second and first is not None
    assert calls["n"] == 1, "文件没变时不该重复解析（5 秒一轮的提速前提）"

    _write_record(
        log,
        {"kind": "trigger-resumed", "order_id": "1", "status": "resumed", "fill_confirmed": True},
    )
    assert trader._last_pending_trigger() is None
    assert calls["n"] == 2, "追加后必须重新扫描"


def test_pending_watch_only_covers_recent_orders(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    now = datetime.now(timezone.utc)
    fresh = now.astimezone().isoformat(timespec="seconds")
    _write_record(log, _pending_record(ts=fresh))
    trader = AutoTrader(_opts(log), venue="okx")
    assert trader.pending_watch_active() is True

    old = (now - timedelta(hours=2)).astimezone().isoformat(timespec="seconds")
    log.write_text(json.dumps(_pending_record(ts=old)) + "\n", encoding="utf-8")
    assert trader.pending_watch_active() is False


def test_pending_scan_sees_a_rewrite_that_keeps_size_and_mtime(tmp_path: Path) -> None:
    """缓存键必须能识别「同长度、同 mtime」的改写。

    Windows 的 mtime 只有毫秒分辨率，同一毫秒内把记录改写成同样长度时，
    (mtime_ns, size) 完全不变；只靠它会让缓存把「2 小时前」的结果当成
    「刚挂上」返回，补偿链路于是永远不补挂。
    """
    log = tmp_path / "auto_orders.jsonl"
    now = datetime.now(timezone.utc)
    _write_record(log, _pending_record(ts=now.astimezone().isoformat(timespec="seconds")))
    trader = AutoTrader(_opts(log), venue="okx")
    assert trader.pending_watch_active() is True

    before = log.stat()
    old = (now - timedelta(hours=2)).astimezone().isoformat(timespec="seconds")
    log.write_text(json.dumps(_pending_record(ts=old)) + "\n", encoding="utf-8")
    os.utime(log, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = log.stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size), (
        "用例前提：改写后 size 与 mtime 都没变"
    )
    assert trader.pending_watch_active() is False


def test_pending_watch_is_false_when_nothing_is_pending(tmp_path: Path) -> None:
    log = tmp_path / "auto_orders.jsonl"
    trader = AutoTrader(_opts(log), venue="okx")
    assert trader.pending_watch_active() is False


# ── E. 补挂不得与 attach 止损叠成两条 ──────────────────────────────────────


class _ResumeAttachClient:
    """限价单成交后补挂：记录补挂请求，返回每条腿的结果。"""

    def __init__(self, *, qty: float = 0.05) -> None:
        self.protections: list[dict[str, Any]] = []
        self._qty = qty

    def list_positions(self):
        return True, "ok", [
            {
                "symbol": "ETH-USDT-SWAP",
                "position_side": "long",
                "size": self._qty,
                "entry_price": 2000.0,
                "margin_mode": "cross",
            }
        ]

    def _order_fill_info(self, inst_id: str, ord_id: str, *, retries: int = 3):
        return {"state": "filled", "fill_sz": self._qty, "avg_px": 2000.0}

    def place_protections(self, symbol, *, position_side, plans, **kwargs: Any):
        self.protections.append({"symbol": symbol, "plans": list(plans)})
        return [
            ProtectionOrder(
                kind=kind, ok=True, trigger_price=price, qty=qty, message="ok"
            )
            for kind, price, qty, _problem in plans
        ]


def _write_pending_fill(log_path: Path, **overrides: Any) -> None:
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    record = {
        "ts": ts,
        "venue": "okx",
        "symbol": "ETHUSDT",
        "order_id": "ENTRY-ATTACH",
        "pending_fill": True,
        "trigger_price": 2000.0,
        "side": "buy",
        "position_side": "long",
        "qty": 0.05,
        "protection_plan": [
            {"kind": PROTECT_STOP_LOSS, "trigger_price": 1990.0, "qty": 0.05, "problem": ""},
            {"kind": PROTECT_TAKE_PROFIT_1, "trigger_price": 2010.0, "qty": 0.03, "problem": ""},
            {"kind": PROTECT_TAKE_PROFIT_2, "trigger_price": 2020.0, "qty": 0.02, "problem": ""},
        ],
    }
    record.update(overrides)
    log_path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


def test_resume_does_not_duplicate_the_attached_stop(tmp_path: Path) -> None:
    """2026-12-15 实盘：attach 止损与补挂止损同时挂在同一个仓上。

    限价单下单时带了 attachAlgoOrds 止损（attach_sent>0），成交后补偿链路
    又按 protection_plan 补挂了一条固定张数止损 —— 一仓两个止损，而且
    ``place_protections`` 见两条同向止损会判成价位不匹配、把两条一起撤掉
    再重挂，中间留出无保护窗口。attach 已由交易所激活，补挂只补止盈。
    """
    _write_pending_fill(tmp_path / "auto_orders.jsonl", attach_sent=1)
    trader = AutoTrader(_opts(tmp_path / "auto_orders.jsonl"), venue="okx")
    client = _ResumeAttachClient()
    trader._trader = client

    handled, _message = trader.resume_pending_trigger()

    assert handled is True
    assert client.protections, "止盈腿仍必须补挂"
    placed = client.protections[0]["plans"]
    assert [p[0] for p in placed] == [PROTECT_TAKE_PROFIT_1, PROTECT_TAKE_PROFIT_2]
    assert PROTECT_STOP_LOSS not in [p[0] for p in placed], (
        "attach 止损已在交易所侧生效，补挂它只会多出一条重复止损"
    )


def test_resume_without_attach_still_places_the_stop(tmp_path: Path) -> None:
    """没有 attach 的记录必须照常补挂止损，别把保护一起省掉。"""
    _write_pending_fill(tmp_path / "auto_orders.jsonl")
    trader = AutoTrader(_opts(tmp_path / "auto_orders.jsonl"), venue="okx")
    client = _ResumeAttachClient()
    trader._trader = client

    handled, _message = trader.resume_pending_trigger()

    assert handled is True
    placed = client.protections[0]["plans"]
    assert [p[0] for p in placed] == [
        PROTECT_STOP_LOSS,
        PROTECT_TAKE_PROFIT_1,
        PROTECT_TAKE_PROFIT_2,
    ]