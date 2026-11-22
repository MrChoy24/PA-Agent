"""同向未成交挂单去重（撤旧挂新）的回归。

2026-11-21 线上实测：19:05 与 19:34 两轮分析各挂一笔 buy long 限价单
（1635.08 / 1632.63，价差 0.15%，各 200 USDT = max_notional 上限），
合计名义 400 USDT；Gate 链原来只有「同向持仓拦截」，没有「同向挂单去重」，
价格跌到 1635 附近两笔会接连成交，仓位与名义直接翻倍。

全部离线：假客户端截获 place_order / list_open_orders / cancel_order，
不发任何网络。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pa_agent.trading.auto_trader import AutoTrader
from pa_agent.trading.common import TradeResult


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
        "entry_price": 1632.0,
        "stop_loss_price": 1620.0,
        "take_profit_price": 1650.0,
        "take_profit_price_2": 1660.0,
    }
    dec.update(overrides)
    return dec


def _write(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _pending_record(order_id: str = "OLD-1") -> dict[str, Any]:
    return {
        "ts": "2026-11-21T19:05:58+08:00",
        "venue": "okx",
        "symbol": "ETHUSDT",
        "dry_run": False,
        "executed": True,
        "reason": "pending-fill",
        "order_id": order_id,
        "side": "buy",
        "order_type": "limit",
        "qty": 0.122,
        "price": 1635.08,
        "pending_fill": True,
        "position_side": "long",
        "protection_plan": [
            {"kind": "stop_loss", "trigger_price": 1620.0, "qty": 0.122, "problem": ""}
        ],
    }


def _row(
    ord_id: str = "OLD-1",
    *,
    side: str = "buy",
    pos_side: str = "long",
    px: str = "1635.08",
    filled: str = "0",
    reduce_only: str = "false",
) -> dict[str, str]:
    return {
        "ordId": ord_id,
        "side": side,
        "posSide": pos_side,
        "px": px,
        "accFillSz": filled,
        "reduceOnly": reduce_only,
        "state": "live",
    }


class _Client:
    """假交易所客户端：只实现去重链路要用的四个方法。"""

    def __init__(
        self,
        rows: list[dict[str, str]] | None = None,
        *,
        list_fail_times: int = 0,
        cancel_ok: bool = True,
    ) -> None:
        self.rows = list(rows or [])
        self.list_fail_times = list_fail_times
        self.cancel_ok = cancel_ok
        self.list_calls = 0
        self.cancelled: list[str] = []
        self.orders: list[dict[str, Any]] = []
        self.protections: list[dict[str, Any]] = []

    def list_open_orders(self, symbol: str = "") -> TradeResult:
        self.list_calls += 1
        if self.list_calls <= self.list_fail_times:
            return TradeResult(
                ok=False, venue="okx", symbol=symbol, message="查询失败：网络抖动"
            )
        return TradeResult(
            ok=True,
            venue="okx",
            symbol=symbol,
            message="未成交订单",
            raw={"orders": list(self.rows)},
        )

    def cancel_order(self, symbol: str, order_id: str) -> TradeResult:
        if not self.cancel_ok:
            return TradeResult(
                ok=False,
                venue="okx",
                symbol=symbol,
                order_id=order_id,
                message="OKX 撤单被拒 51400: Order cancellation is not allowed",
            )
        self.cancelled.append(order_id)
        return TradeResult(
            ok=True, venue="okx", symbol=symbol, order_id=order_id, message="撤单成功"
        )

    def place_order(
        self, symbol: str, side: str, order_type: str, **kwargs: Any
    ) -> TradeResult:
        self.orders.append(
            {"symbol": symbol, "side": side, "order_type": order_type, **kwargs}
        )
        return TradeResult(
            ok=True,
            venue="okx",
            order_id="NEW-1",
            symbol=symbol,
            side=side,
            order_type=order_type,
            qty=0.061,
            price=1632.0,
            filled=False,
            message="限价单已挂出",
            raw={},
            market_type="futures",
            leverage=10,
        )

    def place_protections(self, symbol: str, **kwargs: Any) -> list:
        self.protections.append({"symbol": symbol, **kwargs})
        return []


def _run(log_path: Path, client: _Client, **overrides: Any):
    trader = AutoTrader(_opts(log_path, **overrides), venue="okx")
    trader._trader = client
    out = trader.evaluate(
        _decision(), symbol="ETHUSDT", timeframe="30m", last_price=1632.0
    )
    return trader, out


def _last_record(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8").strip().splitlines()
    return json.loads(text[-1])


def _pending_ids(trader: AutoTrader) -> set[str]:
    return {str(item.get("order_id") or "") for item in trader._pending_triggers()}


def test_same_side_pending_is_cancelled_before_the_new_order(log_path: Path) -> None:
    _write(log_path, _pending_record("OLD-1"))
    client = _Client([_row("OLD-1")])

    trader, out = _run(log_path, client)

    assert client.cancelled == ["OLD-1"], "同向未成交旧单必须先撤掉"
    assert len(client.orders) == 1, "撤旧之后仍要挂新单"
    assert out.executed is True
    record = _last_record(log_path)
    assert record["superseded_orders"] == ["OLD-1"]
    # 被撤的旧单要结案，补偿链路不能再盯着它
    assert "OLD-1" not in _pending_ids(trader)
    assert "NEW-1" in _pending_ids(trader)


def test_opposite_side_pending_is_untouched(log_path: Path) -> None:
    client = _Client([_row("SHORT-1", side="sell", pos_side="short", px="1700")])

    _, out = _run(log_path, client)

    assert client.cancelled == []
    assert out.executed is True


def test_reduce_only_pending_is_untouched(log_path: Path) -> None:
    client = _Client([_row("EXIT-1", reduce_only="true")])

    _, out = _run(log_path, client)

    assert client.cancelled == [], "只平仓单不是开仓意图，撤了会让仓位失去保护"
    assert out.executed is True


def test_pos_side_mismatch_is_untouched(log_path: Path) -> None:
    client = _Client([_row("SHORT-2", pos_side="short")])

    _, _out = _run(log_path, client)

    assert client.cancelled == []


def test_partially_filled_pending_is_never_cancelled(log_path: Path) -> None:
    client = _Client([_row("PART-1", filled="0.5")])

    _, out = _run(log_path, client)

    assert client.cancelled == [], "部分成交的撤掉会留下没人管的裸仓"
    assert out.executed is True


def test_cancel_failure_aborts_the_new_order(log_path: Path) -> None:
    _write(log_path, _pending_record("OLD-1"))
    client = _Client([_row("OLD-1")], cancel_ok=False)

    _, out = _run(log_path, client)

    assert out.executed is False
    assert out.reason.startswith("pending-dedupe"), out.reason
    assert client.orders == [], "撤不掉旧单就不能再挂新单（名义会翻倍）"


def test_query_failure_aborts_the_new_order(log_path: Path) -> None:
    client = _Client([_row("OLD-1")], list_fail_times=2)

    _, out = _run(log_path, client)

    assert client.list_calls == 2, "查询失败要重试一次"
    assert out.executed is False
    assert out.reason.startswith("pending-dedupe"), out.reason
    assert client.orders == []


def test_query_retry_recovers_on_the_second_attempt(log_path: Path) -> None:
    client = _Client([_row("OLD-1")], list_fail_times=1)

    _, out = _run(log_path, client)

    assert client.list_calls == 2
    assert client.cancelled == ["OLD-1"]
    assert out.executed is True


def test_dedupe_can_be_disabled(log_path: Path) -> None:
    client = _Client([_row("OLD-1")])

    _, out = _run(log_path, client, dedupe_pending_orders=False)

    assert client.list_calls == 0
    assert client.cancelled == []
    assert out.executed is True


def test_superseded_record_closes_the_pending_entry(log_path: Path) -> None:
    _write(log_path, _pending_record("OLD-9"))
    trader = AutoTrader(_opts(log_path), venue="okx")
    assert "OLD-9" in _pending_ids(trader)

    trader._mark_order_superseded("OLD-9", "ETHUSDT", {"px": "1635.08"})

    assert "OLD-9" not in _pending_ids(trader)
    record = _last_record(log_path)
    assert record["status"] == "order-closed"
    assert record["superseded"] is True
    assert record["fill_confirmed"] is False