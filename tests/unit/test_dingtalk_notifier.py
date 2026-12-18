"""Unit tests for DingTalk order notifications (pure unit, no network)."""
from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import pytest

from pa_agent.config.settings import Settings
from pa_agent.notify import dingtalk_notifier as dt
from pa_agent.notify.dingtalk_notifier import (
    dingtalk_is_active,
    send_markdown,
    send_order_signal,
    send_test_message,
    send_text,
)

_WEBHOOK = "https://oapi.dingtalk.com/robot/send?access_token=test-token"
_SECRET = "SECtestsecret"


class _DingTalkSection:
    """Stand-in for ``Settings.dingtalk`` (field does not exist yet upstream)."""

    def __init__(self, **kwargs: Any) -> None:
        self.enabled = kwargs.get("enabled", True)
        self.webhook_url = kwargs.get("webhook_url", _WEBHOOK)
        self.secret = kwargs.get("secret", "")
        self.at_mobiles = kwargs.get("at_mobiles", [])
        self.at_all = kwargs.get("at_all", False)
        self.notify_on_order_only = kwargs.get("notify_on_order_only", True)
        self.msg_type = kwargs.get("msg_type", "markdown")


class _SettingsStub:
    def __init__(self, dingtalk: _DingTalkSection) -> None:
        self.dingtalk = dingtalk


def _settings(**kwargs: Any) -> _SettingsStub:
    return _SettingsStub(_DingTalkSection(**kwargs))


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


@pytest.fixture()
def captured(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch module-level httpx.post; record each call as {url, json}."""
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return _FakeResponse({"errcode": 0, "errmsg": "ok"})

    monkeypatch.setattr(dt.httpx, "post", fake_post)
    return calls


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DINGTALK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DINGTALK_SECRET", raising=False)


# ── (a) 未配置 webhook 时 is_active 为 False ─────────────────────────────────
def test_is_active_false_when_webhook_empty() -> None:
    assert dingtalk_is_active(_settings(webhook_url="")) is False
    assert dingtalk_is_active(_settings(webhook_url="   ")) is False


def test_is_active_true_with_enabled_and_webhook() -> None:
    assert dingtalk_is_active(_settings()) is True


def test_is_active_false_when_disabled() -> None:
    assert dingtalk_is_active(_settings(enabled=False)) is False


def test_is_active_safe_with_settings_without_dingtalk_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """settings.dingtalk 缺失时不得崩溃，按未配置处理。

    注意：``dingtalk_is_active(None)`` 会回退读取真实的 config/settings.json，
    结果取决于本机配置（用户可能已经配好钉钉），所以这里必须把回落路径
    隔离掉，否则测试会随用户配置漂移。
    """
    import pa_agent.notify.dingtalk_notifier as notifier

    monkeypatch.delenv("DINGTALK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DINGTALK_SECRET", raising=False)
    monkeypatch.setattr(notifier, "_settings_root", lambda settings: None)

    assert dingtalk_is_active(Settings()) is False
    assert dingtalk_is_active(None) is False


def test_is_active_reads_webhook_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DINGTALK_WEBHOOK_URL", _WEBHOOK)
    assert dingtalk_is_active(Settings()) is True


# ── (b) 加签：有 secret 追加 timestamp/sign，无 secret 原样 ───────────────────
def test_sign_appended_when_secret_set(captured: list[dict[str, Any]]) -> None:
    assert send_text("hello", settings=_settings(secret=_SECRET, notify_on_order_only=False)) is True

    url = captured[0]["url"]
    query = parse_qs(urlparse(url).query)
    assert query["access_token"] == ["test-token"]
    assert "timestamp" in query and "sign" in query

    timestamp = query["timestamp"][0]
    assert timestamp.isdigit() and len(timestamp) == 13

    expected = base64.b64encode(
        hmac.new(
            _SECRET.encode(),
            (timestamp + "\n" + _SECRET).encode(),
            hashlib.sha256,
        ).digest()
    ).decode()
    assert unquote(query["sign"][0]) == expected


def test_no_sign_when_secret_absent(captured: list[dict[str, Any]]) -> None:
    assert send_text("hello", settings=_settings(secret="", notify_on_order_only=False)) is True

    url = captured[0]["url"]
    query = parse_qs(urlparse(url).query)
    assert url == _WEBHOOK
    assert "timestamp" not in query and "sign" not in query


def test_generated_sign_matches_dingtalk_algorithm() -> None:
    timestamp = "1700000000000"
    assert dt._gen_sign(_SECRET, timestamp) == base64.b64encode(
        hmac.new(
            _SECRET.encode(),
            f"{timestamp}\n{_SECRET}".encode(),
            hashlib.sha256,
        ).digest()
    ).decode()


def test_custom_security_url_uses_question_mark_when_no_query() -> None:
    bare = "https://oapi.dingtalk.com/robot/send"
    assert dt._signed_url(bare, "").endswith("/robot/send")
    signed = dt._signed_url(bare, _SECRET)
    assert signed.startswith(bare + "?timestamp=")
    assert "&sign=" in signed


# ── (c) errcode 非 0 → False ─────────────────────────────────────────────────
def test_nonzero_errcode_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        return _FakeResponse({"errcode": 310000, "errmsg": "sign not match"})

    monkeypatch.setattr(dt.httpx, "post", fake_post)
    assert send_text("hello", settings=_settings(secret=_SECRET)) is False
    assert send_markdown("标题", "正文", settings=_settings()) is False


def test_http_exception_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(url: str, json: dict | None = None, timeout: float | None = None):
        raise RuntimeError("network down")

    monkeypatch.setattr(dt.httpx, "post", boom)
    assert send_text("hello", settings=_settings()) is False
    assert send_order_signal({}, {}, "XAUUSDm", "15m", settings=_settings()) is False
    ok, msg = send_test_message(_settings())
    assert ok is False and "network down" in msg


def test_unparseable_reply_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Bad:
        text = "not json"

        def json(self) -> Any:
            raise ValueError("no json")

    monkeypatch.setattr(
        dt.httpx, "post", lambda url, json=None, timeout=None: _Bad()
    )
    assert send_text("hello", settings=_settings()) is False


# ── (d) 下单信号内容：标题 + 紧凑价位块 + 200 字理由 ─────────────────────────
def test_send_order_signal_builds_markdown_payload(captured: list[dict[str, Any]]) -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "bullish",
        "entry_price": 2401.5,
        "stop_loss_price": 2395.0,
        "take_profit_price": 2415.0,
        "take_profit_price_2": 2425.5,
        "trade_confidence": 78,
        "win_rate": 63,
        "reasoning": "突破前高后回踩确认，" + "理由" * 400,
    }
    ok = send_order_signal(
        decision,
        {},
        "XAUUSDm",
        "15m",
        settings=_settings(secret=_SECRET),
    )

    assert ok is True
    payload = captured[0]["json"]
    assert payload["msgtype"] == "markdown"
    assert payload["markdown"]["title"] == "🟢 [PA 信号] XAUUSDm 15m 做多 · 限价单"
    text = payload["markdown"]["text"]
    assert text.startswith("#### 🟢 [PA 信号] XAUUSDm 15m 做多 · 限价单")
    assert "XAUUSDm" in text
    assert "**入场**：2401.5" in text and "**止损**：2395.0" in text
    assert "**TP1**：2415.0" in text and "**TP2**：2425.5" in text
    # RR = |2415-2401.5| / |2401.5-2395| = 13.5/6.5 = 2.08
    assert "**RR**：1:2.08" in text
    assert "**置信度**：78" in text and "**胜率**：63" in text
    assert text.count("…") == 1, "理由应截断到 200 字（末尾一个省略号）"
    reason_part = text.split("📝 ", 1)[1].split("\n", 1)[0]
    assert len(reason_part) <= 201


def test_order_signal_bearish_title_and_no_rr_when_uncomputable(
    captured: list[dict[str, Any]],
) -> None:
    """做空标题用 🔴；缺止损/止盈算不出 RR 时不显示 RR 行片段。"""
    send_order_signal(
        {"order_type": "市价单", "order_direction": "bearish"},
        {},
        "ETHUSDT",
        "30m",
        settings=_settings(),
    )
    text = captured[0]["json"]["markdown"]["text"]
    assert captured[0]["json"]["markdown"]["title"] == "🔴 [PA 信号] ETHUSDT 30m 做空 · 市价单"
    assert "**RR**" not in text


def test_next_cycle_truncated_to_100_chars(captured: list[dict[str, Any]]) -> None:
    stage2 = {
        "next_cycle_prediction": {
            "cycle": "看涨延续",
            "reasoning": "动能" * 200,
        }
    }
    send_order_signal(
        {"order_type": "限价单", "order_direction": "bullish", "reasoning": ""},
        stage2,
        "ETHUSDT",
        "1h",
        settings=_settings(),
    )
    text = captured[0]["json"]["markdown"]["text"]
    assert "- **🔮 下周期**：看涨延续" in text
    ncp_part = text.split("🔮 下周期", 1)[1]
    assert "…" in ncp_part
    assert ncp_part.count("…") == 1
    ncp_reason = ncp_part.split("\n> ", 1)[1]
    assert len(ncp_reason) <= 101


def test_order_signal_reasoning_whitespace_is_collapsed(captured: list[dict[str, Any]]) -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "bullish",
        "entry_price": 100.0,
        "stop_loss_price": 90.0,
        "take_profit_price": 130.0,
        "reasoning": "  第一行\n\n\n第二行   第三行\t结束 ",
    }
    send_order_signal(decision, {}, "ETHUSDT", "30m", settings=_settings())

    text = captured[0]["json"]["markdown"]["text"]
    assert "> 📝 第一行 第二行 第三行 结束" in text
    assert "\n\n\n" not in text
    non_empty = [line for line in text.splitlines() if line.strip()]
    assert len(non_empty) <= 6, "挂单分析应紧凑到一屏看完"


def test_order_signal_short_rr_uses_absolute_distance(
    captured: list[dict[str, Any]],
) -> None:
    decision = {
        "order_type": "限价单",
        "order_direction": "bearish",
        "entry_price": 2000,
        "stop_loss_price": 2050,
        "take_profit_price": 1900,
    }
    send_order_signal(decision, {}, "ETHUSDT", "30m", settings=_settings())

    text = captured[0]["json"]["markdown"]["text"]
    assert "**RR**：1:2.00" in text


def test_order_signal_without_reasoning_omits_quote_block(
    captured: list[dict[str, Any]],
) -> None:
    send_order_signal(
        {"order_type": "限价单", "order_direction": "bullish", "reasoning": ""},
        {},
        "ETHUSDT",
        "30m",
        settings=_settings(),
    )
    assert "📝" not in captured[0]["json"]["markdown"]["text"]


def test_notify_module_does_not_import_trading_or_qt() -> None:
    """notify 层不得 import pa_agent.trading / PyQt（保护单标签用本地映射）。"""
    import io

    src = io.open(dt.__file__, encoding="utf-8").read()
    assert "pa_agent.trading" not in src
    assert "PyQt" not in src
    assert "pa_agent.gui" not in src


def test_send_order_signal_respects_at_and_msg_type(captured: list[dict[str, Any]]) -> None:
    ok = send_order_signal(
        {"order_type": "市价单", "order_direction": "bearish"},
        {},
        "EURUSDm",
        "1h",
        settings=_settings(at_mobiles="13800000000,13900000000", at_all=True),
    )

    assert ok is True
    payload = captured[0]["json"]
    assert payload["at"] == {
        "atMobiles": ["13800000000", "13900000000"],
        "isAtAll": True,
    }


def test_send_order_signal_inactive_skips_http(captured: list[dict[str, Any]]) -> None:
    assert (
        send_order_signal(
            {"order_type": "限价单"},
            {},
            "XAUUSDm",
            "15m",
            settings=_settings(webhook_url=""),
        )
        is False
    )
    assert captured == []


def test_send_markdown_prefixes_title_and_supports_text_mode(
    captured: list[dict[str, Any]],
) -> None:
    assert send_markdown("测试标题", "第一行", settings=_settings(notify_on_order_only=False)) is True
    markdown_text = captured[0]["json"]["markdown"]["text"]
    assert markdown_text.startswith("#### 测试标题")
    assert captured[0]["json"]["markdown"]["title"] == "测试标题"

    assert send_markdown("测试标题", "第一行", settings=_settings(msg_type="text", notify_on_order_only=False)) is True
    text_payload = captured[1]["json"]
    assert text_payload["msgtype"] == "text"
    assert "测试标题" in text_payload["text"]["content"]


# ── (f) notify_on_order_only：普通消息被过滤，订单类放行 ────────────────────
def test_env_webhook_enables_dingtalk_even_when_settings_persist_enabled_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """线上回归：settings.json 总会写 enabled=false，但它不是「明确关闭」。

    只要 settings 里没配 webhook（钉钉只由 .env 提供），env 给了 webhook
    就必须把 enabled 打开，否则整条通知链路静默失效（2026-11-17 部署实测
    启动日志变成 dingtalk=off）。
    """
    monkeypatch.setenv("DINGTALK_WEBHOOK_URL", _WEBHOOK)
    monkeypatch.delenv("DINGTALK_SECRET", raising=False)

    cfg = dt._dingtalk_config_dict(settings=_settings(enabled=False, webhook_url=""))

    assert cfg["enabled"] is True
    assert cfg["webhook_url"] == _WEBHOOK


def test_gui_configured_webhook_honours_enabled_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """用户在 GUI 里配了 webhook 并关掉开关，env 不得把它重新打开。"""
    monkeypatch.setenv("DINGTALK_WEBHOOK_URL", "https://example.com/env-hook")

    cfg = dt._dingtalk_config_dict(settings=_settings(enabled=False, webhook_url=_WEBHOOK))

    assert cfg["enabled"] is False
    assert cfg["webhook_url"] == _WEBHOOK


def test_order_only_filter_skips_plain_messages_but_allows_orders(
    captured: list[dict[str, Any]],
) -> None:
    only_orders = _settings(notify_on_order_only=True)

    assert send_text("普通文本", settings=only_orders) is False
    assert send_markdown("普通标题", "普通正文", settings=only_orders) is False
    assert captured == []

    assert send_text("订单通知", settings=only_orders, order=True) is True
    assert send_markdown("订单标题", "订单正文", settings=only_orders, order=True) is True
    assert len(captured) == 2



# ── (e) send_test_message 成功 / 失败分支 ────────────────────────────────────
def test_send_test_message_success(captured: list[dict[str, Any]]) -> None:
    ok, msg = send_test_message(_settings(secret=_SECRET))

    assert ok is True
    assert "ok" in msg
    assert captured[0]["json"]["msgtype"] == "markdown"


def test_send_test_message_reports_errcode_310000(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict | None = None, timeout: float | None = None):
        return _FakeResponse({"errcode": 310000, "errmsg": "sign not match"})

    monkeypatch.setattr(dt.httpx, "post", fake_post)
    ok, msg = send_test_message(_settings(secret=_SECRET))

    assert ok is False
    assert "310000" in msg
    assert "sign not match" in msg


def test_send_test_message_when_not_configured() -> None:
    ok, msg = send_test_message(_settings(webhook_url=""))
    assert ok is False
    assert "webhook_url" in msg
