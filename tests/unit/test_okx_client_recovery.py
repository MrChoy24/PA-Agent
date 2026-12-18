"""OKX 客户端连接池自愈 + 异常类型日志的回归测试（全 mock，零真实网络）。

覆盖：
- ``OKXSource._get()`` 遇空消息 ``ReadTimeout("")`` 时关闭并丢弃旧客户端，
  下一次请求重建新客户端成功，错误文本包含异常类型而不是空白。
- ``OKXSource._resolve_host()`` 遇网络异常时丢弃旧客户端，下一个候选主机
  用全新客户端探测成功。
- ``OKXTrader._request("GET", ...)`` 遇空消息 ``PoolTimeout("")`` 时关闭并
  丢弃旧客户端，后续 GET 重建客户端成功。
- ``OKXTrader._request("POST", ...)`` 遇网络异常时关闭并丢弃旧客户端，
  但只发 1 次请求，绝不重试 POST（防重复下单红线）。
"""
from __future__ import annotations

import httpx
import pytest

from pa_agent.data import okx_source
from pa_agent.data.base import DataSourceTransientError
from pa_agent.data.okx_source import OKXSource
from pa_agent.trading import okx_trader
from pa_agent.trading.okx_trader import OKXTrader
from pa_agent.util import endpoints, throttle


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    def __init__(self, *, exc: Exception | None = None, response: _FakeResponse | None = None) -> None:
        self._exc = exc
        self._response = response
        self.closed = False
        self.close_calls = 0
        self.requests: list[tuple[str, str]] = []

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    def get(self, url: str, **kwargs):
        self.requests.append(("GET", url))
        if self._exc is not None:
            raise self._exc
        return self._response

    def request(self, method: str, url: str, **kwargs):
        self.requests.append((method, url))
        if self._exc is not None:
            raise self._exc
        return self._response


@pytest.fixture(autouse=True)
def _no_throttle(monkeypatch):
    monkeypatch.setattr(throttle, "acquire", lambda name, *, tokens=1.0: 0.0)
    yield


def _install_client_factory(monkeypatch, client: _FakeClient) -> list[dict]:
    created: list[dict] = []

    def _make_client(**kwargs):
        created.append(kwargs)
        return client

    monkeypatch.setattr(httpx, "Client", _make_client)
    return created


def test_okx_source_get_drops_client_on_empty_read_timeout(monkeypatch):
    host = "https://www.okx.com"
    monkeypatch.setattr(endpoints, "okx_hosts", lambda: (host,))

    source = OKXSource()
    old_client = _FakeClient(exc=httpx.ReadTimeout(""))
    source._client_obj = old_client

    with pytest.raises(DataSourceTransientError) as excinfo:
        source._get("/api/v5/market/candles")

    error_text = str(excinfo.value)
    assert f"{host}: ReadTimeout" in error_text
    assert old_client.closed is True
    assert old_client.close_calls == 1
    assert source._client_obj is None

    new_response = _FakeResponse(200)
    new_client = _FakeClient(response=new_response)
    created = _install_client_factory(monkeypatch, new_client)

    resp = source._get("/api/v5/market/candles")

    assert resp is new_response
    assert resp.status_code == 200
    assert source._client_obj is new_client
    assert len(old_client.requests) == 1
    assert len(new_client.requests) == 1
    assert created and created[0]["limits"].keepalive_expiry == 30.0


def test_okx_source_resolve_host_drops_client_on_network_error(monkeypatch):
    first = "https://first.okx.example"
    second = "https://second.okx.example"
    monkeypatch.setattr(endpoints, "okx_hosts", lambda: (first, second))
    monkeypatch.setattr(okx_source, "_RESOLVED_HOST", "")
    monkeypatch.setattr(okx_source, "_HOST_RETRY_AFTER", 0.0)

    source = OKXSource()
    source._host = ""
    old_client = _FakeClient(exc=httpx.ConnectError(""))
    source._client_obj = old_client

    new_client = _FakeClient(response=_FakeResponse(200))
    created = _install_client_factory(monkeypatch, new_client)

    resolved = source._resolve_host()

    assert resolved == second
    assert old_client.closed is True
    assert old_client.close_calls == 1
    assert source._client_obj is new_client
    assert len(old_client.requests) == 1
    assert len(new_client.requests) == 1
    assert created and created[0]["limits"].keepalive_expiry == 30.0


def test_okx_trader_get_drops_client_on_empty_pool_timeout(monkeypatch):
    host = "https://www.okx.com"
    monkeypatch.setattr(endpoints, "okx_hosts", lambda: (host,))

    trader = OKXTrader(api_key="k", api_secret="s", passphrase="p")
    trader._host = host
    old_client = _FakeClient(exc=httpx.PoolTimeout(""))
    trader._client_obj = old_client

    payload, err = trader._request("GET", "/api/v5/account/balance", signed=True)

    assert payload is None
    assert f"{host}: PoolTimeout" in err
    assert old_client.closed is True
    assert old_client.close_calls == 1
    assert trader._client_obj is None

    new_client = _FakeClient(response=_FakeResponse(200, {"code": "0", "data": []}))
    created = _install_client_factory(monkeypatch, new_client)

    payload, err = trader._request("GET", "/api/v5/account/balance", signed=True)

    assert err == ""
    assert payload is not None and payload["code"] == "0"
    assert trader._client_obj is new_client
    assert len(old_client.requests) == 1
    assert len(new_client.requests) == 1
    assert created and created[0]["limits"].keepalive_expiry == 30.0


def test_okx_trader_post_drops_client_but_never_retries(monkeypatch):
    primary = "https://primary.okx.example"
    backup = "https://backup.okx.example"
    monkeypatch.setattr(endpoints, "okx_hosts", lambda: (primary, backup))

    trader = OKXTrader(api_key="k", api_secret="s", passphrase="p")
    trader._host = primary
    old_client = _FakeClient(exc=httpx.ConnectError(""))
    trader._client_obj = old_client

    payload, err = trader._request(
        "POST",
        "/api/v5/trade/order",
        body={"instId": "BTC-USDT"},
        signed=True,
    )

    assert payload is None
    assert "ConnectError" in err
    assert len(old_client.requests) == 1
    assert old_client.requests[0][0] == "POST"
    assert old_client.closed is True
    assert old_client.close_calls == 1
    assert trader._client_obj is None

    new_client = _FakeClient(response=_FakeResponse(200, {"code": "0", "data": []}))
    _install_client_factory(monkeypatch, new_client)

    payload, err = trader._request("GET", "/api/v5/account/balance", signed=True)

    assert err == ""
    assert payload is not None and payload["code"] == "0"
    assert trader._client_obj is new_client


def test_format_exc_keeps_type_when_message_is_blank():
    assert okx_source._format_exc(httpx.ReadTimeout("")) == "ReadTimeout"
    assert okx_trader._format_exc(httpx.PoolTimeout("")) == "PoolTimeout"
    assert okx_source._format_exc(ValueError("boom")) == "ValueError: boom"
    assert okx_trader._format_exc(ValueError("boom")) == "ValueError: boom"
