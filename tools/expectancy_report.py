#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""每两周一份的「期望报告」生成器（纯标准库，服务器 / 容器 / Windows 都能跑）。

它回答一个问题：**这两周，策略到底赚钱还是亏钱，亏在哪儿。**

用法
----
1) 在服务器上取数 + 出报告（宿主 python3 即可，不需要 venv）：

    HTTPS_PROXY=http://127.0.0.1:7890 python3 /opt/pa-agent/tools/expectancy_report.py \\
        --fetch \\
        --env-file /opt/pa-agent/.env \\
        --data-dir /opt/pa-agent/.expectancy \\
        --orders /opt/pa-agent/trade_records/auto_orders.jsonl \\
        --records /opt/pa-agent/records/pending \\
        --out /opt/pa-agent/reports/expectancy-$(date +%F).md

   容器内（有代理与凭据）也可以：

    docker exec -e PYTHONPATH=/app pa-agent python /app/tools/expectancy_report.py --fetch ...

2) 只用已有数据出报告（不联网）：

    python3 tools/expectancy_report.py --data-dir /opt/pa-agent/.expectancy \\
        --orders ... --records ... --out ...

数据来源与口径
--------------
* ``positions_history.json``（首选）—— OKX `GET /api/v5/account/positions-history`，
  每条 = 一个已平仓回合，``realizedPnl + fee + fundingFee`` 就是真实净额。
* ``fills_history.json`` —— OKX `GET /api/v5/trade/fills-history`，用于拆 maker / taker。
* ``auto_orders.jsonl`` —— 程序自己写的下单流水，用于漏斗（多少轮分析 → 多少单 → 多少成交）。
* ``records/pending/*.json`` —— 每轮分析的原始落盘，用于决策质量（模型给的 RR、置信度）。

**只读，绝不写任何交易侧文件。**
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

OKX_HOST = "https://www.okx.com"
FILLS_PATH = "/api/v5/trade/fills-history"
POSITIONS_PATH = "/api/v5/account/positions-history"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
CT_VAL_DEFAULT = 0.1  # ETH-USDT-SWAP 每张 0.1 ETH，仅用于估算名义额
MAKER_RATE = 0.0002
TAKER_RATE = 0.0005
DEFAULT_SINCE = "2026-11-14"  # 自动交易上线日：之前都是手工单，不能混进统计
MIN_SAMPLE = 20


# ────────────────────────────── 小工具 ──────────────────────────────


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # 过滤 NaN


def _ts_ms(value: Any) -> float:
    """OKX 的 ts 是毫秒字符串；这里统一成秒。"""
    raw = _f(value, 0.0)
    return raw / 1000.0 if raw > 1e12 else raw


def _fmt_ts(sec: float) -> str:
    if sec <= 0:
        return "-"
    return datetime.fromtimestamp(sec, tz=timezone.utc).astimezone().strftime("%m-%d %H:%M")


def _fmt_money(value: float) -> str:
    return f"{value:+.4f}"


def _fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


# ─────────────────────────────── 取数 ───────────────────────────────


class _OkxClient:
    """只读 OKX 客户端：签名 + 分页，不依赖 httpx / requests。"""

    def __init__(self, key: str, secret: str, passphrase: str, *, demo: bool = False,
                 proxy: str = "", timeout: float = 12.0) -> None:
        self.key = key
        self.secret = secret
        self.passphrase = passphrase
        self.demo = demo
        self.timeout = timeout
        handlers: list[Any] = []
        if proxy:
            handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        self._opener = urllib.request.build_opener(*handlers)

    def _headers(self, method: str, path: str, body: str = "") -> dict[str, str]:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
            f"{datetime.now(tz=timezone.utc).microsecond // 1000:03d}Z"
        prehash = f"{stamp}{method.upper()}{path}{body}"
        sign = base64.b64encode(
            hmac.new(self.secret.encode(), prehash.encode(), hashlib.sha256).digest()
        ).decode()
        headers = {
            "OK-ACCESS-KEY": self.key,
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": stamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
            "User-Agent": BROWSER_UA,
        }
        if self.demo:
            headers["x-simulated-trading"] = "1"
        return headers

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        query = ("?" + urllib.parse.urlencode(params)) if params else ""
        full = path + query
        req = urllib.request.Request(OKX_HOST + full, method="GET",
                                     headers=self._headers("GET", full))
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OKX HTTP {exc.code}: {exc.read()[:200]!r}") from exc
        if str(payload.get("code")) != "0":
            raise RuntimeError(f"OKX 错误 {payload.get('code')}: {payload.get('msg')}")
        data = payload.get("data") or []
        return [row for row in data if isinstance(row, dict)]

    def paged(self, path: str, *, key: str, limit: int = 100, pages: int = 30,
              extra: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """按 ``key`` 倒序翻页（``after`` = 本页最后一条的 key）。"""
        out: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(pages):
            params: dict[str, Any] = {"limit": limit}
            if extra:
                params.update(extra)
            if cursor:
                params["after"] = cursor
            batch = self.get(path, params)
            if not batch:
                break
            out.extend(batch)
            cursor = str(batch[-1].get(key) or "")
            if not cursor or len(batch) < limit:
                break
            time.sleep(0.12)  # 公共/私有接口都有限流，别把账号打进 50011
        return out


def _read_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def do_fetch(args: argparse.Namespace) -> int:
    env = _read_env_file(Path(args.env_file)) if args.env_file else {}
    for name in ("OKX_API_KEY", "OKX_API_SECRET", "OKX_PASSPHRASE", "OKX_DEMO", "HTTPS_PROXY"):
        if os.environ.get(name) and not env.get(name):
            env[name] = os.environ[name]
    key = env.get("OKX_API_KEY", "")
    secret = env.get("OKX_API_SECRET", "")
    passphrase = env.get("OKX_PASSPHRASE", "")
    if not (key and secret and passphrase):
        print("取数失败：缺少 OKX_API_KEY / OKX_API_SECRET / OKX_PASSPHRASE", file=sys.stderr)
        return 2
    demo = str(env.get("OKX_DEMO", "")).strip().lower() in ("1", "true", "yes", "on")
    # 代理优先取进程环境：``.env`` 里写的是容器视角的 host.docker.internal，
    # 在宿主机上跑会直接 getaddrinfo failed（Errno -2）。
    proxy = (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
             or env.get("HTTPS_PROXY") or env.get("https_proxy") or "")
    proxy = proxy.replace("host.docker.internal", "127.0.0.1")
    client = _OkxClient(key, secret, passphrase, demo=demo, proxy=proxy)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"取数：demo={demo} proxy={proxy or '直连'} → {data_dir}")

    fills = client.paged(FILLS_PATH, key="billId", extra={"instType": "SWAP"})
    print(f"  fills-history: {len(fills)} 条")
    _write_text(data_dir / "fills_history.json",
                json.dumps(fills, ensure_ascii=False, indent=1))

    # positions-history 的分页 ``after=posId`` 在实盘账号上恒回
    # ``51000 Parameter after error``（2026-11-25 实测，str/int/带 instId/带 type 全被拒），
    # 而单页 100 条只够回到 2024 年的老手工单。改成**按 instId 各取一页再合并**：
    # 账户成交过的品种只有几个，每个品种的平仓记录远不到 100 条。
    insts = sorted({str(row.get("instId") or "") for row in fills if row.get("instId")})
    positions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for inst in (insts or ["ETH-USDT-SWAP"]):
        try:
            batch = client.get(POSITIONS_PATH, {"instType": "SWAP", "instId": inst, "limit": 100})
        except RuntimeError as exc:
            print(f"  ! {inst} 的持仓历史取失败：{exc}")
            continue
        if len(batch) >= 100:
            print(f"  ! {inst} 的持仓历史顶到 100 条上限，更早的回合没进来")
        for row in batch:
            marker = (str(row.get("instId") or ""), str(row.get("cTime") or "") + "|" +
                      str(row.get("closeTotalPos") or "") + "|" + str(row.get("realizedPnl") or ""))
            if marker in seen:
                continue
            seen.add(marker)
            positions.append(row)
        print(f"  positions-history[{inst}]: {len(batch)} 条")
    _write_text(data_dir / "positions_history.json",
                json.dumps(positions, ensure_ascii=False, indent=1))

    _write_text(data_dir / "fetch_meta.json", json.dumps({
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "demo": demo,
        "fills": len(fills),
        "positions": len(positions),
    }, ensure_ascii=False, indent=1))
    return 0


# ─────────────────────────── 回合与统计 ───────────────────────────


def _rounds_from_positions(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """官方持仓历史：一行的净额 = realizedPnl + fee + fundingFee（fee/funding 都是负数）。"""
    out: list[dict[str, Any]] = []
    for row in rows:
        gross = _f(row.get("realizedPnl"))
        fee = _f(row.get("fee"))
        funding = _f(row.get("fundingFee"))
        out.append({
            "inst": str(row.get("instId") or ""),
            # 净持仓模式下 posSide 是 "net"，方向要以 direction 为准
            "side": str(row.get("direction") or row.get("posSide") or "").lower(),
            "open_ts": _ts_ms(row.get("openTime") or row.get("cTime")),
            "close_ts": _ts_ms(row.get("closeTime") or row.get("uTime")),
            "open_px": _f(row.get("openAvgPx")),
            "close_px": _f(row.get("closeAvgPx")),
            "qty": _f(row.get("closeTotalPos")),
            "gross": gross,
            "fee": fee,
            "funding": funding,
            "net": gross + fee + funding,
            "source": "positions",
        })
    return out


def _fee_rate_split(fills: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    maker_n = taker_n = 0
    maker_notional = taker_notional = 0.0
    fee_total = 0.0
    for row in fills:
        px = _f(row.get("fillPx") or row.get("px"))
        size = abs(_f(row.get("sz") or row.get("fillSz")))
        fee = _f(row.get("fee"))
        notional = px * size * CT_VAL_DEFAULT
        fee_total += fee
        if notional <= 0 or fee == 0:
            continue
        rate = abs(fee) / notional
        # 判定谁是 maker：fee 率贴着 0.02% 就是挂单成交，0.05% 是吃单
        if abs(rate - MAKER_RATE) <= 0.00008:
            maker_n += 1
            maker_notional += notional
        else:
            taker_n += 1
            taker_notional += notional
    return {
        "maker_n": maker_n, "taker_n": taker_n,
        "maker_notional": maker_notional, "taker_notional": taker_notional,
        "fee_total": fee_total,
        "all_maker_fee": -(maker_notional + taker_notional) * MAKER_RATE,
    }


_PX_KEYS = ("entry_price", "stop_loss_price", "take_profit_price", "take_profit_price_2")


def _decision_rows(records: Path, since: float) -> list[dict[str, Any]]:
    """从每轮落盘里取「模型原始四价」与「最终四价」，算模型 RR 与被夹取后的 RR。"""
    rows: list[dict[str, Any]] = []
    if not records.exists():
        return rows
    for path in sorted(records.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            data = _load_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        stamp = str(meta.get("started_at") or meta.get("ts") or "")
        ts = _parse_stamp(stamp) or (path.stat().st_mtime - 8 * 3600)  # 落盘时间 ≈ 生成时间
        if ts < since:
            continue
        decision = ((data.get("stage2_decision") or {}).get("decision")
                    if isinstance(data.get("stage2_decision"), dict) else None)
        if not isinstance(decision, dict):
            continue
        final = {k: _f(decision.get(k)) for k in _PX_KEYS}
        final["stop_loss_price"] = _f(decision.get("stop_loss_price") or decision.get("stop_loss"))
        raw = _raw_prices(data.get("stage2_response"))
        direction = str(decision.get("order_direction") or "")
        row = {
            "file": path.name, "ts": ts, "dir": direction,
            "order_type": str(decision.get("order_type") or ""),
            "conf": _f(decision.get("trade_confidence")),
            "final": final, "raw": raw,
            "final_rr": _rr(final, direction), "raw_rr": _rr(raw, direction),
        }
        rows.append(row)
    return rows


def _raw_prices(response: Any) -> dict[str, float]:
    content = ""
    if isinstance(response, Mapping):
        content = str(response.get("content") or "")
    if not content:
        return {}
    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        payload = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    decision = payload.get("decision") if isinstance(payload, dict) else None
    if not isinstance(decision, dict):
        return {}
    raw = {k: _f(decision.get(k)) for k in _PX_KEYS}
    raw["stop_loss_price"] = _f(decision.get("stop_loss_price") or decision.get("stop_loss"))
    return raw


def _rr(prices: Mapping[str, float], direction: str) -> float:
    entry = _f(prices.get("entry_price"))
    stop = _f(prices.get("stop_loss_price"))
    tp = _f(prices.get("take_profit_price"))
    if entry <= 0 or stop <= 0 or tp <= 0:
        return 0.0
    risk = abs(entry - stop)
    reward = abs(tp - entry)
    if risk <= 0:
        return 0.0
    if direction.startswith("做空") and not (entry > tp and stop > entry):
        return 0.0
    if direction.startswith("做多") and not (entry < tp and stop < entry):
        return 0.0
    return reward / risk


def _parse_stamp(text: str) -> float:
    if not text:
        return 0.0
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:26], fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})", text)
    if not match:
        return 0.0
    parts = [int(x) for x in match.groups()]
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def _local_date_ts(text: str) -> float:
    """把 ``--since`` 这种「日期」按**本机时区**解释。

    数据里的时间戳（流水 ts、meta.started_at）是服务器 UTC，一律走
    ``_parse_stamp``；但 ``--since 2026-11-14`` 的语义是「那一天的交易从 0 点算起」，
    按 UTC 解释会把 11-13 17:41Z（= 11-14 01:41 北京时间）的第一笔漏掉。
    """
    if not text:
        return 0.0
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).astimezone().timestamp()
        except ValueError:
            continue
    return 0.0


def _funnel(orders_path: Path, since: float) -> dict[str, Any]:
    total = executed = 0
    reasons: Counter[str] = Counter()
    if orders_path.exists():
        with orders_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                total += 1
                ts = _parse_stamp(str(row.get("ts") or ""))
                if ts and ts < since:
                    continue
                if row.get("executed"):
                    executed += 1
                reason = str(row.get("reason") or "")
                if reason:
                    reasons[reason.split(":")[0]] += 1
    return {"total": total, "executed": executed, "reasons": reasons}


# ─────────────────────────── 报告组装 ───────────────────────────


def _bucket_lines(title: str, buckets: Mapping[str, list[float]]) -> list[str]:
    lines = [f"| {title} | 笔数 | 净额 | 每笔 |", "|---|---|---|---|"]
    for label, values in buckets.items():
        if not values:
            continue
        total = sum(values)
        lines.append(f"| {label} | {len(values)} | {_fmt_money(total)} | {_fmt_money(total / len(values))} |")
    return lines if len(lines) > 2 else []


def build_report(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    since = _local_date_ts(args.since) or _local_date_ts(DEFAULT_SINCE)
    data_dir = Path(args.data_dir)
    pos_path = data_dir / "positions_history.json"
    fills_path = data_dir / "fills_history.json"

    positions = _load_json(pos_path) if pos_path.exists() else []
    fills = _load_json(fills_path) if fills_path.exists() else []
    if positions:
        rounds = [r for r in _rounds_from_positions(positions) if r["close_ts"] >= since]
        source = "positions_history.json（官方持仓历史）"
        pnl_ok = True
    else:
        # 只凭 fills-history 拼回合会算错盈亏（实测毛盈亏被放大十几倍：
        # fills 的 pnl 不是「这一笔平仓的净结果」，加仓/分批平仓后会重复计）。
        # 所以没有官方持仓历史时**不报盈亏**，只报手续费与决策质量。
        rounds = []
        pnl_ok = False
        source = ("fills_history.json（**缺 positions_history.json，盈亏部分不可用**，"
                  "只报手续费与决策质量）")
    rounds.sort(key=lambda r: r["close_ts"])

    wins = [r for r in rounds if r["net"] > 0]
    losses = [r for r in rounds if r["net"] <= 0]
    net_total = sum(r["net"] for r in rounds)
    gross_total = sum(r["gross"] for r in rounds)
    fee_total = sum(r["fee"] for r in rounds)
    funding_total = sum(r["funding"] for r in rounds)
    avg_win = (sum(r["net"] for r in wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(r["net"] for r in losses) / len(losses)) if losses else 0.0

    decisions = _decision_rows(Path(args.records), since) if args.records else []
    funnel = _funnel(Path(args.orders), since) if args.orders else {"total": 0, "executed": 0, "reasons": Counter()}
    fee_split = _fee_rate_split([f for f in fills
                                 if _ts_ms(f.get('ts') or f.get('fillTime')) >= since])

    # 决策 ↔ 回合匹配（best-effort：±3 小时内、方向一致、时间最近）
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rounds:
        best: tuple[float, dict[str, Any]] | None = None
        want = "short" if row["side"].startswith("short") or row["side"].startswith("空") else "long"
        for dec in decisions:
            delta = abs(dec["ts"] - row["open_ts"])
            if delta > 3 * 3600:
                continue
            dec_dir = "short" if dec["dir"].startswith("做空") else "long"
            if dec_dir != want:
                continue
            if best is None or delta < best[0]:
                best = (delta, dec)
        if best:
            matched.append((row, best[1]))

    # ── 拼 Markdown ──
    now = datetime.now().astimezone()
    lines: list[str] = [
        f"# PA-Agent 期望报告 · {now.strftime('%Y-%m-%d %H:%M')}",
        "",
        f"- 数据源：{source}",
        f"- 统计起点：`{args.since}`（自动交易上线日；更早的是手工单，不能混进来）",
        f"- 样本：**{len(rounds)} 个已平仓回合**" + ("（样本不足，结论仅供参考）" if len(rounds) < MIN_SAMPLE else ""),
        "",
        "## 1. 总览",
        "",
    ]
    if rounds:
        lines += [
            "| 指标 | 数值 |",
            "|---|---|",
            f"| 胜 / 负 | {len(wins)} / {len(losses)}（胜率 {_fmt_pct(100.0 * len(wins) / len(rounds))}） |",
            f"| 净额 | **{_fmt_money(net_total)} U** |",
            f"| 每笔期望 | **{_fmt_money(net_total / len(rounds))} U** |",
            f"| 平均盈利回合 | {_fmt_money(avg_win)} U |",
            f"| 平均亏损回合 | {_fmt_money(avg_loss)} U |",
            f"| 盈亏比 | {abs(avg_win / avg_loss):.2f} : 1 |" if avg_loss else "| 盈亏比 | - |",
        ]
    elif not pnl_ok:
        lines.append("_缺 `positions_history.json`，盈亏无从核对 —— 先跑 `--fetch` 再出报告。_")
    lines.append("")

    lines += ["## 2. 钱去哪了", ""]
    if not pnl_ok:
        lines += ["_缺官方持仓历史，本节跳过（只凭成交记录算会把毛盈亏算错）。_", ""]
    if rounds:
        lines += [
            "| 分项 | 合计 | 每笔 |",
            "|---|---|---|",
            f"| 毛盈亏（方向判断） | {_fmt_money(gross_total)} | {_fmt_money(gross_total / len(rounds))} |",
            f"| 手续费 | {_fmt_money(fee_total)} | {_fmt_money(fee_total / len(rounds))} |",
            f"| 资金费 | {_fmt_money(funding_total)} | {_fmt_money(funding_total / len(rounds))} |",
            f"| 净额 | **{_fmt_money(net_total)}** | **{_fmt_money(net_total / len(rounds))}** |",
            "",
            (f"> 手续费是毛盈亏的 **{abs(fee_total / gross_total):.1f} 倍**"
             "—— 方向判断赚的钱只够覆盖手续费的一小部分。"
             if gross_total > 0 else
             f"> 毛盈亏为负（{_fmt_money(gross_total)}），手续费另计 {_fmt_money(fee_total)}。"),
            "",
        ]
    if fee_split["maker_n"] + fee_split["taker_n"]:
        lines += [
            "### 手续费结构（成交级）",
            "",
            f"- maker {fee_split['maker_n']} 笔 / 名义 {fee_split['maker_notional']:.0f} U",
            f"- taker {fee_split['taker_n']} 笔 / 名义 {fee_split['taker_notional']:.0f} U",
            f"- 实际手续费 {_fmt_money(fee_split['fee_total'])} U；若全走 maker 理论值 "
            f"{_fmt_money(fee_split['all_maker_fee'])} U",
            "",
        ]

    lines += ["## 3. 决策质量", ""]
    if decisions:
        pairs = [(d["raw_rr"], d["final_rr"]) for d in decisions
                 if d["raw_rr"] > 0 and d["final_rr"] > 0]
        rrs = [a for a, _b in pairs]
        final_rrs = [b for _a, b in pairs]
        capped = sum(1 for a, b in pairs if abs(a - b) > 0.02)
        confs = [d["conf"] for d in decisions if d["conf"] > 0]
        types = Counter(d["order_type"] or "（空）" for d in decisions)
        lines += [
            f"- 有价决策 **{len(decisions)}** 条；订单类型：" +
            "、".join(f"{k} {v}" for k, v in types.most_common()),
            f"- 模型原始 RR：中位 **{_median(rrs):.2f}**、p90 {_percentile(rrs, 0.9):.2f}、最大 {max(rrs) if rrs else 0:.2f}",
            f"- 落盘 RR：中位 **{_median(final_rrs):.2f}**（上限 3.0；被夹取的"
            f"占比 {capped / max(1, len(pairs)) * 100:.0f}%）",
            f"- 置信度：中位 {_median(confs):.0f}、最低 {min(confs) if confs else 0:.0f}、最高 {max(confs) if confs else 0:.0f}",
            "",
            "> 注：TP1 盈亏比上限在 2026-11-24 从 1.0 调到 3.0。跨这条线取数的窗口里，",
            "> 11-24 之前的落盘 RR 必然贴着 1.0，不要把「落盘中位 1.0」当成模型行为。",
            "",
        ]
    else:
        lines += ["_没有读到决策记录（`--records` 未给或目录为空）。_", ""]

    if matched:
        buckets: dict[str, list[float]] = {}
        for row, dec in matched:
            label = f"conf {int(dec['conf'] // 5) * 5}~{int(dec['conf'] // 5) * 5 + 4}"
            buckets.setdefault(label, []).append(row["net"])
        bucket_lines = _bucket_lines("置信度", dict(sorted(buckets.items())))
        if bucket_lines:
            lines += ["### 置信度 ↔ 结果（±3h 匹配）", ""] + bucket_lines + [""]

    lines += ["## 4. 漏斗", ""]
    lines += [
        f"- 下单流水 {funnel['total']} 行，其中 `executed=true` **{funnel['executed']}** 次",
    ]
    if funnel["reasons"]:
        top = ", ".join(f"`{k}` {v}" for k, v in funnel["reasons"].most_common(8))
        lines += [f"- 拦截原因前 8：{top}"]
    intents = [d for d in decisions if d["order_type"] in ("限价单", "突破单", "市价单")]
    if intents and rounds:
        lines += [f"- 成交率：{len(rounds)} / {len(intents)} 条下单意图 = "
                  f"{100.0 * len(rounds) / len(intents):.0f}%"
                  f"（全部 {len(decisions)} 条决策里只有 {len(intents)} 条想下单）"]
    lines.append("")

    if rounds:
        lines += ["## 5. 最近 10 个回合", "",
                  "| 平仓时间 | 方向 | 入场 | 出场 | 净额 |", "|---|---|---|---|---|"]
        for row in rounds[-10:]:
            lines.append(
                f"| {_fmt_ts(row['close_ts'])} | {row['side'] or '-'} | {row['open_px']:.2f} | "
                f"{row['close_px']:.2f} | {_fmt_money(row['net'])} |"
            )
        lines.append("")

    lines += ["## 6. 判据", ""]
    per_trade = (net_total / len(rounds)) if rounds else 0.0
    if len(rounds) < MIN_SAMPLE:
        lines.append(f"- 样本 {len(rounds)} < {MIN_SAMPLE}，**先不动**，继续积累。")
    elif per_trade >= -0.05:
        lines.append(f"- 每笔 {_fmt_money(per_trade)} ≥ −0.05，**保持现状**。")
    elif per_trade <= -0.25:
        lines.append(f"- 每笔 {_fmt_money(per_trade)} ≤ −0.25，**建议评估回滚**（先看第 2 节手续费占比）。")
    else:
        lines.append(f"- 每笔 {_fmt_money(per_trade)} 落在 −0.05 ~ −0.25，**继续观察**。")
    if rounds and gross_total < 0:
        lines.append("- 毛盈亏为负：问题在方向判断，不是手续费 —— 换手再省也救不回来。")
    elif rounds and abs(fee_total) > abs(gross_total):
        lines.append("- 毛盈亏为正但小于手续费：**问题在成本，不在方向** —— 优先考虑让止盈腿吃 maker。")
    lines.append("")

    prev = None
    prev_path = data_dir / "expectancy_state.json"
    if prev_path.exists():
        try:
            prev = _load_json(prev_path)
        except (OSError, ValueError):
            prev = None
    if isinstance(prev, dict) and prev.get("since") == args.since:
        delta_rounds = len(rounds) - int(prev.get("rounds") or 0)
        delta_net = net_total - _f(prev.get("net_total"))
        if delta_rounds > 0:
            lines += ["## 7. 较上期", "",
                      f"- 新增 {delta_rounds} 个回合，净额 {_fmt_money(delta_net)} U，"
                      f"每笔 {_fmt_money(delta_net / delta_rounds)} U",
                      ""]

    state = {
        "generated_at": now.isoformat(timespec="seconds"),
        "rounds": len(rounds),
        "net_total": round(net_total, 6),
        "per_trade": round(per_trade, 6),
        "since": args.since,
    }
    return "\n".join(line for line in lines if line is not None), state


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PA-Agent 期望报告（每两周一份）")
    parser.add_argument("--data-dir", default=".expectancy", help="持仓/成交数据目录")
    parser.add_argument("--orders", default="", help="auto_orders.jsonl 路径")
    parser.add_argument("--records", default="", help="records/pending 目录")
    parser.add_argument("--out", default="", help="报告输出路径（默认 reports/expectancy-YYYY-MM-DD.md）")
    parser.add_argument("--since", default=DEFAULT_SINCE, help="统计起点（YYYY-MM-DD）")
    parser.add_argument("--env-file", default="", help="取数时读取 .env 的路径")
    parser.add_argument("--fetch", action="store_true", help="先从 OKX 拉取持仓/成交历史")
    args = parser.parse_args(argv)

    if args.fetch:
        code = do_fetch(args)
        if code:
            return code
    if not args.out:
        args.out = str(Path("reports") / f"expectancy-{datetime.now():%Y-%m-%d}.md")

    text, state = build_report(args)
    out_path = Path(args.out)
    _write_text(out_path, text)
    state_path = Path(args.data_dir) / "expectancy_state.json"
    _write_text(state_path, json.dumps(state, ensure_ascii=False, indent=1))
    print(f"报告已写入 {out_path}")
    print(f"样本 {state['rounds']} 回合，净额 {state['net_total']:+.4f} U，"
          f"每笔 {state['per_trade']:+.4f} U")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())