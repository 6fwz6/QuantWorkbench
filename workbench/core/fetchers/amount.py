# -*- coding: utf-8 -*-
"""Turnover-amount fallbacks: 官方API -> Sohu -> AkShare -> Eastmoney.

Each adapter returns a date string -> CNY amount mapping and never estimates a
missing date.  The pool decides whether the mapping covers the whole price
frame and raises if no real source covers it.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Dict

import pandas as pd

from .base import DataSourceError, market_prefix

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
SOHU_HIS = "https://q.stock.sohu.com/hisHq"
EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"


def _get_json(url: str, source: str, timeout: float, referer: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            raw = response.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - network boundary
        raise DataSourceError(source, "%s: %s" % (type(exc).__name__, str(exc)[:300]))
    if not raw.strip():
        raise DataSourceError(source, "empty payload")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DataSourceError(source, "invalid JSON: %s" % str(exc)[:200])


def _sohu_amounts(symbol: str, start: str, end: str, timeout: float) -> Dict[str, float]:
    params = urllib.parse.urlencode({
        "code": "cn_%s" % str(symbol).strip()[-6:],
        "start": pd.Timestamp(start).strftime("%Y%m%d"),
        "end": pd.Timestamp(end).strftime("%Y%m%d"),
        "stat": "1", "order": "D", "period": "d", "rt": "json",
    })
    payload = _get_json(SOHU_HIS + "?" + params, "sohu", timeout, "https://q.stock.sohu.com/")
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise DataSourceError("sohu", "empty payload")
    hq = payload[0].get("hq") if isinstance(payload[0], dict) else None
    if not hq:
        raise DataSourceError("sohu", "no hq rows")
    out: Dict[str, float] = {}
    for row in hq:
        if len(row) < 9:
            continue
        try:
            out[str(row[0])[:10]] = float(row[8]) * 10000.0  # 万元 -> 元
        except (TypeError, ValueError):
            continue
    if not out:
        raise DataSourceError("sohu", "zero usable amount rows")
    return out


def _akshare_amounts(symbol: str, start: str, end: str, timeout: float) -> Dict[str, float]:
    from .sources.akshare_source import _call_api
    raw = _call_api(symbol, start, end, "none")
    if raw is None or len(raw) == 0:
        raise DataSourceError("akshare", "empty amount payload")
    out: Dict[str, float] = {}
    for _, row in raw.iterrows():
        try:
            out[str(row.get("日期"))[:10]] = float(row.get("成交额"))
        except (TypeError, ValueError):
            continue
    if not out:
        raise DataSourceError("akshare", "zero usable amount rows")
    return out


def _eastmoney_amounts(symbol: str, start: str, end: str, timeout: float) -> Dict[str, float]:
    code = str(symbol).strip()[-6:]
    secid = ("1." if market_prefix(code) == "sh" else "0.") + code
    params = urllib.parse.urlencode({
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57",
        "klt": "101", "fqt": "0",
        "beg": pd.Timestamp(start).strftime("%Y%m%d"),
        "end": pd.Timestamp(end).strftime("%Y%m%d"),
        "lmt": "100000",
    })
    payload = _get_json(EM_KLINE + "?" + params, "eastmoney", timeout,
                        "https://quote.eastmoney.com/")
    data = (payload or {}).get("data") if isinstance(payload, dict) else None
    klines = (data or {}).get("klines") if isinstance(data, dict) else None
    if not klines:
        raise DataSourceError("eastmoney", "no klines")
    out: Dict[str, float] = {}
    for line in klines:
        parts = str(line).split(",")
        if len(parts) < 7:
            continue
        try:
            out[str(parts[0])[:10]] = float(parts[6])
        except (TypeError, ValueError):
            continue
    if not out:
        raise DataSourceError("eastmoney", "zero usable amount rows")
    return out


def _hithink_amounts(symbol: str, start: str, end: str, timeout: float) -> Dict[str, float]:
    """Official fund/stock turnover, used first when an API key is configured.

    The official endpoint reports turnover (yuan) next to every bar.  For an
    ETF its raw (none) price view is unavailable, but the qfq endpoint still
    gives the real traded value; only the price series is adjusted, never the
    turnover.  A missing key simply raises and the pool falls through.
    """
    from .hithink_fetcher import HithinkFetcher

    if not HithinkFetcher.configured():
        raise DataSourceError("hithink", "未配置官方 API Key，已跳过")
    frame = HithinkFetcher().fetch_daily(
        symbol, start, end, adjust="qfq", timeout=max(5.0, float(timeout))
    )
    if frame is None or len(frame) == 0:
        raise DataSourceError("hithink", "empty amount payload")
    out: Dict[str, float] = {}
    for _, row in frame.iterrows():
        try:
            day = pd.Timestamp(row.get("date")).strftime("%Y-%m-%d")
            amount = float(row.get("amount"))
        except (TypeError, ValueError):
            continue
        if amount > 0:
            out[day] = amount
    if not out:
        raise DataSourceError("hithink", "zero usable amount rows")
    return out


_ADAPTERS = {
    "hithink": _hithink_amounts,
    "sohu": _sohu_amounts,
    "akshare": _akshare_amounts,
    "eastmoney": _eastmoney_amounts,
}


def fetch_amount(source: str, symbol: str, start: str, end: str,
                 timeout: float = 5.0) -> Dict[str, float]:
    key = str(source).strip().lower()
    adapter = _ADAPTERS.get(key)
    if adapter is None:
        raise DataSourceError(key or "amount", "unknown amount source")
    if key == "akshare":
        from . import bounded
        return bounded.query("amount", key, symbol, start=start, end=end, timeout=timeout)
    return adapter(symbol, start, end, timeout)
