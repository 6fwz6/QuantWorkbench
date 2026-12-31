# -*- coding: utf-8 -*-
"""Sina daily kline adapter: unadjusted daily bars, last 1023 sessions.

The endpoint has no time cursor, so a request whose start is older than the
1023rd session returns a partial but real series.  The pool records that as a
coverage note; this adapter never pads or synthesises a row.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List

import pandas as pd

from ..base import DataFetcher, DataSourceError, UnsupportedAdjustment, market_prefix
from ..normalize import normalize_frame

SINA_KLINE = ("https://quotes.sina.cn/cn/api/openapi.php/"
              "CN_MarketDataService.getKLineData")
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0.0.0 Safari/537.36"),
    "Referer": "https://finance.sina.com.cn/",
}


class SinaFetcher(DataFetcher):
    name = "sina"
    label = "新浪"
    supports_raw = {"none"}
    supports_qfq = False
    source_url = SINA_KLINE

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust != "none":
            raise UnsupportedAdjustment("sina", "only unadjusted daily bars are available")
        code = str(symbol).strip()
        prefixed = market_prefix(code) + code[-6:]
        url = ("%s?symbol=%s&scale=240&ma=no&datalen=1023"
               % (SINA_KLINE, prefixed))
        request = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
                raw = response.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - network boundary
            raise DataSourceError("sina", "%s: %s" % (type(exc).__name__, str(exc)[:300]))
        if not raw.strip():
            raise DataSourceError("sina", "empty payload")
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DataSourceError("sina", "invalid JSON: %s" % str(exc)[:200])
        result = ((payload or {}).get("result") or {}) if isinstance(payload, dict) else {}
        status = (result.get("status") or {}).get("code") if isinstance(result, dict) else None
        if status not in (0, "0", None):
            raise DataSourceError("sina", "status=%s" % status)
        rows: List[Dict[str, Any]] = []
        for item in result.get("data") or []:
            try:
                rows.append({
                    "date": str(item.get("day") or "")[:10],
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    # Sina reports shares; the canonical contract uses lots.
                    "volume": float(item["volume"]) / 100.0,
                    "amount": float("nan"),
                })
            except (KeyError, TypeError, ValueError):
                continue
        if not rows:
            raise DataSourceError("sina", "zero usable rows for %s" % code)
        return normalize_frame(pd.DataFrame(rows), symbol=code, source="sina",
                               start=start, end=end)
