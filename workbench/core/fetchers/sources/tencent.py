# -*- coding: utf-8 -*-
"""Tencent daily kline adapter (primary source)."""
from __future__ import annotations

import json
import urllib.request
from datetime import date
from typing import Any, Dict, List

import pandas as pd

from workbench.core.tencent_units import shares_per_unit

from ..base import DataFetcher, DataSourceError, UnsupportedAdjustment, market_prefix
from ..normalize import normalize_frame

TENCENT_QFQ = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TENCENT_RAW = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0.0.0 Safari/537.36"),
    "Referer": "https://gu.qq.com/",
}


def _segments(start: str, end: str) -> List[tuple[str, str]]:
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("start %s is after end %s" % (start, end))
    out: List[tuple[str, str]] = []
    cursor = first
    while cursor <= last:
        stop = min(pd.Timestamp(year=cursor.year + 2, month=1, day=1) - pd.Timedelta(days=1), last)
        out.append((cursor.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        cursor = stop + pd.Timedelta(days=1)
    return out


def _get_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            raw = response.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - network boundary
        raise DataSourceError("tencent", "%s: %s" % (type(exc).__name__, str(exc)[:300]))
    if not raw.strip() or raw.strip() in ("null", "[]"):
        raise DataSourceError("tencent", "empty payload")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DataSourceError("tencent", "invalid JSON: %s" % str(exc)[:200])


class TencentFetcher(DataFetcher):
    name = "tencent"
    label = "腾讯"
    supports_raw = {"none", "qfq"}
    supports_qfq = True
    source_url = TENCENT_RAW

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust not in self.supports_raw:
            raise UnsupportedAdjustment("tencent", "unsupported adjustment %s" % adjust)
        code = str(symbol).strip()
        prefixed = market_prefix(code) + code[-6:]
        base = TENCENT_QFQ if adjust == "qfq" else TENCENT_RAW
        key = "qfqday" if adjust == "qfq" else "day"
        suffix = ",qfq" if adjust == "qfq" else ""
        rows: List[List[Any]] = []
        for seg_start, seg_end in _segments(start, end):
            # Tencent's qfq endpoint can omit the final bar when the window starts
            # on a holiday (for example 2025-01-01). Query one extra calendar day;
            # normalize_frame still trims every row after the requested end.
            api_end = (pd.Timestamp(seg_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            url = "%s?param=%s,day,%s,%s,640%s" % (base, prefixed, seg_start, api_end, suffix)
            payload = _get_json(url, timeout)
            data = ((payload or {}).get("data") or {}).get(prefixed) or {}
            segment = data.get(key) or []
            if not segment and adjust == "qfq":
                raise UnsupportedAdjustment(
                    "tencent", "no qfqday series for %s (%s..%s)" % (code, seg_start, seg_end))
            rows.extend(segment)
        unit = shares_per_unit(code)
        records: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            try:
                records.append({
                    "date": str(row[0])[:10],
                    "open": float(row[1]),
                    "close": float(row[2]),
                    "high": float(row[3]),
                    "low": float(row[4]),
                    # The pool uses lots. STAR quantities arrive in shares.
                    "volume": float(row[5]) / (100.0 / unit),
                    "amount": float("nan"),
                })
            except (TypeError, ValueError):
                continue
        if not records:
            raise DataSourceError("tencent", "zero usable rows for %s in %s..%s"
                                  % (code, start, end))
        return normalize_frame(pd.DataFrame(records), symbol=code, source="tencent",
                               start=start, end=end)
