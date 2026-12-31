# -*- coding: utf-8 -*-
"""AkShare adapter (broad coverage, slow and rate-limited by its upstream)."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from ..base import DataFetcher, DataSourceError
from ..normalize import normalize_frame


def _call_api(symbol: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    """Isolated for tests; returns AkShare's raw Chinese-column frame."""
    try:
        import akshare as ak
    except ImportError as exc:
        raise DataSourceError("akshare", "package not installed: %s" % exc)
    code = str(symbol).strip()[-6:]
    start_date = pd.Timestamp(start).strftime("%Y%m%d")
    end_date = pd.Timestamp(end).strftime("%Y%m%d")
    adjust_arg = "qfq" if str(adjust).lower() == "qfq" else ""
    try:
        if code.startswith("5") or code.startswith("1"):
            return ak.fund_etf_hist_em(
                symbol=code, period="daily", start_date=start_date,
                end_date=end_date, adjust=adjust_arg,
            )
        return ak.stock_zh_a_hist(
            symbol=code, period="daily", start_date=start_date,
            end_date=end_date, adjust=adjust_arg,
        )
    except Exception as exc:  # noqa: BLE001 - provider boundary
        raise DataSourceError("akshare", "%s: %s" % (type(exc).__name__, str(exc)[:300]))


class AkshareFetcher(DataFetcher):
    name = "akshare"
    label = "AkShare"
    supports_raw = {"none", "qfq"}
    supports_qfq = True
    source_url = "https://akshare.akfamily.xyz/"

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust not in ("none", "qfq"):
            raise DataSourceError("akshare", "unsupported adjustment %s" % adjust)
        code = str(symbol).strip()
        raw = _call_api(code, start, end, adjust)
        if raw is None or len(raw) == 0:
            raise DataSourceError("akshare", "empty payload for %s" % code)
        records: List[Dict[str, Any]] = []
        for _, row in raw.iterrows():
            try:
                records.append({
                    "date": str(row.get("日期"))[:10],
                    "open": float(row.get("开盘")),
                    "high": float(row.get("最高")),
                    "low": float(row.get("最低")),
                    "close": float(row.get("收盘")),
                    # AkShare daily history reports volume in lots already.
                    "volume": float(row.get("成交量")),
                    "amount": float(row.get("成交额")),
                })
            except (TypeError, ValueError):
                continue
        if not records:
            raise DataSourceError("akshare", "zero usable rows for %s" % code)
        return normalize_frame(pd.DataFrame(records), symbol=code, source="akshare",
                               start=start, end=end)
