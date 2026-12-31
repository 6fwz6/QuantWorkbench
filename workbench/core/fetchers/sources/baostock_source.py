# -*- coding: utf-8 -*-
"""Baostock daily adapter, used as the stable no-token fallback."""
from __future__ import annotations

import contextlib
import io
import threading
from typing import Any, Dict, List

import pandas as pd

from ..base import DataFetcher, DataSourceError, market_prefix
from ..normalize import normalize_frame

_LOCK = threading.Lock()
FIELDS = "date,open,high,low,close,volume,amount"


def baostock_code(symbol: str) -> str:
    code = str(symbol).strip()
    return "%s.%s" % (market_prefix(code), code[-6:])


def _query(symbol: str, start: str, end: str, adjust: str) -> List[List[str]]:
    """Isolated for tests; returns raw Baostock rows (strings)."""
    try:
        import baostock as bs
    except ImportError as exc:
        raise DataSourceError("baostock", "package not installed: %s" % exc)
    flag = "2" if str(adjust).lower() == "qfq" else "3"
    code = baostock_code(symbol)
    with _LOCK, contextlib.redirect_stdout(io.StringIO()):
        login = bs.login()
        if getattr(login, "error_code", "0") != "0":
            raise DataSourceError("baostock", "login failed: %s"
                                  % getattr(login, "error_msg", "unknown"))
        try:
            rs = bs.query_history_k_data_plus(
                code, FIELDS, start_date=start, end_date=end,
                frequency="d", adjustflag=flag,
            )
            if getattr(rs, "error_code", "0") != "0":
                raise DataSourceError("baostock", "query failed: %s"
                                      % getattr(rs, "error_msg", "unknown"))
            rows: List[List[str]] = []
            while rs.next():
                rows.append(list(rs.get_row_data()))
            return rows
        finally:
            try:
                bs.logout()
            except Exception:  # noqa: BLE001 - logout must not mask the result
                pass


class BaostockFetcher(DataFetcher):
    name = "baostock"
    label = "Baostock"
    supports_raw = {"none", "qfq"}
    supports_qfq = True
    source_url = "http://baostock.com/"

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust not in ("none", "qfq"):
            raise DataSourceError("baostock", "unsupported adjustment %s" % adjust)
        code = str(symbol).strip()
        raw_rows = _query(code, start, end, adjust)
        records: List[Dict[str, Any]] = []
        for row in raw_rows:
            if len(row) < 7:
                continue
            try:
                amount_text = str(row[6]).strip()
                records.append({
                    "date": str(row[0])[:10],
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    # Baostock reports shares; the contract uses lots.
                    "volume": float(row[5]) / 100.0,
                    "amount": float(amount_text) if amount_text else float("nan"),
                })
            except (TypeError, ValueError):
                continue
        if not records:
            raise DataSourceError("baostock", "zero usable rows for %s in %s..%s"
                                  % (code, start, end))
        return normalize_frame(pd.DataFrame(records), symbol=code, source="baostock",
                               start=start, end=end)
