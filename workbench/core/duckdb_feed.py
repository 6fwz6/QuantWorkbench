# -*- coding: utf-8 -*-
"""DuckDB bar feed for the whole-market sweep (V7.1.1).

The sweep reads daily bars straight out of ``data/market.duckdb`` instead of the
per-symbol CSV caches, so a 1000-name pool no longer collapses to the handful of
names someone happened to refresh. The deep-research tab and the walk-forward
validator keep using :func:`workbench.core.data.snapshot` with its PIT audit and
SHA fingerprint; the two data paths share no state.

Units follow the CSV cache contract exactly: prices are the daily quotes stored in
``daily_bars`` (``adjust="none"``), ``volume`` is in shares and ``amount`` is the
CNY turnover. ``pct_chg`` is derived from the close series, so downstream code
sees the same columns it would get from a cache CSV.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from workbench.core import market_dump

SCHEMA_VERSION = "v7.1.1"

# Same column contract as scripts/quant_mcp.py::_read_cache.
BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]

# The deep tab trades unadjusted bars (data.snapshot defaults to adjust="none").
ADJUST_VIEWS = {"none": "daily_bars", "qfq": "v_daily_qfq", "qfq_as_of": "daily_bars"}

# Ex-date calibrated, not a publication or revision vintage. Volume is raw.
_QFQ_AS_OF = """
SELECT b.thscode, b.trade_date, b.open * f.ratio AS open,
       b.high * f.ratio AS high, b.low * f.ratio AS low,
       b.close * f.ratio AS close, b.volume, b.turnover
FROM daily_bars b CROSS JOIN LATERAL (
    SELECT COALESCE(PRODUCT(e.factor), 1.0) AS ratio FROM adj_events e
    WHERE e.thscode = b.thscode AND e.ex_date > b.trade_date
      AND e.ex_date <= CAST(? AS DATE) AND e.factor > 0 AND isfinite(e.factor)
) f
WHERE b.thscode = ? AND b.trade_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
ORDER BY b.trade_date
"""

# Below this a strategy cannot even build MA60, let alone a meaningful backtest.
MIN_BARS = 60


def to_thscode(symbol: Any) -> str:
    """Map ``000002`` / ``000002.SZ`` to the canonical 6-digit + exchange code."""
    text = str(symbol or "").strip().upper()
    if not text:
        return ""
    if "." in text:
        return text
    if len(text) != 6 or not text.isdigit():
        return ""
    head = text[0]
    if text.startswith("920"):
        suffix = "BJ"  # 北交所 continues past the 8xxxxx block
    elif head in "69":
        suffix = "SH"
    elif text.startswith("5"):
        suffix = "SH"  # SSE-listed funds/ETFs (510300, 588000); SZ ETFs use 159xxx
    elif head in "48":
        suffix = "BJ"
    else:
        suffix = "SZ"
    return "%s.%s" % (text, suffix)


def empty_frame() -> pd.DataFrame:
    """An empty frame with the cache column contract (never ``None``)."""
    return pd.DataFrame(columns=list(BAR_COLUMNS))


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return empty_frame()
    out = frame.copy()
    out["date"] = pd.to_datetime(out["trade_date"])
    for column in ("open", "high", "low", "close", "volume", "turnover"):
        out[column] = pd.to_numeric(out.get(column), errors="coerce")
    out = out.rename(columns={"turnover": "amount"})
    out = out.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out["pct_chg"] = (out["close"].pct_change() * 100.0).round(4)
    return out[list(BAR_COLUMNS)]


def get_bars_from_duckdb(
    symbol: Any,
    start_date: str,
    end_date: str,
    *,
    adjust: str = "none",
    as_of: Optional[str] = None,
    con: Any = None,
) -> pd.DataFrame:
    """Return ascending daily bars for one symbol, or an empty frame.

    ``as_of`` clips the window a second time so a sweep can never see a bar dated
    after the decision day, even if the caller passes a wider ``end_date``.
    A symbol that is absent from DuckDB is not an error: the caller counts it as
    dropped and never fills the gap with zeros.
    """
    view = ADJUST_VIEWS.get(str(adjust or "none").lower())
    if view is None:
        raise ValueError("unsupported adjust=%r (expected one of %s)" % (adjust, sorted(ADJUST_VIEWS)))
    code = to_thscode(symbol)
    if not code:
        return empty_frame()
    start, end = market_dump.bar_window(start_date, end_date, as_of)
    if start > end:
        return empty_frame()
    own = con is None
    if own:
        if not market_dump.DB_PATH.is_file():
            return empty_frame()
        con = market_dump.connect(read_only=True)
    try:
        if str(adjust).lower() == "qfq_as_of":
            frame = con.execute(_QFQ_AS_OF, [end, code, start, end]).df()
        else:
            frame = con.execute(
                "SELECT thscode, trade_date, open, high, low, close, volume, turnover "
                "FROM %s WHERE thscode = ? "
                "AND trade_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) "
                "ORDER BY trade_date" % view,
                [code, start, end],
            ).df()
    finally:
        if own:
            con.close()
    return _normalise(frame)


def bars_available(symbol: Any, start_date: str, end_date: str, *, as_of: Optional[str] = None) -> bool:
    """Cheap existence probe (one row) used by diagnostics and tests."""
    frame = get_bars_from_duckdb(symbol, start_date, end_date, as_of=as_of)
    return len(frame) > 0


def coverage(
    symbols: Iterable[Any],
    start_date: str,
    end_date: str,
    *,
    min_bars: int = MIN_BARS,
    as_of: Optional[str] = None,
    con: Any = None,
) -> Dict[str, Any]:
    """Bucket a whole pool by availability without running any strategy.

    Returns counts plus the offending codes, so a UI can state exactly how many
    names were dropped for "no bars" versus "too few bars".
    """
    codes = [str(code).strip() for code in symbols if str(code or "").strip()]
    missing: List[str] = []
    short: List[str] = []
    ready: List[str] = []
    own = con is None
    if own:
        if not market_dump.DB_PATH.is_file():
            return {"status": "no_db", "requested": len(codes), "ready": [], "missing": codes,
                    "short": [], "counts": {"ready": 0, "missing": len(codes), "short": 0}}
        con = market_dump.connect(read_only=True)
    try:
        for code in codes:
            frame = get_bars_from_duckdb(code, start_date, end_date, as_of=as_of, con=con)
            if len(frame) == 0:
                missing.append(code)
            elif len(frame) < int(min_bars):
                short.append(code)
            else:
                ready.append(code)
    finally:
        if own:
            con.close()
    return {
        "status": "ok",
        "requested": len(codes),
        "ready": ready,
        "missing": missing,
        "short": short,
        "counts": {"ready": len(ready), "missing": len(missing), "short": len(short)},
    }


def range_hint(
    symbol: Any,
    start_date: str,
    end_date: str,
    *,
    min_bars: int = MIN_BARS,
    adjust: str = "none",
    as_of: Optional[str] = None,
    con: Any = None,
) -> Dict[str, Any]:
    """Explain a refused window and suggest one that can actually be backtested.

    V7.4.0. A next-new-stock has history that starts after the requested start, so
    the engine drops it with "too few bars" and the user is left guessing. This
    helper reports what the store actually holds and the start date that yields at
    least min_bars, without running any strategy.
    """
    view = ADJUST_VIEWS.get(str(adjust or "none").lower())
    if view is None:
        raise ValueError("unsupported adjust=%r (expected one of %s)" % (adjust, sorted(ADJUST_VIEWS)))
    code = to_thscode(symbol)
    if not code:
        return {"status": "invalid_symbol", "symbol": str(symbol or ""),
                "requested": {"start": start_date, "end": end_date, "rows": 0},
                "available": {"first": None, "last": None, "rows": 0},
                "recommended_start": None, "recommended_end": None,
                "needs_change": False, "min_bars": int(min_bars),
                "message": "代码 %r 不是合法的 6 位 A 股/ETF 代码，无法查询日线。" % (symbol,),
                "schema_version": SCHEMA_VERSION}
    start_date, end = market_dump.bar_window(start_date, end_date, as_of)
    own = con is None
    if own:
        if not market_dump.DB_PATH.is_file():
            return {"status": "no_db", "symbol": code,
                    "requested": {"start": start_date, "end": end, "rows": 0},
                    "available": {"first": None, "last": None, "rows": 0},
                    "recommended_start": None, "recommended_end": None,
                    "needs_change": False, "min_bars": int(min_bars),
                    "message": "本地 market.duckdb 不存在，无法给出区间建议。",
                    "schema_version": SCHEMA_VERSION}
        con = market_dump.connect(read_only=True)
    try:
        span = con.execute(
            "SELECT MIN(trade_date), MAX(trade_date), COUNT(*) FROM %s "
            "WHERE thscode = ? AND trade_date <= CAST(? AS DATE)" % view,
            [code, end],
        ).fetchone()
        rows = int(len(get_bars_from_duckdb(code, start_date, end, con=con)))
        first = span[0]
        last = span[1]
        total = int(span[2] or 0)
        recommended_start = None
        if total > 0:
            offset = max(int(min_bars) - 1, 0)
            row = con.execute(
                "SELECT trade_date FROM %s WHERE thscode = ? "
                "AND trade_date <= CAST(? AS DATE) ORDER BY trade_date DESC LIMIT 1 OFFSET ?" % view,
                [code, end, offset],
            ).fetchone()
            if row and row[0] is not None:
                recommended_start = pd.Timestamp(row[0]).strftime("%Y-%m-%d")
            elif first is not None:
                recommended_start = pd.Timestamp(first).strftime("%Y-%m-%d")
    finally:
        if own:
            con.close()
    def _day(value):
        return None if value is None else pd.Timestamp(value).strftime("%Y-%m-%d")
    available = {"first": _day(first), "last": _day(last), "rows": total}
    recommended_end = available["last"] or end
    out = {
        "status": "ok",
        "symbol": code,
        "requested": {"start": str(start_date), "end": end, "rows": rows},
        "available": available,
        "recommended_start": recommended_start,
        "recommended_end": recommended_end,
        "needs_change": False,
        "min_bars": int(min_bars),
        "schema_version": SCHEMA_VERSION,
    }
    if total <= 0:
        out["status"] = "no_data"
        out["message"] = ("本地库里没有 %s 的任何日线（次新股、退市或代码不属于 A 股/ETF），"
                          "无法回测，也不能用 0 填充。") % code
        return out
    if rows >= int(min_bars):
        out["message"] = "区间内 %d 根日线，够用，可以直接回测。" % rows
        return out
    out["status"] = "short"
    out["needs_change"] = True
    out["message"] = (
        "因数据不足被拦截：区间内只有 %d 根日线（门槛 %d 根）。建议回测起始日改为 %s；"
        "该标的库内 %s..%s 共 %d 根。"
    ) % (rows, int(min_bars), recommended_start or available["first"],
         available["first"], available["last"], total)
    return out

def summarise(frame: pd.DataFrame) -> Dict[str, Any]:
    """One-line description of a returned frame (used in captions and logs)."""
    if frame is None or len(frame) == 0:
        return {"bars": 0, "first": None, "last": None}
    return {
        "bars": int(len(frame)),
        "first": frame["date"].min().strftime("%Y-%m-%d"),
        "last": frame["date"].max().strftime("%Y-%m-%d"),
        "columns": list(frame.columns),
    }
