# -*- coding: utf-8 -*-
"""Official THS concept boards joined to the local DuckDB daily dump.

The board catalogue and constituent list come from the official API; the
performance numbers are computed only from local, already-downloaded daily
bars.  No synthetic member, no estimated return, and no write to the PIT cache.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from workbench.core import hithink_api, market_dump


def _status(status: str, reason: str = "", **extra: Any) -> Dict[str, Any]:
    out = {"ok": status == "OK", "status": status, "reason": reason}
    out.update(extra)
    return out


def board_performance(
    thscode: Any,
    as_of: Optional[str] = None,
    *,
    api: Any = hithink_api,
    con: Any = None,
) -> Dict[str, Any]:
    """Performance of one concept board on the latest local session.

    Returns status enums instead of raising:
    API_FAILED / NO_CONSTITUENTS / LOCAL_DATA_FAILED / NO_LOCAL_BARS / OK.
    Percentages are fractions (0.031 == +3.1%).
    """
    code = str(thscode or "").strip()
    if not code:
        return _status("API_FAILED", "缺少概念指数代码")
    try:
        members = api.concept_constituents(code) or []
    except Exception as exc:  # noqa: BLE001 - the page must render an enum
        return _status("API_FAILED", str(exc)[:240], thscode=code)
    by_code: Dict[str, str] = {}
    for row in members:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("thscode") or "").strip().upper()
        if symbol:
            by_code[symbol] = str(row.get("name") or row.get("ticker") or symbol)
    if not by_code:
        return _status("NO_CONSTITUENTS", "官方成分股接口返回空列表", thscode=code)

    own = con is None
    try:
        if own:
            con = market_dump.connect(read_only=True)
        scan_date = market_dump.latest_trade_date(as_of, con=con)
        if not scan_date:
            return _status("NO_LOCAL_BARS", "本地 DuckDB 没有日线数据", thscode=code)
        prev_date = con.execute(
            "SELECT MAX(trade_date) FROM daily_bars WHERE trade_date < CAST(? AS DATE)",
            [scan_date],
        ).fetchall()[0][0]
        if not prev_date:
            return _status("NO_LOCAL_BARS", "没有前一交易日可计算涨跌幅", thscode=code)
        frame = pd.DataFrame({"thscode": sorted(by_code)})
        con.register("concept_members", frame)
        try:
            rows = con.execute(
                """
                WITH cur AS (
                    SELECT thscode, close FROM daily_bars
                    WHERE trade_date = CAST(? AS DATE)
                ), prev AS (
                    SELECT thscode, close FROM daily_bars
                    WHERE trade_date = CAST(? AS DATE)
                ), chg AS (
                    SELECT c.thscode, c.close, p.close AS prev_close,
                           CASE WHEN p.close > 0 THEN c.close / p.close - 1 END AS pct
                    FROM cur c
                    JOIN prev p USING (thscode)
                    JOIN concept_members m USING (thscode)
                    WHERE p.close IS NOT NULL AND p.close > 0
                )
                SELECT thscode, close, prev_close, pct FROM chg ORDER BY pct DESC
                """,
                [scan_date, prev_date],
            ).df()
        finally:
            con.unregister("concept_members")
    except Exception as exc:  # noqa: BLE001
        return _status("LOCAL_DATA_FAILED", str(exc)[:240], thscode=code)
    finally:
        if own and con is not None:
            con.close()

    if rows is None or rows.empty:
        return _status("NO_LOCAL_BARS", "成分股在本地 DuckDB 中没有可比较的日线", thscode=code)
    pct = pd.to_numeric(rows["pct"], errors="coerce").dropna()
    if pct.empty:
        return _status("NO_LOCAL_BARS", "成分股涨跌幅全部无法计算", thscode=code)
    total = int(len(pct))
    up = int((pct > 0).sum())
    down = int((pct < 0).sum())
    flat = total - up - down
    payload_rows = []
    for _, row in rows.head(10).iterrows():
        symbol = str(row["thscode"])
        value = float(row["pct"])
        payload_rows.append({
            "thscode": symbol,
            "ticker": symbol.split(".")[0],
            "name": by_code.get(symbol, symbol),
            "close": float(row["close"]),
            "prev_close": float(row["prev_close"]),
            "pct": value,
        })
    return {
        "ok": True,
        "status": "OK",
        "reason": "",
        "thscode": code,
        "scan_date": str(scan_date),
        "prev_date": str(prev_date),
        "member_count": len(by_code),
        "priced_count": total,
        "up": up,
        "down": down,
        "flat": flat,
        "median_pct": float(pct.median()),
        "mean_pct": float(pct.mean()),
        "top": payload_rows,
    }


__all__ = ["board_performance"]
