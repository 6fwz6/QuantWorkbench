"""Market-dashboard cache and DuckDB breadth fallback (V6.4.0 task C).

The online Sina snapshot is still the primary source.  When it times out the
dashboard computes the same breadth metrics from the latest day in the local
market.duckdb dump and labels the result explicitly, instead of failing the
whole page or silently showing an old online snapshot.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from . import market_data, market_dump, page_cache


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def duckdb_breadth(day: Optional[str] = None) -> Dict[str, Any]:
    """Compute breadth from the latest two DuckDB trading days."""
    if not market_dump.db_ready():
        raise RuntimeError("本地 market.duckdb 不存在")
    con = market_dump.connect(read_only=True)
    try:
        if day:
            dates = con.execute(
                "SELECT DISTINCT trade_date FROM daily_bars "
                "WHERE trade_date <= CAST(? AS DATE) AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ') "
                "ORDER BY trade_date DESC LIMIT 2",
                [str(day)],
            ).fetchall()
        else:
            dates = con.execute(
                "SELECT DISTINCT trade_date FROM daily_bars WHERE NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ') "
                "ORDER BY trade_date DESC LIMIT 2"
            ).fetchall()
        if not dates:
            raise RuntimeError("DuckDB 中没有日线数据")
        days = [str(row[0]) for row in dates]
        placeholders = ",".join("?" for _ in days)
        rows = con.execute(
            "SELECT thscode, trade_date, close, volume FROM daily_bars "
            "WHERE trade_date IN (%s) AND %s" % (placeholders, "NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')"),
            days,
        ).fetchall()
    finally:
        try:
            con.close()
        except Exception:
            pass
    if not rows:
        raise RuntimeError("DuckDB 最新交易日没有行情")

    by_symbol: Dict[str, list] = {}
    for thscode, trade_date, close, volume in rows:
        by_symbol.setdefault(str(thscode), []).append((str(trade_date), close, volume))
    for values in by_symbol.values():
        values.sort(key=lambda item: item[0])

    quote_rows = []
    for thscode, values in by_symbol.items():
        if len(values) < 2:
            continue
        prev_close = _as_float(values[-2][1])
        close = _as_float(values[-1][1])
        volume = _as_float(values[-1][2])
        if prev_close is None or close is None or prev_close <= 0 or close <= 0:
            continue
        if volume is not None and volume <= 0:
            continue
        change = (close / prev_close - 1.0) * 100.0
        quote_rows.append({
            "code": str(thscode).split(".", 1)[0],
            "name": "",
            "changepercent": change,
            "volume": volume,
            "trade": close,
        })
    if not quote_rows:
        raise RuntimeError("DuckDB 无法计算涨跌幅（缺少两日收盘）")
    payload = market_data.summarize_breadth(quote_rows, source="duckdb_local", as_of=days[0])
    payload["source_label"] = "本地 DuckDB 收盘（%s）" % days[0]
    payload["fallback"] = True
    payload["trade_date"] = days[0]
    payload["fallback_note"] = "在线接口不可用，已降级为本地 DuckDB 最新一天行情。"
    return payload


def build_market_dashboard(
    *,
    force_online: bool = True,
    breadth_fetcher: Optional[Callable[..., Dict[str, Any]]] = None,
    duck_fetcher: Optional[Callable[[], Dict[str, Any]]] = None,
    directory: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Fetch online breadth, fall back to DuckDB, then persist one document."""
    online_error = ""
    payload: Optional[Dict[str, Any]] = None
    try:
        fetch = breadth_fetcher or market_data.get_market_breadth
        payload = fetch(force=force_online)
    except Exception as exc:  # noqa: BLE001 - fallback is the required behaviour
        online_error = "%s: %s" % (type(exc).__name__, exc)

    if not isinstance(payload, Mapping) or not payload:
        fallback = duck_fetcher or duckdb_breadth
        payload = fallback()
        online_error = online_error or "在线接口返回空结果"

    body = dict(payload)
    body.setdefault("trade_date", str(body.get("as_of") or "")[:10])
    body["online_error"] = online_error
    body["fetched_at"] = (now or datetime.now()).isoformat(timespec="seconds")
    body["cache_source"] = "duckdb" if body.get("fallback") else "online"
    try:
        page_cache.write_cache(
            "market_dashboard",
            body,
            generated_at=body["fetched_at"],
            trade_date=body.get("trade_date"),
            directory=directory,
        )
        body["cache_error"] = ""
    except Exception as exc:  # noqa: BLE001 - page still renders in memory
        body["cache_error"] = "%s: %s" % (type(exc).__name__, exc)
    return body


def load_market_dashboard(directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    payload = page_cache.read_cache("market_dashboard", directory)
    return payload if isinstance(payload, dict) else None
