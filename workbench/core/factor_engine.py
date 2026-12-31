# -*- coding: utf-8 -*-
"""Local fundamental factor pool (V6.13.0).

Scope discipline: refresh() only accepts the watchlist plus the top-300
liquidity pool (at most MAX_UNIVERSE codes) and raises for anything bigger, so
the 1000-symbol market radar can never trigger a live financial-data fetch.
The radar reads scores with scores_for(), which is cache-only.

Storage: data/factor_cache.sqlite

* factor_snapshot(code, pe_ttm, roe, revenue_yoy, updated_at, source)
* factor_score(code, score, pe_score, roe_score, growth_score, coverage, computed_at)

A snapshot is refreshed at most once per week per code (CACHE_TTL_SECONDS).

Scoring: percentile inside the pool, 0-100.

* roe         higher is better, weight 0.40
* pe_ttm      lower is better,  weight 0.35
* revenue_yoy higher is better, weight 0.25

高 ROE + 低 PE + 正增长 lands in the top of the pool. A missing metric gets a
neutral 50 and is counted in "coverage", so a stock with no data never
outranks a stock with real data by accident; a stock with zero coverage gets
no score at all instead of a made-up one.
"""
from __future__ import annotations

import sqlite3
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "factor_cache.sqlite"
CACHE_TTL_SECONDS = 7 * 24 * 3600
MAX_UNIVERSE = 400
MIN_SCORE_COVERAGE = 1
NEUTRAL_SCORE = 50.0
WEIGHTS = {"roe": 0.40, "pe_ttm": 0.35, "revenue_yoy": 0.25}
METRIC_LABELS = {"roe": "ROE", "pe_ttm": "PE(TTM)", "revenue_yoy": "营收同比"}

MetricFetcher = Callable[[Sequence[str], Optional[str]], Dict[str, Dict[str, Any]]]


def _code(value: Any) -> str:
    text = str(value or "").strip().upper()
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return ""
    return digits[:6].zfill(6) if len(digits) >= 6 else digits.zfill(6)


def _now(now: Optional[float]) -> float:
    return float(now) if now is not None else time.time()


def latest_report_period(as_of: Optional[date] = None) -> str:
    """Latest report period whose deadline has passed (conservative).

    Q1 by Apr 30, H1 by Aug 31, Q3 by Oct 31, annual by Apr 30 next year.
    """
    day = as_of or date.today()
    if day.month >= 11:
        return "%d-3" % day.year
    if day.month >= 9:
        return "%d-2" % day.year
    if day.month >= 5:
        return "%d-1" % day.year
    return "%d-4" % (day.year - 1)


def _connect(con: Optional[sqlite3.Connection] = None) -> sqlite3.Connection:
    if con is not None:
        ensure_schema(con)
        return con
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH))
    ensure_schema(connection)
    return connection


def ensure_schema(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS factor_snapshot ("
        "code TEXT PRIMARY KEY, pe_ttm REAL, roe REAL, revenue_yoy REAL, "
        "updated_at REAL NOT NULL, source TEXT)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS factor_score ("
        "code TEXT PRIMARY KEY, score REAL, pe_score REAL, roe_score REAL, "
        "growth_score REAL, coverage INTEGER, computed_at REAL NOT NULL)"
    )
    con.commit()


def _num(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        out = float(value)
        return None if out != out or np.isinf(out) else out
    except (TypeError, ValueError):
        return None


def default_fetcher(codes: Sequence[str], report: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Live fetch: one batched valuation call plus one indicator call per code.

    Only ever reached through refresh(); callers that may face the full market
    must use scores_for() instead.
    """
    from workbench.core import hithink_api

    wanted = [c for c in codes if c]
    if not wanted:
        return {}
    period = report or latest_report_period()
    valuation = hithink_api.valuation_snapshot(wanted)
    out: Dict[str, Dict[str, Any]] = {}
    for code in wanted:
        row = {"code": code, "pe_ttm": None, "roe": None, "revenue_yoy": None, "source": "hithink"}
        snap = valuation.get(code) or {}
        row["pe_ttm"] = _num(snap.get("pe_ttm"))
        try:
            metrics = hithink_api.financial_indicators(code, period)
        except Exception:  # noqa: BLE001 - one missing report must not kill the pool
            metrics = {}
        row["roe"] = _num(metrics.get("roe"))
        row["revenue_yoy"] = _num(metrics.get("revenue_yoy"))
        out[code] = row
    return out


def _percentile(series: pd.Series, higher_is_better: bool) -> pd.Series:
    valid = series.dropna()
    out = pd.Series(NEUTRAL_SCORE, index=series.index, dtype=float)
    if valid.empty:
        return out
    ranks = valid.rank(pct=True)
    out.loc[valid.index] = ranks * 100.0 if higher_is_better else (1.0 - ranks) * 100.0
    return out


def score_fundamentals(
    rows: Iterable[Dict[str, Any]],
    *,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Score one pool cross-sectionally; returns one row per input code."""
    frame = pd.DataFrame(list(rows or []))
    columns = ["code", "score", "pe_score", "roe_score", "growth_score", "coverage",
               "pe_ttm", "roe", "revenue_yoy"]
    if frame.empty or "code" not in frame.columns:
        return pd.DataFrame(columns=columns)
    frame = frame.copy()
    frame["code"] = frame["code"].map(_code)
    frame = frame[frame["code"] != ""].drop_duplicates(subset=["code"], keep="last")
    for metric in ("pe_ttm", "roe", "revenue_yoy"):
        frame[metric] = pd.to_numeric(frame.get(metric), errors="coerce")
    used = dict(WEIGHTS if weights is None else weights)
    total_weight = sum(max(float(w), 0.0) for w in used.values()) or 1.0
    frame["pe_score"] = _percentile(frame["pe_ttm"], higher_is_better=False)
    frame["roe_score"] = _percentile(frame["roe"], higher_is_better=True)
    frame["growth_score"] = _percentile(frame["revenue_yoy"], higher_is_better=True)
    frame["coverage"] = frame[["pe_ttm", "roe", "revenue_yoy"]].notna().sum(axis=1).astype(int)
    weighted = (
        frame["pe_score"] * float(used.get("pe_ttm", 0.0))
        + frame["roe_score"] * float(used.get("roe", 0.0))
        + frame["growth_score"] * float(used.get("revenue_yoy", 0.0))
    ) / total_weight
    frame["score"] = weighted.round(2)
    frame.loc[frame["coverage"] < MIN_SCORE_COVERAGE, "score"] = np.nan
    return frame[columns].reset_index(drop=True)


def _upsert_snapshots(con: sqlite3.Connection, rows: Iterable[Dict[str, Any]], stamp: float) -> int:
    count = 0
    for row in rows or []:
        code = _code(row.get("code"))
        if not code:
            continue
        con.execute(
            "INSERT INTO factor_snapshot (code, pe_ttm, roe, revenue_yoy, updated_at, source) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(code) DO UPDATE SET pe_ttm=excluded.pe_ttm, roe=excluded.roe, "
            "revenue_yoy=excluded.revenue_yoy, updated_at=excluded.updated_at, source=excluded.source",
            (code, _num(row.get("pe_ttm")), _num(row.get("roe")), _num(row.get("revenue_yoy")),
             stamp, str(row.get("source") or "")),
        )
        count += 1
    con.commit()
    return count


def _snapshot_rows(con: sqlite3.Connection, codes: Sequence[str]) -> List[Dict[str, Any]]:
    if not codes:
        return []
    marks = ",".join("?" for _ in codes)
    cursor = con.execute(
        "SELECT code, pe_ttm, roe, revenue_yoy, updated_at FROM factor_snapshot WHERE code IN (%s)" % marks,
        list(codes),
    )
    return [
        {"code": str(row[0]), "pe_ttm": row[1], "roe": row[2], "revenue_yoy": row[3],
         "updated_at": row[4]}
        for row in cursor.fetchall()
    ]


def refresh(
    codes: Iterable[Any],
    *,
    report: Optional[str] = None,
    fetcher: Optional[MetricFetcher] = None,
    con: Optional[sqlite3.Connection] = None,
    force: bool = False,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Refresh the weekly cache for at most MAX_UNIVERSE codes, then rescore.

    Raises ValueError when the requested pool is larger than MAX_UNIVERSE: the
    market radar must read scores_for() instead of pulling 1000 symbols.
    """
    stamp = _now(now)
    wanted: List[str] = []
    for raw in codes or []:
        code = _code(raw)
        if code and code not in wanted:
            wanted.append(code)
    if len(wanted) > MAX_UNIVERSE:
        raise ValueError(
            "基本面因子池最多 %d 只（自选 + 流动性前 300），收到 %d 只；"
            "全市场雷达只能读缓存，不能实时拉取。" % (MAX_UNIVERSE, len(wanted))
        )
    if not wanted:
        return {"ok": True, "updated": [], "cached": [], "scored": 0, "missing": [],
                "warnings": ["没有待更新的代码"], "as_of": datetime.now().astimezone().isoformat()}
    own = con is None
    connection = _connect(con)
    warnings: List[str] = []
    try:
        existing = {row["code"]: row for row in _snapshot_rows(connection, wanted)}
        pending: List[str] = []
        cached: List[str] = []
        for code in wanted:
            row = existing.get(code)
            fresh = row is not None and (stamp - float(row.get("updated_at") or 0.0)) < CACHE_TTL_SECONDS
            if fresh and not force:
                cached.append(code)
            else:
                pending.append(code)
        fetched: Dict[str, Dict[str, Any]] = {}
        if pending:
            try:
                fetched = (fetcher or default_fetcher)(pending, report) or {}
            except Exception as exc:  # noqa: BLE001 - keep cached rows usable
                warnings.append("实时抓取失败，沿用旧缓存：%s" % exc)
            rows = []
            for code in pending:
                row = fetched.get(code) or {}
                rows.append({"code": code, "pe_ttm": row.get("pe_ttm"), "roe": row.get("roe"),
                             "revenue_yoy": row.get("revenue_yoy"), "source": row.get("source") or "hithink"})
            _upsert_snapshots(connection, rows, stamp)
        snapshots = _snapshot_rows(connection, wanted)
        scored = score_fundamentals(snapshots)
        stored = 0
        for record in scored.to_dict("records"):
            score = record.get("score")
            if score is None or score != score:
                continue
            connection.execute(
                "INSERT INTO factor_score (code, score, pe_score, roe_score, growth_score, coverage, computed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(code) DO UPDATE SET score=excluded.score, pe_score=excluded.pe_score, "
                "roe_score=excluded.roe_score, growth_score=excluded.growth_score, "
                "coverage=excluded.coverage, computed_at=excluded.computed_at",
                (record["code"], float(score), float(record["pe_score"]), float(record["roe_score"]),
                 float(record["growth_score"]), int(record["coverage"]), stamp),
            )
            stored += 1
        connection.commit()
        missing = [code for code in wanted if code not in {r["code"] for r in snapshots}]
    finally:
        if own:
            connection.close()
    return {
        "ok": True,
        "updated": pending,
        "cached": cached,
        "scored": stored,
        "missing": missing,
        "warnings": warnings,
        "report": report or latest_report_period(),
        "as_of": datetime.now().astimezone().isoformat(),
    }


def scores_for(
    codes: Iterable[Any],
    *,
    con: Optional[sqlite3.Connection] = None,
) -> Dict[str, Dict[str, Any]]:
    """Cache-only lookup used by the market radar. Never fetches."""
    wanted: List[str] = []
    for raw in codes or []:
        code = _code(raw)
        if code and code not in wanted:
            wanted.append(code)
    if not wanted:
        return {}
    own = con is None
    try:
        connection = _connect(con)
    except sqlite3.Error:
        return {}
    try:
        marks = ",".join("?" for _ in wanted)
        cursor = connection.execute(
            "SELECT code, score, pe_score, roe_score, growth_score, coverage, computed_at "
            "FROM factor_score WHERE code IN (%s)" % marks,
            wanted,
        )
        out: Dict[str, Dict[str, Any]] = {}
        for row in cursor.fetchall():
            out[str(row[0])] = {
                "score": float(row[1]),
                "pe_score": float(row[2]),
                "roe_score": float(row[3]),
                "growth_score": float(row[4]),
                "coverage": int(row[5]),
                "computed_at": row[6],
            }
        return out
    except sqlite3.Error:
        return {}
    finally:
        if own:
            connection.close()


def build_universe(
    watchlist: Iterable[Any],
    liquidity_ranked: Iterable[Any],
    *,
    liquidity_limit: int = 300,
    limit: int = MAX_UNIVERSE,
) -> List[str]:
    """Watchlist first, then the top liquidity names, deduped and capped."""
    out: List[str] = []
    ranked = list(liquidity_ranked or [])[:max(int(liquidity_limit), 0)]
    for raw in list(watchlist or []) + ranked:
        code = _code(raw)
        if code and code not in out:
            out.append(code)
    return out[:max(int(limit), 0)]


def liquidity_pool_detail(limit: int = 300, *, as_of: Optional[str] = None, con: Any = None) -> List[Dict[str, Any]]:
    """Top-N liquid A-share names plus the exact observations behind the rank.

    Ranking is 20-session average turnover, the same liquidity definition the
    market radar uses; ETFs and funds are excluded so the pool stays comparable.
    Returning the member evidence lets a sweep archive freeze *why* a name was in
    the pool instead of only the final code list.
    """
    try:
        from workbench.core import market_dump
    except Exception:  # noqa: BLE001 - a missing DuckDB must not break the page
        return []
    own = con is None
    if own:
        try:
            con = market_dump.connect(read_only=True)
        except Exception:  # noqa: BLE001
            return []
    try:
        day = market_dump.latest_trade_date(as_of, con=con)
        if not day:
            return []
        rows = con.execute(
            "SELECT thscode, AVG(turnover), COUNT(*), MIN(trade_date), MAX(trade_date) "
            "FROM daily_bars "
            "WHERE trade_date IN (SELECT trade_date FROM ("
            "  SELECT DISTINCT trade_date FROM daily_bars"
            "  WHERE trade_date <= CAST(? AS DATE) AND adjusted = 'none' AND " + market_dump.ETF +
            "  ORDER BY trade_date DESC LIMIT 20)) AND adjusted = 'none' "
            "AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' "
            "         OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ') "
            "GROUP BY thscode HAVING COUNT(*) = COUNT(DISTINCT trade_date) AND COUNT(*) >= 15 "
            "ORDER BY AVG(turnover) DESC, thscode LIMIT ?",
            [day, int(limit)],
        ).fetchall()
        out: List[Dict[str, Any]] = []
        seen = set()
        for row in rows:
            code = _code(row[0] if row else "")
            if not code or code in seen:
                continue
            seen.add(code)
            avg_turnover = None
            try:
                avg_turnover = float(row[1]) if row[1] is not None else None
            except (TypeError, ValueError):
                pass
            sessions = None
            try:
                sessions = int(row[2]) if row[2] is not None else None
            except (TypeError, ValueError):
                pass
            out.append({
                "rank": len(out) + 1,
                "symbol": code,
                "avg_turnover": avg_turnover,
                "sessions": sessions,
                "first_day": str(row[3])[:10] if len(row) > 3 and row[3] is not None else "",
                "last_day": str(row[4])[:10] if len(row) > 4 and row[4] is not None else "",
            })
        return out
    except Exception:  # noqa: BLE001 - standalone liquidity ranking is advisory
        if not own:
            raise
        return []
    finally:
        if own:
            con.close()


def liquidity_pool(limit: int = 300, *, as_of: Optional[str] = None, con: Any = None) -> List[str]:
    """Top-N liquid A-share codes from local DuckDB bars (never the network)."""
    return [item["symbol"] for item in liquidity_pool_detail(limit, as_of=as_of, con=con)]
