# -*- coding: utf-8 -*-
"""Historical radar review: persist scan batches and attribute forward returns.

V6.5.0, V8.0.0 strategy-aware.  This module is deliberately read-only with
respect to the trading engine: it never scans, never writes price caches and
never produces orders.  Batches saved after V8.0.0 also carry the radar
strategy, its parameters and the 3x3 robustness grade; old batches are labelled
"unlabeled" or inferred from their saved parameters and never get a fake
robustness grade.
It reads saved radar snapshots plus the local DuckDB daily bars and computes
purely descriptive statistics (T+N return, excess return, MAE/MFE).

Definitions
-----------
entry        : next trading day open after the scan date (T+1 open).
T+N return   : T+N close / T+1 open - 1 (N=1 is the entry day close).
excess       : T+N return - equal-weight all-A close-to-close benchmark over
               the same calendar window (scan-date close -> T+N close).
MAE / MFE    : min low / max high inside the T+1..T+N window, relative to the
               entry price.
Incomplete horizons are reported as pending, never filled with zeros.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from workbench.core import radar_strategy

ROOT = Path(__file__).resolve().parents[2]
HISTORY_PATH = ROOT / "reports" / "radar_history.json"
SCHEMA_VERSION = 2
HORIZONS = (1, 3, 5, 10)
HORIZON_LABELS = {1: "T+1", 3: "T+3", 5: "T+5", 10: "T+10"}
BENCHMARK_LABEL = "全市场等权（DuckDB 收盘）"
MIN_BEST_SAMPLES = 5

PriceLoader = Callable[[str, str, str], Sequence[Mapping[str, Any]]]
BenchmarkLoader = Callable[[str, str], Mapping[str, float]]


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------
def _json_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def empty_history() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "note": "同一扫描范围同一交易日只保留最后一次扫描（当日最终版）。",
        "batches": [],
    }


def load_history(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else HISTORY_PATH
    payload = _json_load(target)
    if not payload:
        return empty_history()
    batches = payload.get("batches")
    if not isinstance(batches, list):
        batches = []
    return {
        "schema_version": int(payload.get("schema_version") or SCHEMA_VERSION),
        "updated_at": payload.get("updated_at"),
        "note": payload.get("note") or empty_history()["note"],
        "batches": [row for row in batches if isinstance(row, dict)],
    }


def save_history(history: Dict[str, Any], path: Optional[Path] = None) -> Path:
    target = Path(path) if path is not None else HISTORY_PATH
    payload = dict(history or {})
    payload["schema_version"] = SCHEMA_VERSION
    payload["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    payload.setdefault("note", empty_history()["note"])
    _atomic_write(target, payload)
    return target


# ---------------------------------------------------------------------------
# environment snapshot
# ---------------------------------------------------------------------------
def temperature_bucket(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "未知"
    if number < 30.0:
        return "冰点(<30)"
    if number > 70.0:
        return "过热(>70)"
    return "震荡(30-70)"


def _macro_risk_for(day: str, legacy_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read risk level from the local legacy macro context only when dates match."""
    path = Path(legacy_path) if legacy_path else ROOT / "data" / "cache" / "macro_legacy_context.json"
    payload = _json_load(path)
    if not payload:
        return {"level": None, "source": None, "date": None}
    source_day = str(payload.get("date") or payload.get("report_date") or "")[:10]
    level = payload.get("risk_level")
    if source_day != day or level not in ("高", "中", "低"):
        return {"level": None, "source": None, "date": source_day or None}
    return {"level": level, "source": str(path), "date": source_day}


def resolve_environment(
    scan_date: str,
    *,
    history_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    breadth_func: Optional[Callable[[str], Mapping[str, Any]]] = None,
    macro_legacy_path: Optional[Path] = None,
) -> Dict[str, Any]:
    day = str(scan_date or "")[:10]
    temperature = None
    source = None
    if history_rows is None:
        try:
            from workbench.core import market_history

            history_rows = market_history.load_history(limit=4000)
        except Exception:
            history_rows = []
    for row in history_rows or []:
        if str(row.get("trade_date") or "")[:10] == day:
            temperature = (row.get("temperature") or {}).get("score") if isinstance(row.get("temperature"), dict) else row.get("temperature")
            source = "market_history"
            break
    if temperature is None:
        fetch = breadth_func
        if fetch is None:
            try:
                from workbench.core import market_dashboard

                fetch = market_dashboard.duckdb_breadth
            except Exception:
                fetch = None
        if fetch is not None:
            try:
                payload = fetch(day) or {}
                if str(payload.get("trade_date") or "")[:10] == day:
                    value = payload.get("temperature")
                    temperature = value.get("score") if isinstance(value, dict) else value
                    source = "duckdb_local"
            except Exception:
                temperature = None
    risk = _macro_risk_for(day, macro_legacy_path) if day else {"level": None}
    return {
        "scan_date": day,
        "market_temperature": float(temperature) if temperature is not None else None,
        "temperature_bucket": temperature_bucket(temperature),
        "temperature_source": source,
        "macro_risk": risk.get("level"),
        "macro_risk_bucket": risk.get("level") or "未知",
        "macro_risk_source": risk.get("source"),
    }


# ---------------------------------------------------------------------------
# multi-signal resonance
# ---------------------------------------------------------------------------
def signal_tags(match: Mapping[str, Any]) -> List[str]:
    tags_seen: List[str] = ["技术面"]
    concepts = match.get("concepts") or []
    strength = match.get("concept_strength")
    if concepts or (strength is not None and float(strength or 0) > 0):
        tags_seen.append("概念面")
    if any(match.get(key) for key in ("dragon", "dragon_tiger", "net_inflow", "main_net_inflow", "fund_flow")):
        tags_seen.append("资金面")
    if any(match.get(key) for key in ("anomaly", "news", "event", "announcement")):
        tags_seen.append("事件面")
    return tags_seen


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _robustness_fields(value: Any) -> Dict[str, Any]:
    """Keep a compact robustness summary; never invent one for old rows."""
    if not isinstance(value, Mapping):
        return {"label": "", "grade": "", "score": None, "hits": None, "total": None, "ratio": None}
    return {
        "label": str(value.get("label") or ""),
        "grade": str(value.get("grade") or ""),
        "score": _as_float(value.get("score")),
        "hits": int(value.get("hits") or 0) if value.get("hits") is not None else None,
        "total": int(value.get("total") or 0) if value.get("total") is not None else None,
        "ratio": _as_float(value.get("ratio")),
    }


def _normalise_item(match: Mapping[str, Any]) -> Dict[str, Any]:
    tags_seen = signal_tags(match)
    return {
        "symbol": str(match.get("symbol") or "").strip(),
        "name": str(match.get("name") or "").strip(),
        "price": _as_float(match.get("price")),
        "date": str(match.get("date") or "")[:10],
        "reason": str(match.get("reason") or ""),
        "signals": tags_seen,
        "resonance": len(tags_seen) >= 2,
        "resonance_label": "多信号共振" if len(tags_seen) >= 2 else "单信号",
        "sector": match.get("sector"),
        "concepts": list(match.get("concepts") or [])[:8],
        "strategy": str(match.get("strategy") or ""),
        "strategy_label": str(match.get("strategy_label") or ""),
        "robustness": _robustness_fields(match.get("robustness")),
        "adx": _as_float(match.get("adx")),
        "breakout_high": _as_float(match.get("breakout_high")),
        "bb_lower": _as_float(match.get("bb_lower")),
        "rsi": _as_float(match.get("rsi")),
        "volume_ratio": _as_float(match.get("volume_ratio")),
        "atr_pct": _as_float(match.get("atr_pct")),
    }


def _batch_strategy(batch: Mapping[str, Any]) -> tuple:
    """Return (strategy_id, label, inferred) for a batch.

    Old batches have no strategy field.  A saved bb_window means the Bollinger
    branch; a saved breakout_window means the momentum branch.  That inference
    is marked and never adds a robustness grade.
    """
    raw = str(batch.get("strategy") or ((batch.get("params") or {}).get("strategy") or "")).strip()
    inferred = bool(batch.get("strategy_inferred"))
    if not raw:
        params = batch.get("params") or {}
        if "bb_window" in params or "bb_k" in params:
            raw = radar_strategy.STRATEGY_BOLLINGER
            inferred = True
        elif "breakout_window" in params:
            raw = radar_strategy.STRATEGY_MOMENTUM
            inferred = True
    if not raw:
        return "unlabeled", "未标注", False
    try:
        sid = radar_strategy.normalize_strategy(raw)
    except (TypeError, ValueError):
        return "unlabeled", "未标注", False
    label = radar_strategy.strategy_label(sid)
    if inferred:
        label += "（旧批次推断）"
    return sid, label, inferred


def dedupe_items(items: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Keep the first row per (symbol, date) and drop later duplicates.

    V6.13.0.  The review page draws one mini K-line per row and Streamlit
    requires every chart key to be unique inside a render.  A scan can
    match the same stock twice (several concepts, rescan overlap) and two
    batches on the same scan date (self-selected + full-market) can flag
    the same symbol, so uniqueness is enforced where the rows are built.
    """
    seen = set()
    out: List[Mapping[str, Any]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or "").strip()
        day = str(item.get("date") or "")[:10]
        if not symbol:
            continue
        key = (symbol, day)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def build_batch(
    result: Mapping[str, Any],
    scope: str,
    *,
    environment: Optional[Mapping[str, Any]] = None,
    recorded_at: Optional[str] = None,
) -> Dict[str, Any]:
    scan_date = str(result.get("scan_date") or "")[:10]
    if not scan_date:
        raise ValueError("扫描结果缺少 scan_date")
    env = dict(environment or resolve_environment(scan_date))
    matches = list(result.get("matches") or [])
    strategy, strategy_label, strategy_inferred = _batch_strategy({
        "strategy": result.get("strategy"),
        "params": result.get("params") or {},
    })
    items = dedupe_items([_normalise_item(row) for row in matches if row.get("symbol")])
    if strategy != "unlabeled":
        for item in items:
            if not item.get("strategy"):
                item["strategy"] = strategy
                item["strategy_label"] = strategy_label
    return {
        "batch_id": "%s:%s" % (scope, scan_date),
        "scan_id": result.get("scan_id"),
        "scope": scope,
        "scan_date": scan_date,
        "recorded_at": recorded_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "saved_at": result.get("saved_at"),
        "params": result.get("params") or {},
        "strategy": strategy,
        "strategy_label": strategy_label,
        "strategy_inferred": strategy_inferred,
        "triggered": int(result.get("triggered") if result.get("triggered") is not None else len(matches)),
        "evaluated": int(result.get("evaluated") or 0),
        "universe": int(result.get("universe") or result.get("symbols_total") or 0),
        "environment": env,
        "items": items,
    }


def record_scan(
    result: Mapping[str, Any],
    scope: str,
    *,
    history_path: Optional[Path] = None,
    environment: Optional[Mapping[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Upsert one batch (scope + scan_date) and persist atomically."""
    stamp = (now or datetime.now()).astimezone().isoformat(timespec="seconds")
    batch = build_batch(result, scope, environment=environment, recorded_at=stamp)
    history = load_history(history_path)
    batches = [row for row in history.get("batches") or [] if row.get("batch_id") != batch["batch_id"]]
    batches.append(batch)
    batches.sort(key=lambda row: (str(row.get("scan_date") or ""), str(row.get("scope") or "")))
    history["batches"] = batches
    path = save_history(history, history_path)
    return {"ok": True, "batch": batch, "path": str(path), "batch_id": batch["batch_id"]}


def record_scan_safe(result: Mapping[str, Any], scope: str, **kwargs: Any) -> Dict[str, Any]:
    try:
        return record_scan(result, scope, **kwargs)
    except Exception as exc:  # noqa: BLE001 - history must never break a radar scan
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


# ---------------------------------------------------------------------------
# import pre-V6.5 scan files
# ---------------------------------------------------------------------------
def import_existing_scans(
    *,
    history_path: Optional[Path] = None,
    watchlist_dir: Optional[Path] = None,
    market_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import the latest saved scan per (scope, scan_date).

    Older scan files predate radar_history.json.  Importing every intraday
    repeat would swamp the review (hundreds of near-identical batches), so only
    the last save of each day/scope is kept.  Missing environment data stays
    unknown; it is never reconstructed from a different day.
    """
    watch_dir = Path(watchlist_dir) if watchlist_dir else ROOT / "reports" / "radar_scans"
    mkt_dir = Path(market_dir) if market_dir else ROOT / "reports" / "market_scans"
    chosen: Dict[tuple, Dict[str, Any]] = {}
    for scope, directory, prefix in (
        ("watchlist", watch_dir, "radar_"),
        ("market", mkt_dir, "market_radar_"),
    ):
        if not directory.exists():
            continue
        for path in sorted(directory.glob(prefix + "*.json")):
            payload = _json_load(path)
            if not payload or not payload.get("scan_date"):
                continue
            key = (scope, str(payload.get("scan_date"))[:10])
            payload = dict(payload)
            payload.setdefault("scan_id", path.stem[len(prefix):])
            payload["saved_at"] = payload.get("saved_at") or path.stem
            old = chosen.get(key)
            if old is None or str(payload.get("saved_at")) >= str(old.get("saved_at")):
                chosen[key] = payload
    history = load_history(history_path)
    known = {row.get("batch_id") for row in history.get("batches") or []}
    imported = 0
    skipped = 0
    batches = list(history.get("batches") or [])
    for (scope, _day), payload in sorted(chosen.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        try:
            batch = build_batch(payload, scope)
        except Exception:
            skipped += 1
            continue
        if batch["batch_id"] in known:
            skipped += 1
            continue
        batches.append(batch)
        known.add(batch["batch_id"])
        imported += 1
    batches.sort(key=lambda row: (str(row.get("scan_date") or ""), str(row.get("scope") or "")))
    history["batches"] = batches
    path = save_history(history, history_path)
    return {"ok": True, "imported": imported, "skipped": skipped, "path": str(path), "batches": len(batches)}


# ---------------------------------------------------------------------------
# DuckDB market data
# ---------------------------------------------------------------------------
def _iso(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
    return str(value or "")[:10]


class DuckDBMarketData:
    """One read-only DuckDB connection, cached per symbol for the review."""

    def __init__(self) -> None:
        from workbench.core import market_dump

        self._con = market_dump.connect(read_only=True)
        self._price_cache: Dict[tuple, List[Dict[str, Any]]] = {}

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:
            pass

    def __enter__(self) -> "DuckDBMarketData":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def prices(self, symbol: str, start: str, end: str) -> List[Dict[str, Any]]:
        from workbench.core import hithink_api

        thscode = hithink_api.to_thscode(symbol)
        if not thscode:
            return []
        key = (str(thscode), str(start)[:10], str(end)[:10])
        if key in self._price_cache:
            return self._price_cache[key]
        rows = self._con.execute(
            "SELECT trade_date, open, high, low, close, volume FROM daily_bars "
            "WHERE thscode = ? AND trade_date >= CAST(? AS DATE) AND trade_date <= CAST(? AS DATE) "
            "ORDER BY trade_date",
            [str(thscode), str(start)[:10], str(end)[:10]],
        ).fetchall()
        out = []
        for trade_date, open_, high, low, close, volume in rows:
            if None in (open_, high, low, close) or float(open_) <= 0 or float(close) <= 0:
                continue
            out.append(
                {
                    "date": _iso(trade_date),
                    "open": float(open_),
                    "high": float(high),
                    "low": float(low),
                    "close": float(close),
                    "volume": float(volume or 0.0),
                }
            )
        if not out:
            # ETF/LOF watchlist symbols are not in the A-share DuckDB; fall back
            # to the local PIT-safe none cache so the review still covers them.
            try:
                from workbench.core import data as data_module

                frame = data_module.load_bars(
                    str(symbol), start=str(start)[:10], end=str(end)[:10], as_of=str(end)[:10], adjust="none"
                )
                for row in frame.to_dict("records"):
                    day = _iso(row.get("date"))
                    values = [row.get("open"), row.get("high"), row.get("low"), row.get("close")]
                    if day and all(value is not None for value in values) and float(row.get("open") or 0) > 0:
                        out.append(
                            {
                                "date": day,
                                "open": float(row["open"]),
                                "high": float(row["high"]),
                                "low": float(row["low"]),
                                "close": float(row["close"]),
                                "volume": float(row.get("volume") or 0.0),
                            }
                        )
            except Exception:
                out = []
        self._price_cache[key] = out
        return out

    def ohlc(self, symbol: str, start: str, end: str) -> List[Dict[str, Any]]:
        return self.prices(symbol, start, end)

    def market_returns(self, start: str, end: str) -> Dict[str, float]:
        """Equal-weight raw price returns over adjacent observed market sessions."""
        from workbench.core import market_dump

        start, end = market_dump.bar_window(start, end)
        days = self._con.execute(
            "SELECT DISTINCT trade_date FROM daily_bars WHERE trade_date BETWEEN ?::DATE AND ?::DATE "
            "UNION SELECT MAX(trade_date) FROM daily_bars WHERE trade_date < ?::DATE ORDER BY 1",
            [start, end, start],
        ).fetchall()
        ordered = [_iso(day) for (day,) in days if day is not None]
        keys = list(zip(ordered, ordered[1:]))
        out = self.market_return_intervals(keys)
        return {last: out[(first, last)] for first, last in keys if (first, last) in out}

    def market_return_intervals(self, intervals: Sequence[tuple[str, str]]) -> Dict[tuple[str, str], float]:
        """Equal-weight each exact pair, never carry a symbol over a missing endpoint."""
        from workbench.core import market_dump

        pairs = sorted({market_dump.bar_window(first, last) for first, last in intervals})
        if any(first >= last for first, last in pairs):
            raise ValueError("market return intervals must strictly increase")
        if not pairs:
            return {}
        starts, ends = zip(*pairs)
        rows = self._con.execute(
            """
            WITH req AS (
                SELECT unnest(?::DATE[]) AS first_day, unnest(?::DATE[]) AS last_day
            ), endpoints AS (
                SELECT first_day AS trade_date FROM req UNION SELECT last_day FROM req
            ), valid AS (
                SELECT b.trade_date, b.thscode, MAX(b.close) AS px
                FROM daily_bars b JOIN endpoints e USING (trade_date)
                WHERE b.adjusted = 'none' AND b.close > 0 AND isfinite(b.close)
                  AND regexp_full_match(b.thscode, '(60|68)[0-9]{4}[.]SH|(00|30)[0-9]{4}[.]SZ|(4[0-9]|8[0-9])[0-9]{4}[.]BJ|920[0-9]{3}[.]BJ')
                GROUP BY b.trade_date, b.thscode HAVING COUNT(*) = 1
            )
            SELECT r.first_day, r.last_day, AVG(b.px / a.px - 1.0)
            FROM req r JOIN valid a ON a.trade_date = r.first_day
            JOIN valid b ON b.trade_date = r.last_day AND b.thscode = a.thscode
            GROUP BY r.first_day, r.last_day
            """,
            [list(starts), list(ends)],
        ).fetchall()
        return {(_iso(first), _iso(last)): float(value) for first, last, value in rows if value is not None}


def load_ohlc(symbol: str, start: str, end: str) -> List[Dict[str, Any]]:
    with DuckDBMarketData() as db:
        return db.ohlc(symbol, start, end)


# ---------------------------------------------------------------------------
# forward evaluation
# ---------------------------------------------------------------------------
def _benchmark_cumulative(returns: Mapping[str, float], days: Sequence[str]) -> Optional[float]:
    value = 1.0
    used = 0
    for day in days:
        if day not in returns:
            return None
        value *= 1.0 + float(returns[day])
        used += 1
    return value - 1.0 if used else None


def evaluate_item(
    item: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    as_of: str,
    price_loader: PriceLoader,
    benchmark_returns: Mapping[str, float],
) -> Dict[str, Any]:
    symbol = str(item.get("symbol") or "")
    scan_day = str(batch.get("scan_date") or "")[:10]
    out = dict(item)
    out["horizons"] = {str(n): {"status": "pending", "reason": "无后续行情"} for n in HORIZONS}
    if not symbol or not scan_day or as_of <= scan_day:
        out["entry_date"] = None
        out["entry_price"] = None
        return out
    try:
        rows = list(price_loader(symbol, scan_day, as_of) or [])
    except Exception as exc:  # noqa: BLE001 - one symbol must not break a review
        out["horizons"] = {str(n): {"status": "error", "reason": str(exc)[:160]} for n in HORIZONS}
        return out
    rows = [row for row in rows if str(row.get("date") or "")[:10] > scan_day]
    rows.sort(key=lambda row: str(row.get("date")))
    if not rows:
        out["entry_date"] = None
        out["entry_price"] = None
        return out
    entry = rows[0]
    entry_price = _as_float(entry.get("open"))
    if not entry_price or entry_price <= 0:
        out["entry_date"] = _iso(entry.get("date"))
        out["entry_price"] = None
        return out
    out["entry_date"] = _iso(entry.get("date"))
    out["entry_price"] = entry_price
    for n in HORIZONS:
        if len(rows) < n:
            out["horizons"][str(n)] = {
                "status": "pending",
                "reason": "待 %d 个交易日" % n,
                "entry_date": out["entry_date"],
            }
            continue
        window = rows[:n]
        last = window[-1]
        close = _as_float(last.get("close"))
        if close is None:
            out["horizons"][str(n)] = {"status": "pending", "reason": "收盘价缺失"}
            continue
        ret = close / entry_price - 1.0
        days = [_iso(row.get("date")) for row in window]
        bench = _benchmark_cumulative(benchmark_returns, days)
        lows = [_as_float(row.get("low")) for row in window]
        highs = [_as_float(row.get("high")) for row in window]
        lows = [value for value in lows if value is not None and value > 0]
        highs = [value for value in highs if value is not None and value > 0]
        out["horizons"][str(n)] = {
            "status": "complete" if bench is not None else "partial",
            "entry_date": out["entry_date"],
            "end_date": _iso(last.get("date")),
            "return": round(ret, 6),
            "benchmark_return": round(bench, 6) if bench is not None else None,
            "excess": round(ret - bench, 6) if bench is not None else None,
            "mae": round(min(lows) / entry_price - 1.0, 6) if lows else None,
            "mfe": round(max(highs) / entry_price - 1.0, 6) if highs else None,
            "days": n,
        }
    return out


def _horizon_stats(items: Sequence[Mapping[str, Any]], n: int) -> Dict[str, Any]:
    complete = []
    for item in items:
        row = (item.get("horizons") or {}).get(str(n)) or {}
        if row.get("status") == "complete" and row.get("excess") is not None:
            complete.append(row)
    sample = len(complete)
    return {
        "horizon": n,
        "label": HORIZON_LABELS[n],
        "samples": sample,
        "pending": sum(1 for item in items if (item.get("horizons") or {}).get(str(n), {}).get("status") == "pending"),
        "win_rate_abs": (sum(1 for row in complete if float(row.get("return") or 0.0) > 0) / sample) if sample else None,
        "win_rate_excess": (sum(1 for row in complete if float(row.get("excess") or 0.0) > 0) / sample) if sample else None,
        "avg_return": (sum(float(row.get("return") or 0.0) for row in complete) / sample) if sample else None,
        "avg_excess": (sum(float(row.get("excess") or 0.0) for row in complete) / sample) if sample else None,
        "avg_mae": (sum(float(row.get("mae") or 0.0) for row in complete if row.get("mae") is not None) / sample) if sample else None,
        "avg_mfe": (sum(float(row.get("mfe") or 0.0) for row in complete if row.get("mfe") is not None) / sample) if sample else None,
    }


def _outcome_counts(items: Sequence[Mapping[str, Any]], horizon: int = 3) -> Dict[str, Any]:
    """T+3 outcome buckets; one row belongs to exactly one bucket."""
    mature = pending = no_entry = no_benchmark = other = 0
    for item in items:
        if not item.get("entry_date"):
            no_entry += 1
            continue
        row = (item.get("horizons") or {}).get(str(horizon)) or {}
        status = str(row.get("status") or "")
        if status == "pending":
            pending += 1
        elif status == "complete" and row.get("excess") is not None:
            mature += 1
        elif status == "complete":
            no_benchmark += 1
        else:
            other += 1
    return {
        "horizon": int(horizon), "total": len(items), "mature": mature, "pending": pending,
        "no_entry": no_entry, "no_benchmark": no_benchmark, "other": other,
    }


def _summarise_items(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    stats = {str(n): _horizon_stats(items, n) for n in HORIZONS}
    return {
        "items_total": len(items),
        "items_with_entry": sum(1 for item in items if item.get("entry_date")),
        "horizons": stats,
        "outcomes": _outcome_counts(items, 3),
    }


def _best_horizon(horizon_stats: Mapping[str, Mapping[str, Any]], total_samples: int) -> Optional[Dict[str, Any]]:
    candidates = [row for row in horizon_stats.values() if int(row.get("samples") or 0) > 0]
    if not candidates:
        return None
    threshold = max(MIN_BEST_SAMPLES, int(total_samples * 0.1))
    qualified = [row for row in candidates if int(row.get("samples") or 0) >= threshold]
    pool = qualified or candidates
    return max(pool, key=lambda row: (float(row.get("avg_excess") or -9e9), int(row.get("samples") or 0)))


def _group_environment(batches: Sequence[Mapping[str, Any]], label_key: str) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for batch in batches:
        env = batch.get("environment") or {}
        bucket = str(env.get(label_key) or "未知")
        node = grouped.setdefault(bucket, {"bucket": bucket, "batches": 0, "items_total": 0, "_items": []})
        node["batches"] += 1
        items = list(batch.get("items") or [])
        node["items_total"] += len(items)
        node["_items"].extend(items)
    out = []
    for node in grouped.values():
        items = node.pop("_items")
        stats = _summarise_items(items)
        node["horizons"] = stats["horizons"]
        node["items_with_entry"] = stats["items_with_entry"]
        out.append(node)
    order = {"冰点(<30)": 0, "震荡(30-70)": 1, "过热(>70)": 2, "未知": 9}
    out.sort(key=lambda row: order.get(row["bucket"], 5))
    return out


def _group_strategies(batches: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Group evaluated batches by radar strategy for the review page."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for batch in batches:
        sid, label, inferred = _batch_strategy(batch)
        node = grouped.setdefault(sid, {
            "strategy": sid, "strategy_label": label, "inferred": inferred,
            "batches": 0, "triggered": 0, "_items": [],
        })
        node["batches"] += 1
        node["triggered"] += int(batch.get("triggered") or 0)
        node["_items"].extend(list(batch.get("items") or []))
    out = []
    for node in grouped.values():
        items = node.pop("_items")
        stats = _summarise_items(items)
        t3 = stats["horizons"].get("3") or {}
        node["items_total"] = stats["items_total"]
        node["items_with_entry"] = stats["items_with_entry"]
        node["t3_samples"] = t3.get("samples")
        node["t3_win_rate"] = t3.get("win_rate_excess")
        node["t3_excess"] = t3.get("avg_excess")
        out.append(node)
    out.sort(key=lambda row: (-int(row.get("batches") or 0), str(row.get("strategy_label"))))
    return out


def _diagnosis(review: Mapping[str, Any]) -> str:
    summary = review.get("summary") or {}
    best = summary.get("best_horizon")
    if not best or not best.get("samples"):
        return "历史信号尚无可用的前向行情（本地 DuckDB 数据不足），暂不做周期与胜率判断。"
    wr = best.get("win_rate_excess")
    avg = best.get("avg_excess")
    parts = [
        "历史 %d 个批次、%d 个触发信号；%s 样本 %d 个，超额胜率 %.1f%%、平均超额 %+.2f%%。"
        % (
            summary.get("batches") or 0,
            summary.get("items_total") or 0,
            best.get("label"),
            best.get("samples") or 0,
            (wr or 0.0) * 100.0,
            (avg or 0.0) * 100.0,
        )
    ]
    groups = (review.get("environment") or {}).get("temperature") or []
    known = [row for row in groups if row.get("bucket") != "未知" and row.get("horizons")]
    if known:
        chunks = []
        for row in known:
            t3 = (row.get("horizons") or {}).get("3") or {}
            if t3.get("samples"):
                chunks.append("%s 组 T+3 超额胜率 %.1f%%" % (row["bucket"], (t3.get("win_rate_excess") or 0) * 100.0))
        if chunks:
            parts.append("环境归因：" + "，".join(chunks) + "。")
    horizon_rows = list((review.get("overall") or {}).get("horizons", {}).values())
    complete = [row for row in horizon_rows if row.get("samples")]
    if len(complete) >= 2:
        first, last = complete[0], complete[-1]
        if first.get("avg_excess") is not None and last.get("avg_excess") is not None and first["samples"] >= 5 and last["samples"] >= 5:
            parts.append(
                "持有周期从 %s 拉长到 %s，平均超额由 %+.2f%% 变为 %+.2f%%，请按衰减方向决定是否缩短持有期。"
                % (first["label"], last["label"], first["avg_excess"] * 100.0, last["avg_excess"] * 100.0)
            )
    strategies = [row for row in (review.get("strategies") or []) if int(row.get("t3_samples") or 0) >= MIN_BEST_SAMPLES]
    if len(strategies) > 1:
        ranked = sorted(strategies, key=lambda row: float(row.get("t3_excess") if row.get("t3_excess") is not None else -9e9), reverse=True)
        best_s, worst_s = ranked[0], ranked[-1]
        parts.append(
            "策略维度：%s T+3 平均超额 %+.2f%%（样本 %d），%s 为 %+.2f%%（样本 %d）；两组样本都不大，只能当作分组描述。"
            % (
                best_s.get("strategy_label") or best_s.get("strategy") or "—",
                float(best_s.get("t3_excess") or 0.0) * 100.0, int(best_s.get("t3_samples") or 0),
                worst_s.get("strategy_label") or worst_s.get("strategy") or "—",
                float(worst_s.get("t3_excess") or 0.0) * 100.0, int(worst_s.get("t3_samples") or 0),
            )
        )
    parts.append("建议：把复盘只当作样本内描述，不构成收益承诺；样本少于 20 个时不要据此加仓。")
    return "".join(parts)


def build_review(
    history: Optional[Mapping[str, Any]] = None,
    *,
    as_of: Optional[str] = None,
    price_loader: Optional[PriceLoader] = None,
    benchmark_loader: Optional[BenchmarkLoader] = None,
) -> Dict[str, Any]:
    payload = dict(history or load_history())
    batches = [dict(row) for row in payload.get("batches") or [] if isinstance(row, dict)]
    as_of_day = str(as_of or "").strip()[:10]
    own_db: Optional[DuckDBMarketData] = None
    if price_loader is None or benchmark_loader is None:
        own_db = DuckDBMarketData()
        if price_loader is None:
            price_loader = own_db.prices
        if benchmark_loader is None:
            benchmark_loader = own_db.market_returns
        if not as_of_day:
            try:
                from workbench.core import market_dump

                as_of_day = str(market_dump.latest_trade_date() or "")[:10]
            except Exception:
                as_of_day = ""
    try:
        scan_days = [str(row.get("scan_date") or "")[:10] for row in batches if row.get("scan_date")]
        start_day = min(scan_days) if scan_days else (as_of_day or "")
        benchmark = dict(benchmark_loader(start_day, as_of_day) or {}) if start_day and as_of_day else {}
        evaluated = []
        raw_signals = 0
        for batch in batches:
            if not batch.get("environment"):
                batch["environment"] = resolve_environment(str(batch.get("scan_date") or ""))
            # V6.13.0: stored history may already contain duplicated rows from
            # an older scan, so dedupe again before the page keys one chart per row.
            raw_signals += sum(1 for item in (batch.get("items") or []) if isinstance(item, Mapping))
            raw_items = dedupe_items(batch.get("items") or [])
            items = [
                evaluate_item(
                    item,
                    batch,
                    as_of=as_of_day,
                    price_loader=price_loader,
                    benchmark_returns=benchmark,
                )
                for item in raw_items
            ]
            batch["items"] = items
            batch["stats"] = _summarise_items(items)
            evaluated.append(batch)
        all_items: List[Mapping[str, Any]] = []
        for batch in evaluated:
            all_items.extend(batch.get("items") or [])
        overall = _summarise_items(all_items)
        unique_events = len(dedupe_items(all_items))
        total_samples = sum(int(row.get("samples") or 0) for row in overall["horizons"].values())
        best = _best_horizon(overall["horizons"], total_samples)
        review = {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of_day,
            "history_updated_at": payload.get("updated_at"),
            "benchmark": BENCHMARK_LABEL,
            "method_note": "个股 T+1 开盘入场、T+N 收盘统计；基准为全市场等权收盘（扫描日收盘→T+N 收盘），入场时点差异见报告。",
            "batches": evaluated,
            "overall": overall,
            "summary": {
                "batches": len(evaluated),
                "items_total": len(all_items),
                "items_with_entry": overall["items_with_entry"],
                "overall_win_rate_excess": (best or {}).get("win_rate_excess"),
                "avg_excess": (best or {}).get("avg_excess"),
                "best_horizon": best,
                "best_horizon_label": (best or {}).get("label"),
                "signals": {
                    "raw": raw_signals, "deduped": len(all_items), "unique_events": unique_events,
                    "duplicates_removed": raw_signals - unique_events,
                },
                "outcomes": overall.get("outcomes") or {},
            },
            "environment": {
                "temperature": _group_environment(evaluated, "temperature_bucket"),
                "macro_risk": _group_environment(evaluated, "macro_risk_bucket"),
            },
            "strategies": _group_strategies(evaluated),
        }
        review["diagnosis"] = _diagnosis(review)
        return review
    finally:
        if own_db is not None:
            own_db.close()


def review_series(review: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for batch in review.get("batches") or []:
        t3 = ((batch.get("stats") or {}).get("horizons") or {}).get("3") or {}
        env = batch.get("environment") or {}
        sid, label, _inferred = _batch_strategy(batch)
        out.append(
            {
                "batch_id": batch.get("batch_id"),
                "scan_date": batch.get("scan_date"),
                "scope": batch.get("scope"),
                "strategy": sid,
                "strategy_label": label,
                "temperature": env.get("market_temperature"),
                "temperature_bucket": env.get("temperature_bucket"),
                "macro_risk": env.get("macro_risk_bucket"),
                "triggered": batch.get("triggered"),
                "t3_excess": t3.get("avg_excess"),
                "t3_win_rate": t3.get("win_rate_excess"),
                "t3_samples": t3.get("samples"),
            }
        )
    return out
