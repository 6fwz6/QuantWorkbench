# -*- coding: utf-8 -*-
"""V7.2.0 P1: factor IC evaluation with six explicit states.

The core is deliberately pure: callers hand in per-date cross sections
({date_text: {symbol: value}}) plus the matching forward returns and get back
a state decision. Panel building (DuckDB daily bars) is isolated in
build_panels() so the statistics can be unit tested without a database.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = "v7.2.0"

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "factor_ic_cache.sqlite"

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient"

STATE_ALIVE = "alive"
STATE_REVERSED = "reversed"
STATE_DECAYING = "decaying"
STATE_CANDIDATE = "candidate"
STATE_DEAD = "dead"
STATE_INSUFFICIENT = "insufficient"
STATES = (
    STATE_ALIVE,
    STATE_REVERSED,
    STATE_DECAYING,
    STATE_CANDIDATE,
    STATE_DEAD,
    STATE_INSUFFICIENT,
)
STATE_LABELS_ZH = {
    STATE_ALIVE: "有效",
    STATE_REVERSED: "反向有效",
    STATE_DECAYING: "衰减中",
    STATE_CANDIDATE: "候选",
    STATE_DEAD: "失效",
    STATE_INSUFFICIENT: "数据不足",
}

TRAIN_RATIO = 0.60
FDR_Q = 0.10
MIN_OOS_OBS = 12
MIN_IC_ABS = 0.02
COVERAGE_MIN = 0.50
HORIZON = 5
MIN_TRAIN_OBS = 24
REBALANCE = 5
MIN_PAIRS = 8
DECAY_ALIVE = 0.30
DECAY_FAIL = 0.50
MIN_BARS = 80

FACTOR_LABELS_ZH = {
    "mom20": "20 日动量",
    "mom60": "60 日动量",
    "vol20": "20 日波动率",
    "turnover20": "20 日成交额均值",
    "volratio20": "20 日量比",
}


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _rank(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    order = array.argsort(kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    ordered = array[order]
    index = 0
    while index < len(array):
        stop = index
        while stop + 1 < len(array) and ordered[stop + 1] == ordered[index]:
            stop += 1
        average = (index + stop) / 2.0 + 1.0
        ranks[order[index:stop + 1]] = average
        index = stop + 1
    return ranks


def spearman(
    xs: Sequence[float], ys: Sequence[float], *, min_pairs: int = MIN_PAIRS
) -> Optional[float]:
    """Spearman rank correlation over the pairwise-complete part of xs/ys."""
    left: List[float] = []
    right: List[float] = []
    for x, y in zip(xs, ys):
        fx = _as_float(x)
        fy = _as_float(y)
        if fx is None or fy is None:
            continue
        left.append(fx)
        right.append(fy)
    if len(left) < max(3, int(min_pairs)):
        return None
    rx = _rank(left)
    ry = _rank(right)
    sx = float(rx.std())
    sy = float(ry.std())
    if sx <= 0.0 or sy <= 0.0:
        return None
    value = float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))
    return max(-1.0, min(1.0, value))


def cross_section_ic(
    values: Mapping[str, Mapping[str, Any]],
    returns: Mapping[str, Mapping[str, Any]],
    *,
    dates: Optional[Iterable[str]] = None,
    min_pairs: int = MIN_PAIRS,
) -> Tuple[List[Dict[str, Any]], float]:
    """Per-date rank IC plus the fraction of usable factor/return pairs."""
    if dates is None:
        days = sorted(set(values) & set(returns))
    else:
        days = [str(day) for day in dates]
    rows: List[Dict[str, Any]] = []
    possible = 0
    valid = 0
    for day in days:
        cell = values.get(day) or {}
        forward = returns.get(day) or {}
        universe = sorted(set(cell) | set(forward))
        possible += len(universe)
        pairs = sum(
            1
            for symbol in universe
            if _as_float(cell.get(symbol)) is not None
            and _as_float(forward.get(symbol)) is not None
        )
        valid += pairs
        ic = spearman(
            [cell.get(symbol) for symbol in universe],
            [forward.get(symbol) for symbol in universe],
            min_pairs=min_pairs,
        )
        if ic is None:
            continue
        rows.append({"date": str(day), "ic": float(ic), "pairs": int(pairs)})
    coverage = float(valid) / float(possible) if possible else 0.0
    return rows, coverage


def _mean_t(values: Sequence[Any]) -> Dict[str, Any]:
    clean = [float(v) for v in values if _as_float(v) is not None]
    count = len(clean)
    if count == 0:
        return {"mean": None, "sd": None, "t": None, "p": None, "n": 0}
    if count == 1:
        return {"mean": clean[0], "sd": None, "t": None, "p": None, "n": 1}
    array = np.asarray(clean, dtype=float)
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    if sd <= 1e-15:
        return {"mean": mean, "sd": 0.0, "t": None, "p": None, "n": count}
    t = mean / (sd / math.sqrt(count))
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return {
        "mean": mean,
        "sd": sd,
        "t": float(t),
        "p": float(min(1.0, max(0.0, p))),
        "n": count,
    }


def bh_fdr(p_values: Sequence[Any], *, q_threshold: float = FDR_Q) -> List[float]:
    """Benjamini-Hochberg adjusted q values, order preserved."""
    clean = [1.0 if p is None else float(p) for p in p_values]
    total = len(clean)
    if total == 0:
        return []
    order = sorted(range(total), key=lambda i: clean[i])
    adjusted = [1.0] * total
    running = 1.0
    for rank in range(total, 0, -1):
        index = order[rank - 1]
        running = min(running, clean[index] * total / rank)
        adjusted[index] = min(1.0, running)
    return adjusted


def evaluate(
    rows: Sequence[Mapping[str, Any]],
    *,
    coverage: float = 1.0,
    train_ratio: float = TRAIN_RATIO,
    min_train_obs: int = MIN_TRAIN_OBS,
    min_oos_obs: int = MIN_OOS_OBS,
    min_ic_abs: float = MIN_IC_ABS,
    coverage_min: float = COVERAGE_MIN,
    q_value: Optional[float] = None,
    q_threshold: float = FDR_Q,
    decay_alive: float = DECAY_ALIVE,
) -> Dict[str, Any]:
    """Classify one factor from its IC series (train first, out-of-sample last)."""
    ics = [float(row["ic"]) for row in rows if _as_float(row.get("ic")) is not None]
    count = len(ics)
    split = int(round(count * float(train_ratio)))
    train = ics[:split]
    oos = ics[split:]
    train_stats = _mean_t(train)
    oos_stats = _mean_t(oos)
    ic_train = train_stats["mean"]
    ic_oos = oos_stats["mean"]

    decay = None
    if ic_train is not None and ic_oos is not None and abs(float(ic_train)) > 1e-12:
        decay = (abs(float(ic_train)) - abs(float(ic_oos))) / abs(float(ic_train))

    train_sig = train_stats["p"] is not None and float(train_stats["p"]) < float(q_threshold)
    if q_value is not None:
        oos_sig = float(q_value) < float(q_threshold)
    else:
        oos_sig = oos_stats["p"] is not None and float(oos_stats["p"]) < float(q_threshold)
    same_sign = bool(
        ic_train is not None and ic_oos is not None and float(ic_train) * float(ic_oos) > 0.0
    )
    magnitude = abs(float(ic_oos)) if ic_oos is not None else 0.0

    note = ""
    if train_stats["n"] < int(min_train_obs):
        state = STATE_INSUFFICIENT
        note = "训练段有效截面 %d < %d" % (train_stats["n"], int(min_train_obs))
    elif oos_stats["n"] < int(min_oos_obs):
        state = STATE_INSUFFICIENT
        note = "样本外有效截面 %d < %d" % (oos_stats["n"], int(min_oos_obs))
    elif float(coverage) < float(coverage_min):
        state = STATE_INSUFFICIENT
        note = "覆盖率 %.0f%% 低于 %.0f%%" % (float(coverage) * 100.0, float(coverage_min) * 100.0)
    elif oos_sig and magnitude >= float(min_ic_abs) and same_sign and not train_sig:
        state = STATE_CANDIDATE
        note = "训练段不显著，样本外同号显著"
    elif oos_sig and magnitude >= float(min_ic_abs) and not same_sign:
        state = STATE_REVERSED
        note = "样本外符号反转：按反向因子使用或弃用"
    elif oos_sig and magnitude >= float(min_ic_abs) and decay is not None and decay > float(decay_alive):
        state = STATE_DECAYING
        note = "样本外衰减 %.0f%% 超过 %.0f%%" % (decay * 100.0, float(decay_alive) * 100.0)
    elif oos_sig and magnitude >= float(min_ic_abs):
        state = STATE_ALIVE
        note = "样本外同号显著且衰减可控"
    elif same_sign and ic_train is not None and abs(float(ic_train)) >= float(min_ic_abs):
        state = STATE_DECAYING
        note = "符号未变但样本外 |IC| %.3f 低于 %.3f" % (magnitude, float(min_ic_abs))
    else:
        state = STATE_DEAD
        note = "两段均不显著"

    return {
        "state": state,
        "state_label": STATE_LABELS_ZH.get(state, state),
        "note": note,
        "ic_train": ic_train,
        "ic_oos": ic_oos,
        "t_train": train_stats["t"],
        "p_train": train_stats["p"],
        "t_oos": oos_stats["t"],
        "p_oos": oos_stats["p"],
        "q": q_value,
        "decay": decay,
        "coverage": float(coverage),
        "train_obs": train_stats["n"],
        "oos_obs": oos_stats["n"],
        "same_sign": same_sign,
        "train_significant": bool(train_sig),
        "oos_significant": bool(oos_sig),
        "schema_version": SCHEMA_VERSION,
    }


def analyse(
    panel: Mapping[str, Mapping[str, Mapping[str, Any]]],
    returns: Mapping[str, Mapping[str, Any]],
    *,
    dates: Optional[Iterable[str]] = None,
    q_threshold: float = FDR_Q,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Evaluate several factors, applying BH-FDR across them as one family."""
    names = list(panel.keys())
    rows_by: Dict[str, List[Dict[str, Any]]] = {}
    coverage: Dict[str, float] = {}
    for name in names:
        rows, cover = cross_section_ic(panel[name], returns, dates=dates)
        rows_by[name] = rows
        coverage[name] = cover

    p_values: List[float] = []
    for name in names:
        ics = [row["ic"] for row in rows_by[name]]
        split = int(round(len(ics) * float(kwargs.get("train_ratio", TRAIN_RATIO))))
        stats = _mean_t(ics[split:])
        p_values.append(float(stats["p"]) if stats["p"] is not None else 1.0)
    q_values = bh_fdr(p_values, q_threshold=q_threshold)

    factors: Dict[str, Dict[str, Any]] = {}
    for name, q_value in zip(names, q_values):
        result = evaluate(
            rows_by[name],
            coverage=coverage[name],
            q_value=q_value,
            q_threshold=q_threshold,
            **kwargs,
        )
        result["q"] = q_value
        result["label_zh"] = FACTOR_LABELS_ZH.get(name, name)
        factors[name] = result

    return {
        "status": STATUS_OK,
        "schema_version": SCHEMA_VERSION,
        "factors": factors,
        "count": len(names),
        "alive": [n for n in names if factors[n]["state"] == STATE_ALIVE],
        "reversed": [n for n in names if factors[n]["state"] == STATE_REVERSED],
        "candidate": [n for n in names if factors[n]["state"] == STATE_CANDIDATE],
        "decaying": [n for n in names if factors[n]["state"] == STATE_DECAYING],
        "dead": [n for n in names if factors[n]["state"] == STATE_DEAD],
        "insufficient": [n for n in names if factors[n]["state"] == STATE_INSUFFICIENT],
        "coverage": coverage,
    }


def build_panels(
    symbols: Iterable[str],
    start: Any,
    end: Any,
    *,
    as_of: Any = None,
    rebalance: int = REBALANCE,
    horizon: int = HORIZON,
    min_bars: int = MIN_BARS,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Build factor cross sections and forward returns straight from DuckDB."""
    import pandas as pd

    from workbench.core import bar_reader

    frames: Dict[str, Any] = {}
    for symbol in symbols:
        code = str(symbol or "").strip()
        if not code:
            continue
        try:
            bars = bar_reader.market_bars(code, start, end, as_of=as_of)
        except Exception:
            continue
        if bars is None or len(bars) < int(min_bars):
            continue
        frame = bars.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
        if len(frame) < int(min_bars):
            continue
        frames[code] = frame
    if not frames:
        return {}, {}, {"requested": 0, "used": 0, "dates": 0, "symbols": []}

    reference = max(frames.values(), key=len)
    step = max(1, int(rebalance))
    days = list(reference["date"])[::step]

    panel: Dict[str, Dict[str, Dict[str, float]]] = {}
    forward: Dict[str, Dict[str, float]] = {}
    for symbol, frame in frames.items():
        close = frame["close"].astype(float)
        series = {
            "mom20": close / close.shift(20) - 1.0,
            "mom60": close / close.shift(60) - 1.0,
            "vol20": close.pct_change().rolling(20).std(),
        }
        if "amount" in frame.columns:
            series["turnover20"] = frame["amount"].astype(float).rolling(20).mean()
        if "volume" in frame.columns:
            volume = frame["volume"].astype(float)
            series["volratio20"] = volume / volume.rolling(20).mean()
        horizon_returns = close.shift(-int(horizon)) / close - 1.0
        by_date = {day: index for index, day in enumerate(frame["date"])}
        for day in days:
            index = by_date.get(day)
            if index is None:
                continue
            key = day.strftime("%Y-%m-%d")
            for name, values in series.items():
                value = _as_float(values.iloc[index])
                if value is None:
                    continue
                panel.setdefault(name, {}).setdefault(key, {})[symbol] = value
            value = _as_float(horizon_returns.iloc[index])
            if value is not None:
                forward.setdefault(key, {})[symbol] = value

    meta = {
        "requested": len(list(symbols)),
        "used": len(frames),
        "dates": len(forward),
        "rebalance": step,
        "horizon": int(horizon),
        "symbols": sorted(frames),
    }
    return panel, forward, meta


def save_cache(
    factors: Mapping[str, Mapping[str, Any]],
    *,
    as_of: Any = None,
    path: Any = None,
) -> Dict[str, Any]:
    """Upsert one snapshot per factor into data/factor_ic_cache.sqlite."""
    target = Path(path) if path else CACHE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = str(as_of) if as_of else datetime.now().date().isoformat()
    updated = datetime.now().isoformat(timespec="seconds")
    rows = []
    for name, result in (factors or {}).items():
        rows.append(
            (
                str(name),
                stamp,
                _as_float((result or {}).get("ic_train")),
                _as_float((result or {}).get("ic_oos")),
                _as_float((result or {}).get("q")),
                str((result or {}).get("state") or ""),
                _as_float((result or {}).get("coverage")),
                updated,
            )
        )
    con = sqlite3.connect(str(target))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS factor_ic ("
            "factor TEXT NOT NULL, as_of TEXT NOT NULL, ic_train REAL, ic_oos REAL, "
            "q REAL, state TEXT, coverage REAL, updated_at TEXT, PRIMARY KEY (factor, as_of))"
        )
        con.executemany(
            "INSERT OR REPLACE INTO factor_ic "
            "(factor, as_of, ic_train, ic_oos, q, state, coverage, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
    finally:
        con.close()
    return {"path": str(target), "saved": len(rows), "as_of": stamp}


def load_cache(*, path: Any = None, as_of: Any = None) -> Dict[str, Dict[str, Any]]:
    target = Path(path) if path else CACHE_PATH
    if not target.exists():
        return {}
    con = sqlite3.connect(str(target))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS factor_ic ("
            "factor TEXT NOT NULL, as_of TEXT NOT NULL, ic_train REAL, ic_oos REAL, "
            "q REAL, state TEXT, coverage REAL, updated_at TEXT, PRIMARY KEY (factor, as_of))"
        )
        sql = (
            "SELECT factor, as_of, ic_train, ic_oos, q, state, coverage, updated_at "
            "FROM factor_ic"
        )
        params: Tuple[Any, ...] = ()
        if as_of:
            sql += " WHERE as_of = ?"
            params = (str(as_of),)
        cursor = con.execute(sql + " ORDER BY factor", params)
        rows = cursor.fetchall()
    finally:
        con.close()
    return {
        row[0]: {
            "factor": row[0],
            "as_of": row[1],
            "ic_train": row[2],
            "ic_oos": row[3],
            "q": row[4],
            "state": row[5],
            "coverage": row[6],
            "updated_at": row[7],
        }
        for row in rows
    }


def format_line(result: Optional[Mapping[str, Any]], *, name: str = "") -> str:
    if not result:
        return "%s：数据不足" % (name or "因子")
    label = STATE_LABELS_ZH.get(str(result.get("state")), str(result.get("state") or "数据不足"))
    ic = result.get("ic_oos")
    ic_text = "%+.3f" % float(ic) if _as_float(ic) is not None else "无"
    q = result.get("q")
    q_text = "%.3f" % float(q) if _as_float(q) is not None else "无"
    prefix = (name + "：") if name else ""
    return "%s%s（IC_oos %s，q %s）" % (prefix, label, ic_text, q_text)


def summarise(payload: Optional[Mapping[str, Any]]) -> str:
    if not payload:
        return "因子 IC：数据不足"
    factors = payload.get("factors") or {}
    if not factors:
        return "因子 IC：数据不足"
    counts: Dict[str, int] = {}
    for result in factors.values():
        state = str((result or {}).get("state") or STATE_INSUFFICIENT)
        counts[state] = counts.get(state, 0) + 1
    parts = [
        "%s %d" % (STATE_LABELS_ZH.get(state, state), counts[state])
        for state in STATES
        if counts.get(state)
    ]
    return "因子 IC：%s" % "｜".join(parts)
