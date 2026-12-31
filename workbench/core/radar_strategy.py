# -*- coding: utf-8 -*-
"""Strategy-aware radar evaluation and parameter-neighbourhood robustness.

The radar is a post-close scanner, not a backtest and not a forecast.  This
module keeps the exact entry rules used by the backtest engine (Bollinger + RSI
mean reversion, and momentum breakout with ADX/MA confirmation) and adds a
transparent neighbourhood check around the selected parameters.

A robustness grade only says whether the same rule still fires when the
parameters are nudged.  It is a sensitivity warning, never an expected return.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import quant_mcp as qm  # noqa: E402

SCHEMA_VERSION = "v7.9.0"

STRATEGY_BOLLINGER = "bollinger_rsi"
STRATEGY_MOMENTUM = "momentum_breakout"
STRATEGIES = (STRATEGY_BOLLINGER, STRATEGY_MOMENTUM)
STRATEGY_LABELS = {
    STRATEGY_BOLLINGER: "布林带 + RSI 均值回归",
    STRATEGY_MOMENTUM: "动量突破策略",
}
STRATEGY_SHORT = {
    STRATEGY_BOLLINGER: "布林带 + RSI",
    STRATEGY_MOMENTUM: "动量突破",
}
COMPARE_MODE = "compare"
COMPARE_LABEL = "双策略对比"

DEFAULT_BOLLINGER = {
    "bb_window": 20,
    "bb_k": 2.0,
    "rsi_window": 14,
    "rsi_entry": 30.0,
    "rsi_exit": 50.0,
}
DEFAULT_MOMENTUM = {
    "breakout_window": 20,
    "adx_window": 14,
    "adx_threshold": 25.0,
    "fast_ma": 20,
    "slow_ma": 60,
}
DEFAULT_PARAMS: Dict[str, Any] = {
    "strategy": STRATEGY_BOLLINGER,
    **DEFAULT_BOLLINGER,
    **DEFAULT_MOMENTUM,
}
NEIGHBOR_WINDOW_STEPS = (-2, 0, 2)
NEIGHBOR_K_STEPS = (-0.2, 0.0, 0.2)
NEIGHBOR_ADX_STEPS = (-2.0, 0.0, 2.0)
ROBUST_GRADE_LABELS = {
    "A": "A · 稳健",
    "B": "B · 一般",
    "C": "C · 脆弱",
    "—": "—",
}


def normalize_strategy(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "bollinger": STRATEGY_BOLLINGER,
        "bollinger_rsi": STRATEGY_BOLLINGER,
        "mean_reversion": STRATEGY_BOLLINGER,
        "momentum": STRATEGY_MOMENTUM,
        "breakout": STRATEGY_MOMENTUM,
        "momentum_breakout": STRATEGY_MOMENTUM,
    }
    chosen = aliases.get(text, text)
    if chosen not in STRATEGIES:
        raise ValueError("unknown radar strategy %r" % (value,))
    return chosen


def strategy_label(value: Any) -> str:
    try:
        return STRATEGY_LABELS.get(normalize_strategy(value), str(value))
    except ValueError:
        return str(value or "")


def normalize_params(
    params: Optional[Dict[str, Any]] = None,
    strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and return a JSON-friendly radar parameter snapshot."""
    merged = dict(DEFAULT_PARAMS)
    if params:
        merged.update(params)
    chosen = normalize_strategy(strategy or merged.get("strategy"))
    bb_window = int(merged["bb_window"])
    bb_k = float(merged["bb_k"])
    rsi_window = int(merged["rsi_window"])
    rsi_entry = float(merged["rsi_entry"])
    rsi_exit = float(merged["rsi_exit"])
    breakout_window = int(merged["breakout_window"])
    adx_window = int(merged["adx_window"])
    adx_threshold = float(merged["adx_threshold"])
    fast_ma = int(merged["fast_ma"])
    slow_ma = int(merged["slow_ma"])
    if not 2 <= bb_window <= 240:
        raise ValueError("bb_window must be within 2..240")
    if not 0.1 <= bb_k <= 10.0:
        raise ValueError("bb_k must be within 0.1..10.0")
    if not 2 <= rsi_window <= 120:
        raise ValueError("rsi_window must be within 2..120")
    if not (0.0 <= rsi_entry <= 100.0 and 0.0 <= rsi_exit <= 100.0):
        raise ValueError("RSI thresholds must be within 0..100")
    if rsi_entry > rsi_exit:
        raise ValueError("rsi_entry must be <= rsi_exit")
    if not 5 <= breakout_window <= 120:
        raise ValueError("breakout_window must be within 5..120")
    if not 2 <= adx_window <= 30:
        raise ValueError("adx_window must be within 2..30")
    if not 0.0 <= adx_threshold <= 100.0:
        raise ValueError("adx_threshold must be within 0..100")
    if not 2 <= fast_ma <= 120:
        raise ValueError("fast_ma must be within 2..120")
    if not 2 <= slow_ma <= 250:
        raise ValueError("slow_ma must be within 2..250")
    if fast_ma >= slow_ma:
        raise ValueError("fast_ma must be smaller than slow_ma")
    return {
        "strategy": chosen,
        "bb_window": bb_window,
        "bb_k": bb_k,
        "rsi_window": rsi_window,
        "rsi_entry": rsi_entry,
        "rsi_exit": rsi_exit,
        "breakout_window": breakout_window,
        "adx_window": adx_window,
        "adx_threshold": adx_threshold,
        "fast_ma": fast_ma,
        "slow_ma": slow_ma,
    }


def with_strategy(params: Dict[str, Any], strategy: str) -> Dict[str, Any]:
    merged = dict(params or {})
    merged["strategy"] = normalize_strategy(strategy)
    return normalize_params(merged)


def warmup_bars(params: Dict[str, Any]) -> int:
    clean = normalize_params(params)
    if clean["strategy"] == STRATEGY_MOMENTUM:
        return max(
            int(clean["breakout_window"]) + 1,
            int(clean["fast_ma"]) + 1,
            int(clean["slow_ma"]) + 1,
            int(clean["adx_window"]) * 2 + 2,
            30,
        )
    return max(int(clean["bb_window"]), int(clean["rsi_window"]) + 1) + 1


def _last_series(value: Any) -> Optional[float]:
    try:
        number = float(pd.Series(value).iloc[-1])
    except Exception:
        return None
    return None if pd.isna(number) else number


def _last_array(value: Any) -> Optional[float]:
    try:
        number = float(np.asarray(value, dtype=float)[-1])
    except Exception:
        return None
    return None if np.isnan(number) else number


def _date_text(bars: pd.DataFrame) -> str:
    for column in ("date", "trade_date"):
        if column in bars.columns and len(bars):
            value = bars[column].iloc[-1]
            try:
                return str(pd.Timestamp(value).date())
            except Exception:
                return str(value)
    return ""


def _volume_ratio(bars: pd.DataFrame, window: int = 20) -> Optional[float]:
    if "volume" not in bars.columns or len(bars) < 2:
        return None
    volume = bars["volume"].astype(float)
    prior = volume.iloc[-window - 1:-1]
    prior = prior.dropna()
    if prior.empty:
        return None
    mean = float(prior.mean())
    if mean <= 0:
        return None
    return float(volume.iloc[-1]) / mean


def _atr_pct(bars: pd.DataFrame, window: int = 14) -> Optional[float]:
    if len(bars) < window + 1:
        return None
    try:
        high = bars["high"].astype(float)
        low = bars["low"].astype(float)
        close = bars["close"].astype(float)
        prev = close.shift(1)
        tr = pd.concat(
            [(high - low).abs(), (high - prev).abs(), (low - prev).abs()], axis=1
        ).max(axis=1)
        atr = tr.ewm(alpha=1.0 / float(window), adjust=False, min_periods=window).mean()
        value = float(atr.iloc[-1])
        price = float(close.iloc[-1])
        if pd.isna(value) or price <= 0:
            return None
        return value / price * 100.0
    except Exception:
        return None


def _bollinger_context(bars: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    close = bars["close"].astype(float)
    window = int(params["bb_window"])
    mid = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std(ddof=0)
    lower = mid - float(params["bb_k"]) * sd
    rsi = qm.rsi_wilder(close, int(params["rsi_window"]))
    flags = ((close < lower) & (rsi < float(params["rsi_entry"]))).to_numpy(dtype=bool)
    return {"close": close, "mid": mid, "lower": lower, "rsi": rsi, "flags": flags}


def _momentum_context(bars: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    window = int(params["breakout_window"])
    prior_high = high.rolling(window, min_periods=window).max().shift(1)
    ma_fast = close.rolling(int(params["fast_ma"]), min_periods=int(params["fast_ma"])).mean()
    ma_slow = close.rolling(int(params["slow_ma"]), min_periods=int(params["slow_ma"])).mean()
    adx = qm.adx_wilder(bars, int(params["adx_window"]))
    ph = prior_high.to_numpy(dtype=float)
    mf = ma_fast.to_numpy(dtype=float)
    ms = ma_slow.to_numpy(dtype=float)
    px = close.to_numpy(dtype=float)
    adx_arr = np.asarray(adx, dtype=float)
    ready = ~(np.isnan(ph) | np.isnan(mf) | np.isnan(ms) | np.isnan(adx_arr))
    flags = ready & (px > ph) & (adx_arr > float(params["adx_threshold"])) & (mf > ms)
    return {
        "close": close,
        "prior_high": prior_high,
        "ma_fast": ma_fast,
        "ma_slow": ma_slow,
        "adx": pd.Series(adx_arr, index=bars.index),
        "flags": flags.astype(bool),
    }


def _context(bars: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    if params["strategy"] == STRATEGY_MOMENTUM:
        return _momentum_context(bars, params)
    return _bollinger_context(bars, params)


def signal_flags(bars: pd.DataFrame, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Return the exact entry-side signal array used by the radar."""
    clean = normalize_params(params)
    if len(bars) == 0:
        return np.zeros(0, dtype=bool)
    return np.asarray(_context(bars, clean)["flags"], dtype=bool)


def _neighbour_specs(params: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    seen = set()
    if params["strategy"] == STRATEGY_MOMENTUM:
        base_window = int(params["breakout_window"])
        base_threshold = float(params["adx_threshold"])
        for dw in NEIGHBOR_WINDOW_STEPS:
            window = max(5, min(120, base_window + int(dw)))
            for dt in NEIGHBOR_ADX_STEPS:
                threshold = max(0.0, min(100.0, round(base_threshold + float(dt), 4)))
                key = (window, threshold)
                if key in seen:
                    continue
                seen.add(key)
                specs.append({"breakout_window": window, "adx_threshold": threshold})
        return specs
    base_window = int(params["bb_window"])
    base_k = float(params["bb_k"])
    for dw in NEIGHBOR_WINDOW_STEPS:
        window = max(2, min(240, base_window + int(dw)))
        for dk in NEIGHBOR_K_STEPS:
            k = max(0.1, min(10.0, round(base_k + float(dk), 4)))
            key = (window, k)
            if key in seen:
                continue
            seen.add(key)
            specs.append({"bb_window": window, "bb_k": k})
    return specs


def _grade(ratio: float) -> str:
    if ratio >= 0.75:
        return "A"
    if ratio >= 0.40:
        return "B"
    return "C"


def robustness_check(
    bars: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    *,
    center_triggered: Optional[bool] = None,
) -> Dict[str, Any]:
    """Nudge the two core parameters over a 3x3 neighbourhood.

    A = at least 75% of the tested neighbourhood also fires, B = at least 40%,
    C = the signal only survives in a narrow corner.  The centre cell is always
    included, so a one-cell result is possible and is labelled C.
    """
    clean = normalize_params(params)
    base = _context(bars, clean)
    base_flags = np.asarray(base["flags"], dtype=bool)
    center = bool(base_flags[-1]) if len(base_flags) else False
    if center_triggered is not None:
        center = bool(center_triggered)
    hits = 0
    total = 0
    tested: List[Dict[str, Any]] = []
    for spec in _neighbour_specs(clean):
        variant = dict(clean)
        variant.update(spec)
        try:
            flags = np.asarray(_context(bars, variant)["flags"], dtype=bool)
        except Exception:
            total += 1
            tested.append({**spec, "hit": False, "error": "指标计算失败"})
            continue
        hit = bool(flags[-1]) if len(flags) else False
        total += 1
        hits += 1 if hit else 0
        tested.append({**spec, "hit": hit})
    ratio = (float(hits) / float(total)) if total else 0.0
    grade = _grade(ratio)
    persistence = int(np.sum(base_flags[-5:])) if len(base_flags) else 0
    notes: List[str] = []
    if ratio >= 0.75:
        notes.append("参数邻域内多数组合仍触发，信号对参数不敏感。")
    elif ratio >= 0.40:
        notes.append("邻域内约半数组合仍触发，信号有一定参数敏感性。")
    else:
        notes.append("只有少数邻域组合触发，信号对参数较敏感。")
    if center and hits <= 1:
        notes.append("中心参数单独触发，务必人工复核。")
    if persistence <= 1:
        notes.append("近 5 个交易日仅当日触发，属于首次信号。")
    return {
        "strategy": clean["strategy"],
        "score": int(round(ratio * 100.0)),
        "ratio": round(ratio, 4),
        "hits": int(hits),
        "total": int(total),
        "grade": grade,
        "label": ROBUST_GRADE_LABELS.get(grade, grade),
        "center_triggered": center,
        "persistence": persistence,
        "persistence_label": (
            "近5日仅当日" if persistence <= 1 else "近5日 %d 次" % persistence
        ),
        "neighbours": tested,
        "notes": notes,
    }


def _bollinger_evaluation(bars: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _bollinger_context(bars, params)
    i = len(bars) - 1
    close = _last_series(ctx["close"])
    lower = _last_series(ctx["lower"])
    mid = _last_series(ctx["mid"])
    rsi = _last_series(ctx["rsi"])
    triggered = bool(ctx["flags"][i])
    reason = ""
    if close is not None and lower is not None and rsi is not None:
        reason = (
            "收盘 %.3f 跌破布林下轨 %.3f（BB%d，±%.1fσ）；RSI%d=%.2f < %.1f"
            % (
                close,
                lower,
                int(params["bb_window"]),
                float(params["bb_k"]),
                int(params["rsi_window"]),
                rsi,
                float(params["rsi_entry"]),
            )
        )
    distance = None
    if close is not None and lower not in (None, 0.0):
        distance = (close / lower - 1.0) * 100.0
    return {
        "triggered": triggered,
        "reason": reason,
        "metrics": {
            "price": close,
            "bb_lower": lower,
            "bb_mid": mid,
            "rsi": rsi,
            "distance_to_lower_pct": distance,
        },
    }


def _momentum_evaluation(bars: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _momentum_context(bars, params)
    i = len(bars) - 1
    close = _last_series(ctx["close"])
    prior_high = _last_series(ctx["prior_high"])
    fast = _last_series(ctx["ma_fast"])
    slow = _last_series(ctx["ma_slow"])
    adx = _last_series(ctx["adx"])
    triggered = bool(ctx["flags"][i])
    reason = ""
    if close is not None and prior_high is not None and adx is not None:
        reason = (
            "收盘 %.3f 突破前 %d 日最高 %.3f；ADX%d=%.1f > %.1f；MA%d %.3f > MA%d %.3f"
            % (
                close,
                int(params["breakout_window"]),
                prior_high,
                int(params["adx_window"]),
                adx,
                float(params["adx_threshold"]),
                int(params["fast_ma"]),
                fast or 0.0,
                int(params["slow_ma"]),
                slow or 0.0,
            )
        )
    distance = None
    if close is not None and prior_high not in (None, 0.0):
        distance = (close / prior_high - 1.0) * 100.0
    gap = None
    if fast is not None and slow not in (None, 0.0):
        gap = (fast / slow - 1.0) * 100.0
    return {
        "triggered": triggered,
        "reason": reason,
        "metrics": {
            "price": close,
            "breakout_high": prior_high,
            "adx": adx,
            "ma_fast": fast,
            "ma_slow": slow,
            "distance_to_high_pct": distance,
            "ma_gap_pct": gap,
        },
    }


def evaluate_latest(
    bars: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    *,
    with_robustness: bool = True,
) -> Dict[str, Any]:
    """Evaluate the last bar only and attach a neighbourhood robustness card."""
    clean = normalize_params(params)
    result: Dict[str, Any] = {
        "strategy": clean["strategy"],
        "strategy_label": strategy_label(clean["strategy"]),
        "triggered": False,
        "reason": "",
        "date": "",
        "metrics": {},
        "robustness": {},
        "bars_used": int(len(bars)),
        "warmup": warmup_bars(clean),
    }
    if len(bars) == 0:
        return result
    result["date"] = _date_text(bars)
    if len(bars) < result["warmup"]:
        result["error"] = "历史不足（%d 根，至少需要 %d 根）" % (len(bars), result["warmup"])
        return result
    evaluation = (
        _momentum_evaluation(bars, clean)
        if clean["strategy"] == STRATEGY_MOMENTUM
        else _bollinger_evaluation(bars, clean)
    )
    result.update(evaluation)
    metrics = dict(result.get("metrics") or {})
    metrics["volume_ratio"] = _volume_ratio(bars)
    metrics["atr_pct"] = _atr_pct(bars)
    result["metrics"] = metrics
    if with_robustness:
        card = robustness_check(bars, clean, center_triggered=result["triggered"])
        card["volume_ratio"] = metrics.get("volume_ratio")
        card["atr_pct"] = metrics.get("atr_pct")
        result["robustness"] = card
    return result


def robustness_text(value: Any) -> str:
    if not isinstance(value, dict):
        return "—"
    grade = str(value.get("grade") or "—")
    hits = int(value.get("hits") or 0)
    total = int(value.get("total") or 0)
    if not total:
        return ROBUST_GRADE_LABELS.get(grade, grade)
    return "%s（%d/%d）" % (ROBUST_GRADE_LABELS.get(grade, grade), hits, total)


def robustness_counts(matches: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"A": 0, "B": 0, "C": 0, "—": 0}
    for row in matches or []:
        card = row.get("robustness") if isinstance(row, dict) else None
        grade = str((card or {}).get("grade") or "—") if isinstance(card, dict) else "—"
        counts[grade if grade in counts else "—"] += 1
    return counts


def compare_results(
    bollinger: Optional[Dict[str, Any]],
    momentum: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge two scan payloads into overlap / only-one strategy rows."""
    first = dict(bollinger or {})
    second = dict(momentum or {})
    first_rows = {
        str(row.get("symbol")): row
        for row in (first.get("matches") or [])
        if row.get("symbol")
    }
    second_rows = {
        str(row.get("symbol")): row
        for row in (second.get("matches") or [])
        if row.get("symbol")
    }
    symbols = list(first_rows)
    symbols.extend(sym for sym in second_rows if sym not in first_rows)

    def _score(row: Optional[Dict[str, Any]]) -> int:
        card = (row or {}).get("robustness") if isinstance(row, dict) else None
        try:
            return int((card or {}).get("score") or 0)
        except (TypeError, ValueError):
            return 0

    rows: List[Dict[str, Any]] = []
    for symbol in symbols:
        b_row = first_rows.get(symbol)
        m_row = second_rows.get(symbol)
        primary = b_row or m_row or {}
        strategies = []
        if b_row:
            strategies.append(STRATEGY_BOLLINGER)
        if m_row:
            strategies.append(STRATEGY_MOMENTUM)
        rows.append(
            {
                "symbol": symbol,
                "name": primary.get("name") or symbol,
                "price": primary.get("price"),
                "date": primary.get("date"),
                "strategies": strategies,
                "strategy_text": " + ".join(STRATEGY_SHORT[s] for s in strategies),
                "overlap": bool(b_row and m_row),
                "bollinger": b_row,
                "momentum": m_row,
                "best_score": max(_score(b_row), _score(m_row)),
                "best_grade": (
                    (b_row or {}).get("robustness", {}).get("grade")
                    if _score(b_row) >= _score(m_row)
                    else (m_row or {}).get("robustness", {}).get("grade")
                ),
                "bollinger_robustness": (b_row or {}).get("robustness") or {},
                "momentum_robustness": (m_row or {}).get("robustness") or {},
                "bollinger_reason": (b_row or {}).get("reason") or "",
                "momentum_reason": (m_row or {}).get("reason") or "",
            }
        )
    rows.sort(key=lambda row: (row["overlap"], row["best_score"], row["symbol"]), reverse=True)
    overlap = [row for row in rows if row["overlap"]]
    only_b = [row for row in rows if row["bollinger"] and not row["momentum"]]
    only_m = [row for row in rows if row["momentum"] and not row["bollinger"]]
    return {
        "rows": rows,
        "overlap": overlap,
        "bollinger_only": only_b,
        "momentum_only": only_m,
        "summary": {
            "bollinger": len(first_rows),
            "momentum": len(second_rows),
            "overlap": len(overlap),
            "bollinger_only": len(only_b),
            "momentum_only": len(only_m),
            "union": len(rows),
        },
        "scan_dates": {
            "bollinger": first.get("scan_date"),
            "momentum": second.get("scan_date"),
        },
    }


__all__ = [
    "SCHEMA_VERSION",
    "STRATEGY_BOLLINGER",
    "STRATEGY_MOMENTUM",
    "STRATEGIES",
    "STRATEGY_LABELS",
    "STRATEGY_SHORT",
    "COMPARE_MODE",
    "COMPARE_LABEL",
    "DEFAULT_BOLLINGER",
    "DEFAULT_MOMENTUM",
    "DEFAULT_PARAMS",
    "normalize_strategy",
    "strategy_label",
    "normalize_params",
    "with_strategy",
    "warmup_bars",
    "signal_flags",
    "robustness_check",
    "evaluate_latest",
    "robustness_text",
    "robustness_counts",
    "compare_results",
]
