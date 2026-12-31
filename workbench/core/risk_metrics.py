# -*- coding: utf-8 -*-
"""Tail-risk metrics for one equity curve or return series (V7.4.0).

Scope
-----
Reporting only.  Nothing here gates a trade, changes a fill or feeds back into
the engine: these numbers explain *how* a return was earned (fat tails,
downside clustering, drawdown duration), they do not authorise anything.

Every function is pure, needs numpy only, and returns a JSON-ready dict with a
"status" of ok / insufficient so a caller never has to guess whether a zero
means "no risk" or "no data".  Percentages are fractions (0.0234 = 2.34%).
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy ships with the project env
    np = None  # type: ignore

SCHEMA_VERSION = "v7.4.0"

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient"

MIN_OBSERVATIONS = 30
PERIODS_PER_YEAR = 252
VAR_LEVELS = (0.95, 0.99)
Z_95 = 1.6448536269514722


def _series(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values or []:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number != number or number in (float("inf"), float("-inf")):
            continue
        out.append(number)
    return out


def returns_from_equity(points: Sequence[Any]) -> List[float]:
    """Daily returns from equity points (dicts with equity, or plain numbers)."""
    values: List[float] = []
    for item in points or []:
        raw = item.get("equity") if isinstance(item, dict) else item
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            return []
    out: List[float] = []
    for prev, cur in zip(values, values[1:]):
        if prev > 0:
            out.append(cur / prev - 1.0)
    return out


def _parse_day(text: str):
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text)[:19])
    except (TypeError, ValueError):
        return None


def max_drawdown_duration_days(points: Sequence[Any]) -> Optional[int]:
    """Days from the peak that started the worst drawdown to its recovery (or last bar)."""
    dates: List[str] = []
    values: List[float] = []
    for item in points or []:
        if isinstance(item, dict):
            day = str(item.get("date") or "")[:10]
            raw = item.get("equity")
        else:
            day = ""
            raw = item
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            return None
        dates.append(day)
    if len(values) < 2:
        return None
    peak = values[0]
    peak_at = 0
    worst = 0
    worst_peak = 0
    worst_end = 0
    for i, value in enumerate(values):
        if value >= peak:
            if i - peak_at > worst:
                worst = i - peak_at
                worst_peak = peak_at
                worst_end = i
            peak = value
            peak_at = i
        elif i - peak_at > worst:
            worst = i - peak_at
            worst_peak = peak_at
            worst_end = i
    if worst <= 0:
        return 0
    first = _parse_day(dates[worst_peak])
    last = _parse_day(dates[worst_end])
    if first is None or last is None:
        return int(worst)
    return max(int((last - first).days), int(worst))


def tail_metrics(returns: Sequence[Any], *, periods_per_year: int = PERIODS_PER_YEAR,
                 min_observations: int = MIN_OBSERVATIONS) -> Dict[str, Any]:
    """VaR/CVaR 95 and 99, parametric VaR, skew, kurtosis, Sortino, Calmar."""
    values = _series(returns)
    n = len(values)
    if np is None or n < int(min_observations):
        return {
            "status": STATUS_INSUFFICIENT,
            "observations": n,
            "note": "样本不足 %d 个交易日，尾部指标不可信" % int(min_observations),
            "schema_version": SCHEMA_VERSION,
            "max_drawdown_duration_days": None,
        }
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    out: Dict[str, Any] = {
        "status": STATUS_OK,
        "observations": n,
        "mean": round(mean, 8),
        "std": round(std, 8),
        "schema_version": SCHEMA_VERSION,
    }
    for level in VAR_LEVELS:
        tag = "95" if abs(level - 0.95) < 1e-9 else "99"
        threshold = float(np.quantile(arr, 1.0 - level))
        tail = arr[arr <= threshold]
        out["var_" + tag] = round(max(-threshold, 0.0), 8)
        out["cvar_" + tag] = (round(max(-float(np.mean(tail)), 0.0), 8)
                              if len(tail) else None)
    out["parametric_var_95"] = (round(max(Z_95 * std - mean, 0.0), 8)
                                if std > 0 else None)
    if n > 3 and std > 0:
        centred = arr - mean
        m3 = float(np.mean(centred ** 3))
        m4 = float(np.mean(centred ** 4))
        out["skew"] = round(m3 / (std ** 3), 6)
        out["kurtosis"] = round(m4 / (std ** 4) - 3.0, 6)
    else:
        out["skew"] = None
        out["kurtosis"] = None
    downside = arr[arr < 0.0]
    if len(downside) > 1:
        dstd = float(np.std(downside, ddof=1))
        out["sortino"] = (round(mean / dstd * math.sqrt(float(periods_per_year)), 6)
                          if dstd > 0 else None)
        out["downside_deviation"] = round(float(np.mean(downside ** 2)) ** 0.5, 8)
    else:
        out["sortino"] = None
        out["downside_deviation"] = None
    if out.get("var_95"):
        out["tail_ratio"] = (round(float(out["cvar_95"]) / float(out["var_95"]), 6)
                             if out.get("cvar_95") else None)
    else:
        out["tail_ratio"] = None
    curve = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(curve)
    dd = np.where(peak > 0, (peak - curve) / peak, 0.0)
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    total = float(curve[-1] - 1.0) if len(curve) else 0.0
    years = n / float(periods_per_year)
    out["max_drawdown"] = round(max_dd, 8)
    out["total_return"] = round(total, 8)
    if max_dd > 0 and years > 0 and (1.0 + total) > 0:
        annual = (1.0 + total) ** (1.0 / years) - 1.0
        out["calmar"] = round(float(annual) / max_dd, 6)
    else:
        out["calmar"] = None
    return out


def from_equity(points: Sequence[Any], *,
                periods_per_year: int = PERIODS_PER_YEAR) -> Dict[str, Any]:
    """tail_metrics + drawdown duration straight from an equity curve."""
    out = tail_metrics(returns_from_equity(points), periods_per_year=periods_per_year)
    if out.get("status") == STATUS_OK:
        out["max_drawdown_duration_days"] = max_drawdown_duration_days(points)
    else:
        out["max_drawdown_duration_days"] = None
    return out


def format_line(metrics: Optional[Dict[str, Any]]) -> str:
    """One Chinese line: VaR95 | 回撤持续 | 偏度."""
    if not isinstance(metrics, dict) or metrics.get("status") != STATUS_OK:
        note = (metrics or {}).get("note") if isinstance(metrics, dict) else None
        return "数据不足（%s）" % (note or "没有足够的日收益观测")
    var95 = metrics.get("var_95")
    cvar95 = metrics.get("cvar_95")
    duration = metrics.get("max_drawdown_duration_days")
    skew = metrics.get("skew")
    text = "VaR95 %s" % ("%.2f%%" % (float(var95) * 100.0) if var95 is not None else "缺失")
    if cvar95 is not None:
        text += " / CVaR95 %.2f%%" % (float(cvar95) * 100.0)
    text += " / 回撤持续 %s" % ("%d 天" % int(duration) if duration is not None else "缺失")
    text += " / 偏度 %s" % ("%+.2f" % float(skew) if skew is not None else "缺失")
    if metrics.get("sortino") is not None:
        text += " / Sortino %.2f" % float(metrics["sortino"])
    if metrics.get("calmar") is not None:
        text += " / Calmar %.2f" % float(metrics["calmar"])
    return text


def summarise(metrics: Dict[str, Any]) -> str:
    return format_line(metrics)
