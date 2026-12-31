# -*- coding: utf-8 -*-
"""V7.5.0 regime attribution: split a strategy's daily returns by market state.

The state comes from the traded symbol itself by default (MA200 + 200-day
slope, via :mod:`regime_core`), shifted one bar so the label is actionable.
Pass a benchmark frame to attribute against the index instead.

Only known bull/range/bear days enter the table; warm-up days labelled
``unknown`` are reported separately, never silently folded into "range".
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from workbench.core import regime_core


def _equity_frame(equity_curve: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(equity_curve or []))
    if frame.empty or "date" not in frame.columns or "equity" not in frame.columns:
        return pd.DataFrame(columns=["date", "equity"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["equity"] = pd.to_numeric(frame["equity"], errors="coerce")
    frame = frame.dropna(subset=["date", "equity"]).sort_values("date")
    return frame.reset_index(drop=True)


def align(equity_curve: Iterable[Dict[str, Any]], benchmark_bars: Any) -> pd.DataFrame:
    """Daily strategy vs benchmark returns joined to the benchmark regime."""
    equity = _equity_frame(equity_curve)
    trends = regime_core.trend_series(benchmark_bars)
    if equity.empty or trends.empty:
        return pd.DataFrame(columns=[
            "date", "strategy_return", "benchmark_return", "regime", "regime_raw",
        ])
    bench = trends[["date", "close", "regime", "regime_raw"]].copy()
    merged = equity.merge(bench, on="date", how="inner").sort_values("date")
    if len(merged) < 2:
        return pd.DataFrame(columns=[
            "date", "strategy_return", "benchmark_return", "regime", "regime_raw",
        ])
    merged["strategy_return"] = merged["equity"].pct_change()
    merged["benchmark_return"] = merged["close"].pct_change()
    merged = merged.dropna(subset=["strategy_return", "benchmark_return"])
    return merged.reset_index(drop=True)


def _compound(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    return float((1.0 + returns).prod() - 1.0)


def _annualise(total: float, days: int) -> Optional[float]:
    if days <= 0:
        return None
    base = 1.0 + total
    if base <= 0:
        return -1.0
    return float(base ** (252.0 / days) - 1.0)


def attribute(equity_curve: Iterable[Dict[str, Any]], benchmark_bars: Any,
              *, min_days: int = 5) -> Dict[str, Any]:
    """Per-regime return, excess, hit rate and share of the sample."""
    merged = align(equity_curve, benchmark_bars)
    if merged.empty:
        return {"rows": [], "unknown_days": 0, "total_days": 0, "reason": "没有可对齐的净值与行情"}
    known = merged[merged["regime"].isin([regime_core.REGIME_BULL, regime_core.REGIME_RANGE, regime_core.REGIME_BEAR])]
    unknown_days = int(len(merged) - len(known))
    rows: List[Dict[str, Any]] = []
    for regime in (regime_core.REGIME_BULL, regime_core.REGIME_RANGE, regime_core.REGIME_BEAR):
        part = known[known["regime"] == regime]
        days = int(len(part))
        if days == 0:
            continue
        strat_total = _compound(part["strategy_return"])
        bench_total = _compound(part["benchmark_return"])
        rows.append({
            "regime": regime,
            "label": regime_core.label_zh(regime),
            "days": days,
            "share": days / len(known) if len(known) else 0.0,
            "strategy_total": strat_total,
            "benchmark_total": bench_total,
            "excess": strat_total - bench_total,
            "strategy_annual": _annualise(strat_total, days),
            "hit_rate": float((part["strategy_return"] > 0).mean()),
            "vol_annual": float(part["strategy_return"].std(ddof=0) * math.sqrt(252.0)) if days > 1 else None,
            "enough": days >= int(min_days),
        })
    total_days = int(len(known)) + unknown_days
    return {
        "rows": rows,
        "unknown_days": unknown_days,
        "total_days": total_days,
        "known_days": int(len(known)),
        "min_days": int(min_days),
        "reason": "" if rows else "已知状态交易日不足，无法归因",
    }


def summary_lines(result: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    rows = result.get("rows") or []
    if not rows:
        return [result.get("reason") or "没有可归因的数据"]
    for row in rows:
        flag = "" if row.get("enough") else "（少于 %d 天，仅供参考）" % int(result.get("min_days") or 0)
        lines.append(
            "%s：%d 天（占 %.1f%%），策略 %+.2f%% / 基准 %+.2f%% / 超额 %+.2f%%，日胜率 %.1f%%%s"
            % (row["label"], row["days"], row["share"] * 100,
               row["strategy_total"] * 100, row["benchmark_total"] * 100,
               row["excess"] * 100, row["hit_rate"] * 100, flag)
        )
    if result.get("unknown_days"):
        lines.append("另有 %d 天处于均线预热期（状态未知），未计入。" % result["unknown_days"])
    return lines


def to_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = result.get("rows") or []
    return pd.DataFrame([{
        "状态": row["label"],
        "天数": row["days"],
        "占比": row["share"],
        "策略累计": row["strategy_total"],
        "基准累计": row["benchmark_total"],
        "超额": row["excess"],
        "策略年化": row["strategy_annual"],
        "日胜率": row["hit_rate"],
        "样本充足": "是" if row["enough"] else "否",
    } for row in rows])


__all__ = ["align", "attribute", "summary_lines", "to_frame"]
