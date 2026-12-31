# -*- coding: utf-8 -*-
"""V7.5.0 portfolio stress tests: index, correlation, liquidity, history.

All numbers are losses for the current book, expressed as a percentage of
portfolio value.  The tool is intentionally transparent: every scenario is a
stated assumption, not a forecast, and the formula is printed next to it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from workbench.core import capacity, hrp

Z_99 = 2.326
MARKET_SHOCKS = (-0.05, -0.08, -0.10)
STRESS_CORR = 0.80
FORCED_PARTICIPATION = 0.20


def betas(returns: pd.DataFrame, bench: pd.Series) -> pd.Series:
    """OLS beta of each asset against the benchmark return series."""
    frame = returns.apply(pd.to_numeric, errors="coerce")
    aligned = frame.join(pd.to_numeric(bench, errors="coerce").rename("__bench"), how="inner").dropna()
    if len(aligned) < 10:
        return pd.Series(1.0, index=frame.columns, dtype=float)
    var = float(aligned["__bench"].var(ddof=0))
    if var <= 1e-18:
        return pd.Series(1.0, index=frame.columns, dtype=float)
    out = {}
    for col in frame.columns:
        out[col] = float(aligned[col].cov(aligned["__bench"], ddof=0) / var)
    return pd.Series(out, dtype=float)


def market_shock(weights: pd.Series, returns: pd.DataFrame, *,
                 bench: Optional[pd.Series] = None,
                 shocks: Sequence[float] = MARKET_SHOCKS) -> List[Dict[str, Any]]:
    w = weights.reindex(returns.columns).fillna(0.0).astype(float)
    beta = betas(returns, bench) if bench is not None else pd.Series(1.0, index=returns.columns)
    beta = beta.reindex(returns.columns).fillna(1.0)
    rows = []
    for shock in shocks:
        loss = float((w * beta * float(shock)).sum())
        rows.append({
            "scenario": "指数 %+.0f%%" % (float(shock) * 100),
            "loss_pct": loss,
            "note": "β 加权：Σ w×β×指数冲击（β 取自所选区间的日收益回归）",
            "kind": "market",
        })
    return rows


def stressed_var(weights: pd.Series, returns: pd.DataFrame, *,
                 target_corr: float = STRESS_CORR, z: float = Z_99) -> Dict[str, Any]:
    frame = hrp.clean_returns(returns)
    w = weights.reindex(frame.columns).fillna(0.0).astype(float)
    if w.sum() > 0:
        w = w / w.sum()
    cov = hrp.shrunk_cov(frame)
    corr = hrp.corr_from_cov(cov)
    vol = np.sqrt(np.diag(cov.to_numpy(dtype=float)))
    stressed_corr = corr.to_numpy(dtype=float).copy()
    n = stressed_corr.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                stressed_corr[i, j] = float(target_corr)
    stressed_cov = np.outer(vol, vol) * stressed_corr
    daily = float(np.sqrt(w.to_numpy(dtype=float) @ stressed_cov @ w.to_numpy(dtype=float)))
    normal_var = float(z * np.std(frame.to_numpy(dtype=float) @ w.to_numpy(dtype=float), ddof=0))
    return {
        "daily_vol": daily,
        "loss_pct": -float(z * daily),
        "normal_var_pct": -normal_var,
        "target_corr": float(target_corr),
        "z": float(z),
    }


def liquidity_cost(weights: pd.Series, portfolio_value: float,
                   adv: Dict[str, float], *,
                   participation: float = FORCED_PARTICIPATION,
                   coeff: float = capacity.IMPACT_COEFF) -> Dict[str, Any]:
    rows = []
    total_cost = 0.0
    worst_days = 0.0
    for symbol, weight in weights.items():
        value = float(weight) * float(portfolio_value)
        if value <= 0:
            continue
        daily = float(adv.get(str(symbol)) or 0.0)
        if daily <= 0:
            rows.append({"symbol": str(symbol), "value": value, "adv": None,
                         "days": None, "cost": None, "note": "缺少 ADV，无法估算"})
            continue
        bps = capacity.impact_bps(participation, coeff=coeff)
        cost = value * bps / 1e4
        days = value / (daily * participation)
        total_cost += cost
        worst_days = max(worst_days, days)
        rows.append({"symbol": str(symbol), "value": value, "adv": daily,
                     "days": days, "cost": cost, "bps": bps,
                     "note": "按 %.0f%% ADV 强制变现" % (participation * 100)})
    return {
        "rows": rows,
        "total_cost": total_cost,
        "loss_pct": total_cost / float(portfolio_value) if portfolio_value else 0.0,
        "worst_days": worst_days,
        "participation": float(participation),
    }


def historical(weights: pd.Series, returns: pd.DataFrame, bench: pd.Series,
               *, top_n: int = 5) -> Dict[str, Any]:
    frame = returns.apply(pd.to_numeric, errors="coerce")
    w = weights.reindex(frame.columns).fillna(0.0).astype(float)
    if w.sum() > 0:
        w = w / w.sum()
    joined = frame.join(pd.to_numeric(bench, errors="coerce").rename("__bench"), how="inner").dropna()
    if joined.empty:
        return {"days": [], "worst_day": None}
    port = joined.drop(columns=["__bench"]).to_numpy(dtype=float) @ w.to_numpy(dtype=float)
    series = pd.Series(port, index=joined.index)
    worst = series.nsmallest(max(1, int(top_n)))
    days = [{"date": str(idx), "return": float(val), "bench": float(joined.loc[idx, "__bench"])}
            for idx, val in worst.items()]
    return {"days": days, "worst_day": days[0] if days else None}


def run(weights: pd.Series, returns: pd.DataFrame, *, portfolio_value: float,
        bench: Optional[pd.Series] = None, adv: Optional[Dict[str, float]] = None,
        shocks: Sequence[float] = MARKET_SHOCKS, top_n: int = 5) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    rows.extend(market_shock(weights, returns, bench=bench, shocks=shocks))
    var = stressed_var(weights, returns)
    rows.append({
        "scenario": "相关性齐升到 %.2f + 99%% 日 VaR" % var["target_corr"],
        "loss_pct": var["loss_pct"],
        "note": "正常情况下 99%% 日 VaR 为 %.2f%%，压力下扩大到 %.2f%%" % (
            var["normal_var_pct"] * 100, var["loss_pct"] * 100),
        "kind": "correlation",
    })
    if adv:
        liq = liquidity_cost(weights, portfolio_value, adv)
        rows.append({
            "scenario": "流动性：按 %.0f%% ADV 强制变现" % (liq["participation"] * 100),
            "loss_pct": -liq["loss_pct"],
            "note": "冲击成本合计 %.0f 元；最慢标的需要 %.1f 天" % (liq["total_cost"], liq["worst_days"]),
            "kind": "liquidity",
        })
    else:
        liq = None
    hist = historical(weights, returns, bench, top_n=top_n) if bench is not None else None
    for day in (hist or {}).get("days", []):
        rows.append({
            "scenario": "历史回放 %s" % day["date"],
            "loss_pct": day["return"],
            "note": "基准当日 %.2f%%；这是真实发生过的单日损失" % (day["bench"] * 100),
            "kind": "historical",
        })
    for row in rows:
        row["loss_amount"] = row["loss_pct"] * float(portfolio_value)
    worst = min(rows, key=lambda item: item["loss_pct"]) if rows else None
    return {
        "rows": rows,
        "worst": worst,
        "portfolio_value": float(portfolio_value),
        "liquidity": liq,
        "historical": hist,
        "var": var,
        "weights": {str(k): float(v) for k, v in weights.items()},
    }


def to_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = result.get("rows") or []
    return pd.DataFrame([{
        "情景": row["scenario"],
        "损失(占组合)": row["loss_pct"],
        "损失金额": row["loss_amount"],
        "说明": row["note"],
    } for row in rows])


__all__ = [
    "Z_99", "MARKET_SHOCKS", "STRESS_CORR", "FORCED_PARTICIPATION", "betas",
    "market_shock", "stressed_var", "liquidity_cost", "historical", "run", "to_frame",
]
