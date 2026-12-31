# -*- coding: utf-8 -*-
"""V7.5.0 capacity and market-impact estimates.

This is a planning tool, not a promise.  It answers one question: if this
strategy traded a larger book on the same symbol, at what size would its own
orders start to eat the edge?

Model (deliberately simple and disclosed):
  participation = order_notional / ADV
  impact_bps    = coeff * sqrt(participation) * 10000
  annual_drag   = impact_bps/10000 * 2 * round_trips_per_year
  net_return    = gross_return - annual_drag

``coeff`` defaults to 0.10, the upper end of the usual square-root range, so
the answer errs on the conservative side.  Costs already in the backtest
(commission/stamp duty) are separate and not double counted here.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

IMPACT_COEFF = 0.10
MAX_PARTICIPATION = 0.10
AUM_GRID: Sequence[float] = (
    1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9, 5e9, 1e10,
)


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out:  # NaN
        return default
    return out


def _column(bars: pd.DataFrame, name: str) -> Optional[pd.Series]:
    if name in bars.columns:
        return pd.to_numeric(bars[name], errors="coerce")
    return None


def liquidity(bars: pd.DataFrame, window: int = 20) -> Dict[str, Any]:
    """Average traded value (CNY) and shares over the last ``window`` bars."""
    if bars is None or len(bars) == 0:
        raise ValueError("bars 为空，无法估算流动性")
    window = max(1, int(window))
    tail = bars.tail(window)
    amount = _column(tail, "amount")
    close = _column(tail, "close")
    volume = _column(tail, "volume")
    if amount is not None and amount.notna().any() and amount.max() > 0:
        adv_amount = float(amount.mean())
        source = "amount"
    elif close is not None and volume is not None and close.notna().any() and volume.notna().any():
        adv_amount = float((close * volume).mean())
        source = "close*volume"
    else:
        raise ValueError("bars 缺少 amount 或 close+volume，无法估算成交额")
    adv_shares = float(volume.mean()) if volume is not None and volume.notna().any() else 0.0
    last_close = float(_num(close.iloc[-1])) if close is not None and len(close) else 0.0
    return {
        "adv_amount": adv_amount,
        "adv_shares": adv_shares,
        "last_close": last_close,
        "window": window,
        "bars": int(len(tail)),
        "source": source,
        "insufficient": bool(amount is not None and amount.notna().sum() < window),
    }


def impact_bps(participation: float, *, coeff: float = IMPACT_COEFF) -> float:
    """Square-root impact in basis points for one-way order flow."""
    p = max(0.0, _num(participation))
    return float(coeff) * math.sqrt(p) * 10000.0


def annual_drag(participation: float, round_trips_per_year: float, *,
                coeff: float = IMPACT_COEFF, sides: float = 2.0) -> float:
    """Impact cost expressed as an annual return drag (0.05 = 5%)."""
    return impact_bps(participation, coeff=coeff) / 1e4 * max(0.0, float(sides)) * max(0.0, float(round_trips_per_year))


def estimate(bars: pd.DataFrame, *, aum: float, position_pct: float = 1.0,
             round_trips_per_year: float = 20.0, gross_return: float = 0.0,
             window: int = 20, coeff: float = IMPACT_COEFF) -> Dict[str, Any]:
    """One AUM point: participation, one-way impact and net annual return."""
    liq = liquidity(bars, window=window)
    order = max(0.0, _num(aum)) * max(0.0, _num(position_pct, 1.0))
    participation = order / liq["adv_amount"] if liq["adv_amount"] > 0 else float("inf")
    bps = impact_bps(participation, coeff=coeff)
    drag = annual_drag(participation, round_trips_per_year, coeff=coeff)
    return {
        "aum": max(0.0, _num(aum)),
        "order_notional": order,
        "participation": participation,
        "impact_bps": bps,
        "annual_drag": drag,
        "gross_return": _num(gross_return),
        "net_return": _num(gross_return) - drag,
        "adv_amount": liq["adv_amount"],
        "liquidity": liq,
        "too_large": bool(participation > MAX_PARTICIPATION),
    }


def capacity(bars: pd.DataFrame, *, gross_return: float,
             round_trips_per_year: float, position_pct: float = 1.0,
             min_net_return: float = 0.05, window: int = 20,
             coeff: float = IMPACT_COEFF, aums: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Curve of AUM -> net return plus the largest AUM that clears the floor."""
    grid = list(aums) if aums is not None else list(AUM_GRID)
    rows: List[Dict[str, Any]] = []
    for aum in sorted(grid):
        item = estimate(
            bars, aum=aum, position_pct=position_pct,
            round_trips_per_year=round_trips_per_year,
            gross_return=gross_return, window=window, coeff=coeff,
        )
        rows.append(item)
    adv = rows[0]["adv_amount"] if rows else 0.0
    budget = max(0.0, _num(gross_return) - _num(min_net_return))
    if budget <= 0 or adv <= 0 or round_trips_per_year <= 0:
        capacity_aum = 0.0
        cap_reason = "毛收益不足以覆盖最低净收益门槛，或流动性/换手数据不足"
    else:
        allowed_bps = budget * 1e4 / (2.0 * float(round_trips_per_year))
        allowed_part = (allowed_bps / (float(coeff) * 1e4)) ** 2
        capacity_aum = adv * allowed_part / max(_num(position_pct, 1.0), 1e-9)
        cap_reason = "净收益 ≥ %.1f%% 时的最大本金" % (_num(min_net_return) * 100)
    return {
        "rows": rows,
        "capacity_aum": capacity_aum,
        "capacity_reason": cap_reason,
        "gross_return": _num(gross_return),
        "min_net_return": _num(min_net_return),
        "round_trips_per_year": _num(round_trips_per_year),
        "position_pct": _num(position_pct, 1.0),
        "coeff": float(coeff),
        "adv_amount": adv,
    }


def to_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = result.get("rows") or []
    return pd.DataFrame([{
        "AUM(万元)": item["aum"] / 1e4,
        "下单额(万元)": item["order_notional"] / 1e4,
        "参与率": item["participation"],
        "冲击(bps)": item["impact_bps"],
        "年化拖累": item["annual_drag"],
        "净收益": item["net_return"],
        "超过10%参与率": "是" if item["too_large"] else "否",
    } for item in rows])


def format_money(value: float) -> str:
    v = _num(value)
    if abs(v) >= 1e8:
        return "%.2f 亿" % (v / 1e8)
    if abs(v) >= 1e4:
        return "%.1f 万" % (v / 1e4)
    return "%.0f 元" % v


__all__ = [
    "IMPACT_COEFF", "MAX_PARTICIPATION", "AUM_GRID", "liquidity", "impact_bps",
    "annual_drag", "estimate", "capacity", "to_frame", "format_money",
]
