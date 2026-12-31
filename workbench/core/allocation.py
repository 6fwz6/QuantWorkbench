# -*- coding: utf-8 -*-
"""V3.0 risk-parity sizing with a hard correlation overlap filter.

Pure, local, deterministic:
* annualisation is not needed because weights use ATR% (already scale-free);
* base weight = inverse mean ATR(14)% over the last 60 sessions;
* before sizing, every pair with 120-day Pearson r > 0.8 counts as one
  overlap strike for each leg; a symbol overlapping k high-correlation peers is
  multiplied by 0.7 ** k (cumulative), then the book is renormalised so weights
  sum to 1;
* every penalised pair also yields a render-ready Chinese reason such as
  "[旭升集团] 与 [贵州茅台] 高度重合，已自动降权";
* orders are whole 100-share lots and the residual stays in cash.

No network access and no order object is produced.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from workbench.core import data

MIN_SYMBOLS = 2
MAX_SYMBOLS = 5
ATR_WINDOW = 14
VOL_LOOKBACK = 60
CORR_WINDOW = 120
MIN_OVERLAP = 30
HIGH_CORR = 0.8
OVERLAP_PENALTY = 0.7
DEFAULT_LOT = 100


class AllocationError(RuntimeError):
    """A user-fixable allocation problem."""


def _clean_symbols(symbols: Sequence[str]) -> List[str]:
    out: List[str] = []
    for raw in symbols:
        symbol = str(raw).strip()
        if symbol and symbol not in out:
            out.append(symbol)
    if len(out) < MIN_SYMBOLS:
        raise AllocationError("风险平价至少选择 2 只标的")
    if len(out) > MAX_SYMBOLS:
        raise AllocationError("风险平价最多选择 5 只标的")
    for symbol in out:
        if not data.cache_exists(symbol, "none"):
            raise AllocationError("%s 缺少 none 严格 PIT 缓存" % symbol)
    return out


def _bars(symbol: str, as_of: str) -> pd.DataFrame:
    try:
        frame = data.load_bars(
            symbol, start="1990-01-01", end=as_of, as_of=as_of, adjust="none"
        )
    except Exception as exc:  # noqa: BLE001
        raise AllocationError("%s 本地行情不可用：%s" % (symbol, exc)) from exc
    if frame is None or len(frame) < ATR_WINDOW + 2:
        raise AllocationError("%s 数据不足，无法计算 ATR(14)" % symbol)
    return frame.reset_index(drop=True)


def _true_range(frame: pd.DataFrame) -> pd.Series:
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    prev = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr


def atr_pct_60(symbol: str, as_of: str) -> Dict[str, Any]:
    """Mean ATR(14)% over the last 60 sessions, plus the latest price."""
    frame = _bars(symbol, as_of)
    tr = _true_range(frame)
    atr = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    close = pd.to_numeric(frame["close"], errors="coerce")
    pct = (atr / close).replace([float("inf"), float("-inf")], pd.NA).dropna()
    window = pct.tail(VOL_LOOKBACK)
    if len(window) < 20:
        raise AllocationError("%s 有效 ATR%% 样本不足（%d 个）" % (symbol, len(window)))
    value = float(window.mean())
    if not (value > 0):
        raise AllocationError("%s ATR%% 非正，拒绝分配" % symbol)
    return {
        "symbol": symbol,
        "name": data.symbol_name(symbol),
        "price": float(close.iloc[-1]),
        "price_date": pd.Timestamp(frame["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "atr_pct": value,
        "samples": int(len(window)),
        "data_ref": "%s/none/%s" % (symbol, pd.Timestamp(frame["date"].iloc[0]).strftime("%Y-%m-%d")),
    }


def _returns(symbol: str, as_of: str) -> pd.Series:
    frame = _bars(symbol, as_of)
    close = pd.to_numeric(frame["close"], errors="coerce")
    series = close.pct_change()
    series.index = pd.to_datetime(frame["date"])
    return series.dropna()


def correlation_matrix(symbols: Sequence[str], as_of: str) -> Dict[str, Any]:
    """Pearson matrix on the common intersection, last 120 returns."""
    series = {s: _returns(s, as_of) for s in symbols}
    frame = pd.DataFrame(series).dropna(how="any")
    raw_overlap = len(frame)
    if raw_overlap < MIN_OVERLAP:
        raise AllocationError(
            "共同交易日不足：%d < %d，拒绝在低样本上做相关性降权"
            % (raw_overlap, MIN_OVERLAP)
        )
    window = frame.tail(CORR_WINDOW)
    corr = window.corr(method="pearson")
    matrix = {
        a: {b: (1.0 if a == b else round(float(corr.loc[a, b]), 6)) for b in symbols}
        for a in symbols
    }
    pairs: List[Dict[str, Any]] = []
    for i, a in enumerate(symbols):
        for b in symbols[i + 1:]:
            r = float(corr.loc[a, b])
            pairs.append({
                "a": a, "b": b, "r": round(r, 6),
                "high": bool(abs(r) > HIGH_CORR),
                "label": "高度重合" if abs(r) > HIGH_CORR else (
                    "中度相关" if abs(r) > 0.5 else "低相关"
                ),
            })
    return {
        "matrix": matrix,
        "pairs": pairs,
        "overlap_days": int(len(window)),
        "raw_overlap_days": int(raw_overlap),
        "period_start": window.index[0].strftime("%Y-%m-%d"),
        "period_end": window.index[-1].strftime("%Y-%m-%d"),
        "method": "pearson",
        "window_days": CORR_WINDOW,
    }


def correlation_penalties(
    symbols: Sequence[str], pairs: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Cumulative high-correlation penalty per symbol.

    Each high-correlation pair involving a symbol adds one overlap strike, so a
    symbol inside a three-way cluster is multiplied by 0.7 ** 2 instead of 0.7
    once.  Pure arithmetic over an already computed pair list: no data access,
    no I/O, no order object.
    """
    counts: Dict[str, int] = {str(s): 0 for s in symbols}
    for pair in pairs or []:
        if not isinstance(pair, dict) or not pair.get("high"):
            continue
        for key in (pair.get("a"), pair.get("b")):
            key_text = str(key)
            if key_text in counts:
                counts[key_text] += 1
    factors = {s: float(OVERLAP_PENALTY) ** counts[s] for s in counts}
    return {"counts": counts, "factors": factors}


def overlap_reason(name_a: str, name_b: str) -> str:
    """Render-ready Chinese reason for one penalised pair (UI shows verbatim)."""
    return "[%s] 与 [%s] 高度重合，已自动降权" % (name_a, name_b)


def _lot_floor(value: float, lot: int = DEFAULT_LOT) -> int:
    if value <= 0:
        return 0
    return int(value // lot) * lot


def allocate(
    symbols: Sequence[str],
    *,
    as_of: str,
    total_capital: float,
    lot: int = DEFAULT_LOT,
) -> Dict[str, Any]:
    """Compute inverse-vol weights then correlation-penalise and size lots."""
    clean = _clean_symbols(symbols)
    try:
        capital = float(total_capital)
    except (TypeError, ValueError) as exc:
        raise AllocationError("可分配资金必须是数字") from exc
    if not (capital > 0):
        raise AllocationError("可分配资金必须大于 0")
    vol = {s: atr_pct_60(s, as_of) for s in clean}
    corr = correlation_matrix(clean, as_of)

    inv = {s: 1.0 / vol[s]["atr_pct"] for s in clean}
    inv_sum = sum(inv.values())
    base = {s: inv[s] / inv_sum for s in clean}
    penalties = correlation_penalties(clean, corr["pairs"])
    counts = penalties["counts"]
    factors = penalties["factors"]
    adjusted = {s: base[s] * factors[s] for s in clean}
    reasons: List[str] = []
    penalised: List[Dict[str, Any]] = []
    for pair in corr["pairs"]:
        if not pair["high"]:
            continue
        a, b, r = pair["a"], pair["b"], pair["r"]
        name_a = str(vol[a].get("name") or a)
        name_b = str(vol[b].get("name") or b)
        reasons.append(
            "%s × %s 的 120 日相关系数 r=%.4f > %.1f，两只权重各乘 %.1f 以避免重叠风险。"
            % (a, b, r, HIGH_CORR, OVERLAP_PENALTY)
        )
        reasons.append(overlap_reason(name_a, name_b))
        penalised.append({
            "a": a,
            "b": b,
            "r": r,
            "high": True,
            "label": pair.get("label") or "高度重合",
            "name_a": name_a,
            "name_b": name_b,
            "reason": overlap_reason(name_a, name_b),
            "penalty": float(OVERLAP_PENALTY),
            "overlap_a": int(counts[a]),
            "overlap_b": int(counts[b]),
            "factor_a": float(factors[a]),
            "factor_b": float(factors[b]),
        })
    for s in clean:
        if counts[s] > 1:
            reasons.append(
                "%s 同时与 %d 只标的高度重合，按重叠次数累计降权：权重 ×%.4f（%.1f^%d）。"
                % (
                    str(vol[s].get("name") or s),
                    counts[s],
                    factors[s],
                    OVERLAP_PENALTY,
                    counts[s],
                )
            )
    total_adj = sum(adjusted.values())
    weights = {s: adjusted[s] / total_adj for s in clean}
    for s in clean:
        if base[s] != weights[s]:
            reasons.append(
                "%s 基础权重 %.2f%% → 相关性降权后 %.2f%%。"
                % (s, base[s] * 100, weights[s] * 100)
            )
    if not reasons:
        reasons.append("所选标的 120 日相关系数均未超过 0.8，未触发相关性降权。")
    else:
        reasons.append(
            "相关性降权后按比例归一，最终权重合计 100.00%，整手取整后剩余资金留现金。"
        )

    rows: List[Dict[str, Any]] = []
    invested = 0.0
    for s in clean:
        price = float(vol[s]["price"])
        target_amount = capital * weights[s]
        shares = _lot_floor(target_amount / price, lot)
        amount = shares * price
        invested += amount
        rows.append({
            "symbol": s,
            "name": vol[s]["name"],
            "price": price,
            "price_date": vol[s]["price_date"],
            "atr_pct": vol[s]["atr_pct"],
            "base_weight": base[s],
            "weight": weights[s],
            "target_amount": target_amount,
            "shares": shares,
            "amount": amount,
            "actual_weight": 0.0,
        })
    for row in rows:
        row["actual_weight"] = row["amount"] / capital if capital else 0.0
    return {
        "symbols": clean,
        "as_of": as_of,
        "total_capital": capital,
        "lot": int(lot),
        "vol": vol,
        "correlation": corr,
        "weights": weights,
        "base_weights": base,
        "overlap_counts": {s: int(counts[s]) for s in clean},
        "penalty_factors": {s: float(factors[s]) for s in clean},
        "weights_sum": float(sum(weights.values())),
        "penalty_rule": "每个高度相关对双方各乘 0.7，按重叠次数累计为 0.7^k，最后归一",
        "allocations": rows,
        "invested": invested,
        "cash_left": capital - invested,
        "reasons": reasons,
        "penalised_pairs": penalised,
        "safety": "仅本地计算；不生成订单；实盘开关保持关闭。",
    }
