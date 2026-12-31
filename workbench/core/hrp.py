# -*- coding: utf-8 -*-
"""V7.5.0 HRP (hierarchical risk parity) and allocation diagnostics.

Implements Lopez de Prado's HRP with single-linkage clustering on the
correlation distance, recursive bisection, and inverse-variance allocation
inside each branch.  Covariance is lightly shrunk toward its diagonal so a
short or noisy sample cannot produce a singular matrix.

Everything is long-only.  ``max_weight`` is a hard cap applied after HRP; the
excess is redistributed proportionally among the uncapped assets.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

MIN_OBS = 60
DEFAULT_SHRINKAGE = 0.10
DEFAULT_MAX_WEIGHT = 0.40


def clean_returns(returns: pd.DataFrame, *, min_obs: int = MIN_OBS) -> pd.DataFrame:
    """Numeric, finite, complete-case return matrix with at least min_obs rows."""
    if not isinstance(returns, pd.DataFrame):
        frame = pd.DataFrame(returns)
    else:
        frame = returns.copy()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(axis=1, how="all").dropna(how="any")
    if len(frame) < int(min_obs):
        raise ValueError("有效收益样本不足：需要至少 %d 行，实际 %d 行" % (min_obs, len(frame)))
    if frame.shape[1] < 2:
        raise ValueError("至少需要 2 个标的才能做组合优化")
    return frame


def shrunk_cov(returns: pd.DataFrame, shrinkage: float = DEFAULT_SHRINKAGE) -> pd.DataFrame:
    """Sample covariance shrunk toward its diagonal."""
    frame = clean_returns(returns)
    sample = frame.cov().to_numpy(dtype=float)
    if sample.size == 0:
        raise ValueError("无法估计协方差")
    alpha = min(max(float(shrinkage), 0.0), 1.0)
    target = np.diag(np.diag(sample))
    cov = (1.0 - alpha) * sample + alpha * target
    # A tiny ridge keeps the matrix invertible even with duplicate series.
    cov = cov + np.eye(cov.shape[0]) * 1e-12
    return pd.DataFrame(cov, index=frame.columns, columns=frame.columns)


def corr_from_cov(cov: pd.DataFrame) -> pd.DataFrame:
    values = cov.to_numpy(dtype=float)
    std = np.sqrt(np.diag(values))
    denom = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, values / denom, 0.0)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(np.clip(corr, -1.0, 1.0), index=cov.index, columns=cov.columns)


def _cluster_var(cov: np.ndarray, items: List[int]) -> float:
    sub = cov[np.ix_(items, items)]
    diag = np.diag(sub).copy()
    diag[diag <= 0] = 1e-12
    inv = 1.0 / diag
    weights = inv / inv.sum()
    return float(weights @ sub @ weights)


def _recursive_bisection(cov: np.ndarray, order: List[int]) -> np.ndarray:
    weights = np.ones(len(cov), dtype=float)

    def split(items: List[int]) -> None:
        if len(items) <= 1:
            return
        mid = len(items) // 2
        left, right = items[:mid], items[mid:]
        var_left = _cluster_var(cov, left)
        var_right = _cluster_var(cov, right)
        total = var_left + var_right
        alpha = 0.5 if total <= 0 else 1.0 - var_left / total
        for idx in left:
            weights[idx] *= alpha
        for idx in right:
            weights[idx] *= (1.0 - alpha)
        split(left)
        split(right)

    split(list(order))
    return weights


def _quasi_diag(link: np.ndarray, n: int) -> List[int]:
    return [int(x) for x in leaves_list(link)]


def hrp_weights(cov: pd.DataFrame, *, max_weight: float = DEFAULT_MAX_WEIGHT) -> pd.Series:
    """Long-only HRP weights, capped and renormalised."""
    corr = corr_from_cov(cov)
    values = corr.to_numpy(dtype=float)
    distance = np.sqrt(np.clip((1.0 - values) / 2.0, 0.0, 1.0))
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    link = linkage(condensed, method="single")
    order = _quasi_diag(link, len(cov))
    raw = _recursive_bisection(cov.to_numpy(dtype=float), order)
    series = pd.Series(raw, index=cov.index, dtype=float)
    series = series / series.sum() if series.sum() > 0 else pd.Series(1.0 / len(series), index=series.index)
    return cap_weights(series, max_weight=max_weight)


def inverse_vol_weights(cov: pd.DataFrame) -> pd.Series:
    vol = np.sqrt(np.clip(np.diag(cov.to_numpy(dtype=float)), 1e-18, None))
    inv = 1.0 / vol
    return pd.Series(inv / inv.sum(), index=cov.index, dtype=float)


def equal_weights(columns: Iterable[Any]) -> pd.Series:
    cols = list(columns)
    return pd.Series(1.0 / len(cols), index=cols, dtype=float)


def cap_weights(weights: pd.Series, *, max_weight: float = DEFAULT_MAX_WEIGHT) -> pd.Series:
    """Clip to the cap and spread the excess over assets that still have room."""
    w = weights.astype(float).clip(lower=0.0)
    total = w.sum()
    if total <= 0:
        return pd.Series(1.0 / len(w), index=w.index, dtype=float)
    w = w / total
    cap = float(max_weight)
    if cap <= 0 or cap * len(w) < 1.0 - 1e-12:
        cap = 1.0 / len(w)
    for _ in range(100):
        excess = float((w - cap).clip(lower=0.0).sum())
        if excess <= 1e-12:
            break
        w = w.clip(upper=cap)
        room = (cap - w)
        open_total = float(room.sum())
        if open_total <= 1e-12:
            break
        w = w + excess * room / open_total
        w = w.clip(upper=cap)
    w = w / w.sum()
    return w


def effective_bets(weights: pd.Series, corr: pd.DataFrame) -> float:
    """1 / sum(w_i w_j rho_ij): 1 means one bet, N means fully independent."""
    w = weights.reindex(corr.index).fillna(0.0).to_numpy(dtype=float)
    denom = float(w @ corr.to_numpy(dtype=float) @ w)
    if denom <= 1e-12:
        return float(len(corr))
    return 1.0 / denom


def portfolio_stats(weights: pd.Series, returns: pd.DataFrame) -> Dict[str, Any]:
    frame = clean_returns(returns)
    w = weights.reindex(frame.columns).fillna(0.0).astype(float)
    if w.sum() > 0:
        w = w / w.sum()
    daily = frame.to_numpy(dtype=float) @ w.to_numpy(dtype=float)
    equity = np.cumprod(1.0 + daily)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    vol = float(np.std(daily, ddof=0) * math.sqrt(252.0))
    annual = float((equity[-1] ** (252.0 / len(daily)) - 1.0)) if len(daily) else 0.0
    sharpe = annual / vol if vol > 0 else 0.0
    cov = shrunk_cov(frame)
    corr = corr_from_cov(cov)
    return {
        "weights": {str(k): float(v) for k, v in w.items()},
        "vol": vol,
        "annual_return": annual,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "effective_bets": effective_bets(w, corr),
        "n_assets": int(len(frame.columns)),
        "observations": int(len(frame)),
    }


def compare(returns: pd.DataFrame, *, max_weight: float = DEFAULT_MAX_WEIGHT) -> Dict[str, Any]:
    """Equal / inverse-vol / HRP side by side on the same sample."""
    frame = clean_returns(returns)
    cov = shrunk_cov(frame)
    methods = {
        "equal": equal_weights(frame.columns),
        "inverse_vol": inverse_vol_weights(cov),
        "hrp": hrp_weights(cov, max_weight=max_weight),
    }
    table = []
    for key, weights in methods.items():
        stats = portfolio_stats(weights, frame)
        row = {"method": key, **stats}
        table.append(row)
    order = sorted(table, key=lambda item: item["vol"])
    return {
        "methods": table,
        "lowest_vol": order[0]["method"],
        "best_sharpe": max(table, key=lambda item: item["sharpe"])["method"],
        "n_assets": int(frame.shape[1]),
        "observations": int(frame.shape[0]),
        "max_weight": float(max_weight),
    }


def weights_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = {item["method"]: item["weights"] for item in result.get("methods", [])}
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).fillna(0.0)


def metrics_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = result.get("methods", [])
    return pd.DataFrame([{
        "方法": {"equal": "等权", "inverse_vol": "波动倒数", "hrp": "HRP"}.get(item["method"], item["method"]),
        "年化波动": item["vol"],
        "年化收益": item["annual_return"],
        "夏普": item["sharpe"],
        "最大回撤": item["max_drawdown"],
        "有效下注数": item["effective_bets"],
    } for item in rows])


__all__ = [
    "MIN_OBS", "DEFAULT_SHRINKAGE", "DEFAULT_MAX_WEIGHT", "clean_returns",
    "shrunk_cov", "corr_from_cov", "hrp_weights", "inverse_vol_weights",
    "equal_weights", "cap_weights", "effective_bets", "portfolio_stats",
    "compare", "weights_frame", "metrics_frame",
]
