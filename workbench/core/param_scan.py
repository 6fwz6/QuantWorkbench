# -*- coding: utf-8 -*-
"""Bollinger parameter robustness scan for the local workbench.

The scan is deliberately a thin layer over the existing PIT backtest engine:

* one audited data_ref is used for every cell, so the engine re-checks its sha1;
* T+1, limit filtering, lot size, costs and position sizing are passed through
  exactly as a normal single run;
* no market data is fetched and no cache file is written;
* individual cells are NOT saved as workbench runs. Only a compact scan summary
  (parameters, metrics, verdict) is persisted for reproducibility.
* V5.2 adds a second stage: the full-period sharpe Top3 are re-run on a 7:3 time
  split so sample-out performance is reported next to the sample-in numbers.
  That walk-forward stage runs in memory only (no run, no cache write) and never
  changes the 400-cell contract or the prepared data path.

It is a research tool, not a forecast or a live trading signal.
"""
from __future__ import annotations

import csv
import io
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from workbench.core import backtest

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR = ROOT / "reports" / "param_scans"

# 20 x 20 = 400 cells (V5.1). 20 / 2.0 is the page default and is included.
PERIODS: Tuple[int, ...] = tuple(range(10, 30))
MULTIPLIERS: Tuple[float, ...] = tuple(round(1.5 + 0.1 * i, 1) for i in range(20))
DEFAULT_RSI_WINDOW = 14
DEFAULT_RSI_ENTRY = 30.0
DEFAULT_RSI_EXIT = 50.0

# V5.2 sample-out verification. A cell needs at least this many fills before its
# sharpe is treated as statistically meaningful (the UI greys the others out).
MIN_POWER_TRADES = 5
WALK_FORWARD_TOP = 3
WALK_FORWARD_IN_RATIO = 0.7
# A Top3 parameter set is treated as severely overfit when its sample-out sharpe
# is negative, or when the in-sample sharpe drops by more than this much.  The
# stored `decay` is out - in (negative = worse), so the drop is in - out.
WALK_FORWARD_MAX_DROP = 0.5

# V6.13.0: the same 20 x 20 heat map also serves the momentum-breakout strategy.
# A cell is (breakout lookback, ADX(14) threshold) and keeps the historical
# bb_window / bb_k keys on purpose so the heat map, the statistical-power flag
# and the 7:3 walk-forward stage are shared instead of duplicated.
MOMENTUM_PERIODS: Tuple[int, ...] = tuple(range(10, 30))
ADX_THRESHOLDS: Tuple[float, ...] = tuple(float(15 + i) for i in range(20))
DEFAULT_BREAKOUT_WINDOW = 20
DEFAULT_ADX_WINDOW = 14
DEFAULT_ADX_THRESHOLD = 25.0
DEFAULT_FAST_MA = 20
DEFAULT_SLOW_MA = 60
STRATEGY_BOLLINGER = "bollinger_rsi"
STRATEGY_MOMENTUM = "momentum_breakout"
STRATEGY_LABELS = {
    STRATEGY_BOLLINGER: "布林带 + RSI 均值回归",
    STRATEGY_MOMENTUM: "动量突破策略",
}


def build_grid(
    periods: Sequence[int] = PERIODS,
    multipliers: Sequence[float] = MULTIPLIERS,
) -> List[Dict[str, float]]:
    """Return the cartesian product in stable period-then-k order."""
    cells: List[Dict[str, float]] = []
    seen = set()
    for period in periods:
        p = int(period)
        if p < 2 or p > 250:
            raise ValueError("bb_window must be in [2, 250], got %r" % (period,))
        for mult in multipliers:
            k = float(mult)
            if not (0.1 <= k <= 10.0):
                raise ValueError("bb_k must be in [0.1, 10.0], got %r" % (mult,))
            key = (p, round(k, 8))
            if key in seen:
                continue
            seen.add(key)
            cells.append({"bb_window": p, "bb_k": k})
    if not cells:
        raise ValueError("empty parameter grid")
    return cells


def build_momentum_grid(
    windows: Sequence[int] = MOMENTUM_PERIODS,
    thresholds: Sequence[float] = ADX_THRESHOLDS,
) -> List[Dict[str, float]]:
    """Return the momentum cartesian product in stable window-then-ADX order.

    The cell keeps bb_window / bb_k as its field names: bb_window is the
    breakout lookback and bb_k is the ADX threshold. That is deliberate - the
    heat map, ranking and walk-forward code all read those two fields.
    """
    cells: List[Dict[str, float]] = []
    for window in windows:
        w = int(window)
        if w < 5 or w > 120:
            raise ValueError("breakout_window must be in [5, 120], got %r" % (window,))
        for threshold in thresholds:
            value = float(threshold)
            if not (5.0 <= value <= 60.0):
                raise ValueError("adx_threshold must be in [5, 60], got %r" % (threshold,))
            cells.append({"bb_window": w, "bb_k": value})
    if not cells:
        raise ValueError("empty momentum parameter grid")
    return cells


def _num(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
        if out != out:  # NaN
            return None
        return out
    except (TypeError, ValueError):
        return None


def walk_forward_risk(item: Dict[str, Any]) -> Dict[str, Any]:
    """Classify one 7:3 walk-forward item for the UI and the AI Prompt.

    The scan stores ``decay = out_sample_sharpe - in_sample_sharpe``.  A
    positive decay therefore means the out-of-sample result *improved*, so the
    literal condition "decay > 0.5" from the V6.10.3 brief would flag a good
    result.  This helper keeps the requested displayed decay (out - in) but
    judges the drop (in - out) instead, which is the economically meaningful
    loss of performance.

    Never raises for missing/malformed fields: an item without at least
    MIN_POWER_TRADES on both sides is reported as ``insufficient`` rather than
    being silently treated as a pass.
    """
    item = item if isinstance(item, dict) else {}
    in_s = _num(item.get("in_sample_sharpe"))
    out_s = _num(item.get("out_sample_sharpe"))
    in_t = _num(item.get("in_sample_trades"))
    out_t = _num(item.get("out_sample_trades"))
    decay = _num(item.get("decay"))
    if decay is None and in_s is not None and out_s is not None:
        decay = round(float(out_s) - float(in_s), 6)
    drop = round(float(in_s) - float(out_s), 6) if in_s is not None and out_s is not None else None
    error = str(item.get("error") or "").strip()

    low_power = bool(error) or in_s is None or out_s is None
    if not low_power:
        if in_t is None or int(in_t) < MIN_POWER_TRADES:
            low_power = True
        if out_t is None or int(out_t) < MIN_POWER_TRADES:
            low_power = True

    if low_power:
        if error:
            reason = "样本外验证失败：%s" % error
        elif in_s is None or out_s is None:
            reason = "样本内或样本外夏普不可计算"
        else:
            reason = "样本内或样本外交易少于 %d 笔" % MIN_POWER_TRADES
        return {
            "in_sample_sharpe": in_s,
            "out_sample_sharpe": out_s,
            "in_sample_trades": int(in_t) if in_t is not None else None,
            "out_sample_trades": int(out_t) if out_t is not None else None,
            "decay": decay,
            "drop": drop,
            "low_power": True,
            "severe": False,
            "status": "insufficient",
            "label": "🟡 统计力不足",
            "reason": reason,
        }

    if out_s < 0.0:
        severe = True
        reason = "样本外夏普为负（%.3f）" % out_s
    elif drop is not None and drop > WALK_FORWARD_MAX_DROP + 1e-12:
        severe = True
        reason = "样本内夏普下滑 %.3f（阈值 %.1f）" % (drop, WALK_FORWARD_MAX_DROP)
    else:
        severe = False
        reason = "样本外夏普未转负，且下滑未超过 %.1f" % WALK_FORWARD_MAX_DROP
    return {
        "in_sample_sharpe": in_s,
        "out_sample_sharpe": out_s,
        "in_sample_trades": int(in_t),
        "out_sample_trades": int(out_t),
        "decay": decay,
        "drop": drop,
        "low_power": False,
        "severe": severe,
        "status": "severe" if severe else "ok",
        "label": "🔴 严重过拟合" if severe else "🟢 通过",
        "reason": reason,
    }


def _median(values: Sequence[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    annual = [r["annual_return"] for r in rows if r.get("annual_return") is not None]
    sharpes = [r["sharpe"] for r in rows if r.get("sharpe") is not None]
    mdds = [r["max_drawdown"] for r in rows if r.get("max_drawdown") is not None]
    positive = [v for v in annual if v > 0.0]
    n = len(rows)
    ratio = (len(positive) / len(annual)) if annual else 0.0
    median_annual = _median(annual)
    median_sharpe = _median(sharpes)

    def _rank(r: Dict[str, Any]) -> float:
        value = r.get("annual_return")
        return float(value) if value is not None else -1e9

    best = max(rows, key=_rank)
    worst = min(rows, key=_rank)

    median_max_drawdown = _median(mdds)
    if not annual:
        level = "不可评估"
        verdict = (
            "%d 组都未能算出年化收益，无法判断参数平原；请检查数据区间与策略交易次数。"
            % n
        )
    elif (
        ratio >= 0.75
        and median_sharpe is not None
        and median_sharpe >= 0.50
        and median_max_drawdown is not None
        and median_max_drawdown <= 0.25
    ):
        level = "稳健"
        verdict = (
            "参数平原较宽：%d/%d 组年化为正，中位夏普 %.2f，中位回撤 %.2f%%；没有看到只靠单点参数才有效。"
            % (len(positive), n, median_sharpe, median_max_drawdown * 100.0)
        )
    elif ratio >= 0.75:
        level = "谨慎"
        verdict = (
            "参数平原较宽（%d/%d 组年化为正），但中位夏普 %s、中位最大回撤 %s；"
            "参数不敏感不等于风险收益比合格，不能据此认为可交易。"
            % (
                len(positive), n,
                "-" if median_sharpe is None else "%.2f" % median_sharpe,
                "-" if median_max_drawdown is None else "%.2f%%" % (median_max_drawdown * 100.0),
            )
        )
    elif ratio >= 0.50:
        level = "谨慎"
        verdict = (
            "部分参数有效：%d/%d 组年化为正，中位夏普 %s；结果对参数有一定依赖，别只看最漂亮的一格。"
            % (len(positive), n, "-" if median_sharpe is None else "%.2f" % median_sharpe)
        )
    else:
        level = "脆弱"
        verdict = (
            "仅少数参数有效：%d/%d 组年化为正，中位夏普 %s；更像局部最优/过拟合，不能据此认为策略稳健。"
            % (len(positive), n, "-" if median_sharpe is None else "%.2f" % median_sharpe)
        )

    notes: List[str] = []
    if best.get("annual_return") is not None and median_annual is not None:
        gap = float(best["annual_return"]) - median_annual
        if gap > 0.15 and ratio < 0.75:
            notes.append(
                "最佳格年化 %.2f%%，比中位数高 %.2f 个百分点，存在参数挑选风险。"
                % (best["annual_return"] * 100.0, gap * 100.0)
            )
    if median_max_drawdown is not None and median_max_drawdown > 0.20:
        notes.append(
            "中位最大回撤 %.2f%%，即使多数参数为正，回撤也偏大。"
            % (median_max_drawdown * 100.0)
        )
    if median_sharpe is not None and median_sharpe < 0.50:
        notes.append("中位夏普 %.2f，低于 0.50，收益补偿偏薄。" % median_sharpe)
    low_trade = [r for r in rows if (r.get("trades") or 0) < MIN_POWER_TRADES]
    if low_trade:
        notes.append("%d 组交易次数少于 5 笔，个别格子的指标统计力很弱。" % len(low_trade))
    if len(annual) < n:
        notes.append("%d 组年化不可计算（例如亏损超过 100%%），已从统计中排除。" % (n - len(annual)))

    return {
        "level": level,
        "verdict": verdict,
        "notes": notes,
        "cells": n,
        "positive_cells": len(positive),
        "positive_ratio": round(ratio, 6),
        "median_annual": median_annual,
        "median_sharpe": median_sharpe,
        "median_max_drawdown": _median(mdds),
        "min_annual": min(annual) if annual else None,
        "max_annual": max(annual) if annual else None,
        "best_cell": {
            "bb_window": best.get("bb_window"),
            "bb_k": best.get("bb_k"),
            "annual_return": best.get("annual_return"),
            "sharpe": best.get("sharpe"),
        },
        "worst_cell": {
            "bb_window": worst.get("bb_window"),
            "bb_k": worst.get("bb_k"),
            "annual_return": worst.get("annual_return"),
            "sharpe": worst.get("sharpe"),
        },
        "caveat": "单标的、单区间、日线研究扫描；参数平原不等于未来收益，不能替代样本外验证。",
    }


def robustness_stats(scan: Dict[str, Any]) -> Dict[str, Any]:
    """V6.8.1: compact, deterministic robustness statistics for UI and AI.

    The cell grid is the 20x20 Bollinger grid.  "Island" means the best sharpe
    cell is strong while its immediate 8 neighbours are weak; that is the
    signature of a parameter-specific fluke rather than a broad plateau.  The
    function never mutates *scan* and never raises for malformed rows.
    """
    rows = [dict(row) for row in (scan.get("rows") or []) if isinstance(row, dict)]
    cells = len(rows)
    sharpes = [_num(row.get("sharpe")) for row in rows]
    sharpes = [v for v in sharpes if v is not None]
    annuals = [_num(row.get("annual_return")) for row in rows]
    annuals = [v for v in annuals if v is not None]
    mdds = [_num(row.get("max_drawdown")) for row in rows]
    mdds = [v for v in mdds if v is not None]
    positive = sum(1 for v in annuals if v > 0.0)
    positive_ratio = (float(positive) / float(len(annuals))) if annuals else 0.0
    median_sharpe = _median(sharpes)
    median_max_drawdown = _median(mdds)
    median_annual = _median(annuals)

    grid: Dict[Tuple[int, float], float] = {}
    for row in rows:
        sharpe = _num(row.get("sharpe"))
        if sharpe is None:
            continue
        try:
            grid[(int(row.get("bb_window")), round(float(row.get("bb_k")), 8))] = sharpe
        except (TypeError, ValueError):
            continue
    periods = sorted({key[0] for key in grid})
    multipliers = sorted({key[1] for key in grid})
    p_index = {value: idx for idx, value in enumerate(periods)}
    k_index = {value: idx for idx, value in enumerate(multipliers)}

    best: Optional[Dict[str, Any]] = None
    for idx, row in enumerate(rows):
        sharpe = _num(row.get("sharpe"))
        if sharpe is None:
            continue
        if best is None or sharpe > float(best.get("sharpe") or -1e18):
            best = {
                "bb_window": row.get("bb_window"),
                "bb_k": row.get("bb_k"),
                "sharpe": sharpe,
                "annual_return": _num(row.get("annual_return")),
                "max_drawdown": _num(row.get("max_drawdown")),
                "trades": int(row.get("trades") or 0),
                "index": idx,
            }

    neighbours: List[float] = []
    if best is not None:
        try:
            p = int(best["bb_window"])
            k = round(float(best["bb_k"]), 8)
            pi = p_index[p]
            ki = k_index[k]
            for dp in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if dp == 0 and dk == 0:
                        continue
                    np_idx = pi + dp
                    nk_idx = ki + dk
                    if 0 <= np_idx < len(periods) and 0 <= nk_idx < len(multipliers):
                        value = grid.get((periods[np_idx], multipliers[nk_idx]))
                        if value is not None:
                            neighbours.append(float(value))
        except (KeyError, TypeError, ValueError):
            neighbours = []
    neighbour_median = _median(neighbours)
    best_sharpe = float(best["sharpe"]) if best is not None else None
    island_gap = (
        round(best_sharpe - neighbour_median, 6)
        if best_sharpe is not None and neighbour_median is not None
        else None
    )
    island = bool(
        best_sharpe is not None
        and best_sharpe > 0.0
        and neighbour_median is not None
        and len(neighbours) >= 2
        and neighbour_median <= 0.15
        and island_gap is not None
        and island_gap >= 0.30
    )

    if cells == 0:
        structure = "无有效结果"
    elif island:
        structure = "疑似孤岛"
    elif (
        positive_ratio >= 0.60
        and median_sharpe is not None
        and median_sharpe >= 0.30
        and median_max_drawdown is not None
        and median_max_drawdown <= 0.30
    ):
        structure = "稳健平原"
    elif positive_ratio >= 0.50:
        structure = "部分有效"
    else:
        structure = "脆弱"

    usable = bool(
        cells > 0
        and positive_ratio >= 0.50
        and median_sharpe is not None
        and median_sharpe >= 0.20
        and not island
    )
    if cells == 0:
        verdict = "没有可用的参数格，无法判断稳健性。"
    elif island:
        verdict = (
            "疑似孤岛：最佳格夏普 %.3f，相邻参数中位夏普 %s，差 %s；"
            "不能把最佳格当作稳健证据。"
            % (
                float(best_sharpe or 0.0),
                "-" if neighbour_median is None else "%.3f" % neighbour_median,
                "-" if island_gap is None else "%.3f" % island_gap,
            )
        )
    elif not usable:
        verdict = (
            "策略不可用：正收益组合 %d/%d（%.1f%%），中位夏普 %s"
            "%s；不要盲目乐观。"
            % (
                positive, cells, positive_ratio * 100.0,
                "-" if median_sharpe is None else "%.3f" % median_sharpe,
                "" if (median_sharpe is not None and median_sharpe >= 0.20) else (
                    "（低于 0.20 的可用门槛，因此结构标签“%s”只表示正收益占比过半，"
                    "不代表策略可用）" % structure),
            )
        )
    elif structure == "稳健平原":
        verdict = (
            "稳健平原迹象：正收益组合 %d/%d（%.1f%%），中位夏普 %.3f，"
            "中位最大回撤 %.2f%%。"
            % (
                positive, cells, positive_ratio * 100.0, float(median_sharpe),
                float(median_max_drawdown) * 100.0,
            )
        )
    else:
        verdict = (
            "部分有效但不构成稳健平原：正收益组合 %d/%d（%.1f%%），"
            "中位夏普 %s。"
            % (
                positive, cells, positive_ratio * 100.0,
                "-" if median_sharpe is None else "%.3f" % median_sharpe,
            )
        )

    walk = scan.get("walk_forward") or {}
    oos: List[Dict[str, Any]] = []
    for item in walk.get("items") or []:
        if not isinstance(item, dict):
            continue
        oos.append({
            "bb_window": item.get("bb_window"),
            "bb_k": item.get("bb_k"),
            "in_sample_sharpe": _num(item.get("in_sample_sharpe")),
            "out_sample_sharpe": _num(item.get("out_sample_sharpe")),
            "out_sample_trades": item.get("out_sample_trades"),
            "decay": _num(item.get("decay")),
            "split_date": item.get("split_date"),
        })

    return {
        "available": bool(cells),
        "cells": cells,
        "positive_cells": positive,
        "positive_ratio": round(positive_ratio, 6),
        "median_annual": median_annual,
        "median_sharpe": median_sharpe,
        "median_max_drawdown": median_max_drawdown,
        "best_cell": best,
        "best_neighbour_median_sharpe": neighbour_median,
        "best_neighbour_count": len(neighbours),
        "island_gap": island_gap,
        "island": island,
        "structure": structure,
        "usable": usable,
        "verdict": verdict,
        "out_of_sample_top3": oos,
        "walk_forward_note": str(walk.get("note") or ""),
    }


def _signals_for(close: np.ndarray, mid: np.ndarray, sd: np.ndarray,
                rsi: np.ndarray, k: float, entry: float, exit_: float) -> np.ndarray:
    """Vectorized equivalent of quant_mcp.build_signals for bollinger_rsi."""
    valid = ~np.isnan(mid) & ~np.isnan(rsi)
    buy = valid & (close < mid - float(k) * sd) & (rsi < float(entry))
    sell = valid & ((close >= mid) | (rsi > float(exit_)))
    return np.where(buy, 1, np.where(sell, -1, 0)).astype(int)


def _momentum_signals(
    bars: pd.DataFrame,
    window: int,
    threshold: float,
    *,
    adx_window: int,
    fast_ma: int,
    slow_ma: int,
    adx: Optional[np.ndarray] = None,
    prior_high: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized equivalent of quant_mcp.build_signals for momentum_breakout."""
    qm = backtest.qm
    close = bars["close"].astype(float).to_numpy()
    if adx is None:
        adx = np.asarray(qm.adx_wilder(bars, int(adx_window)), dtype=float)
    series = pd.Series(close)
    if prior_high is None:
        prior_high = (
            bars["high"].astype(float)
            .rolling(int(window), min_periods=int(window)).max().shift(1)
            .to_numpy()
        )
    fast = series.rolling(int(fast_ma), min_periods=int(fast_ma)).mean().to_numpy()
    slow = series.rolling(int(slow_ma), min_periods=int(slow_ma)).mean().to_numpy()
    valid = (
        ~np.isnan(prior_high) & ~np.isnan(adx)
        & ~np.isnan(fast) & ~np.isnan(slow)
    )
    buy = valid & (close > prior_high) & (adx > float(threshold)) & (fast > slow)
    sell = valid & (close < fast)
    return np.where(buy, 1, np.where(sell, -1, 0)).astype(int)


def _prepared_outputs(
    prepared: Dict[str, Any],
    grid: List[Dict[str, float]],
    *,
    data_ref: str,
    rsi_window: int,
    rsi_entry: float,
    rsi_exit: float,
    cost_bps: float,
    t_plus_1: bool,
    limit_filter: bool,
    initial_cash: float,
    position_pct: float,
    progress: Optional[Callable[[int, int], None]],
    strategy: str = STRATEGY_BOLLINGER,
    adx_window: int = DEFAULT_ADX_WINDOW,
    fast_ma: int = DEFAULT_FAST_MA,
    slow_ma: int = DEFAULT_SLOW_MA,
) -> List[Dict[str, Any]]:
    """Run every cell against one shared bars frame and precomputed arrays.

    V6.13.0: strategy selects the signal family. Both families keep the same
    cell keys and row shape, so the heat map, the statistical-power flag and
    the walk-forward stage are shared. Momentum cells run with the managed exit
    layer, so the ATR trailing stop is part of every cell, exactly as it is for
    a single backtest.
    """
    qm = backtest.qm
    bars = prepared["bars"]
    close = bars["close"].astype(float).to_numpy()
    series = pd.Series(close)
    momentum = str(strategy) == STRATEGY_MOMENTUM
    rsi: Optional[np.ndarray] = None
    adx: Optional[np.ndarray] = None
    if momentum:
        adx = np.asarray(qm.adx_wilder(bars, int(adx_window)), dtype=float)
    else:
        rsi = qm.rsi_wilder(series, int(rsi_window)).to_numpy()
    period_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    high_cache: Dict[int, np.ndarray] = {}
    outputs: List[Dict[str, Any]] = []
    total = len(grid)

    for idx, cell in enumerate(grid):
        period = int(cell["bb_window"])
        k = float(cell["bb_k"])
        if momentum:
            if period not in high_cache:
                high_cache[period] = (
                    bars["high"].astype(float)
                    .rolling(period, min_periods=period).max().shift(1)
                    .to_numpy()
                )
            signals = _momentum_signals(
                bars, period, k, adx_window=int(adx_window),
                fast_ma=int(fast_ma), slow_ma=int(slow_ma),
                adx=adx, prior_high=high_cache[period],
            )
            spec = {
                "type": "momentum_breakout",
                "breakout_window": period,
                "adx_window": int(adx_window),
                "adx_threshold": k,
                "fast_ma": int(fast_ma),
                "slow_ma": int(slow_ma),
                "exit_mode": "managed",
                "atr_stop_mult": 2.0,
            }
        else:
            if period not in period_cache:
                mid = series.rolling(period, min_periods=period).mean().to_numpy()
                sd = series.rolling(period, min_periods=period).std(ddof=0).to_numpy()
                period_cache[period] = (mid, sd)
            mid, sd = period_cache[period]
            signals = _signals_for(close, mid, sd, rsi, k,
                                   float(rsi_entry), float(rsi_exit))
            spec = {
                "type": "bollinger_rsi",
                "bb_window": period,
                "bb_k": k,
                "rsi_window": int(rsi_window),
                "rsi_entry": float(rsi_entry),
                "rsi_exit": float(rsi_exit),
            }
        try:
            engine = qm.BacktestEngine(
                bars,
                cost_bps=float(cost_bps),
                t_plus_1=bool(t_plus_1),
                limit_filter=bool(limit_filter),
                initial_cash=float(initial_cash),
                position_pct=float(position_pct),
            )
            result = engine.run(spec, signals=signals, compact=True)
        except Exception as exc:
            raise RuntimeError(
                "参数扫描在 bb_window=%s, bb_k=%s 失败：%s"
                % (cell["bb_window"], cell["bb_k"], exc)
            ) from exc
        result["data_ref"] = data_ref
        constraints = result.get("constraints") or {}
        if "t_plus_1" in constraints and bool(constraints["t_plus_1"]) != bool(t_plus_1):
            raise RuntimeError("参数扫描的 T+1 口径与请求不一致")
        if "limit_filter" in constraints and bool(constraints["limit_filter"]) != bool(limit_filter):
            raise RuntimeError("参数扫描的一字板口径与请求不一致")
        metrics = result.get("metrics") or {}
        outputs.append({
            "index": idx,
            "constraints": dict(constraints),
            "row": {
                "bb_window": period,
                "bb_k": k,
                "annual_return": _num(metrics.get("annual_return")),
                "total_return": _num(metrics.get("total_return")),
                "sharpe": _num(metrics.get("sharpe")),
                "max_drawdown": _num(metrics.get("max_drawdown")),
                "trades": int(metrics.get("trades") or 0),
                "round_trips": int(metrics.get("round_trips") or 0),
                "win_rate": _num(metrics.get("win_rate")),
                "exposure": _num(metrics.get("exposure")),
            },
        })
        if progress is not None:
            progress(idx + 1, total)
    return outputs


def _split_point(total_bars: int) -> int:
    """Number of in-sample bars for the 7:3 walk-forward split.

    Integer arithmetic keeps the boundary exact: int(70 * 0.7) is 48 in
    floating point because 0.7 cannot be represented exactly, while 70 bars
    should split 49 / 21.  The in-sample window therefore gets floor(70%).
    """
    return (int(total_bars) * 7) // 10


def _top_sharpe_rows(
    rows: Sequence[Dict[str, Any]],
    count: int = WALK_FORWARD_TOP,
) -> List[Dict[str, Any]]:
    """Pick the full-period sharpe leaders that are usable as evidence.

    A row with an undefined sharpe, or with fewer than MIN_POWER_TRADES fills,
    cannot win: its point estimate is too weak to justify an out-of-sample
    re-run.  Ties fall back to the stable grid order, never to dict order.
    """
    eligible: List[Tuple[int, Dict[str, Any]]] = []
    for position, row in enumerate(rows):
        sharpe = row.get("sharpe")
        if sharpe is None:
            continue
        if int(row.get("trades") or 0) < MIN_POWER_TRADES:
            continue
        eligible.append((position, row))
    eligible.sort(key=lambda pair: (-float(pair[1]["sharpe"]), pair[0]))
    return [row for _, row in eligible[:max(int(count), 0)]]


def _full_period_signals(
    bars: pd.DataFrame,
    *,
    period: int,
    k: float,
    rsi_window: int,
    rsi_entry: float,
    rsi_exit: float,
    strategy: str = STRATEGY_BOLLINGER,
    adx_window: int = DEFAULT_ADX_WINDOW,
    fast_ma: int = DEFAULT_FAST_MA,
    slow_ma: int = DEFAULT_SLOW_MA,
) -> np.ndarray:
    """Rebuild the same close-of-bar signals the full-period cell used.

    Signal i only depends on closes up to i (rolling window / Wilder RSI / Wilder
    ADX), so slicing this array for the out-of-sample window cannot introduce
    look-ahead.
    """
    if str(strategy) == STRATEGY_MOMENTUM:
        return _momentum_signals(
            bars, int(period), float(k), adx_window=int(adx_window),
            fast_ma=int(fast_ma), slow_ma=int(slow_ma),
        )
    close = bars["close"].astype(float).to_numpy()
    series = pd.Series(close)
    mid = series.rolling(int(period), min_periods=int(period)).mean().to_numpy()
    sd = series.rolling(int(period), min_periods=int(period)).std(ddof=0).to_numpy()
    rsi = backtest.qm.rsi_wilder(series, int(rsi_window)).to_numpy()
    return _signals_for(close, mid, sd, rsi, float(k),
                        float(rsi_entry), float(rsi_exit))


def _segment_metrics(
    bars: pd.DataFrame,
    signals: np.ndarray,
    spec: Dict[str, Any],
    engine_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    engine = backtest.qm.BacktestEngine(bars, **engine_kwargs)
    result = engine.run(spec, signals=signals, compact=True)
    metrics = result.get("metrics") or {}
    return {
        "sharpe": _num(metrics.get("sharpe")),
        "annual_return": _num(metrics.get("annual_return")),
        "win_rate": _num(metrics.get("win_rate")),
        "trades": int(metrics.get("trades") or 0),
    }


def _walk_forward_cell(
    prepared: Dict[str, Any],
    row: Dict[str, Any],
    *,
    rsi_window: int,
    rsi_entry: float,
    rsi_exit: float,
    cost_bps: float,
    t_plus_1: bool,
    limit_filter: bool,
    initial_cash: float,
    position_pct: float,
    strategy: str = STRATEGY_BOLLINGER,
    adx_window: int = DEFAULT_ADX_WINDOW,
    fast_ma: int = DEFAULT_FAST_MA,
    slow_ma: int = DEFAULT_SLOW_MA,
) -> Dict[str, Any]:
    """Run one 7:3 split. Errors are captured per cell, never raised."""
    bars = prepared["bars"]
    total = int(len(bars))
    split = _split_point(total)
    split_date: Optional[str] = None
    if 0 < split < total:
        split_date = pd.Timestamp(bars["date"].iloc[split]).strftime("%Y-%m-%d")
    item: Dict[str, Any] = {
        "bb_window": int(row["bb_window"]),
        "bb_k": float(row["bb_k"]),
        "full_sharpe": _num(row.get("sharpe")),
        "split_index": int(split),
        "split_date": split_date,
        "in_sample_bars": int(split),
        "out_sample_bars": int(total - split),
        "in_sample_sharpe": None,
        "out_sample_sharpe": None,
        "in_sample_win_rate": None,
        "out_sample_win_rate": None,
        "decay": None,
        "in_sample_trades": None,
        "out_sample_trades": None,
    }
    if total < 2 or split <= 0 or split >= total:
        item["error"] = "bars 数量 %d 无法做 7:3 时间切分" % total
        return item
    if split < 3 or (total - split) < 3:
        item["error"] = (
            "7:3 切分后样本过短：样本内 %d 根 / 样本外 %d 根（引擎至少需要 3 根）"
            % (split, total - split)
        )
        return item

    if str(strategy) == STRATEGY_MOMENTUM:
        spec = {
            "type": "momentum_breakout",
            "breakout_window": int(row["bb_window"]),
            "adx_threshold": float(row["bb_k"]),
            "adx_window": int(adx_window),
            "fast_ma": int(fast_ma),
            "slow_ma": int(slow_ma),
            "exit_mode": "managed",
            "atr_stop_mult": 2.0,
        }
    else:
        spec = {
            "type": "bollinger_rsi",
            "bb_window": int(row["bb_window"]),
            "bb_k": float(row["bb_k"]),
            "rsi_window": int(rsi_window),
            "rsi_entry": float(rsi_entry),
            "rsi_exit": float(rsi_exit),
        }
    engine_kwargs = {
        "cost_bps": float(cost_bps),
        "t_plus_1": bool(t_plus_1),
        "limit_filter": bool(limit_filter),
        "initial_cash": float(initial_cash),
        "position_pct": float(position_pct),
    }
    try:
        signals = _full_period_signals(
            bars, period=int(row["bb_window"]), k=float(row["bb_k"]),
            rsi_window=int(rsi_window), rsi_entry=float(rsi_entry),
            rsi_exit=float(rsi_exit), strategy=str(strategy),
            adx_window=int(adx_window), fast_ma=int(fast_ma),
            slow_ma=int(slow_ma),
        )
        in_bars = bars.iloc[:split].reset_index(drop=True)
        out_bars = bars.iloc[split:].reset_index(drop=True)
        in_metrics = _segment_metrics(in_bars, signals[:split], spec, engine_kwargs)
        item["in_sample_sharpe"] = in_metrics["sharpe"]
        item["in_sample_trades"] = in_metrics["trades"]
        item["in_sample_win_rate"] = in_metrics.get("win_rate")
        out_metrics = _segment_metrics(out_bars, signals[split:], spec, engine_kwargs)
        item["out_sample_sharpe"] = out_metrics["sharpe"]
        item["out_sample_trades"] = out_metrics["trades"]
        item["out_sample_win_rate"] = out_metrics.get("win_rate")
        if in_metrics["sharpe"] is not None and out_metrics["sharpe"] is not None:
            item["decay"] = round(
                float(out_metrics["sharpe"]) - float(in_metrics["sharpe"]), 6
            )
    except Exception as exc:  # keep the scan usable: record, do not raise
        item["error"] = "%s: %s" % (type(exc).__name__, exc)
    return item

def walk_forward_note() -> str:
    """Canonical caption for the 7:3 stage (safe to show in prompts)."""
    pct = int(round(WALK_FORWARD_IN_RATIO * 100))
    return (
        "对全周期夏普 Top%d（要求夏普可计算且交易次数 ≥ %d 笔）做 %d:%d 时间切分："
        "前 %d%% bars 为样本内，后 %d%% bars 为样本外，样本外沿用同一套全周期信号独立建仓；"
        "样本外−样本内 = 样本外夏普 - 样本内夏普，负数表示样本外更差。"
        "样本外只在内存运行，不写 workbench run、不写数据缓存，也不参与参数挑选。"
        % (
            WALK_FORWARD_TOP, MIN_POWER_TRADES, pct, 100 - pct,
            pct, 100 - pct,
        )
    )


def normalise_walk_note(note: Optional[str]) -> str:
    """Return a current caption even when an old cached scan carries stale wording."""
    text = str(note or "").strip()
    if not text or "样本外衰减" in text or "decay =" in text:
        return walk_forward_note()
    return text

def _walk_forward_stage(
    prepared: Optional[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
    *,
    rsi_window: int,
    rsi_entry: float,
    rsi_exit: float,
    cost_bps: float,
    t_plus_1: bool,
    limit_filter: bool,
    initial_cash: float,
    position_pct: float,
    workers: Optional[int] = None,
    strategy: str = STRATEGY_BOLLINGER,
    adx_window: int = DEFAULT_ADX_WINDOW,
    fast_ma: int = DEFAULT_FAST_MA,
    slow_ma: int = DEFAULT_SLOW_MA,
) -> Dict[str, Any]:
    """Second stage: 7:3 sample-out check for the full-period sharpe Top3."""
    method = "7:3"
    base_note = walk_forward_note()
    if prepared is None:
        return {
            "method": method,
            "items": [],
            "note": "本次使用自定义 runner，未提供 bars，跳过样本外验证；walk-forward 只在 prepared 数据路径运行。",
        }
    top = _top_sharpe_rows(rows)
    if not top:
        return {
            "method": method,
            "items": [],
            "note": (
                "没有同时满足“夏普可计算”和“交易次数 ≥ %d 笔”的格子，未做样本外验证。"
                % MIN_POWER_TRADES
            ),
        }
    kwargs = {
        "rsi_window": int(rsi_window),
        "rsi_entry": float(rsi_entry),
        "rsi_exit": float(rsi_exit),
        "cost_bps": float(cost_bps),
        "t_plus_1": bool(t_plus_1),
        "limit_filter": bool(limit_filter),
        "initial_cash": float(initial_cash),
        "position_pct": float(position_pct),
        "strategy": str(strategy),
        "adx_window": int(adx_window),
        "fast_ma": int(fast_ma),
        "slow_ma": int(slow_ma),
    }
    worker_count = int(workers or 0)
    if worker_count > 1 and len(top) > 1:
        # Only the (at most three) walk-forward cells are parallelised; results
        # are collected in submission order, so the report stays deterministic.
        with ThreadPoolExecutor(max_workers=min(worker_count, len(top))) as pool:
            futures = [
                pool.submit(_walk_forward_cell, prepared, row, **kwargs)
                for row in top
            ]
            items = [future.result() for future in futures]
    else:
        items = [_walk_forward_cell(prepared, row, **kwargs) for row in top]
    failures = [item for item in items if item.get("error")]
    note = base_note
    if failures:
        note += " 其中 %d 组样本外验证失败，已保留 error 字段，其余组不受影响。" % len(failures)
    return {"method": method, "items": items, "note": note}


def run_scan(
    data_ref: str,
    *,
    rsi_window: int = DEFAULT_RSI_WINDOW,
    rsi_entry: float = DEFAULT_RSI_ENTRY,
    rsi_exit: float = DEFAULT_RSI_EXIT,
    cost_bps: float = 10.0,
    t_plus_1: bool = True,
    limit_filter: bool = True,
    initial_cash: float = 1_000_000.0,
    position_pct: float = 1.0,
    periods: Sequence[int] = PERIODS,
    multipliers: Sequence[float] = MULTIPLIERS,
    strategy: str = STRATEGY_BOLLINGER,
    breakout_windows: Optional[Sequence[int]] = None,
    adx_thresholds: Optional[Sequence[float]] = None,
    adx_window: int = DEFAULT_ADX_WINDOW,
    fast_ma: int = DEFAULT_FAST_MA,
    slow_ma: int = DEFAULT_SLOW_MA,
    runner: Optional[Callable[..., Dict[str, Any]]] = None,
    workers: Optional[int] = None,
    prepared: Optional[Dict[str, Any]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Run the 20 x 20 grid against one PIT data_ref, then the 7:3 check.

    The production path loads and verifies the data_ref once, precomputes RSI
    and per-window Bollinger arrays, and passes only a signal vector into each
    engine run.  A custom runner keeps the old sequential contract so tests
    and callers can inject deterministic results.

    V5.2: after the 400 full-period cells, every row carries a
    statistical_power flag (trades >= MIN_POWER_TRADES) and the sharpe Top3 are
    re-run on a 7:3 split; that result lands in scan["walk_forward"].
    workers > 1 only parallelises those three cells - the 400-cell loop and the
    progress callback stay sequential and deterministic.
    """
    strategy = str(strategy or STRATEGY_BOLLINGER)
    if strategy == STRATEGY_MOMENTUM:
        grid = build_momentum_grid(
            breakout_windows if breakout_windows is not None else MOMENTUM_PERIODS,
            adx_thresholds if adx_thresholds is not None else ADX_THRESHOLDS,
        )
    else:
        grid = build_grid(periods, multipliers)
    first_constraints: Dict[str, Any] = {}
    if runner is None:
        prepared = prepared or backtest.qm.quant_prepare_ref(data_ref)
        outputs = _prepared_outputs(
            prepared, grid, data_ref=data_ref,
            rsi_window=int(rsi_window), rsi_entry=float(rsi_entry),
            rsi_exit=float(rsi_exit), cost_bps=float(cost_bps),
            t_plus_1=bool(t_plus_1), limit_filter=bool(limit_filter),
            initial_cash=float(initial_cash), position_pct=float(position_pct),
            progress=progress, strategy=strategy,
            adx_window=int(adx_window), fast_ma=int(fast_ma),
            slow_ma=int(slow_ma),
        )
        first_constraints = dict(outputs[0]["constraints"]) if outputs else {}
    else:
        run = runner

        def _one(index_cell: Tuple[int, Dict[str, float]]) -> Dict[str, Any]:
            idx, cell = index_cell
            if strategy == STRATEGY_MOMENTUM:
                spec = {
                    "type": "momentum_breakout",
                    "breakout_window": int(cell["bb_window"]),
                    "adx_threshold": float(cell["bb_k"]),
                    "adx_window": int(adx_window),
                    "fast_ma": int(fast_ma),
                    "slow_ma": int(slow_ma),
                    "exit_mode": "managed",
                    "atr_stop_mult": 2.0,
                }
            else:
                spec = {
                    "type": "bollinger_rsi",
                    "bb_window": int(cell["bb_window"]),
                    "bb_k": float(cell["bb_k"]),
                    "rsi_window": int(rsi_window),
                    "rsi_entry": float(rsi_entry),
                    "rsi_exit": float(rsi_exit),
                }
            try:
                result = run(
                    data_ref, spec, cost_bps=float(cost_bps),
                    t_plus_1=bool(t_plus_1), limit_filter=bool(limit_filter),
                    initial_cash=float(initial_cash),
                    position_pct=float(position_pct),
                )
            except Exception as exc:
                raise RuntimeError(
                    "参数扫描在 bb_window=%s, bb_k=%s 失败：%s"
                    % (cell["bb_window"], cell["bb_k"], exc)
                ) from exc
            if not result.get("ok"):
                raise RuntimeError(
                    "参数扫描在 bb_window=%s, bb_k=%s 返回 ok=false"
                    % (cell["bb_window"], cell["bb_k"])
                )
            got_ref = str(result.get("data_ref") or "")
            if got_ref and got_ref != data_ref:
                raise RuntimeError(
                    "参数扫描 data_ref 不一致：requested=%s result=%s"
                    % (data_ref, got_ref)
                )
            constraints = result.get("constraints") or {}
            if "t_plus_1" in constraints and bool(constraints["t_plus_1"]) != bool(t_plus_1):
                raise RuntimeError("参数扫描的 T+1 口径与请求不一致")
            if "limit_filter" in constraints and bool(constraints["limit_filter"]) != bool(limit_filter):
                raise RuntimeError("参数扫描的一字板口径与请求不一致")
            m = result.get("metrics") or {}
            return {
                "index": idx,
                "constraints": dict(constraints),
                "row": {
                    "bb_window": int(cell["bb_window"]),
                    "bb_k": float(cell["bb_k"]),
                    "annual_return": _num(m.get("annual_return")),
                    "total_return": _num(m.get("total_return")),
                    "sharpe": _num(m.get("sharpe")),
                    "max_drawdown": _num(m.get("max_drawdown")),
                    "trades": int(m.get("trades") or 0),
                    "round_trips": int(m.get("round_trips") or 0),
                    "win_rate": _num(m.get("win_rate")),
                    "exposure": _num(m.get("exposure")),
                },
            }

        indexed = list(enumerate(grid))
        outputs = [_one(item) for item in indexed]
        first_constraints = dict(outputs[0]["constraints"]) if outputs else {}
    outputs.sort(key=lambda item: int(item["index"]))
    rows = [item["row"] for item in outputs]
    for row in rows:
        row["statistical_power"] = int(row.get("trades") or 0) >= MIN_POWER_TRADES

    walk_forward = _walk_forward_stage(
        prepared if runner is None else None,
        rows,
        rsi_window=int(rsi_window),
        rsi_entry=float(rsi_entry),
        rsi_exit=float(rsi_exit),
        cost_bps=float(cost_bps),
        t_plus_1=bool(t_plus_1),
        limit_filter=bool(limit_filter),
        initial_cash=float(initial_cash),
        position_pct=float(position_pct),
        workers=workers,
        strategy=strategy,
        adx_window=int(adx_window),
        fast_ma=int(fast_ma),
        slow_ma=int(slow_ma),
    )

    scan_id = "%s_%s" % (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        data_ref.rsplit("/", 1)[-1][:12],
    )
    summary = _summary(rows)
    return {
        "ok": True,
        "scan_id": scan_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "protocol": (
            "one verified PIT data_ref; precomputed RSI/Bollinger arrays; "
            "signal close -> next open; T+1/limit/cost/lot unchanged; no fetch, no cache write"
        ),
        "prepared": runner is None,
        "data_ref": data_ref,
        "data_sha": data_ref.rsplit("/", 1)[-1],
        "rsi": {
            "window": int(rsi_window),
            "entry": float(rsi_entry),
            "exit": float(rsi_exit),
        },
        "strategy": strategy,
        "grid": {
            "periods": [int(x) for x in periods],
            "multipliers": [float(x) for x in multipliers],
            "breakout_windows": [int(x) for x in (breakout_windows or ())],
            "adx_thresholds": [float(x) for x in (adx_thresholds or ())],
            "labels": {
                "x": "ADX 阈值" if strategy == STRATEGY_MOMENTUM else "布林带标准差倍数",
                "y": "突破窗口" if strategy == STRATEGY_MOMENTUM else "布林带窗口",
            },
        },        "fixed": {
            "cost_bps_per_side": float(cost_bps),
            "t_plus_1": bool(t_plus_1),
            "limit_filter": bool(limit_filter),
            "initial_cash": float(initial_cash),
            "position_pct": float(position_pct),
            "lot": first_constraints.get("lot"),
            "execution": first_constraints.get("execution"),
        },
        "rows": rows,
        "summary": summary,
        "walk_forward": walk_forward,
    }


SCAN_TIMEOUT_MESSAGE = "扫描超时，仅基于单次回测"
DEFAULT_SCAN_TIMEOUT = 15.0


def run_scan_with_timeout(
    data_ref: str,
    *,
    timeout_seconds: float = DEFAULT_SCAN_TIMEOUT,
    scanner: Optional[Callable[..., Dict[str, Any]]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run the 400-cell sweep with a hard wall-clock ceiling.

    Production runs the sweep in a child process so a timeout can always be
    enforced (the scan itself is CPU-bound).  ``scanner`` is an injection
    point for tests; it runs in a worker thread and is abandoned on timeout.
    The return shape is deliberately small so the caller can keep generating
    the AI prompt even when the sweep times out.
    """
    started = time.monotonic()
    limit = max(0.0, float(timeout_seconds))

    if scanner is not None:
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(scanner, data_ref, **kwargs)
        try:
            scan = future.result(timeout=limit)
            return {
                "ok": True,
                "timed_out": False,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "scan": scan,
            }
        except FutureTimeoutError:
            future.cancel()
            return {
                "ok": False,
                "timed_out": True,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error": SCAN_TIMEOUT_MESSAGE,
            }
        except Exception as exc:  # noqa: BLE001 - caller shows a degraded prompt
            return {
                "ok": False,
                "timed_out": False,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error": "参数扫描失败：%s" % (exc,),
            }
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    payload = {"data_ref": str(data_ref)}
    payload.update(kwargs)
    payload.pop("progress", None)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        sys.executable,
        "-m",
        "workbench.core.param_scan_worker",
        json.dumps(payload, ensure_ascii=True, default=str),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=limit,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "timed_out": True,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "error": SCAN_TIMEOUT_MESSAGE,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "timed_out": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "error": "参数扫描启动失败：%s" % (exc,),
        }
    elapsed = round(time.monotonic() - started, 3)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else "退出码 %s" % completed.returncode
        return {
            "ok": False,
            "timed_out": False,
            "elapsed_seconds": elapsed,
            "error": "参数扫描失败：%s" % tail[:240],
        }
    try:
        scan = json.loads(completed.stdout)
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "timed_out": False,
            "elapsed_seconds": elapsed,
            "error": "参数扫描输出无法解析：%s" % (exc,),
        }
    if not isinstance(scan, dict):
        return {
            "ok": False,
            "timed_out": False,
            "elapsed_seconds": elapsed,
            "error": "参数扫描输出格式异常",
        }
    return {
        "ok": True,
        "timed_out": False,
        "elapsed_seconds": elapsed,
        "scan": scan,
    }


def save_scan(scan: Dict[str, Any], directory: Optional[Path] = None) -> Path:
    """Persist only the compact scan payload, never equity curves.

    Rows stay the metric table; the 7:3 walk-forward block is a short set of
    scalar fields per Top3 cell, so the scan JSON stays small and reproducible.
    """
    target = Path(directory) if directory is not None else SCAN_DIR
    target.mkdir(parents=True, exist_ok=True)
    path = target / (str(scan.get("scan_id") or "scan") + ".json")
    payload = dict(scan)
    payload["path"] = str(path)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def scan_csv(scan: Dict[str, Any]) -> str:
    """CSV text for the 30 metric rows; values stay numeric for reuse."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "bb_window", "bb_k", "annual_return", "total_return", "sharpe",
            "max_drawdown", "trades", "round_trips", "win_rate", "exposure",
        ]
    )
    for row in scan.get("rows") or []:
        writer.writerow(
            [
                row.get("bb_window"), row.get("bb_k"), row.get("annual_return"),
                row.get("total_return"), row.get("sharpe"), row.get("max_drawdown"),
                row.get("trades"), row.get("round_trips"), row.get("win_rate"),
                row.get("exposure"),
            ]
        )
    return buf.getvalue()
