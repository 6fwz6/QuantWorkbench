"""V7.0.0 walk-forward validation engine (pure orchestration layer).

Why this module exists
----------------------
The backtest page used to let a human eyeball a 400-cell heat map and keep the
nicest cell.  That is in-sample curve fitting with a user interface.  This
module turns the same grid into an auditable out-of-sample verdict:

    plan windows -> scan the training slice -> pick on a plateau
                 -> freeze one spec -> run the untouched test slice once

Hard rules (mirrored by tests/test_v700_validation_engine.py)
------------------------------------------------------------
R1  A window returns scalars plus ONE equity curve; grid cells never leak
    fills / curves into the result list.
R2  Bars are loaded once and sliced by date; a window never receives the full
    frame, so no bar after test_end can reach the engine.
R3  MAX_WINDOWS rejects a wide configuration instead of truncating silently.
R4  A failing window is recorded as an error; the remaining windows continue
    and the run reports status=partial.
R5  Every run is content addressed: sha1(symbol|adjust|start|end|as_of|cfg).

The engine itself (scripts/quant_mcp.py, fees, T+1, limit filter) is untouched:
this layer only decides WHICH parameters are frozen and WHICH slice is tested.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from tempfile import TemporaryDirectory
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from workbench.core import backtest, holdout_access, integrity_stats, overfit, param_scan

ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT / "reports" / "validation"

SCHEMA_VERSION = "v8.3.0"

MODE_ROLLING = "rolling"
MODE_ANCHORED = "anchored"
MODES: Tuple[str, ...] = (MODE_ROLLING, MODE_ANCHORED)

GRID_COARSE = "coarse"
GRID_FULL = "full"
GRIDS: Tuple[str, ...] = (GRID_COARSE, GRID_FULL)

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_INSUFFICIENT = "insufficient"

MAX_WINDOWS = 60
MIN_HOLDOUT_BARS = 20
DEFAULT_ATR_STOP_MULT = 2.0

# V7.2.0: overfitting statistics are opt-in because they re-run the grid on the
# test slice (one extra pass per window).  The matrix is capped so a wide run
# cannot blow the memory budget.
OVERFIT_MAX_CELLS = 40
OVERFIT_MAX_WINDOWS = 40

# 4 x 6 = 24 cells per strategy: the default WFA round stays inside the 120 s
# wall-clock budget.  The full 400-cell grid is opt-in only.
COARSE_PERIODS: Tuple[int, ...] = (10, 15, 20, 25)
COARSE_MULTIPLIERS: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
COARSE_BREAKOUT: Tuple[int, ...] = (10, 15, 20, 25)
COARSE_ADX: Tuple[float, ...] = (20.0, 22.5, 25.0, 27.5, 30.0, 32.5)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _date_str(value: Any) -> str:
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)[:10]


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


@dataclass(frozen=True)
class Window:
    """One train/test pair; all boundaries are inclusive ISO dates."""

    index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_bars: int
    test_bars: int

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WfaConfig:
    """Everything that changes a WFA result; hashed into the report name."""

    symbol: str = ""
    mode: str = MODE_ROLLING
    train_days: int = 504
    test_days: int = 63
    step_days: int = 63
    # V7.5.0: purge/embargo gap between train and test. 0 keeps the legacy
    # contiguous split; >0 skips trading days so indicators and forward
    # labels cannot straddle the boundary.
    gap_days: int = 0
    holdout_days: int = 126
    grid: str = GRID_COARSE
    strategy: str = param_scan.STRATEGY_BOLLINGER
    cost_bps: float = 10.0
    t_plus_1: bool = True
    limit_filter: bool = True
    initial_cash: float = 1_000_000.0
    position_pct: float = 1.0
    rsi_window: int = param_scan.DEFAULT_RSI_WINDOW
    rsi_entry: float = param_scan.DEFAULT_RSI_ENTRY
    rsi_exit: float = param_scan.DEFAULT_RSI_EXIT
    adx_window: int = param_scan.DEFAULT_ADX_WINDOW
    fast_ma: int = param_scan.DEFAULT_FAST_MA
    slow_ma: int = param_scan.DEFAULT_SLOW_MA
    workers: int = 1
    wall_clock_budget_s: float = 120.0
    as_of: Optional[str] = None
    overfit_diagnostics: bool = False
    overfit_cells: int = 24
    cost_sensitivity: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_config(cfg: WfaConfig) -> None:
    if cfg.mode not in MODES:
        raise ValueError("mode must be one of %r, got %r" % (MODES, cfg.mode))
    if cfg.grid not in GRIDS:
        raise ValueError("grid must be one of %r, got %r" % (GRIDS, cfg.grid))
    if int(cfg.train_days) < 20:
        raise ValueError("train_days must be >= 20, got %r" % (cfg.train_days,))
    if int(cfg.test_days) < 1:
        raise ValueError("test_days must be >= 1, got %r" % (cfg.test_days,))
    if int(cfg.step_days) < int(cfg.test_days):
        raise ValueError(
            "step_days (%r) must be >= test_days (%r): the test windows may not overlap"
            % (cfg.step_days, cfg.test_days)
        )
    if int(cfg.holdout_days) < 0:
        raise ValueError("holdout_days must be >= 0, got %r" % (cfg.holdout_days,))
    if int(cfg.gap_days) < 0:
        raise ValueError("gap_days must be >= 0, got %r" % (cfg.gap_days,))
    if int(cfg.workers) < 1:
        raise ValueError("workers must be >= 1, got %r" % (cfg.workers,))
    if int(cfg.overfit_cells) < 2 or int(cfg.overfit_cells) > 400:
        raise ValueError("overfit_cells must be within [2, 400], got %r" % (cfg.overfit_cells,))
    if cfg.cost_sensitivity and (float(cfg.cost_bps) < 0.0 or not math.isfinite(2.0 * float(cfg.cost_bps))):
        raise ValueError("多档成本要求基准成本为有限非负数")


def plan_windows(
    dates: Sequence[Any],
    cfg: WfaConfig,
) -> Tuple[List[Window], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Pure planner: no data access, no engine calls.

    Returns (windows, holdout, diagnostics).  A configuration that cannot
    produce one full window returns an empty list and status=insufficient - it
    never raises for lack of data, only for an invalid configuration.
    """
    _validate_config(cfg)
    labels = [date.fromisoformat(_date_str(x)).isoformat() for x in dates]
    if any(right <= left for left, right in zip(labels, labels[1:])):
        raise ValueError("daily bars dates must be strictly increasing (no duplicate dates)")
    total = len(labels)
    diagnostics: Dict[str, Any] = {
        "total_bars": total,
        "mode": cfg.mode,
        "train_days": int(cfg.train_days),
        "test_days": int(cfg.test_days),
        "step_days": int(cfg.step_days),
        "gap_days": int(cfg.gap_days),
        "holdout_days": int(cfg.holdout_days),
        "windows": 0,
        "dropped": 0,
        "holdout": None,
        "status": STATUS_INSUFFICIENT,
        "reason": "",
    }
    if total == 0:
        diagnostics["reason"] = "没有可用日线"
        return [], None, diagnostics

    holdout_bars = min(int(cfg.holdout_days), total)
    usable = total - holdout_bars
    holdout: Optional[Dict[str, Any]] = None
    if holdout_bars > 0:
        holdout = {
            "start": labels[usable],
            "end": labels[total - 1],
            "bars": int(holdout_bars),
        }
        diagnostics["holdout"] = dict(holdout)

    train_len = int(cfg.train_days)
    test_len = int(cfg.test_days)
    step = int(cfg.step_days)
    gap = int(cfg.gap_days)
    span = train_len + gap + test_len
    if total < span:
        diagnostics["reason"] = (
            "日线不足：需要至少 %d 根（训练 %d + 隔离 %d + 测试 %d），实际 %d 根"
            % (span, train_len, gap, test_len, total)
        )
        return [], holdout, diagnostics

    n_windows = 1 + (total - span) // step
    if n_windows > MAX_WINDOWS:
        raise ValueError(
            "窗口数 %d 超过上限 %d，请增大 step_days 或缩小 train/test 窗口"
            % (n_windows, MAX_WINDOWS)
        )

    windows: List[Window] = []
    dropped = 0
    for k in range(n_windows):
        if cfg.mode == MODE_ANCHORED:
            train_start = 0
            train_end = train_len + k * step - 1
        else:
            train_start = k * step
            train_end = train_start + train_len - 1
        test_start = train_end + 1 + gap
        test_end = test_start + test_len - 1
        # I1/I2: train and test never overlap, test windows never overlap.
        if train_end >= test_start or test_end < test_start:
            dropped += 1
            continue
        # I4: an out-of-range window or one that bites into the hold-out is
        # dropped whole - never trimmed, trimming would change its length.
        if test_end >= usable or train_end >= usable:
            dropped += 1
            continue
        windows.append(
            Window(
                index=len(windows),
                train_start=labels[train_start],
                train_end=labels[train_end],
                test_start=labels[test_start],
                test_end=labels[test_end],
                train_bars=int(train_end - train_start + 1),
                test_bars=int(test_end - test_start + 1),
            )
        )

    diagnostics["windows"] = len(windows)
    diagnostics["dropped"] = int(dropped)
    if not windows:
        diagnostics["reason"] = "没有完整的训练/测试窗口（Hold-Out 或数据长度吃掉全部区间）"
        return [], holdout, diagnostics
    diagnostics["status"] = STATUS_OK
    return windows, holdout, diagnostics


def slice_by_date(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Inclusive date slice with an explicit copy (no shared index retention)."""
    if bars is None or len(bars) == 0:
        raise ValueError("empty bars frame")
    dates = pd.to_datetime(bars["date"])
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    window = bars.loc[mask].reset_index(drop=True).copy()
    if len(window) == 0:
        raise ValueError("no bar inside %s..%s" % (start, end))
    return window


def grid_values(strategy: str, grid: str) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    """Return the (x, y) axis values for one strategy/grid combination."""
    coarse = str(grid) != GRID_FULL
    if str(strategy) == param_scan.STRATEGY_MOMENTUM:
        x = COARSE_BREAKOUT if coarse else tuple(param_scan.MOMENTUM_PERIODS)
        y = COARSE_ADX if coarse else tuple(float(v) for v in param_scan.ADX_THRESHOLDS)
    else:
        x = COARSE_PERIODS if coarse else tuple(param_scan.PERIODS)
        y = COARSE_MULTIPLIERS if coarse else tuple(float(v) for v in param_scan.MULTIPLIERS)
    return tuple(int(v) for v in x), tuple(float(v) for v in y)


def _default_params(strategy: str) -> Dict[str, float]:
    if str(strategy) == param_scan.STRATEGY_MOMENTUM:
        return {"bb_window": int(param_scan.DEFAULT_BREAKOUT_WINDOW),
                "bb_k": float(param_scan.DEFAULT_ADX_THRESHOLD)}
    return {"bb_window": 20, "bb_k": 2.0}


def select_params(
    rows: Sequence[Dict[str, Any]],
    *,
    strategy: str = param_scan.STRATEGY_BOLLINGER,
    min_trades: Optional[int] = None,
) -> Dict[str, Any]:
    """Pick the plateau centre, not the tallest spike.

    Candidates are the sharpe top decile (at least three cells) whose neighbour
    mean is measured over the 3 x 3 neighbourhood in param space.  The cell with
    the best blended score (0.5 * centre + 0.5 * neighbour mean) wins, because a
    cell surrounded by good cells survives slightly different data.
    """
    floor = param_scan.MIN_POWER_TRADES if min_trades is None else int(min_trades)
    values_x, values_y = None, None
    sharpes: Dict[Tuple[int, float], float] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        value = _num(row.get("sharpe"))
        trades = int(row.get("trades") or 0)
        if value is None or trades < floor:
            continue
        key = (int(row.get("bb_window") or 0), round(float(row.get("bb_k") or 0.0), 6))
        sharpes[key] = max(value, sharpes.get(key, value))
    if not sharpes:
        return {
            "params": _default_params(strategy),
            "reason": "fallback",
            "params_defaulted": True,
            "is_sharpe": None,
            "neighbors": 0,
            "plateau_score": None,
            "neighbor_mean": None,
        }
    values_x = tuple(sorted({key[0] for key in sharpes}))
    values_y = tuple(sorted({key[1] for key in sharpes}))
    index_x = {value: i for i, value in enumerate(values_x)}
    index_y = {value: i for i, value in enumerate(values_y)}
    ranked = sorted(sharpes.items(), key=lambda kv: (-kv[1], kv[0]))
    top_n = max(3, int(math.ceil(len(sharpes) * 0.1)))
    best: Optional[Dict[str, Any]] = None
    for (window, threshold), centre in ranked[:top_n]:
        i, j = index_x[window], index_y[threshold]
        neighbours = []
        for a in (i - 1, i, i + 1):
            for b in (j - 1, j, j + 1):
                if (a, b) == (i, j):
                    continue
                if a < 0 or b < 0 or a >= len(values_x) or b >= len(values_y):
                    continue
                neighbour = sharpes.get((values_x[a], values_y[b]))
                if neighbour is not None:
                    neighbours.append(float(neighbour))
        neighbour_mean = float(np.mean(neighbours)) if neighbours else float(centre)
        score = 0.5 * float(centre) + 0.5 * neighbour_mean
        if best is None or score > best["plateau_score"]:
            best = {
                "params": {"bb_window": int(window), "bb_k": float(threshold)},
                "is_sharpe": float(centre),
                "neighbors": len(neighbours),
                "neighbor_mean": round(neighbour_mean, 6),
                "plateau_score": round(score, 6),
            }
    assert best is not None
    plateau = best["neighbors"] > 0 and best["neighbor_mean"] >= 0.9 * best["is_sharpe"]
    best["reason"] = "plateau" if plateau else "peak"
    best["params_defaulted"] = False
    return best


def build_spec(
    strategy: str,
    params: Dict[str, Any],
    *,
    cfg: Optional[WfaConfig] = None,
    adx_window: int = param_scan.DEFAULT_ADX_WINDOW,
    fast_ma: int = param_scan.DEFAULT_FAST_MA,
    slow_ma: int = param_scan.DEFAULT_SLOW_MA,
    rsi_window: int = param_scan.DEFAULT_RSI_WINDOW,
    rsi_entry: float = param_scan.DEFAULT_RSI_ENTRY,
    rsi_exit: float = param_scan.DEFAULT_RSI_EXIT,
    atr_stop_mult: float = DEFAULT_ATR_STOP_MULT,
) -> Dict[str, Any]:
    """Translate one selected cell into the engine strategy spec."""
    window = int(params.get("bb_window") or 20)
    value = float(params.get("bb_k") or 0.0)
    if cfg is not None:
        adx_window = int(cfg.adx_window)
        fast_ma = int(cfg.fast_ma)
        slow_ma = int(cfg.slow_ma)
        rsi_window = int(cfg.rsi_window)
        rsi_entry = float(cfg.rsi_entry)
        rsi_exit = float(cfg.rsi_exit)
    if str(strategy) == param_scan.STRATEGY_MOMENTUM:
        return {
            "type": "momentum_breakout",
            "breakout_window": window,
            "adx_window": int(adx_window),
            "adx_threshold": value,
            "fast_ma": int(fast_ma),
            "slow_ma": int(slow_ma),
            "exit_mode": "managed",
            "atr_stop_mult": float(atr_stop_mult),
        }
    return {
        "type": "bollinger_rsi",
        "bb_window": window,
        "bb_k": value,
        "rsi_window": int(rsi_window),
        "rsi_entry": float(rsi_entry),
        "rsi_exit": float(rsi_exit),
    }


def _equity_points(points: Sequence[Dict[str, Any]]) -> List[Tuple[str, float]]:
    """Reject ambiguous or invalid observations rather than bridging over them."""
    curve: List[Tuple[str, float]] = []
    for point in points:
        value = _num(point.get("equity"))
        day = date.fromisoformat(_date_str(point.get("date"))).isoformat()
        if curve and day <= curve[-1][0]:
            raise ValueError("equity dates must be strictly increasing (no duplicate dates)")
        if value is None or value < 0.0:
            raise ValueError("equity must be finite and non-negative")
        curve.append((day, value))
    if curve and curve[0][1] <= 0.0:
        raise ValueError("initial equity must be positive")
    return curve


def stitch_equity(
    results: Sequence[Dict[str, Any]], *, trading_dates: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compound real curves; only the display projection is downsampled."""
    ordered = sorted(results or [], key=lambda r: str(r.get("test_start") or ""))
    equity: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    segments: List[Dict[str, str]] = []
    intervals: List[Dict[str, Any]] = []
    return_blocks: List[List[float]] = []
    level = 1.0
    previous_end: Optional[str] = None
    positions = {day: i for i, day in enumerate(trading_dates or [])}
    for index, result in enumerate(ordered):
        curve = _equity_points(result.get("equity") or [])
        if not curve:
            continue
        first_date, base = curve[0]
        last_date = curve[-1][0]
        if previous_end is not None and first_date <= previous_end:
            raise ValueError("OOS equity dates overlap (no duplicate dates)")
        window = result.get("index", index)
        block: List[float] = []
        previous = None
        for day, value in curve:
            point = {"date": day, "equity": value / base * level}
            if previous_end is not None and (previous is None or positions):
                gap_days = (date.fromisoformat(day) - date.fromisoformat(previous_end)).days
                if previous_end in positions and day in positions:
                    has_gap = positions[day] - positions[previous_end] > 1
                else:
                    has_gap = np.busday_count(previous_end, day) > 1
                if has_gap:
                    point["gap"] = True  # mark the actual endpoint, don't insert flat NAV
                    gaps.append({"from": previous_end, "to": day, "days": gap_days})
            equity.append(point)
            if previous is not None and previous > 0.0:
                block.append(value / previous - 1.0)
                intervals.append({"from": previous_end, "to": day, "window": window})
            previous, previous_end = value, day
        level = float(equity[-1]["equity"])
        return_blocks.append(block)
        segments.append({"start": first_date, "end": last_date})
    metrics = metrics_from_equity(equity, returns=[r for block in return_blocks for r in block])
    # Keep original full resolution local to calculation; expose dates for benchmark alignment.
    points_out = _downsample(equity)
    return {"equity": points_out, "gaps": gaps, "points": len(points_out),
            "full_points": len(equity), "segments": segments, "return_intervals": intervals,
            "metrics": metrics, "return_observations": len(intervals)}


def _downsample(points: List[Dict[str, Any]], limit: int = 2000) -> List[Dict[str, Any]]:
    if len(points) <= limit:
        return points
    step = int(math.ceil(len(points) / float(limit)))
    return [point for i, point in enumerate(points)
            if i % step == 0 or i == len(points) - 1 or point.get("gap")]


def metrics_from_equity(
    points: Sequence[Dict[str, Any]], *, returns: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    values = [float(p["equity"]) for p in points]
    if len(values) < 2 or values[0] <= 0.0:
        return {"oos_sharpe": None, "oos_max_dd": None, "oos_total_return": None}
    array = np.asarray(values, dtype=float)
    if returns is None:
        returns = np.diff(array) / np.where(array[:-1] > 0.0, array[:-1], np.nan)
    samples = np.asarray(returns, dtype=float)
    samples = samples[np.isfinite(samples)]
    sharpe: Optional[float] = None
    if len(samples) >= 2 and float(np.std(samples, ddof=1)) > 0.0:
        sharpe = float(np.mean(samples) / np.std(samples, ddof=1) * math.sqrt(252.0))
    peak = np.maximum.accumulate(array)
    return {
        "oos_sharpe": None if sharpe is None else round(sharpe, 4),
        "oos_max_dd": round(float(np.min(array / peak - 1.0)), 6),
        "oos_total_return": round(float(array[-1] / array[0] - 1.0), 6),
    }


def decay_metrics(is_sharpes: Sequence[Any], oos_sharpe: Any) -> Dict[str, Any]:
    values = [v for v in (_num(x) for x in (is_sharpes or [])) if v is not None]
    oos = _num(oos_sharpe)
    out: Dict[str, Any] = {"is_sharpe_mean": None, "decay": None, "decay_ratio": None}
    if not values:
        return out
    mean_is = float(np.mean(values))
    out["is_sharpe_mean"] = round(mean_is, 4)
    if oos is None:
        return out
    out["decay"] = round((mean_is - oos) / max(abs(mean_is), 0.5), 4)
    if mean_is > 0.0:
        out["decay_ratio"] = round(oos / mean_is, 4)
    return out


def _median_params(picks: Sequence[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    windows = [float(p["params"]["bb_window"]) for p in picks if isinstance(p.get("params"), dict)]
    thresholds = [float(p["params"]["bb_k"]) for p in picks if isinstance(p.get("params"), dict)]
    if not windows or not thresholds:
        return None
    return {"bb_window": float(np.median(windows)), "bb_k": float(np.median(thresholds))}


def _snap_params(params: Dict[str, float], strategy: str, grid: str) -> Dict[str, float]:
    values_x, values_y = grid_values(strategy, grid)
    window = min(values_x, key=lambda v: abs(float(v) - float(params["bb_window"])))
    threshold = min(values_y, key=lambda v: abs(float(v) - float(params["bb_k"])))
    return {"bb_window": int(window), "bb_k": float(threshold)}


def _load_bars(data_ref: str) -> pd.DataFrame:
    prepared = backtest.prepare_ref(data_ref)
    bars = prepared.get("bars")
    if bars is None or len(bars) == 0:
        raise RuntimeError("data_ref %s carries no bars" % data_ref)
    return bars


def _scan_window(win: Window, train_bars: pd.DataFrame, cfg: WfaConfig, data_ref: str) -> Dict[str, Any]:
    values_x, values_y = grid_values(cfg.strategy, cfg.grid)
    kwargs: Dict[str, Any] = dict(
        strategy=cfg.strategy,
        rsi_window=int(cfg.rsi_window),
        rsi_entry=float(cfg.rsi_entry),
        rsi_exit=float(cfg.rsi_exit),
        cost_bps=float(cfg.cost_bps),
        t_plus_1=bool(cfg.t_plus_1),
        limit_filter=bool(cfg.limit_filter),
        initial_cash=float(cfg.initial_cash),
        position_pct=float(cfg.position_pct),
        adx_window=int(cfg.adx_window),
        fast_ma=int(cfg.fast_ma),
        slow_ma=int(cfg.slow_ma),
    )
    if str(cfg.strategy) == param_scan.STRATEGY_MOMENTUM:
        kwargs["breakout_windows"] = values_x
        kwargs["adx_thresholds"] = values_y
    else:
        kwargs["periods"] = values_x
        kwargs["multipliers"] = values_y
    return param_scan.run_scan(data_ref, prepared={"bars": train_bars}, **kwargs)


def _backtest_window(
    win: Window,
    test_bars: pd.DataFrame,
    spec: Dict[str, Any],
    cfg: WfaConfig,
    data_ref: str,
) -> Dict[str, Any]:
    # Use the already checksum-verified and volume-normalized snapshot slice.
    # Reopening the source CSV here would let a cache revision change the sample.
    engine = backtest.qm.BacktestEngine(
        test_bars,
        cost_bps=float(cfg.cost_bps),
        t_plus_1=bool(cfg.t_plus_1),
        limit_filter=bool(cfg.limit_filter),
        initial_cash=float(cfg.initial_cash),
        position_pct=float(cfg.position_pct),
    )
    return engine.run(spec)


def _validated_window_points(
    report: Dict[str, Any], expected_dates: Sequence[str],
) -> List[Tuple[str, float]]:
    if report.get("ok") is False:
        raise ValueError("OOS engine reported failure")
    points = _equity_points(report.get("equity_curve") or [])
    if not points or [day for day, _ in points] != list(expected_dates):
        raise ValueError("净值日期必须与冻结测试窗完全一致 (OOS equity dates mismatch)")
    return points


def _window_result(
    win: Window, pick: Dict[str, Any], report: Dict[str, Any], *, expected_dates: Sequence[str],
) -> Dict[str, Any]:
    metrics = report.get("metrics") or {}
    points = _validated_window_points(report, expected_dates)
    curve = [{"date": day, "equity": value} for day, value in points]
    result = {
        "index": int(win.index),
        "train_start": win.train_start,
        "train_end": win.train_end,
        "test_start": win.test_start,
        "test_end": win.test_end,
        "params": dict(pick.get("params") or {}),
        "pick_reason": pick.get("reason"),
        "params_defaulted": bool(pick.get("params_defaulted")),
        "is": {"sharpe": _num(pick.get("is_sharpe"))},
        "oos": {
            "sharpe": _num(metrics.get("sharpe")),
            "total_return": _num(metrics.get("total_return")),
            "max_drawdown": _num(metrics.get("max_drawdown")),
            "win_rate": _num(metrics.get("win_rate")),
        },
        "trades": int(metrics.get("trades") or 0),
        "status": "ok",
        "equity": curve,
    }
    if report.get("ok") is True and all(k in report for k in backtest.research_archive.ENGINE_KEYS):
        result["engine_result_sha256"] = backtest.research_archive.engine_result_sha256(report)
    return result


def report_hash(symbol: str, cfg: WfaConfig, data_ref: Optional[str] = None) -> str:
    adjust = start = end = ""
    if data_ref:
        try:
            _symbol, adjust, start, end, _sha = backtest.qm._parse_ref(data_ref)
        except Exception:  # noqa: BLE001 - a malformed ref still hashes
            adjust, start, end = "", "", ""
    config = cfg.as_dict()
    if not cfg.cost_sensitivity:
        config.pop("cost_sensitivity")  # an opt-out is not a separate configuration
    material = "|".join([
        SCHEMA_VERSION, str(symbol), str(adjust), str(start), str(end), str(data_ref or ""),
        str(cfg.as_of or ""),
        json.dumps(config, sort_keys=True, ensure_ascii=False),
    ])
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]


def save_report(payload: Dict[str, Any], directory: Optional[Path] = None) -> Path:
    target_dir = Path(directory) if directory is not None else VALIDATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = str(payload.get("report_hash") or "")[:12]
    path = target_dir / ("%s.json" % digest)
    blob = json.dumps(payload, ensure_ascii=False, indent=1, default=str)
    with TemporaryDirectory(prefix=".wfa-", dir=target_dir) as staging:
        staged = Path(staging) / path.name
        with staged.open("w", encoding="utf-8") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    return path


def load_report(digest: str, directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    target_dir = Path(directory) if directory is not None else VALIDATION_DIR
    path = target_dir / ("%s.json" % str(digest)[:12])
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a corrupt cache is simply a miss
        return None


def summarise(payload: Dict[str, Any]) -> Dict[str, Any]:
    metrics = payload.get("metrics") or {}
    return {
        "status": payload.get("status"),
        "oos_sharpe": metrics.get("oos_sharpe"),
        "oos_max_dd": metrics.get("oos_max_dd"),
        "oos_total_return": metrics.get("oos_total_return"),
        "decay": metrics.get("decay"),
        "coverage": metrics.get("coverage"),
        "windows": metrics.get("windows"),
        "trades": metrics.get("trades"),
        "holdout_status": (payload.get("holdout") or {}).get("status"),
        "report_hash": payload.get("report_hash"),
        "report_path": payload.get("report_path"),
    }


def _cost_sensitivity(
    planned: Sequence[Window],
    baseline: Sequence[Dict[str, Any]],
    bars: pd.DataFrame,
    cfg: WfaConfig,
    run_one: Callable[..., Dict[str, Any]],
    data_ref: str,
    deadline: float,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Replay the same completed OOS windows; never scan or touch Hold-Out."""
    baseline_cost = float(cfg.cost_bps)
    scenarios: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {
        "status": STATUS_OK,
        "planned_windows": len(planned),
        "baseline_windows": len(baseline),
        "scenarios": scenarios,
    }

    def summary(windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            **stitch_equity(windows)["metrics"],
            "trades": sum(int(w["trades"]) for w in windows),
        }

    base_metrics = summary(baseline)
    scenarios.append({"multiplier": 1.0, "cost_bps": baseline_cost,
                      "windows": len(baseline), "metrics": base_metrics,
                      "status": STATUS_OK if baseline else STATUS_INSUFFICIENT})
    if not baseline or base_metrics["oos_total_return"] is None:
        result.update(status=STATUS_INSUFFICIENT, reason="基准成本没有足够的样本外净值点，未重放。")
        return result
    if baseline_cost == 0.0:
        result.update(status="not_applicable", reason="基准成本为 0 bps，两档倍数仍为 0，未重复运行。")
        return result

    by_index = {w.index: w for w in planned}
    for multiplier in (1.5, 2.0):
        stress_cfg = replace(cfg, cost_bps=baseline_cost * multiplier)
        completed: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        for base in baseline:
            if cancel_check is not None:
                cancel_check()
            win = by_index[base["index"]]
            if time.time() >= deadline:
                errors.append({"window": win.index, "error": "墙钟预算耗尽，后续窗口未重放"})
                break
            try:
                test_bars = slice_by_date(bars, win.test_start, win.test_end)
                spec = build_spec(cfg.strategy, base["params"], cfg=cfg)
                report = run_one(win, test_bars, spec, stress_cfg, data_ref)
                replay = _window_result(win, {"params": base["params"]}, report,
                                        expected_dates=[_date_str(day) for day in test_bars["date"]])
                dates = [p["date"] for p in replay["equity"]]
                if (not dates or replay["equity"][0]["equity"] <= 0.0
                        or base["equity"][0]["equity"] <= 0.0
                        or dates != [p["date"] for p in base["equity"]]):
                    raise ValueError("净值日期或起始净值与基准窗口不可比")
                completed.append(replay)
            except Exception as exc:  # noqa: BLE001 - stress failures do not affect the base verdict
                errors.append({"window": win.index, "error": "%s: %s" % (type(exc).__name__, exc)})
        comparable = len(completed) == len(baseline)
        # Never quote a return or a delta computed over fewer windows than the base.
        metrics = summary(completed) if comparable else {}
        stressed_return = metrics.get("oos_total_return")
        scenarios.append({"multiplier": multiplier, "cost_bps": stress_cfg.cost_bps,
                          "windows": len(completed), "metrics": metrics,
                          "return_delta": (round(stressed_return - base_metrics["oos_total_return"], 6)
                                           if stressed_return is not None else None),
                          "status": STATUS_OK if comparable else STATUS_PARTIAL, "errors": errors})
        if not comparable:
            result["status"] = STATUS_PARTIAL
    return result


def _holdout_reuse(symbol: str, intervals: Sequence[Dict[str, Any]], *, checked: bool) -> Dict[str, Any]:
    if not checked:
        return {"status": "not_checked", "independent": None, "conflicts": []}
    try:
        conflicts = holdout_access.research_conflicts(VALIDATION_DIR, symbol=symbol, intervals=intervals)
    except Exception as exc:  # noqa: BLE001 - absence of a receipt is not evidence of independence
        return {"status": "unknown", "independent": None, "conflicts": [],
                "reason": "无法核对留出访问记录，不能确认训练/测试未复用旧留出。",
                "error": "%s: %s" % (type(exc).__name__, exc)}
    return _reuse_verdict(conflicts)


def _reuse_verdict(conflicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if conflicts:
        return {"status": "exposed", "independent": False, "conflicts": list(conflicts),
                "reason": "训练或测试窗覆盖已访问/预留的留出日期；该结果仅供开发诊断，不是独立验证。"}
    return {"status": "clear", "independent": None, "conflicts": [],
            "reason": "本地留出登记未发现训练或测试窗重叠；未登记旧历史和外部访问无法核实。"}


def run_wfa(
    symbol: str,
    cfg: WfaConfig,
    *,
    data_ref: Optional[str] = None,
    bars: Optional[pd.DataFrame] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    scan_runner: Optional[Callable[[Window, pd.DataFrame, WfaConfig, str], Dict[str, Any]]] = None,
    backtest_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    persist: bool = False,
    evaluate_holdout: bool = False,
    diagnostic_holdout_replay: bool = False,
    record_development: bool = False,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run one walk-forward pass and return the auditable payload.

    scan_runner / backtest_runner exist for tests and for the market-wide batch
    (frozen params). Production uses param_scan.run_scan and the same
    BacktestEngine on the prepared snapshot. A caller supplying bars must pass
    the already verified, normalized snapshot for data_ref (or test fixtures).
    Hold-out needs explicit opt-in and a persistent ledger except for diagnostic
    replay with both runners injected and in-memory fixture bars. Background
    development may register exposure before calculating and defer report writes.
    Cancellation does not remove an exposure record already committed.
    """
    if cancel_check is not None:
        if evaluate_holdout:
            raise ValueError("a one-shot holdout cannot run with a cancellation callback")
        cancel_check()
    record_exposure = persist or record_development
    diagnostic = bool(diagnostic_holdout_replay and not persist and data_ref is None
                      and bars is not None and scan_runner is not None and backtest_runner is not None)
    started = time.time()
    research_symbol = str(symbol or cfg.symbol)
    if record_exposure and data_ref:
        ref_symbol, *_ = backtest.qm._parse_ref(data_ref)
        ref_key = holdout_access.symbol_key(ref_symbol)
        if not ref_key or (research_symbol and holdout_access.symbol_key(research_symbol) != ref_key):
            raise ValueError("WFA symbol does not match data_ref symbol")
        research_symbol = ref_symbol
    if bars is None:
        if not data_ref:
            raise ValueError("run_wfa needs data_ref or bars")
        bars = _load_bars(data_ref)
    bars_all = bars.reset_index(drop=True)
    if cfg.as_of:
        cutoff = pd.Timestamp(cfg.as_of)
        bars_all = bars_all[pd.to_datetime(bars_all["date"]) <= cutoff].reset_index(drop=True)
    trading_dates = [_date_str(day) for day in bars_all["date"]]
    windows, holdout, diagnostics = plan_windows(trading_dates, cfg)
    digest = report_hash(str(symbol or cfg.symbol), cfg, data_ref)
    research_intervals = [
        {"window": win.index, "role": role, "start": start, "end": end}
        for win in windows
        for role, start, end in (("train", win.train_start, win.train_end),
                                 ("test", win.test_start, win.test_end))
    ]
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "symbol": str(symbol or cfg.symbol),
        "config": cfg.as_dict(),
        "diagnostics": diagnostics,
        "status": STATUS_OK,
        "windows": [],
        "errors": [],
        "stitched": stitch_equity([]),
        "metrics": {},
        "holdout": {"status": "not_configured"},
    }
    if not windows:
        payload["status"] = STATUS_INSUFFICIENT
        if holdout:
            payload["holdout"] = {**holdout, "status": STATUS_INSUFFICIENT,
                                  "reason": "没有可用测试窗，未评测留出集。"}
        return _finalise(payload, symbol, cfg, data_ref, persist)

    if cancel_check is not None:
        cancel_check()
    if record_exposure:
        try:
            receipt = holdout_access.record_research(
                VALIDATION_DIR, symbol=research_symbol, report_hash=digest, intervals=research_intervals)
        except Exception as exc:  # noqa: BLE001 - inputs cannot be shown without recording exposure
            error = "%s: %s" % (type(exc).__name__, exc)
            reason = "无法登记开发数据范围；未运行训练、测试或留出评测。"
            payload["status"] = STATUS_INSUFFICIENT
            payload["errors"].append({"window": None, "error": reason + " " + error})
            payload["holdout"] = {**(holdout or {}), "status": "locked", "reason": reason}
            payload["holdout_reuse"] = {"status": "unknown", "independent": None,
                                        "conflicts": [], "reason": reason, "error": error}
            return _finalise(payload, symbol, cfg, data_ref, persist)
        payload["development_access"] = {k: v for k, v in receipt.items() if k != "conflicts"}
        payload["holdout_reuse"] = _reuse_verdict(receipt["conflicts"])

    scan = scan_runner or _scan_window
    run_one = backtest_runner or _backtest_window
    deadline = started + max(1.0, float(cfg.wall_clock_budget_s))
    for win in windows:
        if cancel_check is not None:
            cancel_check()
        if time.time() > deadline:
            payload["errors"].append({"window": win.index, "error": "墙钟预算耗尽，后续窗口未运行"})
            payload["status"] = STATUS_PARTIAL
            break
        try:
            train_bars = slice_by_date(bars_all, win.train_start, win.train_end)
            test_bars = slice_by_date(bars_all, win.test_start, win.test_end)
            scanned = scan(win, train_bars, cfg, data_ref or "")
            pick = select_params(scanned.get("rows") or [], strategy=cfg.strategy)
            spec = build_spec(cfg.strategy, pick["params"], cfg=cfg)
            report = run_one(win, test_bars, spec, cfg, data_ref or "")
            payload["windows"].append(_window_result(
                win, pick, report, expected_dates=[_date_str(day) for day in test_bars["date"]],
            ))
        except Exception as exc:  # noqa: BLE001 - one window must not kill the run
            payload["errors"].append(
                {"window": win.index, "error": "%s: %s" % (type(exc).__name__, exc)}
            )
            payload["windows"].append({
                "index": int(win.index),
                "train_start": win.train_start,
                "train_end": win.train_end,
                "test_start": win.test_start,
                "test_end": win.test_end,
                "status": "error",
                "error": "%s: %s" % (type(exc).__name__, exc),
            })
        if progress is not None:
            try:
                progress(win.index + 1, len(windows))
            except Exception:  # noqa: BLE001 - a UI callback must not break the run
                pass

    ok_windows = [w for w in payload["windows"] if w.get("status") == "ok"]
    stitched = stitch_equity(ok_windows, trading_dates=trading_dates)
    metrics = dict(stitched["metrics"])
    metrics["windows"] = len(ok_windows)
    metrics["trades"] = int(sum(int(w.get("trades") or 0) for w in ok_windows))
    metrics["coverage"] = round(
        (sum(1 for w in ok_windows if int(w.get("trades") or 0) > 0) / float(len(windows)))
        if windows else 0.0,
        4,
    )
    metrics.update(decay_metrics([(w.get("is") or {}).get("sharpe") for w in ok_windows],
                                 metrics.get("oos_sharpe")))
    payload["stitched"] = stitched
    payload["metrics"] = metrics
    if payload["errors"]:
        payload["status"] = STATUS_PARTIAL

    if cancel_check is not None:
        cancel_check()
    evidence = integrity_stats.assess(
        _return_blocks(ok_windows), fills=metrics["trades"],
        complete=len(ok_windows) == len(windows), run_bootstrap=cfg.overfit_diagnostics,
    )
    payload["integrity"] = evidence
    if cfg.overfit_diagnostics:
        payload["overfit"] = _overfit_panel(
            bars_all, ok_windows, cfg, run_one, data_ref, evidence=evidence, deadline=deadline,
            cancel_check=cancel_check,
        )

    if cfg.cost_sensitivity:
        payload["cost_sensitivity"] = _cost_sensitivity(
            windows, ok_windows, bars_all, cfg, run_one, data_ref or "", deadline,
            cancel_check=cancel_check,
        )
    if cancel_check is not None:
        cancel_check()
    payload["holdout"] = _run_holdout(
        research_symbol, cfg, bars_all, holdout, ok_windows, run_one, data_ref,
        evaluate=evaluate_holdout, persist=persist, digest=digest,
        complete=len(ok_windows) == len(windows), diagnostic=diagnostic,
        research_intervals=research_intervals,
    )
    access = payload["holdout"].get("access") or {}
    if access.get("research_conflicts"):
        payload["holdout_reuse"] = _reuse_verdict(access["research_conflicts"])
    elif not record_exposure or payload["holdout_reuse"]["status"] != "exposed":
        payload["holdout_reuse"] = _holdout_reuse(
            research_symbol, research_intervals, checked=record_exposure)
    return _finalise(payload, symbol, cfg, data_ref, persist)


def _overfit_cells(cfg: WfaConfig) -> List[Dict[str, float]]:
    """Deterministic, evenly spaced subset of the WFA grid."""
    if cfg.strategy == param_scan.STRATEGY_MOMENTUM:
        if cfg.grid == GRID_COARSE:
            grid = param_scan.build_momentum_grid(COARSE_BREAKOUT, COARSE_ADX)
        else:
            grid = param_scan.build_momentum_grid()
    else:
        if cfg.grid == GRID_COARSE:
            grid = param_scan.build_grid(COARSE_PERIODS, COARSE_MULTIPLIERS)
        else:
            grid = param_scan.build_grid()
    cells = [dict(cell) for cell in grid if cell]
    cap = min(OVERFIT_MAX_CELLS, max(2, int(cfg.overfit_cells)))
    if len(cells) <= cap:
        return cells
    step = len(cells) / float(cap)
    return [cells[int(index * step)] for index in range(cap)]


def _cell_label(cell: Dict[str, Any]) -> str:
    return "w%s|k%s" % (int(cell.get("bb_window") or 0), "%.3f" % float(cell.get("bb_k") or 0.0))


def _overfit_panel(
    bars_all: pd.DataFrame,
    ok_windows: Sequence[Dict[str, Any]],
    cfg: WfaConfig,
    run_one: Callable[..., Dict[str, Any]],
    data_ref: Optional[str],
    *,
    evidence: Dict[str, Any],
    deadline: float,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Exploratory CSCV across historical OOS cells, not a WFA hypothesis test."""
    started = time.time()
    cells = _overfit_cells(cfg)
    labels = [_cell_label(cell) for cell in cells]
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for win in ok_windows:
        if len(rows) >= OVERFIT_MAX_WINDOWS or time.time() >= deadline:
            break
        try:
            test_bars = slice_by_date(bars_all, win.get("test_start"), win.get("test_end"))
        except Exception:  # noqa: BLE001 - a bad window is skipped, not fatal
            skipped += 1
            continue
        if len(test_bars) < 5:
            skipped += 1
            continue
        pseudo = Window(
            index=int(win.get("index") or 0),
            train_start=str(win.get("train_start") or ""),
            train_end=str(win.get("train_end") or ""),
            test_start=str(win.get("test_start") or ""),
            test_end=str(win.get("test_end") or ""),
            train_bars=int(win.get("train_bars") or 0),
            test_bars=int(len(test_bars)),
        )
        row: Dict[str, Any] = {}
        expected_dates = [_date_str(day) for day in test_bars["date"]]
        for cell, label in zip(cells, labels):
            if cancel_check is not None:
                cancel_check()
            if time.time() >= deadline:
                break
            try:
                spec = build_spec(cfg.strategy, cell, cfg=cfg)
                report = run_one(pseudo, test_bars, spec, cfg, data_ref or "")
                _validated_window_points(report, expected_dates)
                value = _num((report.get("metrics") or {}).get("total_return"))
                if value is not None:
                    row[label] = {"total_return": value}
            except Exception:  # noqa: BLE001 - unavailable cell is missing evidence, never zero
                continue
        if len(row) == len(labels):
            rows.append(row)
        else:
            skipped += 1
    pbo_result = overfit.pbo_from_rows(rows) if rows else {"status": overfit.STATUS_INSUFFICIENT}
    pbo_result["interpretation"] = "exploratory_cscv_not_wfa_significance"
    trials = len(labels)
    dsr_result = evidence["dsr"]
    boot = evidence["bootstrap"]
    gate_result = overfit.gate(pbo_result, dsr_result)
    return {
        "status": pbo_result.get("status") or overfit.STATUS_INSUFFICIENT,
        "cells": trials,
        "windows": len(rows),
        "skipped_windows": skipped,
        "labels": labels,
        "pbo": pbo_result,
        "dsr": dsr_result,
        "bootstrap": boot,
        "gate": gate_result,
        "line": overfit.format_line(pbo_result, dsr_result, boot),
        "note": "历史测试窗重跑网格用于探索；失败格不填零，未完成窗不进矩阵。"
                "CSCV 不等同实际逐窗选参，也不构成显著性检验。",
        "elapsed_seconds": round(time.time() - started, 2),
        "schema_version": SCHEMA_VERSION,
    }


def _return_blocks(ok_windows: Sequence[Dict[str, Any]]) -> List[List[float]]:
    """Observed adjacent-bar returns, with a hard block boundary at each reset."""
    blocks: List[List[float]] = []
    for win in ok_windows:
        values = [point["equity"] for point in win.get("equity") or []]
        blocks.append([right / left - 1.0 for left, right in zip(values, values[1:]) if left > 0.0])
    return blocks


def _run_holdout(
    symbol: str,
    cfg: WfaConfig,
    bars_all: pd.DataFrame,
    holdout: Optional[Dict[str, Any]],
    ok_windows: Sequence[Dict[str, Any]],
    run_one: Callable[..., Dict[str, Any]],
    data_ref: Optional[str],
    *,
    evaluate: bool,
    persist: bool,
    digest: str,
    complete: bool,
    diagnostic: bool,
    research_intervals: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    if not holdout or int(holdout.get("bars") or 0) <= 0:
        return {"status": "not_configured"}
    if not evaluate:
        return {**holdout, "status": "deferred", "reason": "尚未明确授权一次性留出评测。"}
    if not complete:
        return {**holdout, "status": STATUS_INSUFFICIENT,
                "reason": "计划内测试窗未全部完成，不消费留出集。"}
    if int(holdout["bars"]) < MIN_HOLDOUT_BARS:
        return {**holdout, "status": STATUS_INSUFFICIENT,
                "reason": "Hold-Out 不足 %d 根，不评测" % MIN_HOLDOUT_BARS}
    median = _median_params([{"params": w.get("params") or {}} for w in ok_windows])
    if median is None:
        return {**holdout, "status": STATUS_INSUFFICIENT, "reason": "没有可用窗口参数。"}
    params = _snap_params(median, cfg.strategy, cfg.grid)
    spec = build_spec(cfg.strategy, params, cfg=cfg)
    pseudo = Window(
        index=-1,
        train_start=_date_str(bars_all["date"].iloc[0]),
        train_end=_date_str(bars_all["date"].iloc[-int(holdout["bars"]) - 1]),
        test_start=str(holdout["start"]),
        test_end=str(holdout["end"]),
        train_bars=int(len(bars_all) - int(holdout["bars"])),
        test_bars=int(holdout["bars"]),
    )
    # A caller-provided DataFrame alone does not authorize an untracked open.
    if not persist and not diagnostic:
        return {**holdout, "status": "locked", "reason": "真实行情留出评测须启用持久访问记录。"}
    access: Optional[Dict[str, Any]] = None
    if persist:
        try:
            fingerprint = hashlib.sha256(
                str(data_ref or "").encode("utf-8")
                + pd.util.hash_pandas_object(bars_all, index=False).to_numpy(dtype="<u8").tobytes()
            ).hexdigest()
            access = holdout_access.reserve(
                VALIDATION_DIR, symbol=symbol, start=pseudo.test_start, end=pseudo.test_end,
                report_hash=digest, data_fingerprint=fingerprint,
                frozen_spec={"params": params, "strategy_spec": spec, "config": cfg.as_dict()},
                research_intervals=research_intervals,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed before calling the engine
            return {**holdout, "status": "locked", "reason": "无法建立持久留出锁。",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
        if access["state"] != "reserved":
            if access["conflicts"]:
                reason = "同标的已有相交（含边界）的留出访问记录，不再运行。"
            elif access["development_conflicts"]:
                reason = "候选留出与已登记开发窗口相交（含边界），不是独立留出，不再运行。"
            else:
                reason = "本次训练或测试窗复用已访问/预留留出，不执行新的独立留出评测。"
            return {**holdout, "status": "locked", "access": access, "reason": reason}
    try:
        holdout_bars = slice_by_date(bars_all, pseudo.test_start, pseudo.test_end)
        report = run_one(pseudo, holdout_bars, spec, cfg, data_ref or "")
        metrics = report.get("metrics")
        if report.get("ok") is False or not isinstance(metrics, dict) or _num(metrics.get("total_return")) is None:
            raise ValueError("holdout engine did not return valid metrics")
        points = _equity_points(report.get("equity_curve") or [])
        if [day for day, _ in points] != [_date_str(day) for day in holdout_bars["date"]]:
            raise ValueError("holdout equity dates must exactly match the frozen bars")
        result = {**holdout, "status": STATUS_OK, "params": params,
                  "sharpe": _num(metrics.get("sharpe")),
                  "total_return": _num(metrics.get("total_return")),
                  "max_drawdown": _num(metrics.get("max_drawdown")),
                  "trades": int(metrics.get("trades") or 0), "used_at": _now_iso()}
    except Exception as exc:  # noqa: BLE001 - an attempted open is still consumed
        result = {**holdout, "status": "error", "params": params,
                  "error": "%s: %s" % (type(exc).__name__, exc)}
    if access is None:
        result.update(mode="diagnostic_replay", independent=False,
                      note="离线诊断重放，不是独立验证证据。")
    else:
        try:
            receipt = holdout_access.finish(VALIDATION_DIR, access["request_id"], result)
        except Exception as exc:  # noqa: BLE001 - no metrics without a committed terminal receipt
            return {**holdout, "status": "error", "access": access,
                    "reason": "终态未能写入，预留区间仍已消费。",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
        result.update(mode="one_shot", access={**access, **receipt},
                      note="仅根据本地登记执行一次性留出控制；未登记的旧开发历史及外部访问无法核实。")
    return result


def _finalise(
    payload: Dict[str, Any],
    symbol: str,
    cfg: WfaConfig,
    data_ref: Optional[str],
    persist: bool,
) -> Dict[str, Any]:
    digest = report_hash(str(symbol or cfg.symbol), cfg, data_ref)
    access = (payload.get("holdout") or {}).get("access") or {}
    if access.get("report_hash"):
        # Report filenames are per attempt; later denials cannot overwrite a receipt.
        payload["config_hash"] = digest
        digest = access["report_hash"]
    payload["report_hash"] = digest
    if persist:
        try:
            payload["report_path"] = str(save_report(payload))
        except Exception as exc:  # noqa: BLE001 - a full disk must not lose the verdict
            payload["report_error"] = str(exc)
    return payload
