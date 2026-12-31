# -*- coding: utf-8 -*-
"""Overfitting quantification for the validation lab (V7.2.0).

Three independent estimators, pure numpy + math, no IO and no project imports:

* ``pbo``               - Probability of Backtest Overfitting via combinatorially
                          symmetric cross validation (Bailey, Borwein,
                          Lopez de Prado and Zhu, 2014).
* ``deflated_sharpe``   - deflated Sharpe ratio (Bailey and Lopez de Prado, 2014),
                          which discounts the best of N tried configurations.
* ``block_bootstrap``   - circular block bootstrap of a daily return series,
                          used for p05/p50/p95 terminal wealth and a ruin
                          probability.

Memory rules M1-M7 of docs/V7.2.0_DESIGN.md apply: the split matrix is
``splits x cells`` (at most 16 x 400), the IS/OOS matrix is produced in chunks
of CHUNK_SPLITS rows, and the bootstrap keeps only checkpoint vectors.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

SCHEMA_VERSION = "v7.2.0"

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient"

MIN_WINDOWS = 8
MIN_CELLS = 4
MAX_BLOCKS = 16
CHUNK_SPLITS = 128
SAMPLE_SPLITS = 64
NA_COLUMN_DROP = 0.30
RETURN_CLIP = (-0.99, 5.0)

MIN_DSR_OBS = 30
EULER_GAMMA = 0.5772156649015329
EPS = 1e-12

DEFAULT_PATHS = 1000
DEFAULT_SEED = 20260101
DEFAULT_CHECKPOINTS = 20
MIN_BOOT_OBS = 20
MAX_BOOT_OBS = 5000
RUIN_LEVEL = 0.5


def _insufficient(reason: str, **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": STATUS_INSUFFICIENT, "note": reason}
    payload.update(extra)
    return payload


def _as_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("window_returns must be a 2-D (windows x cells) array")
    return matrix


def _pick_splits(blocks: Optional[int], windows: int, min_windows: int) -> int:
    """Largest usable even block count, honouring an explicit request."""
    limit = min(MAX_BLOCKS, windows)
    splits = int(blocks) if blocks else limit
    if splits > limit:
        splits = limit
    if splits % 2:
        splits -= 1
    if splits < 2:
        splits = 0
    if splits < min_windows:
        return 0
    return splits


def _logit(value: float) -> float:
    clipped = min(max(float(value), EPS), 1.0 - EPS)
    return math.log(clipped / (1.0 - clipped))


def pbo(
    window_returns: Any,
    *,
    blocks: Optional[int] = None,
    min_windows: int = MIN_WINDOWS,
    min_cells: int = MIN_CELLS,
    drop_na_ratio: float = NA_COLUMN_DROP,
    sample_splits: int = SAMPLE_SPLITS,
) -> Dict[str, Any]:
    """Probability that the in-sample best cell ends below the OOS median.

    ``window_returns`` is a ``windows x cells`` matrix of realised returns:
    row = a test window, column = one parameter cell. Rows must be in
    chronological order; columns must be aligned across rows.
    """
    matrix = _as_matrix(window_returns)
    windows, cells = matrix.shape
    if windows < min_windows or cells < min_cells:
        return _insufficient(
            "need at least %d windows and %d cells" % (min_windows, min_cells),
            windows=int(windows),
            cells=int(cells),
        )

    usable = 1.0 - np.isfinite(matrix).mean(axis=0) <= drop_na_ratio
    excluded_cells = int(cells - int(usable.sum()))
    matrix = matrix[:, usable]
    cells = int(matrix.shape[1])
    if cells < min_cells:
        return _insufficient("too few complete cells", cells=cells,
                            excluded_cells=excluded_cells)

    matrix = np.where(np.isfinite(matrix), matrix, 0.0)
    matrix = np.clip(matrix, RETURN_CLIP[0], RETURN_CLIP[1])

    splits = _pick_splits(blocks, int(windows), min_windows)
    if splits < 2:
        return _insufficient("not enough windows to form %d splits" % min_windows,
                             windows=int(windows))
    split_length = int(windows) // splits
    used = splits * split_length
    dropped_bars = int(windows) - used
    block_returns = np.prod(
        1.0 + matrix[:used].reshape(splits, split_length, cells), axis=1) - 1.0
    log_blocks = np.log1p(np.clip(block_returns, RETURN_CLIP[0], RETURN_CLIP[1]))
    total_log = log_blocks.sum(axis=0)

    combos = list(itertools.combinations(range(splits), splits // 2))
    rows = np.arange(CHUNK_SPLITS)
    overfit = 0
    total = 0
    omegas: List[float] = []
    sampled_is: List[np.ndarray] = []
    sampled_oos: List[np.ndarray] = []
    sampled = 0

    for start in range(0, len(combos), CHUNK_SPLITS):
        chunk = combos[start:start + CHUNK_SPLITS]
        size = len(chunk)
        mask = np.zeros((size, splits), dtype=np.float64)
        for offset, combo in enumerate(chunk):
            mask[offset, list(combo)] = 1.0
        is_log = mask @ log_blocks
        oos_log = total_log[None, :] - is_log
        is_ret = np.expm1(is_log)
        oos_ret = np.expm1(oos_log)
        best = is_ret.argmax(axis=1)
        order = np.argsort(np.argsort(oos_ret, axis=1), axis=1)
        ranks = order[rows[:size], best]
        omega = ranks / float(cells - 1) if cells > 1 else np.full(size, 0.5)
        overfit += int(np.sum(omega <= 0.5))
        total += size
        omegas.extend(float(v) for v in omega)
        if sampled < sample_splits:
            take = min(sample_splits - sampled, size)
            sampled_is.append(is_ret[:take].ravel())
            sampled_oos.append(oos_ret[:take].ravel())
            sampled += take

    omega_values = np.asarray(omegas, dtype=np.float64)
    lambdas = np.array([_logit(v) for v in omega_values], dtype=np.float64)
    correlation = None
    slope = None
    if sampled_is:
        flat_is = np.concatenate(sampled_is)
        flat_oos = np.concatenate(sampled_oos)
        if flat_is.size >= 3 and np.std(flat_is) > 0 and np.std(flat_oos) > 0:
            correlation = float(np.corrcoef(flat_is, flat_oos)[0, 1])
            slope = float(np.cov(flat_is, flat_oos, ddof=0)[0, 1] /
                          max(np.var(flat_is), EPS))

    payload: Dict[str, Any] = {
        "status": STATUS_OK,
        "pbo": float(overfit) / float(total),
        "windows": int(windows),
        "cells": int(cells),
        "blocks": int(splits),
        "split_length": int(split_length),
        "dropped_windows": dropped_bars,
        "combos": int(total),
        "median_oos_rank_pct": float(np.median(omega_values) * 100.0),
        "median_logit": float(np.median(lambdas)),
        "is_oos_correlation": correlation,
        "degradation_slope": slope,
        "excluded_cells": excluded_cells,
        "schema_version": SCHEMA_VERSION,
        "note": "PBO is the share of CSCV splits whose in-sample best cell lands in the",
    }
    payload["note"] = ("PBO is the share of CSCV splits whose in-sample best cell "
                       "lands in the bottom half out of sample")
    return payload


def pbo_from_rows(
    window_rows: Sequence[Mapping[str, Any]],
    *,
    cells: Optional[Sequence[Any]] = None,
    value: str = "total_return",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build the ``windows x cells`` matrix from per-window cell results.

    ``window_rows`` is a list (one entry per test window, chronological) of
    mappings ``{cell_label: row_dict}``; ``cell_label`` defaults to the sorted
    union of all labels.
    """
    rows = [dict(row) for row in (window_rows or []) if isinstance(row, Mapping)]
    if cells is None:
        labels = sorted({str(label) for row in rows for label in row})
    else:
        labels = [str(label) for label in cells]
    matrix: List[List[float]] = []
    for row in rows:
        line: List[float] = []
        for label in labels:
            cell = row.get(label)
            if isinstance(cell, Mapping):
                number = cell.get(value)
            else:
                number = cell
            try:
                line.append(float(number))
            except (TypeError, ValueError):
                line.append(float("nan"))
        matrix.append(line)
    result = pbo(matrix, **kwargs)
    result["cells_used"] = labels
    return result


def _moments(values: np.ndarray) -> Dict[str, float]:
    mean = float(values.mean())
    centred = values - mean
    var = float(np.mean(centred ** 2))
    if var <= EPS:
        return {"mean": mean, "std": 0.0, "skew": 0.0, "kurtosis": 0.0}
    sd = math.sqrt(var)
    skew = float(np.mean(centred ** 3) / (sd ** 3))
    kurt = float(np.mean(centred ** 4) / (sd ** 4))
    return {"mean": mean, "std": sd, "skew": skew, "kurtosis": kurt}


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _norm_ppf(probability: float) -> float:
    """Inverse standard normal CDF (Acklam, 2003), max error 1.15e-9."""
    p = min(max(float(probability), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    low = 0.02425
    if p < low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > 1.0 - low:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def deflated_sharpe(
    returns: Any,
    n_trials: int = 1,
    *,
    min_obs: int = MIN_DSR_OBS,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """Deflated Sharpe ratio of the best of ``n_trials`` configurations.

    Returns ``dsr`` in [0, 1]: the probability that the observed Sharpe beats
    the expected maximum Sharpe of ``n_trials`` skill-less trials.
    """
    values = np.asarray(returns, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    trials = max(1, int(n_trials or 1))
    if values.size < min_obs:
        return _insufficient("need at least %d observations" % min_obs,
                             observations=int(values.size), n_trials=trials)
    stats = _moments(values)
    if stats["std"] <= EPS:
        return _insufficient("returns have zero variance",
                             observations=int(values.size), n_trials=trials)
    sharpe = stats["mean"] / stats["std"]
    skew = stats["skew"]
    kurt = stats["kurtosis"]
    adjustment = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe ** 2
    if adjustment <= EPS:
        return _insufficient("Sharpe estimator variance is non-positive",
                             observations=int(values.size), n_trials=trials)
    sigma = math.sqrt(adjustment / (values.size - 1))
    # E[max of one centered null] is exactly zero; the extreme-value
    # approximation is undefined at n=1.
    expected_max = 0.0
    if trials > 1:
        quantile = _norm_ppf(1.0 - 1.0 / trials)
        expected_max = sigma * ((1.0 - EULER_GAMMA) * quantile +
                                EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (trials * math.e)))
    psr = _norm_cdf(sharpe * math.sqrt(values.size - 1) /
                    math.sqrt(adjustment))
    dsr = _norm_cdf((sharpe - expected_max) * math.sqrt(values.size - 1) /
                    math.sqrt(adjustment))
    return {
        "status": STATUS_OK,
        "dsr": float(dsr),
        "psr": float(psr),
        "sharpe": float(sharpe),
        "sharpe_annual": float(sharpe * math.sqrt(periods_per_year)),
        "expected_max_sharpe": float(expected_max),
        "n_trials": trials,
        "observations": int(values.size),
        "skew": float(skew),
        "kurtosis": float(kurt),
        "schema_version": SCHEMA_VERSION,
        "note": "Approximate DSR: specified trial family, null dispersion estimated from "
                "the selected series; no serial dependence or trial correlation correction.",
    }


def block_bootstrap(
    returns: Any,
    *,
    block: Optional[int] = None,
    paths: int = DEFAULT_PATHS,
    seed: int = DEFAULT_SEED,
    checkpoints: int = DEFAULT_CHECKPOINTS,
    initial: float = 100000.0,
    ruin_level: float = RUIN_LEVEL,
    batch: int = 50,
    max_obs: int = MAX_BOOT_OBS,
    segments: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Moving-block scenario simulation; no block crosses a supplied boundary.

    When segments are given they must partition returns in order. Fragments
    shorter than the block length cannot be sampled and are counted separately.
    """
    values = np.asarray(returns, dtype=np.float64).ravel()
    if not np.isfinite(values).all():
        return _insufficient("non-finite returns cannot be bridged", observations=int(values.size))
    source = ([values] if segments is None else
              [np.asarray(segment, dtype=np.float64).ravel() for segment in segments])
    partition = np.concatenate(source) if source else np.empty(0, dtype=np.float64)
    if not np.array_equal(values, partition):
        return _insufficient("segments do not partition returns", observations=int(values.size))
    if not math.isfinite(initial) or initial <= 0 or max_obs < MIN_BOOT_OBS:
        return _insufficient("invalid simulation capital or observation limit")
    if np.any(values <= -1.0):
        return _insufficient("return series contains a total loss bar", observations=int(values.size))
    remaining = int(max_obs)
    truncated: List[np.ndarray] = []
    for values_in_segment in reversed(source):
        if not remaining:
            break
        if not values_in_segment.size:
            continue
        tail = values_in_segment[-remaining:]
        truncated.append(tail)
        remaining -= int(tail.size)
    truncated.reverse()
    retained_size = sum(len(segment) for segment in truncated)
    length = int(block) if block else int(round(retained_size ** (1.0 / 3.0)))
    length = max(1, min(length, retained_size))
    eligible = [segment for segment in truncated if len(segment) >= length]
    size = sum(len(segment) for segment in eligible)
    if size < MIN_BOOT_OBS:
        return _insufficient("need at least %d observations" % MIN_BOOT_OBS,
                             observations=size)
    offset = 0
    possible_starts = []
    for segment in eligible:
        possible_starts.append(np.arange(offset, offset + len(segment) - length + 1))
        offset += len(segment)
    starts_pool = np.concatenate(possible_starts)
    dropped = int(values.size) - size
    values = np.concatenate(eligible)
    steps = int(math.ceil(size / float(length)))
    count = max(2, int(checkpoints))
    positions = np.unique(np.linspace(0, size, count + 1).astype(int))
    total_paths = max(1, int(paths))
    rng = np.random.default_rng(int(seed))
    equity = np.empty((total_paths, positions.size), dtype=np.float64)
    terminal = np.empty(total_paths, dtype=np.float64)
    drawdown = np.empty(total_paths, dtype=np.float64)
    low = np.empty(total_paths, dtype=np.float64)
    offsets = np.arange(length)
    chunk = max(1, min(int(batch), total_paths))
    done = 0
    while done < total_paths:
        take = min(chunk, total_paths - done)
        starts = starts_pool[rng.integers(0, len(starts_pool), size=(take, steps))]
        index = starts[:, :, None] + offsets[None, None, :]
        index = index.reshape(take, steps * length)[:, :size]
        growth = np.cumprod(1.0 + values[index], axis=1) * float(initial)
        equity[done:done + take, 0] = initial
        equity[done:done + take, 1:] = growth[:, positions[1:] - 1]
        terminal[done:done + take] = growth[:, -1]
        peak = np.maximum(np.maximum.accumulate(growth, axis=1), initial)
        drawdown[done:done + take] = np.minimum(0.0, (growth / peak - 1.0).min(axis=1))
        low[done:done + take] = np.minimum(initial, growth.min(axis=1))
        done += take

    def _q(array: np.ndarray) -> Dict[str, float]:
        p05, p50, p95 = np.percentile(array, [5, 50, 95])
        return {"p05": float(p05), "p50": float(p50), "p95": float(p95)}

    curve = {
        "checkpoints": [int(v) for v in positions],
        "p05": [float(v) for v in np.percentile(equity, 5, axis=0)],
        "p50": [float(v) for v in np.percentile(equity, 50, axis=0)],
        "p95": [float(v) for v in np.percentile(equity, 95, axis=0)],
    }
    return {
        "status": STATUS_OK,
        "observations": size,
        "block": length,
        "paths": total_paths,
        "seed": int(seed),
        "initial": float(initial),
        "curve": curve,
        "terminal": _q(terminal),
        "max_drawdown": _q(drawdown),
        "ruin_prob": float(np.mean(low < float(initial) * float(ruin_level)))
                         if size else 0.0,
        "loss_prob": float(np.mean(terminal <= float(initial))),
        "schema_version": SCHEMA_VERSION,
        "eligible_segments": len(eligible),
        "candidate_start_count": int(len(starts_pool)),
        "dropped_observations": dropped,
        "note": "Moving blocks without wraparound; quantiles are sample-conditioned scenarios.",
    }


PBO_LIMIT = 0.50
DSR_MIN = 0.95


def gate(
    pbo_result: Optional[Mapping[str, Any]] = None,
    dsr_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Hard pre-trade gate over the two overfitting estimators.

    The rule is the one the lab promises: a strategy whose PBO says the
    in-sample winner lands in the bottom half out of sample, or whose deflated
    Sharpe has not cleared the expected maximum of N tried configurations, is
    blocked. Missing evidence is reported as ``insufficient`` - never as a pass.
    """
    bo = dict(pbo_result or {})
    ds = dict(dsr_result or {})
    reasons: List[str] = []
    missing: List[str] = []
    if bo.get("status") == STATUS_OK:
        if float(bo.get("pbo") or 0.0) > PBO_LIMIT:
            reasons.append("PBO %.0f%% > 50%%：样本内最优参数在样本外落到后 50%%"
                           % (float(bo["pbo"]) * 100.0))
    else:
        missing.append("PBO")
    if ds.get("status") == STATUS_OK:
        if float(ds.get("dsr") or 0.0) < DSR_MIN:
            reasons.append("DSR %.0f%% < 95%%：最优参数没有明显跑赢 %d 次尝试的期望最大值"
                           % (float(ds["dsr"]) * 100.0, int(ds.get("n_trials") or 1)))
    else:
        missing.append("DSR")
    if missing:
        reasons.append("缺少 %s 证据，按未检验处理，不得当成通过" % "、".join(missing))
    return {
        "blocked": bool(reasons),
        "insufficient": bool(missing),
        "reasons": reasons,
        "pbo": bo.get("pbo"),
        "dsr": ds.get("dsr"),
        "schema_version": SCHEMA_VERSION,
    }

def summarise(payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    data = dict(payload or {})
    return {key: value for key, value in data.items() if value is not None}


def _pct(value: Any) -> str:
    try:
        return "%.0f%%" % (float(value) * 100.0)
    except (TypeError, ValueError):
        return "n/a"


def format_line(pbo_result: Optional[Mapping[str, Any]] = None,
                dsr_result: Optional[Mapping[str, Any]] = None,
                boot_result: Optional[Mapping[str, Any]] = None) -> str:
    """One-line digest for the UI and the prompt."""
    parts: List[str] = []
    bo = dict(pbo_result or {})
    ds = dict(dsr_result or {})
    bb = dict(boot_result or {})
    if bo.get("status") == STATUS_OK:
        parts.append("PBO %s" % _pct(bo.get("pbo")))
    else:
        parts.append("PBO 数据不足")
    if ds.get("status") == STATUS_OK:
        parts.append("DSR %s" % _pct(ds.get("dsr")))
    else:
        parts.append("DSR 数据不足")
    if bb.get("status") == STATUS_OK:
        parts.append("破产概率 %s" % _pct(bb.get("ruin_prob")))
    return "｜".join(parts)
