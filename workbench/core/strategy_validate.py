# -*- coding: utf-8 -*-
"""V6-D1 unified out-of-sample validation framework.

The framework is deliberately a thin layer over the existing PIT backtest
engine.  It does not change the engine, the data cache or any app behaviour:

* the requested window is loaded from the local none cache through the same
  audited data_ref path used by a normal workbench backtest;
* every candidate parameter set is fitted on the first 70% of bars only;
* the parameter set with the best in-sample score is evaluated once on the
  remaining 30% of bars, starting from fresh cash;
* signals are always built from closes available up to each bar, then filled on
  the next open by the engine, so T+1, one-word limit boards, lot size and the
  two-sided cost model stay exactly as in a normal run.

Registries make the framework reusable: a strategy is a callable
builder(bars, params) -> signal array where 1 means enter, -1 means exit and 0
means hold.  bollinger_rsi is registered out of the box; new strategies can be
added with register_strategy() without touching this module or the engine.

The output is JSON-safe and reports annual return, Sharpe, max drawdown,
turnover, trade count and win rate for both windows plus the out-of-sample
decay (out - in).  Nothing is written to disk and no run is persisted.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from workbench.core import backtest, data

FRAMEWORK = "V6-D1"
VERSION = "6.0"
METHOD = "7:3"
IN_RATIO = 0.7
DEFAULT_SYMBOL = "unknown"
MIN_SEGMENT_BARS = 3
# Default lookback when the caller only passes symbol + as_of (report page).
DEFAULT_LOOKBACK_YEARS = 5
# Kept for backwards compatibility with older internal calls that selected the
# strategy as the first positional argument.  New code should pass symbol first.
LEGACY_STRATEGY_POSITIONAL = True

# metric fields that may be used to rank in-sample candidates
SELECTION_METRICS = ("sharpe", "annual_return", "total_return")

# Fields reported for each window.  turnover is window two-way notional over
# initial cash; turnover_annual divides it by the number of trading years.
METRIC_FIELDS: Tuple[str, ...] = (
    "annual_return",
    "total_return",
    "sharpe",
    "max_drawdown",
    "turnover",
    "turnover_annual",
    "trades",
    "round_trips",
    "win_rate",
    "exposure",
    "final_equity",
)

# Difference fields where out - in is meaningful for the decay block.
DECAY_FIELDS: Tuple[str, ...] = (
    "annual_return",
    "total_return",
    "sharpe",
    "max_drawdown",
    "turnover",
    "turnover_annual",
    "trades",
    "round_trips",
    "win_rate",
    "exposure",
)

DEFAULT_BOLLINGER_GRID: Tuple[Dict[str, Any], ...] = tuple(
    {"bb_window": window, "bb_k": k}
    for window in (10, 14, 20, 26, 30)
    for k in (1.5, 2.0, 2.5)
)

_STRATEGIES: Dict[str, Callable[[pd.DataFrame, Dict[str, Any]], Any]] = {}
_DEFAULT_GRIDS: Dict[str, Tuple[Dict[str, Any], ...]] = {}


class StrategyError(ValueError):
    """Raised when a strategy id or its parameter grid is unusable."""


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _round(value: Any, nd: int = 6) -> Optional[float]:
    out = _num(value)
    return None if out is None else round(out, nd)


def _scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain JSON-safe scalars."""
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise StrategyError("parameter value must be finite, got %r" % (value,))
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        out = float(value)
        if not math.isfinite(out):
            raise StrategyError("parameter value must be finite, got %r" % (value,))
        return out
    if isinstance(value, (list, tuple)):
        return [_scalar(item) for item in value]
    raise StrategyError("parameter value %r is not JSON-safe" % (value,))


def _normalize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(params, dict):
        raise StrategyError("each parameter set must be a dict, got %r" % (type(params),))
    return {str(key): _scalar(value) for key, value in params.items()}


def _normalize_grid(
    grid: Optional[Sequence[Dict[str, Any]]],
    strategy_id: str,
) -> List[Dict[str, Any]]:
    if grid is None:
        grid = _DEFAULT_GRIDS.get(strategy_id)
    if grid is None:
        raise StrategyError("strategy %r has no default parameter grid" % (strategy_id,))
    if isinstance(grid, dict) or not isinstance(grid, (list, tuple)):
        raise StrategyError("param_grid must be a list of dicts")
    cells: List[Dict[str, Any]] = []
    seen = set()
    for raw in grid:
        params = _normalize_params(raw)
        key = json.dumps(params, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        cells.append(params)
    if not cells:
        raise StrategyError("param_grid is empty")
    return cells


def register_strategy(
    strategy_id: str,
    builder: Callable[[pd.DataFrame, Dict[str, Any]], Any],
    *,
    default_grid: Optional[Sequence[Dict[str, Any]]] = None,
    replace: bool = False,
) -> str:
    """Register a pluggable strategy builder.

    builder(bars, params) must return one signal per bar: 1 enter, -1 exit,
    0 hold.  It must only use bars up to the current index (no look-ahead); the
    same builder is called on the in-sample frame for selection and on the full
    frame for the single out-of-sample evaluation.
    """
    if not isinstance(strategy_id, str) or not strategy_id.strip():
        raise StrategyError("strategy_id must be a non-empty string")
    if not callable(builder):
        raise StrategyError("builder must be callable")
    if strategy_id in _STRATEGIES and not replace:
        raise StrategyError("strategy %r already registered" % (strategy_id,))
    if default_grid is not None:
        cells = _normalize_grid(default_grid, strategy_id)
        _DEFAULT_GRIDS[strategy_id] = tuple(dict(cell) for cell in cells)
    elif strategy_id not in _DEFAULT_GRIDS:
        _DEFAULT_GRIDS[strategy_id] = ({},)
    _STRATEGIES[strategy_id] = builder
    return strategy_id


def available_strategies() -> List[str]:
    """Return registered strategy ids in deterministic alphabetical order."""
    return sorted(_STRATEGIES)


def default_param_grid(strategy_id: str) -> List[Dict[str, Any]]:
    """Return a copy of the default grid for a registered strategy."""
    grid = _DEFAULT_GRIDS.get(strategy_id)
    if grid is None:
        raise StrategyError("unknown strategy %r; available=%s"
                            % (strategy_id, available_strategies()))
    return [dict(cell) for cell in grid]


def _bollinger_spec(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a bollinger_rsi parameter set."""
    params = params or {}
    try:
        window = int(params.get("bb_window", 20))
        k = float(params.get("bb_k", 2.0))
        rsi_window = int(params.get("rsi_window", 14))
        entry = float(params.get("rsi_entry", 30.0))
        exit_ = float(params.get("rsi_exit", 50.0))
    except (TypeError, ValueError) as exc:
        raise StrategyError("invalid bollinger_rsi parameters: %s" % (exc,)) from exc
    if not 2 <= window <= 250:
        raise StrategyError("bb_window must be in [2, 250], got %r" % (window,))
    if not 0.1 <= k <= 10.0:
        raise StrategyError("bb_k must be in [0.1, 10.0], got %r" % (k,))
    if rsi_window < 2:
        raise StrategyError("rsi_window must be >= 2, got %r" % (rsi_window,))
    if not 0.0 <= entry <= 100.0 or not 0.0 <= exit_ <= 100.0:
        raise StrategyError("rsi_entry/rsi_exit must be in [0, 100]")
    return {
        "type": "bollinger_rsi",
        "bb_window": window,
        "bb_k": k,
        "rsi_window": rsi_window,
        "rsi_entry": entry,
        "rsi_exit": exit_,
    }


def _bollinger_builder(bars: pd.DataFrame, params: Dict[str, Any]) -> np.ndarray:
    """Use the engine's own signal builder so the contract cannot drift."""
    return backtest.qm.build_signals(bars, _bollinger_spec(params))


def _buy_and_hold_builder(bars: pd.DataFrame, params: Dict[str, Any]) -> np.ndarray:
    return backtest.qm.build_signals(bars, {"type": "buy_and_hold"})


register_strategy("bollinger_rsi", _bollinger_builder,
                  default_grid=DEFAULT_BOLLINGER_GRID)
register_strategy("buy_and_hold", _buy_and_hold_builder, default_grid=({},))


def _signals_for(
    strategy_id: str,
    bars: pd.DataFrame,
    params: Dict[str, Any],
    label: str,
) -> np.ndarray:
    builder = _STRATEGIES.get(strategy_id)
    if builder is None:
        raise StrategyError("unknown strategy %r; available=%s"
                            % (strategy_id, available_strategies()))
    frame = bars.reset_index(drop=True)
    try:
        raw = builder(frame, dict(params))
    except Exception as exc:
        raise RuntimeError("%s signal build failed for %s: %s: %s"
                           % (label, params, type(exc).__name__, exc)) from exc
    arr = np.asarray(raw)
    if arr.ndim != 1 or len(arr) != len(frame):
        raise RuntimeError(
            "%s signal length %s does not match bars %d"
            % (label, list(np.shape(arr)), len(frame))
        )
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("%s signal array contains NaN/inf" % (label,))
    return np.where(arr > 0, 1, np.where(arr < 0, -1, 0)).astype(int)


def _split_point(total_bars: int) -> int:
    """Number of in-sample bars for the 7:3 split.

    Integer arithmetic keeps the boundary exact (100 bars -> 70 / 30) instead
    of relying on floating 0.7.
    """
    return (int(total_bars) * 7) // 10


def _turnover(
    fills: Sequence[Dict[str, Any]],
    initial_cash: float,
    n_bars: int,
) -> Tuple[float, float]:
    notional = 0.0
    for fill in fills or []:
        try:
            qty = abs(float(fill.get("qty") or 0.0))
            price = abs(float(fill.get("fill_price") or 0.0))
        except (TypeError, ValueError):
            continue
        notional += qty * price
    cash = float(initial_cash)
    if cash <= 0:
        raise ValueError("initial_cash must be positive")
    turnover = notional / cash
    years = max(int(n_bars), 1) / 252.0
    return turnover, turnover / years


def _run_segment(
    bars: pd.DataFrame,
    signals: np.ndarray,
    spec: Dict[str, Any],
    engine_kwargs: Dict[str, Any],
    label: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    frame = bars.reset_index(drop=True)
    engine = backtest.qm.BacktestEngine(frame, **engine_kwargs)
    result = engine.run(spec, signals=signals, compact=True)
    if not result.get("ok"):
        raise RuntimeError("%s engine returned ok=false" % (label,))
    metrics = result.get("metrics") or {}
    turnover, turnover_annual = _turnover(
        getattr(engine, "fills", []) or [],
        float(engine_kwargs["initial_cash"]),
        len(frame),
    )
    reported = {
        "annual_return": _round(metrics.get("annual_return")),
        "total_return": _round(metrics.get("total_return")),
        "sharpe": _round(metrics.get("sharpe")),
        "max_drawdown": _round(metrics.get("max_drawdown")),
        "turnover": _round(turnover),
        "turnover_annual": _round(turnover_annual),
        "trades": int(metrics.get("trades") or 0),
        "round_trips": int(metrics.get("round_trips") or 0),
        "win_rate": _round(metrics.get("win_rate")),
        "exposure": _round(metrics.get("exposure")),
        "final_equity": _round(metrics.get("final_equity")),
    }
    return reported, dict(result.get("constraints") or {})


def _prepare(
    *,
    data_ref: Optional[str],
    symbol: Optional[str],
    start: Optional[str],
    end: Optional[str],
    as_of: Optional[str],
    prepared: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
    """Load one audited bars frame and an optional snapshot/audit context."""
    if prepared is not None:
        if "bars" not in prepared:
            raise ValueError("prepared payload must contain 'bars'")
        return dict(prepared), None, None
    if data_ref:
        parsed_symbol, adjust, ref_start, ref_end, _sha = backtest.qm._parse_ref(data_ref)
        if adjust != "none":
            raise ValueError(
                "strict PIT validation requires the none cache, got adjust=%r" % (adjust,)
            )
        if as_of is not None and pd.Timestamp(ref_end) > pd.Timestamp(as_of).normalize():
            raise ValueError(
                "data_ref end %s is beyond as_of %s; refusing a look-ahead window"
                % (ref_end, as_of)
            )
        prep = backtest.qm.quant_prepare_ref(data_ref)
        return prep, None, as_of
    if not symbol or not start or not end:
        raise ValueError(
            "provide data_ref, or symbol+start+end (and optionally as_of), "
            "or a prepared bars payload"
        )
    snapshot = data.snapshot(symbol, start, end, as_of=as_of, adjust="none")
    prep = backtest.qm.quant_prepare_ref(snapshot["data_ref"])
    return prep, snapshot, None


def _period(bars: pd.DataFrame) -> Dict[str, Any]:
    if len(bars) == 0:
        return {"first": None, "last": None, "bars": 0}
    return {
        "first": pd.Timestamp(bars["date"].iloc[0]).strftime("%Y-%m-%d"),
        "last": pd.Timestamp(bars["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "bars": int(len(bars)),
    }


def validate_strategy(
    symbol: Optional[str] = None,
    *,
    as_of: Optional[str] = None,
    strategy: Optional[str] = None,
    grid: Optional[Sequence[Dict[str, Any]]] = None,
    strategy_id: Optional[str] = None,
    data_ref: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    param_grid: Optional[Sequence[Dict[str, Any]]] = None,
    selection_metric: str = "sharpe",
    min_trades: int = 1,
    cost_bps: float = 10.0,
    t_plus_1: bool = True,
    limit_filter: bool = True,
    initial_cash: float = 1_000_000.0,
    position_pct: float = 1.0,
    prepared: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run a 7:3 walk-forward validation for one symbol/strategy.

    This is the stable report-page entry point:

        validate_strategy("600519", as_of="2026-10-30") -> dict

    Parameters
    ----------
    symbol:
        Six-digit stock/ETF code.  First positional argument so a page can call
        validate_strategy(code, as_of=date) directly.
    as_of:
        Decision date (YYYY-MM-DD).  The window is cut at this date and only the
        strict PIT none cache is used, so no bar after as_of is visible.
    strategy:
        Registered strategy id; alias of strategy_id.  Defaults to
        "bollinger_rsi".  buy_and_hold is also built in.
    grid:
        List of parameter dicts; alias of param_grid.  Defaults to the
        strategy's registered grid.  Each candidate is fitted on the first 70%
        of bars only.
    data_ref, start/end, prepared:
        Optional data entry paths for callers that already hold an audited ref
        or shared bars payload.  When symbol+as_of are used, start defaults to
        five years before end and end defaults to as_of (or today).
    selection_metric:
        sharpe (default), annual_return or total_return.
    min_trades:
        Minimum in-sample trades for a candidate to be eligible for selection.
    cost_bps, t_plus_1, limit_filter, initial_cash, position_pct:
        Passed unchanged to the backtest engine; the framework never reimplements
        the fill path.

    Returns a JSON-safe dict containing ok, in_sample, out_sample,
    selected_params, decay, bars and data_ref (plus the audit fields used by the
    report page).  The selected candidate is evaluated exactly once on the last
    30% of bars; out-of-sample results never feed back into selection.
    """
    started = time.perf_counter()
    # Backwards compatibility: the first release used strategy_id as the first
    # positional argument.  Only reinterpret it when the call is unambiguously
    # a prepared/data_ref run, so a real six-digit symbol can never collide.
    legacy_strategy = None
    if (
        LEGACY_STRATEGY_POSITIONAL
        and symbol in _STRATEGIES
        and strategy is None
        and strategy_id is None
        and (prepared is not None or data_ref)
    ):
        legacy_strategy = symbol
        symbol = None
    if strategy is not None and strategy_id is not None and strategy != strategy_id:
        raise StrategyError(
            "strategy=%r conflicts with strategy_id=%r" % (strategy, strategy_id)
        )
    strategy_id = strategy or strategy_id or legacy_strategy or "bollinger_rsi"
    if grid is not None and param_grid is not None and grid != param_grid:
        raise ValueError("pass either grid or param_grid, not both with different values")
    if param_grid is None:
        param_grid = grid
    if strategy_id not in _STRATEGIES:
        raise StrategyError("unknown strategy %r; available=%s"
                            % (strategy_id, available_strategies()))
    if selection_metric not in SELECTION_METRICS:
        raise StrategyError("selection_metric must be one of %s" % (SELECTION_METRICS,))
    try:
        min_trades = int(min_trades)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_trades must be an integer") from exc
    if min_trades < 0:
        raise ValueError("min_trades must be >= 0")
    if float(initial_cash) <= 0:
        raise ValueError("initial_cash must be positive")

    if prepared is None and not data_ref:
        if not symbol:
            raise ValueError(
                "symbol is required when neither data_ref nor prepared is supplied"
            )
        if not end:
            end = str(as_of).strip() if as_of else datetime.now().strftime("%Y-%m-%d")
        if not start:
            try:
                start = (
                    pd.Timestamp(end) - pd.DateOffset(years=DEFAULT_LOOKBACK_YEARS)
                ).strftime("%Y-%m-%d")
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid end date %r" % (end,)) from exc

    prep, snapshot, requested_as_of = _prepare(
        data_ref=data_ref, symbol=symbol, start=start, end=end,
        as_of=as_of, prepared=prepared,
    )
    bars = prep["bars"].reset_index(drop=True)
    total = int(len(bars))
    split = _split_point(total)
    if split < MIN_SEGMENT_BARS or (total - split) < MIN_SEGMENT_BARS:
        raise ValueError(
            "bars %d cannot do a 7:3 split (in=%d, out=%d, need >= %d each)"
            % (total, split, total - split, MIN_SEGMENT_BARS)
        )
    in_bars = bars.iloc[:split].reset_index(drop=True)
    out_bars = bars.iloc[split:].reset_index(drop=True)
    split_date = pd.Timestamp(bars["date"].iloc[split]).strftime("%Y-%m-%d")

    grid = _normalize_grid(param_grid, strategy_id)
    engine_kwargs = {
        "cost_bps": float(cost_bps),
        "t_plus_1": bool(t_plus_1),
        "limit_filter": bool(limit_filter),
        "initial_cash": float(initial_cash),
        "position_pct": float(position_pct),
    }

    candidates: List[Dict[str, Any]] = []
    for index, params in enumerate(grid):
        entry: Dict[str, Any] = {
            "index": index,
            "params": dict(params),
            "score": None,
            "metrics": None,
            "error": None,
        }
        try:
            if strategy_id == "bollinger_rsi":
                spec = _bollinger_spec(params)
            else:
                spec = {"type": strategy_id, **params}
            signals = _signals_for(strategy_id, in_bars, params, "in_sample")
            metrics, _ = _run_segment(in_bars, signals, spec, engine_kwargs, "in_sample")
            entry["metrics"] = metrics
            entry["score"] = metrics.get(selection_metric)
        except Exception as exc:  # one bad cell must not hide the grid
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
        candidates.append(entry)

    successful = [c for c in candidates if c["metrics"] is not None]
    if not successful:
        errors = "; ".join(str(c["error"]) for c in candidates[:3])
        raise RuntimeError("every in-sample candidate failed: %s" % (errors,))

    eligible = [
        c for c in successful
        if c["score"] is not None and int(c["metrics"]["trades"]) >= min_trades
    ]
    fallback = False
    pool = eligible
    if not pool:
        pool = [c for c in successful if c["score"] is not None]
        fallback = True
        if not pool:
            raise RuntimeError(
                "no in-sample candidate produced a defined %s" % (selection_metric,)
            )
    pool.sort(key=lambda c: (-float(c["score"]), -int(c["metrics"]["trades"]), c["index"]))
    selected = pool[0]
    selected_params = dict(selected["params"])
    selected_metrics = dict(selected["metrics"])

    if strategy_id == "bollinger_rsi":
        selected_spec = _bollinger_spec(selected_params)
    else:
        selected_spec = {"type": strategy_id, **selected_params}

    # One out-of-sample evaluation.  Signals use the full causal series and are
    # sliced at the split; selection above never saw these bars.
    full_signals = _signals_for(strategy_id, bars, selected_params, "out_sample")
    out_metrics, constraints = _run_segment(
        out_bars, full_signals[split:], selected_spec, engine_kwargs, "out_sample"
    )

    decay: Dict[str, Any] = {}
    for key in DECAY_FIELDS:
        out_v = out_metrics.get(key)
        in_v = selected_metrics.get(key)
        if out_v is None or in_v is None:
            decay[key] = None
        elif key in ("trades", "round_trips"):
            decay[key] = int(out_v) - int(in_v)
        else:
            decay[key] = round(float(out_v) - float(in_v), 6)

    ranked = [
        {
            "params": dict(c["params"]),
            "score": c["score"],
            "trades": int(c["metrics"]["trades"]) if c["metrics"] else 0,
            "annual_return": c["metrics"].get("annual_return") if c["metrics"] else None,
            "sharpe": c["metrics"].get("sharpe") if c["metrics"] else None,
        }
        for c in pool[:5]
    ]
    errors = [
        {"params": dict(c["params"]), "error": c["error"]}
        for c in candidates if c["error"]
    ]

    notes = [
        "样本内只使用前 70% bars 选参；样本外使用后 30% bars，且只评估一次。",
        "信号在收盘生成、下一交易日开盘成交；T+1、一字板过滤、lot 与双边成本沿用现有回测引擎。",
        "样本外为独立建仓，起始资金重新计为初始资金；decay = 样本外 - 样本内，负数表示衰减。",
        "单标的、单区间、日线研究结果，不是收益承诺，也不能替代实盘验证。",
    ]
    if fallback:
        notes.append(
            "没有候选满足样本内交易次数 >= %d，已退回到仅按 %s 选参，该结果统计力弱。"
            % (min_trades, selection_metric)
        )
    if errors:
        notes.append("%d/%d 个候选在样本内失败，已跳过并保留在 selection.errors。"
                     % (len(errors), len(candidates)))

    data_audit = dict(prep.get("data_audit") or {})
    if snapshot is not None:
        data_audit.update({
            "as_of": snapshot["audit"].get("as_of"),
            "pit_ok": snapshot["audit"].get("pit_ok"),
            "pit_strict": snapshot["audit"].get("pit_strict"),
            "lookahead_rows": snapshot["audit"].get("lookahead_rows"),
            "window_coverage": snapshot["audit"].get("window_coverage"),
        })

    parsed_symbol = prep.get("symbol") or symbol or DEFAULT_SYMBOL
    parsed_adjust = prep.get("adjust") or "none"
    if snapshot is None and data_ref:
        try:
            parsed_symbol = backtest.qm._parse_ref(data_ref)[0]
            parsed_adjust = backtest.qm._parse_ref(data_ref)[1]
        except Exception:
            pass
    name = snapshot.get("name") if snapshot else None
    if not name:
        try:
            name = data.symbol_name(str(parsed_symbol), parsed_adjust)
        except Exception:
            name = str(parsed_symbol)
    data_ref_value = prep.get("data_ref") or data_ref
    if not data_ref_value and snapshot is not None:
        data_ref_value = snapshot.get("data_ref")
    data_sha = prep.get("data_sha")
    if not data_sha and data_ref_value:
        try:
            data_sha = str(data_ref_value).rsplit("/", 1)[-1]
        except Exception:
            data_sha = None

    resolved_as_of = requested_as_of
    if not resolved_as_of and prepared is not None:
        resolved_as_of = as_of
    if not resolved_as_of:
        resolved_as_of = (snapshot["audit"].get("as_of") if snapshot else None)
    if not resolved_as_of and data_ref:
        try:
            resolved_as_of = backtest.qm._parse_ref(data_ref)[3]
        except Exception:
            resolved_as_of = None

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "ok": True,
        "framework": FRAMEWORK,
        "version": VERSION,
        "method": METHOD,
        "protocol": (
            "7:3 walk-forward; in-sample selects one parameter set; "
            "out-of-sample evaluated once from fresh cash; "
            "signal_on_close -> fill_on_next_open; T+1/limit/cost/lot unchanged; "
            "no fetch, no cache write, no run persisted"
        ),
        "strategy": {"id": strategy_id, "source": "registry"},
        "strategy_id": strategy_id,
        "params": selected_params,
        "selected_params": dict(selected_params),
        "bars": int(total),
        "split_date": split_date,
        "symbol": parsed_symbol,
        "name": name,
        "adjust": parsed_adjust,
        "as_of": resolved_as_of,
        "data_ref": data_ref_value,
        "data_sha": data_sha,
        "split": {
            "method": METHOD,
            "in_ratio": IN_RATIO,
            "index": int(split),
            "date": split_date,
            "last_in_sample_date": pd.Timestamp(in_bars["date"].iloc[-1]).strftime("%Y-%m-%d"),
            "first_out_sample_date": split_date,
            "in_bars": int(split),
            "out_bars": int(total - split),
        },
        "periods": {
            "full": _period(bars),
            "in_sample": _period(in_bars),
            "out_sample": _period(out_bars),
        },
        "selection": {
            "metric": selection_metric,
            "min_trades": int(min_trades),
            "candidates": len(grid),
            "successful": len(successful),
            "eligible": len(eligible),
            "fallback": bool(fallback),
            "tie_break": "score desc, trades desc, grid order",
            "ranked": ranked,
            "errors": errors,
        },
        "in_sample": selected_metrics,
        "out_sample": out_metrics,
        "decay": decay,
        "constraints": constraints,
        "data_audit": data_audit,
        "notes": notes,
        "evaluated_once": True,
        "elapsed_ms": elapsed_ms,
    }


# Convenience alias: the module is also imported by scripts that call it a
# validation run rather than a strategy validation.
run_validation = validate_strategy
