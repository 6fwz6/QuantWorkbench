"""V7.0.0 robustness toolbox: multi-asset, regime and cost sensitivity.

Three anti-overfit instruments that sit on top of the walk-forward engine:

* multi-asset  - one frozen parameter set across >=3 industries; if the profit
  leans on a single name the strategy is judged over-fitted (HHI / top1);
* regime       - the out-of-sample window split into bull / bear / range using a
  self-built equal-weight index (MA200 + slope + 60d vol), always lagged by one
  trading day so the label never peeks at the bar it trades;
* sensitivity  - costs (commission + slippage share one bps number in the engine)
  raised to 1.5x / 2.0x; a strategy whose edge evaporates is not tradable.

Everything that touches data is injectable: the pure helpers take frames or rows
so the unit tests never hit the cache, and the orchestrators accept a runner.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from workbench.core import regime_core

SCHEMA_VERSION = "v7.0.0"

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_INSUFFICIENT = "insufficient"

# Labels and thresholds come from regime_core: one enum, one rendering.
REGIME_BULL = regime_core.LABEL_BULL
REGIME_BEAR = regime_core.LABEL_BEAR
REGIME_RANGE = regime_core.LABEL_RANGE
REGIME_UNKNOWN = regime_core.LABEL_UNKNOWN
REGIME_ORDER = (REGIME_BULL, REGIME_RANGE, REGIME_BEAR)

MA_WINDOW = regime_core.MA_WINDOW
SLOPE_WINDOW = regime_core.SLOPE_WINDOW
VOL_WINDOW = regime_core.VOL_WINDOW
SLOPE_THRESHOLD = regime_core.SLOPE_THRESHOLD
MIN_ENV_BARS = 60

MIN_INDUSTRIES = 3
MIN_PER_INDUSTRY = 2
TOP1_LIMIT = 0.60
HHI_LIMIT = 0.50
INDUSTRY_TOP_LIMIT = 0.70

COST_MULTIPLIERS = (1.0, 1.5, 2.0)
SENSITIVITY_DECAY_LIMIT = 0.50


# --------------------------------------------------------------------------- #
# regime: index construction + labels
# --------------------------------------------------------------------------- #
def index_frame(series_by_symbol: Dict[str, Any]) -> pd.DataFrame:
    """Equal-weight composite index from a {symbol: bars} mapping.

    Each symbol is normalised to 1.0 on its first valid close, then averaged
    across the symbols alive on that date - a self-built breadth index that
    needs no external data source.
    """
    columns: Dict[str, pd.Series] = {}
    for symbol, bars in (series_by_symbol or {}).items():
        frame = _as_frame(bars)
        if frame is None or frame.empty:
            continue
        close = frame.set_index("date")["close"].astype(float)
        close = close[close > 0]
        if close.empty:
            continue
        base = float(close.iloc[0])
        columns[str(symbol)] = close / base
    if not columns:
        return pd.DataFrame(columns=["date", "close"])
    wide = pd.DataFrame(columns).sort_index()
    composite = wide.mean(axis=1, skipna=True).dropna()
    out = composite.reset_index()
    out.columns = ["date", "close"]
    return out


def _as_frame(bars: Any) -> Optional[pd.DataFrame]:
    if bars is None:
        return None
    if isinstance(bars, pd.DataFrame):
        frame = bars.copy()
    else:
        frame = pd.DataFrame(list(bars))
    if frame.empty or "date" not in frame.columns or "close" not in frame.columns:
        return None
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    return frame.sort_values("date").reset_index(drop=True)


def _curve_frame(curve: Any) -> Optional[pd.DataFrame]:
    if curve is None:
        return None
    frame = curve.copy() if isinstance(curve, pd.DataFrame) else pd.DataFrame(list(curve))
    if frame.empty or "date" not in frame.columns or "equity" not in frame.columns:
        return None
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    return frame.sort_values("date").reset_index(drop=True)


def regime_series(frame: Any) -> pd.DataFrame:
    """Classify every bar of an index frame, lagged one bar.

    regime_raw is the label confirmed at that bar close; regime is the label a
    trader could actually act on (previous bar), and it is what every consumer
    must use.
    """
    data = _as_frame(frame)
    if data is None or data.empty:
        return pd.DataFrame(columns=["date", "close", "ma200", "slope", "vol60",
                                     "regime_raw", "regime"])
    labels = regime_core.trend_series(data)
    if labels is None or labels.empty:
        return pd.DataFrame(columns=["date", "close", "ma200", "slope", "vol60",
                                     "regime_raw", "regime"])
    out = labels.copy()
    out["regime_raw"] = [regime_core.label_zh(value) for value in out["regime_raw"]]
    out["regime"] = [regime_core.label_zh(value) for value in out["regime"]]
    return out


def regime_for_dates(series: Any, dates: Iterable[Any]) -> List[str]:
    """Map each requested date to the previous bar confirmed label."""
    frame = series if isinstance(series, pd.DataFrame) else _as_frame(series)
    if frame is None or frame.empty or "regime" not in frame.columns:
        return [REGIME_UNKNOWN for _ in dates]
    ordered = pd.Series(frame["regime"].to_numpy(), index=pd.to_datetime(frame["date"]))
    ordered = ordered.sort_index()
    out: List[str] = []
    for value in dates:
        stamp = pd.Timestamp(value).normalize()
        previous = ordered[ordered.index <= stamp]
        out.append(str(previous.iloc[-1]) if not previous.empty else REGIME_UNKNOWN)
    return out


def regime_breakdown(equity: Any, labels: Sequence[str]) -> Dict[str, Any]:
    """Per-regime statistics of a daily equity curve, split by the labels."""
    frame = _curve_frame(equity)
    if frame is None:
        return {"status": STATUS_INSUFFICIENT, "regimes": {}, "unknown_bars": 0,
                "usable_regimes": 0, "profitable_regimes": 0,
                "note": "no equity curve"}
    curve = frame.dropna(subset=["equity"]).reset_index(drop=True)
    values = curve["equity"].astype(float).to_numpy()
    daily = np.diff(values) / values[:-1] if len(values) > 1 else np.array([])
    marks = list(labels)
    if len(marks) == len(curve):
        marks = marks[1:]
    if len(marks) < len(daily):
        marks = marks + [REGIME_UNKNOWN] * (len(daily) - len(marks))
    marks = marks[: len(daily)]

    buckets: Dict[str, List[float]] = {name: [] for name in REGIME_ORDER}
    unknown = 0
    for label, value in zip(marks, daily):
        if label in buckets:
            buckets[label].append(float(value))
        else:
            unknown += 1

    regimes: Dict[str, Dict[str, Any]] = {}
    usable = 0
    for name in REGIME_ORDER:
        values_list = buckets[name]
        bars = len(values_list)
        if bars == 0:
            regimes[name] = {"bars": 0, "status": STATUS_INSUFFICIENT,
                             "sharpe": None, "total_return": None,
                             "max_drawdown": None, "win_rate": None}
            continue
        array = np.asarray(values_list, dtype=float)
        spread = float(np.std(array, ddof=1)) if bars > 1 else 0.0
        sharpe = float(np.mean(array) / spread * math.sqrt(252.0)) if spread > 0 else 0.0
        path = np.cumprod(1.0 + array)
        peak = np.maximum.accumulate(path)
        drawdown = float(np.min(path / peak - 1.0)) if len(path) else 0.0
        regimes[name] = {
            "bars": bars,
            "status": STATUS_OK if bars >= MIN_ENV_BARS else STATUS_INSUFFICIENT,
            "sharpe": round(sharpe, 4),
            "total_return": round(float(path[-1] - 1.0), 6),
            "max_drawdown": round(drawdown, 6),
            "win_rate": round(float(np.mean(array > 0)), 4),
        }
        if bars >= MIN_ENV_BARS:
            usable += 1

    profitable = sum(1 for name in REGIME_ORDER
                     if regimes[name]["status"] == STATUS_OK
                     and (regimes[name]["sharpe"] or 0.0) > 0)
    status = STATUS_OK if usable >= 2 else STATUS_INSUFFICIENT
    return {
        "status": status,
        "regimes": regimes,
        "unknown_bars": unknown,
        "usable_regimes": usable,
        "profitable_regimes": profitable,
        "schema_version": SCHEMA_VERSION,
    }


# --------------------------------------------------------------------------- #
# multi-asset
# --------------------------------------------------------------------------- #
def concentration(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """HHI / top1 / industry-share test over per-symbol out-of-sample returns."""
    items = [row for row in rows if isinstance(row, dict) and row.get("symbol")]
    usable = []
    for row in items:
        value = _num(row.get("oos_return"))
        if value is not None:
            usable.append((str(row.get("symbol")), value, str(row.get("industry") or "未分类")))
    total = float(sum(value for _s, value, _i in usable))
    magnitude = abs(total)
    if len(usable) < 2 or magnitude <= 1e-12:
        return {"hhi": None, "top1": None, "top_symbol": None, "industry_top": None,
                "industry_top_name": None, "concentrated": None, "contrib": {},
                "note": "收益同号样本不足，无法判断集中度"}

    sign = 1.0 if total > 0 else -1.0
    contrib = {}
    for symbol, value, _industry in usable:
        contrib[symbol] = float(value * sign / magnitude)
    positive = [value for value in contrib.values() if value > 0]
    hhi = sum(value * value for value in positive) if positive else None
    top_symbol = max(contrib, key=lambda key: contrib[key]) if contrib else None
    top1 = float(contrib[top_symbol]) if top_symbol else None

    by_industry: Dict[str, float] = {}
    for symbol, value, industry in usable:
        by_industry[industry] = by_industry.get(industry, 0.0) + float(value * sign / magnitude)
    industry_top_name = max(by_industry, key=lambda key: by_industry[key]) if by_industry else None
    industry_top = float(by_industry[industry_top_name]) if industry_top_name else None

    concentrated = bool(
        (top1 is not None and top1 > TOP1_LIMIT)
        or (hhi is not None and hhi > HHI_LIMIT)
        or (industry_top is not None and industry_top > INDUSTRY_TOP_LIMIT)
    )
    return {
        "hhi": round(hhi, 4) if hhi is not None else None,
        "top1": round(top1, 4) if top1 is not None else None,
        "top_symbol": top_symbol,
        "industry_top": round(industry_top, 4) if industry_top is not None else None,
        "industry_top_name": industry_top_name,
        "concentrated": concentrated,
        "contrib": {key: round(value, 4) for key, value in contrib.items()},
        "by_industry": {key: round(value, 4) for key, value in by_industry.items()},
    }


def coverage(rows: Sequence[Dict[str, Any]], *,
             min_industries: int = MIN_INDUSTRIES,
             min_per_industry: int = MIN_PER_INDUSTRY) -> Dict[str, Any]:
    """Industry coverage of a multi-asset pool."""
    counts: Dict[str, int] = {}
    for row in rows or []:
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        industry = str(row.get("industry") or "未分类")
        counts[industry] = counts.get(industry, 0) + 1
    thin = {name: count for name, count in counts.items() if count < min_per_industry}
    ok = len([name for name, count in counts.items() if count >= min_per_industry]) >= min_industries
    return {
        "industries": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "industry_count": len(counts),
        "thin": thin,
        "ok": bool(ok),
        "min_industries": min_industries,
        "min_per_industry": min_per_industry,
    }


def equal_weight_equity(curves: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Average of normalised equity curves, aligned on the union of dates."""
    series: Dict[str, pd.Series] = {}
    for symbol, curve in (curves or {}).items():
        frame = _curve_frame(curve)
        if frame is None:
            continue
        values = frame.set_index("date")["equity"].astype(float)
        values = values[values > 0]
        if values.empty:
            continue
        series[str(symbol)] = values / float(values.iloc[0])
    if not series:
        return []
    wide = pd.DataFrame(series).sort_index().ffill()
    composite = wide.mean(axis=1, skipna=True).dropna()
    return [{"date": stamp.strftime("%Y-%m-%d"), "equity": float(value)}
            for stamp, value in composite.items()]


def multi_asset_check(
    rows: Sequence[Dict[str, Any]],
    *,
    min_industries: int = MIN_INDUSTRIES,
    min_per_industry: int = MIN_PER_INDUSTRY,
) -> Dict[str, Any]:
    """Combine coverage + concentration into the multi-asset verdict input."""
    items = [row for row in rows or [] if isinstance(row, dict) and row.get("symbol")]
    cover = coverage(items, min_industries=min_industries, min_per_industry=min_per_industry)
    conc = concentration(items)
    status = STATUS_OK
    if not any(_num(row.get("oos_return")) is not None for row in items):
        status = STATUS_INSUFFICIENT
    elif not cover["ok"] or conc["concentrated"] is None:
        status = STATUS_PARTIAL
    ok = bool(cover["ok"] and conc["concentrated"] is False)
    return {
        "status": status,
        "ok": ok,
        "coverage": cover,
        "concentration": conc,
        "assets": len(items),
        "schema_version": SCHEMA_VERSION,
        "note": "" if ok else _multi_note(cover, conc),
    }


def _multi_note(cover: Dict[str, Any], conc: Dict[str, Any]) -> str:
    notes: List[str] = []
    if not cover.get("ok"):
        notes.append("行业覆盖不足（需 >=%d 个行业、每行业 >=%d 只）"
                     % (cover.get("min_industries"), cover.get("min_per_industry")))
    if conc.get("concentrated"):
        notes.append("收益集中：top1=%s、HHI=%s" % (conc.get("top1"), conc.get("hhi")))
    return "；".join(notes)


def run_multi_asset(
    symbols: Sequence[str],
    run_one: Callable[[str], Optional[Dict[str, Any]]],
    *,
    industries: Optional[Dict[str, str]] = None,
    min_industries: int = MIN_INDUSTRIES,
    min_per_industry: int = MIN_PER_INDUSTRY,
) -> Dict[str, Any]:
    """Run one frozen parameter set across the pool and aggregate the evidence."""
    rows: List[Dict[str, Any]] = []
    curves: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []
    for symbol in symbols or []:
        code = str(symbol)
        try:
            report = run_one(code)
        except Exception as exc:  # a single broken symbol must not kill the pool
            errors.append({"symbol": code, "error": str(exc)})
            continue
        if not report or report.get("ok", True) is False or not report.get("metrics"):
            errors.append({"symbol": code, "error": "no metrics"})
            continue
        metrics = report.get("metrics") or {}
        rows.append({
            "symbol": code,
            "industry": (industries or {}).get(code) or "未分类",
            "oos_return": _num(metrics.get("total_return")),
            "sharpe": _num(metrics.get("sharpe")),
            "trades": metrics.get("trades"),
            "max_drawdown": _num(metrics.get("max_drawdown")),
        })
        curve = report.get("equity_curve")
        if curve:
            curves[code] = curve
    payload = multi_asset_check(rows, min_industries=min_industries,
                                min_per_industry=min_per_industry)
    payload["rows"] = rows
    payload["errors"] = errors
    payload["portfolio"] = equal_weight_equity(curves)
    return payload


# --------------------------------------------------------------------------- #
# sensitivity
# --------------------------------------------------------------------------- #
def cost_ladder(base_bps: float, multipliers: Sequence[float] = COST_MULTIPLIERS
                ) -> List[Dict[str, float]]:
    base = float(base_bps)
    return [{"multiplier": float(mult), "cost_bps": round(base * float(mult), 6)}
            for mult in multipliers]


def sensitivity_check(results: Sequence[Dict[str, Any]], *,
                      base_multiplier: float = 1.0,
                      decay_limit: float = SENSITIVITY_DECAY_LIMIT) -> Dict[str, Any]:
    """Turn per-cost backtest returns into a decay / collapse judgement."""
    rows: List[Dict[str, Any]] = []
    base_return: Optional[float] = None
    for row in results or []:
        if not isinstance(row, dict):
            continue
        mult = _num(row.get("multiplier"))
        ret = _num(row.get("total_return"))
        rows.append({"multiplier": mult,
                     "cost_bps": _num(row.get("cost_bps")),
                     "total_return": ret,
                     "trades": row.get("trades")})
        if mult is not None and abs(mult - base_multiplier) < 1e-9:
            base_return = ret
    if not rows or base_return is None:
        return {"status": STATUS_INSUFFICIENT, "ok": None, "rows": rows,
                "decay": None, "collapse": None, "breakeven_bps": None,
                "note": "缺少基准成本档位的收益"}

    stressed = [row for row in rows
                if row["multiplier"] is not None and row["multiplier"] > base_multiplier + 1e-9
                and row["total_return"] is not None]
    decay = None
    collapse = False
    collapse_at = None
    for row in stressed:
        ret = float(row["total_return"])
        drop = (base_return - ret) / max(abs(base_return), 0.02)
        at_half = abs(row["multiplier"] - 1.5) < 1e-9
        if at_half:
            decay = drop
        if ret < 0 or (at_half and drop > decay_limit):
            collapse = True
            if collapse_at is None:
                collapse_at = row["multiplier"]

    breakeven = None
    half = [row for row in stressed if abs(row["multiplier"] - 1.5) < 1e-9]
    if half and half[0]["cost_bps"] is not None and half[0]["total_return"] is not None:
        slope = (base_return - float(half[0]["total_return"])) / 0.5
        if slope > 0:
            breakeven = round(float(half[0]["cost_bps"]) + float(half[0]["total_return"]) / slope, 2)
    status = STATUS_OK if decay is not None else STATUS_PARTIAL
    return {
        "status": status,
        "ok": not collapse,
        "rows": rows,
        "decay": round(decay, 4) if decay is not None else None,
        "collapse": bool(collapse),
        "collapse_at": collapse_at,
        "breakeven_bps": breakeven,
        "decay_limit": decay_limit,
        "note": "" if not collapse else "成本上浮即崩塌，边缘不可实盘",
        "schema_version": SCHEMA_VERSION,
    }


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def summarise(payload: Optional[Dict[str, Any]]) -> str:
    data = payload if isinstance(payload, dict) else {}
    multi = data.get("multi_asset") or {}
    regime = data.get("regime") or {}
    sensitivity = data.get("sensitivity") or {}
    bits = []
    if multi:
        bits.append("多资产 %s（%d 只）" % ("通过" if multi.get("ok") else "不通过",
                                        len(multi.get("rows") or [])))
    if regime:
        bits.append("赚钱环境 %s/%d" % (regime.get("profitable_regimes"), len(REGIME_ORDER)))
    if sensitivity:
        bits.append("成本 x1.5 收益缩水 %s" % (sensitivity.get("decay"),))
    return "｜".join(bits)
