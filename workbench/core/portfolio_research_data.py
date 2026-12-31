"""Shared, auditable market-data sample for the portfolio research page."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
import math
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from workbench.core import capacity, hrp, stress

GetBars = Callable[..., pd.DataFrame]
ADV_WINDOW = 20


@dataclass(frozen=True)
class ResearchSample:
    sample_id: str
    requested_symbols: tuple[str, ...]
    requested_period: tuple[str, str]
    source: str
    returns: pd.DataFrame
    excluded: dict[str, str]
    unaligned_dates: int
    adv: dict[str, float]
    adv_sources: dict[str, str]
    adv_period: tuple[str, str] | None
    benchmark_symbol: str = ""
    benchmark_label: str = ""
    benchmark_returns: pd.Series | None = None
    benchmark_source: str = ""
    benchmark_error: str = ""

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self.returns.columns)

    @property
    def actual_period(self) -> tuple[str, str] | None:
        if self.returns.empty:
            return None
        first, last = self.returns.index[[0, -1]]
        return first.date().isoformat(), last.date().isoformat()

    @property
    def proxy_symbol(self) -> str | None:
        return self.symbols[0] if self.symbols else None

    def provenance(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "requested_symbols": list(self.requested_symbols),
            "requested_period": list(self.requested_period),
            "period": list(self.actual_period or ()),
            "symbols": list(self.symbols),
            "observations": len(self.returns),
            "excluded_symbols": dict(self.excluded),
            "unaligned_dates": self.unaligned_dates,
            "proxy_benchmark": self.proxy_symbol,
            "benchmark_type": "first_available_constituent",
            "adv_period": list(self.adv_period or ()),
            "adv_sources": dict(self.adv_sources),
            "adv_missing": [symbol for symbol in self.symbols if symbol not in self.adv],
            "benchmark": {
                "symbol": self.benchmark_symbol,
                "label": self.benchmark_label,
                "source": self.benchmark_source,
                "type": "index_or_etf_local_daily",
                "observations": int(self.benchmark_returns.count()) if self.benchmark_returns is not None else 0,
                "error": self.benchmark_error,
            },
        }


def _price_frame(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = bars.reindex(columns=["date", "close", "amount", "volume"]).copy()
    days = pd.to_datetime(frame.pop("date"), errors="coerce")
    frame.index = pd.DatetimeIndex(days).tz_localize(None).normalize()
    frame = frame.loc[frame.index.notna() & (frame.index >= start) & (frame.index <= end)]
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    for column in frame:
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.gt(0) if column == "close" else values.ge(0)
        frame[column] = values.where(np.isfinite(values) & valid)
    return frame


def _aligned_adv(bars: pd.DataFrame) -> tuple[float, str] | None:
    """Use a complete amount window, or a complete close × volume window."""
    if len(bars) < ADV_WINDOW:
        return None
    if bars["amount"].isna().any():
        bars = bars.drop(columns="amount")
    if bars["volume"].isna().any():
        bars = bars.drop(columns="volume")
    try:
        detail = capacity.liquidity(bars, window=ADV_WINDOW)
    except ValueError:
        return None
    adv = float(detail["adv_amount"])
    return (adv, detail["source"]) if math.isfinite(adv) and adv > 0 else None


def load_sample(
    symbols: Sequence[str], start: str | date, end: str | date, *, get_bars: GetBars | None = None,
    benchmark: str | None = None, benchmark_label: str = "",
) -> ResearchSample:
    """Read each symbol once; retain only matching daily close-to-close intervals.

    Compute returns on the union of observed dates *before* dropping any row.
    Otherwise, a missing bar could silently become a zero or a multi-day return.
    ADV uses the last 20 retained return dates, from the very same bar reads.
    """
    period = (str(start), str(end))
    start_day, end_day = map(date.fromisoformat, period)
    if start_day >= end_day:
        raise ValueError("开始日期须早于结束日期。")
    start_ts, end_ts = pd.Timestamp(start_day), pd.Timestamp(end_day)
    requested = tuple(dict.fromkeys(symbol.strip() for symbol in symbols if symbol.strip()))
    source = "注入的日线行情"
    if get_bars is None:
        from workbench.core import bar_reader
        get_bars = bar_reader.market_bars
        source = "本地 DuckDB（不复权日线）"

    frames: dict[str, pd.DataFrame] = {}
    excluded: dict[str, str] = {}
    for symbol in requested:
        try:
            bars = get_bars(symbol, *period, as_of=period[1])
        except Exception as exc:  # noqa: BLE001 - report a per-symbol read failure
            excluded[symbol] = "行情读取失败（%s）" % type(exc).__name__
            continue
        if bars is None or bars.empty:
            excluded[symbol] = "所选区间无本地日线"
            continue
        if not {"date", "close"}.issubset(bars.columns):
            excluded[symbol] = "行情缺少日期或收盘价"
            continue
        frame = _price_frame(bars, start_ts, end_ts)
        valid_count = int(frame["close"].count())
        if valid_count < hrp.MIN_OBS + 1:
            excluded[symbol] = f"有效收盘价仅 {valid_count} 条（至少需 {hrp.MIN_OBS + 1} 条）"
            continue
        frames[symbol] = frame

    closes = pd.DataFrame({symbol: frame["close"] for symbol, frame in frames.items()}).sort_index()
    daily_returns = closes.div(closes.shift()).sub(1.0).iloc[1:]
    returns = daily_returns.where(np.isfinite(daily_returns)).dropna(how="any")
    adv: dict[str, float] = {}
    adv_sources: dict[str, str] = {}
    adv_days = returns.index[-ADV_WINDOW:]
    adv_period = None
    if len(adv_days) == ADV_WINDOW:
        adv_period = (adv_days[0].date().isoformat(), adv_days[-1].date().isoformat())
        for symbol, frame in frames.items():
            detail = _aligned_adv(frame.loc[adv_days])
            if detail is not None:
                adv[symbol], adv_sources[symbol] = detail
    bench_symbol = str(benchmark or "").strip()
    bench_series = None
    bench_source = ""
    bench_error = ""
    if bench_symbol:
        bench_source = source
        if bench_symbol in requested:
            bench_error = "基准与纳入标的重复，不能代表市场基准。"
        else:
            try:
                bench_bars = get_bars(bench_symbol, *period, as_of=period[1])
            except Exception as exc:  # noqa: BLE001 - a benchmark must not break the sample
                bench_error = "基准读取失败（%s）" % type(exc).__name__
            else:
                if bench_bars is None or bench_bars.empty or not {"date", "close"}.issubset(bench_bars.columns):
                    bench_error = "基准在所选区间无本地日线或缺少收盘价"
                else:
                    bench_frame = _price_frame(bench_bars, start_ts, end_ts)
                    # Match both endpoints, not just the return's label. Do not
                    # shift over a missing quote on the benchmark's own calendar.
                    bench_close = bench_frame["close"].reindex(closes.index)
                    bench_daily = bench_close.div(bench_close.shift()).sub(1.0)
                    aligned = bench_daily.reindex(returns.index)
                    missing = int((~np.isfinite(aligned)).sum())
                    if not len(returns):
                        bench_error = "组合无共同日收益，基准不能对齐"
                    elif missing:
                        bench_error = "基准在 %d 个组合收益区间缺起点或终点收盘价，未纳入对比" % missing
                    else:
                        bench_series = aligned.astype(float)
    return ResearchSample(
        uuid4().hex, requested, period, source, returns, excluded, len(daily_returns) - len(returns),
        adv, adv_sources, adv_period, bench_symbol, str(benchmark_label or bench_symbol), bench_series,
        bench_source, bench_error,
    )


def effective_cap(requested_cap: float, n_assets: int) -> float:
    """Describe, without modifying, the existing HRP cap fallback."""
    if not n_assets or (requested_cap > 0 and requested_cap * n_assets >= 1.0 - 1e-12):
        return requested_cap
    return 1.0 / n_assets


def benchmark_stats(sample: ResearchSample) -> dict[str, Any]:
    """Same-period cumulative return of the optional index/ETF benchmark."""
    series = sample.benchmark_returns
    if series is None or series.empty:
        return {
            "available": False, "symbol": sample.benchmark_symbol, "label": sample.benchmark_label,
            "reason": sample.benchmark_error or "未提供基准",
        }
    return {
        "available": True, "symbol": sample.benchmark_symbol, "label": sample.benchmark_label,
        "source": sample.benchmark_source, "observations": int(series.count()),
        "start": series.index[0].date().isoformat(), "end": series.index[-1].date().isoformat(),
        "cumulative": float((1.0 + series).prod() - 1.0),
    }


def portfolio_cumulative(sample: ResearchSample, weights: dict[str, float]) -> tuple[float, int]:
    """Same-period cumulative return for one weight set; never annualises."""
    if set(weights) != set(sample.symbols):
        raise ValueError("权重标的与样本不一致，请重新计算权重。")
    w = pd.Series(weights, dtype=float).reindex(sample.symbols)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("权重必须是有限非负数。")
    if not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("权重合计必须为 1。")
    daily = sample.returns.to_numpy(dtype=float) @ w.to_numpy(dtype=float)
    return float(np.prod(1.0 + daily) - 1.0), int(len(daily))


def compare(sample: ResearchSample, *, max_weight: float) -> dict[str, Any]:
    if len(sample.symbols) < 2:
        raise ValueError("可用标的不足 2 只。")
    if len(sample.returns) < hrp.MIN_OBS:
        raise ValueError(f"共同日收益仅 {len(sample.returns)} 条，至少需要 {hrp.MIN_OBS} 条；请扩大区间或更换标的。")
    return hrp.compare(sample.returns, max_weight=max_weight)


def run_stress(
    sample: ResearchSample, weights: dict[str, float], *, portfolio_value: float,
) -> dict[str, Any]:
    """Keep the model intact; disclose the local proxy and liquidity coverage."""
    expected = set(sample.symbols)
    if set(weights) != expected or sample.proxy_symbol is None:
        raise ValueError("权重标的与 HRP 样本不一致，请重新计算权重。")
    w = pd.Series(weights, dtype=float).reindex(sample.symbols)
    if not np.isfinite(w).all() or (w < 0).any() or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("权重必须非负且合计 100%，请重新计算权重。")
    proxy = sample.returns[sample.proxy_symbol]
    held = [symbol for symbol in sample.symbols if w[symbol] > 0]
    held_adv = {symbol: sample.adv[symbol] for symbol in held if symbol in sample.adv}
    missing_adv = [symbol for symbol in held if symbol not in held_adv]
    result = stress.run(w, sample.returns, portfolio_value=portfolio_value, bench=proxy, adv=held_adv)
    proxy_is_flat = float(proxy.var(ddof=0)) <= 1e-18
    for row in result["rows"]:
        if row["kind"] == "market":
            row["scenario"] = row["scenario"].replace("指数", f"代理基准 {sample.proxy_symbol}", 1)
            row["note"] = "按同样本日收益估计 β，再将代理标的冲击传导到组合；并非市场指数。"
            if proxy_is_flat:
                row["note"] += " 代理波动不足，按模型回退，β 取 1。"
        elif row["kind"] == "historical":
            row["note"] = row["note"].split("；")[0].replace("基准", "代理基准") + "；用本次权重回放历史日收益。"
        elif row["kind"] == "liquidity" and missing_adv:
            row["scenario"] += "（仅有 ADV 的持仓）"
            row["note"] += "；未计入缺 ADV 的持仓：" + "、".join(missing_adv)
    result["missing_adv"] = missing_adv
    return result
