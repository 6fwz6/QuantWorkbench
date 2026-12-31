# -*- coding: utf-8 -*-
"""Pairwise Pearson correlation for local strict-PIT daily caches.

Read-only by design: only local none caches are read, no network, no cache
writes, no backtest, no orders. The result is a diagnostic of historical
co-movement, not a recommendation.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import data  # noqa: E402

MIN_SYMBOLS = 2
MAX_SYMBOLS = 4
WINDOW_DAYS = 120
MIN_OVERLAP_DAYS = 30

HIGH_THRESHOLD = 0.8
MEDIUM_THRESHOLD = 0.5


class CorrelationError(RuntimeError):
    """Raised when a correlation request cannot be evaluated."""


class InsufficientOverlap(CorrelationError):
    """Raised when the common return history is shorter than 30 days."""

    def __init__(self, message: str, overlap_days: int = 0) -> None:
        super().__init__(message)
        self.overlap_days = int(overlap_days)


def classify_correlation(value: float) -> Dict[str, str]:
    """Classify one Pearson coefficient using the product thresholds."""
    r = float(value)
    if r > HIGH_THRESHOLD:
        return {
            "level": "high",
            "label": "高度重合",
            "conclusion": "高度重合！买了A等于买了B，建议只选其一。",
        }
    if r >= MEDIUM_THRESHOLD:
        return {
            "level": "medium",
            "label": "中度相关",
            "conclusion": "中度相关，同涨同跌概率较大，注意控制总仓位。",
        }
    return {
        "level": "low",
        "label": "低相关",
        "conclusion": "低相关，具备分散配置价值。",
    }


def _validate_symbols(
    symbols: Optional[Sequence[str]],
    max_symbols: Optional[int] = MAX_SYMBOLS,
) -> List[str]:
    """Validate unique symbols that all have a local none cache.

    max_symbols=None removes the 2..4 ceiling used by compute_correlation while
    keeping the duplicate and missing-cache checks unchanged.
    """
    if not symbols:
        raise CorrelationError("至少选择 2 只标的。")
    out: List[str] = []
    for raw in symbols:
        symbol = str(raw).strip()
        if symbol and symbol not in out:
            out.append(symbol)
    if len(out) != len([str(x).strip() for x in symbols if str(x).strip()]):
        raise CorrelationError("同一标的不能重复选择。")
    if len(out) < MIN_SYMBOLS:
        raise CorrelationError("至少选择 2 只标的。")
    limit = None if max_symbols is None else int(max_symbols)
    if limit is not None and len(out) > limit:
        raise CorrelationError("最多选择 %d 只标的。" % limit)
    for symbol in out:
        if not data.cache_exists(symbol, "none"):
            raise CorrelationError("标的 %s 没有 none（未复权）回测缓存。" % symbol)
    return out


def validate_selection(symbols: Optional[Sequence[str]]) -> List[str]:
    """Validate 2..4 unique symbols, all with a local none cache."""
    return _validate_symbols(symbols, MAX_SYMBOLS)


def _display_name(symbol: str) -> str:
    name = str(data.symbol_name(symbol, "none") or "").strip()
    if not name or name == symbol:
        name = str(data.symbol_name(symbol, "qfq") or "").strip()
    return name if name and name != symbol else symbol


def _return_series(symbol: str, as_of: str) -> pd.Series:
    """Daily close-to-close returns from the local none cache, PIT gated."""
    frame = data.load_bars(
        symbol,
        start="1990-01-01",
        end=as_of,
        as_of=as_of,
        adjust="none",
    )
    if len(frame) < 2:
        raise CorrelationError("标的 %s 的本地数据少于 2 根，无法计算收益率。" % symbol)
    frame = frame[["date", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].duplicated().any():
        raise CorrelationError("标的 %s 的本地缓存存在重复交易日。" % symbol)
    frame = frame.sort_values("date")
    close = pd.to_numeric(frame["close"], errors="coerce")
    returns = close.pct_change()
    out = pd.Series(
        returns.to_numpy(),
        index=pd.DatetimeIndex(frame["date"]),
        name=symbol,
        dtype="float64",
    ).dropna()
    if len(out) == 0:
        raise CorrelationError("标的 %s 没有可用的日收益率。" % symbol)
    if not out.map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all():
        raise CorrelationError("标的 %s 的日收益率含无效值。" % symbol)
    return out


def _build_frame(
    symbols: Optional[Sequence[str]],
    as_of: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
    max_symbols: Optional[int] = MAX_SYMBOLS,
) -> tuple:
    """Return (returns DataFrame, metadata) over the common overlap period.

    Returns are computed per symbol first, then aligned on common dates. The
    most recent window_days common returns are used. A common overlap of
    fewer than 30 returns is rejected rather than padded.

    max_symbols=None allows any N >= 2 for compute_correlation_all.
    """
    selected = _validate_symbols(symbols, max_symbols)
    window_days = int(window_days)
    if window_days < MIN_OVERLAP_DAYS:
        raise CorrelationError("window_days must be at least %d." % MIN_OVERLAP_DAYS)
    requested = (
        pd.Timestamp(as_of).normalize()
        if as_of
        else pd.Timestamp(date.today()).normalize()
    )
    as_of_s = requested.strftime("%Y-%m-%d")

    series: Dict[str, pd.Series] = {}
    for symbol in selected:
        series[symbol] = _return_series(symbol, as_of_s)

    common = series[selected[0]].index
    for symbol in selected[1:]:
        common = common.intersection(series[symbol].index)
    common = pd.DatetimeIndex(sorted(common))
    raw_overlap = len(common)
    if raw_overlap < MIN_OVERLAP_DAYS:
        raise InsufficientOverlap(
            "所选标的共同重叠的日收益率只有 %d 天（至少需要 %d 天）。"
            % (raw_overlap, MIN_OVERLAP_DAYS),
            overlap_days=raw_overlap,
        )

    used = common[-window_days:]
    frame = pd.DataFrame(
        {symbol: series[symbol].reindex(used).to_numpy() for symbol in selected},
        index=used,
    )
    if frame.isna().any().any():
        raise CorrelationError("共同重叠期存在缺失收益率，拒绝插值或填充。")
    if len(frame) < MIN_OVERLAP_DAYS:
        raise InsufficientOverlap(
            "所选标的共同重叠的日收益率只有 %d 天（至少需要 %d 天）。"
            % (len(frame), MIN_OVERLAP_DAYS),
            overlap_days=len(frame),
        )

    meta = {
        "symbols": selected,
        "names": {symbol: _display_name(symbol) for symbol in selected},
        "as_of": as_of_s,
        "period_start": used[0].strftime("%Y-%m-%d"),
        "period_end": used[-1].strftime("%Y-%m-%d"),
        "raw_overlap_days": int(raw_overlap),
        "overlap_days": int(len(frame)),
        "window_days": int(window_days),
        "method": "Pearson correlation of daily close-to-close pct_change",
        "cache": "none",
    }
    return frame.reset_index(drop=True), meta


def build_return_frame(
    symbols: Optional[Sequence[str]],
    as_of: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
) -> tuple:
    """Return (returns DataFrame, metadata) over the common overlap period."""
    return _build_frame(
        symbols, as_of=as_of, window_days=window_days, max_symbols=MAX_SYMBOLS
    )


def correlation_from_returns(
    returns: pd.DataFrame,
    names: Optional[Dict[str, str]] = None,
    max_symbols: Optional[int] = MAX_SYMBOLS,
) -> Dict[str, Any]:
    """Compute a correlation matrix from a returns frame.

    The 2..4 public limit is kept when max_symbols stays at its default;
    compute_correlation_all passes None to accept any N >= 2.
    """
    if not isinstance(returns, pd.DataFrame):
        raise CorrelationError("returns must be a pandas DataFrame.")
    symbols = [str(x) for x in returns.columns]
    if len(symbols) < MIN_SYMBOLS:
        raise CorrelationError("只能计算 2 到 %d 只标的的相关性。" % MAX_SYMBOLS)
    if max_symbols is not None and len(symbols) > int(max_symbols):
        raise CorrelationError(
            "只能计算 2 到 %d 只标的的相关性。" % int(max_symbols)
        )
    if len(set(symbols)) != len(symbols):
        raise CorrelationError("标的列名不能重复。")
    if len(returns) < MIN_OVERLAP_DAYS:
        raise InsufficientOverlap(
            "数据不足，无法计算：样本只有 %d 天（至少需要 %d 天）。"
            % (len(returns), MIN_OVERLAP_DAYS),
            overlap_days=len(returns),
        )
    if returns.isna().any().any():
        raise CorrelationError("收益率含缺失值，拒绝插值或填充。")
    numeric = returns.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise CorrelationError("收益率含非数值。")
    for symbol in symbols:
        if float(numeric[symbol].std(ddof=1)) == 0.0:
            raise CorrelationError("标的 %s 的收益率没有波动，无法计算相关系数。" % symbol)

    matrix = numeric.corr(method="pearson")
    if matrix.isna().any().any():
        raise CorrelationError("相关系数矩阵含无效值。")

    name_map = {s: str((names or {}).get(s) or s) for s in symbols}
    pairs: List[Dict[str, Any]] = []
    for i, a in enumerate(symbols):
        for b in symbols[i + 1:]:
            r = float(matrix.loc[a, b])
            cls = classify_correlation(r)
            if cls["level"] == "high":
                conclusion = "高度重合！买了%s等于%s，建议只选其一。" % (
                    name_map[a],
                    name_map[b],
                )
            else:
                conclusion = cls["conclusion"]
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "name_a": name_map[a],
                    "name_b": name_map[b],
                    "r": r,
                    "level": cls["level"],
                    "label": cls["label"],
                    "conclusion": conclusion,
                }
            )

    max_pair = max(pairs, key=lambda p: p["r"])
    if max_pair["level"] == "high":
        overall = {
            "level": "high",
            "label": "存在高度重合",
            "conclusion": "所选标的存在高度重合，建议只保留一只或显著降低总仓位。",
        }
    elif max_pair["level"] == "medium":
        overall = {
            "level": "medium",
            "label": "存在中度相关",
            "conclusion": "所选标的中度相关，同涨同跌概率较大，注意控制总仓位。",
        }
    else:
        overall = {
            "level": "low",
            "label": "低相关",
            "conclusion": "所选标的低相关，具备分散配置价值。",
        }

    return {
        "symbols": symbols,
        "names": name_map,
        "matrix": [[float(matrix.loc[a, b]) for b in symbols] for a in symbols],
        "pairs": pairs,
        "max_pair": max_pair,
        "overall": overall,
        "overlap_days": int(len(returns)),
    }


def _run_correlation(
    symbols: Optional[Sequence[str]],
    as_of: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
    max_symbols: Optional[int] = MAX_SYMBOLS,
) -> Dict[str, Any]:
    """Shared pipeline: build frame -> matrix -> PIT data_refs."""
    frame, meta = _build_frame(
        symbols, as_of=as_of, window_days=window_days, max_symbols=max_symbols
    )
    result = correlation_from_returns(
        frame, names=meta["names"], max_symbols=max_symbols
    )
    refs: Dict[str, Dict[str, Any]] = {}
    for symbol in meta["symbols"]:
        snap = data.snapshot(
            symbol,
            meta["period_start"],
            meta["period_end"],
            as_of=meta["as_of"],
            adjust="none",
        )
        audit = snap["audit"]
        if not audit.get("pit_ok") or int(audit.get("lookahead_rows") or 0) != 0:
            raise CorrelationError("标的 %s 的 PIT 审计未通过，拒绝计算。" % symbol)
        refs[symbol] = {
            "symbol": symbol,
            "name": snap.get("name") or meta["names"][symbol],
            "data_ref": snap["data_ref"],
            "rows": int(snap.get("rows") or 0),
            "first_bar": audit.get("first_bar"),
            "last_bar": audit.get("last_bar"),
            "pit_ok": bool(audit.get("pit_ok")),
            "pit_strict": bool(audit.get("pit_strict")),
            "lookahead_rows": int(audit.get("lookahead_rows") or 0),
            "frame_sha1_10": audit.get("frame_sha1_10"),
        }
    result.update(meta)
    result.update(
        {
            "ok": True,
            "data_refs": refs,
            "note": (
                "只读本地 none（未复权、严格 PIT）日线缓存；不联网、不写缓存、"
                "不下单。相关系数只描述历史共同波动，不代表未来，也不构成投资建议。"
            ),
        }
    )
    return result


def compute_correlation(
    symbols: Optional[Sequence[str]],
    as_of: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
) -> Dict[str, Any]:
    """Load local none returns, compute the 2..4 matrix, attach PIT data_refs."""
    return _run_correlation(
        symbols, as_of=as_of, window_days=window_days, max_symbols=MAX_SYMBOLS
    )


def compute_correlation_all(
    symbols: Optional[Sequence[str]],
    as_of: Optional[str] = None,
    window_days: int = WINDOW_DAYS,
) -> Dict[str, Any]:
    """Compute the full pairwise matrix for any N >= 2 cached symbols.

    Unlike compute_correlation this has no 2..4 ceiling: every pair of the
    selected holdings is reported, so a whole portfolio can be checked at once.
    The result keys are identical to compute_correlation (symbols, names,
    matrix, pairs, max_pair, overall, overlap_days, data_refs, ok, note) and the
    same HIGH_THRESHOLD=0.8 classification is applied to every pair.
    """
    return _run_correlation(
        symbols, as_of=as_of, window_days=window_days, max_symbols=None
    )
