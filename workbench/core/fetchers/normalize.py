# -*- coding: utf-8 -*-
"""Canonical DataFrame helpers shared by the source adapters."""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

from .base import DataSourceError

CANONICAL_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]


def normalize_frame(df: pd.DataFrame, *, symbol: str, source: str,
                    start: str, end: str) -> pd.DataFrame:
    """Return the canonical frame, dropping unusable rows but never inventing one."""
    if df is None or len(df) == 0:
        raise DataSourceError(source, "empty payload for %s" % symbol)
    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    missing = [c for c in ("date", "open", "high", "low", "close", "volume") if c not in work.columns]
    if missing:
        raise DataSourceError(source, "missing columns %s for %s" % (",".join(missing), symbol))
    if "amount" not in work.columns:
        work["amount"] = pd.NA

    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    before = len(work)
    work = work.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    work = work[(work["close"] > 0) & (work["open"] > 0)
                & (work["high"] > 0) & (work["low"] > 0)
                & (work["volume"] >= 0)]
    start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    work = work[(work["date"] >= start_ts) & (work["date"] <= end_ts)]
    if len(work) == 0:
        raise DataSourceError(
            source, "no usable rows inside %s..%s for %s (raw rows=%d)"
            % (start, end, symbol, before),
        )
    work = (work.sort_values("date").drop_duplicates("date", keep="last")
            .reset_index(drop=True))
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    # A negative amount is a provider defect; keep it missing so the fallback
    # chain can fill it from a real amount source rather than using a bad value.
    work.loc[work["amount"] < 0, "amount"] = pd.NA
    return work[CANONICAL_COLUMNS]


def to_cache_frame(frame: pd.DataFrame, volume_scale: float = 100.0) -> pd.DataFrame:
    """Convert a bars frame to the cache contract.

    External providers hand us volume in lots (100 shares); the cache stores
    shares.  DuckDB already stores shares, so callers must pass
    ``volume_scale=1.0`` for a local warehouse frame.
    """
    out = frame.copy()
    out["volume"] = (
        pd.to_numeric(out["volume"], errors="coerce").astype(float)
        * float(volume_scale)
    )
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").astype(float)
    out["pct_chg"] = (out["close"].astype(float).pct_change() * 100.0).fillna(0.0).round(4)
    return out[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]


def merge_amounts(frame: pd.DataFrame, amounts: dict,
                  source: str, require_all: bool = True) -> pd.DataFrame:
    """Join a date->amount map into the frame; refuse to estimate a missing row."""
    out = frame.copy()
    keys = out["date"].dt.strftime("%Y-%m-%d")
    values = [amounts.get(k) for k in keys]
    missing = [k for k, v in zip(keys, values) if v is None or pd.isna(v)]
    if missing and require_all:
        raise DataSourceError(
            source,
            "amount missing for %d/%d dates (first: %s); refusing to estimate"
            % (len(missing), len(out), missing[0]),
        )
    out["amount"] = pd.to_numeric(pd.Series(values, index=out.index), errors="coerce")
    return out


def amount_embedded(frame: pd.DataFrame) -> bool:
    if "amount" not in frame.columns or len(frame) == 0:
        return False
    amount = pd.to_numeric(frame["amount"], errors="coerce")
    return bool((amount.fillna(0) > 0).all())


def first_last(frame: pd.DataFrame) -> tuple[str, str]:
    if len(frame) == 0:
        return "", ""
    return (pd.Timestamp(frame["date"].min()).strftime("%Y-%m-%d"),
            pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d"))
