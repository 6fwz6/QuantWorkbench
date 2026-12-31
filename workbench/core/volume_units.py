# -*- coding: utf-8 -*-
"""In-memory volume-unit repair for legacy A-share cache rows.

The original importer wrote some rows in "lots" (100 shares) and some rows in
"shares".  That is a display/liquidity problem, not a price problem, but a
100x volume error can defeat a zero-volume filter.  This module repairs only a
DataFrame copy.  It never writes the cache CSV, so the byte-level data_ref /
sha audit of the raw file remains valid.

Policy
------
The legacy normalizer below (normalize_volume) is kept for callers that still
operate on un-declared frames.  New code should use the declared-unit path:

- Every cache meta file declares volume_unit / volume_unit_factor; the stored
  volume multiplied by UNIT_FACTORS[unit] * factor equals shares.
- to_declared_shares() applies that declaration and never guesses.  When the
  declaration is missing it either raises (strict=True) or annotates the frame
  as undeclared (strict=False) so the caller can fail closed / surface it.
- A one-off migration script backfills the declaration and cleans the rows that
  were stored 100x too large (scripts/clean_volume_units.py).

Legacy normalizer policy (superseded for declared cache reads): compare the
same bar's turnover with raw volume × close. Repair clear lots only; missing
or ambiguous evidence leaves that row unchanged. Trailing audit statistics do
not influence the correction. An appended bar cannot rewrite earlier volume.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

FACTOR = 100.0
TAIL_ROWS = 60
SHARE_RATIO_MAX = 5.0
LOT_RATIO_MIN = 20.0
LOT_RATIO_MAX = FACTOR * SHARE_RATIO_MAX

# Declared volume units.  "stored volume * UNIT_FACTORS[unit] * factor == shares".
UNIT_SHARES = "shares"                          # cache stores shares
UNIT_LOTS = "lots"                              # cache stores lots (100 shares)
UNIT_SHARES_X100_LEGACY = "shares_x100_legacy"  # shares stored 100x too large
UNIT_LOTS_100_SHARES_LEGACY = "lots_100_shares_legacy"  # lots stored 100x too small

UNIT_FACTORS = {
    UNIT_SHARES: 1.0,
    UNIT_LOTS: 100.0,
    UNIT_SHARES_X100_LEGACY: 0.01,
    UNIT_LOTS_100_SHARES_LEGACY: 100.0,
}


class UndeclaredVolumeUnit(RuntimeError):
    """Raised when a cache meta file has no usable volume_unit declaration."""

    def __init__(self, message: str, *, meta: Any = None) -> None:
        super().__init__(message)
        self.meta = meta


def _info(**kwargs: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "applied": False,
        "tail_rows": 0,
        "tail_median_ratio": None,
        "tail_unit": "unknown",
        "factor": FACTOR,
        "fixed_rows": 0,
        "fixed_dates": [],
        "policy": "none",
    }
    base.update(kwargs)
    return base


def normalize_volume(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return (normalized copy, audit info); never mutates the input frame."""
    if frame is None or len(frame) == 0 or "volume" not in frame.columns:
        return frame, _info(reason="no_volume")

    work = frame.copy(deep=True)
    volume = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0).astype(float)
    if not (volume > 0).any():
        return work, _info(reason="no_positive_volume")

    if "amount" in work.columns and "close" in work.columns:
        amount = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0).astype(float)
        close = pd.to_numeric(work["close"], errors="coerce").fillna(0.0).astype(float)
        valid = (amount > 0) & (volume > 0) & (close > 0)
        ratio = amount / (volume * close)
    else:
        valid = pd.Series(False, index=work.index)
        ratio = pd.Series(0.0, index=work.index)

    valid_tail = ratio[valid].tail(TAIL_ROWS)
    tail_n = int(len(valid_tail))
    tail_median = float(valid_tail.median()) if tail_n else None

    if tail_n >= 2 and tail_median is not None and tail_median > LOT_RATIO_MIN:
        tail_unit = "lots"
    elif tail_n >= 2 and tail_median is not None and tail_median <= SHARE_RATIO_MAX:
        tail_unit = "shares"
    else:
        tail_unit = "unknown"

    # Keep the upper bound within the share band after conversion, so the
    # transformation is idempotent even if a legacy frame is handed back in.
    target = valid & ratio.gt(LOT_RATIO_MIN) & ratio.le(LOT_RATIO_MAX)
    fixed = int(target.sum())
    if fixed:
        work.loc[target, "volume"] = (volume[target] * FACTOR).round(0)
        dates = []
        if "date" in work.columns:
            dates = pd.to_datetime(work.loc[target, "date"].head(20), errors="coerce").dropna().dt.strftime("%Y-%m-%d").tolist()
        return work, _info(
            applied=True,
            tail_rows=tail_n,
            tail_median_ratio=round(tail_median, 4) if tail_median is not None else None,
            tail_unit=tail_unit,
            fixed_rows=fixed,
            fixed_dates=dates,
            policy="same_bar_turnover_x100",
        )

    return work, _info(
        tail_rows=tail_n,
        tail_median_ratio=round(tail_median, 4) if tail_median is not None else None,
        tail_unit=tail_unit,
        policy="no_change",
    )


def declared_unit(meta: Any) -> Dict[str, Any]:
    """Read a cache meta dict and turn its volume declaration into a ratio.

    The returned mapping always carries "declared".  "multiplier" is defined
    only when declared is True: stored volume * multiplier == shares.
    """
    meta = meta if isinstance(meta, dict) else {}
    unit = meta.get("volume_unit")
    if not isinstance(unit, str) or unit not in UNIT_FACTORS:
        return {
            "declared": False,
            "unit": unit if isinstance(unit, str) else None,
            "factor": None,
            "multiplier": None,
            "policy": "undeclared",
            "reason": "cache meta 未声明 volume_unit（或取值非法），拒绝猜测量纲",
        }
    factor_raw = meta.get("volume_unit_factor", 1.0)
    try:
        factor = float(factor_raw if factor_raw is not None else 1.0)
    except (TypeError, ValueError):
        factor = None
    if factor is None or factor <= 0 or factor != factor or factor in (float("inf"), float("-inf")):
        return {
            "declared": False,
            "unit": unit,
            "factor": None,
            "multiplier": None,
            "policy": "undeclared",
            "reason": "cache meta 的 volume_unit_factor 非正或非有限，拒绝猜测量纲",
        }
    return {
        "declared": True,
        "unit": unit,
        "factor": factor,
        "multiplier": float(UNIT_FACTORS[unit] * factor),
        "policy": "declared_meta",
        "reason": "",
    }


def to_declared_shares(
    frame: pd.DataFrame,
    meta: Any,
    *,
    strict: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert a raw cache frame to shares according to its meta declaration.

    strict=True raises UndeclaredVolumeUnit when the declaration is missing;
    strict=False returns the frame untouched with policy "undeclared_annotated"
    so the caller can surface the gap instead of guessing.
    """
    decl = declared_unit(meta)
    if not decl["declared"]:
        if strict:
            raise UndeclaredVolumeUnit(decl["reason"], meta=meta)
        info = _info(
            applied=False,
            declared=False,
            unit=None,
            factor=None,
            multiplier=None,
            policy="undeclared_annotated",
            reason=decl["reason"],
        )
        return frame, info

    multiplier = float(decl["multiplier"])
    info = _info(
        applied=multiplier != 1.0,
        declared=True,
        unit=decl["unit"],
        factor=decl["factor"],
        multiplier=multiplier,
        policy="declared_meta",
        reason="",
    )
    if frame is None or len(frame) == 0 or "volume" not in frame.columns:
        info["policy"] = "declared_meta_no_rows"
        return frame, info
    work = frame.copy(deep=True)
    volume = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0).astype(float)
    if multiplier != 1.0:
        work["volume"] = (volume * multiplier).round(0)
        info["fixed_rows"] = int(len(work))
        if "date" in work.columns:
            info["fixed_dates"] = [
                pd.Timestamp(x).strftime("%Y-%m-%d")
                for x in work["date"].head(20)
            ]
    else:
        work["volume"] = volume
    info["factor"] = decl["factor"]
    info["multiplier"] = multiplier
    return work, info


def apply_to_attrs(frame: pd.DataFrame, info: Dict[str, Any]) -> pd.DataFrame:
    """Convenience: attach the audit info to a returned DataFrame."""
    try:
        frame.attrs["volume_normalization"] = info
    except Exception:
        pass
    return frame
