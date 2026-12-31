# -*- coding: utf-8 -*-
"""Display-side orientation for index-futures basis.

The upstream services quote ``close_basis = spot - futures`` (positive means
the futures trade at a discount).  Readers kept reading a positive number as
"premium", so every table/chart in this app now quotes the opposite
oriented value, ``futures - spot``: negative = 期货贴水, positive = 期货升水.
That makes the sign agree with the 贴水/升水 label without touching the raw
fields used by risk logic (they always take magnitudes).

The conversion lives here so the prompt, the macro cards and the futures page
cannot drift apart again.
"""
from __future__ import annotations

from typing import Any, Optional


HEADER_POINTS = "基差（期货−现货，点）"
HEADER_RATE = "基差率（期货−现货）"
NOTE = "基差口径：期货−现货；负值=期货贴水，正值=期货升水（数据源为现货−期货，展示已取反）。"

_STATE = {"贴水": "期货贴水", "升水": "期货升水", "平水": "平水"}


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


def points(value: Any) -> Optional[float]:
    """Basis points in the display orientation (futures - spot)."""
    number = _num(value)
    return None if number is None else round(-number, 4)


def rate(value: Any) -> Optional[float]:
    """Basis rate as a decimal fraction, display orientation."""
    number = _num(value)
    return None if number is None else round(-number, 8)


def rate_pct(value: Any, *, percent: bool = False) -> Optional[float]:
    """Basis rate in percent, display orientation.

    ``percent=True`` means the input is already a percent (the upstream
    ``close_basis_rate`` field, e.g. 0.48 for 0.48%).
    """
    number = _num(value)
    if number is None:
        return None
    shown = -number if percent else -number * 100.0
    return round(shown, 4)


def state(value: Any) -> str:
    """Make the 贴水/升水 label name the leg it describes."""
    text = str(value or "").strip()
    return _STATE.get(text, text or "缺失")


def chart_rate_pct(value: Any) -> Optional[float]:
    """Series helper: decimal fraction -> displayed percent."""
    return rate_pct(value)
