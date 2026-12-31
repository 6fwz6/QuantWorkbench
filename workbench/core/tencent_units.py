"""Tencent daily K-line and qt snapshot quantities. Minute feeds are separate."""
from __future__ import annotations

import re


def shares_per_unit(symbol: str) -> float:
    """Shanghai STAR (688/689) uses shares. Other supported lines use 100-share lots.

    Keep this conversion specific to Tencent. Do not infer a unit from traded
    value and adjusted closes or change past bars based on future observations.
    """
    code = str(symbol).strip().upper()
    return 1.0 if re.fullmatch(r"(?:SH)?68[89][0-9]{3}(?:\.SH)?", code) else 100.0
