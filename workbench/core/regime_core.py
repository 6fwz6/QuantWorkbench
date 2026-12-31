# -*- coding: utf-8 -*-
"""Single source of truth for market regimes (V7.2.0).

Before V7.2.0 two subsystems classified the market independently and printed
different Chinese words for the same state (market_regime.py said
"强上升趋势", robustness.py said "牛市"), which produced contradictory lines
in one prompt. Both now derive from the enum below; the Chinese label is a
pure rendering of it, so the two flows cannot disagree again.

* ``bull``    - temperature > 60 with futures not in wide discount, or index
                above MA200 with a rising MA200.
* ``range``   - neither trend holds.
* ``bear``    - temperature < 30, or extreme futures discount, or index below
                MA200 with a falling MA200.
* ``unknown`` - not enough data; must never be rendered as a normal state.

The module imports pandas/numpy only and never reads files, so both
``market_regime`` and ``robustness`` can depend on it without a cycle.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SCHEMA_VERSION = "v7.2.0"

REGIME_BULL = "bull"
REGIME_RANGE = "range"
REGIME_BEAR = "bear"
REGIME_UNKNOWN = "unknown"
REGIMES = (REGIME_BULL, REGIME_RANGE, REGIME_BEAR, REGIME_UNKNOWN)

LABEL_BULL = "牛市"
LABEL_RANGE = "震荡市"
LABEL_BEAR = "熊市"
LABEL_UNKNOWN = "未知"

LABELS_ZH = {REGIME_BULL: LABEL_BULL, REGIME_RANGE: LABEL_RANGE,
             REGIME_BEAR: LABEL_BEAR, REGIME_UNKNOWN: LABEL_UNKNOWN}

LEGACY_LABELS = {
    "强上升趋势": REGIME_BULL,
    "强下降趋势": REGIME_BEAR,
    LABEL_BULL: REGIME_BULL,
    LABEL_RANGE: REGIME_RANGE,
    LABEL_BEAR: REGIME_BEAR,
    LABEL_UNKNOWN: REGIME_UNKNOWN,
}

SEVERITY = {REGIME_BULL: 0, REGIME_RANGE: 1, REGIME_BEAR: 2}
ORDER = (REGIME_BULL, REGIME_RANGE, REGIME_BEAR)

STRONG_UP_TEMPERATURE = 60.0
RANGE_TEMPERATURE_MIN = 30.0
RANGE_TEMPERATURE_MAX = 60.0
STRONG_UP_MAX_DISCOUNT = 0.005

MA_WINDOW = 200
SLOPE_WINDOW = 20
VOL_WINDOW = 60
SLOPE_THRESHOLD = 0.01

ROUTING_ZH = {
    REGIME_BULL: "若为【牛市】，优先评估【动量突破信号】，警惕踏空，放弃抄底。",
    REGIME_RANGE: "若为【震荡市】，优先评估【均值回归信号】（布林带 + RSI），不追涨、不杀跌，以区间上下沿为主。",
    REGIME_BEAR: "若为【熊市】，强制输出放弃，禁止接飞刀。",
    REGIME_UNKNOWN: "若为【未知】，不得输出买入结论，先补齐市场数据。",
}


def label_zh(regime: Optional[str]) -> str:
    return LABELS_ZH.get(str(regime or REGIME_UNKNOWN), LABEL_UNKNOWN)


def enum_of(value: Optional[str]) -> str:
    """Resolve an enum, a Chinese label or a legacy alias to the enum."""
    text = str(value or "").strip()
    if text in REGIMES:
        return text
    return LEGACY_LABELS.get(text, REGIME_UNKNOWN)


def routing(regime: Optional[str]) -> str:
    return ROUTING_ZH.get(enum_of(regime), ROUTING_ZH[REGIME_UNKNOWN])


def is_known(regime: Optional[str]) -> bool:
    return enum_of(regime) in SEVERITY


def worse(left: Optional[str], right: Optional[str]) -> str:
    """More defensive of two regimes; unknown loses to anything known."""
    a = enum_of(left)
    b = enum_of(right)
    if a not in SEVERITY and b not in SEVERITY:
        return REGIME_UNKNOWN
    if a not in SEVERITY:
        return b
    if b not in SEVERITY:
        return a
    return a if SEVERITY[a] >= SEVERITY[b] else b


def classify_temperature(
    temperature: Optional[float],
    futures_extreme: bool = False,
    *,
    futures_discount: Optional[float] = None,
) -> Dict[str, Any]:
    """Temperature plus basis flow, expressed as the shared enum."""
    blank = {
        "status": "insufficient",
        "regime": REGIME_UNKNOWN,
        "temperature": None,
        "futures_extreme": bool(futures_extreme),
        "futures_discount": futures_discount,
    }
    if temperature is None:
        blank["reason"] = "大盘温度缺失，无法判定市场状态"
        return blank
    try:
        value = float(temperature)
    except (TypeError, ValueError):
        blank["reason"] = "大盘温度非数值，无法判定市场状态"
        return blank
    if futures_extreme:
        return {
            "status": "ok",
            "regime": REGIME_BEAR,
            "reason": "期指极度贴水，按熊市处理",
            "temperature": value,
            "futures_extreme": True,
            "futures_discount": futures_discount,
        }
    if value > STRONG_UP_TEMPERATURE:
        if futures_discount is not None and float(futures_discount) >= STRONG_UP_MAX_DISCOUNT:
            return {
                "status": "ok",
                "regime": REGIME_RANGE,
                "reason": "温度 %.1f 虽高，但期指贴水 %.2f%% 未低于 0.5%%，按震荡市处理" % (value, float(futures_discount) * 100.0),
                "temperature": value,
                "futures_extreme": False,
                "futures_discount": futures_discount,
            }
        return {
            "status": "ok",
            "regime": REGIME_BULL,
            "reason": "大盘温度 %.1f > 60，且期指未极度贴水" % value,
            "temperature": value,
            "futures_extreme": False,
            "futures_discount": futures_discount,
        }
    if value < RANGE_TEMPERATURE_MIN:
        return {
            "status": "ok",
            "regime": REGIME_BEAR,
            "reason": "大盘温度 %.1f < 30" % value,
            "temperature": value,
            "futures_extreme": False,
            "futures_discount": futures_discount,
        }
    return {
        "status": "ok",
        "regime": REGIME_RANGE,
        "reason": "大盘温度 %.1f 处于 30-60 区间" % value,
        "temperature": value,
        "futures_extreme": False,
        "futures_discount": futures_discount,
    }


def trend_series(frame: Any) -> pd.DataFrame:
    """Per-bar index trend labels, shifted one bar so the label is actionable."""
    columns = ["date", "close", "ma200", "slope", "vol60", "regime_raw", "regime"]
    data = _frame(frame)
    if data is None or data.empty:
        return pd.DataFrame(columns=columns)
    close = data["close"].astype(float)
    average = close.rolling(MA_WINDOW, min_periods=MA_WINDOW).mean()
    slope = average.pct_change(SLOPE_WINDOW)
    returns = close.pct_change()
    vol = returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * math.sqrt(252.0)
    raw: List[str] = []
    for price, mean, drift in zip(close.to_numpy(), average.to_numpy(), slope.to_numpy()):
        if not np.isfinite(mean) or not np.isfinite(drift):
            raw.append(REGIME_UNKNOWN)
        elif price > mean and drift > SLOPE_THRESHOLD:
            raw.append(REGIME_BULL)
        elif price < mean and drift < -SLOPE_THRESHOLD:
            raw.append(REGIME_BEAR)
        else:
            raw.append(REGIME_RANGE)
    out = pd.DataFrame({
        "date": data["date"],
        "close": close,
        "ma200": average,
        "slope": slope,
        "vol60": vol,
        "regime_raw": raw,
    })
    out["regime"] = out["regime_raw"].shift(1).fillna(REGIME_UNKNOWN)
    return out[columns]


def _frame(frame: Any) -> Optional[pd.DataFrame]:
    if isinstance(frame, pd.DataFrame):
        data = frame.copy()
    else:
        try:
            data = pd.DataFrame(list(frame))
        except TypeError:
            return None
    if data is None or data.empty:
        return None
    if "date" not in data.columns or "close" not in data.columns:
        return None
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["date", "close"])
    return data.sort_values("date").reset_index(drop=True)


def merge(
    intraday: Optional[str] = None,
    structural: Optional[str] = None,
    *,
    intraday_reason: str = "",
    structural_reason: str = "",
) -> Dict[str, Any]:
    """Merge the two flows conservatively into one regime.

    When they disagree the stricter state wins and ``conflict`` is set, so the
    prompt can show both readings instead of hiding one.
    """
    a = enum_of(intraday)
    b = enum_of(structural)
    known = [item for item in (a, b) if item in SEVERITY]
    if not known:
        regime = REGIME_UNKNOWN
        note = "两个口径都没有足够数据"
    else:
        regime = known[0]
        for item in known[1:]:
            regime = worse(regime, item)
        if len(known) == 2 and a != b:
            note = "口径冲突，保守取更弱的【%s】" % label_zh(regime)
        elif a not in SEVERITY or b not in SEVERITY:
            note = "只有单一口径可用"
        else:
            note = "两个口径一致"
    return {
        "status": "ok" if regime in SEVERITY else "insufficient",
        "regime": regime,
        "label": label_zh(regime),
        "routing": routing(regime),
        "conflict": bool(a != b and a in SEVERITY and b in SEVERITY),
        "intraday": a,
        "structural": b,
        "intraday_label": label_zh(a),
        "structural_label": label_zh(b),
        "intraday_reason": str(intraday_reason or ""),
        "structural_reason": str(structural_reason or ""),
        "note": note,
        "schema_version": SCHEMA_VERSION,
    }


def conflict_lines(info: Optional[Dict[str, Any]]) -> List[str]:
    """Prompt lines that expose a two-flow conflict instead of hiding it."""
    data = dict(info or {})
    if not data.get("conflict"):
        return []
    return [
        "- 口径对照：情绪面【%s】（%s）；趋势面【%s】（%s）。" % (
            data.get("intraday_label") or LABEL_UNKNOWN,
            data.get("intraday_reason") or "无说明",
            data.get("structural_label") or LABEL_UNKNOWN,
            data.get("structural_reason") or "无说明",
        ),
        "- 两个口径冲突时按更弱的【%s】执行，不得取两者中更乐观的一个。" % label_zh(data.get("regime")),
    ]


def summarise(info: Optional[Dict[str, Any]]) -> str:
    data = dict(info or {})
    return "%s（%s）" % (label_zh(data.get("regime")), data.get("note") or "单一来源")
