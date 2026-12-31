# -*- coding: utf-8 -*-
"""Market regime state machine (V6.13.0, unified in V7.2.0).

One label per decision day, derived from two already-audited local inputs:

* the market temperature computed by workbench.core.sell_radar.global_risk()
  (local dashboard / cached snapshot only - never the network);
* the index-futures basis state from the same panel, whose futures_extreme flag
  is the "极度贴水" condition maintained by sell_radar (FUTURES_EXTREME_RATE).

Since V7.2.0 the label itself lives in workbench.core.regime_core (bull /
range / bear / unknown) and this module is only the Chinese rendering plus the
prompt section. That keeps the temperature flow and the index-trend flow
(robustness.py) from ever printing two different words for one state:

  牛市   : temperature > 60 with basis discount < 0.5% (futures not extreme)
  震荡市 : 30 <= temperature <= 60, or a high temperature with wide discount
  熊市   : temperature < 30, or the futures curve in extreme discount
  未知   : the temperature is missing (shown as missing, never guessed)

The label is a routing hint for the AI prompt: not a forecast, not an order.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from workbench.core import regime_core

REGIME_STRONG_UP = regime_core.LABEL_BULL
REGIME_RANGE = regime_core.LABEL_RANGE
REGIME_STRONG_DOWN = regime_core.LABEL_BEAR
REGIME_UNKNOWN = regime_core.LABEL_UNKNOWN

# Cross-module aliases: regime_core speaks bull/range/bear, this module speaks
# Chinese. Both name the same state.
REGIME_BULL = REGIME_STRONG_UP
REGIME_BEAR = REGIME_STRONG_DOWN

# Thresholds from the V6.13.0 spec. 30 and 60 belong to the range bucket.
STRONG_UP_TEMPERATURE = regime_core.STRONG_UP_TEMPERATURE
RANGE_TEMPERATURE_MIN = regime_core.RANGE_TEMPERATURE_MIN
RANGE_TEMPERATURE_MAX = regime_core.RANGE_TEMPERATURE_MAX
STRONG_UP_MAX_DISCOUNT = regime_core.STRONG_UP_MAX_DISCOUNT

ROUTING_STRONG_UP = regime_core.ROUTING_ZH[regime_core.REGIME_BULL]
ROUTING_RANGE = regime_core.ROUTING_ZH[regime_core.REGIME_RANGE]
ROUTING_DOWN = regime_core.ROUTING_ZH[regime_core.REGIME_BEAR]
ROUTING_UNKNOWN = regime_core.ROUTING_ZH[regime_core.REGIME_UNKNOWN]

ROUTING_BY_REGIME = {
    REGIME_STRONG_UP: ROUTING_STRONG_UP,
    REGIME_RANGE: ROUTING_RANGE,
    REGIME_STRONG_DOWN: ROUTING_DOWN,
    REGIME_UNKNOWN: ROUTING_UNKNOWN,
}

merge = regime_core.merge


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        out = float(value)
        return None if out != out else out
    except (TypeError, ValueError):
        return None


def classify(
    temperature: Any,
    futures_extreme: Any = False,
    *,
    futures_discount: Any = None,
) -> Dict[str, Any]:
    """Map (temperature, futures state) to one regime label.

    futures_discount is the index-futures basis discount as a positive rate
    (0.004 = 0.4%). It is optional: when the panel does not expose it, a
    non-extreme curve is treated as "discount below the 0.5% threshold", which
    is the mapping the spec asks for.
    """
    temp = _as_float(temperature)
    extreme = bool(futures_extreme)
    discount = _as_float(futures_discount)
    core = regime_core.classify_temperature(temp, extreme, futures_discount=discount)
    regime = regime_core.label_zh(core["regime"])
    return {
        "ok": temp is not None,
        "regime": regime,
        "label": regime,
        "enum": core["regime"],
        "temperature": temp,
        "futures_extreme": extreme,
        "futures_discount": discount,
        "reason": core["reason"],
        "routing": ROUTING_BY_REGIME.get(regime, ROUTING_UNKNOWN),
        "is_strong_up": regime == REGIME_STRONG_UP,
        "is_range": regime == REGIME_RANGE,
        "is_strong_down": regime == REGIME_STRONG_DOWN,
        "is_unknown": regime == REGIME_UNKNOWN,
    }


def current_regime(*, risk: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read the local risk panel and classify today.

    risk can be injected (tests, or a caller that already computed the panel).
    A panel failure degrades to 未知 instead of blocking the page.
    """
    panel = risk
    if panel is None:
        try:
            from workbench.core import sell_radar
            panel = sell_radar.global_risk()
        except Exception as exc:  # noqa: BLE001 - routing must never block
            info = classify(None)
            info["reason"] = "大盘风险面板不可用：%s" % exc
            return info
    if not isinstance(panel, dict):
        return classify(None)
    info = classify(
        panel.get("temperature"),
        panel.get("futures_extreme"),
    )
    info["temperature_label"] = panel.get("temperature_label")
    info["futures_detail"] = panel.get("futures_detail")
    info["warnings"] = list(panel.get("warnings") or [])
    return info


def prompt_block(
    info: Optional[Dict[str, Any]] = None,
    *,
    structural: Optional[str] = None,
    structural_reason: str = "",
) -> List[str]:
    """Render the mandatory prompt section: label first, routing second.

    ``structural`` injects the index-trend label (robustness flow). When the two
    flows disagree the merged, more defensive label is printed together with a
    two-line comparison, so one prompt can never show two unlabelled labels.
    """
    data = info if isinstance(info, dict) and info.get("regime") else current_regime()
    regime = str(data.get("regime") or REGIME_UNKNOWN)
    temp = data.get("temperature")
    merged = None
    if structural:
        merged = regime_core.merge(
            data.get("enum") or regime_core.enum_of(regime),
            structural,
            intraday_reason=str(data.get("reason") or ""),
            structural_reason=structural_reason,
        )
        regime = merged["label"]
    lines = [
        "## 【市场状态标签】",
        "",
        "- 市场状态：%s" % regime,
        "- 判定依据：%s" % str(data.get("reason") or "缺失"),
    ]
    if temp is not None:
        lines.append("- 大盘温度：%.1f%s" % (
            float(temp),
            "（%s）" % data.get("temperature_label") if data.get("temperature_label") else "",
        ))
    else:
        lines.append("- 大盘温度：缺失")
    lines.append("- 期指极度贴水：%s" % ("是" if data.get("futures_extreme") else "否"))
    if merged is not None:
        lines.append("- 口径合并：%s" % merged["note"])
    lines.extend(regime_core.conflict_lines(merged))
    lines.extend([
        "",
        "### 【策略路由指令】（强制）",
        "",
        "- " + ROUTING_STRONG_UP,
        "- " + ROUTING_RANGE,
        "- " + ROUTING_DOWN,
        "- 当前状态【%s】适用：%s" % (regime, ROUTING_BY_REGIME.get(regime, ROUTING_UNKNOWN)),
        "",
    ])
    return lines
