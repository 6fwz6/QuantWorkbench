"""V7.0.0 strategy verdict: walk-forward evidence turned into one traffic light.

The verdict never guesses. A missing or powerless piece of evidence makes the
result yellow (and lists what is missing) or grey (when the walk-forward core
itself did not run) - grey is never used to dress up a yellow.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "v7.0.0"

LEVEL_GREEN = "green"
LEVEL_YELLOW = "yellow"
LEVEL_RED = "red"
LEVEL_GREY = "grey"

LABEL_GREEN = "可实盘候选"
LABEL_YELLOW = "需观察"
LABEL_RED = "严重过拟合，废弃"
LABEL_GREY = "数据不足，未判决"

ICON = {LEVEL_GREEN: "✅", LEVEL_YELLOW: "⚠️", LEVEL_RED: "❌", LEVEL_GREY: "⬜"}

GREEN_OOS_SHARPE = 0.8
GREEN_DECAY = 0.30
SENSITIVITY_DECAY_LIMIT = 0.5
MIN_PROFITABLE_REGIMES = 2
REGIME_COUNT = 3

# V7.2.0 overfitting statistics: a strategy picked out of many trials that does
# not beat the expected maximum of those trials is not evidence.
PBO_LIMIT = 0.50
DSR_MIN = 0.95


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


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else "%.2f%%" % (value * 100.0)


def _sharpe(value: Optional[float]) -> str:
    return "n/a" if value is None else "%.2f" % value


def decay_phrase(value: Any) -> str:
    """Directional wording for WFA decay.

    WFA decay is (mean IS - OOS) / scale: positive means the out-of-sample
    result is weaker.  Never print a bare signed number next to the word
    "decay" -- the 7:3 table stores the opposite difference, and mixing the
    two signs in one prompt is exactly what confused readers.
    """
    number = _num(value)
    if number is None:
        return "n/a"
    if number > 0:
        return "下滑 %.2f%%" % (number * 100.0)
    if number < 0:
        return "改善 %.2f%%" % (-number * 100.0)
    return "持平"


def verdict(
    *,
    oos_sharpe: Optional[float] = None,
    decay: Optional[float] = None,
    sensitivity_ok: Optional[bool] = None,
    multi_asset_ok: Optional[bool] = None,
    regime_profitable_count: Optional[int] = None,
    holdout_sharpe: Optional[float] = None,
    sensitivity_decay: Optional[float] = None,
    pbo: Optional[float] = None,
    dsr: Optional[float] = None,
    audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return {level, label, icon, reasons, evidence, missing}."""
    oos = _num(oos_sharpe)
    decay_value = _num(decay)
    holdout = _num(holdout_sharpe)
    profitable = None if regime_profitable_count is None else int(regime_profitable_count)
    sens_ok = None if sensitivity_ok is None else bool(sensitivity_ok)
    assets_ok = None if multi_asset_ok is None else bool(multi_asset_ok)
    pbo_value = _num(pbo)
    dsr_value = _num(dsr)
    # V7.4.0: the engine self-audit outranks every statistic. A ledger that does
    # not reproduce means the numbers below it are not evidence at all.
    audit_block = audit if isinstance(audit, dict) else {}
    audit_passed = audit_block.get("passed")
    if not isinstance(audit_passed, bool):
        audit_passed = None

    evidence = {
        "oos_sharpe": oos,
        "decay": decay_value,
        "sensitivity_ok": sens_ok,
        "sensitivity_decay": _num(sensitivity_decay),
        "multi_asset_ok": assets_ok,
        "regime_profitable_count": profitable,
        "holdout_sharpe": holdout,
        "pbo": pbo_value,
        "dsr": dsr_value,
        "audit": {
            "status": audit_block.get("status"),
            "passed": audit_passed,
            "equity_difference": _num(audit_block.get("equity_difference")),
            "executions": _num(audit_block.get("executions")),
            "fill_mismatch": len(audit_block.get("fill_mismatch_indexes") or []),
            "timing_mismatch": len(audit_block.get("timing_mismatch_indexes") or []),
            "fee_mismatch": len(audit_block.get("fee_mismatch_indexes") or []),
        },
        "thresholds": {
            "green_oos_sharpe": GREEN_OOS_SHARPE,
            "green_decay": GREEN_DECAY,
            "sensitivity_decay_limit": SENSITIVITY_DECAY_LIMIT,
            "min_profitable_regimes": MIN_PROFITABLE_REGIMES,
            "pbo_limit": PBO_LIMIT,
            "dsr_min": DSR_MIN,
        },
    }

    missing: List[str] = []
    if oos is None:
        missing.append("wfa_oos_sharpe")
    if decay_value is None:
        missing.append("wfa_decay")
    if sens_ok is None:
        missing.append("sensitivity")
    if assets_ok is None:
        missing.append("multi_asset")
    if profitable is None:
        missing.append("regime")
    if audit_passed is None:
        missing.append("engine_audit")

    reasons: List[str] = []

    if audit_passed is False:
        diff = _num(audit_block.get("equity_difference"))
        trades = _num(audit_block.get("executions"))
        reasons.append(
            "引擎自审未通过：独立重放成交后净值差 %s 元、成交 %s 笔，结果不可复现，一律废弃"
            % ("n/a" if diff is None else "%.4f" % diff,
               "n/a" if trades is None else "%d" % int(trades)))
        return _pack(LEVEL_RED, reasons, evidence, missing)
    if pbo_value is not None and pbo_value > PBO_LIMIT:
        reasons.append("PBO %.0f%% > %.0f%%：最优参数是从多组里挑出来的，样本外大概率退化"
                       % (pbo_value * 100.0, PBO_LIMIT * 100.0))
        return _pack(LEVEL_RED, reasons, evidence, missing)
    if dsr_value is not None and dsr_value < DSR_MIN:
        reasons.append("DSR %.0f%% < %.0f%%：夏普没有跑赢多重检验的期望最大值"
                       % (dsr_value * 100.0, DSR_MIN * 100.0))
        return _pack(LEVEL_RED, reasons, evidence, missing)
    if oos is None:
        reasons.append("WFA 未运行或样本外净值不足，无法判决")
        return _pack(LEVEL_GREY, reasons, evidence, missing)

    if oos < 0.0:
        reasons.append("样本外夏普 %.2f < 0，穿越验证为负" % oos)
        return _pack(LEVEL_RED, reasons, evidence, missing)

    if sens_ok is False:
        reasons.append("手续费/滑点上浮 1.5 倍即崩塌（收益转负或下滑 > %.0f%%）"
                       % (SENSITIVITY_DECAY_LIMIT * 100.0))
        return _pack(LEVEL_RED, reasons, evidence, missing)

    if profitable is not None and profitable <= 1:
        reasons.append("分环境测试只有 %d/3 环境赚钱，靠单一行情" % profitable)
        return _pack(LEVEL_RED, reasons, evidence, missing)

    if oos > GREEN_OOS_SHARPE and decay_value is not None and decay_value < GREEN_DECAY \
            and sens_ok is True and assets_ok is True:
        reasons.append("OOS 夏普 %.2f，较样本内%s，成本压力不崩，多资产普适"
                       % (oos, decay_phrase(decay_value)))
        if holdout is not None:
            reasons.append("Hold-Out 夏普 %.2f" % holdout)
        return _pack(LEVEL_GREEN, reasons, evidence, missing)

    if decay_value is not None and decay_value >= GREEN_DECAY:
        reasons.append("样本外较样本内%s，超过 %.0f%% 门槛"
                       % (decay_phrase(decay_value), GREEN_DECAY * 100.0))
    if oos <= GREEN_OOS_SHARPE:
        reasons.append("OOS 夏普 %.2f 未达 %.2f" % (oos, GREEN_OOS_SHARPE))
    if assets_ok is False:
        reasons.append("多资产校验不通过（收益集中或行业覆盖不足）")
    if missing:
        reasons.append("缺乏证据：%s" % "、".join(missing))
    if not reasons:
        reasons.append("部分指标合格，需继续观察")
    return _pack(LEVEL_YELLOW, reasons, evidence, missing)


def _pack(level: str, reasons: List[str], evidence: Dict[str, Any],
          missing: List[str]) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "level": level,
        "label": {LEVEL_GREEN: LABEL_GREEN, LEVEL_YELLOW: LABEL_YELLOW,
                  LEVEL_RED: LABEL_RED, LEVEL_GREY: LABEL_GREY}[level],
        "icon": ICON[level],
        "reasons": list(reasons),
        "evidence": dict(evidence),
        "missing": list(missing),
    }


def format_line(result: Dict[str, Any], *, max_reasons: int = 3) -> str:
    """One-line evidence strip: icon + label + the numbers behind it."""
    if not isinstance(result, dict):
        return ""
    icon = str(result.get("icon") or "")
    label = str(result.get("label") or "")
    evidence = result.get("evidence") or {}
    bits = [
        "OOS 夏普 %s" % _sharpe(_num(evidence.get("oos_sharpe"))),
        "IS→OOS %s" % decay_phrase(evidence.get("decay")),
    ]
    if evidence.get("sensitivity_ok") is not None:
        bits.append("成本 ×1.5 %s" % ("通过" if evidence.get("sensitivity_ok") else "崩塌"))
    if evidence.get("multi_asset_ok") is not None:
        bits.append("多资产 %s" % ("通过" if evidence.get("multi_asset_ok") else "不通过"))
    if evidence.get("regime_profitable_count") is not None:
        bits.append("赚钱环境 %s/3" % evidence.get("regime_profitable_count"))
    if evidence.get("pbo") is not None:
        bits.append("PBO %.0f%%" % (_num(evidence.get("pbo")) * 100.0))
    if evidence.get("dsr") is not None:
        bits.append("DSR %.0f%%" % (_num(evidence.get("dsr")) * 100.0))
    if evidence.get("holdout_sharpe") is not None:
        bits.append("Hold-Out 夏普 %s" % _sharpe(_num(evidence.get("holdout_sharpe"))))
    audit_evidence = evidence.get("audit") or {}
    if audit_evidence.get("passed") is True:
        bits.append("自审 通过")
    elif audit_evidence.get("passed") is False:
        bits.append("自审 未通过")
    head = ("%s %s" % (icon, label)).strip()
    # V7.2.0: overfit verdicts must survive the truncation, they are the hard gate.
    stats = [
        bit for bit in bits
        if bit.startswith("PBO ") or bit.startswith("DSR ")
        or bit.startswith("Hold-Out ") or bit.startswith("自审 ")
    ]
    core = [bit for bit in bits if bit not in stats]
    return "｜".join([head] + core[: max(1, int(max_reasons)) + 2] + stats)


def verdict_from_wfa(
    wfa: Optional[Dict[str, Any]],
    *,
    sensitivity_ok: Optional[bool] = None,
    sensitivity_decay: Optional[float] = None,
    multi_asset_ok: Optional[bool] = None,
    regime_profitable_count: Optional[int] = None,
    audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Adapter: pull the numbers out of a run_wfa payload.

    audit may be passed explicitly (the single-run self-audit) or found on the
    payload itself; V7.4.0 makes a failed self-audit an unconditional red light.
    """
    payload = wfa if isinstance(wfa, dict) else {}
    metrics = payload.get("metrics") or {}
    decay = payload.get("decay") or metrics or {}
    holdout = payload.get("holdout") or {}
    status = str(payload.get("status") or "")
    oos = _num(metrics.get("oos_sharpe"))
    if status == "insufficient":
        oos = None
    overfit = payload.get("overfit") or {}
    pbo_block = overfit.get("pbo") if isinstance(overfit.get("pbo"), dict) else {}
    dsr_block = overfit.get("dsr") if isinstance(overfit.get("dsr"), dict) else {}
    audit_block = audit if isinstance(audit, dict) else payload.get("audit")
    return verdict(
        oos_sharpe=oos,
        decay=_num(decay.get("decay")),
        sensitivity_ok=sensitivity_ok,
        sensitivity_decay=sensitivity_decay,
        multi_asset_ok=multi_asset_ok,
        regime_profitable_count=regime_profitable_count,
        holdout_sharpe=_num(holdout.get("sharpe")),
        pbo=_num(pbo_block.get("pbo")),
        dsr=_num(dsr_block.get("dsr")),
        audit=audit_block if isinstance(audit_block, dict) else None,
    )
