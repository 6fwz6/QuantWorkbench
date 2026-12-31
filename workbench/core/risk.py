# -*- coding: utf-8 -*-
"""Risk gates shared by the research workbench, MCP tools and t0_bot.

This module is the single source of truth for the two position-sizing caps:
  * notional cap: order notional <= equity * max_position_pct (default 20%)
  * ATR stop cap: qty * atr14 * stop_atr_mult <= equity * max_trade_loss_pct (default 1%)

The portfolio drawdown gate is a pre-trade portfolio check, not a per-order qty
cap, so it is reported as a gate and never silently folded into max_allowed_qty.
Its exposure is derived automatically from the gates 1-2 suggested notional
(max_qty * price / equity); the old user-entered invested_pct is ignored.
Fail closed: missing ATR blocks the ATR gate and missing strategy drawdown
blocks the portfolio gate.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LOT = 100
DEFAULT_MAX_POSITION_PCT = 0.20
DEFAULT_MAX_TRADE_LOSS_PCT = 0.01
DEFAULT_MAX_TOTAL_LOSS_PCT = 0.10
DEFAULT_STOP_ATR_MULT = 2.0
DEFAULT_STRATEGY_MAX_DD = 0.10
# Deprecated: kept only for import compatibility.  Gate 3 derives exposure
# from the gates 1-2 quantity caps and no longer reads account["invested_pct"].
DEFAULT_INVESTED_PCT = 1.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be numeric" % name)
    if not math.isfinite(out):
        raise ValueError("%s must be finite" % name)
    return out


def _round(value: Optional[float], ndigits: int = 6) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), ndigits)


def lot_floor(value: float, lot: int = DEFAULT_LOT) -> int:
    """Largest whole-lot quantity not greater than value. Never negative."""
    if lot <= 0:
        raise ValueError("lot must be positive")
    if value is None or value <= 0:
        return 0
    return int(math.floor(float(value) / lot) * lot)


def position_qty_cap(
    equity: float,
    price: float,
    lot: int = DEFAULT_LOT,
    max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
) -> int:
    """Quantity allowed by the single-position notional cap."""
    equity = _as_float(equity, "equity")
    price = _as_float(price, "price")
    if equity < 0 or price <= 0:
        raise ValueError("equity must be >= 0 and price must be > 0")
    max_notional = equity * _as_float(max_position_pct, "max_position_pct")
    return lot_floor(max_notional / price, lot)


def risk_budget_qty_cap(
    equity: float,
    risk_per_share: float,
    lot: int = DEFAULT_LOT,
    max_trade_loss_pct: float = DEFAULT_MAX_TRADE_LOSS_PCT,
) -> int:
    """Quantity allowed by the per-trade loss budget at a given stop distance."""
    equity = _as_float(equity, "equity")
    risk_per_share = _as_float(risk_per_share, "risk_per_share")
    if equity < 0 or risk_per_share <= 0:
        return 0
    risk_budget = equity * _as_float(max_trade_loss_pct, "max_trade_loss_pct")
    return lot_floor(risk_budget / risk_per_share, lot)


def atr_qty_cap(
    equity: float,
    atr14: float,
    stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
    lot: int = DEFAULT_LOT,
    max_trade_loss_pct: float = DEFAULT_MAX_TRADE_LOSS_PCT,
) -> int:
    """Quantity allowed by ATR(14) * stop_atr_mult stop distance."""
    atr14 = _as_float(atr14, "atr14")
    stop_atr_mult = _as_float(stop_atr_mult, "stop_atr_mult")
    if atr14 <= 0 or stop_atr_mult <= 0:
        return 0
    return risk_budget_qty_cap(
        equity, atr14 * stop_atr_mult, lot, max_trade_loss_pct
    )


def max_buy_qty(
    equity: float,
    price: float,
    atr14: Optional[float] = None,
    stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
    lot: int = DEFAULT_LOT,
    max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
    max_trade_loss_pct: float = DEFAULT_MAX_TRADE_LOSS_PCT,
) -> Tuple[int, Dict[str, Any]]:
    """Return (max_qty, detail). When ATR is missing only the 20% cap is usable,
    but callers must still treat the ATR gate as failed/fail-closed."""
    pos_cap = position_qty_cap(equity, price, lot, max_position_pct)
    if atr14 is None or float(atr14) <= 0:
        return pos_cap, {
            "position_qty_cap": pos_cap,
            "atr_qty_cap": None,
            "binding": "20% position cap (ATR unavailable)",
        }
    cap_atr = atr_qty_cap(
        equity, float(atr14), stop_atr_mult, lot, max_trade_loss_pct
    )
    if cap_atr < pos_cap:
        binding = "1% ATR stop cap"
    elif cap_atr > pos_cap:
        binding = "20% position cap"
    else:
        binding = "both caps equal"
    return min(pos_cap, cap_atr), {
        "position_qty_cap": pos_cap,
        "atr_qty_cap": cap_atr,
        "binding": binding,
    }


def evaluate_risk(
    order_intent: Dict[str, Any],
    account: Dict[str, Any],
    limits: Optional[Dict[str, Any]] = None,
    *,
    require_affordable: bool = True,
) -> Dict[str, Any]:
    """Evaluate the three hard constraints for one prospective buy order.

    Returns a JSON-safe dict with the same public shape as quant_risk_check:
      ok, verdict, checks, max_allowed_qty, current_qty, suggestions, inputs,
      checked_at
    plus a binding field naming the tightest qty cap.

    A buy precheck may pass qty=0 as an affordability probe. It is not an
    order: the function returns normally with suggested_qty / is_affordable
    instead of raising. When the 20% position cap and the 1% ATR risk budget
    cannot fund one whole lot, an extra min_lot_affordable check makes the
    overall verdict BLOCK. Sell orders still require a positive quantity.
    """
    if not isinstance(order_intent, dict):
        raise ValueError("order_intent must be an object")
    if not isinstance(account, dict):
        raise ValueError("account must be an object")
    lim = dict(limits or {})
    max_position_pct = float(
        lim.get("max_position_pct", DEFAULT_MAX_POSITION_PCT)
    )
    max_trade_loss_pct = float(
        lim.get("max_trade_loss_pct", DEFAULT_MAX_TRADE_LOSS_PCT)
    )
    max_total_loss_pct = float(
        lim.get("max_total_loss_pct", DEFAULT_MAX_TOTAL_LOSS_PCT)
    )
    stop_atr_mult = float(
        order_intent.get(
            "stop_atr_mult",
            lim.get("stop_atr_mult", DEFAULT_STOP_ATR_MULT),
        )
    )
    lot = int(order_intent.get("lot", lim.get("lot", DEFAULT_LOT)))

    symbol = str(order_intent.get("symbol", "")).strip()
    side = str(order_intent.get("side", "buy")).lower()
    price = _as_float(order_intent.get("price"), "order_intent.price")
    qty = int(order_intent.get("qty", 0))
    if not symbol:
        raise ValueError("order_intent.symbol is required")
    if side not in ("buy", "sell"):
        raise ValueError("order_intent.side must be buy or sell")
    if price <= 0:
        raise ValueError("order_intent.price must be > 0")
    if qty < 0:
        raise ValueError("order_intent.qty must be >= 0")
    if qty == 0 and side == "sell":
        raise ValueError("order_intent.qty must be > 0 for sell")

    equity = _as_float(
        account.get("equity", account.get("total_assets")), "account.equity"
    )
    if equity <= 0:
        raise ValueError("account.equity must be > 0")

    atr_raw = order_intent.get("atr14", account.get("atr14"))
    atr14: Optional[float]
    try:
        atr14 = None if atr_raw is None else float(atr_raw)
    except (TypeError, ValueError):
        atr14 = None
    if atr14 is not None and (not math.isfinite(atr14) or atr14 <= 0):
        atr14 = None

    # V6.11 volatility-adaptive risk budget. Only an explicitly supplied
    # one-year ATR percentile can halve the budget; a missing percentile keeps
    # the historical 1% path byte-for-byte.
    atr_pct_raw = order_intent.get("atr_percentile", account.get("atr_percentile"))
    atr_percentile: Optional[float] = None
    try:
        if atr_pct_raw is not None:
            atr_percentile = float(atr_pct_raw)
    except (TypeError, ValueError):
        atr_percentile = None
    if atr_percentile is not None and (
        not math.isfinite(atr_percentile) or atr_percentile < 0.0 or atr_percentile > 1.0
    ):
        atr_percentile = None
    atr_samples_raw = order_intent.get(
        "atr_percentile_samples", account.get("atr_percentile_samples")
    )
    try:
        atr_percentile_samples = (
            None if atr_samples_raw is None else int(atr_samples_raw)
        )
    except (TypeError, ValueError):
        atr_percentile_samples = None
    risk_budget_pct = max_trade_loss_pct
    # A one-year percentile needs a one-year sample.  Requiring 200 ATR
    # observations stops a newly listed symbol from halving the budget on a
    # percentile built from a few weeks of data.
    volatility_scaled = bool(
        atr_percentile is not None
        and atr_percentile >= 0.90
        and atr_percentile_samples is not None
        and atr_percentile_samples >= 200
    )
    if volatility_scaled:
        risk_budget_pct = max_trade_loss_pct * 0.5

    strategy_max_dd_raw = account.get("strategy_max_dd")
    try:
        strategy_max_dd = (
            None
            if strategy_max_dd_raw is None
            else float(strategy_max_dd_raw)
        )
    except (TypeError, ValueError):
        strategy_max_dd = None

    auto_dd_raw = account.get("auto_strategy_max_dd")
    try:
        auto_strategy_max_dd = (
            None if auto_dd_raw is None else float(auto_dd_raw)
        )
    except (TypeError, ValueError):
        auto_strategy_max_dd = None
    dd_source = str(account.get("strategy_dd_source") or "").strip() or None
    dd_is_manual = bool(
        auto_strategy_max_dd is not None
        and strategy_max_dd is not None
        and abs(strategy_max_dd - auto_strategy_max_dd) > 1e-9
    )

    # Gates 1-2 decide the largest whole-lot quantity we could suggest; gate 3
    # then evaluates the portfolio loss implied by that suggested notional.
    max_qty, cap_detail = max_buy_qty(
        equity,
        price,
        atr14,
        stop_atr_mult,
        lot,
        max_position_pct,
        risk_budget_pct,
    )
    suggested_notional = max_qty * price
    min_lot_qty = max(1, int(lot))
    min_lot_notional = price * min_lot_qty
    is_affordable = int(max_qty) >= min_lot_qty
    exposure = suggested_notional / equity if equity > 0 else 0.0
    projected_loss_pct: Optional[float] = None

    notional = price * qty
    position_limit = equity * max_position_pct
    pos_pct = notional / equity
    pos_ok = pos_pct <= max_position_pct + 1e-9
    checks: List[Dict[str, Any]] = [
        {
            "gate": "single_position_le_20pct",
            "limit": _round(max_position_pct),
            "value": _round(pos_pct, 6),
            "passed": bool(pos_ok),
            "detail": "notional %.2f / equity %.2f = %.2f%% (cap %.0f%%)"
            % (notional, equity, pos_pct * 100, max_position_pct * 100),
            "amount": _round(notional),
            "cap_amount": _round(position_limit),
        }
    ]

    if atr14 is None:
        checks.append(
            {
                "gate": "atr2_stop_le_1pct",
                "limit": _round(max_trade_loss_pct),
                "value": None,
                "passed": False,
                "detail": "ATR14 missing; ATR x2 stop distance cannot be derived (fail closed)",
            }
        )
    else:
        risk_per_share = atr14 * stop_atr_mult
        trade_loss = risk_per_share * qty
        trade_limit = equity * risk_budget_pct
        loss_pct = trade_loss / equity
        trade_ok = loss_pct <= risk_budget_pct + 1e-9
        scale_note = ""
        if volatility_scaled:
            scale_note = "；ATR 分位 %.1f%% ≥ 90%%，风险预算由 %.2f%% 减半至 %.2f%%" % (
                float(atr_percentile) * 100,
                max_trade_loss_pct * 100,
                risk_budget_pct * 100,
            )
        checks.append(
            {
                "gate": "atr2_stop_le_1pct",
                "limit": _round(risk_budget_pct),
                "base_limit": _round(max_trade_loss_pct),
                "value": _round(loss_pct, 6),
                "passed": bool(trade_ok),
                "detail": "qty %d * ATR14 %.6f * %.2f = %.2f -> %.3f%% of equity (cap %.1f%%)%s"
                % (
                    qty,
                    atr14,
                    stop_atr_mult,
                    trade_loss,
                    loss_pct * 100,
                    risk_budget_pct * 100,
                    scale_note,
                ),
                "amount": _round(trade_loss),
                "cap_amount": _round(trade_limit),
            }
        )

    if strategy_max_dd is None:
        checks.append(
            {
                "gate": "dd_x_exposure_le_10pct",
                "limit": _round(max_total_loss_pct),
                "value": None,
                "passed": False,
                "detail": "strategy_max_dd is required (fail closed)",
                "exposure": _round(exposure),
                "suggested_qty": int(max_qty),
                "suggested_notional": _round(suggested_notional),
                "projected_loss_pct": None,
                "projected_loss_amount": None,
                "tolerance_pct": _round(max_total_loss_pct * 100),
                "formula": "strategy_max_dd * (suggested_notional / equity)",
                "exposure_definition": (
                    "suggested buy notional (gates 1-2 max qty) / total equity"
                ),
                "auto_value": _round(auto_strategy_max_dd),
                "manual_override": bool(dd_is_manual),
                "dd_source": dd_source,
            }
        )
    else:
        projected_loss_pct = strategy_max_dd * exposure
        projected_loss_amount = suggested_notional * strategy_max_dd
        total_limit = equity * max_total_loss_pct
        dd_ok = projected_loss_pct <= max_total_loss_pct + 1e-9
        manual_note = ""
        if dd_is_manual and auto_strategy_max_dd is not None:
            manual_note = "；手动覆盖（backtest true %.4f）" % float(
                auto_strategy_max_dd
            )
        dd_detail = (
            "第一二闸建议买入名义 %.2f 元 / 总资金 %.2f 元 = 占比 %.3f%%；"
            "max_dd %.2f%% × %.3f%% = %.3f%%；容忍度 %.1f%%%s；%s"
            % (
                suggested_notional,
                equity,
                exposure * 100,
                strategy_max_dd * 100,
                exposure * 100,
                projected_loss_pct * 100,
                max_total_loss_pct * 100,
                manual_note,
                "PASS" if dd_ok else "BLOCK",
            )
        )
        checks.append(
            {
                "gate": "dd_x_exposure_le_10pct",
                "limit": _round(max_total_loss_pct),
                "value": _round(projected_loss_pct, 6),
                "passed": bool(dd_ok),
                "detail": dd_detail,
                "amount": _round(projected_loss_amount),
                "cap_amount": _round(total_limit),
                "exposure": _round(exposure),
                "suggested_qty": int(max_qty),
                "suggested_notional": _round(suggested_notional),
                "projected_loss_pct": _round(projected_loss_pct),
                "projected_loss_amount": _round(projected_loss_amount),
                "tolerance_pct": _round(max_total_loss_pct * 100),
                "formula": "strategy_max_dd * (suggested_notional / equity)",
                "exposure_definition": (
                    "suggested buy notional (gates 1-2 max qty) / total equity"
                ),
                "auto_value": _round(auto_strategy_max_dd),
                "manual_override": bool(dd_is_manual),
                "dd_source": dd_source,
            }
        )

    if require_affordable and not is_affordable:
        checks.append(
            {
                "gate": "min_lot_affordable",
                "limit": min_lot_qty,
                "value": int(max_qty),
                "passed": False,
                "detail": (
                    "一手需 %d 股 × %.4f 元 = %.2f 元；"
                    "20%% 仓位上限可买 %s 股，1%% ATR 风险预算可买 %s 股；"
                    "建议股数 %d，无法买入一手。"
                    % (
                        min_lot_qty,
                        price,
                        min_lot_notional,
                        cap_detail.get("position_qty_cap"),
                        (
                            cap_detail.get("atr_qty_cap")
                            if cap_detail.get("atr_qty_cap") is not None
                            else "缺失"
                        ),
                        int(max_qty),
                    )
                ),
                "amount": _round(min_lot_notional),
            }
        )

    binding = str(cap_detail.get("binding") or "")
    ok = all(bool(c["passed"]) for c in checks)
    suggestions: List[str] = []
    if not is_affordable:
        suggestions.append(
            "资金不足，无法买足 1 手（%d 股，约 %.2f 元）；"
            "请增加本金或选择价格更低的标的。"
            % (min_lot_qty, min_lot_notional)
        )
    elif not ok:
        suggestions.append(
            "Reduce qty to at most %d shares (whole lots) to satisfy the active gates."
            % max_qty
        )
    if atr14 is None:
        suggestions.append(
            "Provide a positive ATR(14); the ATR stop gate fails closed without it."
        )
    if volatility_scaled:
        suggestions.append(
            "当前 ATR 处于近一年 %.1f%% 分位（≥90%%），单笔风险预算已由 %.2f%% 自动减半至 %.2f%%。"
            % (float(atr_percentile) * 100, max_trade_loss_pct * 100, risk_budget_pct * 100)
        )
    if strategy_max_dd is None:
        suggestions.append(
            "Provide strategy_max_dd; the portfolio drawdown gate fails closed without it."
        )
    elif not checks[2]["passed"]:
        suggestions.append(
            "Lower the position size (gates 1-2 suggested notional) or the strategy drawdown: "
            "history drawdown x auto exposure exceeds the total-loss budget."
        )

    return {
        "ok": True,
        "verdict": "PASS" if ok else "BLOCK",
        "symbol": symbol,
        "side": side,
        "checks": checks,
        "max_allowed_qty": int(max_qty),
        "current_qty": int(qty),
        "suggested_qty": int(max_qty),
        "is_affordable": bool(is_affordable),
        "min_lot_qty": int(min_lot_qty),
        "min_lot_notional": _round(min_lot_notional),
        "binding": binding,
        "dynamic_risk": {
            "atr_percentile": _round(atr_percentile),
            "atr_percentile_samples": atr_percentile_samples,
            "base_risk_pct": _round(max_trade_loss_pct),
            "effective_risk_pct": _round(risk_budget_pct),
            "scaled": bool(volatility_scaled),
            "reason": ("ATR 近一年分位 ≥ 90% 且样本 ≥ 200，风险预算减半"
                       if volatility_scaled else "ATR 分位未触发减半"),
        },
        "suggestions": suggestions,
        "inputs": {
            "equity": _round(equity),
            "price": _round(price),
            "qty": int(qty),
            "atr14": _round(atr14),
            "atr_percentile": _round(atr_percentile),
            "atr_percentile_samples": atr_percentile_samples,
            "base_risk_pct": _round(max_trade_loss_pct),
            "effective_risk_pct": _round(risk_budget_pct),
            "volatility_scaled": bool(volatility_scaled),
            "stop_atr_mult": _round(stop_atr_mult),
            "strategy_max_dd": _round(strategy_max_dd),
            "auto_strategy_max_dd": _round(auto_strategy_max_dd),
            "strategy_dd_source": dd_source,
            "dd_is_manual_override": bool(dd_is_manual),
            "invested_pct": None,
            "exposure": _round(exposure),
            "suggested_qty": int(max_qty),
            "suggested_notional": _round(suggested_notional),
            "is_affordable": bool(is_affordable),
            "min_lot_qty": int(min_lot_qty),
            "min_lot_notional": _round(min_lot_notional),
            "projected_loss_pct": _round(projected_loss_pct),
            "exposure_definition": (
                "suggested buy notional (gates 1-2 max qty) / total equity"
            ),
            "max_position_pct": _round(max_position_pct),
            "max_trade_loss_pct": _round(max_trade_loss_pct),
            "max_total_loss_pct": _round(max_total_loss_pct),
            "lot": lot,
        },
        "checked_at": _now_iso(),
    }
