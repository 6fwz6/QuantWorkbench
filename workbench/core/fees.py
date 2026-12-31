# -*- coding: utf-8 -*-
"""A-share cash-equity trading fee model (pure functions, dry-run only).

Scope
-----
This module models the three fees a mainland A-share cash account actually
pays.  It is deliberately dependency-free (standard library only), offline and
side-effect free, so the backtest engine, the MCP server and the UI can all
share one source of truth:

* commission   -- charged on both sides, rate 0.00025 (= 万2.5), minimum 5 CNY
                  per order (the minimum only applies when notional > 0);
* stamp duty   -- charged on SELL only, rate 0.0005 (0.05%);
* transfer fee -- charged on both sides, rate 0.00001 (0.001%).

Fees are computed per order on the gross notional.  A fee model argument accepts
either a FeeModel instance or a plain dict with the four fields
commission_rate / min_commission / stamp_duty / transfer_fee, which keeps JSON
payloads (MCP / saved runs) round-trippable.

Amounts are internally rounded to 4 decimals to kill binary-float noise, then
returned as floats; round only for display.

No network, no broker, no file I/O.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Union

# -- default A-share cash-account convention --------------------------------
DEFAULT_COMMISSION_RATE = 0.00025   # 万2.5
DEFAULT_MIN_COMMISSION = 5.0        # CNY per order
DEFAULT_STAMP_DUTY = 0.0005         # sell only
DEFAULT_TRANSFER_FEE = 0.00001      # both sides

SIDE_BUY = "buy"
SIDE_SELL = "sell"
SIDES = (SIDE_BUY, SIDE_SELL)

FEE_MODEL_FIELDS = ("commission_rate", "min_commission", "stamp_duty", "transfer_fee")

DEFAULT_FEE_MODEL_LABEL = (
    "双边佣金万2.5（最低5元）+ 卖出印花税0.05% + 双边过户费0.001%"
)

ModelLike = Union["FeeModel", Mapping[str, Any], None]


def _as_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    if out < 0.0:
        raise ValueError("%s must be >= 0, got %r" % (name, value))
    return out


def _normalize_side(side: Any) -> str:
    if side not in SIDES:
        raise ValueError("side must be 'buy' or 'sell', got %r" % (side,))
    return side


def _trim(value: float, digits: int = 6) -> str:
    """Format a number for a human label without trailing zeros."""
    text = ("%%.%df" % digits) % float(value)
    text = text.rstrip("0").rstrip(".")
    return text or "0"


def _r4(value: float) -> float:
    """Kill binary-float noise; four decimals is below one basis point."""
    return round(float(value), 4)


@dataclass(frozen=True)
class FeeModel:
    """One fee schedule: commission, stamp duty and transfer fee.

    The defaults are the current A-share cash-account convention.  Instances are
    immutable, hashable and JSON-friendly through as_dict().
    """

    commission_rate: float = DEFAULT_COMMISSION_RATE
    min_commission: float = DEFAULT_MIN_COMMISSION
    stamp_duty: float = DEFAULT_STAMP_DUTY
    transfer_fee: float = DEFAULT_TRANSFER_FEE

    def __post_init__(self) -> None:
        for name in FEE_MODEL_FIELDS:
            object.__setattr__(self, name, _as_float(getattr(self, name), name))

    def as_dict(self) -> Dict[str, float]:
        return {name: float(getattr(self, name)) for name in FEE_MODEL_FIELDS}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeeModel":
        if isinstance(payload, FeeModel):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError("fee model must be a FeeModel or a mapping, got %r"
                            % (type(payload).__name__,))
        unknown = sorted(set(payload) - set(FEE_MODEL_FIELDS))
        if unknown:
            raise ValueError("unknown fee model field(s): %s" % ", ".join(unknown))
        return cls(**{name: payload[name] for name in FEE_MODEL_FIELDS
                      if name in payload})


def default_fee_model() -> FeeModel:
    """Return the default A-share cash-account fee schedule."""
    return FeeModel()


def resolve_fee_model(model: ModelLike = None) -> FeeModel:
    """Coerce None / dict / FeeModel into a FeeModel (None -> defaults)."""
    if model is None:
        return default_fee_model()
    if isinstance(model, FeeModel):
        return model
    if isinstance(model, Mapping):
        return FeeModel.from_dict(model)
    raise TypeError("fee model must be a FeeModel, a mapping or None, got %r"
                    % (type(model).__name__,))


def fee_model_label(model: ModelLike = None) -> str:
    """Chinese one-line description of a fee schedule.

    With the default schedule this returns exactly
    "双边佣金万2.5（最低5元）+ 卖出印花税0.05% + 双边过户费0.001%".
    """
    m = resolve_fee_model(model)
    return (
        "双边佣金万%s（最低%s元）+ 卖出印花税%s%% + 双边过户费%s%%"
        % (
            _trim(m.commission_rate * 10000.0),
            _trim(m.min_commission),
            _trim(m.stamp_duty * 100.0),
            _trim(m.transfer_fee * 100.0),
        )
    )


def fee_breakdown(notional: Any, side: str, model: ModelLike = None) -> Dict[str, Any]:
    """Split one order's fees into commission / stamp duty / transfer fee.

    Parameters
    ----------
    notional : gross order value in CNY (price * shares).  A non-positive
        notional means "no trade", so every fee is 0.0 and the minimum
        commission is *not* charged.
    side : "buy" or "sell"; stamp duty applies to sells only.
    model : FeeModel, fee-model dict or None (default schedule).

    Returns
    -------
    dict with keys notional, side, commission, stamp_duty, transfer_fee, total
    and model (the effective model as a dict).
    """
    side = _normalize_side(side)
    m = resolve_fee_model(model)
    try:
        gross = float(notional)
    except (TypeError, ValueError):
        raise ValueError("notional must be a number, got %r" % (notional,))
    if not math.isfinite(gross):
        raise ValueError("notional must be finite, got %r" % (notional,))

    commission = 0.0
    stamp_duty = 0.0
    transfer_fee = 0.0
    if gross > 0.0:
        commission = max(gross * m.commission_rate, m.min_commission)
        if side == SIDE_SELL:
            stamp_duty = gross * m.stamp_duty
        transfer_fee = gross * m.transfer_fee
    commission = _r4(commission)
    stamp_duty = _r4(stamp_duty)
    transfer_fee = _r4(transfer_fee)
    total = _r4(commission + stamp_duty + transfer_fee)
    return {
        "notional": gross,
        "side": side,
        "commission": commission,
        "stamp_duty": stamp_duty,
        "transfer_fee": transfer_fee,
        "total": total,
        "model": m.as_dict(),
    }


def trade_fee(notional: Any, side: str, model: ModelLike = None) -> float:
    """Total fees in CNY for one order (commission + stamp duty + transfer)."""
    return fee_breakdown(notional, side, model)["total"]


def effective_fill_price(price: Any, side: str, shares: Any, model: ModelLike = None,
                         extra_bps: float = 0.0) -> float:
    """Net per-share execution price after fees (and optional slippage).

    Buys are pushed UP (cash pays gross + fees), sells are pushed DOWN
    (cash receives gross - fees).  extra_bps is an optional slippage in basis
    points applied to the reference price *before* the fee split, so the fees
    are computed on the price that actually trades.

    When shares <= 0 there is no order to charge, so only the directional
    slippage is applied.
    """
    side = _normalize_side(side)
    try:
        ref = float(price)
        qty = float(shares)
    except (TypeError, ValueError):
        raise ValueError("price and shares must be numeric")
    if not math.isfinite(ref) or ref <= 0.0:
        raise ValueError("price must be a positive finite number, got %r" % (price,))
    if not math.isfinite(qty):
        raise ValueError("shares must be finite, got %r" % (shares,))
    try:
        slip = float(extra_bps) / 10000.0
    except (TypeError, ValueError):
        raise ValueError("extra_bps must be a number, got %r" % (extra_bps,))
    if not math.isfinite(slip):
        raise ValueError("extra_bps must be finite, got %r" % (extra_bps,))

    direction = 1.0 if side == SIDE_BUY else -1.0
    if qty <= 0.0:
        return ref * (1.0 + direction * slip)
    exec_price = ref * (1.0 + direction * slip)
    if exec_price <= 0.0:
        raise ValueError("extra_bps pushes the sell price to or below zero")
    gross = exec_price * qty
    fee = trade_fee(gross, side, model)
    if side == SIDE_BUY:
        return (gross + fee) / qty
    return (gross - fee) / qty


def drag(result: Any, *, initial_cash: Optional[float] = None) -> Dict[str, Any]:
    """Split a finished backtest's costs into commission / stamp duty / transfer / slippage.

    V7.4.0 attribution. The numbers come from what the engine actually recorded in
    the fills list (cost_amount plus fee_breakdown when a fee model drove the
    fills), so this function never re-derives a fee schedule and cannot disagree
    with the ledger. Gross profit is defined as net profit plus every cost the
    engine charged, which makes cost_ratio_of_gross the share of the gross gain
    the costs ate.
    """
    payload = result if isinstance(result, Mapping) else {}
    fills = list(payload.get("fills") or [])
    metrics = payload.get("metrics") or {}
    constraints = payload.get("constraints") or {}
    cash = initial_cash
    if cash is None:
        cash = constraints.get("initial_cash")
    if cash is None:
        cash = payload.get("initial_cash")
    commission = stamp_duty = transfer_fee = slippage = 0.0
    fees_broken_out = 0
    for fill in fills:
        breakdown = fill.get("fee_breakdown")
        if isinstance(breakdown, Mapping):
            fees_broken_out += 1
            commission += float(breakdown.get("commission") or 0.0)
            stamp_duty += float(breakdown.get("stamp_duty") or 0.0)
            transfer_fee += float(breakdown.get("transfer_fee") or 0.0)
        else:
            slippage += float(fill.get("cost_amount") or 0.0)
    total_cost = commission + stamp_duty + transfer_fee + slippage
    final_equity = metrics.get("final_equity") if isinstance(metrics, Mapping) else None
    if final_equity is None:
        curve = payload.get("equity_curve") or []
        if curve:
            final_equity = float((curve[-1] or {}).get("equity") or 0.0)
    net_profit = None
    try:
        if cash is not None and final_equity is not None:
            net_profit = float(final_equity) - float(cash)
    except (TypeError, ValueError):
        net_profit = None
    gross_profit = None if net_profit is None else net_profit + total_cost
    ratio = None
    if gross_profit is not None and abs(gross_profit) > 1e-9:
        ratio = total_cost / abs(gross_profit)
    if not fills:
        note = "没有任何成交，费用归因为空。"
    elif fees_broken_out == len(fills):
        note = "佣金/印花税/过户费来自 fee_breakdown，滑点列为 0。"
    else:
        note = "按 cost_bps 计费，全部计入滑点成本。"
    return {
        "status": "ok" if fills else "insufficient",
        "fills": len(fills),
        "fees_broken_out": fees_broken_out,
        "commission": _r4(commission),
        "stamp_duty": _r4(stamp_duty),
        "transfer_fee": _r4(transfer_fee),
        "slippage_cost": _r4(slippage),
        "total_cost": _r4(total_cost),
        "initial_cash": None if cash is None else _r4(float(cash)),
        "final_equity": None if final_equity is None else _r4(float(final_equity)),
        "net_profit": None if net_profit is None else _r4(net_profit),
        "gross_profit": None if gross_profit is None else _r4(gross_profit),
        "cost_ratio_of_gross": None if ratio is None else _r4(ratio),
        "note": note,
    }

__all__ = [
    "DEFAULT_COMMISSION_RATE",
    "DEFAULT_MIN_COMMISSION",
    "DEFAULT_STAMP_DUTY",
    "DEFAULT_TRANSFER_FEE",
    "DEFAULT_FEE_MODEL_LABEL",
    "FEE_MODEL_FIELDS",
    "SIDE_BUY",
    "SIDE_SELL",
    "FeeModel",
    "default_fee_model",
    "resolve_fee_model",
    "fee_breakdown",
    "trade_fee",
    "fee_model_label",
    "effective_fill_price",
    "drag",
]
