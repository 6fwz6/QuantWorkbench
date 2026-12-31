# -*- coding: utf-8 -*-
"""Paper / dry-run execution and cost model shared by MCP and t0_bot.

No live broker is wired. Every record is explicitly dry_run=True with broker=None.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LIVE_MODES = {"live", "real", "prod", "production"}
SIM_MODES = {"sim", "paper", "dry_run", "dry-run"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _round(value: float, ndigits: int = 6) -> float:
    return round(float(value), ndigits)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def commission(
    notional: float,
    rate: float = 0.0001,
    minimum: float = 0.0,
    minimum_notional: float = 0.0,
) -> float:
    """Commission with an optional small-ticket minimum."""
    raw = float(rate) * float(notional)
    if minimum_notional > 0 and notional < minimum_notional:
        return max(raw, float(minimum))
    if minimum > 0 and raw < minimum and float(notional) > 0:
        return float(minimum)
    return raw


def slippage_amount(notional: float, rate: float) -> float:
    return float(rate) * float(notional)


def read_ledger(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def execute_sim(order_intent: Dict[str, Any], ledger_path: str) -> Dict[str, Any]:
    """Append one simulated fill. Refuses live modes; never calls a broker."""
    if not isinstance(order_intent, dict):
        raise ValueError("order_intent must be an object")
    mode = str(order_intent.get("mode", "sim")).lower()
    if mode in LIVE_MODES:
        raise RuntimeError(
            "live trading is disabled: no broker adapter is wired, refusing mode=%r"
            % mode
        )
    if mode not in SIM_MODES:
        raise RuntimeError("unsupported mode %r (only sim/paper/dry_run)" % mode)

    symbol = str(order_intent.get("symbol", "")).strip()
    side = str(order_intent.get("side", "")).lower()
    qty = int(order_intent.get("qty", 0) or 0)
    price = float(order_intent.get("price", 0) or 0)
    if not symbol or side not in ("buy", "sell") or qty <= 0 or price <= 0:
        raise ValueError(
            "order_intent needs symbol, side(buy|sell), qty>0, price>0"
        )

    slip_bps = float(order_intent.get("expected_slippage_bps", 0.0) or 0.0)
    fill = (
        price * (1.0 + slip_bps / 1e4)
        if side == "buy"
        else price * (1.0 - slip_bps / 1e4)
    )

    ledger = Path(ledger_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    position: Dict[str, int] = {}
    cash = float(order_intent.get("account_cash", 1_000_000.0) or 0.0)
    for rec in read_ledger(ledger):
        if "symbol" in rec:
            position[str(rec["symbol"])] = int(rec.get("position_after", 0) or 0)
        cash = float(rec.get("cash_after", cash) or cash)

    signed = qty if side == "buy" else -qty
    new_pos = int(position.get(symbol, 0) + signed)
    if new_pos < 0:
        raise ValueError("paper sell would leave a short position (%d)" % new_pos)
    cash_after = cash - qty * fill if side == "buy" else cash + qty * fill

    record = {
        "ts": _now_iso(),
        "mode": "sim",
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "ref_price": price,
        "fill_price": _round(fill),
        "slippage_bps": slip_bps,
        "slippage_amount": _round(abs(fill - price) * qty),
        "position_after": new_pos,
        "cash_after": _round(cash_after, 2),
        "dry_run": True,
        "broker": None,
    }
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
    return {
        "ok": True,
        "mode": "sim",
        "dry_run": True,
        "ledger": str(ledger),
        "record": record,
    }
