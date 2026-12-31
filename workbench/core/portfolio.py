# -*- coding: utf-8 -*-
"""V5.2.1 local portfolio ledger built on a trade log (the single source of truth).

Every holding is derived from explicit buy/sell trades.  A sell is matched
against the running moving-average cost, so partial closes, realised P&L and
the closed-position history are all reproducible from the raw trade list.  The
ledger is still a plain local JSON file: it never downloads data, never talks to
a broker and never creates an order.  V5.2.1 derives available cash from the
account total capital plus the trade log (see derived_cash).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from workbench.core import data

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "portfolio.json"
SCHEMA_VERSION = 3
MAX_EQUITY_POINTS = 2000
EPS = 1e-9


class PortfolioError(RuntimeError):
    """A user-fixable ledger/valuation problem; callers show it verbatim."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _as_date(value: Any, label: str = "交易日期") -> str:
    if value is None or str(value).strip() == "":
        raise PortfolioError("%s不能为空" % label)
    try:
        return pd.Timestamp(str(value)).strftime("%Y-%m-%d")
    except Exception as exc:  # noqa: BLE001
        raise PortfolioError("%s格式不正确：%s" % (label, value)) from exc


def _positive_float(value: Any, label: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise PortfolioError("%s必须是数字" % label) from exc
    if not (num > 0):
        raise PortfolioError("%s必须大于 0" % label)
    return num


def _non_negative_float(value: Any, label: str) -> float:
    if value in (None, ""):
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise PortfolioError("%s必须是数字" % label) from exc
    if num < 0:
        raise PortfolioError("%s不能为负数" % label)
    return num


def _positive_int(value: Any, label: str) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError) as exc:
        raise PortfolioError("%s必须是整数" % label) from exc
    if num <= 0:
        raise PortfolioError("%s必须大于 0" % label)
    return num


def _symbol(value: Any) -> str:
    symbol = str(value or "").strip()
    if not (symbol.isdigit() and len(symbol) == 6):
        raise PortfolioError("股票代码必须是 6 位数字：%s" % symbol)
    return symbol


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "是"}


def empty_ledger() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        # V5.2.1 capital ledger: total_capital is the account figure maintained
        # by the user; available cash is derived from it plus the trade log.
        # "cash" is kept only as the legacy mirror / display cache.
        "total_capital": 0.0,
        "cash_adjustment": 0.0,
        "cash": 0.0,
        "trades": [],
        "positions": [],
        "closed": [],
        "position_meta": {},
        "equity": [],
        "updated_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# V5.2.1: account capital -> derived available cash
# ---------------------------------------------------------------------------
#
# Available cash is no longer hand-maintained; it is derived from the capital
# figure and the trade log:
#   total_capital - sum(买入 price*shares + fee)
#                 + sum(卖出 price*shares - fee)
#                 + cash_adjustment
# so the trade log stays the single source of truth.


def _cash_number(value: Any) -> float:
    """Tolerant numeric read for legacy fields; junk/NaN becomes 0.0."""
    if isinstance(value, bool) or value in (None, ""):
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) else 0.0


def _finite_float(value: Any, label: str) -> float:
    """Strict finite-number parse for the public setters."""
    if isinstance(value, bool):
        raise PortfolioError("%s必须是数字" % label)
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise PortfolioError("%s必须是数字" % label) from exc
    if not math.isfinite(num):
        raise PortfolioError("%s必须是有限数" % label)
    return num


def _trade_cash_flow(raw: Any) -> Optional[float]:
    """Signed cash flow of one trade: buy = cost out (+), sell = proceeds in (-).

    Validation mirrors normalize_trade so a row that cannot be booked also
    cannot move cash; unusable rows return None and are ignored.
    """
    if not isinstance(raw, dict):
        return None
    side = str(raw.get("side") or "").strip().lower()
    if side not in ("buy", "sell"):
        return None
    try:
        _symbol(raw.get("symbol"))
        _as_date(raw.get("date"), "成交日期")
        price = _positive_float(raw.get("price"), "成交价")
        shares = _positive_int(raw.get("shares"), "成交股数")
        fee = _non_negative_float(raw.get("fee"), "手续费")
    except (PortfolioError, TypeError, ValueError):
        return None
    amount = price * shares
    if not (math.isfinite(amount) and math.isfinite(fee)):
        return None
    return amount + fee if side == "buy" else -(amount - fee)


def _net_cash_outflow(ledger: Dict[str, Any], symbol: Optional[str] = None) -> float:
    """Sum(买 price*shares+fee) - Sum(卖 price*shares-fee) over valid trades.

    V5.3 always walks the rows in (date, _seq) order via sorted_trades: the
    ledger keeps its stored order, but the cash arithmetic never depends on
    whether a trade was back-filled.
    """
    if not isinstance(ledger, dict):
        raise PortfolioError("持仓台账必须是对象")
    total = 0.0
    for raw in sorted_trades(ledger):
        if not isinstance(raw, dict):
            continue
        if symbol is not None and str(raw.get("symbol") or "").strip() != symbol:
            continue
        flow = _trade_cash_flow(raw)
        if flow is not None:
            total += flow
    return total


def _capital_number(ledger: Dict[str, Any], net_outflow: float) -> float:
    """Explicit total_capital, or the legacy fallback that preserves old cash."""
    raw = ledger.get("total_capital")
    if raw not in (None, ""):
        try:
            num = float(raw)
        except (TypeError, ValueError):
            num = None
        if num is not None and math.isfinite(num) and num >= 0:
            return num
    return _cash_number(ledger.get("cash")) + net_outflow


def _adjustment_number(ledger: Dict[str, Any]) -> float:
    raw = ledger.get("cash_adjustment")
    if raw in (None, ""):
        return 0.0
    try:
        num = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) else 0.0


def _seq_number(value: Any) -> int:
    """Tolerant trade sequence read; a missing/broken _seq is 0."""
    if isinstance(value, bool) or value in (None, ""):
        return 0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(num):
        return 0
    return int(num)


def sorted_trades(ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    """V5.3 copy of the trade rows ordered by (date, _seq), ascending.

    The ledger list itself is never reordered: callers get a new list with
    shallow dict copies, same-date rows keep their _seq order (missing _seq
    sorts as 0, i.e. recording order).  Invalid rows are carried along so
    _trade_cash_flow can ignore them without shifting the valid ones.
    """
    if not isinstance(ledger, dict):
        raise PortfolioError("持仓台账必须是对象")
    rows = ledger.get("trades") or []
    if not isinstance(rows, list):
        raise PortfolioError("交易流水格式错误：trades 必须是数组")
    copied: List[Any] = []
    for raw in rows:
        copied.append(dict(raw) if isinstance(raw, dict) else raw)
    return sorted(
        copied,
        key=lambda raw: (
            str(raw.get("date") or "") if isinstance(raw, dict) else "",
            _seq_number(raw.get("_seq")) if isinstance(raw, dict) else 0,
        ),
    )


def derived_cash(ledger: Dict[str, Any]) -> float:
    """V5.2.1 available cash, derived from capital + the trade log.

    纯函数：不修改 ledger。没有 total_capital 的旧账本按 V3.x 语义返回
    cash 字段，方便在 load() 迁移前先读旧文件。
    """
    net_outflow = _net_cash_outflow(ledger)
    return (
        _capital_number(ledger, net_outflow)
        - net_outflow
        + _adjustment_number(ledger)
    )


def cash_flow_audit(ledger: Dict[str, Any]) -> Dict[str, Any]:
    """V5.3 audit of the cash-flow formula in (date, _seq) order.

    opening = total_capital + cash_adjustment is the balance before the first
    trade; every valid trade then moves a running balance, so min_running_cash
    is the lowest balance actually reached.  Because the rows are sorted by
    date (same day by _seq), a back-filled trade can no longer make the running
    cash look temporarily negative.  "trades" counts the valid rows used.

    Pure: neither the ledger nor the stored trade order is modified.  The
    derived_cash value is the same one returned by derived_cash(ledger).
    """
    if not isinstance(ledger, dict):
        raise PortfolioError("持仓台账必须是对象")
    net_outflow = _net_cash_outflow(ledger)
    total_capital = _capital_number(ledger, net_outflow)
    adjustment = _adjustment_number(ledger)
    opening = total_capital + adjustment
    inflow = 0.0
    outflow = 0.0
    running = opening
    lowest = opening
    count = 0
    for raw in sorted_trades(ledger):
        flow = _trade_cash_flow(raw)
        if flow is None:
            continue
        count += 1
        side = str(raw.get("side") or "").strip().lower()
        if side == "buy":
            outflow += flow
            running -= flow
        else:
            inflow -= flow
            running += -flow
        if running < lowest:
            lowest = running
    return {
        "opening": opening,
        "total_capital": total_capital,
        "cash_adjustment": adjustment,
        "inflow": inflow,
        "outflow": outflow,
        "derived_cash": derived_cash(ledger),
        "min_running_cash": lowest,
        "trades": count,
    }


def _ensure_capital_fields(ledger: Dict[str, Any]) -> None:
    """Materialise V5.2.1 fields in memory (legacy: cash + buys - sells)."""
    net_outflow = _net_cash_outflow(ledger)
    raw = ledger.get("total_capital")
    valid = False
    if raw not in (None, ""):
        try:
            num = float(raw)
        except (TypeError, ValueError):
            num = None
        else:
            valid = math.isfinite(num) and num >= 0
    if not valid:
        capital = _cash_number(ledger.get("cash")) + net_outflow
        if capital < 0:
            ledger["total_capital"] = 0.0
            ledger["cash_adjustment"] = _adjustment_number(ledger) + capital
        else:
            ledger["total_capital"] = capital
    ledger["cash_adjustment"] = _adjustment_number(ledger)


def _bump_total_capital(ledger: Dict[str, Any], delta: float) -> None:
    """Adjust total_capital while keeping it non-negative (legacy helpers)."""
    _ensure_capital_fields(ledger)
    capital = float(ledger["total_capital"]) + float(delta)
    if capital < 0:
        ledger["total_capital"] = 0.0
        ledger["cash_adjustment"] = _adjustment_number(ledger) + capital
    else:
        ledger["total_capital"] = capital


def _restore_capital_fields(
    ledger: Dict[str, Any], raw: Dict[str, Any], old_cash: float
) -> None:
    """V5.2.1 load migration: an old ledger keeps the same available cash.

    total_capital = old_cash + buys - sells leaves every legacy total asset
    unchanged; if the legacy cash cannot cover the buys, the remainder lands in
    cash_adjustment instead of making total_capital negative.
    """
    raw_capital = raw.get("total_capital")
    capital: Optional[float] = None
    if raw_capital not in (None, ""):
        try:
            num = float(raw_capital)
        except (TypeError, ValueError):
            num = None
        if num is not None and math.isfinite(num) and num >= 0:
            capital = num
    if capital is not None:
        ledger["total_capital"] = capital
        ledger["cash_adjustment"] = _adjustment_number(raw)
        return
    net_outflow = _net_cash_outflow(ledger)
    migrated = old_cash + net_outflow
    if migrated >= 0:
        ledger["total_capital"] = migrated
        ledger["cash_adjustment"] = 0.0
    else:
        ledger["total_capital"] = 0.0
        ledger["cash_adjustment"] = migrated


# ---------------------------------------------------------------------------
# Trade log primitives
# ---------------------------------------------------------------------------


def normalize_trade(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one buy/sell record; all ledger numbers come from these rows."""
    if not isinstance(raw, dict):
        raise PortfolioError("交易流水必须是对象")
    symbol = _symbol(raw.get("symbol"))
    side = str(raw.get("side") or "").strip().lower()
    if side not in {"buy", "sell"}:
        raise PortfolioError("交易方向必须是 buy 或 sell")
    price = _positive_float(raw.get("price"), "成交价")
    shares = _positive_int(raw.get("shares"), "成交股数")
    trade_date = _as_date(raw.get("date"), "成交日期")
    fee = _non_negative_float(raw.get("fee"), "手续费")
    forced = _bool(raw.get("forced"))
    block_reason = str(raw.get("block_reason") or "").strip()
    initial = raw.get("initial_stop")
    initial_stop = (
        _positive_float(initial, "初始止损价") if initial not in (None, "") else None
    )
    stop_raw = raw.get("stop_price")
    stop_price = (
        _positive_float(stop_raw, "当前止损价")
        if stop_raw not in (None, "")
        else initial_stop
    )
    trade_id = str(raw.get("trade_id") or "").strip() or "T%s%s" % (
        datetime.now().strftime("%Y%m%d%H%M%S%f"),
        uuid.uuid4().hex[:6],
    )
    return {
        "trade_id": trade_id,
        "symbol": symbol,
        "name": str(raw.get("name") or data.symbol_name(symbol) or symbol),
        "side": side,
        "date": trade_date,
        "price": price,
        "shares": shares,
        "fee": fee,
        "note": str(raw.get("note") or ""),
        "forced": forced,
        "block_reason": block_reason,
        "initial_stop": initial_stop,
        "stop_price": stop_price,
        "created_at": str(raw.get("created_at") or _now_iso()),
    }


def normalize_position(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Legacy static position row; kept so old ledgers keep loading."""
    symbol = _symbol(raw.get("symbol"))
    buy_price = _positive_float(raw.get("buy_price"), "买入价")
    shares = _positive_int(raw.get("shares"), "股数")
    buy_date = _as_date(raw.get("buy_date"), "买入日期")
    initial = raw.get("initial_stop")
    initial_stop = (
        _positive_float(initial, "初始止损价") if initial not in (None, "") else None
    )
    stop_raw = raw.get("stop_price")
    stop_price = (
        _positive_float(stop_raw, "当前止损价")
        if stop_raw not in (None, "")
        else initial_stop
    )
    return {
        "symbol": symbol,
        "name": str(raw.get("name") or data.symbol_name(symbol) or symbol),
        "buy_date": buy_date,
        "buy_price": buy_price,
        "shares": shares,
        "initial_stop": initial_stop,
        "stop_price": stop_price,
        "stop_source": str(raw.get("stop_source") or ("manual" if stop_price else "none")),
        "stop_updated": str(raw.get("stop_updated") or buy_date),
        "note": str(raw.get("note") or ""),
        "realized_pnl": 0.0,
        "violation": False,
        "violation_reasons": [],
    }


def _meta_from_position(pos: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "initial_stop": pos.get("initial_stop"),
        "stop_price": pos.get("stop_price"),
        "stop_source": pos.get("stop_source") or (
            "manual" if pos.get("stop_price") else "none"
        ),
        "stop_updated": pos.get("stop_updated") or pos.get("buy_date"),
        "note": pos.get("note") or "",
    }


def _legacy_trades(positions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for pos in positions:
        out.append(
            {
                "trade_id": "legacy-%s-%s" % (pos["symbol"], pos["buy_date"]),
                "symbol": pos["symbol"],
                "name": pos["name"],
                "side": "buy",
                "date": pos["buy_date"],
                "price": pos["buy_price"],
                "shares": pos["shares"],
                "fee": 0.0,
                "note": pos.get("note") or "",
                "forced": False,
                "block_reason": "",
                "initial_stop": pos.get("initial_stop"),
                "stop_price": pos.get("stop_price"),
                "created_at": pos["buy_date"],
            }
        )
    return out


def _rebuild_derived(ledger: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute open positions and closed cycles from the trade list.

    Moving-average cost: buys raise the average (fees included); sells realise
    (price - average) * shares - fee.  A cycle ends when shares reach zero, so
    re-opening a symbol starts a fresh closed-position record.
    """
    raw_trades = ledger.get("trades") or []
    if not isinstance(raw_trades, list):
        raise PortfolioError("交易流水格式错误：trades 必须是数组")
    trades: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_trades):
        try:
            trade = normalize_trade(item)
        except PortfolioError:
            continue
        trade["_seq"] = idx
        trades.append(trade)
    trades.sort(key=lambda t: (t["date"], t["_seq"]))

    meta_all = ledger.get("position_meta") or {}
    if not isinstance(meta_all, dict):
        meta_all = {}
    states: Dict[str, Dict[str, Any]] = {}
    closed: List[Dict[str, Any]] = []

    for trade in trades:
        sym = trade["symbol"]
        state = states.setdefault(
            sym,
            {
                "symbol": sym,
                "name": trade["name"],
                "qty": 0,
                "avg": 0.0,
                "realized": 0.0,
                "first_buy": None,
                "last_date": None,
                "initial_stop": None,
                "stop_price": None,
                "stop_source": "none",
                "stop_updated": None,
                "note": "",
                "cycle_cost": 0.0,
                "cycle_buy_shares": 0,
                "cycle_sell_shares": 0,
                "cycle_sell_proceeds": 0.0,
                "cycle_realized": 0.0,
                "cycle_start": None,
                "cycle_violations": [],
                "cycle_notes": [],
                "cycle_trade_count": 0,
            },
        )
        state["name"] = trade["name"] or state["name"]
        state["last_date"] = trade["date"]
        state["cycle_trade_count"] += 1
        if trade.get("note"):
            state["cycle_notes"].append(trade["note"])
        if trade.get("forced") or trade.get("block_reason"):
            state["cycle_violations"].append(
                {
                    "trade_id": trade["trade_id"],
                    "date": trade["date"],
                    "reason": trade.get("block_reason") or "风控 BLOCK 下强制建仓",
                }
            )
        if trade["side"] == "buy":
            if state["qty"] <= EPS:
                state["cycle_start"] = trade["date"]
            old_qty = state["qty"]
            new_qty = old_qty + trade["shares"]
            cost = trade["price"] * trade["shares"] + trade["fee"]
            state["avg"] = (
                (state["avg"] * old_qty + cost) / new_qty if new_qty else 0.0
            )
            state["qty"] = new_qty
            state["cycle_cost"] += cost
            state["cycle_buy_shares"] += trade["shares"]
            if state["first_buy"] is None:
                state["first_buy"] = trade["date"]
            if trade.get("initial_stop") is not None:
                state["initial_stop"] = trade["initial_stop"]
            if trade.get("stop_price") is not None:
                state["stop_price"] = trade["stop_price"]
                state["stop_source"] = "manual"
                state["stop_updated"] = trade["date"]
            if trade.get("note"):
                state["note"] = trade["note"]
        else:
            if trade["shares"] > state["qty"] + EPS:
                raise PortfolioError(
                    "%s 在 %s 卖出 %d 股，超过当时持仓 %d 股"
                    % (
                        sym,
                        trade["date"],
                        trade["shares"],
                        int(round(state["qty"])),
                    )
                )
            proceeds = trade["price"] * trade["shares"] - trade["fee"]
            cost_removed = state["avg"] * trade["shares"]
            pnl = proceeds - cost_removed
            state["qty"] -= trade["shares"]
            state["realized"] += pnl
            state["cycle_realized"] += pnl
            state["cycle_sell_shares"] += trade["shares"]
            state["cycle_sell_proceeds"] += proceeds
            if state["qty"] <= EPS:
                state["qty"] = 0
                cycle_cost = float(state["cycle_cost"])
                closed.append(
                    {
                        "symbol": sym,
                        "name": state["name"],
                        "open_date": state["cycle_start"],
                        "close_date": trade["date"],
                        "buy_shares": int(state["cycle_buy_shares"]),
                        "sell_shares": int(state["cycle_sell_shares"]),
                        "avg_cost": (cycle_cost / state["cycle_buy_shares"])
                        if state["cycle_buy_shares"]
                        else 0.0,
                        "avg_sell": (
                            state["cycle_sell_proceeds"] / state["cycle_sell_shares"]
                        )
                        if state["cycle_sell_shares"]
                        else 0.0,
                        "realized_pnl": state["cycle_realized"],
                        "return_pct": (state["cycle_realized"] / cycle_cost)
                        if cycle_cost
                        else 0.0,
                        "trade_count": int(state["cycle_trade_count"]),
                        "violation": bool(state["cycle_violations"]),
                        "violation_reasons": list(state["cycle_violations"]),
                        "notes": list(state["cycle_notes"]),
                    }
                )
                state.update(
                    {
                        "avg": 0.0,
                        "cycle_cost": 0.0,
                        "cycle_buy_shares": 0,
                        "cycle_sell_shares": 0,
                        "cycle_sell_proceeds": 0.0,
                        "cycle_realized": 0.0,
                        "cycle_start": None,
                        "cycle_violations": [],
                        "cycle_notes": [],
                        "cycle_trade_count": 0,
                        "first_buy": None,
                    }
                )

    positions: List[Dict[str, Any]] = []
    for sym, state in states.items():
        if state["qty"] <= EPS:
            continue
        meta = meta_all.get(sym) or {}
        stop_price = meta.get("stop_price", state["stop_price"])
        initial_stop = meta.get("initial_stop", state["initial_stop"])
        positions.append(
            {
                "symbol": sym,
                "name": state["name"],
                "buy_date": state["first_buy"],
                "buy_price": state["avg"],
                "shares": int(round(state["qty"])),
                "initial_stop": initial_stop,
                "stop_price": stop_price,
                "stop_source": str(meta.get("stop_source") or state["stop_source"]),
                "stop_updated": str(meta.get("stop_updated") or state["stop_updated"] or ""),
                "note": str(meta.get("note") or state["note"] or ""),
                "realized_pnl": 0.0,
                "violation": bool(state["cycle_violations"]),
                "violation_reasons": list(state["cycle_violations"]),
            }
        )
    positions.sort(key=lambda r: str(r.get("buy_date") or ""), reverse=True)
    closed.sort(key=lambda r: str(r.get("close_date") or ""), reverse=True)

    clean_trades = []
    for trade in trades:
        row = dict(trade)
        row.pop("_seq", None)
        clean_trades.append(row)
    ledger["trades"] = clean_trades
    ledger["positions"] = positions
    ledger["closed"] = closed
    ledger["cash"] = derived_cash(ledger)
    return ledger


def trade_frame(ledger: Dict[str, Any]) -> pd.DataFrame:
    cols = [
        "trade_id", "date", "symbol", "name", "side", "price", "shares",
        "fee", "amount", "note", "forced", "block_reason",
    ]
    rows = []
    for trade in ledger.get("trades") or []:
        row = dict(trade)
        row["side"] = "买入" if trade.get("side") == "buy" else "卖出"
        row["amount"] = float(trade.get("price") or 0) * int(trade.get("shares") or 0)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=cols)
    for col in cols:
        if col not in frame.columns:
            frame[col] = None
    return frame[cols].sort_values(["date", "trade_id"], ascending=[False, False]).reset_index(drop=True)


def closed_frame(ledger: Dict[str, Any]) -> pd.DataFrame:
    cols = [
        "close_date", "symbol", "name", "open_date", "buy_shares", "sell_shares",
        "avg_cost", "avg_sell", "realized_pnl", "return_pct", "trade_count",
        "violation",
    ]
    frame = pd.DataFrame(ledger.get("closed") or [])
    if frame.empty:
        return pd.DataFrame(columns=cols)
    for col in cols:
        if col not in frame.columns:
            frame[col] = None
    return frame[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Load / save / mutation
# ---------------------------------------------------------------------------


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read the ledger; migrate V3.x static rows and V5.2.1 capital fields."""
    p = Path(path or DEFAULT_PATH)
    if not p.exists():
        return empty_ledger()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PortfolioError("持仓台账无法读取：%s" % exc) from exc
    if not isinstance(raw, dict):
        raise PortfolioError("持仓台账格式错误：根节点必须是对象")
    ledger = empty_ledger()
    old_cash = max(0.0, _cash_number(raw.get("cash")))
    ledger["cash"] = old_cash
    legacy_positions: List[Dict[str, Any]] = []
    positions = raw.get("positions") or []
    if isinstance(positions, list):
        for item in positions:
            try:
                legacy_positions.append(normalize_position(item))
            except PortfolioError:
                continue
    raw_trades = raw.get("trades") or []
    clean_trades: List[Dict[str, Any]] = []
    if isinstance(raw_trades, list):
        for item in raw_trades:
            try:
                clean_trades.append(normalize_trade(item))
            except PortfolioError:
                continue
    if not clean_trades and legacy_positions:
        clean_trades = _legacy_trades(legacy_positions)
    traded_symbols = {t["symbol"] for t in clean_trades}
    for pos in legacy_positions:
        if pos["symbol"] not in traded_symbols:
            clean_trades.extend(_legacy_trades([pos]))

    raw_meta = raw.get("position_meta") or {}
    meta: Dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    for pos in legacy_positions:
        meta.setdefault(pos["symbol"], _meta_from_position(pos))
    ledger["trades"] = clean_trades
    ledger["position_meta"] = meta
    _restore_capital_fields(ledger, raw, old_cash)
    equity = raw.get("equity") or []
    if isinstance(equity, list):
        ledger["equity"] = [
            x
            for x in equity
            if isinstance(x, dict) and x.get("date") and x.get("total_assets") is not None
        ][-MAX_EQUITY_POINTS:]
    ledger["updated_at"] = str(raw.get("updated_at") or ledger["updated_at"])
    return _rebuild_derived(ledger)


def _write_json(p: Path, ledger: Dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(ledger, ensure_ascii=False, indent=2, default=str)
    tmp = p.with_name(p.name + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, p)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def save(ledger: Dict[str, Any], path: Optional[Path] = None) -> Path:
    p = Path(path or DEFAULT_PATH)
    _rebuild_derived(ledger)
    _ensure_capital_fields(ledger)
    ledger["cash"] = derived_cash(ledger)
    ledger["schema_version"] = SCHEMA_VERSION
    ledger["updated_at"] = _now_iso()
    _write_json(p, ledger)
    return p


def add_trade(ledger: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """Append one buy/sell and immediately rebuild positions and P&L."""
    _ensure_capital_fields(ledger)
    trade = normalize_trade(kwargs)
    if trade["side"] == "sell":
        _rebuild_derived(ledger)
        held = next(
            (p for p in ledger.get("positions", []) if p["symbol"] == trade["symbol"]),
            None,
        )
        held_shares = int(held["shares"]) if held else 0
        if trade["shares"] > held_shares:
            raise PortfolioError(
                "%s 卖出 %d 股，超过当前持仓 %d 股"
                % (trade["symbol"], trade["shares"], held_shares)
            )
    prev_qty = 0
    if trade["side"] == "buy":
        _rebuild_derived(ledger)
        prev = next(
            (p for p in ledger.get("positions", []) if p["symbol"] == trade["symbol"]),
            None,
        )
        prev_qty = int(prev["shares"]) if prev else 0
        meta = ledger.setdefault("position_meta", {})
        if prev_qty <= 0:
            meta[trade["symbol"]] = {
                "initial_stop": trade.get("initial_stop"),
                "stop_price": trade.get("stop_price"),
                "stop_source": "manual" if trade.get("stop_price") else "none",
                "stop_updated": trade["date"],
                "note": trade.get("note") or "",
            }
        else:
            current = dict(meta.get(trade["symbol"]) or {})
            if trade.get("initial_stop") is not None:
                current["initial_stop"] = trade["initial_stop"]
            if trade.get("stop_price") is not None:
                current["stop_price"] = trade["stop_price"]
                current["stop_source"] = "manual"
                current["stop_updated"] = trade["date"]
            if trade.get("note"):
                current["note"] = trade["note"]
            meta[trade["symbol"]] = current
    ledger.setdefault("trades", []).append(trade)
    _rebuild_derived(ledger)
    return trade


def remove_trade(ledger: Dict[str, Any], trade_id: str) -> bool:
    _ensure_capital_fields(ledger)
    rows = ledger.setdefault("trades", [])
    kept = [t for t in rows if str(t.get("trade_id")) != str(trade_id)]
    if len(kept) == len(rows):
        return False
    ledger["trades"] = kept
    _rebuild_derived(ledger)
    return True


def upsert_position(ledger: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """Legacy helper: replace one symbol with a single opening buy trade.

    V5.2.1 keeps the V3.0 contract of this static-row helper: it never changes
    available cash, so total_capital absorbs the position cost.  Use
    add_trade for a real buy that must deduct cash.
    """
    pos = normalize_position(kwargs)
    _ensure_capital_fields(ledger)
    before = _net_cash_outflow(ledger, pos["symbol"])
    ledger["trades"] = [
        t for t in ledger.get("trades", []) if t.get("symbol") != pos["symbol"]
    ]
    ledger.setdefault("position_meta", {})[pos["symbol"]] = _meta_from_position(pos)
    ledger["trades"].append(_legacy_trades([pos])[0])
    after = _net_cash_outflow(ledger, pos["symbol"])
    _bump_total_capital(ledger, after - before)
    _rebuild_derived(ledger)
    return next(
        (p for p in ledger["positions"] if p["symbol"] == pos["symbol"]), pos
    )


def remove_position(ledger: Dict[str, Any], symbol: str) -> bool:
    """Legacy helper: delete every trade and the stop metadata for one symbol.

    As with upsert_position the static-row contract is preserved: removing the
    legacy row does not hand its cost back to available cash.
    """
    sym = str(symbol)
    _ensure_capital_fields(ledger)
    rows = list(ledger.get("trades") or [])
    before = _net_cash_outflow(ledger, sym)
    ledger["trades"] = [t for t in rows if t.get("symbol") != sym]
    (ledger.get("position_meta") or {}).pop(sym, None)
    if len(ledger["trades"]) == len(rows):
        return False
    _bump_total_capital(ledger, -before)
    _rebuild_derived(ledger)
    return True


def set_total_capital(ledger: Dict[str, Any], value: Any) -> float:
    """Set the account total capital (finite, non-negative); returns it."""
    num = _finite_float(value, "账户总资金")
    if num < 0:
        raise PortfolioError("账户总资金不能为负数")
    ledger["total_capital"] = num
    ledger["cash_adjustment"] = _adjustment_number(ledger)
    ledger["cash"] = derived_cash(ledger)
    return num


def adjust_cash(ledger: Dict[str, Any], value: Any) -> float:
    """V5.2.1 compatibility: set the manual cash adjustment absolutely.

    Kept as an absolute setter because existing callers and
    tests/test_portfolio_capital.py depend on that contract; new code should
    call set_cash_adjustment, which spells out the opening-cash meaning.
    """
    num = _finite_float(value, "现金微调")
    _ensure_capital_fields(ledger)
    ledger["cash_adjustment"] = num
    ledger["cash"] = derived_cash(ledger)
    return num


def set_cash_adjustment(ledger: Dict[str, Any], value: Any) -> float:
    """V5.3: set the opening cash adjustment absolutely (finite; may be +/-).

    opening balance = total_capital + cash_adjustment, so a negative value
    models cash spent before the trade log starts.  The ledger cash cache is
    refreshed immediately, making the change save()-safe.
    """
    num = _finite_float(value, "期初现金微调")
    _ensure_capital_fields(ledger)
    ledger["cash_adjustment"] = num
    ledger["cash"] = derived_cash(ledger)
    return num


def set_cash(ledger: Dict[str, Any], cash: Any) -> float:
    """V3.x compatibility: after the call derived_cash(ledger) == cash.

    Old callers only maintain available cash, so the capital figure is backed
    out: total_capital = cash + buys - sells.  New code should call
    set_total_capital / adjust_cash instead.
    """
    value = _finite_float(cash, "可用现金")
    if value < 0:
        raise PortfolioError("可用现金不能为负数")
    net_outflow = _net_cash_outflow(ledger)
    capital = value + net_outflow
    if capital < 0:
        ledger["total_capital"] = 0.0
        ledger["cash_adjustment"] = capital
    else:
        ledger["total_capital"] = capital
        ledger["cash_adjustment"] = 0.0
    ledger["cash"] = value
    return value


def set_stop(
    ledger: Dict[str, Any],
    symbol: str,
    *,
    stop_price: Any,
    initial_stop: Any = None,
    source: str = "manual",
    updated: Optional[str] = None,
) -> None:
    """Persist a stop separately from trades so rebuilding cannot erase it."""
    sym = _symbol(symbol)
    stop = _positive_float(stop_price, "当前止损价")
    meta = ledger.setdefault("position_meta", {})
    current = dict(meta.get(sym) or {})
    current["stop_price"] = stop
    if initial_stop not in (None, ""):
        current["initial_stop"] = _positive_float(initial_stop, "初始止损价")
    current.setdefault("initial_stop", None)
    current["stop_source"] = str(source)
    current["stop_updated"] = str(updated or datetime.now().strftime("%Y-%m-%d"))
    meta[sym] = current
    _rebuild_derived(ledger)


# ---------------------------------------------------------------------------
# Valuation and reporting
# ---------------------------------------------------------------------------


def _latest_bar(symbol: str, as_of: str) -> Dict[str, Any]:
    try:
        frame = data.load_bars(
            symbol, start="1990-01-01", end=as_of, as_of=as_of, adjust="none"
        )
    except Exception as exc:  # noqa: BLE001
        raise PortfolioError("%s 本地行情不可用：%s" % (symbol, exc)) from exc
    if frame is None or len(frame) == 0:
        raise PortfolioError("%s 在 %s 之前没有本地行情" % (symbol, as_of))
    row = frame.iloc[-1]
    bar_date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
    close = float(row["close"])
    if not (close > 0):
        raise PortfolioError("%s 最新收盘价无效" % symbol)
    prev_close: Optional[float] = None
    if len(frame) >= 2:
        try:
            value = float(frame.iloc[-2]["close"])
            prev_close = value if value > 0 else None
        except Exception:  # noqa: BLE001
            prev_close = None
    return {"date": bar_date, "close": close, "prev_close": prev_close}


def mark_to_market(
    ledger: Dict[str, Any],
    as_of: Optional[str] = None,
    *,
    price_loader: Optional[Any] = None,
    latest_trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Value every open position against the local PIT cache.

    V6.4.0: when latest_trade_date is supplied, staleness is measured against
    that market-wide latest day instead of the user-selected as_of.  This is
    what the portfolio warning banner needs: a quote from 10-29 is stale on a
    day whose latest available bar is 10-30, even if the page is showing a
    historical as_of.
    """
    if as_of is None:
        try:
            as_of = data.get_latest_trade_date().isoformat()
        except Exception as exc:  # noqa: BLE001
            raise PortfolioError("无法确定本地最新交易日：%s" % exc) from exc
    as_of = _as_date(as_of, "估值日")
    stale_against = _as_date(latest_trade_date, "最新交易日") if latest_trade_date else as_of
    _rebuild_derived(ledger)
    loader = price_loader or (lambda symbol, day: _latest_bar(symbol, day))
    net_outflow = _net_cash_outflow(ledger)
    total_capital = _capital_number(ledger, net_outflow)
    cash_adjustment = _adjustment_number(ledger)
    cash = total_capital - net_outflow + cash_adjustment
    ledger["cash"] = cash
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    for pos in ledger.get("positions", []):
        symbol = pos["symbol"]
        try:
            quote = loader(symbol, as_of)
        except Exception as exc:  # noqa: BLE001
            errors.append("%s: %s" % (symbol, exc))
            continue
        price = float(quote["close"])
        bar_date = str(quote["date"])
        shares = int(pos["shares"])
        cost = float(pos["buy_price"]) * shares
        market_value = price * shares
        pnl = market_value - cost
        stop = pos.get("stop_price")
        stop = float(stop) if stop not in (None, "") else None
        breached = bool(stop is not None and price < stop)
        distance = ((price - stop) / price * 100.0) if stop else None
        prev_close = quote.get("prev_close")
        try:
            prev_close = float(prev_close) if prev_close not in (None, "") else None
        except (TypeError, ValueError):
            prev_close = None
        if prev_close is not None and not (prev_close > 0):
            prev_close = None
        day_pnl = (price - prev_close) * shares if prev_close is not None else None
        day_pnl_pct = (price / prev_close - 1.0) if prev_close is not None else None
        rows.append({
            "symbol": symbol,
            "name": pos.get("name") or symbol,
            "buy_date": pos.get("buy_date"),
            "buy_price": float(pos["buy_price"]),
            "shares": shares,
            "initial_stop": pos.get("initial_stop"),
            "stop_price": stop,
            "stop_source": pos.get("stop_source"),
            "price": price,
            "price_date": bar_date,
            "prev_close": prev_close,
            "market_value": market_value,
            "cost": cost,
            "pnl": pnl,
            "pnl_pct": pnl / cost if cost else 0.0,
            "day_pnl": day_pnl,
            "day_pnl_pct": day_pnl_pct,
            "weight": 0.0,
            "breached": breached,
            "distance_to_stop_pct": distance,
            "stop_near": bool(distance is not None and 0 <= distance < 2.0),
            "stale": bar_date < stale_against,
            "quote_source": quote.get("source") or "",
            "quote_label": quote.get("source_label") or "",
            "quote_lag_days": quote.get("lag_days"),
            "violation": bool(pos.get("violation")),
            "violation_reasons": list(pos.get("violation_reasons") or []),
            "realized_pnl": 0.0,
        })
    market_value = sum(r["market_value"] for r in rows)
    total_cost = sum(r["cost"] for r in rows)
    total_assets = cash + market_value
    covered = [r for r in rows if r.get("day_pnl") is not None]
    today_pnl = sum(float(r["day_pnl"]) for r in covered) if covered else None
    prev_value = sum(
        float(r["price"] - r["day_pnl"] / r["shares"]) * r["shares"]
        for r in covered
    ) if covered else 0.0
    for row in rows:
        row["weight"] = row["market_value"] / total_assets if total_assets else 0.0
    rows.sort(key=lambda r: (not r["breached"], -(r["market_value"] or 0)))
    realized_total = sum(float(c.get("realized_pnl") or 0.0) for c in ledger.get("closed") or [])
    stale_symbols = [r["symbol"] for r in rows if r.get("stale")]
    return {
        "as_of": as_of,
        "latest_trade_date": stale_against,
        "stale": bool(stale_symbols),
        "stale_symbols": stale_symbols,
        "stale_message": "当前价格非最新，盈亏计算可能失真，请点击刷新。" if stale_symbols else "",
        "cash": cash,
        "total_capital": total_capital,
        "cash_adjustment": cash_adjustment,
        "derived_cash": cash,
        "total_assets": total_assets,
        "market_value": market_value,
        "total_cost": total_cost,
        "pnl": market_value - total_cost,
        "pnl_pct": (market_value - total_cost) / total_cost if total_cost else 0.0,
        "realized_pnl": realized_total,
        "today_pnl": today_pnl,
        "today_pnl_pct": (today_pnl / prev_value) if (today_pnl is not None and prev_value) else None,
        "today_pnl_covered": len(covered),
        "position_pct": (market_value / total_assets) if total_assets else 0.0,
        "positions": rows,
        "breaches": [r["symbol"] for r in rows if r["breached"]],
        "price_errors": errors,
        "prices_ok": not errors,
        "closed": list(ledger.get("closed") or []),
        "updated_at": _now_iso(),
    }


def record_equity(
    ledger: Dict[str, Any],
    as_of: Optional[str] = None,
    *,
    price_loader: Optional[Any] = None,
) -> Dict[str, Any]:
    """Append/replace one point in the daily total-asset history."""
    val = mark_to_market(ledger, as_of=as_of, price_loader=price_loader)
    if not val["prices_ok"]:
        raise PortfolioError("估值不完整，未记录净值：%s" % "；".join(val["price_errors"]))
    point = {
        "date": val["as_of"],
        "cash": round(val["cash"], 2),
        "market_value": round(val["market_value"], 2),
        "total_assets": round(val["total_assets"], 2),
        "pnl": round(val["pnl"], 2),
        "positions": len(val["positions"]),
    }
    history = [x for x in ledger.get("equity", []) if x.get("date") != point["date"]]
    history.append(point)
    history.sort(key=lambda x: str(x.get("date")))
    ledger["equity"] = history[-MAX_EQUITY_POINTS:]
    return val


def equity_frame(ledger: Dict[str, Any]) -> pd.DataFrame:
    cols = ["date", "total_assets", "cash", "market_value", "pnl", "positions"]
    frame = pd.DataFrame(ledger.get("equity") or [])
    if frame.empty:
        return pd.DataFrame(columns=cols)
    for col in cols:
        if col not in frame.columns:
            frame[col] = None
    return frame[cols].sort_values("date").reset_index(drop=True)


def update_atr_stops(
    ledger: Dict[str, Any],
    as_of: Optional[str] = None,
    *,
    stop_mult: float = 2.0,
    atr_loader: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Replace each static stop with close - stop_mult * ATR(14)."""
    if as_of is None:
        as_of = data.get_latest_trade_date().isoformat()
    as_of = _as_date(as_of, "估值日")
    loader = atr_loader or (lambda symbol, day: data.price_atr(symbol, day))
    out: List[Dict[str, Any]] = []
    for pos in ledger.get("positions", []):
        info = loader(pos["symbol"], as_of)
        if not isinstance(info, dict):
            info = {"price": info, "atr14": None}
        price = float(info.get("price") or 0)
        atr = info.get("atr14")
        if not price or atr is None:
            out.append({"symbol": pos["symbol"], "ok": False,
                        "error": "ATR(14) 不可用"})
            continue
        atr = float(atr)
        if not (atr > 0):
            out.append({"symbol": pos["symbol"], "ok": False,
                        "error": "ATR(14) <= 0"})
            continue
        stop = round(price - float(stop_mult) * atr, 4)
        old = pos.get("stop_price")
        set_stop(
            ledger,
            pos["symbol"],
            stop_price=stop,
            initial_stop=pos.get("initial_stop"),
            source="atr",
            updated=as_of,
        )
        out.append({
            "symbol": pos["symbol"], "ok": True, "price": price,
            "atr14": atr, "old_stop": old, "new_stop": stop,
            "distance_pct": (price - stop) / price,
        })
    return out


def export_csv(valuation: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "代码", "名称", "买入日", "买入价", "股数", "初始止损价", "当前止损价",
        "最新价", "数据日", "市值", "成本", "浮动盈亏", "浮动盈亏%",
        "止损状态", "距止损%", "数据滞后", "今日盈亏", "违规建仓",
    ])
    for r in valuation.get("positions", []):
        writer.writerow([
            r["symbol"], r["name"], r["buy_date"], "%.4f" % r["buy_price"],
            r["shares"],
            "" if r.get("initial_stop") is None else "%.4f" % r["initial_stop"],
            "" if r.get("stop_price") is None else "%.4f" % r["stop_price"],
            "%.4f" % r["price"], r["price_date"], "%.2f" % r["market_value"],
            "%.2f" % r["cost"], "%.2f" % r["pnl"], "%.4f%%" % (r["pnl_pct"] * 100),
            "BREACHED" if r["breached"] else "OK",
            "" if r.get("distance_to_stop_pct") is None
            else "%.4f%%" % r["distance_to_stop_pct"],
            "YES" if r.get("stale") else "NO",
            "" if r.get("day_pnl") is None else "%.2f" % r["day_pnl"],
            "YES" if r.get("violation") else "NO",
        ])
    writer.writerow([])
    writer.writerow(["账户", "可用现金", "持仓市值", "总资产", "总浮盈", "估值日"])
    writer.writerow([
        "", "%.2f" % valuation["cash"], "%.2f" % valuation["market_value"],
        "%.2f" % valuation["total_assets"], "%.2f" % valuation["pnl"],
        valuation["as_of"],
    ])
    return "﻿" + buf.getvalue()


def breach_summary(valuation: Dict[str, Any]) -> Dict[str, Any]:
    breaches = [r for r in valuation.get("positions", []) if r.get("breached")]
    return {
        "count": len(breaches),
        "symbols": [r["symbol"] for r in breaches],
        "blocked": bool(breaches),
        "message": (
            "组合存在止损击穿：%s；风控与雷达已阻断新增买入，请先处理持仓。"
            % "、".join("%s(%s)" % (r["symbol"], r["name"]) for r in breaches)
            if breaches else ""
        ),
    }
