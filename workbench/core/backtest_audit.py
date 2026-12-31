# -*- coding: utf-8 -*-
"""Independent ledger audit for one backtest result (V7.4.0).

Why this module exists
----------------------
The engine already enforces T+1, whole lots, limit boards and two-sided cost in
the fill path.  What it could not do is prove its own books.  This module
replays the *recorded fills* from scratch -- its own cash variable, its own lot
queue, its own cost-basis maths -- and compares the replay against the numbers
the engine published.  It never imports the engine and never calls an engine
bookkeeping helper, so a bug in the engine cannot hide behind a bug here.

What is checked
---------------
1. cash ledger  : replay execution notional and charges (legacy: all-in price)
2. cost basis   : net sale proceeds minus FIFO cost including buy-side charges
3. cost_amount  : check the configured bps or fixed fee schedule and breakdown
4. timing       : fill_bar_index == bar_index and signal_bar_index + 1 == fill_bar_index
5. equity curve : with bars, rebuilt mark-to-market equity must match the
                  published curve; without bars only flat-book bars can be
                  verified (cash must equal equity there).
6. fill venue   : with bars, market execution price (before charges) must sit inside that bar's
                  [low, high] band (0.5% slack); a price outside the day's
                  range is a fill that could not have happened.
7. fill identity: order_id must be unique, qty positive, and the recorded
                  fills must already come in non-decreasing bar order.

Outputs feed verdict.py (passed False -> red) and backtest_brief.py (the
【引擎自审】 prompt line).  Missing evidence is reported as status
"insufficient" with passed None -- it is never dressed up as a pass.
"""
from __future__ import annotations

from datetime import datetime
from math import isclose
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "v7.4.0"

STATUS_OK = "ok"
STATUS_MISMATCH = "mismatch"
STATUS_INSUFFICIENT = "insufficient"

TOLERANCE = 1e-6
ABS_TOLERANCE = 1e-4
PRICE_BAND_SLACK = 0.005

NOTE_INSUFFICIENT = "未自审 = 未检验，不得当作通过。"


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _close(a: Optional[float], b: Optional[float], tol: float = ABS_TOLERANCE) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol + TOLERANCE * max(abs(float(a)), abs(float(b)))


def _fills(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = result.get("fills")
    if not isinstance(rows, list):
        return []
    return [item for item in rows if isinstance(item, dict)]


def _bar_index(fill: Dict[str, Any], fallback: int) -> int:
    for key in ("fill_bar_index", "bar_index"):
        try:
            return int(fill.get(key))
        except (TypeError, ValueError):
            continue
    return int(fallback)


def _equity_points(result: Dict[str, Any]) -> List[Tuple[str, float]]:
    rows = result.get("equity_curve")
    if not isinstance(rows, list):
        return []
    out: List[Tuple[str, float]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        value = _num(item.get("equity"))
        if value is None:
            continue
        out.append((str(item.get("date") or ""), value))
    return out


def _bar_frame(bars: Any) -> List[Tuple[str, float]]:
    """(date, close) pairs from a DataFrame-like bars payload."""
    if bars is None:
        return []
    try:
        dates = list(bars["date"])
        closes = list(bars["close"])
    except (TypeError, KeyError, IndexError):
        return []
    out: List[Tuple[str, float]] = []
    for day, close in zip(dates, closes):
        value = _num(close)
        if value is None:
            continue
        text = str(day)[:10]
        try:
            text = datetime.fromisoformat(str(day)).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        out.append((text, value))
    return out


def _bar_ranges(bars: Any) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """date -> (low, high) from a DataFrame-like bars payload."""
    if bars is None:
        return {}
    try:
        dates = list(bars["date"])
        lows = list(bars["low"])
        highs = list(bars["high"])
    except (TypeError, KeyError, IndexError):
        return {}
    out: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for day, low, high in zip(dates, lows, highs):
        text = str(day)[:10]
        try:
            text = datetime.fromisoformat(str(day)).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        out[text] = (_num(low), _num(high))
    return out


def _expected_cost(fill: Dict[str, Any], constraints: Dict[str, Any],
                   gross: Optional[float], side: str, tol: float) -> Tuple[Optional[float], bool]:
    breakdown = fill.get("fee_breakdown")
    schedule = constraints.get("fee_model")
    if isinstance(breakdown, dict):
        keys = ("commission", "stamp_duty", "transfer_fee")
        parts = [_num(breakdown.get(key)) for key in keys]
        if any(part is None or part < 0 for part in parts):
            return None, False
        total = sum(parts)
        valid = (side in ("buy", "sell") and (side != "buy" or parts[1] == 0)
                 and _close(_num(breakdown.get("total")), total, tol)
                 and breakdown.get("side", side) == side)
        if gross is not None and "notional" in breakdown:
            valid = valid and _close(_num(breakdown.get("notional")), gross, tol)
        if not isinstance(schedule, dict):
            schedule = breakdown.get("model")
        if isinstance(schedule, dict) and gross is not None:
            rates = [_num(schedule.get(key)) for key in
                     ("commission_rate", "min_commission", "stamp_duty", "transfer_fee")]
            if any(rate is None or rate < 0 for rate in rates):
                return total, False
            commission, minimum, stamp, transfer = rates
            expected = (round(max(gross * commission, minimum), 4),
                        round(gross * stamp, 4) if side == "sell" else 0.0,
                        round(gross * transfer, 4))
            return sum(expected), valid and all(_close(a, b, tol) for a, b in zip(parts, expected))
        return total, valid
    if isinstance(schedule, dict):
        return None, False
    bps = _num(fill.get("cost_bps"))
    configured_bps = _num(constraints.get("cost_bps_per_side"))
    if configured_bps is not None:
        if bps is not None and not _close(bps, configured_bps, tol):
            return None, False
        bps = configured_bps
    if gross is None or bps is None:
        return None, "execution_price" not in fill
    return gross * bps / 1e4, bps >= 0


def _insufficient(start_cash, fills, reasons, abs_tolerance) -> Dict[str, Any]:
    return {
        "status": STATUS_INSUFFICIENT,
        "passed": None,
        "schema_version": SCHEMA_VERSION,
        "initial_cash": start_cash,
        "equity_difference": None,
        "cash_difference": None,
        "executions": len(fills),
        "fills": len(fills),
        "buy_count": 0,
        "sell_count": 0,
        "fill_mismatch_indexes": [],
        "timing_mismatch_indexes": [],
        "fee_mismatch_indexes": [],
        "position_mismatch_symbols": [],
        "realized_pnl_difference": None,
        "cash_ledger": [],
        "checked_equity_points": 0,
        "tolerance": abs_tolerance,
        "reasons": reasons,
        "note": NOTE_INSUFFICIENT,
    }


def audit_run(result: Dict[str, Any], *, initial_cash: Optional[float] = None,
              bars: Any = None, abs_tolerance: float = ABS_TOLERANCE) -> Dict[str, Any]:
    """Replay one engine result and report every bookkeeping mismatch."""
    tol = float(abs_tolerance)
    if not isinstance(result, dict):
        result = {}
    constraints = result.get("constraints") if isinstance(result.get("constraints"), dict) else {}
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    start_cash = _num(initial_cash)
    if start_cash is None:
        start_cash = _num(constraints.get("initial_cash"))
    if start_cash is None:
        start_cash = _num(metrics.get("initial_cash"))
    fills = _fills(result)
    equity = _equity_points(result)

    reasons: List[str] = []
    declared_total = _num(result.get("fills_total"))
    if declared_total is not None and int(declared_total) > len(fills):
        reasons.append(
            "成交明细被截断（声明 %d 笔，实际带出 %d 笔），无法完整重放账本"
            % (int(declared_total), len(fills))
        )
    if start_cash is None:
        reasons.append("结果里没有初始资金，无法重放现金账本")
    if not fills:
        reasons.append("结果里没有逐笔成交（fills 为空或被 compact 丢弃），无法独立重放")
    if not equity:
        reasons.append("结果里没有净值曲线（equity_curve），无法复核净值")
    if reasons:
        return _insufficient(start_cash, fills, reasons, tol)

    buy_count = 0
    sell_count = 0
    cash = float(start_cash)
    lots: List[Dict[str, float]] = []
    cash_ledger: List[Dict[str, Any]] = []
    fill_mismatch: List[int] = []
    timing_mismatch: List[int] = []
    fee_mismatch: List[int] = []
    realized_diff = 0.0
    cash_diff = 0.0
    cash_checked = False
    position = 0.0
    cash_by_bar: Dict[int, float] = {}
    position_by_bar: Dict[int, float] = {}
    price_band: List[int] = []
    invalid_qty: List[int] = []
    duplicate_orders: List[str] = []
    out_of_order: List[int] = []

    ranges = _bar_ranges(bars)
    seen_orders: Dict[str, int] = {}
    for fill in fills:
        oid = str(fill.get("order_id") or "").strip()
        if not oid:
            continue
        if oid in seen_orders:
            duplicate_orders.append(oid)
        else:
            seen_orders[oid] = 1
    seq = [(_bar_index(fill, pos), pos, fill) for pos, fill in enumerate(fills)]
    out_of_order = [idx for idx in range(1, len(seq)) if seq[idx][0] < seq[idx - 1][0]]
    ordered = sorted(seq, key=lambda item: (item[0], item[1]))
    for bar, offset, fill in ordered:
        side = str(fill.get("side") or "").lower()
        qty = _num(fill.get("qty")) or 0.0
        price = _num(fill.get("fill_price"))
        if price is None:
            fill_mismatch.append(bar)
            reasons.append("成交 %d：没有成交价" % bar)
            continue
        if qty <= 0:
            invalid_qty.append(bar)
            reasons.append("成交 %d：数量 %.4f 不是正数" % (bar, qty))
            continue
        # Legacy engine records expose their gross open as ref_price. A row
        # without either gross price or fee metadata used fill_price directly.
        modern = "execution_price" in fill
        reference = _num(fill.get("ref_price"))
        execution = _num(fill.get("execution_price")) if modern else reference
        if ((modern and execution is None) or (execution is not None and execution <= 0)
                or (execution is None and price <= 0)):
            fill_mismatch.append(bar)
            reasons.append("成交 %d：没有有效的税费前成交价" % bar)
            continue
        market_price = execution if execution is not None else price
        gross = qty * execution if execution is not None else None
        expected_cost, fee_valid = _expected_cost(fill, constraints, gross, side, tol)
        recorded_cost = _num(fill.get("cost_amount"))
        if (not fee_valid or (modern and recorded_cost is None)
                or (recorded_cost is not None and recorded_cost < 0)
                or (expected_cost is not None and not _close(expected_cost, recorded_cost, tol))):
            fee_mismatch.append(bar)
        cash_amount = qty * price
        if modern:
            # Verify displayed price against the recorded amount, but replay with
            # independently recomputed (unrounded) cost to avoid accumulating
            # report rounding error across hundreds of fills.
            if recorded_cost is not None:
                signed_cost = recorded_cost if side == "buy" else -recorded_cost
                if abs(price - (gross + signed_cost) / qty) > 5.01e-7 + 5.01e-7 / qty:
                    fill_mismatch.append(bar)
                    reasons.append("成交 %d：含费单价与成交额、费用不一致" % bar)
            replay_cost = expected_cost if expected_cost is not None else recorded_cost
            if replay_cost is not None:
                cash_amount = gross + (replay_cost if side == "buy" else -replay_cost)
        fill_day = str(fill.get("date") or "")[:10]
        band = ranges.get(fill_day)
        if band is not None and band[0] is not None and band[1] is not None:
            low, high = band
            if market_price < low * (1 - PRICE_BAND_SLACK) or market_price > high * (1 + PRICE_BAND_SLACK):
                price_band.append(bar)
                reasons.append(
                    "成交 %d（%s）：价 %.4f 不在当日 [%.4f, %.4f] 区间，成交不可能发生"
                    % (bar, fill_day, market_price, low, high))
        if side == "buy":
            buy_count += 1
            cash -= cash_amount
            lots.append({"qty": qty, "price": cash_amount / qty, "bar": bar})
            position += qty
        elif side == "sell":
            sell_count += 1
            cash += cash_amount
            remaining = qty
            cost_basis = 0.0
            keep: List[Dict[str, float]] = []
            for lot in lots:
                if remaining <= 0 or (constraints.get("t_plus_1") and lot["bar"] >= bar):
                    keep.append(lot)
                    continue
                take = min(lot["qty"], remaining)
                lot["qty"] -= take
                remaining -= take
                cost_basis += take * lot["price"]
                if lot["qty"] > 1e-9:
                    keep.append(lot)
            lots = keep
            position -= qty
            if remaining > 1e-6:
                fill_mismatch.append(bar)
                reasons.append("成交 %d：卖出数量超过账本持仓（超卖 %.4f 股）" % (bar, remaining))
            recorded = _num(fill.get("realized_pnl"))
            rebuilt = cash_amount - cost_basis
            if recorded is None:
                fill_mismatch.append(bar)
                reasons.append("成交 %d：缺少已实现盈亏，无法复核" % bar)
            else:
                realized_diff = max(realized_diff, abs(rebuilt - recorded))
                if not _close(rebuilt, recorded, tol):
                    fill_mismatch.append(bar)
                    reasons.append("成交 %d：已实现盈亏重放 %.4f ≠ 记录 %.4f"
                                   % (bar, rebuilt, recorded))
        else:
            fill_mismatch.append(bar)
            reasons.append("成交 %d：side=%r 不是 buy/sell" % (bar, fill.get("side")))
            continue

        if cash < -tol:
            fill_mismatch.append(bar)
            reasons.append("成交 %d：重放现金为负（%.4f 元），账本不可能出现" % (bar, cash))

        if "cash_after" in fill:
            reported_cash = _num(fill.get("cash_after"))
            if reported_cash is not None:
                cash_diff = max(cash_diff, abs(cash - reported_cash))
                cash_checked = True
            if reported_cash is None or not (
                    isclose(cash, reported_cash, rel_tol=1e-12, abs_tol=tol) if modern
                    else _close(cash, reported_cash, tol)):
                fill_mismatch.append(bar)
                reasons.append("成交 %d：重放现金与该笔记录现金不一致" % bar)

        bad_timing = False
        fill_bar = fill.get("fill_bar_index")
        if fill_bar is not None:
            try:
                bad_timing = int(fill_bar) != int(fill.get("bar_index", bar))
            except (TypeError, ValueError):
                bad_timing = True
        signal_bar = fill.get("signal_bar_index")
        if signal_bar is not None:
            try:
                bad_timing = bad_timing or int(signal_bar) + 1 != int(bar)
            except (TypeError, ValueError):
                bad_timing = True
        if bad_timing:
            timing_mismatch.append(bar)

        cash_by_bar[bar] = cash
        position_by_bar[bar] = position
        cash_ledger.append({
            "index": bar,
            "order_id": fill.get("order_id"),
            "date": fill.get("date"),
            "side": side,
            "qty": qty,
            "fill_price": price,
            "execution_price": market_price,
            "cost_amount": recorded_cost,
            "cash_amount": round(cash_amount, 6),
            "reason": fill.get("reason"),
            "cash_after": round(cash, 4),
            "position_after": round(position, 4),
        })

    closes = _bar_frame(bars)
    equity_difference: Optional[float] = None
    checked = 0
    if closes:
        close_by_date = {day: value for day, value in closes}
        index_of = {day: i for i, (day, _) in enumerate(closes)}
        running_cash = float(start_cash)
        running_position = 0.0
        cash_series: List[float] = []
        position_series: List[float] = []
        for i in range(len(closes)):
            if i in cash_by_bar:
                running_cash = cash_by_bar[i]
                running_position = position_by_bar[i]
            cash_series.append(running_cash)
            position_series.append(running_position)
        diffs = []
        for day, published in equity:
            idx = index_of.get(day)
            if idx is None:
                continue
            rebuilt = cash_series[idx] + position_series[idx] * close_by_date[day]
            diffs.append(abs(rebuilt - published))
        if diffs:
            equity_difference = max(diffs)
            checked = len(diffs)
            if equity_difference > tol:
                reasons.append("净值曲线对不上：最大差 %.4f 元（%d 个点已核对）"
                               % (equity_difference, checked))
        else:
            reasons.append("行情日期与净值曲线的日期没有交集，净值未核对")
    else:
        diffs = []
        for i, (day, published) in enumerate(equity):
            if i in position_by_bar:
                if abs(position_by_bar[i]) > 1e-9:
                    continue
                diffs.append(abs(cash_by_bar[i] - published))
            elif i == 0:
                diffs.append(abs(start_cash - published))
        if diffs:
            equity_difference = max(diffs)
            checked = len(diffs)
            if equity_difference > tol:
                reasons.append("空仓区间净值与现金不一致：最大差 %.4f 元（%d 个点已核对）"
                               % (equity_difference, checked))
        reasons.append("未提供行情数据，净值只在空仓区间与首根核对")

    if fill_mismatch:
        reasons.append("%d 笔成交的现金/持仓/已实现盈亏对不上：%s"
                       % (len(set(fill_mismatch)), sorted(set(fill_mismatch))[:10]))
    if fee_mismatch:
        reasons.append("%d 笔成交的费用金额对不上：%s"
                       % (len(set(fee_mismatch)), sorted(set(fee_mismatch))[:10]))
    if timing_mismatch:
        reasons.append("%d 笔成交的成交时点不符合“信号收盘→次根开盘”：%s"
                       % (len(set(timing_mismatch)), sorted(set(timing_mismatch))[:10]))
    if price_band:
        reasons.append("%d 笔成交价落在当日最高最低价之外：%s"
                       % (len(set(price_band)), sorted(set(price_band))[:10]))
    if duplicate_orders:
        reasons.append("order_id 重复 %d 个：%s"
                       % (len(set(duplicate_orders)), sorted(set(duplicate_orders))[:5]))
    if invalid_qty:
        reasons.append("%d 笔成交数量非正：%s"
                       % (len(set(invalid_qty)), sorted(set(invalid_qty))[:10]))
    if out_of_order:
        reasons.append("成交明细顺序早于前一笔（第 %s 笔），引擎不应倒序成交"
                       % sorted(set(out_of_order))[:10])

    passed = not (fill_mismatch or fee_mismatch or timing_mismatch or price_band
                  or duplicate_orders or invalid_qty or out_of_order)
    if equity_difference is not None and equity_difference > tol:
        passed = False
    if "final_cash" in metrics:
        reported_final = _num(metrics.get("final_cash"))
        if reported_final is not None:
            cash_checked = True
            cash_diff = max(cash_diff, abs(cash - reported_final))
        if reported_final is None or not isclose(cash, reported_final, rel_tol=1e-12, abs_tol=tol):
            passed = False
            reasons.append("期末现金：重放现金与报告不一致")
    status = STATUS_OK if passed else STATUS_MISMATCH
    if status == STATUS_OK:
        reasons = []
    return {
        "status": status,
        "passed": bool(passed),
        "schema_version": SCHEMA_VERSION,
        "initial_cash": start_cash,
        "final_cash": round(cash, 4),
        "equity_difference": (None if equity_difference is None
                              else round(float(equity_difference), 6)),
        "cash_difference": round(cash_diff, 6) if cash_checked else None,
        "executions": len(fills),
        "fills": len(fills),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "fill_mismatch_indexes": sorted(set(fill_mismatch))[:20],
        "timing_mismatch_indexes": sorted(set(timing_mismatch))[:20],
        "fee_mismatch_indexes": sorted(set(fee_mismatch))[:20],
        "price_band_violations": sorted(set(price_band))[:20],
        "duplicate_order_ids": sorted(set(duplicate_orders))[:20],
        "invalid_qty_indexes": sorted(set(invalid_qty))[:20],
        "out_of_order_indexes": sorted(set(out_of_order))[:20],
        "position_mismatch_symbols": [],
        "realized_pnl_difference": round(float(realized_diff), 6),
        "cash_ledger": cash_ledger[:200],
        "checked_equity_points": checked,
        "tolerance": tol,
        "reasons": reasons,
        "note": ("重放只读 fills，不调用引擎记账函数；自审通过只说明账面自洽，"
                 "不说明策略有效。"),
    }


def audit_payload(payload: Dict[str, Any], *, initial_cash: Optional[float] = None,
                  bars: Any = None) -> Dict[str, Any]:
    """Audit either a saved run payload (manifest + result) or a bare result."""
    if not isinstance(payload, dict):
        return audit_run({}, initial_cash=initial_cash, bars=bars)
    result = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    if initial_cash is None:
        manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
        params = manifest.get("parameters") if isinstance(manifest.get("parameters"), dict) else {}
        initial_cash = params.get("initial_cash")
    return audit_run(result, initial_cash=initial_cash, bars=bars)


def format_line(audit: Optional[Dict[str, Any]]) -> str:
    """One Chinese line for the prompt / UI."""
    if not isinstance(audit, dict) or not audit:
        return "未自审（未检验，不得作为实盘依据）"
    status = str(audit.get("status") or "")
    if status == STATUS_OK:
        diff = audit.get("equity_difference")
        text = ("净值差 %.4f 元" % float(diff)) if diff is not None else "净值未核对"
        return "通过（%s / 成交 %d 笔）" % (text, int(audit.get("executions") or 0))
    if status == STATUS_MISMATCH:
        reasons = audit.get("reasons") or ["账面不一致"]
        return "未通过：%s" % "；".join(str(x) for x in reasons[:2])
    return "未自审（%s）" % "；".join(str(x) for x in (audit.get("reasons") or [])[:1])


def summarise(audit: Dict[str, Any]) -> str:
    line = format_line(audit)
    if not isinstance(audit, dict):
        return line
    return "%s｜成交 %d 笔｜核对净值点 %d" % (
        line,
        int(audit.get("executions") or 0),
        int(audit.get("checked_equity_points") or 0),
    )
