# -*- coding: utf-8 -*-
"""V6.0 止损建议：移动止损与时间止损（只读纯函数，仅生成建议）。

* 移动止损：持仓期最高价回撤达到阈值即建议控制风险。可选 take_profit_pct
  激活门槛，语义对齐 scripts/quant_mcp.py 中 BacktestEngine 的 trailing：
  峰值浮盈达到门槛后规则才激活，止损价 = 峰值 * (1 - 回撤%)。
* 时间止损：按持仓交易日数（工作日近似，不含法定节假日）判断，达到上限即
  建议清仓。调用方若拥有真实交易日历，可通过 trading_days/held_days 注入。

本模块不写订单、不改台账、不修改 BacktestEngine 的默认行为；所有返回值只含
JSON 原生类型，orders 恒为空列表，建议仅供界面/风控展示。
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

DEFAULT_TRAILING_PCT = 0.08
DEFAULT_MAX_HOLDING_DAYS = 20
NEAR_PCT = 2.0
SAFETY = "仅生成止损建议；不写订单、不改台账、不改变 BacktestEngine 默认行为。"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: Any, ndigits: int = 4) -> Optional[float]:
    number = _finite(value)
    return None if number is None else round(number, ndigits)


def _text(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    return str(value)


def _first_finite(row: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        value = _finite(row.get(key))
        if value is not None:
            return value
    return None


def _first_text(row: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = _text(row.get(key))
        if value is not None:
            return value
    return None


def trading_days_held(buy_date: Any, as_of: Any = None) -> Optional[int]:
    """Sessions held between buy_date and as_of (weekdays; holidays ignored).

    The buy day itself counts as session 0 (bought at today's close => 0 held).
    Invalid dates return None; as_of defaults to today. Callers that own a real
    exchange calendar should pass an explicit count instead.
    """
    if as_of is None:
        as_of = datetime.now().date()
    try:
        start = pd.Timestamp(str(buy_date)).normalize()
        end = pd.Timestamp(str(as_of)).normalize()
    except Exception:
        return None
    if pd.isna(start) or pd.isna(end):
        return None
    if end < start:
        return 0
    try:
        return max(0, int(len(pd.bdate_range(start=start, end=end))) - 1)
    except Exception:
        return None


def trailing_stop(
    entry_price: Any,
    current_price: Any,
    *,
    peak_price: Any = None,
    trail_pct: Any = DEFAULT_TRAILING_PCT,
    take_profit_pct: Any = 0.0,
) -> Dict[str, Any]:
    """Advice-only trailing stop for one position (no order, no state).

    peak_price is the highest price since entry (intraday high, matching the
    backtest engine). When it is missing the rule falls back to
    max(entry, current) and flags peak_source="fallback" so callers can show a
    data-quality warning instead of pretending the peak is real.
    """
    entry = _finite(entry_price)
    current = _finite(current_price)
    if entry is None or entry <= 0:
        raise ValueError("entry_price 必须大于 0")
    if current is None or current <= 0:
        raise ValueError("current_price 必须大于 0")
    trail = _finite(trail_pct)
    if trail is None or trail < 0 or trail >= 1:
        raise ValueError("trail_pct 必须在 [0, 1) 内")
    take_profit = _finite(take_profit_pct)
    if take_profit is None:
        take_profit = 0.0
    if take_profit < 0 or take_profit >= 1:
        raise ValueError("take_profit_pct 必须在 [0, 1) 内")

    peak_input = _finite(peak_price)
    floor_peak = max(entry, current)
    if peak_input is not None and peak_input > 0:
        peak = max(floor_peak, peak_input)
        peak_source = "input"
    else:
        peak = floor_peak
        peak_source = "fallback"

    enabled = trail > 0
    armed = bool(
        enabled and (take_profit <= 0 or peak >= entry * (1.0 + take_profit) - 1e-12)
    )
    stop = peak * (1.0 - trail)
    drawdown = (peak - current) / peak if peak > 0 else 0.0
    distance = (current - stop) / current * 100.0 if current > 0 else None
    triggered = bool(enabled and armed and current <= stop + 1e-9)
    near = bool(
        enabled and armed and not triggered
        and distance is not None and 0.0 <= distance <= NEAR_PCT
    )

    if not enabled:
        action = "继续持有"
        reason = "移动止损未启用（回撤阈值为 0）。"
    elif not armed:
        action = "继续持有"
        reason = "峰值浮盈 %.2f%% 未达 %.2f%% 激活门槛，移动止损暂未激活。" % (
            (peak / entry - 1.0) * 100.0,
            take_profit * 100.0,
        )
    elif triggered:
        action = "清仓建议"
        reason = (
            "现价 %.4f 相对持仓最高价 %.4f 回撤 %.2f%%，触发 %.2f%% 移动止损"
            "（建议价 %.4f）。"
            % (current, peak, drawdown * 100.0, trail * 100.0, stop)
        )
    elif near:
        action = "观察"
        reason = "距移动止损价 %.4f 仅 %.2f%%，请关注（尚未触发）。" % (stop, distance)
    else:
        action = "继续持有"
        reason = "相对持仓最高价 %.4f 回撤 %.2f%%，未达 %.2f%% 移动止损阈值。" % (
            peak,
            drawdown * 100.0,
            trail * 100.0,
        )

    return {
        "label": "移动止损",
        "enabled": enabled,
        "armed": armed,
        "triggered": triggered,
        "trail_pct": _round(trail, 6),
        "take_profit_pct": _round(take_profit, 6),
        "entry_price": _round(entry),
        "current_price": _round(current),
        "peak_price": _round(peak),
        "peak_source": peak_source,
        "stop_price": _round(stop),
        "drawdown_pct": _round(drawdown * 100.0, 4),
        "distance_pct": _round(distance, 4),
        "near": near,
        "suggested_action": action,
        "reason": reason,
    }


def time_stop(
    *,
    holding_days: Any = None,
    buy_date: Any = None,
    as_of: Any = None,
    max_holding_days: Any = DEFAULT_MAX_HOLDING_DAYS,
) -> Dict[str, Any]:
    """Advice-only time stop; holding_days wins over buy_date computation."""
    held = _finite(holding_days)
    if held is None and buy_date is not None:
        held = trading_days_held(buy_date, as_of)
    held_int = int(held) if held is not None else None
    limit = _finite(max_holding_days)
    limit_int = int(limit) if limit is not None else None
    enabled = bool(limit_int is not None and limit_int > 0)
    triggered = bool(
        enabled and held_int is not None and held_int >= limit_int
    )
    remaining = (
        limit_int - held_int
        if (enabled and held_int is not None and limit_int is not None)
        else None
    )

    if not enabled:
        action = "继续持有"
        reason = "时间止损未启用（上限 0 日）。"
    elif held_int is None:
        action = "无法判断"
        reason = "缺少持仓交易日数（买入日或估值日无效），无法判断时间止损。"
    elif triggered:
        action = "清仓建议"
        reason = "已持有 %d 个交易日，达到时间止损上限 %d 日，建议清仓。" % (
            held_int,
            limit_int,
        )
    else:
        action = "继续持有"
        reason = "已持有 %d 个交易日，距时间止损上限 %d 日还剩 %d 日。" % (
            held_int,
            limit_int,
            remaining,
        )

    return {
        "label": "时间止损",
        "enabled": enabled,
        "triggered": triggered,
        "holding_days": held_int,
        "max_holding_days": limit_int,
        "remaining_days": remaining,
        "buy_date": _text(buy_date),
        "as_of": _text(as_of),
        "suggested_action": action,
        "reason": reason,
    }


def _unknown_trailing(reason: str, trail_pct: Any) -> Dict[str, Any]:
    return {
        "label": "移动止损",
        "enabled": bool((_finite(trail_pct) or 0.0) > 0),
        "armed": False,
        "triggered": False,
        "trail_pct": _round(_finite(trail_pct) or 0.0, 6),
        "take_profit_pct": None,
        "entry_price": None,
        "current_price": None,
        "peak_price": None,
        "peak_source": "fallback",
        "stop_price": None,
        "drawdown_pct": None,
        "distance_pct": None,
        "near": False,
        "suggested_action": "无法判断",
        "reason": reason,
    }


def evaluate_position(
    row: Dict[str, Any],
    *,
    as_of: Any = None,
    trail_pct: Any = DEFAULT_TRAILING_PCT,
    take_profit_pct: Any = 0.0,
    max_holding_days: Any = DEFAULT_MAX_HOLDING_DAYS,
    peak_price: Any = None,
    trading_days: Any = None,
) -> Dict[str, Any]:
    """Combine trailing-stop and time-stop advice for one holding row."""
    if not isinstance(row, dict):
        raise TypeError("row 必须是 dict")
    symbol = str(row.get("symbol") or "").strip()
    name = str(row.get("name") or symbol)
    buy_date = _first_text(row, ("buy_date", "entry_date", "open_date"))
    entry = _first_finite(row, ("buy_price", "entry_price", "avg_cost", "cost_price"))
    current = _first_finite(row, ("price", "current_price", "last_price", "close"))
    shares = _first_finite(row, ("shares", "qty", "quantity"))
    pnl_pct = _finite(row.get("pnl_pct"))
    static_stop = _first_finite(row, ("stop_price", "initial_stop"))
    peak = _finite(peak_price)
    if peak is None:
        peak = _first_finite(row, ("peak_price", "highest_price", "max_price", "peak", "high"))
    held = _finite(trading_days)
    if held is None:
        held = _first_finite(row, ("holding_days", "trading_days", "held_days"))
    if held is None and buy_date is not None:
        held = trading_days_held(buy_date, as_of)
    held_int = int(held) if held is not None else None

    if entry is not None and entry > 0 and current is not None and current > 0:
        try:
            trailing = trailing_stop(
                entry,
                current,
                peak_price=peak,
                trail_pct=trail_pct,
                take_profit_pct=take_profit_pct,
            )
        except ValueError as exc:
            trailing = _unknown_trailing(str(exc), trail_pct)
    else:
        trailing = _unknown_trailing("缺少买入价或最新价，无法判断移动止损。", trail_pct)

    time_rule = time_stop(
        holding_days=held_int,
        buy_date=buy_date,
        as_of=as_of,
        max_holding_days=max_holding_days,
    )

    rules = {"trailing": trailing, "time": time_rule}
    triggered_rules = [
        key for key, rule in rules.items() if bool(rule.get("triggered"))
    ]
    triggered = bool(triggered_rules)
    near = (not triggered) and bool(trailing.get("near"))
    enabled_rules = [key for key, rule in rules.items() if bool(rule.get("enabled"))]

    if triggered:
        level = "red"
        action = "清仓建议"
        reason = "；".join(str(rules[key].get("reason") or "") for key in triggered_rules)
    elif near:
        level = "watch"
        action = "观察"
        reason = str(trailing.get("reason") or "")
    elif not enabled_rules:
        level = "unknown"
        action = "未启用"
        reason = "移动止损与时间止损均未启用。"
    elif trailing.get("enabled") and trailing.get("stop_price") is not None:
        level = "ok"
        action = "继续持有"
        reason = str(trailing.get("reason") or "")
    else:
        level = "ok"
        action = "继续持有"
        reason = str(time_rule.get("reason") or "")

    suggested_price: Optional[float] = None
    price_basis: Optional[str] = None
    if triggered:
        if current is not None:
            suggested_price = _round(current)
            price_basis = "最新价"
        elif trailing.get("stop_price") is not None:
            suggested_price = trailing["stop_price"]
            price_basis = "移动止损价"
    elif near:
        suggested_price = trailing.get("stop_price")
        price_basis = "移动止损价"

    market_value = None
    if current is not None and shares is not None:
        market_value = _round(current * shares, 2)

    return {
        "symbol": symbol,
        "name": name,
        "buy_date": buy_date,
        "entry_price": _round(entry),
        "current_price": _round(current),
        "shares": int(shares) if shares is not None else None,
        "market_value": market_value,
        "pnl_pct": _round(pnl_pct, 4),
        "holding_days": held_int,
        "peak_price": _round(peak),
        "static_stop_price": _round(static_stop),
        "rules": rules,
        "triggered": triggered,
        "triggered_rules": triggered_rules,
        "level": level,
        "action": action,
        "suggested_action": action,
        "suggested_price": suggested_price,
        "suggested_price_basis": price_basis,
        "reason": reason,
        "as_of": _text(as_of),
    }


def evaluate_positions(
    positions: Sequence[Dict[str, Any]],
    *,
    as_of: Any = None,
    trail_pct: Any = DEFAULT_TRAILING_PCT,
    take_profit_pct: Any = 0.0,
    max_holding_days: Any = DEFAULT_MAX_HOLDING_DAYS,
    peaks: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Advice for every row, honouring an optional symbol -> peak price map."""
    peak_map = peaks or {}
    result: List[Dict[str, Any]] = []
    for row in positions or []:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").strip()
        peak = None
        if symbol and isinstance(peak_map, dict):
            value = peak_map.get(symbol)
            if isinstance(value, dict):
                peak = value.get("peak_price")
                if peak is None:
                    peak = value.get("peak")
            else:
                peak = value
        result.append(evaluate_position(
            row,
            as_of=as_of,
            trail_pct=trail_pct,
            take_profit_pct=take_profit_pct,
            max_holding_days=max_holding_days,
            peak_price=peak,
        ))
    return result


def suggestions_for_valuation(
    valuation: Dict[str, Any],
    *,
    as_of: Any = None,
    peaks: Optional[Dict[str, Any]] = None,
    trail_pct: Any = DEFAULT_TRAILING_PCT,
    take_profit_pct: Any = 0.0,
    max_holding_days: Any = DEFAULT_MAX_HOLDING_DAYS,
) -> Dict[str, Any]:
    """Advice bundle for a whole portfolio.mark_to_market valuation dict."""
    if not isinstance(valuation, dict):
        raise TypeError("valuation 必须是 dict")
    day = as_of if as_of is not None else valuation.get("as_of")
    positions = [p for p in (valuation.get("positions") or []) if isinstance(p, dict)]
    suggestions = evaluate_positions(
        positions,
        as_of=day,
        trail_pct=trail_pct,
        take_profit_pct=take_profit_pct,
        max_holding_days=max_holding_days,
        peaks=peaks,
    )
    order = {"red": 0, "watch": 1, "unknown": 2, "ok": 3}
    suggestions.sort(key=lambda item: (order.get(item.get("level"), 9), item.get("symbol") or ""))
    counts = {
        level: sum(1 for item in suggestions if item.get("level") == level)
        for level in ("red", "watch", "unknown", "ok")
    }
    counts["total"] = len(suggestions)
    return {
        "as_of": _text(day),
        "params": {
            "trail_pct": _round(_finite(trail_pct) or DEFAULT_TRAILING_PCT, 6),
            "take_profit_pct": _round(_finite(take_profit_pct) or 0.0, 6),
            "max_holding_days": int(_finite(max_holding_days) or DEFAULT_MAX_HOLDING_DAYS),
        },
        "suggestions": suggestions,
        "counts": counts,
        "orders": [],
        "safety": SAFETY,
        "generated_at": _now_iso(),
    }


def _load_bars(symbol: str, start: Any, end: Any):
    from workbench.core import data
    start_text = str(start) if start else "1990-01-01"
    if end is not None:
        return data.load_bars(
            symbol,
            start=start_text,
            end=str(end),
            as_of=str(end),
            adjust="none",
        )
    return data.load_bars(symbol, start=start_text, adjust="none")


def load_peak_highs(
    positions: Sequence[Dict[str, Any]],
    as_of: Any = None,
    *,
    bar_loader: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """Post-entry peak high / latest close per symbol, for trailing advice.

    Reads local PIT bars only (no network). bar_loader(symbol, buy_date, as_of)
    is injectable for tests. Errors are returned per symbol instead of raised so
    one broken symbol never blocks the rest of the portfolio.
    """
    loader = bar_loader or _load_bars
    result: Dict[str, Dict[str, Any]] = {}
    for row in positions or []:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").strip()
        if not symbol:
            continue
        start = _first_text(row, ("buy_date", "entry_date", "open_date"))
        item: Dict[str, Any] = {
            "symbol": symbol,
            "buy_date": start,
            "as_of": _text(as_of),
            "peak_price": None,
            "latest_price": None,
            "bars": 0,
            "error": None,
        }
        try:
            frame = loader(symbol, start, as_of)
            if frame is None or len(frame) == 0:
                raise ValueError("无行情数据")
            highs = pd.to_numeric(frame["high"], errors="coerce").dropna()
            closes = pd.to_numeric(frame["close"], errors="coerce").dropna()
            if len(highs) == 0 or len(closes) == 0:
                raise ValueError("high/close 为空")
            item["peak_price"] = _round(float(highs.max()))
            item["latest_price"] = _round(float(closes.iloc[-1]))
            item["bars"] = int(len(frame))
        except Exception as exc:
            item["error"] = "%s: %s" % (type(exc).__name__, exc)
        result[symbol] = item
    return result
