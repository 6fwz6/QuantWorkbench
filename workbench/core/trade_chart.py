# -*- coding: utf-8 -*-
"""V6.10 B: build a holding K-line with B/S trade markers.

Pure functions (payload + figure) keep the chart testable without Streamlit.
The loader only reads the local PIT cache (qfq first, none as an explicit
fallback) and never touches the network or the ledger file.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DEFAULT_PRE_TRADE_BARS = 20
DEFAULT_LOOKBACK_DAYS = 365
MAX_BARS = 520

UP_COLOR = "#d62728"
DOWN_COLOR = "#15803d"
MA20_COLOR = "#f59e0b"
COST_COLOR = "#8b5cf6"
BUY_COLOR = "#dc2626"
SELL_COLOR = "#16a34a"


def _date_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if hasattr(value, "strftime"):
        try:
            return value.strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001 - pandas Timestamp edge case
            pass
    return str(value).strip()[:10]


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _bar_records(bars: Any) -> List[Dict[str, Any]]:
    if bars is None:
        return []
    if isinstance(bars, pd.DataFrame):
        records = bars.to_dict("records")
    else:
        records = list(bars or [])
    result: List[Dict[str, Any]] = []
    for row in records:
        if not isinstance(row, Mapping):
            continue
        day = _date_text(row.get("date"))
        o = _as_float(row.get("open"))
        h = _as_float(row.get("high"))
        low = _as_float(row.get("low"))
        c = _as_float(row.get("close"))
        if not day or low is None or h is None or c is None or o is None:
            continue
        result.append({
            "date": day, "open": o, "high": h, "low": low, "close": c,
            "volume": _as_float(row.get("volume")) or 0.0,
        })
    result.sort(key=lambda x: x["date"])
    return result


def normalize_trades(
    trades: Iterable[Mapping[str, Any]],
    symbol: Any,
    as_of: Any,
) -> List[Dict[str, Any]]:
    """Filter one symbol up to as_of and derive the running average cost."""
    code = str(symbol or "").strip()
    cutoff = _date_text(as_of)
    rows: List[Dict[str, Any]] = []
    for index, raw in enumerate(trades or []):
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("symbol") or "").strip() != code:
            continue
        side = str(raw.get("side") or raw.get("action") or "").strip().lower()
        if side in ("buy", "b", "买入", "买"):
            side = "buy"
        elif side in ("sell", "s", "卖出", "卖"):
            side = "sell"
        else:
            continue
        day = _date_text(raw.get("date"))
        price = _as_float(raw.get("price"))
        shares = _as_float(raw.get("shares"))
        if not day or price is None or shares is None or price <= 0 or shares <= 0:
            continue
        if cutoff and day > cutoff:
            continue
        fee = _as_float(raw.get("fee")) or 0.0
        rows.append({
            "date": day, "side": side, "price": price,
            "shares": int(round(shares)), "fee": max(0.0, fee),
            "note": str(raw.get("note") or ""), "_seq": index,
        })
    rows.sort(key=lambda x: (x["date"], x["_seq"]))

    qty = 0
    avg = 0.0
    for row in rows:
        row["avg_before"] = avg if qty > 0 else None
        if row["side"] == "buy":
            new_qty = qty + row["shares"]
            total_cost = avg * qty + row["price"] * row["shares"] + row["fee"]
            avg = total_cost / new_qty if new_qty > 0 else 0.0
            qty = new_qty
            if abs(row["price"] - avg) < 1e-12:
                row["pnl_pct"] = 0.0
            elif avg:
                row["pnl_pct"] = (row["price"] - avg) / avg * 100.0
            else:
                row["pnl_pct"] = None
            row["cost_after"] = avg
        else:
            if qty <= 0:
                row["pnl_pct"] = None
                row["cost_after"] = None
                continue
            avg_before = avg
            pnl = (row["price"] * row["shares"] - row["fee"]) - avg_before * row["shares"]
            row["pnl_pct"] = pnl / (avg_before * row["shares"]) * 100.0 if avg_before else None
            qty -= row["shares"]
            if qty <= 0:
                qty = 0
                avg = 0.0
            row["cost_after"] = avg if qty > 0 else None
    return rows


def _running_cost(trades: Sequence[Mapping[str, Any]]) -> Optional[float]:
    cost = None
    for row in trades:
        if row.get("side") == "buy":
            cost = _as_float(row.get("cost_after"))
        elif row.get("side") == "sell":
            after = _as_float(row.get("cost_after"))
            cost = after if after is not None else cost
    return cost


def _fmt_pct(value: Any) -> str:
    number = _as_float(value)
    return "—" if number is None else "%+.2f%%" % number


def _fmt_price(value: Any) -> str:
    number = _as_float(value)
    return "—" if number is None else "%.4f" % number


def build_payload(
    symbol: Any,
    as_of: Any,
    bars: Any,
    trades: Iterable[Mapping[str, Any]],
    *,
    cost_price: Any = None,
    name: Any = None,
    adjust: str = "qfq",
    pre_trade_bars: int = DEFAULT_PRE_TRADE_BARS,
) -> Dict[str, Any]:
    """Assemble the plotting payload. Never raises on missing bars/trades."""
    code = str(symbol or "").strip()
    day = _date_text(as_of)
    rows = _bar_records(bars)
    base = {
        "ok": False, "symbol": code, "name": str(name or code),
        "as_of": day, "adjust": str(adjust or "qfq"), "reason": "",
        "bars": [], "cost_price": None, "points": [],
        "first_trade": None, "display_start": None,
        "pre_trade_bars": int(pre_trade_bars), "buy_count": 0,
        "sell_count": 0, "unmatched": 0,
    }
    if not rows:
        base["reason"] = "无本地日 K（qfq/none 均未命中）"
        return base
    cutoff = day or rows[-1]["date"]
    rows = [row for row in rows if row["date"] <= cutoff]
    if not rows:
        base["reason"] = "as_of 之前没有可用日 K"
        return base

    normalized = normalize_trades(trades, code, cutoff)
    first_trade = normalized[0]["date"] if normalized else None
    start_index = max(0, len(rows) - 250)
    if first_trade:
        idx = next((i for i, row in enumerate(rows) if row["date"] >= first_trade), None)
        if idx is not None:
            start_index = max(0, idx - max(0, int(pre_trade_bars)))
    window = rows[start_index:]
    if len(window) > MAX_BARS:
        window = window[-MAX_BARS:]
    closes = pd.Series([row["close"] for row in window], dtype="float64")
    ma20 = closes.rolling(20, min_periods=20).mean()
    for row, value in zip(window, ma20):
        row["ma20"] = None if pd.isna(value) else round(float(value), 4)

    idx_by_day = {row["date"]: i for i, row in enumerate(window)}
    cost = _as_float(cost_price)
    if cost is None or cost <= 0:
        cost = _running_cost(normalized)
    points: List[Dict[str, Any]] = []
    unmatched = 0
    counters: Dict[Any, int] = {}
    for trade in normalized:
        idx = idx_by_day.get(trade["date"])
        if idx is None:
            unmatched += 1
            continue
        bar = window[idx]
        raw_pad = max(bar["close"] * 0.012, (bar["high"] - bar["low"]) * 0.45)
        pad = min(raw_pad, bar["close"] * 0.045)
        key = (trade["side"], trade["date"])
        stack = counters.get(key, 0)
        counters[key] = stack + 1
        if trade["side"] == "buy":
            y = bar["low"] - pad * (1.0 + 0.75 * stack)
            symbol_marker = "triangle-up"
            color = BUY_COLOR
            text = "B"
            if stack == 0 and trade.get("avg_before") is None:
                pnl_text = "建仓"
            else:
                pnl_text = _fmt_pct(trade.get("pnl_pct"))
            hover = (
                "<b>B 买入</b><br>日期：%s<br>成交价：%.4f<br>股数：%d 股<br>"
                "当时成本：%s<br>盈亏比：%s"
                % (trade["date"], trade["price"], trade["shares"],
                   _fmt_price(trade.get("cost_after")), pnl_text)
            )
        else:
            y = bar["high"] + pad * (1.0 + 0.75 * stack)
            symbol_marker = "triangle-down"
            color = SELL_COLOR
            text = "S"
            hover = (
                "<b>S 卖出</b><br>日期：%s<br>成交价：%.4f<br>股数：%d 股<br>"
                "当时成本：%s<br>盈亏比：%s"
                % (trade["date"], trade["price"], trade["shares"],
                   _fmt_price(trade.get("avg_before")), _fmt_pct(trade.get("pnl_pct")))
            )
        points.append({
            "date": trade["date"], "side": trade["side"], "x": trade["date"],
            "y": round(float(y), 4), "price": trade["price"],
            "shares": trade["shares"], "fee": trade["fee"],
            "pnl_pct": trade.get("pnl_pct"),
            "cost_price": trade.get("cost_after") if trade["side"] == "buy" else trade.get("avg_before"),
            "symbol": symbol_marker, "color": color, "text": text, "hover": hover,
        })

    base.update({
        "ok": True, "reason": "", "bars": window,
        "cost_price": round(float(cost), 4) if cost and cost > 0 else None,
        "points": points, "first_trade": first_trade,
        "display_start": window[0]["date"],
        "buy_count": sum(1 for p in points if p["side"] == "buy"),
        "sell_count": sum(1 for p in points if p["side"] == "sell"),
        "unmatched": unmatched,
    })
    return base


def build_figure(payload: Mapping[str, Any]) -> Optional[go.Figure]:
    """Build the two-row candlestick/volume figure; returns None when no data."""
    if not isinstance(payload, Mapping) or not payload.get("ok"):
        return None
    bars = list(payload.get("bars") or [])
    if not bars:
        return None
    dates = [b["date"] for b in bars]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.76, 0.24], vertical_spacing=0.03,
    )
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=[b["open"] for b in bars],
            high=[b["high"] for b in bars],
            low=[b["low"] for b in bars],
            close=[b["close"] for b in bars],
            name="日K",
            increasing_line_color=UP_COLOR,
            increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
            decreasing_fillcolor=DOWN_COLOR,
            showlegend=False,
        ),
        row=1, col=1,
    )
    ma_x = [b["date"] for b in bars if b.get("ma20") is not None]
    ma_y = [b["ma20"] for b in bars if b.get("ma20") is not None]
    if ma_x:
        fig.add_trace(
            go.Scatter(x=ma_x, y=ma_y, mode="lines", name="MA20",
                       line=dict(color=MA20_COLOR, width=1.4)),
            row=1, col=1,
        )
    cost = _as_float(payload.get("cost_price"))
    if cost is not None and cost > 0:
        fig.add_hline(
            y=cost, line_dash="dash", line_color=COST_COLOR, line_width=2,
            annotation_text="持仓成本 %.4f" % cost,
            annotation_position="top left",
            annotation_font_color=COST_COLOR,
            row=1, col=1,
        )
    points = list(payload.get("points") or [])
    for side, label in (("buy", "B 买入"), ("sell", "S 卖出")):
        subset = [p for p in points if p.get("side") == side]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in subset],
                y=[p["y"] for p in subset],
                mode="markers+text",
                name=label,
                marker=dict(
                    symbol=subset[0].get("symbol") or ("triangle-up" if side == "buy" else "triangle-down"),
                    size=14, color=subset[0].get("color"),
                    line=dict(color="#ffffff", width=1),
                ),
                text=[p.get("text") for p in subset],
                textposition="middle center",
                textfont=dict(size=9, color="#ffffff"),
                hovertext=[p.get("hover") for p in subset],
                hoverinfo="text",
            ),
            row=1, col=1,
        )
    colors = [
        UP_COLOR if b["close"] >= b["open"] else DOWN_COLOR
        for b in bars
    ]
    fig.add_trace(
        go.Bar(x=dates, y=[b["volume"] for b in bars], marker_color=colors,
               name="成交量", showlegend=False, opacity=0.6),
        row=2, col=1,
    )
    fig.update_layout(
        height=620,
        margin=dict(l=10, r=10, t=28, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(type="category", nticks=12, row=1, col=1, rangeslider_visible=False)
    fig.update_xaxes(type="category", nticks=12, row=2, col=1, rangeslider_visible=False)
    fig.update_yaxes(title_text="价格（元）", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)
    return fig


def load_payload(
    symbol: Any,
    as_of: Any,
    trades: Iterable[Mapping[str, Any]],
    *,
    cost_price: Any = None,
    name: Any = None,
    pre_trade_bars: int = DEFAULT_PRE_TRADE_BARS,
    loader: Any = None,
) -> Dict[str, Any]:
    """Load local qfq daily bars and build the payload.

    qfq is preferred; if it is missing the function retries none and records
    adjust="none" so the UI can warn about ex-dividend gaps.  Failures are
    returned as ok=False instead of raising.
    """
    code = str(symbol or "").strip()
    day = _date_text(as_of)
    if not code or not day:
        return build_payload(code, day, [], [], cost_price=cost_price, name=name)
    rows = normalize_trades(trades, code, day)
    first_trade = rows[0]["date"] if rows else day
    try:
        as_of_ts = pd.Timestamp(day)
        first_ts = pd.Timestamp(first_trade)
        start_ts = min(as_of_ts - pd.Timedelta(days=DEFAULT_LOOKBACK_DAYS),
                       first_ts - pd.Timedelta(days=45))
        start = start_ts.date().isoformat()
    except Exception:  # noqa: BLE001 - malformed dates fail in build_payload
        start = "2015-01-01"

    errors: List[str] = []
    for adjust in ("qfq", "none"):
        try:
            fetch = loader or _default_loader
            bars = fetch(code, start, day, adjust)
            payload = build_payload(
                code, day, bars, trades, cost_price=cost_price, name=name,
                adjust=adjust, pre_trade_bars=pre_trade_bars,
            )
            if payload.get("ok"):
                if adjust != "qfq":
                    payload["reason"] = "qfq 缓存不可用，已回退 none（除权日可能有缺口）"
                return payload
            errors.append(str(payload.get("reason") or adjust))
        except Exception as exc:  # noqa: BLE001 - try the next local view
            errors.append("%s: %s" % (adjust, str(exc)[:160]))
    payload = build_payload(code, day, [], [], cost_price=cost_price, name=name)
    payload["reason"] = "；".join(errors) or "无本地日 K"
    return payload


def _default_loader(symbol: str, start: str, end: str, adjust: str) -> Any:
    from workbench.core import data as data_module

    return data_module.load_bars(
        symbol, start=start, end=end, as_of=end, adjust=adjust
    )
