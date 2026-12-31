# -*- coding: utf-8 -*-
"""V6.9.0 sell-side radar: differentiated exit risk for holdings and watchlist.

This module is deliberately read-only:

* it reads the local strict-PIT none caches (never qfq for signals);
* it reads the local portfolio ledger but never mutates it;
* it never fetches a quote, never writes a cache, never calls a broker and
  never creates a live order.

The buy radar in workbench.core.radar remains untouched. This module only adds
a second, explicitly separated scan mode.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402
import quant_mcp as qm  # noqa: E402
from workbench.core import (  # noqa: E402
    data,
    futures_monitor,
    market_dashboard,
    market_history,
    portfolio,
    stop_rules,
)

SCAN_DIR = ROOT / "reports" / "radar_scans"
PROMPT_DIR = ROOT / "reports" / "ai_prompts"

DEFAULT_PARAMS: Dict[str, Any] = {
    "bb_window": 20,
    "bb_k": 2.0,
    "rsi_window": 14,
    "rsi_exit": 50.0,
}

HOLD_TYPE = "持仓股"
WATCH_TYPE = "自选股"

# "有效跌破" is defined once, in one place: close must be at least 0.5% below
# MA60, not merely one tick below it. The UI repeats this definition.
MA_WINDOW = 60
MA60_BREAK_BUFFER_PCT = 0.005
VOLUME_WINDOW = 5
VOLUME_MULTIPLIER = 1.5

HEAT_THRESHOLD = 80.0
FUTURES_BASIS_RATE_THRESHOLD = 0.015  # 1.5% discount
FUTURES_EDGE_BPS_THRESHOLD = 5.0
FUTURES_EXTREME_RATE = 0.02  # 2.0% discount is extreme on its own

# V6.9.2 exit rules. The four technical signals are evaluated in this exact
# order and with if/elif: a higher-priority trigger must never also report a
# lower-priority one.
TRAILING_ARM_PCT = 0.10       # arm only after the peak is >= +10% over cost
TRAILING_DRAWDOWN_PCT = 0.05  # then exit on a 5% drawdown from that peak
TIME_STOP_MIN_DAYS = 20
TIME_STOP_BAND_PCT = 0.03     # -3% .. +3% is the "dead money" band
TAKE_PROFIT_RSI = 70.0

# V6.9.2 macro / sector interference thresholds.
MACRO_HEAT_TEMPERATURE = 85.0
MACRO_HEAT_PROFIT_PCT = 0.05
MACRO_COLD_TEMPERATURE = 20.0
SECTOR_BOTTOM_DECILE = 0.10


def normalize_params(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate the small parameter surface used by the sell scan."""
    merged = dict(DEFAULT_PARAMS)
    if params:
        merged.update(params)
    bb_window = int(merged["bb_window"])
    bb_k = float(merged["bb_k"])
    rsi_window = int(merged["rsi_window"])
    rsi_exit = float(merged["rsi_exit"])
    if bb_window < 2 or bb_window > 240:
        raise ValueError("bb_window must be within 2..240")
    if bb_k <= 0:
        raise ValueError("bb_k must be positive")
    if rsi_window < 2 or rsi_window > 120:
        raise ValueError("rsi_window must be within 2..120")
    if not 0.0 <= rsi_exit <= 100.0:
        raise ValueError("rsi_exit must be within 0..100")
    return {
        "bb_window": bb_window,
        "bb_k": bb_k,
        "rsi_window": rsi_window,
        "rsi_exit": rsi_exit,
    }


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _display_name(symbol: str, fallback: Any = None) -> str:
    name = str(fallback or "").strip()
    if name and name != symbol:
        return name
    try:
        cached = str(data.symbol_name(symbol, "qfq") or "").strip()
    except Exception:  # noqa: BLE001 - a missing cache must not break a name
        cached = ""
    return cached if cached and cached != symbol else symbol


def _series(bars: pd.DataFrame, column: str) -> pd.Series:
    if column not in bars.columns:
        return pd.Series([], dtype="float64")
    return pd.to_numeric(bars[column], errors="coerce")


def _last(value: pd.Series) -> Optional[float]:
    if len(value) == 0:
        return None
    return _num(value.iloc[-1])


def _safe_ma(values: pd.Series, window: int) -> Optional[float]:
    if len(values) < window:
        return None
    return _num(values.tail(window).mean())


def _thscode(symbol: str) -> str:
    try:
        from workbench.core.hithink_api import to_thscode
        return to_thscode(symbol)
    except Exception:  # noqa: BLE001 - code normalisation must never break a scan
        code = str(symbol or "").strip().upper()
        for prefix in ("SH", "SZ", "BJ"):
            if code.startswith(prefix) and code[len(prefix):].isdigit():
                return "%s.%s" % (code[len(prefix):], prefix)
        if code.isdigit():
            if code.startswith(("5", "6", "9")):
                return code + ".SH"
            if code.startswith(("0", "1", "2", "3")):
                return code + ".SZ"
            if code.startswith(("4", "8")):
                return code + ".BJ"
        return code


def _open_market_db():
    """Open the local DuckDB read-only; raise when it is unavailable."""
    import duckdb
    path = ROOT / "data" / "market.duckdb"
    if not path.exists():
        raise RuntimeError("本地全市场 DuckDB 不存在：%s" % path)
    return duckdb.connect(str(path), read_only=True)


def _sector_snapshot(con, scan_day: str) -> Dict[str, Dict[str, Any]]:
    """Equal-weight sector move over the last two local trade dates.

    The snapshot is deliberately computed from the local DuckDB only: a sell
    scan must never depend on a live sector endpoint. A sector needs at least
    two members with a valid previous close, otherwise its move is unknown.
    """
    try:
        frame = con.execute(
            """
            WITH d AS (
                SELECT DISTINCT trade_date
                FROM daily_bars
                WHERE trade_date <= ?
                ORDER BY trade_date DESC
                LIMIT 2
            )
            SELECT b.thscode, b.trade_date, b.close, m.sector
            FROM daily_bars b
            JOIN ticker_meta m ON m.thscode = b.thscode
            WHERE b.trade_date IN (SELECT trade_date FROM d)
            """,
            [scan_day],
        ).fetchdf()
    except Exception:  # noqa: BLE001 - macro context is advisory only
        return {}
    if frame is None or len(frame) == 0 or "trade_date" not in frame.columns:
        return {}
    frame = frame.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["sector"] = frame["sector"].astype(str).str.strip()
    frame = frame[frame["sector"] != ""]
    frame = frame.dropna(subset=["trade_date", "close", "sector"])
    dates = sorted(frame["trade_date"].dropna().unique())
    if len(dates) < 2:
        return {}
    last, prev = dates[-1], dates[-2]
    last_frame = frame[frame["trade_date"] == last][["thscode", "close", "sector"]]
    prev_frame = frame[frame["trade_date"] == prev][["thscode", "close"]]
    merged = last_frame.merge(prev_frame, on="thscode", suffixes=("", "_prev"))
    merged = merged[(merged["close_prev"] > 0) & (merged["close"] > 0)]
    if len(merged) == 0:
        return {}
    merged["pct"] = (merged["close"] / merged["close_prev"] - 1.0) * 100.0
    grouped = merged.groupby("sector")["pct"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] >= 2]
    if len(grouped) == 0:
        return {}
    total = int(len(grouped))
    ranked = grouped["mean"].rank(method="min", ascending=True)
    threshold = grouped["mean"].quantile(SECTOR_BOTTOM_DECILE)
    out: Dict[str, Dict[str, Any]] = {}
    for sector, row in grouped.iterrows():
        pct = _num(row.get("mean"))
        rank = int(ranked.loc[sector])
        out[str(sector)] = {
            "sector": str(sector),
            "pct": pct,
            "rank": rank,
            "total": total,
            "members": int(row.get("count") or 0),
            "bottom_decile": bool(pct is not None and pct <= threshold + 1e-12),
            "trade_date": str(pd.Timestamp(last).date()),
            "prev_date": str(pd.Timestamp(prev).date()),
        }
    return out


def _official_trading_calendar(start_day: str, end_day: str) -> List[pd.Timestamp]:
    """Official THS trading calendar when a key is configured.

    Returns [] on any failure so the caller can fall back to the local DuckDB
    trading dates.  The calendar endpoint is read-only and never returns a quote.
    """
    try:
        from workbench.core import hithink_api, local_secrets

        if not local_secrets.has_hithink_api_key():
            return []
        rows = hithink_api.trading_days(start_day, end_day)
        return [
            pd.Timestamp(str(item)).normalize()
            for item in rows
            if str(item or "").strip()
        ]
    except Exception:  # noqa: BLE001 - a missing calendar must not block the scan
        return []


def _market_context(
    holdings: Dict[str, Dict[str, Any]],
    scan_day: str,
    *,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """Batch the DuckDB work for all holdings: peak high, sessions, sector.

    One read-only connection and three small queries keep the scan below the
    one-second budget; per-symbol queries against a 10M-row table would not.
    Missing data is reported in context_errors and never guessed.
    """
    result: Dict[str, Any] = {
        "symbols": {},
        "sectors": {},
        "temperature": temperature,
        "context_errors": [],
    }
    if not holdings:
        return result
    con = None
    try:
        con = _open_market_db()
        result["sectors"] = _sector_snapshot(con, scan_day)
    except Exception as exc:  # noqa: BLE001 - scan continues with technicals only
        result["context_errors"].append("DuckDB 行业快照不可用：%s" % exc)
        if con is not None:
            try:
                con.close()
            except Exception:  # noqa: BLE001
                pass
        con = None

    codes = {symbol: _thscode(symbol) for symbol in holdings}
    buy_dates: Dict[str, str] = {}
    for symbol, position in holdings.items():
        raw = str(position.get("buy_date") or "").strip()
        try:
            buy_dates[symbol] = pd.Timestamp(raw).normalize().strftime("%Y-%m-%d") if raw else ""
        except Exception:  # noqa: BLE001
            buy_dates[symbol] = ""

    sectors_for_symbol: Dict[str, str] = {}
    calendar: List[pd.Timestamp] = []
    calendar_source = "暂缺（无买入日或日历不可用）"
    peaks: Dict[str, Dict[str, Any]] = {}
    if con is not None:
        try:
            placeholders = ",".join("?" for _ in codes)
            rows = con.execute(
                "SELECT thscode, sector FROM ticker_meta WHERE thscode IN (%s)" % placeholders,
                list(codes.values()),
            ).fetchall()
            by_code = {str(row[0]): str(row[1] or "") for row in rows}
            sectors_for_symbol = {
                symbol: by_code.get(code, "") for symbol, code in codes.items()
            }
        except Exception as exc:  # noqa: BLE001
            result["context_errors"].append("DuckDB 行业映射不可用：%s" % exc)

        dated = {s: d for s, d in buy_dates.items() if d}
        if dated:
            min_buy = min(dated.values())
            calendar = _official_trading_calendar(min_buy, scan_day)
            if calendar:
                calendar_source = "官方交易日历（同花顺，买入日为第 0 日）"
            else:
                try:
                    cal_rows = con.execute(
                        """
                        SELECT DISTINCT trade_date FROM daily_bars
                        WHERE trade_date > ? AND trade_date <= ?
                        ORDER BY trade_date
                        """,
                        [min_buy, scan_day],
                    ).fetchall()
                    calendar = [pd.Timestamp(row[0]).normalize() for row in cal_rows]
                    if calendar:
                        calendar_source = "本地 DuckDB 交易日历（官方日历不可用回退，买入日为第 0 日）"
                except Exception as exc:  # noqa: BLE001
                    result["context_errors"].append("DuckDB 交易日历不可用：%s" % exc)

            try:
                ph = ",".join("?" for _ in dated)
                peak_rows = con.execute(
                    """
                    SELECT thscode, trade_date, high, close
                    FROM daily_bars
                    WHERE trade_date >= ? AND trade_date <= ?
                      AND thscode IN (%s)
                    ORDER BY trade_date
                    """ % ph,
                    [min_buy, scan_day] + list(codes[s] for s in dated),
                ).fetchall()
                frame = pd.DataFrame(
                    peak_rows, columns=["thscode", "trade_date", "high", "close"]
                )
                if len(frame):
                    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
                    frame["high"] = pd.to_numeric(frame["high"], errors="coerce")
                    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
                    for symbol in dated:
                        sub = frame[
                            (frame["thscode"] == codes[symbol])
                            & (frame["trade_date"] >= pd.Timestamp(dated[symbol]))
                        ].dropna(subset=["high"])
                        if len(sub):
                            idx = sub["high"].idxmax()
                            peaks[symbol] = {
                                "highest_price_since_buy": _num(sub.loc[idx, "high"]),
                                "highest_date": str(pd.Timestamp(sub.loc[idx, "trade_date"]).date()),
                                "last_valid_date": str(pd.Timestamp(sub["trade_date"].max()).date()),
                                "highest_source": "本地 DuckDB 日线最高价",
                            }
                        else:
                            peaks[symbol] = {
                                "highest_price_since_buy": None,
                                "highest_date": None,
                                "last_valid_date": None,
                                "highest_source": "暂缺（DuckDB 买入后无有效日线，可能停牌）",
                            }
            except Exception as exc:  # noqa: BLE001
                result["context_errors"].append("DuckDB 持仓最高价不可用：%s" % exc)
        try:
            con.close()
        except Exception:  # noqa: BLE001
            pass

    for symbol, position in holdings.items():
        buy_day = buy_dates.get(symbol) or ""
        peak = peaks.get(symbol) or {}
        holding_days = None
        days_source = "暂缺（日历不可用或买入日缺失）"
        if buy_day and calendar:
            holding_days = sum(1 for day in calendar if day > pd.Timestamp(buy_day))
            days_source = calendar_source
        sector_name = sectors_for_symbol.get(symbol, "")
        sector_row = result["sectors"].get(sector_name) or {}
        result["symbols"][symbol] = {
            "buy_date": buy_day,
            "highest_price_since_buy": peak.get("highest_price_since_buy"),
            "highest_date": peak.get("highest_date"),
            "last_valid_date": peak.get("last_valid_date"),
            "highest_source": peak.get("highest_source") or "暂缺",
            "holding_days": holding_days,
            "holding_days_source": days_source,
            "sector": sector_name,
            "sector_pct": sector_row.get("pct"),
            "sector_rank": sector_row.get("rank"),
            "sector_total": sector_row.get("total"),
            "sector_bottom_decile": bool(sector_row.get("bottom_decile")),
            "sector_trade_date": sector_row.get("trade_date"),
            "temperature": temperature,
        }
    return result


def evaluate_holding(
    symbol: str,
    name: str,
    bars: pd.DataFrame,
    position: Dict[str, Any],
    params: Optional[Dict[str, Any]] = None,
    *,
    context: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate one held name with the V6.9.2 four-level exit ladder.

    The technical rules are intentionally if/elif in this order:
    stop-loss -> trailing stop -> time stop -> staged take-profit. A higher
    priority trigger must never also report a lower-priority one. Macro and
    sector rules run afterwards as an overlay and can only raise severity,
    never downgrade a technical red.
    """
    clean = normalize_params(params)
    ctx = dict(context or {})
    close = _series(bars, "close")
    high = _series(bars, "high")
    price = _last(close)
    if price is None or price <= 0:
        return None
    buy_price = _num(position.get("buy_price"))
    shares = _num(position.get("shares")) or 0.0
    stop_price = _num(position.get("stop_price")) or _num(position.get("initial_stop"))
    cost = (buy_price or 0.0) * shares
    pnl = (price - (buy_price or 0.0)) * shares if buy_price is not None else None
    pnl_pct = (pnl / cost) if (pnl is not None and cost > 0) else None
    bb_mid = None
    bb_upper = None
    rsi = None
    if len(close) >= int(clean["bb_window"]):
        window = close.tail(int(clean["bb_window"]))
        bb_mid = _num(window.mean())
        std = _num(window.std(ddof=0))
        if bb_mid is not None and std is not None:
            bb_upper = bb_mid + float(clean["bb_k"]) * std
    if len(close) >= int(clean["rsi_window"]) + 1:
        rsi = _last(qm.rsi_wilder(close, int(clean["rsi_window"])))
    ma20 = _safe_ma(close, 20)
    ma60 = _safe_ma(close, MA_WINDOW)

    # Highest price since the first buy. Prefer the batch DuckDB context; when
    # it is unavailable, reuse the strict-PIT bars (same definition) and label
    # the fallback instead of silently pretending it is the DuckDB value.
    highest = _num(ctx.get("highest_price_since_buy"))
    highest_source = str(ctx.get("highest_source") or "")
    highest_date = ctx.get("highest_date")
    if highest is None and buy_price is not None and len(bars):
        dates = pd.to_datetime(bars.get("date"), errors="coerce")
        raw_buy = ctx.get("buy_date") or position.get("buy_date") or ""
        buy_ts = pd.to_datetime(raw_buy, errors="coerce")
        buy_day = buy_ts.normalize() if pd.notna(buy_ts) else None
        mask = dates >= buy_day if buy_day is not None else pd.Series(True, index=dates.index)
        if mask.any() and len(high) == len(bars):
            sub = high[mask].dropna()
            if len(sub):
                highest = _num(sub.max())
                highest_source = (
                    "本地 none 缓存最高价（DuckDB 上下文缺失回退）"
                    if buy_day is not None
                    else "本地 none 缓存最高价（买入日缺失，全样本回退）"
                )
                highest_date = str(pd.Timestamp(dates[mask][sub.idxmax()]).date()) if sub.idxmax() in dates.index else None
    if highest is None and buy_price is not None:
        highest = buy_price
        highest_source = highest_source or "暂缺（无买入后日线，回退买入价）"

    holding_days = ctx.get("holding_days")
    holding_days = int(holding_days) if isinstance(holding_days, (int, float)) and not isinstance(holding_days, bool) else None
    holding_days_source = str(ctx.get("holding_days_source") or "")
    if holding_days is None and "holding_days" not in ctx:
        buy_date = ctx.get("buy_date") or position.get("buy_date")
        approx = stop_rules.trading_days_held(buy_date, ctx.get("as_of") or (str(pd.Timestamp(str(bars["date"].iloc[-1])).date()) if "date" in bars.columns and len(bars) else None))
        if approx is not None:
            holding_days = int(approx)
            holding_days_source = "工作日近似（DuckDB 交易日历缺失回退，未扣法定节假日）"

    action = ""
    severity = ""
    signal = ""
    reason = ""
    if stop_price is not None and price < stop_price:
        severity = "red"
        signal = "铁血止损"
        action = "🔴 清仓止损"
        reason = "最新价 %.3f 低于持仓账本止损价 %.3f（ATR×2）" % (price, stop_price)
    elif (
        buy_price is not None and buy_price > 0 and highest is not None
        and highest >= buy_price * (1.0 + TRAILING_ARM_PCT) - 1e-12
        and price <= highest * (1.0 - TRAILING_DRAWDOWN_PCT) + 1e-12
    ):
        peak_gain = highest / buy_price - 1.0
        drawdown = 1.0 - price / highest if highest > 0 else 0.0
        severity = "red"
        signal = "移动止损（保本）"
        action = "🔴 移动止损（保本）"
        reason = (
            "买入后最高价 %.3f 较成本 %.3f 涨幅 %.2f%%（阈值 ≥%.0f%%）；"
            "最新价 %.3f 较最高价回撤 %.2f%%（阈值 ≥%.0f%%）"
            % (
                highest, buy_price, peak_gain * 100.0, TRAILING_ARM_PCT * 100.0,
                price, drawdown * 100.0, TRAILING_DRAWDOWN_PCT * 100.0,
            )
        )
    elif (
        holding_days is not None and holding_days >= TIME_STOP_MIN_DAYS
        and pnl_pct is not None and abs(pnl_pct) <= TIME_STOP_BAND_PCT
    ):
        severity = "yellow"
        signal = "时间止损"
        action = "🟡 时间止损"
        reason = (
            "已持有 %d 个交易日（阈值 ≥%d），浮动盈亏 %.2f%% 落在 ±%.0f%% 死钱区间"
            % (holding_days, TIME_STOP_MIN_DAYS, pnl_pct * 100.0, TIME_STOP_BAND_PCT * 100.0)
        )
    elif rsi is not None and rsi > TAKE_PROFIT_RSI and bb_upper is not None and price > bb_upper:
        severity = "yellow"
        signal = "分批止盈"
        action = "🟡 分批止盈"
        reason = (
            "RSI%d=%.2f > %.0f 且收盘 %.3f 高于布林上轨 %.3f（BB%d, %.1fσ）"
            % (
                int(clean["rsi_window"]), rsi, TAKE_PROFIT_RSI,
                price, bb_upper, int(clean["bb_window"]), float(clean["bb_k"]),
            )
        )

    alerts: List[str] = []
    temperature = _num(ctx.get("temperature"))
    if temperature is not None:
        if temperature < MACRO_COLD_TEMPERATURE and ma20 is not None and price < ma20:
            alerts.append(
                "🥶 大盘极寒（温度 %.1f<%.0f）且收盘 %.3f 跌破 MA20 %.3f，升级为清仓离场"
                % (temperature, MACRO_COLD_TEMPERATURE, price, ma20)
            )
            if severity != "red":
                severity = "red"
                signal = "大盘极寒 + 跌破 MA20"
                action = "🔴 清仓离场"
        elif (
            temperature > MACRO_HEAT_TEMPERATURE
            and pnl_pct is not None and pnl_pct > MACRO_HEAT_PROFIT_PCT
        ):
            alerts.append(
                "🔥 市场极度过热（温度 %.1f>%.0f），建议逢高止盈减仓"
                % (temperature, MACRO_HEAT_TEMPERATURE)
            )
            if severity != "red" and not action:
                severity = "yellow"
                signal = "市场过热 + 浮盈"
                action = "🟡 逢高止盈减仓"

    sector_name = str(ctx.get("sector") or "")
    sector_pct = _num(ctx.get("sector_pct"))
    if ctx.get("sector_bottom_decile") and ma20 is not None and price < ma20:
        alerts.append(
            "🟠 板块遭抛弃：%s 涨跌幅 %s%%，处于 %s/%s 分位（垫底 10%%），且收盘 %.3f 跌破 MA20 %.3f"
            % (
                sector_name or "所属行业",
                "暂缺" if sector_pct is None else "%.2f" % sector_pct,
                ctx.get("sector_rank") if ctx.get("sector_rank") is not None else "?",
                ctx.get("sector_total") if ctx.get("sector_total") is not None else "?",
                price, ma20,
            )
        )
        if severity != "red" and not action:
            severity = "orange"
            signal = "板块垫底 + 跌破 MA20"
            action = "🟠 板块遭抛弃，建议减仓"

    if not action:
        return None
    if alerts:
        reason = "；".join([bit for bit in [reason] + alerts if bit])
    return {
        "symbol": str(symbol),
        "name": _display_name(symbol, name),
        "type": HOLD_TYPE,
        "price": price,
        "cost": buy_price,
        "shares": int(shares) if shares else 0,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "stop_price": stop_price,
        "bb_mid": bb_mid,
        "bb_upper": bb_upper,
        "rsi": rsi,
        "ma20": ma20,
        "ma60": ma60,
        "volume_ratio": None,
        "highest_price_since_buy": highest,
        "highest_date": highest_date,
        "highest_source": highest_source or "暂缺",
        "holding_days": holding_days,
        "holding_days_source": holding_days_source or "暂缺",
        "sector": sector_name,
        "sector_pct": sector_pct,
        "sector_rank": ctx.get("sector_rank"),
        "sector_total": ctx.get("sector_total"),
        "sector_bottom_decile": bool(ctx.get("sector_bottom_decile")),
        "temperature": temperature,
        "signal": signal,
        "severity": severity,
        "action": action,
        "reason": reason,
    }


def evaluate_watch(
    symbol: str,
    name: str,
    bars: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate one non-held watchlist name: MA60 break + 1.5x volume."""
    clean = normalize_params(params)
    close = _series(bars, "close")
    volume = _series(bars, "volume")
    price = _last(close)
    if price is None or price <= 0 or len(close) < MA_WINDOW:
        return None
    ma60 = _safe_ma(close, MA_WINDOW)
    if ma60 is None or ma60 <= 0 or price >= ma60 * (1.0 - MA60_BREAK_BUFFER_PCT):
        return None
    volume_ratio = None
    if len(volume) >= VOLUME_WINDOW + 1:
        prior = volume.iloc[-VOLUME_WINDOW - 1:-1]
        avg = _num(prior.mean())
        today_volume = _num(volume.iloc[-1])
        if avg and avg > 0 and today_volume is not None:
            volume_ratio = today_volume / avg
    if volume_ratio is None or volume_ratio <= VOLUME_MULTIPLIER:
        return None
    deviation = (price / ma60 - 1.0) * 100.0
    reason = (
        "收盘 %.3f 有效跌破 MA60 %.3f（低于 %.2f%%，阈值 -%.2f%%）；"
        "成交量为前 %d 日均量的 %.2f 倍（阈值 %.1f 倍）"
        % (
            price,
            ma60,
            abs(deviation),
            MA60_BREAK_BUFFER_PCT * 100.0,
            VOLUME_WINDOW,
            volume_ratio,
            VOLUME_MULTIPLIER,
        )
    )
    return {
        "symbol": str(symbol),
        "name": _display_name(symbol, name),
        "type": WATCH_TYPE,
        "price": price,
        "cost": None,
        "shares": 0,
        "pnl": None,
        "pnl_pct": None,
        "stop_price": None,
        "bb_mid": None,
        "bb_upper": None,
        "rsi": None,
        "ma20": _safe_ma(close, 20),
        "ma60": ma60,
        "volume_ratio": volume_ratio,
        "highest_price_since_buy": None,
        "holding_days": None,
        "sector": None,
        "sector_pct": None,
        "temperature": None,
        "signal": "趋势破位",
        "severity": "orange",
        "action": "🟠 趋势破位，移出自选",
        "reason": reason,
    }


def _ledger_positions(ledger: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in ledger.get("positions") or []:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").strip()
        try:
            shares = int(row.get("shares") or 0)
        except (TypeError, ValueError):
            shares = 0
        if symbol and shares > 0:
            out[symbol] = row
    return out


def _cache_bounds(symbol: str) -> tuple:
    meta = data.read_meta(symbol, "none")
    first = str(meta.get("first") or "2016-01-01")[:10]
    last = str(meta.get("last") or "")[:10]
    return first, last


def scan_sell(
    symbols: Optional[List[str]] = None,
    scan_date: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    ledger: Optional[Dict[str, Any]] = None,
    *,
    bars_loader: Optional[Callable[[str], pd.DataFrame]] = None,
    context_loader: Optional[Callable[[Dict[str, Dict[str, Any]], str], Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """Scan holdings and watchlist names and return only triggered exit risks.

    bars_loader and context_loader exist for deterministic tests. Production
    never uses bars_loader; the default path reads the local PIT cache through
    workbench.core.data and batches DuckDB holding context once per scan.
    """
    clean = normalize_params(params)
    book = ledger if ledger is not None else portfolio.load()
    holds = _ledger_positions(book)
    requested = list(
        dict.fromkeys(symbols or (list(holds.keys()) + list(data.list_symbols())))
    )
    if not requested:
        raise RuntimeError("本地没有可扫描的持仓或自选股；请先在数据页添加缓存。")

    if scan_date:
        scan_day = pd.Timestamp(scan_date).normalize().strftime("%Y-%m-%d")
    else:
        try:
            scan_day = data.get_latest_trade_date().strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001 - empty cache, still return a clean error
            scan_day = datetime.now().strftime("%Y-%m-%d")

    skipped: List[Dict[str, Any]] = []
    laggards: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    matches: List[Dict[str, Any]] = []
    refs: Dict[str, Dict[str, Any]] = {}
    bounds: Dict[str, tuple] = {}
    evaluated = 0
    context_errors: List[str] = []
    sector_snapshot: Dict[str, Dict[str, Any]] = {}
    contexts: Dict[str, Dict[str, Any]] = {}

    if holds and context_loader is not None:
        try:
            loaded = context_loader(holds, scan_day) or {}
            contexts = loaded.get("symbols") or loaded
            sector_snapshot = loaded.get("sectors") or {}
            context_errors.extend(loaded.get("context_errors") or [])
            if temperature is None:
                temperature = _num(loaded.get("temperature"))
        except Exception as exc:  # noqa: BLE001 - technical-only scan is allowed
            context_errors.append("持仓上下文加载失败：%s" % exc)
    elif holds and bars_loader is None:
        if temperature is None:
            try:
                dashboard = market_dashboard.load_market_dashboard()
                temperature, _label = _temperature_score(dashboard)
            except Exception as exc:  # noqa: BLE001 - macro optional
                context_errors.append("大盘温度不可用，宏观干涉已静默：%s" % exc)
        try:
            market_ctx = _market_context(holds, scan_day, temperature=temperature)
            contexts = market_ctx.get("symbols") or {}
            sector_snapshot = market_ctx.get("sectors") or {}
            context_errors.extend(market_ctx.get("context_errors") or [])
        except Exception as exc:  # noqa: BLE001
            context_errors.append("DuckDB 持仓上下文不可用，仅技术面：%s" % exc)

    for symbol in requested:
        is_holding = symbol in holds
        position = holds.get(symbol) or {}
        name = _display_name(
            symbol,
            position.get("name") if is_holding else None,
        )
        try:
            if bars_loader is not None:
                bars = bars_loader(symbol)
                if not isinstance(bars, pd.DataFrame) or len(bars) == 0:
                    raise RuntimeError("无可用日线")
                if "date" in bars.columns and len(bars):
                    last = str(pd.Timestamp(bars["date"].iloc[-1]).date())
                else:
                    last = scan_day
            else:
                if not data.cache_exists(symbol, "none"):
                    skipped.append({
                        "symbol": symbol,
                        "name": name,
                        "reason": "没有 none（未复权）回测缓存",
                    })
                    continue
                first, last = _cache_bounds(symbol)
                bounds[symbol] = (first, last)
                if last and last < scan_day:
                    row = {
                        "symbol": symbol,
                        "name": name,
                        "last_bar": last,
                        "reason": "缓存未更新到扫描日（末根 %s）" % last,
                    }
                    laggards.append(row)
                    skipped.append(row)
                    continue
                snap = data.snapshot(
                    symbol, first or "2016-01-01", scan_day,
                    as_of=scan_day, adjust="none",
                )
                audit = snap.get("audit") or {}
                if not audit.get("pit_ok") or int(audit.get("lookahead_rows") or 0) != 0:
                    errors.append({
                        "symbol": symbol,
                        "error": "PIT 审计不通过：%s" % json.dumps(
                            audit, ensure_ascii=False
                        ),
                    })
                    continue
                bars = data.load_bars(
                    symbol, first or "2016-01-01", scan_day,
                    as_of=scan_day, adjust="none",
                )
                name = _display_name(symbol, snap.get("name") or name)
                refs[symbol] = {
                    "name": name,
                    "data_ref": snap.get("data_ref"),
                    "sha": audit.get("frame_sha1_10"),
                    "rows": int(audit.get("rows_returned") or 0),
                    "last_bar": audit.get("last_bar"),
                    "pit_ok": bool(audit.get("pit_ok")),
                    "lookahead_rows": int(audit.get("lookahead_rows") or 0),
                }
            if is_holding:
                row = evaluate_holding(
                    symbol, name, bars, position, clean,
                    context=contexts.get(symbol) or {},
                )
            else:
                if len(bars) < MA_WINDOW:
                    skipped.append({
                        "symbol": symbol,
                        "name": name,
                        "reason": "历史不足（%d 根，MA60 至少需要 %d 根）"
                        % (len(bars), MA_WINDOW),
                    })
                    continue
                row = evaluate_watch(symbol, name, bars, clean)
            evaluated += 1
            if row:
                if bars_loader is None:
                    row["data_ref"] = (refs.get(symbol) or {}).get("data_ref")
                    row["sha"] = (refs.get(symbol) or {}).get("sha")
                row["date"] = scan_day
                matches.append(row)
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the scan
            errors.append({"symbol": symbol, "error": str(exc)})

    if bounds and bars_loader is None:
        latest_cache_day = max(last for _first, last in bounds.values() if last)
        coverage = sum(1 for _first, last in bounds.values() if last >= scan_day)
    else:
        latest_cache_day = scan_day
        coverage = evaluated
    severity_order = {"red": 0, "yellow": 1, "orange": 2}
    matches.sort(
        key=lambda x: (severity_order.get(str(x.get("severity")), 9), x["symbol"])
    )
    return {
        "ok": True,
        "mode": "sell",
        "scan_date": scan_day,
        "scan_date_coverage": int(coverage),
        "latest_cache_day": latest_cache_day,
        "generated_at": datetime.now().astimezone().isoformat(),
        "params": clean,
        "symbols_total": len(requested),
        "holdings_total": len([s for s in requested if s in holds]),
        "watch_total": len([s for s in requested if s not in holds]),
        "evaluated": evaluated,
        "triggered": len(matches),
        "temperature": temperature,
        "sector_snapshot": sector_snapshot,
        "context_errors": context_errors,
        "matches": matches,
        "laggards": laggards,
        "skipped": skipped,
        "errors": errors,
        "data_refs": refs,
    }


def scan_csv(result: Dict[str, Any]) -> str:
    """CSV export with the same columns as the sell-risk table."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "代码", "名称", "类型", "最新价", "持仓成本", "浮动盈亏",
        "触发原因", "建议动作", "扫描日",
    ])
    for row in result.get("matches") or []:
        writer.writerow([
            row.get("symbol"),
            row.get("name"),
            row.get("type"),
            "%.3f" % float(row.get("price") or 0.0),
            "" if row.get("cost") is None else "%.4f" % float(row["cost"]),
            "" if row.get("pnl") is None else "%.2f" % float(row["pnl"]),
            row.get("reason"),
            row.get("action"),
            row.get("date"),
        ])
    return buf.getvalue()


def save_scan(
    result: Dict[str, Any], out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Persist one sell-scan snapshot; never writes to the PIT data cache."""
    target = Path(out_dir) if out_dir is not None else SCAN_DIR
    target.mkdir(parents=True, exist_ok=True)
    scan_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    payload = dict(result)
    payload["scan_id"] = scan_id
    payload["saved_at"] = datetime.now().astimezone().isoformat()
    path = target / ("sell_radar_%s.json" % scan_id)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return {"scan_id": scan_id, "path": str(path), "payload": payload}


def _temperature_score(payload: Optional[Dict[str, Any]]) -> tuple:
    if not isinstance(payload, dict):
        return None, None
    temp = payload.get("temperature")
    if isinstance(temp, dict):
        return _num(temp.get("score")), temp.get("label") or temp.get("state")
    if isinstance(temp, (int, float)):
        return _num(temp), None
    return None, None


def _temperature_fallback() -> tuple:
    try:
        rows = market_history.load_history(limit=1)
    except Exception:  # noqa: BLE001 - advisory only
        return None, None, None
    if not rows:
        return None, None, None
    row = rows[-1]
    return _num(row.get("temperature")), row.get("trade_date"), "本地历史快照"


def _suggested_position(score: float) -> int:
    if score >= 90:
        return 3
    if score >= 85:
        return 4
    return 5


def _futures_extreme(items: List[Dict[str, Any]]) -> tuple:
    """Return (is_extreme, detail, varieties) for a very wide discount."""
    severe: List[Dict[str, Any]] = []
    extreme_single: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if str(item.get("status") or "") != "贴水":
            continue
        rate = _num(item.get("basis_rate"))
        edge = _num(item.get("edge"))
        if rate is None:
            continue
        if rate >= FUTURES_EXTREME_RATE and edge is not None and edge >= FUTURES_EDGE_BPS_THRESHOLD:
            extreme_single.append(item)
        if rate >= FUTURES_BASIS_RATE_THRESHOLD and edge is not None and edge >= FUTURES_EDGE_BPS_THRESHOLD:
            severe.append(item)
    chosen = extreme_single or (severe if len(severe) >= 2 else [])
    if not chosen:
        return False, "", []
    varieties = [str(x.get("variety") or x.get("product") or "?") for x in chosen]
    detail = "、".join(
        "%s 贴水 %.2f%%（基差率），边际走阔 %s"
        % (
            str(x.get("variety") or "?"),
            float(x.get("basis_rate") or 0.0) * 100.0,
            (
                "%.1fbp" % float(x.get("edge"))
                if x.get("edge") is not None else "缺失"
            ),
        )
        for x in chosen
    )
    return True, detail, varieties


def global_risk(
    *,
    dashboard: Optional[Dict[str, Any]] = None,
    monitor: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Independent page-level macro risk panel; not a per-symbol signal."""
    warnings: List[str] = []
    dash = dashboard if dashboard is not None else market_dashboard.load_market_dashboard()
    score, label = _temperature_score(dash)
    temp_date = None
    temp_source = "本地大盘缓存"
    if isinstance(dash, dict):
        temp_date = dash.get("trade_date") or dash.get("as_of")
    if score is None:
        score, fallback_date, fallback_source = _temperature_fallback()
        if score is not None:
            temp_date = fallback_date
            temp_source = fallback_source or temp_source
    suggested = None
    heat_warning = ""
    if score is not None and score > HEAT_THRESHOLD:
        suggested = _suggested_position(score)
        heat_warning = (
            "⚠️ 市场过热（温度 %.1f，%s），建议整体仓位降至 %d 成。"
            % (score, label or "偏热", suggested)
        )
        warnings.append(heat_warning)

    fut = monitor if monitor is not None else None
    if fut is None:
        try:
            fut = futures_monitor.read_monitor()
        except Exception:  # noqa: BLE001 - macro panel must never block
            fut = None
    items = [x for x in ((fut or {}).get("items") or []) if isinstance(x, dict)]
    is_extreme, detail, varieties = _futures_extreme(items)
    futures_warning = ""
    if is_extreme:
        futures_warning = "⚠️ 系统性风险加剧：股指期货贴水极度恶化（%s）。" % detail
        warnings.append(futures_warning)

    return {
        "ok": True,
        "temperature": score,
        "temperature_label": label,
        "temperature_date": temp_date,
        "temperature_source": temp_source,
        "suggested_position": suggested,
        "heat_warning": heat_warning,
        "futures_ok": bool(items),
        "futures_as_of": (fut or {}).get("as_of"),
        "futures_extreme": is_extreme,
        "futures_varieties": varieties,
        "futures_detail": detail,
        "futures_warning": futures_warning,
        "warnings": warnings,
    }


def build_sell_prompt(
    row: Dict[str, Any],
    *,
    ledger: Optional[Dict[str, Any]] = None,
    scan: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a local, copyable sell-side diagnosis prompt for one row."""
    book = ledger if ledger is not None else portfolio.load()
    symbol = str(row.get("symbol") or "")
    name = str(row.get("name") or symbol)
    is_holding = str(row.get("type") or "") == HOLD_TYPE
    lines = [
        "# 持仓卖出诊断请求",
        "",
        "> 本文件由 Quant Workbench 在本地生成；全程 dry-run：不联网、不调用模型 API、不下单、不接券商。",
        "",
        "## 【角色设定】",
        "",
        "你是一个冷静、客观的持仓风险复核官。只评估卖出/减仓/继续持有，不建议加仓，不预测目标价，不承诺收益。",
        "",
        "## 【标的与持仓】",
        "",
        "| 项目 | 数值 |",
        "| --- | --- |",
        "| 标的 | %s · %s |" % (symbol, name),
        "| 类型 | %s |" % row.get("type"),
        "| 扫描日 | %s |" % (row.get("date") or (scan or {}).get("scan_date") or "缺失"),
        "| 最新价 | %.4f |" % float(row.get("price") or 0.0),
    ]
    if is_holding:
        lines.extend([
            "| 持仓成本 | %s |" % (
                "%.4f" % float(row["cost"]) if row.get("cost") is not None else "缺失"
            ),
            "| 持仓股数 | %s |" % (row.get("shares") if row.get("shares") is not None else "缺失"),
            "| 浮动盈亏 | %s |" % (
                "%.2f 元（%.2f%%）" % (
                    float(row["pnl"]), float(row["pnl_pct"] or 0.0) * 100.0
                ) if row.get("pnl") is not None else "缺失"
            ),
            "| 账本止损价 | %s |" % (
                "%.4f" % float(row["stop_price"]) if row.get("stop_price") is not None else "未设置"
            ),
            "| 买入后最高价 | %s |" % (
                "%.4f（%s，%s）" % (
                    float(row["highest_price_since_buy"]),
                    row.get("highest_date") or "日期暂缺",
                    row.get("highest_source") or "来源暂缺",
                ) if row.get("highest_price_since_buy") is not None else "暂缺"
            ),
            "| 持有交易日 | %s |" % (
                "%d（%s）" % (
                    int(row["holding_days"]),
                    row.get("holding_days_source") or "来源暂缺",
                ) if row.get("holding_days") is not None else "暂缺"
            ),
        ])
    else:
        lines.extend([
            "| 持仓成本 | 无（自选股，不持仓） |",
            "| 浮动盈亏 | 无（无持仓） |",
        ])
    lines.extend([
        "",
        "## 【触发信号】",
        "",
        "- 环境摘要：大盘温度 %s 度，所属板块 %s 涨跌幅 %s%%，买入后最高价 %s，已触发 %s 级别信号。" % (
            "暂缺" if row.get("temperature") is None else "%.1f" % float(row["temperature"]),
            row.get("sector") or "暂缺",
            "暂缺" if row.get("sector_pct") is None else "%.2f" % float(row["sector_pct"]),
            "暂缺" if row.get("highest_price_since_buy") is None else "%.4f" % float(row["highest_price_since_buy"]),
            row.get("signal") or row.get("action") or "未知",
        ),
        "- 严重度：%s" % (row.get("severity") or "未知"),
        "- 建议动作（系统规则，不是实盘指令）：%s" % (row.get("action") or "缺失"),
        "- 触发原因：%s" % (row.get("reason") or "缺失"),
        "- 指标快照：MA60=%s；布林中轨=%s；RSI=%s；量比=%s" % (
            "缺失" if row.get("ma60") is None else "%.4f" % float(row["ma60"]),
            "缺失" if row.get("bb_mid") is None else "%.4f" % float(row["bb_mid"]),
            "缺失" if row.get("rsi") is None else "%.2f" % float(row["rsi"]),
            "缺失" if row.get("volume_ratio") is None else "%.2f" % float(row["volume_ratio"]),
        ),
    ])
    if scan and scan.get("scan_date"):
        lines.append("- 扫描批次：%s（%d 只触发）" % (
            scan.get("scan_date"), int(scan.get("triggered") or 0)
        ))
    if row.get("data_ref"):
        lines.extend([
            "- 数据快照：%s" % row.get("data_ref"),
            "- 快照 SHA 前缀：%s" % (row.get("sha") or "缺失"),
        ])
    lines.extend([
        "",
        "## 【强制回答】",
        "",
        "1. 判断触发信号是真破位/真止损还是单日噪声，说明依据；",
        "2. 在 清仓 / 减仓 / 继续持有 中三选一，给出明确动作；",
        "3. 说明该动作依赖的复核条件（例如次日开盘、成交量、板块联动），并指出哪些数据缺失；",
        "4. 不得建议加仓，不得承诺未来收益，不得把本 Prompt 当成实盘指令。",
        "",
        "## 【数据边界】",
        "",
        "- 价格与指标来自本地未复权（none）日线缓存，严格不超过扫描日；",
        "- 持仓成本、股数与止损价来自本地 JSON 账本；本任务只读账本；",
        "- 实盘开关始终关闭，所有执行仍为 dry-run。",
        "",
    ])
    return "\n".join(lines)


def prompt_filename(row: Dict[str, Any]) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return "sell_prompt_%s_%s.md" % (str(row.get("symbol") or "unknown"), stamp)


def export_prompt(
    row: Dict[str, Any], text: Optional[str] = None, directory: Optional[Path] = None
) -> Path:
    folder = Path(directory) if directory is not None else PROMPT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / prompt_filename(row)
    path.write_text(text if text is not None else build_sell_prompt(row), encoding="utf-8")
    return path
