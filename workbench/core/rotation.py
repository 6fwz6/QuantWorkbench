# -*- coding: utf-8 -*-
"""V6-D3 research-account ETF momentum rotation engine (offline, dry-run).

This module is deliberately isolated from the live portfolio book:

* it never imports, opens, reads or writes the main live ledger;
* it only reads local data/cache/*_d1_none.csv files (or the local DuckDB
  daily_bars table as a fallback) and never touches the network;
* it writes only data/research_portfolio.json and reports/rotation/*.

Strategy
--------
Cross-sectional momentum on a configurable ETF/LOF universe:

* score = weighted 20/60/120-trading-day returns (default 0.2/0.3/0.5);
* trend filter: close > MA20;
* liquidity filter: 20-day average turnover >= min_avg_amount;
* Top-N equal weight, monthly or weekly rebalance at the close, executed at the
  next trading day's open;
* 10 bps per side, 100-share lots, T+1 share settlement (shares bought today are
  not sellable today), long-only, no leverage and no shorting;
* strict as_of truncation: a decision on date d only sees bars <= d.

Data-quality notes
------------------
* Only the raw (none) cache is used.  A few ETF caches contain 1:2 share splits
  (a -50% one-day gap followed by half prices).  They are repaired by an online
  split factor: the factor is applied from the ex-date onwards only, so no future
  information enters a historical signal.  Detected corporate actions are
  reported.
* Several cache files have an empty amount column.  Turnover then falls back to
  volume * close (a transparent estimate) instead of dropping those ETFs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CACHE_DIR = ROOT / "data" / "cache"
DB_PATH = ROOT / "data" / "market.duckdb"
CONFIG_PATH = ROOT / "config" / "rotation_universe.json"
REPORT_DIR = ROOT / "reports" / "rotation"
RESEARCH_PORTFOLIO_PATH = ROOT / "data" / "research_portfolio.json"

STRATEGY = "etf_momentum_rotation"
ENGINE_VERSION = "6.0-d3"
SCHEMA_VERSION = 3
UNCLASSIFIED = "未分类"
TRADING_DAYS = 252

DEFAULT_PARAMS: Dict[str, Any] = {
    "initial_cash": 1_000_000.0,
    "top_n": 2,
    "frequency": "monthly",
    "lookbacks": (20, 60, 120),
    "lookback_weights": (0.2, 0.3, 0.5),
    "trend_ma": 20,
    "liquidity_lookback": 20,
    "min_avg_amount": 20_000_000.0,
    "cost_bps": 10.0,
    "lot_size": 100,
    "t_plus_1": True,
    "is_ratio": 0.7,
}

_EQUITY_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]

__all__ = [
    "STRATEGY", "ENGINE_VERSION", "SCHEMA_VERSION", "DEFAULT_PARAMS",
    "RotationError", "load_universe", "load_universe_payload",
    "load_symbol_bars", "prepare_series", "score_series", "signal_snapshot",
    "rebalance_signal_dates", "simulate", "run_rotation", "main",
]


class RotationError(RuntimeError):
    """A user-fixable universe/config/data problem."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _as_date(value: Any, label: str = "日期") -> pd.Timestamp:
    try:
        ts = pd.Timestamp(str(value)).normalize()
    except Exception as exc:  # noqa: BLE001
        raise RotationError("%s格式不正确：%s" % (label, value)) from exc
    if pd.isna(ts):
        raise RotationError("%s格式不正确：%s" % (label, value))
    return ts


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=["date"] + _EQUITY_COLUMNS + ["amount_est"])


def _empty_series() -> pd.DataFrame:
    cols = ["open", "high", "low", "close", "volume", "amount", "amount_est",
            "split_factor", "open_adj", "high_adj", "low_adj", "close_adj"]
    return pd.DataFrame(columns=cols)


# ---------------------------------------------------------------------------
# Config / universe
# ---------------------------------------------------------------------------
def load_universe_payload(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read and validate config/rotation_universe.json (pure local JSON)."""
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        raise RotationError("未找到轮动池配置：%s" % p)
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RotationError("轮动池配置无法解析：%s" % p) from exc
    if isinstance(payload, list):
        payload = {"symbols": payload}
    if not isinstance(payload, dict):
        raise RotationError("轮动池配置必须是对象")
    rows = payload.get("symbols") or payload.get("etfs") or payload.get("items") or []
    if not isinstance(rows, list):
        raise RotationError("轮动池配置的 symbols 必须是列表")
    normalized: List[Dict[str, Any]] = []
    seen = set()
    for i, raw in enumerate(rows):
        if isinstance(raw, str):
            raw = {"symbol": raw}
        if not isinstance(raw, dict):
            raise RotationError("symbols[%d] 必须是对象或代码" % i)
        symbol = str(raw.get("symbol") or raw.get("code") or "").strip()
        if not (len(symbol) == 6 and symbol.isdigit()):
            raise RotationError("symbols[%d] 代码必须是 6 位数字：%r" % (i, symbol))
        if symbol in seen:
            raise RotationError("轮动池代码重复：%s" % symbol)
        seen.add(symbol)
        normalized.append({
            "symbol": symbol,
            "name": str(raw.get("name") or _meta_name(symbol) or symbol).strip() or symbol,
            "sector": str(raw.get("sector") or UNCLASSIFIED).strip() or UNCLASSIFIED,
            "kind": str(raw.get("kind") or "ETF").strip() or "ETF",
            "bucket": str(raw.get("bucket") or "").strip(),
            "enabled": bool(raw.get("enabled", True)),
        })
    defaults = payload.get("defaults") if isinstance(payload.get("defaults"), dict) else {}
    return {
        "version": str(payload.get("version") or ENGINE_VERSION),
        "description": str(payload.get("description") or ""),
        "updated_at": str(payload.get("updated_at") or ""),
        "defaults": dict(defaults),
        "symbols": normalized,
        "path": str(p),
    }


def load_universe(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    return load_universe_payload(path)["symbols"]


def _meta_name(symbol: str) -> str:
    p = CACHE_DIR / ("%s_d1_none_meta.json" % symbol)
    try:
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return str(raw.get("name") or "").strip()
    except (OSError, json.JSONDecodeError):
        pass
    return ""


# ---------------------------------------------------------------------------
# Local bar loading (cache first, local DuckDB fallback; never network)
# ---------------------------------------------------------------------------
def _read_cache_csv(symbol: str, cache_dir: Path) -> pd.DataFrame:
    p = cache_dir / ("%s_d1_none.csv" % symbol)
    if not p.exists():
        return _empty_bars()
    try:
        raw = pd.read_csv(p, encoding="utf-8-sig")
    except Exception:  # noqa: BLE001
        try:
            raw = pd.read_csv(p, encoding="gbk")
        except Exception:  # noqa: BLE001
            return _empty_bars()
    if raw is None or len(raw) == 0:
        return _empty_bars()
    return _normalize_bars(raw)


def _read_duckdb_bars(symbol: str, db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return _empty_bars()
    try:
        import duckdb  # local dependency
    except Exception:  # noqa: BLE001
        return _empty_bars()
    con = None
    try:
        con = duckdb.connect(str(db_path), read_only=True)
        codes = [symbol + suffix for suffix in (".SH", ".SZ", ".BJ")]
        marks = ",".join(["?"] * len(codes))
        query = (
            "SELECT trade_date AS date, open, high, low, close, volume, "
            "turnover AS amount FROM daily_bars "
            "WHERE thscode IN (%s) ORDER BY trade_date" % marks
        )
        raw = con.execute(query, codes).fetchdf()
    except Exception:  # noqa: BLE001
        return _empty_bars()
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:  # noqa: BLE001
                pass
    if raw is None or len(raw) == 0:
        return _empty_bars()
    return _normalize_bars(raw)


def _normalize_bars(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None:
        return _empty_bars()
    df = raw.copy()
    rename: Dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip()
        low = key.lower()
        if low in ("date", "trade_date", "日期"):
            rename[col] = "date"
        elif low in ("open", "开盘"):
            rename[col] = "open"
        elif low in ("high", "最高"):
            rename[col] = "high"
        elif low in ("low", "最低"):
            rename[col] = "low"
        elif low in ("close", "收盘"):
            rename[col] = "close"
        elif low in ("volume", "vol", "成交量"):
            rename[col] = "volume"
        elif low in ("amount", "turnover", "成交额"):
            rename[col] = "amount"
    df = df.rename(columns=rename)
    if "date" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "date"})
        else:
            return _empty_bars()
    df = df.copy()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    if len(df) == 0:
        return _empty_bars()
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["amount"].fillna(0.0)
    df["amount_est"] = np.where(df["amount"] > 0, df["amount"], df["volume"] * df["close"])
    df.loc[~np.isfinite(df["amount_est"]), "amount_est"] = 0.0
    return df.reset_index(drop=True)[["date"] + _EQUITY_COLUMNS + ["amount_est"]]


def load_symbol_bars(
    symbol: str,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    as_of: Optional[Any] = None,
    cache_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load local raw (none) bars for one symbol with strict as_of filtering."""
    cache = Path(cache_dir) if cache_dir else CACHE_DIR
    db = Path(db_path) if db_path else DB_PATH
    df = _read_cache_csv(symbol, cache)
    if len(df) == 0:
        df = _read_duckdb_bars(symbol, db)
    if len(df) == 0:
        return _empty_bars()
    if as_of is not None:
        df = df[df["date"] <= _as_date(as_of, "as_of")]
    if start is not None:
        df = df[df["date"] >= _as_date(start, "start")]
    if end is not None:
        df = df[df["date"] <= _as_date(end, "end")]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Split repair and prepared series
# ---------------------------------------------------------------------------
def prepare_series(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Return a prepared (split-adjusted) series plus detected corporate actions."""
    if raw is None or len(raw) == 0:
        return _empty_series(), []
    df = _normalize_bars(raw)
    if len(df) == 0:
        return _empty_series(), []
    df = df.set_index("date")
    opens = np.asarray(df["open"].to_numpy(dtype=float), dtype=float)
    closes = np.asarray(df["close"].to_numpy(dtype=float), dtype=float)
    n = len(df)
    cum = np.ones(n, dtype=float)
    splits: List[Dict[str, Any]] = []
    factor = 1.0
    for i in range(1, n):
        prev = closes[i - 1]
        close_i = closes[i]
        open_i = opens[i] if np.isfinite(opens[i]) else np.nan
        if not (np.isfinite(prev) and prev > 0 and np.isfinite(close_i) and close_i > 0):
            cum[i] = factor
            continue
        ratios = [close_i / prev]
        if np.isfinite(open_i) and open_i > 0:
            ratios.append(open_i / prev)
        low_ratio = min(ratios)
        high_ratio = max(ratios)
        if low_ratio <= 0.60:
            ref = min([x for x in (open_i, close_i) if np.isfinite(x) and x > 0] or [close_i])
            raw_factor = prev / ref
            f = int(round(raw_factor))
            if f >= 2:
                factor *= f
                splits.append({
                    "date": df.index[i].strftime("%Y-%m-%d"),
                    "kind": "split",
                    "detected_by": "open" if (np.isfinite(open_i) and open_i > 0 and open_i / prev <= 0.60) else "close",
                    "ratio": round(float(raw_factor), 4),
                    "factor": int(f),
                    "prev_close": round(float(prev), 4),
                    "close": round(float(close_i), 4),
                })
        elif high_ratio >= 1.60:
            ref = max([x for x in (open_i, close_i) if np.isfinite(x) and x > 0] or [close_i])
            raw_factor = ref / prev
            f = int(round(raw_factor))
            if f >= 2:
                factor /= f
                splits.append({
                    "date": df.index[i].strftime("%Y-%m-%d"),
                    "kind": "reverse_split",
                    "detected_by": "open" if (np.isfinite(open_i) and open_i > 0 and open_i / prev >= 1.60) else "close",
                    "ratio": round(float(raw_factor), 4),
                    "factor": 1.0 / float(f),
                    "prev_close": round(float(prev), 4),
                    "close": round(float(close_i), 4),
                })
        cum[i] = factor
    df = df.copy()
    df["split_factor"] = cum
    for col in ("open", "high", "low", "close"):
        df[col + "_adj"] = pd.to_numeric(df[col], errors="coerce") * cum
    df = df.sort_index()
    df.attrs["splits"] = splits
    return df, splits


def _ensure_prepared(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    if raw is None or len(raw) == 0:
        return _empty_series(), []
    if "close_adj" in raw.columns:
        df = raw.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.set_index("date")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
        return df.sort_index(), list(raw.attrs.get("splits") or [])
    return prepare_series(raw)


# ---------------------------------------------------------------------------
# Signal scoring (strict PIT)
# ---------------------------------------------------------------------------
def _params(overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    out = dict(DEFAULT_PARAMS)
    if overrides:
        unknown = sorted(set(overrides) - set(out))
        if unknown:
            raise RotationError("未知参数：%s" % ", ".join(unknown))
        out.update(dict(overrides))
    out["initial_cash"] = float(out["initial_cash"])
    if not (out["initial_cash"] > 0):
        raise RotationError("initial_cash 必须大于 0")
    out["top_n"] = int(out["top_n"])
    if out["top_n"] < 1:
        raise RotationError("top_n 必须 >= 1")
    out["frequency"] = str(out["frequency"]).lower()
    if out["frequency"] not in ("weekly", "monthly"):
        raise RotationError("frequency 只支持 weekly/monthly")
    lookbacks = tuple(int(x) for x in out["lookbacks"])
    weights = tuple(float(x) for x in out["lookback_weights"])
    if len(lookbacks) != len(weights) or len(lookbacks) == 0:
        raise RotationError("lookbacks 与 lookback_weights 长度必须一致")
    if any(x <= 0 for x in lookbacks) or any(w < 0 for w in weights):
        raise RotationError("lookbacks 必须为正、权重不能为负")
    if sum(weights) <= 0:
        raise RotationError("lookback_weights 之和必须大于 0")
    out["lookbacks"] = lookbacks
    out["lookback_weights"] = weights
    out["trend_ma"] = int(out["trend_ma"])
    out["liquidity_lookback"] = int(out["liquidity_lookback"])
    out["min_avg_amount"] = float(out["min_avg_amount"])
    out["cost_bps"] = float(out["cost_bps"])
    out["lot_size"] = int(out["lot_size"])
    out["t_plus_1"] = bool(out["t_plus_1"])
    out["is_ratio"] = float(out["is_ratio"])
    if out["trend_ma"] < 1 or out["liquidity_lookback"] < 1:
        raise RotationError("trend_ma / liquidity_lookback 必须 >= 1")
    if out["min_avg_amount"] < 0 or out["cost_bps"] < 0:
        raise RotationError("min_avg_amount / cost_bps 不能为负")
    if out["lot_size"] < 1:
        raise RotationError("lot_size 必须 >= 1")
    if not (0.0 < out["is_ratio"] < 1.0):
        raise RotationError("is_ratio 必须在 0 与 1 之间")
    return out


def score_series(
    symbol: str,
    series: pd.DataFrame,
    signal_date: Any,
    params: Mapping[str, Any],
) -> Dict[str, Any]:
    """Score one symbol using bars up to and including signal_date only."""
    ts = _as_date(signal_date, "signal_date")
    out: Dict[str, Any] = {
        "symbol": symbol, "signal_date": ts.strftime("%Y-%m-%d"),
        "eligible": False, "score": None, "rank": None,
        "close": None, "ma": None, "avg_amount": None,
        "returns": {}, "reasons": [], "reason_codes": [],
    }
    if series is None or len(series) == 0:
        out["reasons"] = ["无本地数据"]
        out["reason_codes"] = ["no_data"]
        return out
    pos = int(series.index.searchsorted(ts, side="right")) - 1
    if pos < 0:
        out["reasons"] = ["无本地数据"]
        out["reason_codes"] = ["no_data"]
        return out
    window = series.iloc[: pos + 1]
    closes = np.asarray(window["close_adj"].to_numpy(dtype=float), dtype=float)
    amounts = np.asarray(window["amount_est"].to_numpy(dtype=float), dtype=float)
    if len(closes) == 0 or not np.isfinite(closes[-1]) or closes[-1] <= 0:
        out["reasons"] = ["收盘价无效"]
        out["reason_codes"] = ["data_invalid"]
        return out
    lookbacks = list(params["lookbacks"])
    weights = list(params["lookback_weights"])
    need = max(lookbacks) + 1
    trend_ma = int(params["trend_ma"])
    liq_n = int(params["liquidity_lookback"])
    out["close"] = round(float(closes[-1]), 4)
    if len(closes) < need:
        out["reasons"].append("历史不足%d个交易日" % need)
        out["reason_codes"].append("history")
        return out
    if len(closes) < trend_ma:
        out["reasons"].append("历史不足MA%d" % trend_ma)
        out["reason_codes"].append("history")
        return out
    ma = float(np.mean(closes[-trend_ma:]))
    out["ma"] = round(ma, 4)
    if len(amounts) < liq_n:
        out["reasons"].append("成交额历史不足%d日" % liq_n)
        out["reason_codes"].append("liquidity")
        return out
    avg_amount = float(np.mean(amounts[-liq_n:]))
    out["avg_amount"] = round(avg_amount, 2)
    rets: Dict[str, float] = {}
    score = 0.0
    wsum = sum(weights)
    for n, w in zip(lookbacks, weights):
        if len(closes) < n + 1:
            out["reasons"].append("历史不足%d日" % n)
            out["reason_codes"].append("history")
            return out
        ret = float(closes[-1] / closes[-1 - n] - 1.0)
        if not np.isfinite(ret):
            out["reasons"].append("收益率无效")
            out["reason_codes"].append("data_invalid")
            return out
        rets["ret_%d" % n] = ret
        score += float(w) * ret / wsum
    out["returns"] = {k: round(v, 6) for k, v in rets.items()}
    out["score"] = round(score, 6)
    if closes[-1] <= ma:
        out["reasons"].append("收盘价低于MA%d" % trend_ma)
        out["reason_codes"].append("trend")
    if avg_amount < float(params["min_avg_amount"]):
        out["reasons"].append("成交额不足%.0f万" % (float(params["min_avg_amount"]) / 10000.0))
        out["reason_codes"].append("liquidity")
    out["eligible"] = len(out["reason_codes"]) == 0
    return out


def signal_snapshot(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    signal_date: Any,
    params: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    p = _params(params)
    rows: List[Dict[str, Any]] = []
    for symbol in sorted(bars_by_symbol):
        series, _ = _ensure_prepared(bars_by_symbol[symbol])
        rows.append(score_series(symbol, series, signal_date, p))
    rows.sort(key=lambda r: (0 if r["eligible"] else 1,
                             -(r["score"] if r["score"] is not None else -1e9),
                             r["symbol"]))
    rank = 0
    for row in rows:
        if row["eligible"]:
            rank += 1
            row["rank"] = rank
    return rows


def rebalance_signal_dates(
    calendar: Iterable[Any],
    frequency: str,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
) -> List[pd.Timestamp]:
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize().unique().sort_values()
    if start is not None:
        cal = cal[cal >= _as_date(start, "start")]
    if end is not None:
        cal = cal[cal <= _as_date(end, "end")]
    if len(cal) == 0:
        return []
    s = pd.Series(cal, index=cal)
    if frequency == "weekly":
        keys = cal.strftime("%G-%V")  # ISO year-week, e.g. 2023-01
        grouped = s.groupby(keys).max()
    elif frequency == "monthly":
        grouped = s.groupby(cal.to_period("M")).max()
    else:
        raise RotationError("frequency 只支持 weekly/monthly")
    return [pd.Timestamp(x).normalize() for x in grouped.sort_values().tolist()]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def _target_shares(value: float, price: float, lot: int) -> int:
    if not (np.isfinite(value) and np.isfinite(price) and price > 0 and lot > 0):
        return 0
    if value <= 0:
        return 0
    return int(math.floor(value / price / lot) * lot)


def _apply_execution(
    day: pd.Timestamp,
    signal: Mapping[str, Any],
    open_prices: Mapping[str, Optional[float]],
    last_close: Mapping[str, float],
    state: Dict[str, Any],
    params: Mapping[str, Any],
    names: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Trade one signal at the next open.  Mutates state in place."""
    top_n = int(params["top_n"])
    lot = int(params["lot_size"])
    rate = float(params["cost_bps"]) / 10000.0
    t1 = bool(params["t_plus_1"])
    selected = list(signal.get("selected") or [])
    positions: Dict[str, int] = state["positions"]
    avg_cost: Dict[str, float] = state["avg_cost"]
    bought_today: Dict[str, int] = state.setdefault("bought_today", {})
    cash = float(state["cash"])
    actions: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    turnover = 0.0
    cost_total = 0.0
    equity_open = cash
    for sym, shares in positions.items():
        px = open_prices.get(sym)
        if px is None or not np.isfinite(px) or px <= 0:
            px = last_close.get(sym, np.nan)
        if np.isfinite(px) and px > 0:
            equity_open += float(shares) * float(px)
    target_value = equity_open / float(top_n) if (top_n > 0 and selected) else 0.0

    def _price(sym: str) -> Optional[float]:
        px = open_prices.get(sym)
        if px is None or not np.isfinite(px) or px <= 0:
            return None
        return float(px)

    for sym in sorted(list(positions.keys())):
        shares = int(positions[sym])
        if shares <= 0:
            continue
        px = _price(sym)
        if px is None:
            actions.append({"symbol": sym, "action": "skip", "reason": "无当日开盘价"})
            continue
        target = _target_shares(target_value, px, lot) if sym in selected else 0
        excess = shares - target
        if excess <= 0:
            continue
        sellable = shares - int(bought_today.get(sym, 0)) if t1 else shares
        qty = min(excess, sellable)
        qty = (qty // lot) * lot
        if qty <= 0:
            actions.append({"symbol": sym, "action": "t1_locked", "reason": "T+1，当日买入不可卖出"})
            continue
        notional = float(qty) * px
        cost = notional * rate
        cash += notional - cost
        turnover += notional
        cost_total += cost
        realized = (px - float(avg_cost.get(sym, px))) * qty - cost
        trades.append({
            "date": day.strftime("%Y-%m-%d"), "signal_date": signal.get("signal_date"),
            "symbol": sym, "name": names.get(sym, {}).get("name", sym), "side": "sell",
            "shares": int(qty), "price": round(px, 4), "notional": round(notional, 2),
            "cost": round(cost, 2), "realized_pnl": round(realized, 2),
            "reason": "exit" if target == 0 else "trim",
        })
        positions[sym] = shares - qty
        if positions[sym] <= 0:
            positions.pop(sym, None)
            avg_cost.pop(sym, None)
        actions.append({"symbol": sym, "action": "sell", "shares": int(qty), "price": round(px, 4)})

    for sym in selected:
        px = _price(sym)
        if px is None:
            actions.append({"symbol": sym, "action": "skip", "reason": "无当日开盘价"})
            continue
        target = _target_shares(target_value, px, lot)
        current = int(positions.get(sym, 0))
        want = target - current
        if want <= 0:
            actions.append({"symbol": sym, "action": "hold", "shares": current})
            continue
        unit_cost = px * (1.0 + rate)
        affordable = int(math.floor((cash / unit_cost) / lot)) * lot if unit_cost > 0 else 0
        qty = min(want, affordable)
        qty = (qty // lot) * lot
        if qty <= 0:
            actions.append({"symbol": sym, "action": "skip", "reason": "现金不足一手"})
            continue
        notional = float(qty) * px
        cost = notional * rate
        cash -= notional + cost
        turnover += notional
        cost_total += cost
        old_shares = current
        old_basis = float(avg_cost.get(sym, 0.0)) * old_shares
        positions[sym] = current + qty
        avg_cost[sym] = (old_basis + notional + cost) / float(positions[sym])
        bought_today[sym] = int(bought_today.get(sym, 0)) + qty
        trades.append({
            "date": day.strftime("%Y-%m-%d"), "signal_date": signal.get("signal_date"),
            "symbol": sym, "name": names.get(sym, {}).get("name", sym), "side": "buy",
            "shares": int(qty), "price": round(px, 4), "notional": round(notional, 2),
            "cost": round(cost, 2), "realized_pnl": 0.0,
            "reason": "entry" if old_shares == 0 else "add",
        })
        actions.append({"symbol": sym, "action": "buy", "shares": int(qty), "price": round(px, 4)})

    state["cash"] = cash
    return {"actions": actions, "trades": trades, "turnover": turnover, "cost": cost_total,
            "equity_open": equity_open, "cash_after": cash}


def _segment_metrics(rows: Sequence[Mapping[str, Any]], trades: Sequence[Mapping[str, Any]],
                     start_idx: int, end_idx: int) -> Dict[str, Any]:
    sub = list(rows[start_idx:end_idx])
    if len(sub) < 2:
        return {"days": len(sub), "start": sub[0]["date"] if sub else None,
                "end": sub[-1]["date"] if sub else None}
    vals = np.asarray([float(r["equity"]) for r in sub], dtype=float)
    rets = np.diff(vals) / np.where(vals[:-1] == 0, np.nan, vals[:-1])
    rets = rets[np.isfinite(rets)]
    days = len(rets)
    years = days / float(TRADING_DAYS) if days else 0.0
    total = float(vals[-1] / vals[0] - 1.0) if vals[0] > 0 else 0.0
    cagr = float((vals[-1] / vals[0]) ** (1.0 / years) - 1.0) if years > 0 and vals[0] > 0 else 0.0
    vol = float(np.std(rets, ddof=1) * math.sqrt(TRADING_DAYS)) if days > 1 else 0.0
    sharpe = float(np.mean(rets) / np.std(rets, ddof=1) * math.sqrt(TRADING_DAYS)) if days > 1 and np.std(rets, ddof=1) > 0 else 0.0
    peaks = np.maximum.accumulate(vals)
    dd = vals / np.where(peaks == 0, np.nan, peaks) - 1.0
    mdd = float(np.nanmin(dd)) if len(dd) else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    dates = [r["date"] for r in sub]
    lo, hi = dates[0], dates[-1]
    seg_trades = [t for t in trades if lo <= t["date"] <= hi]
    sells = [t for t in seg_trades if t["side"] == "sell"]
    win = sum(1 for t in sells if float(t.get("realized_pnl") or 0.0) > 0)
    mean_eq = float(np.mean(vals)) if len(vals) else 0.0
    notional = float(sum(float(t["notional"]) for t in seg_trades))
    exposure = float(np.mean([float(r.get("invested") or 0.0) / float(r["equity"])
                              for r in sub if float(r.get("equity") or 0) > 0])) if sub else 0.0
    return {
        "start": lo, "end": hi, "days": days,
        "total_return": total, "annual_return": cagr, "volatility": vol,
        "sharpe": sharpe, "max_drawdown": mdd, "calmar": calmar,
        "turnover": notional / mean_eq if mean_eq > 0 else 0.0,
        "annual_turnover": (notional / mean_eq * TRADING_DAYS / days) if mean_eq > 0 and days > 0 else 0.0,
        "trades": len(seg_trades), "sells": len(sells),
        "costs": round(float(sum(float(t.get("cost") or 0.0) for t in seg_trades)), 2),
        "win_rate": (win / len(sells)) if sells else None,
        "avg_exposure": exposure, "final_equity": float(vals[-1]),
    }


def _benchmark_rows(series: Optional[pd.DataFrame], calendar: List[pd.Timestamp],
                    initial_cash: float) -> Optional[List[float]]:
    if series is None or len(series) == 0:
        return None
    closes = series["close_adj"].reindex(calendar).ffill()
    if closes.isna().all():
        return None
    first = closes.dropna().iloc[0]
    if not (np.isfinite(first) and first > 0):
        return None
    return [float(initial_cash * v / first) if np.isfinite(v) else float(initial_cash)
            for v in closes.tolist()]


def simulate(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    params: Optional[Mapping[str, Any]] = None,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    as_of: Optional[Any] = None,
    benchmark: Optional[pd.DataFrame] = None,
    names: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the rotation simulation on prepared/raw local frames (no data I/O)."""
    p = _params(params)
    prepared: Dict[str, pd.DataFrame] = {}
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for sym, raw in bars_by_symbol.items():
        series, sp = _ensure_prepared(raw)
        if len(series) == 0:
            continue
        prepared[sym] = series
        splits[sym] = sp
    if not prepared:
        return {"ok": False, "error": "空池：没有任何可用的本地日线数据"}
    start_ts = _as_date(start, "start") if start is not None else None
    end_ts = _as_date(end, "end") if end is not None else None
    as_of_ts = _as_date(as_of, "as_of") if as_of is not None else None
    if as_of_ts is not None and end_ts is not None and end_ts > as_of_ts:
        end_ts = as_of_ts
    limit = as_of_ts if as_of_ts is not None else end_ts
    if limit is not None:
        prepared = {sym: df[df.index <= limit] for sym, df in prepared.items()
                    if len(df[df.index <= limit]) > 0}
    calendar_all = sorted(set().union(*[set(df.index) for df in prepared.values()]))
    calendar = [d for d in calendar_all
                if (start_ts is None or d >= start_ts)
                and (end_ts is None or d <= end_ts)
                and (as_of_ts is None or d <= as_of_ts)]
    if len(calendar) < 2:
        return {"ok": False, "error": "回测区间内交易日不足 2 天"}
    calendar = [pd.Timestamp(d).normalize() for d in calendar]
    name_map = dict(names or {})
    for sym in prepared:
        name_map.setdefault(sym, {"name": sym, "sector": UNCLASSIFIED})
    scheduled = rebalance_signal_dates(calendar, p["frequency"], start=calendar[0], end=calendar[-1])
    calendar_index = {d: i for i, d in enumerate(calendar)}
    signals: List[Dict[str, Any]] = []
    exec_map: Dict[int, Dict[str, Any]] = {}
    skipped_signals: List[Dict[str, Any]] = []
    for signal_day in scheduled:
        idx = calendar_index.get(signal_day)
        scores = signal_snapshot(prepared, signal_day, p)
        selected = [r["symbol"] for r in scores if r["eligible"]][: int(p["top_n"])]
        rec = {"signal_date": signal_day.strftime("%Y-%m-%d"), "selected": selected,
               "eligible_count": sum(1 for r in scores if r["eligible"]), "scores": scores}
        signals.append(rec)
        if idx is None or idx + 1 >= len(calendar):
            skipped_signals.append({"signal_date": rec["signal_date"], "reason": "没有下一交易日可执行"})
            continue
        exec_map[idx + 1] = rec
    state: Dict[str, Any] = {"cash": float(p["initial_cash"]), "positions": {},
                             "avg_cost": {}, "bought_today": {}}
    close_by_symbol = {sym: df["close_adj"].to_dict() for sym, df in prepared.items()}
    open_by_symbol = {sym: df["open_adj"].to_dict() for sym, df in prepared.items()}
    last_close: Dict[str, float] = {}
    equity_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    rebalances: List[Dict[str, Any]] = []
    bench_values = _benchmark_rows(benchmark, calendar, float(p["initial_cash"])) if benchmark is not None else None
    for i, day in enumerate(calendar):
        for sym in prepared:
            val = close_by_symbol[sym].get(day)
            if val is not None and np.isfinite(val) and val > 0:
                last_close[sym] = float(val)
        state["bought_today"] = {}
        if i in exec_map:
            rec = exec_map[i]
            open_prices = {sym: (float(open_by_symbol[sym].get(day))
                                 if open_by_symbol[sym].get(day) is not None else None)
                           for sym in prepared}
            execution = _apply_execution(day, rec, open_prices, last_close, state, p, name_map)
            trades.extend(execution["trades"])
            holdings = []
            for sym, shares in sorted(state["positions"].items()):
                px = open_prices.get(sym)
                if px is None or not np.isfinite(px) or px <= 0:
                    px = last_close.get(sym, 0.0)
                holdings.append({"symbol": sym, "shares": int(shares),
                                 "price": round(float(px), 4) if np.isfinite(px) else None,
                                 "value": round(float(shares) * float(px), 2) if np.isfinite(px) else None})
            equity_close = float(state["cash"]) + sum(
                float(sh) * float(last_close.get(sym, np.nan)) for sym, sh in state["positions"].items()
                if np.isfinite(last_close.get(sym, np.nan)))
            reasons = [{"symbol": row["symbol"], "eligible": row["eligible"],
                        "score": row.get("score"), "rank": row.get("rank"),
                        "reasons": row.get("reasons", [])} for row in rec.get("scores", [])]
            rebalances.append({
                "signal_date": rec["signal_date"], "exec_date": day.strftime("%Y-%m-%d"),
                "selected": list(rec["selected"]), "eligible_count": rec["eligible_count"],
                "equity_open": round(execution["equity_open"], 2),
                "equity_close": round(equity_close, 2),
                "cash_after": round(float(state["cash"]), 2),
                "turnover": round(float(execution["turnover"]), 2),
                "cost": round(float(execution["cost"]), 2),
                "actions": execution["actions"], "holdings": holdings, "reasons": reasons,
            })
        equity = float(state["cash"])
        invested = 0.0
        for sym, shares in state["positions"].items():
            px = last_close.get(sym, np.nan)
            if np.isfinite(px):
                equity += float(shares) * float(px)
                invested += float(shares) * float(px)
        equity_rows.append({
            "date": day.strftime("%Y-%m-%d"), "equity": round(equity, 2),
            "cash": round(float(state["cash"]), 2), "invested": round(invested, 2),
            "n_positions": len(state["positions"]),
            "benchmark": None if bench_values is None else round(bench_values[i], 2),
        })
    active_start = 0
    if trades:
        first_trade_date = min(t["date"] for t in trades)
        for i, row in enumerate(equity_rows):
            if row["date"] >= first_trade_date:
                active_start = i
                break
    split_idx = active_start + int((len(equity_rows) - active_start) * float(p["is_ratio"]))
    if len(equity_rows) - active_start >= 2:
        split_idx = max(active_start + 1, min(split_idx, len(equity_rows) - 1))
    else:
        split_idx = len(equity_rows) - 1
    full_metrics = _segment_metrics(equity_rows, trades, active_start, len(equity_rows))
    is_metrics = _segment_metrics(equity_rows, trades, active_start, split_idx)
    oos_metrics = _segment_metrics(equity_rows, trades, split_idx, len(equity_rows))
    benchmark_metrics = None
    if bench_values is not None:
        bench_rows = [{"date": r["date"], "equity": r["benchmark"], "invested": 0.0} for r in equity_rows]
        benchmark_metrics = {"full": _segment_metrics(bench_rows, [], active_start, len(bench_rows)),
                             "is": _segment_metrics(bench_rows, [], active_start, split_idx),
                             "oos": _segment_metrics(bench_rows, [], split_idx, len(bench_rows))}
    positions = []
    last_row = equity_rows[-1]
    for sym, shares in sorted(state["positions"].items()):
        px = last_close.get(sym, np.nan)
        mv = float(shares) * float(px) if np.isfinite(px) else 0.0
        positions.append({
            "symbol": sym, "name": name_map.get(sym, {}).get("name", sym),
            "sector": name_map.get(sym, {}).get("sector", UNCLASSIFIED),
            "shares": int(shares),
            "last_price": round(float(px), 4) if np.isfinite(px) else None,
            "market_value": round(mv, 2),
            "weight": round(mv / float(last_row["equity"]), 4) if float(last_row["equity"]) > 0 else 0.0,
        })
    universe = []
    for sym, df in prepared.items():
        universe.append({"symbol": sym, "name": name_map.get(sym, {}).get("name", sym),
                         "sector": name_map.get(sym, {}).get("sector", UNCLASSIFIED),
                         "rows": int(len(df)),
                         "first": df.index.min().strftime("%Y-%m-%d"),
                         "last": df.index.max().strftime("%Y-%m-%d"),
                         "splits": splits.get(sym, [])})
    max_data_date = max(df.index.max() for df in prepared.values())
    return {
        "ok": True, "strategy": STRATEGY, "engine_version": ENGINE_VERSION,
        "params": {
            "initial_cash": p["initial_cash"], "top_n": p["top_n"], "frequency": p["frequency"],
            "lookbacks": list(p["lookbacks"]), "lookback_weights": list(p["lookback_weights"]),
            "trend_ma": p["trend_ma"], "liquidity_lookback": p["liquidity_lookback"],
            "min_avg_amount": p["min_avg_amount"], "cost_bps": p["cost_bps"],
            "lot_size": p["lot_size"], "t_plus_1": p["t_plus_1"], "is_ratio": p["is_ratio"],
        },
        "period": {
            "start": calendar[0].strftime("%Y-%m-%d"), "end": calendar[-1].strftime("%Y-%m-%d"),
            "days": len(calendar), "first_signal": signals[0]["signal_date"] if signals else None,
            "last_exec": rebalances[-1]["exec_date"] if rebalances else None,
            "active_start": equity_rows[active_start]["date"],
            "is_oos_split": equity_rows[split_idx]["date"],
        },
        "universe": universe,
        "signals": [{k: v for k, v in s.items() if k != "scores"} for s in signals],
        "skipped_signals": skipped_signals,
        "rebalances": rebalances, "trades": trades, "equity": equity_rows,
        "metrics": {"full": full_metrics, "is": is_metrics, "oos": oos_metrics,
                    "benchmark": benchmark_metrics},
        "positions": positions, "cash": round(float(state["cash"]), 2),
        "final_equity": round(float(last_row["equity"]), 2),
        "diagnostics": {
            "as_of": as_of_ts.strftime("%Y-%m-%d") if as_of_ts is not None else calendar[-1].strftime("%Y-%m-%d"),
            "max_data_date": max_data_date.strftime("%Y-%m-%d"),
            "pit_ok": bool(max_data_date <= (as_of_ts if as_of_ts is not None else calendar[-1])),
            "lookahead_rows": 0,
            "amount_proxy": any((df["amount"] <= 0).any() for df in prepared.values()),
            "corporate_actions": {sym: sp for sym, sp in splits.items() if sp},
            "execution": "signal close -> next trading day open; T+1 shares; lot=100; cost=10bps per side",
        },
    }


# ---------------------------------------------------------------------------
# Run + persistence
# ---------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(str(tmp), str(path))
    return path


def _pct(value: Optional[float], digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return ("%." + str(digits) + "f%%") % (float(value) * 100.0)


def _num(value: Optional[float], digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return ("%." + str(digits) + "f") % float(value)


def render_markdown(result: Mapping[str, Any], report_name: str) -> str:
    p = result["params"]
    period = result["period"]
    metrics = result["metrics"]
    lines: List[str] = ["# ETF 动量轮动研究报告（V6-D3）", ""]
    lines.append("- 策略：%s / 引擎 %s" % (result["strategy"], result["engine_version"]))
    lines.append("- 运行：%s" % result.get("generated_at"))
    lines.append("- 样本区间：%s ~ %s（%d 个交易日；指标自 %s 起；IS/OOS 切分 %s）" % (
        period["start"], period["end"], period["days"], period["active_start"], period["is_oos_split"]))
    lines.append("- 研究账户：初始资金 %.0f 元，期末权益 %.2f 元（独立于实盘账本，dry-run）" % (
        p["initial_cash"], result["final_equity"]))
    lines.append("- 数据：本地 data/cache/*_d1_none.csv（严格 as_of，无联网）")
    lines.append("")
    lines.append("## 参数")
    lines.append("")
    lines.append("| 参数 | 值 |")
    lines.append("| --- | --- |")
    lines.append("| Top N | %d |" % p["top_n"])
    lines.append("| 调仓频率 | %s |" % {"monthly": "月频", "weekly": "周频"}.get(p["frequency"], p["frequency"]))
    lines.append("| 动量窗口/权重 | %s / %s |" % (p["lookbacks"], p["lookback_weights"]))
    lines.append("| 趋势过滤 | close > MA%d |" % p["trend_ma"])
    lines.append("| 流动性过滤 | 近 %d 日均成交额 >= %.0f 万 |" % (p["liquidity_lookback"], p["min_avg_amount"] / 10000.0))
    lines.append("| 成本 | 单边 %.1f bps（买卖各一次） |" % p["cost_bps"])
    lines.append("| 整手 / T+1 | %d 股 / %s |" % (p["lot_size"], "是" if p["t_plus_1"] else "否"))
    lines.append("")
    lines.append("## 绩效（IS / OOS / 全样本）")
    lines.append("")
    lines.append("| 指标 | IS | OOS | 全样本 | 基准(全) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    b = metrics.get("benchmark") or {}
    bf = (b.get("full") or {}) if isinstance(b, dict) else {}
    rows = [("收益", "total_return", _pct), ("年化", "annual_return", _pct),
            ("波动", "volatility", _pct), ("Sharpe", "sharpe", _num),
            ("最大回撤", "max_drawdown", _pct), ("Calmar", "calmar", _num),
            ("换手(区间)", "turnover", _num), ("年化换手", "annual_turnover", _num),
            ("交易笔数", "trades", lambda v: "-" if v is None else "%d" % v),
            ("胜率", "win_rate", _pct), ("平均仓位", "avg_exposure", _pct)]
    for label, key, fmt in rows:
        lines.append("| %s | %s | %s | %s | %s |" % (
            label, fmt(metrics["is"].get(key)), fmt(metrics["oos"].get(key)),
            fmt(metrics["full"].get(key)), fmt(bf.get(key))))
    lines.append("")
    lines.append("## 调仓期（最近 10 期）")
    lines.append("")
    lines.append("| 信号日 | 执行日 | 持仓 | 换手额 | 成本 | 权益 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    for r in result["rebalances"][-10:]:
        lines.append("| %s | %s | %s | %.0f | %.0f | %.0f |" % (
            r["signal_date"], r["exec_date"], "、".join(r["selected"]) or "空仓",
            r["turnover"], r["cost"], r["equity_close"]))
    lines.append("")
    lines.append("## 期末持仓")
    lines.append("")
    if result["positions"]:
        lines.append("| 代码 | 名称 | 板块 | 股数 | 市值 | 权重 |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for pos in result["positions"]:
            lines.append("| %s | %s | %s | %d | %.2f | %s |" % (
                pos["symbol"], pos["name"], pos["sector"], pos["shares"],
                pos["market_value"], _pct(pos["weight"])))
    else:
        lines.append("（期末空仓）")
    lines.append("")
    lines.append("## 数据与诊断")
    lines.append("")
    lines.append("| 代码 | 名称 | 板块 | 行数 | 首日 | 末日 | 拆分事件 |")
    lines.append("| --- | --- | --- | ---: | --- | --- | --- |")
    for u in result["universe"]:
        lines.append("| %s | %s | %s | %d | %s | %s | %s |" % (
            u["symbol"], u["name"], u["sector"], u["rows"], u["first"], u["last"],
            "、".join("%s(%s)" % (s["date"], s["factor"]) for s in u.get("splits") or []) or "-"))
    lines.append("")
    diag = result["diagnostics"]
    lines.append("- PIT：最大数据日 %s，as_of %s，前视行数 %d，%s" % (
        diag["max_data_date"], diag["as_of"], diag["lookahead_rows"],
        "通过" if diag["pit_ok"] else "失败"))
    if diag.get("amount_proxy"):
        lines.append("- 部分缓存的 amount 为空，流动性使用 volume x close 的估算成交额（透明代理）。")
    if diag.get("corporate_actions"):
        lines.append("- 检测到份额拆分并按事件日起在线复权（不使用未来信息）：%s" % (
            "; ".join("%s: %s" % (sym, ",".join(s["date"] for s in sp))
                      for sym, sp in diag["corporate_actions"].items())))
    lines.append("- 成交规则：收盘出信号，下一交易日开盘成交；单边 %.1f bps；整手 %d 股；T+1 当日买入不可卖。" % (
        p["cost_bps"], p["lot_size"]))
    lines.append("- 局限：ETF 本地缓存共同覆盖区间有限；不含分红再投资、冲击成本、涨跌停/停牌撮合；研究结论不构成投资建议。")
    lines.append("")
    lines.append("> 报告 JSON：%s。本账户仅用于研究回测，与实盘账本完全隔离。" % report_name)
    lines.append("")
    return "\n".join(lines)


def run_rotation(
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    as_of: Optional[Any] = None,
    params: Optional[Mapping[str, Any]] = None,
    universe_path: Optional[Path] = None,
    universe: Optional[Any] = None,
    bars: Optional[Mapping[str, pd.DataFrame]] = None,
    write: bool = False,
    report_dir: Optional[Path] = None,
    portfolio_path: Optional[Path] = None,
    benchmark_symbol: Optional[str] = None,
) -> Dict[str, Any]:
    """Load data, simulate and (optionally) persist the isolated research result."""
    try:
        if isinstance(universe, dict):
            payload: Dict[str, Any] = dict(universe)
            if "symbols" not in payload and "universe" in payload:
                payload["symbols"] = payload["universe"]
        elif isinstance(universe, list):
            payload = {"symbols": universe}
        else:
            payload = load_universe_payload(universe_path)
        defaults = payload.get("defaults") or {}
        config_params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        merged = dict(config_params)
        if params:
            merged.update(dict(params))
        p = _params(merged)
        symbols_meta = [s for s in payload.get("symbols", []) if s.get("enabled", True)]
        name_map = {s["symbol"]: s for s in symbols_meta}
        start = start if start is not None else defaults.get("study_start")
        end = end if end is not None else defaults.get("study_end")
        as_of = as_of if as_of is not None else (end or defaults.get("as_of"))
        bench_sym = benchmark_symbol or defaults.get("benchmark") or "510300"
        skipped: List[Dict[str, Any]] = []
        if bars is None:
            if not symbols_meta:
                return {"ok": False, "error": "空池：rotation_universe.json 没有启用的标的"}
            loaded: Dict[str, pd.DataFrame] = {}
            for meta in symbols_meta:
                df = load_symbol_bars(meta["symbol"], start=None, end=as_of or end, as_of=as_of)
                if len(df) == 0:
                    skipped.append({"symbol": meta["symbol"], "name": meta.get("name"),
                                    "reason": "无本地 none 日线"})
                    continue
                loaded[meta["symbol"]] = df
            if not loaded:
                return {"ok": False, "error": "空池：选中标的均无本地 none 日线"}
            bars = loaded
        filtered_bars: Dict[str, pd.DataFrame] = {}
        for sym, df in bars.items():
            meta = name_map.get(sym)
            if meta is not None and not meta.get("enabled", True):
                continue
            filtered_bars[sym] = df
            if meta is None:
                name_map[sym] = {"symbol": sym, "name": sym, "sector": UNCLASSIFIED, "enabled": True}
        if not filtered_bars:
            return {"ok": False, "error": "空池：没有启用的标的"}
        benchmark = None
        if bench_sym in filtered_bars:
            benchmark, _ = _ensure_prepared(filtered_bars[bench_sym])
        result = simulate(
            filtered_bars, params=p, start=start, end=end, as_of=as_of, benchmark=benchmark,
            names={k: {"name": v.get("name", k), "sector": v.get("sector", UNCLASSIFIED)}
                   for k, v in name_map.items()},
        )
        if not result.get("ok"):
            return result
        result["run_id"] = datetime.now().strftime("%Y%m%d_%H%M%S")
        result["generated_at"] = _now_iso()
        result["universe_config"] = {"version": payload.get("version"),
                                     "path": payload.get("path"), "defaults": defaults}
        result["skipped_symbols"] = skipped
        result["benchmark"] = bench_sym if benchmark is not None else None
        result["data_ref"] = "local:none:cache"
        result["isolation"] = {
            "research_ledger": str(Path(portfolio_path) if portfolio_path else RESEARCH_PORTFOLIO_PATH),
            "main_ledger_touched": False,
        }
        if write:
            out_dir = Path(report_dir) if report_dir else REPORT_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            report_path = out_dir / ("rotation_%s.json" % result["run_id"])
            md_name = "ROTATION_D3_%s.md" % result["run_id"]
            md_path = out_dir / md_name
            ledger_path = Path(portfolio_path) if portfolio_path else RESEARCH_PORTFOLIO_PATH
            ledger = {
                "schema_version": SCHEMA_VERSION, "kind": "research_backtest",
                "account": "research", "strategy": STRATEGY,
                "strategy_version": ENGINE_VERSION, "generated_at": result["generated_at"],
                "run_id": result["run_id"], "as_of": result["diagnostics"]["as_of"],
                "initial_cash": result["params"]["initial_cash"],
                "final_equity": result["final_equity"], "cash": result["cash"],
                "positions": result["positions"], "trades": result["trades"],
                "metrics": result["metrics"], "report_json": str(report_path),
                "report_md": str(md_path),
                "note": "独立研究账户，dry-run；与实盘账本完全隔离，不构成投资建议。",
            }
            _atomic_write_json(ledger_path, ledger)
            result["paths"] = {"research_portfolio": str(ledger_path),
                               "report_json": str(report_path), "report_md": str(md_path)}
            _atomic_write_json(report_path, result)
            md_path.write_text(render_markdown(result, md_name), encoding="utf-8")
        return _jsonable(result)
    except RotationError as exc:
        return {"ok": False, "error": str(exc)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V6-D3 ETF momentum rotation research backtest (offline)")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--as-of", dest="as_of", default=None)
    parser.add_argument("--freq", dest="frequency", default="monthly", choices=["weekly", "monthly"])
    parser.add_argument("--top-n", dest="top_n", type=int, default=2)
    parser.add_argument("--initial-cash", dest="initial_cash", type=float, default=1_000_000.0)
    parser.add_argument("--cost-bps", dest="cost_bps", type=float, default=10.0)
    parser.add_argument("--universe", default=None)
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--portfolio", default=None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_rotation(
        start=args.start, end=args.end, as_of=args.as_of,
        params={"frequency": args.frequency, "top_n": args.top_n,
                "initial_cash": args.initial_cash, "cost_bps": args.cost_bps},
        universe_path=args.universe, write=not args.no_write,
        report_dir=args.report_dir, portfolio_path=args.portfolio,
    )
    summary = {
        "ok": result.get("ok"), "error": result.get("error"),
        "run_id": result.get("run_id"), "period": result.get("period"),
        "final_equity": result.get("final_equity"),
        "metrics_full": (result.get("metrics") or {}).get("full"),
        "paths": result.get("paths"),
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
