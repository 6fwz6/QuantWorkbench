#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dsh-quant -- minimal local MCP server for A-share research (DRY RUN ONLY).

Tools
-----
quant_data_fetch(symbol, start, end, as_of=None, adjust="none", refresh=False)
    Point-in-Time daily-bar cache backed by Eastmoney push2his.
    Rows are only ever returned when date <= as_of, so a decision made at
    as_of physically cannot see a later bar.

quant_backtest_run(strategy_spec, data_ref, cost_bps=10, t_plus_1=True,
                   limit_filter=True, initial_cash=1000000, position_pct=1.0,
                   fee_model=None)
    Event-driven backtest. Signals are decided on a close and filled on the
    NEXT open in a daily proxy. T+1 and the opening price limit restrict fills;
    daily volume is checked only after execution, not as an auction quantity.
    fee_model (optional dict {commission_rate, min_commission, stamp_duty,
    transfer_fee}) replaces synthetic cost_bps with a fixed fee schedule.

quant_risk_check(order_intent, account)
    Three hard gates: single position <= 20% of equity, ATR*2 stop distance
    implying <= 1% equity loss, strategy max drawdown * invested share <=
    total loss tolerance (default 10%). Fails closed on missing inputs.

quant_execute_sim(order_intent)
    Paper broker ledger. Any mode other than sim/paper/dry_run raises.

Transport: newline-delimited JSON-RPC 2.0 on stdin/stdout (MCP stdio).
Only protocol frames may reach stdout; diagnostics go to stderr.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import traceback
import urllib.parse
import urllib.request
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SERVER_NAME = "dsh-quant"
SERVER_VERSION = "0.1.0"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = Path(os.environ.get("QUANT_DATA_DIR", ROOT / "data"))
CACHE_DIR = DATA_DIR / "cache"

try:
    from workbench.core import volume_units
except Exception:  # pragma: no cover - standalone MCP startup fallback
    volume_units = None
try:
    from workbench.core import fees as fee_lib
except Exception:  # pragma: no cover - standalone MCP startup fallback
    fee_lib = None
try:
    from workbench.core import backtest_audit
except Exception:  # pragma: no cover - standalone MCP startup fallback
    backtest_audit = None
PAPER_DIR = DATA_DIR / "paper"
REPORT_DIR = ROOT / "reports"

EM_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

DEFAULT_COST_BPS = 10.0
DEFAULT_LIMIT_PCT = 0.10
DEFAULT_LOT = 100
OPENING_LIMIT_RULE = "configured_pct_of_previous_close_rounded_to_cny_tick"
DAILY_VOLUME_RULE = "ex_post_daily_volume_diagnostics_only"
OPEN_VOLUME_STRICT_RULE = "strict_open_volume_evidence_or_reject_full_order"
# Preserve legacy reason buckets for consumers; these names no longer imply
# that the engine observed an all-day one-word board.
LEGACY_LIMIT_REASON = {"opening_limit_up": "one_word_limit_up",
                       "opening_limit_down": "one_word_limit_down"}
RISK_POSITION_CAP = 0.20
RISK_SINGLE_LOSS_CAP = 0.01
RISK_TOTAL_LOSS_CAP = 0.10


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


AUDIT_SCHEMA_VERSION = "v7.4.0"
FINGERPRINT_COLUMNS = ("open", "high", "low", "close", "volume")


def data_fingerprint(bars: Any) -> Dict[str, Any]:
    """Content fingerprint of one OHLCV window (V7.4.0 data provenance).

    The hash covers the date plus every OHLCV number at a fixed precision, so
    the same CSV window always hashes identically and a single revised bar
    changes it.  It is a content hash, not a checksum of the file: re-downloading
    the same numbers keeps it stable, re-adjusting them does not.
    """
    if bars is None or len(bars) == 0:
        return {"status": "insufficient", "content_hash": None, "rows": 0,
                "first_bar": None, "last_bar": None,
                "spec": "sha256(date|open|high|low|close|volume)", "schema_version": AUDIT_SCHEMA_VERSION}
    cols = {}
    for name in FINGERPRINT_COLUMNS:
        try:
            cols[name] = [float(x) for x in bars[name]]
        except (TypeError, ValueError, KeyError):
            return {"status": "insufficient", "content_hash": None, "rows": int(len(bars)),
                    "first_bar": None, "last_bar": None,
                    "spec": "sha256(date|open|high|low|close|volume)",
                    "note": "bars 缺少 %s 列，无法生成数据指纹" % name,
                    "schema_version": AUDIT_SCHEMA_VERSION}
    try:
        days = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in bars["date"]]
    except Exception:
        return {"status": "insufficient", "content_hash": None, "rows": int(len(bars)),
                "first_bar": None, "last_bar": None,
                "spec": "sha256(date|open|high|low|close|volume)",
                "note": "bars 的 date 列无法解析，无法生成数据指纹",
                "schema_version": AUDIT_SCHEMA_VERSION}
    digest = hashlib.sha256()
    for i, day in enumerate(days):
        digest.update(("%s|%.6f|%.6f|%.6f|%.6f|%.0f\n" % (
            day, cols["open"][i], cols["high"][i], cols["low"][i],
            cols["close"][i], cols["volume"][i])).encode("utf-8"))
    quality = {"duplicate_dates": 0, "zero_volume_rows": 0,
               "nonpositive_rows": 0, "extreme_move_rows": 0,
               "worst_move_pct": None, "clean": True}
    try:
        quality["duplicate_dates"] = int(len(days) - len(set(days)))
        quality["zero_volume_rows"] = int(sum(1 for v in cols["volume"] if v <= 0))
        quality["nonpositive_rows"] = int(sum(1 for v in cols["close"] if v <= 0))
        prev = None
        worst = None
        jumps = 0
        for close in cols["close"]:
            if prev is not None and prev > 0 and close > 0:
                move = close / prev - 1.0
                if worst is None or abs(move) > abs(worst):
                    worst = move
                if abs(move) >= 0.5:
                    jumps += 1
            prev = close
        quality["extreme_move_rows"] = int(jumps)
        quality["worst_move_pct"] = None if worst is None else round(worst * 100.0, 2)
        quality["clean"] = bool(quality["duplicate_dates"] == 0
                                and quality["nonpositive_rows"] == 0
                                and quality["extreme_move_rows"] == 0)
    except (TypeError, ValueError, ZeroDivisionError):
        quality["clean"] = False
    return {
        "status": "ok",
        "content_hash": "sha256:" + digest.hexdigest(),
        "rows": int(len(days)),
        "first_bar": days[0],
        "last_bar": days[-1],
        "spec": "sha256(date=YYYY-MM-DD|open=%.6f|high=%.6f|low=%.6f|close=%.6f|volume=%.0f per bar)",
        "quality": quality,
        "schema_version": AUDIT_SCHEMA_VERSION,
    }


def _drawdown_duration_days(eq: Any, dates: Any) -> Optional[int]:
    """Longest calendar interval from a peak to recovery (or sample end).

    An interval only exists after equity has actually fallen below the peak.
    """
    try:
        values = [float(x) for x in eq]
    except (TypeError, ValueError):
        return None
    if len(values) < 2 or not all(math.isfinite(x) for x in values):
        return None
    peak = values[0]
    peak_at = 0
    underwater = False
    worst = 0

    def duration(end: int) -> int:
        try:
            return int((pd.Timestamp(dates[end]) - pd.Timestamp(dates[peak_at])).days)
        except (TypeError, ValueError, IndexError, OverflowError):
            return end - peak_at

    for i, value in enumerate(values[1:], 1):
        if value >= peak:
            if underwater:
                worst = max(worst, duration(i))
            peak, peak_at = value, i
            underwater = False
        else:
            underwater = True
    if underwater:
        worst = max(worst, duration(len(values) - 1))
    return worst


def _execution_assumptions(constraints: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze the execution rules that produced this result (V7.4.0)."""
    cost_mode = constraints.get("cost_mode") or (
        "fee_model" if isinstance(constraints.get("fee_model"), dict) else "cost_bps")
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "engine": "dsh-quant BacktestEngine",
        "fill_rule": "signal_on_close -> fill_on_next_open",
        "t_plus_1": bool(constraints.get("t_plus_1")),
        "limit_filter": bool(constraints.get("limit_filter")),
        "limit_pct": constraints.get("limit_pct"),
        "lot": constraints.get("lot"),
        "cost_mode": cost_mode,
        "cost_bps_per_side": constraints.get("cost_bps_per_side"),
        "fee_model": constraints.get("fee_model"),
        "initial_cash": constraints.get("initial_cash"),
        "position_pct": constraints.get("position_pct"),
        "trailing_stop_pct": constraints.get("trailing_stop_pct"),
        "trailing_take_profit_pct": constraints.get("trailing_take_profit_pct"),
        "exit_mode": constraints.get("exit_mode"),
        "slippage_model": ("none; fees on reference open notional" if cost_mode == "fee_model"
                           else "cost_bps charged on the reference open price"),
        "price_source": "daily open reference; fill_price is the effective cash price",
        "price_limit_rule": OPENING_LIMIT_RULE if constraints.get("limit_filter") else "disabled",
        "volume_rule": (OPEN_VOLUME_STRICT_RULE if constraints.get("volume_policy") == "strict_open"
                        else DAILY_VOLUME_RULE),
        "volume_source": ("caller-supplied opening_volume in shares; not inferred from daily volume"
                          if constraints.get("volume_policy") == "strict_open" else
                          "opening capacity unknown; final daily shares are post-run diagnostics only"),
        "order_policy": ("reject the full attempt if opening evidence is missing or exceeded"
                         if constraints.get("volume_policy") == "strict_open" else
                         "opening proxy assumes capacity; daily diagnostics never alter fills or cash"),
        "rejection_reason": "reason_code is canonical; legacy reason may retain the one_word_limit_* bucket",
        "fee_schedule": "fixed across sample; not date-aware" if cost_mode == "fee_model" else None,
        "equity_basis": "cash + shares at daily close; no explicit corporate-action cash/shares",
        "annualization": "252 trading intervals per year",
        "limitations": [
            "No opening auction depth or queue data; results are daily opening price proxies.",
            "Limit proxy uses the configured percentage, not dated board/ST/IPO/ex-rights rules; "
            "adjusted prices are not exchange order prices.",
        ],
    }


def _order_ledger_stats(fills: Any, rejected: Any) -> Dict[str, Any]:
    fills = list(fills or [])
    rejected = list(rejected or [])
    by_reason: Dict[str, int] = {}
    for item in fills:
        key = str(item.get("reason") or "unknown")
        by_reason[key] = by_reason.get(key, 0) + 1
    blocks: Dict[str, int] = {}
    for item in rejected:
        key = str(item.get("reason") or "unknown")
        blocks[key] = blocks.get(key, 0) + 1
    return {
        "submitted": len(fills) + len(rejected),
        "filled": len(fills),
        "rejected": len(rejected),
        "buy_fills": sum(1 for x in fills if x.get("side") == "buy"),
        "sell_fills": sum(1 for x in fills if x.get("side") == "sell"),
        "reject_reasons": blocks,
        "fill_reasons": by_reason,
        "schema_version": AUDIT_SCHEMA_VERSION,
    }


execution_assumptions = _execution_assumptions


def _sh_secid(symbol: str) -> str:
    raw = symbol.strip().upper()
    for suffix in (".SH", ".SZ", ".BJ"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    raw = raw.split(".")[0]
    if not raw.isdigit():
        raise ValueError("symbol must be a numeric A-share/ETF code, got %r" % symbol)
    # Shenzhen-listed ETFs/LOFs: 15xxxx and 16xxxx belong to market 0,
    # not Shanghai.  Getting this wrong silently returns the wrong security.
    if raw.startswith(("15", "16")):
        return "0." + raw
    if raw.startswith(("5", "6", "9")) or raw.startswith(("11", "13", "18")):
        return "1." + raw
    return "0." + raw


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _round(x: Any, nd: int = 6) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


# --------------------------------------------------------------------------
# data layer: eastmoney + PIT cache
# --------------------------------------------------------------------------

def _cache_paths(symbol: str, adjust: str):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = symbol.strip()
    return (CACHE_DIR / ("%s_d1_%s.csv" % (key, adjust)),
            CACHE_DIR / ("%s_d1_%s_meta.json" % (key, adjust)))


def _read_cache(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame(columns=["date", "open", "high", "low", "close",
                                     "volume", "amount", "pct_chg"])
    df = pd.read_csv(csv_path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def _read_meta(meta_path: Path) -> Dict[str, Any]:
    """Read a cache meta dict; a missing/corrupt file yields {} (undeclared)."""
    if not meta_path.exists():
        return {}
    try:
        out = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return out if isinstance(out, dict) else {}


def _write_cache(csv_path: Path, meta_path: Path, df: pd.DataFrame, extra: Dict) -> None:
    df.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
    meta = {
        "rows": int(len(df)),
        "first": df["date"].min().strftime("%Y-%m-%d") if len(df) else None,
        "last": df["date"].max().strftime("%Y-%m-%d") if len(df) else None,
        "sha1": hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest(),
        "updated_at": _now_iso(),
    }
    meta.update(extra or {})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _fetch_eastmoney(symbol: str, start: str, end: str, adjust: str, timeout: int = 25):
    fqt = {"none": 0, "qfq": 1, "hfq": 2}[adjust]
    params = urllib.parse.urlencode({
        "secid": _sh_secid(symbol),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": str(fqt),
        "beg": pd.Timestamp(start).strftime("%Y%m%d"),
        "end": pd.Timestamp(end).strftime("%Y%m%d"),
        "lmt": "1000000",
    })
    req = urllib.request.Request(
        EM_KLINE + "?" + params,
        headers={"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("rc") != 0 or not payload.get("data"):
        raise RuntimeError("eastmoney returned no payload (rc=%r)" % (payload.get("rc"),))
    klines = payload["data"].get("klines") or []
    if not klines:
        raise RuntimeError("eastmoney returned an empty kline list for %s" % symbol)
    rows: List[Dict[str, Any]] = []
    for line in klines:
        p = line.split(",")
        if len(p) < 6:
            continue
        def _f(idx: int):
            try:
                return float(p[idx])
            except (IndexError, ValueError):
                return float("nan")
        rows.append({
            "date": p[0], "open": _f(1), "close": _f(2), "high": _f(3), "low": _f(4),
            "volume": _f(5), "amount": _f(6), "pct_chg": _f(8),
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    # Eastmoney f5 is in lots (手); the cache contract is shares.  Convert at the
    # boundary and declare it in meta so no reader has to guess.
    if "volume" in df.columns:
        df["volume"] = (pd.to_numeric(df["volume"], errors="coerce") * 100.0).round(0)
    return df, payload["data"].get("name")


def pit_slice(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """The single Point-in-Time gate: never return a bar dated after as_of."""
    if df is None or len(df) == 0:
        return df
    return df[df["date"] <= as_of].reset_index(drop=True)


def _frame_sha(df: pd.DataFrame) -> str:
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()[:10]


def _make_ref(symbol: str, adjust: str, start: str, end: str, sha: str) -> str:
    return "%s/%s/%s/%s/%s" % (symbol, adjust, start, end, sha)


def _parse_ref(ref: str):
    parts = str(ref).strip().split("/")
    if len(parts) != 5:
        raise ValueError("data_ref must look like SYMBOL/ADJUST/START/END/SHA, got %r" % ref)
    return parts[0], parts[1], parts[2], parts[3], parts[4]


def quant_data_fetch(symbol: str, start: str, end: str, as_of: Optional[str] = None,
                     adjust: str = "none", refresh: bool = False) -> Dict[str, Any]:
    if adjust not in ("none", "qfq", "hfq"):
        raise ValueError("adjust must be one of none/qfq/hfq")
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must be <= end")

    csv_path, meta_path = _cache_paths(symbol, adjust)
    cached = _read_cache(csv_path)

    need_fetch = bool(refresh) or len(cached) == 0
    if not need_fetch:
        lo, hi = cached["date"].min(), cached["date"].max()
        if lo > start_ts or hi < end_ts:
            need_fetch = True
    if not need_fetch:
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if str(meta.get("updated_at", ""))[:10] != _now_iso()[:10]:
            need_fetch = True

    fetch_info: Dict[str, Any] = {"fetched": False, "source": "cache"}
    if need_fetch:
        new_df, name = _fetch_eastmoney(symbol, start, end, adjust)
        if len(new_df) == 0:
            raise RuntimeError("eastmoney returned zero usable rows for %s" % symbol)
        merged = (pd.concat([cached, new_df], ignore_index=True)
                  if len(cached) else new_df)
        merged = merged.drop_duplicates("date").sort_values("date").reset_index(drop=True)
        _write_cache(csv_path, meta_path, merged, {
            "symbol": symbol, "adjust": adjust, "name": name,
            "volume_unit": "shares", "volume_unit_factor": 1.0,
            "amount_unit": "CNY",
        })
        cached = merged
        fetch_info = {"fetched": True, "source": "eastmoney.push2his",
                      "name": name, "rows_fetched": int(len(new_df))}

    window = cached[(cached["date"] >= start_ts) & (cached["date"] <= end_ts)]
    window = window.reset_index(drop=True)
    if len(window) == 0:
        raise RuntimeError("no cached rows inside %s..%s" % (start_ts.date(), end_ts.date()))

    today = pd.Timestamp.today().normalize()
    as_of_ts = pd.Timestamp(as_of).normalize() if as_of else min(end_ts, today)
    raw_view = pit_slice(window, as_of_ts)
    if len(raw_view) == 0:
        raise RuntimeError("as_of=%s leaves no bar: refuse to run on empty data" % as_of_ts.date())
    raw_sha = _frame_sha(raw_view)
    vol_info: Dict[str, Any] = {"applied": False, "fixed_rows": 0,
                                "policy": "volume_units_unavailable"}
    view = raw_view
    if volume_units is not None:
        history = cached[cached["date"] <= as_of_ts]
        history, vol_info = volume_units.to_declared_shares(
            history, _read_meta(meta_path), strict=False)
        view = history[
            (history["date"] >= start_ts) & (history["date"] <= end_ts)
        ].reset_index(drop=True)
        if len(view) != len(raw_view):
            raise RuntimeError("volume conversion changed the PIT row count; refusing to proceed")
    lookahead = int((view["date"] > as_of_ts).sum())
    gaps = view["date"].diff().dt.days.dropna()
    sha = raw_sha  # ref hashes raw bytes; the repaired view is display/runtime only
    # The ref end must never point past the decision date, otherwise a later
    # backtest would legitimately read bars the decision could not have seen.
    ref_end_ts = min(as_of_ts, end_ts)
    ref = _make_ref(symbol, adjust, start_ts.strftime("%Y-%m-%d"),
                    ref_end_ts.strftime("%Y-%m-%d"), sha)

    head = view.head(3).copy()
    tail = view.tail(3).copy()
    for frame in (head, tail):
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")

    return {
        "ok": True,
        "data_ref": ref,
        "symbol": symbol,
        "adjust": adjust,
        "adjust_note": ("none = raw (unadjusted) close, never revised retroactively; "
                        "qfq/hfq carry a revision risk that breaks PIT reproducibility"),
        "csv_path": str(csv_path),
        "rows": int(len(view)),
        "head": head.to_dict("records"),
        "tail": tail.to_dict("records"),
        "audit": {
            "as_of": as_of_ts.strftime("%Y-%m-%d"),
            "requested_window": [start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")],
            "rows_returned": int(len(view)),
            "rows_in_cache_window": int(len(window)),
            "first_bar": view["date"].min().strftime("%Y-%m-%d"),
            "last_bar": view["date"].max().strftime("%Y-%m-%d"),
            "lookahead_rows": lookahead,
            "pit_ok": bool(lookahead == 0 and view["date"].max() <= as_of_ts),
            "window_coverage": _round(len(view) / max(len(window), 1), 4),
            "max_calendar_gap_days": int(gaps.max()) if len(gaps) else 0,
            "zero_volume_days": int((view["volume"].fillna(0) <= 0).sum()),
            "frame_sha1_10": sha,
            "volume_normalization": vol_info,
            "cache_rows": int(len(cached)),
            "cache_first": cached["date"].min().strftime("%Y-%m-%d"),
            "cache_last": cached["date"].max().strftime("%Y-%m-%d"),
        },
        "fetch": fetch_info,
        "fetched_at": _now_iso(),
    }


# --------------------------------------------------------------------------
# backtest engine
# --------------------------------------------------------------------------

def daily_session_index(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """Require one row per session; never reorder bars away from their signals."""
    sessions = pd.DatetimeIndex(pd.to_datetime(bars["date"])).normalize()
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("daily bars require unique, strictly increasing session dates")
    return sessions


def opening_limit_gate(open_price: float, prev_close: float, limit_pct: float) -> Optional[str]:
    """Conservative same-side block at the configured limit; no auction inference.

    Uses only previous close and today's open, never today's high/low/close.
    Rounded to the standard RMB 0.01 tick; the percentage itself is a proxy,
    not a board-, special-treatment-, IPO- or corporate-action-aware schedule.
    """
    if not (math.isfinite(open_price) and open_price > 0.0
            and math.isfinite(prev_close) and prev_close > 0.0
            and math.isfinite(limit_pct) and 0.0 < limit_pct < 1.0):
        return None
    # Avoid Decimal work for normal opens well away from a limit boundary.
    upper = prev_close * (1.0 + limit_pct)
    lower = prev_close * (1.0 - limit_pct)
    if lower + 0.005 < open_price < upper - 0.005:
        return None
    tick = Decimal("0.01")
    price, pct = Decimal(str(prev_close)), Decimal(str(limit_pct))
    up = float((price * (1 + pct)).quantize(tick, rounding=ROUND_HALF_UP))
    down = float((price * (1 - pct)).quantize(tick, rounding=ROUND_HALF_UP))
    if open_price >= up - 1e-9:
        return "limit_up_locked"
    if open_price <= down + 1e-9:
        return "limit_down_locked"
    return None


class OpeningVolumeEvidence:
    """One instrument's open-only cap and independent post-run diagnostics."""

    def __init__(self, bars: pd.DataFrame, policy: str):
        if policy not in ("opening_proxy", "strict_open"):
            raise ValueError("volume_policy must be opening_proxy or strict_open")
        self.bars = bars
        self.policy = policy
        self.opening = (pd.to_numeric(bars["opening_volume"], errors="coerce").to_numpy(dtype=float)
                        if policy == "strict_open" and "opening_volume" in bars else None)
        self.filled: Dict[int, int] = {}

    def accept(self, i: int, qty: int) -> Optional[str]:
        total = self.filled.get(i, 0) + qty
        if self.policy == "strict_open":
            observed = float(self.opening[i]) if self.opening is not None else float("nan")
            if not math.isfinite(observed) or observed < 0:
                return "missing_opening_volume"
            if total > observed:
                return "opening_volume_bound"
        self.filled[i] = total
        return None

    def diagnostics(self, sessions: Any) -> List[Dict[str, Any]]:
        rows = []
        for i, qty in sorted(self.filled.items()):
            volume = _round(self.bars["volume"].iloc[i])
            if volume is None or volume < 0:
                code = "daily_volume_unavailable"
            elif volume == 0:
                code = "daily_volume_zero"
            elif qty > volume:
                code = "daily_volume_bound"
            else:
                continue
            rows.append({"bar_index": i, "date": pd.Timestamp(sessions[i]).strftime("%Y-%m-%d"),
                         "reason_code": code, "filled_qty": qty, "daily_volume": volume})
        return rows


class BacktestEngine:
    """Decide on close i, model the next open, then settle daily close marks."""

    def __init__(self, bars: pd.DataFrame, cost_bps: float = DEFAULT_COST_BPS,
                 t_plus_1: bool = True, limit_filter: bool = True,
                 initial_cash: float = 1_000_000.0, position_pct: float = 1.0,
                 limit_pct: float = DEFAULT_LIMIT_PCT, lot: int = DEFAULT_LOT,
                 trailing_stop_pct: float = 0.0,
                 trailing_take_profit_pct: float = 0.0,
                 fee_model: Any = None, volume_policy: str = "opening_proxy"):
        if not (isinstance(bars.index, pd.RangeIndex)
                and bars.index.start == 0 and bars.index.stop == len(bars)):
            bars = bars.reset_index(drop=True)
        if len(bars) < 3:
            raise ValueError("need at least 3 bars, got %d" % len(bars))
        for col in ("date", "open", "high", "low", "close", "volume"):
            if col not in bars.columns:
                raise ValueError("bars missing column %r" % col)
        self.bars = bars
        self.o = bars["open"].astype(float).to_numpy()
        self.h = bars["high"].astype(float).to_numpy()
        self.l = bars["low"].astype(float).to_numpy()
        self.c = bars["close"].astype(float).to_numpy()
        self.v = bars["volume"].astype(float).fillna(0.0).to_numpy()
        self.dates = daily_session_index(bars).to_numpy()

        self.cost_bps = float(cost_bps)
        self.t_plus_1 = bool(t_plus_1)
        self.limit_filter = bool(limit_filter)
        self.position_pct = float(position_pct)
        self.limit_pct = float(limit_pct)
        self.lot = int(lot)
        if self.limit_filter and not 0.0 < self.limit_pct < 1.0:
            raise ValueError("limit_pct must be in (0, 1) when limit_filter is enabled")
        self.initial_cash = float(initial_cash)
        self.trailing_stop_pct = float(trailing_stop_pct)
        self.trailing_take_profit_pct = float(trailing_take_profit_pct)
        if not 0.0 <= self.trailing_stop_pct < 1.0:
            raise ValueError("trailing_stop_pct must be in [0, 1)")
        if not 0.0 <= self.trailing_take_profit_pct < 10.0:
            raise ValueError("trailing_take_profit_pct must be >= 0")
        # None keeps the historical synthetic cost_bps settlement convention.
        self.fee_model = None
        if fee_model is not None:
            if fee_lib is None:
                raise RuntimeError("fee_model requested but workbench.core.fees "
                                   "is unavailable")
            self.fee_model = fee_lib.resolve_fee_model(fee_model)

        self.cash = float(initial_cash)
        self.lots: List[Dict[str, Any]] = []
        self.fills: List[Dict[str, Any]] = []
        self.rejected: List[Dict[str, Any]] = []
        self._volume_evidence = OpeningVolumeEvidence(bars, volume_policy)
        self._order_seq = 0
        self._current_order_id: Optional[str] = None
        self._current_signal_bar: Optional[int] = None
        self.equity: List[float] = []
        self.held: List[bool] = []
        self.trailing_entry_price: Optional[float] = None
        self.trailing_entry_date: Optional[str] = None
        self.trailing_peak: Optional[float] = None
        self.trailing_active = False
        self.trailing_trigger_count = 0
        self.trailing_events: List[Dict[str, Any]] = []

        # V6.11 managed exit state. All of it is inert unless the strategy spec
        # explicitly selects exit_mode="managed", so the classic path keeps the
        # exact same fills/metrics as before.
        self.exit_mode = "classic"
        self.managed_ma: Optional[np.ndarray] = None
        self.managed_atr: Optional[np.ndarray] = None
        self.managed_mid: Optional[np.ndarray] = None
        self.managed_rsi: Optional[np.ndarray] = None
        self.managed_atr_mult = 2.0
        self.managed_time_stop_days = 20
        self.managed_time_stop_atr = 1.0
        self.managed_partial_fraction = 0.5
        self.managed_partial_done = False
        self.managed_entry_bar: Optional[int] = None
        self.managed_entry_price: Optional[float] = None
        self.managed_entry_qty = 0
        self.managed_peak_high: Optional[float] = None
        self.managed_cycle_pnl = 0.0
        self.managed_cycle_sell_qty = 0
        self.managed_cycle_sell_amount = 0.0
        self.managed_events: List[Dict[str, Any]] = []
        self.managed_trades: List[Dict[str, Any]] = []
        self.managed_fill_reason: Optional[str] = None
        self.managed_trigger_counts: Dict[str, int] = {}

    # -- state ------------------------------------------------------------
    def total_shares(self) -> int:
        return int(sum(x["qty"] for x in self.lots))

    def available_shares(self, bar_index: int) -> int:
        if not self.t_plus_1:
            return self.total_shares()
        return int(sum(x["qty"] for x in self.lots if x["bar_index"] < bar_index))

    def equity_at(self, bar_index: int) -> float:
        return self.cash + self.total_shares() * float(self.c[bar_index])

    def _update_trailing(self, i: int) -> bool:
        """Track the post-entry high and return True if the close breaches the stop.

        The trigger is confirmed on the close and executed on the next open by the
        caller, so T+1 and the normal fill path still apply. When a take-profit
        threshold is configured the trailing stop stays dormant until the peak
        has advanced at least that far above the entry price.
        """
        if self.trailing_stop_pct <= 0.0 or self.total_shares() <= 0:
            return False
        if self.trailing_entry_price is None:
            self.trailing_entry_price = float(self.lots[0]["price"])
            self.trailing_entry_date = self._date_str(self.lots[0]["bar_index"])
            self.trailing_peak = self.trailing_entry_price
            self.trailing_active = self.trailing_take_profit_pct <= 0.0
        if self.trailing_peak is None:
            self.trailing_peak = self.trailing_entry_price
        self.trailing_peak = max(self.trailing_peak, float(self.h[i]))
        if not self.trailing_active:
            if (self.trailing_take_profit_pct > 0.0
                    and self.trailing_peak
                    >= self.trailing_entry_price * (1.0 + self.trailing_take_profit_pct)):
                self.trailing_active = True
        if not self.trailing_active:
            return False
        stop_level = self.trailing_peak * (1.0 - self.trailing_stop_pct)
        return float(self.c[i]) <= stop_level

    def _record_trailing_exit(self) -> None:
        if not self.fills or self.trailing_entry_price is None:
            return
        fill = self.fills[-1]
        entry = float(self.trailing_entry_price)
        peak = float(self.trailing_peak or entry)
        exit_price = float(fill["fill_price"])
        self.trailing_events.append({
            "entry_date": self.trailing_entry_date,
            "exit_date": fill["date"],
            "entry_price": _round(entry),
            "peak_price": _round(peak),
            "exit_price": fill["fill_price"],
            "qty": int(fill["qty"]),
            "return": _round(exit_price / entry - 1.0) if entry > 0 else None,
            "reason": "trailing_stop",
            "take_profit_activated": self.trailing_take_profit_pct > 0.0,
        })

    def _reset_trailing(self) -> None:
        self.trailing_entry_price = None
        self.trailing_entry_date = None
        self.trailing_peak = None
        self.trailing_active = False

    def _date_str(self, i: int) -> str:
        return pd.Timestamp(self.dates[i]).strftime("%Y-%m-%d")

    def _reject(self, i: int, side: str, reason: str) -> None:
        if len(self.rejected) < 500:
            self.rejected.append({"bar_index": i, "date": self._date_str(i),
                                  "side": side, "reason": LEGACY_LIMIT_REASON.get(reason, reason),
                                  "reason_code": reason,
                                  "order_id": getattr(self, "_current_order_id", None),
                                  "status": "rejected",
                                  "signal_bar_index": getattr(self, "_current_signal_bar", None),
                                  "fill_bar_index": int(i)})

    # -- order identity (V7.4.0 ledger) ------------------------------------
    def _next_order(self, i: int, reason: str,
                    signal_bar_index: Optional[int] = None) -> int:
        self._order_seq += 1
        self._current_order_id = "O%06d" % self._order_seq
        self._current_signal_bar = (int(i) - 1 if signal_bar_index is None
                                    else int(signal_bar_index))
        return self._current_signal_bar

    def _accept_opening_volume(self, i: int, qty: int, side: str) -> bool:
        reason = self._volume_evidence.accept(i, qty)
        if reason is None:
            return True
        self._reject(i, side, reason)
        return False

    def _order_meta(self, i: int) -> Dict[str, Any]:
        return {"order_id": getattr(self, "_current_order_id", None),
                "cash_after": _round(self.cash),
                "status": "filled",
                "signal_bar_index": getattr(self, "_current_signal_bar", None),
                "fill_bar_index": int(i)}

    def limit_gate(self, i: int) -> Optional[str]:
        if not self.limit_filter or i <= 0:
            return None
        return opening_limit_gate(float(self.o[i]), float(self.c[i - 1]), self.limit_pct)

    # -- fills ------------------------------------------------------------
    def buy(self, i: int, qty: Optional[int] = None, *,
            reason: str = "signal_entry",
            signal_bar_index: Optional[int] = None) -> bool:
        self._next_order(i, reason, signal_bar_index)
        gross_price = float(self.o[i])
        if not math.isfinite(gross_price) or gross_price <= 0:
            self._reject(i, "buy", "invalid_open_price")
            return False
        if self.limit_gate(i) == "limit_up_locked":
            self._reject(i, "buy", "opening_limit_up")
            return False
        if self.fee_model is None:
            fill = gross_price * (1.0 + self.cost_bps / 1e4)
            if not math.isfinite(fill) or fill <= 0:
                self._reject(i, "buy", "invalid_cash_price")
                return False
            if qty is None:
                budget = self.cash * self.position_pct
                qty = int(math.floor(budget / (fill * self.lot))) * self.lot
            qty = (int(qty) // self.lot) * self.lot
            if qty < self.lot or fill * qty > self.cash + 1e-6:
                self._reject(i, "buy", "insufficient_cash")
                return False
            if not self._accept_opening_volume(i, qty, "buy"):
                return False
            self.cash -= qty * fill
            self.lots.append({"qty": qty, "bar_index": i, "price": fill})
            self.trailing_entry_price = fill
            self.trailing_entry_date = self._date_str(i)
            self.trailing_peak = fill
            self.trailing_active = self.trailing_take_profit_pct <= 0.0
            self.fills.append({"bar_index": i, "date": self._date_str(i), "side": "buy",
                               "qty": qty, "ref_price": _round(gross_price),
                               "execution_price": gross_price,
                               "fill_price": _round(fill),
                               "cost_bps": self.cost_bps,
                               "cost_amount": _round(qty * float(self.o[i]) * self.cost_bps / 1e4),
                               "realized_pnl": None,
                               "reason": reason,
                               **self._order_meta(i)})
            self._managed_on_buy(i, qty, fill)
            return True

        # Fee-model path: gross is the raw open, cash pays gross + real fees, and
        # the recorded fill price is the net (all-in) per-share price.
        budget = self.cash * self.position_pct
        model = self.fee_model
        if qty is None:
            if budget <= 0.0 or gross_price <= 0.0:
                self._reject(i, "buy", "insufficient_cash")
                return False
            unit = gross_price * (1.0 + model.commission_rate + model.transfer_fee)
            qty = int(math.floor(budget / (unit * self.lot))) * self.lot
            while qty >= self.lot:
                gross = gross_price * qty
                if gross + fee_lib.trade_fee(gross, "buy", model) <= budget + 1e-9:
                    break
                qty -= self.lot
        qty = int(math.floor(int(qty) / self.lot)) * self.lot
        if qty < self.lot:
            self._reject(i, "buy", "insufficient_cash")
            return False
        gross = gross_price * qty
        breakdown = fee_lib.fee_breakdown(gross, "buy", model)
        total_fee = breakdown["total"]
        if gross + total_fee > budget + 1e-9 or gross + total_fee > self.cash + 1e-9:
            self._reject(i, "buy", "insufficient_cash")
            return False
        if not self._accept_opening_volume(i, qty, "buy"):
            return False
        net_price = (gross + total_fee) / qty
        self.cash -= gross + total_fee
        self.lots.append({"qty": qty, "bar_index": i, "price": net_price})
        self.trailing_entry_price = net_price
        self.trailing_entry_date = self._date_str(i)
        self.trailing_peak = net_price
        self.trailing_active = self.trailing_take_profit_pct <= 0.0
        self.fills.append({"bar_index": i, "date": self._date_str(i), "side": "buy",
                           "qty": qty, "ref_price": _round(gross_price),
                           "execution_price": gross_price,
                           "fill_price": _round(net_price),
                           "cost_bps": 0.0,
                           "cost_amount": _round(total_fee),
                           "realized_pnl": None,
                           "reason": reason,
                           "fee_model_label": fee_lib.fee_model_label(model),
                           "fee_breakdown": breakdown,
                           **self._order_meta(i)})
        self._managed_on_buy(i, qty, net_price)
        return True

    def sell(self, i: int, qty: Optional[int] = None, *,
             reason: str = "signal_exit",
             signal_bar_index: Optional[int] = None) -> bool:
        self._next_order(i, reason, signal_bar_index)
        gross_price = float(self.o[i])
        if not math.isfinite(gross_price) or gross_price <= 0:
            self._reject(i, "sell", "invalid_open_price")
            return False
        if self.limit_gate(i) == "limit_down_locked":
            self._reject(i, "sell", "opening_limit_down")
            return False
        avail = self.available_shares(i)
        if avail <= 0:
            reason = "t_plus_1_no_available_shares" if self.total_shares() > 0 else "no_position"
            self._reject(i, "sell", reason)
            return False
        want = avail if qty is None else min(int(qty), avail)
        want = int(math.floor(want / self.lot)) * self.lot
        if want < self.lot:
            self._reject(i, "sell", "below_lot_size")
            return False

        if self.fee_model is None:
            fill = gross_price * (1.0 - self.cost_bps / 1e4)
            cost_amount = want * gross_price * self.cost_bps / 1e4
            breakdown = None
        else:
            gross = gross_price * want
            breakdown = fee_lib.fee_breakdown(gross, "sell", self.fee_model)
            cost_amount = breakdown["total"]
            fill = (gross - cost_amount) / want
        if not self._accept_opening_volume(i, want, "sell"):
            return False
        remaining = want
        cost_basis = 0.0
        keep: List[Dict[str, Any]] = []
        for lot in self.lots:
            if remaining <= 0:
                keep.append(lot)
                continue
            if self.t_plus_1 and lot["bar_index"] >= i:
                keep.append(lot)
                continue
            take = min(lot["qty"], remaining)
            lot["qty"] -= take
            remaining -= take
            cost_basis += take * lot["price"]
            if lot["qty"] > 0:
                keep.append(lot)
        self.lots = keep

        self.cash += want * fill
        trade = {"bar_index": i, "date": self._date_str(i), "side": "sell",
                 "qty": want, "ref_price": _round(gross_price),
                 "execution_price": gross_price,
                 "fill_price": _round(fill),
                 "cost_bps": self.cost_bps if breakdown is None else 0.0,
                 "cost_amount": _round(cost_amount),
                 "realized_pnl": _round(want * fill - cost_basis),
                 "reason": reason,
                 **self._order_meta(i)}
        if breakdown is not None:
            trade["fee_model_label"] = fee_lib.fee_model_label(self.fee_model)
            trade["fee_breakdown"] = breakdown
        self.fills.append(trade)
        self._managed_on_sell(trade)
        return True

    # -- V6.11 managed exit ------------------------------------------------
    def _prepare_managed(self, strategy_spec: Dict[str, Any]) -> None:
        kind = str((strategy_spec or {}).get("type", "buy_and_hold")).lower()
        self.managed_atr_mult = float(strategy_spec.get("atr_stop_mult", 2.0))
        self.managed_time_stop_days = int(strategy_spec.get("time_stop_days", 20))
        self.managed_time_stop_atr = float(strategy_spec.get("time_stop_atr", 1.0))
        self.managed_partial_fraction = float(strategy_spec.get("partial_fraction", 0.5))
        if not 0.0 < self.managed_partial_fraction < 1.0:
            raise ValueError("partial_fraction must be in (0, 1)")
        self.managed_kind = kind
        close = self.bars["close"].astype(float)
        prev = close.shift(1)
        tr = pd.concat([
            (self.bars["high"].astype(float) - self.bars["low"].astype(float)).abs(),
            (self.bars["high"].astype(float) - prev).abs(),
            (self.bars["low"].astype(float) - prev).abs(),
        ], axis=1).max(axis=1)
        atr_window = int(strategy_spec.get("atr_window", 14))
        self.managed_atr = tr.rolling(atr_window, min_periods=atr_window).mean().to_numpy()
        # V6.13.0 momentum exits do not use the band mid or the RSI partial:
        # the exit is a close below the fast MA plus the ATR trailing stop, so
        # the fast MA is stored in managed_mid/ma and RSI stays NaN.
        if kind in ("momentum_breakout", "momentum", "breakout"):
            fast = int(strategy_spec.get("fast_ma", 20))
            self.managed_ma_window = fast
            self.managed_ma = close.rolling(fast, min_periods=fast).mean().to_numpy()
            self.managed_mid = self.managed_ma
            self.managed_rsi = np.full(len(close), np.nan)
            return
        if kind not in ("bollinger_rsi", "boll_rsi", "mean_reversion"):
            return
        window = int(strategy_spec.get("bb_window", 20))
        rsi_n = int(strategy_spec.get("rsi_window", 14))
        self.managed_mid = close.rolling(window, min_periods=window).mean().to_numpy()
        self.managed_rsi = rsi_wilder(close, rsi_n).to_numpy()
        ma_window = int(strategy_spec.get("ma_window", 200))
        self.managed_ma_window = ma_window
        self.managed_ma = close.rolling(ma_window, min_periods=ma_window).mean().to_numpy()

    @staticmethod
    def _managed_value(values: Optional[np.ndarray], i: int) -> Optional[float]:
        if values is None or i < 0 or i >= len(values):
            return None
        value = float(values[i])
        return None if math.isnan(value) else value

    def _managed_on_buy(self, i: int, qty: int, fill: float) -> None:
        if self.exit_mode != "managed" or self.managed_entry_bar is not None:
            return
        self.managed_entry_bar = i
        self.managed_entry_price = float(fill)
        self.managed_entry_qty = int(qty)
        self.managed_peak_high = float(self.h[i])
        self.managed_cycle_pnl = 0.0
        self.managed_cycle_sell_qty = 0
        self.managed_cycle_sell_amount = 0.0
        self.managed_partial_done = False
        self.managed_fill_reason = None

    def _managed_on_sell(self, trade: Dict[str, Any]) -> None:
        if self.exit_mode != "managed" or self.managed_entry_bar is None:
            return
        reason = self.managed_fill_reason or "signal_exit"
        qty = int(trade.get("qty") or 0)
        pnl = float(trade.get("realized_pnl") or 0.0)
        self.managed_cycle_pnl += pnl
        self.managed_cycle_sell_qty += qty
        self.managed_cycle_sell_amount += qty * float(trade.get("fill_price") or 0.0)
        self.managed_trigger_counts[reason] = self.managed_trigger_counts.get(reason, 0) + 1
        self.managed_events.append({
            "date": trade.get("date"),
            "bar_index": int(trade.get("bar_index") or 0),
            "reason": reason,
            "qty": qty,
            "fill_price": trade.get("fill_price"),
            "realized_pnl": trade.get("realized_pnl"),
        })
        if reason == "managed_partial_exit":
            self.managed_partial_done = True
        self.managed_fill_reason = None
        if self.total_shares() != 0:
            return
        entry_price = float(self.managed_entry_price or 0.0)
        entry_qty = int(self.managed_entry_qty or 0)
        avg_exit = (self.managed_cycle_sell_amount / self.managed_cycle_sell_qty
                    if self.managed_cycle_sell_qty else 0.0)
        self.managed_trades.append({
            "entry_date": self._date_str(int(self.managed_entry_bar)),
            "exit_date": trade.get("date"),
            "entry_price": _round(entry_price),
            "avg_exit_price": _round(avg_exit),
            "qty": entry_qty,
            "realized_pnl": _round(self.managed_cycle_pnl),
            "return": (_round(self.managed_cycle_pnl / (entry_price * entry_qty))
                       if entry_price > 0 and entry_qty > 0 else None),
            "holding_days": int(trade.get("bar_index") or 0) - int(self.managed_entry_bar),
        })
        self.managed_entry_bar = None
        self.managed_entry_price = None
        self.managed_entry_qty = 0
        self.managed_peak_high = None
        self.managed_cycle_pnl = 0.0
        self.managed_cycle_sell_qty = 0
        self.managed_cycle_sell_amount = 0.0
        self.managed_partial_done = False

    def _managed_trigger(self, i: int) -> Optional[Any]:
        """Return (qty_or_None, reason) for the next open, or None."""
        if self.managed_entry_bar is None:
            return None
        total = self.total_shares()
        if total <= 0:
            return None
        close = float(self.c[i])
        if self.managed_peak_high is None:
            self.managed_peak_high = float(self.h[i])
        self.managed_peak_high = max(self.managed_peak_high, float(self.h[i]))
        if self.managed_kind in (
                "momentum_breakout", "momentum", "breakout"):
            fast_ma = self._managed_value(self.managed_ma, i)
            if fast_ma is not None and close < fast_ma:
                return (None, "managed_ma20_exit")
            atr = self._managed_value(self.managed_atr, i)
            if (atr is not None and atr > 0.0
                    and (self.managed_peak_high - close) >= self.managed_atr_mult * atr):
                return (None, "managed_atr_trailing")
            return None
        ma = self._managed_value(self.managed_ma, i)
        # "跌破 MA200" only makes sense after the position has actually traded
        # above it. Without this guard a slope-up entry below MA200 would be
        # stopped out on the very next bar, turning the filter into noise.
        if ma is not None and close < ma and self.managed_peak_high >= ma:
            return (None, "managed_ma200_exit")
        atr = self._managed_value(self.managed_atr, i)
        if atr is not None and atr > 0.0 and (self.managed_peak_high - close) >= self.managed_atr_mult * atr:
            return (None, "managed_atr_trailing")
        entry = float(self.managed_entry_price or 0.0)
        holding = i - int(self.managed_entry_bar)
        if (holding > self.managed_time_stop_days and atr is not None
                and (close - entry) <= self.managed_time_stop_atr * atr):
            return (None, "managed_time_stop")
        if not self.managed_partial_done:
            mid = self._managed_value(self.managed_mid, i)
            rsi = self._managed_value(self.managed_rsi, i)
            hit_mid = mid is not None and close >= mid
            hit_rsi = rsi is not None and rsi > 60.0
            if hit_mid or hit_rsi:
                qty = int(math.floor(total * self.managed_partial_fraction / self.lot)) * self.lot
                if qty < self.lot or qty >= total:
                    qty = total
                return (qty, "managed_partial_exit")
        return None

    def _managed_report(self) -> Dict[str, Any]:
        open_position = None
        if self.managed_entry_bar is not None and self.managed_entry_price:
            entry = float(self.managed_entry_price)
            last = float(self.c[-1])
            open_position = {
                "entry_date": self._date_str(int(self.managed_entry_bar)),
                "entry_price": _round(entry),
                "qty": int(self.managed_entry_qty),
                "last_close": _round(last),
                "unrealized_pct": _round(last / entry - 1.0) if entry > 0 else None,
                "partial_done": bool(self.managed_partial_done),
            }
        return {
            "enabled": self.exit_mode == "managed",
            "partial_fraction": self.managed_partial_fraction,
            "atr_stop_mult": self.managed_atr_mult,
            "ma_exit_window": int(getattr(self, "managed_ma_window", 200) or 200),
            "time_stop_days": self.managed_time_stop_days,
            "time_stop_atr": self.managed_time_stop_atr,
            "trigger_counts": dict(self.managed_trigger_counts),
            "events": self.managed_events,
            "closed_trades": self.managed_trades,
            "open_position": open_position,
        }

    # -- run --------------------------------------------------------------
    def run(self, strategy_spec: Dict[str, Any], *,
            signals: Optional[np.ndarray] = None,
            compact: bool = False) -> Dict[str, Any]:
        if signals is None:
            signals = build_signals(self.bars, strategy_spec)
        else:
            signals = np.asarray(signals, dtype=int)
            if len(signals) != len(self.bars):
                raise ValueError("signals length %d != bars length %d"
                                 % (len(signals), len(self.bars)))
        self.exit_mode = str(strategy_spec.get("exit_mode") or "classic").lower()
        if self.exit_mode not in ("classic", "managed"):
            raise ValueError("exit_mode must be 'classic' or 'managed'")
        if self.exit_mode == "managed":
            self._prepare_managed(strategy_spec)

        pending: Optional[str] = None
        pending_reason: Optional[str] = None
        pending_qty: Optional[int] = None
        # V7.4.0: the bar index whose close produced the pending order and the
        # trigger label it came from. Both travel into the fill so the audit can
        # prove signal_close -> fill_next_open without trusting the engine.
        pending_signal: Optional[int] = None
        pending_trigger: str = "signal_entry"
        for i in range(len(self.bars)):
            if pending and i > 0:
                if pending == "sell" and pending_reason:
                    # The fill callback needs the trigger reason that produced
                    # this pending order, not the reason of an older fill.
                    self.managed_fill_reason = pending_reason
                filled = (self.buy(i, reason=pending_trigger,
                                   signal_bar_index=pending_signal)
                          if pending == "buy"
                          else self.sell(i, pending_qty, reason=pending_trigger,
                                         signal_bar_index=pending_signal))
                if not filled and pending == "sell":
                    self.managed_fill_reason = None
                if filled and pending == "sell":
                    if pending_reason == "trailing_stop":
                        self._record_trailing_exit()
                    if self.total_shares() == 0:
                        self._reset_trailing()
            pending = None
            pending_reason = None
            pending_qty = None
            pending_signal = None
            pending_trigger = "signal_entry"

            if self.total_shares() > 0:
                if self.exit_mode == "managed":
                    trigger = self._managed_trigger(i)
                    if trigger is not None:
                        pending_qty, pending_reason = trigger
                        pending = "sell"
                        pending_signal = int(i)
                        pending_trigger = str(pending_reason or "managed_exit")
                        self.managed_fill_reason = pending_reason
                        self.equity.append(self.equity_at(i))
                        self.held.append(True)
                        continue
                elif self._update_trailing(i):
                    pending = "sell"
                    pending_reason = "trailing_stop"
                    pending_signal = int(i)
                    pending_trigger = "trailing_stop"
                    self.trailing_trigger_count += 1
                    self.equity.append(self.equity_at(i))
                    self.held.append(True)
                    continue

            sig = int(signals[i])
            if sig > 0 and self.total_shares() == 0:
                pending = "buy"
                pending_signal = int(i)
                pending_trigger = "signal_entry"
            elif sig < 0 and self.total_shares() > 0 and self.exit_mode != "managed":
                pending = "sell"
                pending_qty = None
                pending_signal = int(i)
                pending_trigger = "signal_exit"
            self.equity.append(self.equity_at(i))
            self.held.append(self.total_shares() > 0)
        return self.report(strategy_spec, compact=compact)

    def report(self, strategy_spec: Dict[str, Any], *, compact: bool = False) -> Dict[str, Any]:
        eq = np.asarray(self.equity, dtype=float)
        n = len(eq) - 1
        total = float(eq[-1] / eq[0] - 1.0) if eq[0] > 0 else float("nan")
        annual = (float((1.0 + total) ** (252.0 / n) - 1.0)
                  if n > 0 and (1.0 + total) > 0 else None)
        rets = np.diff(eq) / eq[:-1]
        sharpe = None
        if len(rets) > 2 and float(np.std(rets, ddof=1)) > 0:
            sharpe = float(np.mean(rets) / np.std(rets, ddof=1) * math.sqrt(252.0))
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max((peak - eq) / peak)) if float(np.max(peak)) > 0 else None
        drawdown = self._drawdown_attribution(eq, max_dd)
        sells = [f for f in self.fills if f["side"] == "sell"]
        sell_wins = [f for f in sells if (f["realized_pnl"] or 0) > 0]
        if self.exit_mode == "managed":
            wins = [t for t in self.managed_trades if (t.get("realized_pnl") or 0) > 0]
            round_trips = len(self.managed_trades)
            win_rate = (len(wins) / round_trips) if round_trips else None
        else:
            wins = sell_wins
            round_trips = len(sells)
            win_rate = (len(wins) / len(sells)) if sells else None
        exposure = sum(1 for h in self.held if h) / max(len(self.held), 1)

        blocks: Dict[str, int] = {}
        for r in self.rejected:
            blocks[r["reason"]] = blocks.get(r["reason"], 0) + 1

        constraints = {
            "execution": "signal_on_close -> fill_on_next_open",
            "t_plus_1": self.t_plus_1,
            "limit_filter": self.limit_filter,
            "limit_pct": self.limit_pct,
            "cost_bps_per_side": self.cost_bps,
            "fill_price_semantics": "execution_price_before_costs_and_all_in_fill_price",
            "volume_policy": self._volume_evidence.policy,
            "lot": self.lot,
            "initial_cash": self.initial_cash,
            "position_pct": self.position_pct,
            "trailing_stop_pct": self.trailing_stop_pct,
            "trailing_take_profit_pct": self.trailing_take_profit_pct,
            "trailing_execution": "close_trigger -> fill_on_next_open",
            "exit_mode": self.exit_mode,
            "entry_trend_filter": bool(strategy_spec.get("use_trend_filter", False)),
            "entry_volume_confirm": bool(strategy_spec.get("use_volume_confirm", False)),
        }
        if self.fee_model is not None:
            constraints["fee_model"] = self.fee_model.as_dict()
            constraints["model_label"] = fee_lib.fee_model_label(self.fee_model)
            constraints["cost_mode"] = "fee_model"

        result = {
            "ok": True,
            "strategy": strategy_spec,
            "period": {"first": self._date_str(0), "last": self._date_str(len(self.bars) - 1),
                       "bars": int(len(self.bars))},
            "constraints": constraints,
            "execution_assumptions": _execution_assumptions(constraints),
            "order_ledger_stats": _order_ledger_stats(self.fills, self.rejected),
            "metrics": {
                "total_return": _round(total),
                "annual_return": _round(annual),
                "sharpe": _round(sharpe),
                "max_drawdown": _round(max_dd),
                "trades": int(len(self.fills)),
                "round_trips": int(round_trips),
                "win_rate": _round(win_rate) if win_rate is not None else None,
                "sell_win_rate": (_round(len(sell_wins) / len(sells)) if sells else None),
                "managed_round_trips": int(len(self.managed_trades)),
                "exposure": _round(exposure),
                "final_equity": _round(eq[-1]),
                "final_cash": _round(self.cash),
                "buy_and_hold_return": _round(float(self.c[-1] / self.c[0] - 1.0)),
                "trailing_stop_exits": int(len(self.trailing_events)),
                "max_drawdown_duration_days": _drawdown_duration_days(eq, self.dates),
            },
            "drawdown_attribution": drawdown,
            "trailing_stop": {
                "enabled": self.trailing_stop_pct > 0.0,
                "stop_pct": self.trailing_stop_pct,
                "take_profit_pct": self.trailing_take_profit_pct,
                "activation": ("immediate" if self.trailing_take_profit_pct <= 0.0
                               else "after_take_profit"),
                "trigger_count": int(self.trailing_trigger_count),
                "filled_exits": int(len(self.trailing_events)),
                "pending_exit": bool(self.trailing_trigger_count > len(self.trailing_events)),
                "events": self.trailing_events,
            },
            "managed_exit": self._managed_report(),
            "rejected_orders": self.rejected[:50],
            "rejected_summary": blocks,
            "volume_diagnostics": self._volume_evidence.diagnostics(self.dates),
            "fills": list(self.fills),
            "fills_total": int(len(self.fills)),
            "equity_curve": [
                {"date": self._date_str(i), "equity": _round(v)}
                for i, v in enumerate(self.equity)
            ],
            "equity_curve_monthly": self._monthly_curve(),
        }
        if compact:
            for key in ("fills", "equity_curve", "equity_curve_monthly",
                        "rejected_orders"):
                result.pop(key, None)
            trailing = result.get("trailing_stop")
            if isinstance(trailing, dict):
                trailing.pop("events", None)
        return result

    def _drawdown_attribution(self, eq: np.ndarray,
                              max_dd: Optional[float]) -> Dict[str, Any]:
        """Locate the worst peak/trough/recovery and the trades behind it.

        Reporting only: this never changes fills, PIT alignment, T+1 or costs.
        A recovery is the first later bar whose equity is back at the peak.
        """
        empty = {
            "max_drawdown": _round(max_dd),
            "peak_date": None,
            "trough_date": None,
            "recovery_date": None,
            "peak_equity": None,
            "trough_equity": None,
            "drawdown_pct": _round(max_dd),
            "top_losers": [],
            "note": "no drawdown above zero",
        }
        if max_dd is None or max_dd <= 0.0 or len(eq) == 0:
            return empty
        peak = np.maximum.accumulate(eq)
        dd = np.divide(peak - eq, peak, out=np.zeros_like(eq), where=peak > 0)
        trough = int(np.argmax(dd))
        if dd[trough] <= 0.0:
            return empty
        before = eq[:trough + 1]
        peak_idx = int(np.argmax(before))
        recovery_idx = None
        for j in range(trough + 1, len(eq)):
            if eq[j] >= eq[peak_idx] - 1e-12:
                recovery_idx = j
                break

        trailing_exits = {
            (str(ev.get("entry_date")), str(ev.get("exit_date")))
            for ev in self.trailing_events
            if ev.get("entry_date") and ev.get("exit_date")
        }
        top_losers: List[Dict[str, Any]] = []
        entry: Optional[Dict[str, Any]] = None
        for fill in self.fills:
            if fill["side"] == "buy":
                entry = fill
                continue
            pnl = fill.get("realized_pnl")
            if pnl is None or float(pnl) >= 0.0:
                entry = None
                continue
            buy_fill = entry
            buy_price = float(buy_fill["fill_price"]) if buy_fill else None
            sell_price = float(fill["fill_price"])
            reason = "signal_exit"
            if buy_fill and (str(buy_fill["date"]), str(fill["date"])) in trailing_exits:
                reason = "trailing_stop"
            top_losers.append({
                "buy_date": buy_fill["date"] if buy_fill else None,
                "sell_date": fill["date"],
                "buy_price": _round(buy_price) if buy_price is not None else None,
                "sell_price": _round(sell_price),
                "qty": int(fill["qty"]),
                "return_pct": _round(sell_price / buy_price - 1.0) if buy_price else None,
                "pnl": _round(float(pnl)),
                "reason": reason,
            })
            entry = None
        top_losers.sort(key=lambda x: float(x.get("pnl") or 0.0))
        return {
            "max_drawdown": _round(max_dd),
            "peak_date": self._date_str(peak_idx),
            "trough_date": self._date_str(trough),
            "recovery_date": self._date_str(recovery_idx) if recovery_idx is not None else None,
            "peak_equity": _round(float(eq[peak_idx])),
            "trough_equity": _round(float(eq[trough])),
            "drawdown_pct": _round(float(dd[trough])),
            "top_losers": top_losers[:3],
            "note": ("recovery not reached inside the sample"
                     if recovery_idx is None else "recovered"),
        }

    def _monthly_curve(self) -> List[Dict[str, Any]]:
        idx = pd.DatetimeIndex(pd.to_datetime(self.dates))
        s = pd.Series(self.equity, index=idx)
        monthly = s.resample("ME").last()
        return [{"month": ts.strftime("%Y-%m"), "equity": _round(v)}
                for ts, v in monthly.items()]


def build_signals(bars: pd.DataFrame, spec: Dict[str, Any]) -> np.ndarray:
    kind = str((spec or {}).get("type", "buy_and_hold")).lower()
    close = bars["close"].astype(float)
    n = len(bars)
    sig = np.zeros(n, dtype=int)
    if kind in ("buy_and_hold", "buyhold", "hold"):
        sig[0] = 1
        return sig
    if kind in ("external", "signal_csv"):
        raw = (spec or {}).get("signals")
        if raw is None:
            raise ValueError("external signal spec requires a 'signals' array")
        arr = np.asarray(raw)
        if arr.ndim != 1 or len(arr) != n:
            raise ValueError(
                "external signals length %s does not match bars %d"
                % (getattr(arr, "shape", None), n)
            )
        arr = np.where(arr > 0, 1, np.where(arr < 0, -1, 0)).astype(int)
        return arr
    if kind in ("bollinger_rsi", "boll_rsi", "mean_reversion"):
        window = int(spec.get("bb_window", 20))
        k = float(spec.get("bb_k", 2.0))
        rsi_n = int(spec.get("rsi_window", 14))
        enter = float(spec.get("rsi_entry", 30.0))
        exit_ = float(spec.get("rsi_exit", 50.0))
        mid = close.rolling(window, min_periods=window).mean()
        sd = close.rolling(window, min_periods=window).std(ddof=0)
        lower = mid - k * sd
        rsi = rsi_wilder(close, rsi_n)

        # V6.11 entry filters. Both default to False so a spec written before
        # V6.11 produces the exact same signal array as before.
        use_trend = bool(spec.get("use_trend_filter", False))
        use_volume = bool(spec.get("use_volume_confirm", False))
        ma_window = int(spec.get("ma_window", 200))
        ma_slope_window = int(spec.get("ma_slope_window", 20))
        ma = close.rolling(ma_window, min_periods=ma_window).mean()
        ma_slope = ma - ma.shift(ma_slope_window)
        volume_window = int(spec.get("volume_window", 20))
        volume_ratio = float(spec.get("volume_ratio", 0.8))
        vol_ma = bars["volume"].astype(float).rolling(
            volume_window, min_periods=volume_window).mean()

        for i in range(n):
            if pd.isna(mid.iloc[i]) or pd.isna(rsi.iloc[i]):
                continue
            if close.iloc[i] < lower.iloc[i] and rsi.iloc[i] < enter:
                allowed = True
                if use_trend:
                    ma_value = ma.iloc[i]
                    slope_value = ma_slope.iloc[i]
                    allowed = (not pd.isna(ma_value) and close.iloc[i] > ma_value)
                    if not allowed and not pd.isna(ma_value) and not pd.isna(slope_value):
                        allowed = bool(slope_value > 0)
                if allowed and use_volume:
                    avg_volume = vol_ma.iloc[i]
                    allowed = (not pd.isna(avg_volume) and avg_volume > 0
                               and float(bars["volume"].iloc[i]) > avg_volume * volume_ratio)
                if allowed:
                    sig[i] = 1
            elif close.iloc[i] >= mid.iloc[i] or rsi.iloc[i] > exit_:
                sig[i] = -1
        return sig
    if kind in ("momentum_breakout", "momentum", "breakout"):
        """V6.13.0 momentum breakout: close above the prior N-day high only
        when trend strength (ADX) confirms and the fast MA is above the slow
        MA; exit on a close below the fast MA.  ATR trailing lives in the
        managed exit mode, not in this signal array."""
        window = int(spec.get("breakout_window", 20))
        adx_n = int(spec.get("adx_window", 14))
        threshold = float(spec.get("adx_threshold", 25.0))
        fast = int(spec.get("fast_ma", 20))
        slow = int(spec.get("slow_ma", 60))
        high = bars["high"].astype(float)
        prior_high = high.rolling(window, min_periods=window).max().shift(1)
        ma_fast = close.rolling(fast, min_periods=fast).mean()
        ma_slow = close.rolling(slow, min_periods=slow).mean()
        adx = adx_wilder(bars, adx_n)
        ph = prior_high.to_numpy(dtype=float)
        mf = ma_fast.to_numpy(dtype=float)
        ms = ma_slow.to_numpy(dtype=float)
        px = close.to_numpy(dtype=float)
        ready = ~(np.isnan(ph) | np.isnan(mf) | np.isnan(ms) | np.isnan(adx))
        buy = ready & (px > ph) & (adx > threshold) & (mf > ms)
        exit_ = ~np.isnan(mf) & (px < mf)
        return np.where(buy, 1, np.where(exit_, -1, 0)).astype(int)
    raise ValueError(
        "unknown strategy type %r "
        "(use buy_and_hold, bollinger_rsi or momentum_breakout)" % kind
    )


def rsi_wilder(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(100.0).where(avg_loss.notna(), np.nan)


def adx_wilder(bars: pd.DataFrame, window: int = 14) -> np.ndarray:
    """Wilder ADX of the bars frame as a float array (NaN where not ready).

    Directional movement uses the textbook +DM/-DM rules; TR, +DM and -DM are
    smoothed with Wilder's alpha = 1/window and DX is Wilder-smoothed again
    into ADX.  Kept next to rsi_wilder so the strategy layer and the engine
    share one definition instead of drifting apart.
    """
    n = int(window)
    if n < 1:
        raise ValueError("adx window must be >= 1")
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    close = bars["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    alpha = 1.0 / float(n)
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    plus = pd.Series(plus_dm, index=bars.index).ewm(
        alpha=alpha, adjust=False, min_periods=n).mean()
    minus = pd.Series(minus_dm, index=bars.index).ewm(
        alpha=alpha, adjust=False, min_periods=n).mean()
    plus_di = 100.0 * plus / atr.replace(0.0, np.nan)
    minus_di = 100.0 * minus / atr.replace(0.0, np.nan)
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    return adx.to_numpy(dtype=float)


def quant_backtest_run(strategy_spec: Dict[str, Any], data_ref: str,
                       cost_bps: float = DEFAULT_COST_BPS, t_plus_1: bool = True,
                       limit_filter: bool = True, initial_cash: float = 1_000_000.0,
                       position_pct: float = 1.0,
                       trailing_stop_pct: float = 0.0,
                       trailing_take_profit_pct: float = 0.0,
                       fee_model: Any = None, limit_pct: float = DEFAULT_LIMIT_PCT) -> Dict[str, Any]:
    symbol, adjust, start, end, sha = _parse_ref(data_ref)
    csv_path, meta_path = _cache_paths(symbol, adjust)
    cached = _read_cache(csv_path)
    if len(cached) == 0:
        raise RuntimeError("no cache for %s/%s; call quant_data_fetch first" % (symbol, adjust))
    window = cached[(cached["date"] >= pd.Timestamp(start)) & (cached["date"] <= pd.Timestamp(end))]
    window = window.reset_index(drop=True)
    if len(window) == 0:
        raise RuntimeError("data_ref window %s..%s is empty in cache" % (start, end))
    got = _frame_sha(window)
    if got != sha:
        raise RuntimeError("data_ref checksum mismatch (ref=%s cache=%s): cache was revised, "
                           "refusing to produce a non-reproducible backtest" % (sha, got))
    vol_info: Dict[str, Any] = {"applied": False, "fixed_rows": 0,
                                "policy": "volume_units_unavailable"}
    if volume_units is not None:
        window, vol_info = volume_units.to_declared_shares(
            window, _read_meta(meta_path), strict=False)
    engine = BacktestEngine(window, cost_bps=cost_bps, t_plus_1=t_plus_1,
                            limit_filter=limit_filter, limit_pct=limit_pct, initial_cash=initial_cash,
                            position_pct=position_pct,
                            trailing_stop_pct=trailing_stop_pct,
                            trailing_take_profit_pct=trailing_take_profit_pct,
                            fee_model=fee_model)
    report = engine.run(strategy_spec)
    report["data_ref"] = data_ref
    report["symbol"] = symbol
    report["adjust"] = adjust
    report["data_audit"] = {
        "rows": int(len(window)),
        "first_bar": window["date"].min().strftime("%Y-%m-%d"),
        "last_bar": window["date"].max().strftime("%Y-%m-%d"),
        "frame_sha1_10": got,
        "cache_revision_match": True,
        "volume_normalization": vol_info,
    }
    if engine.fee_model is not None:
        report["fee_model"] = engine.fee_model.as_dict()
        report["model_label"] = fee_lib.fee_model_label(engine.fee_model)
        report["cost_mode"] = "fee_model"
    report["generated_at"] = _now_iso()
    report["data_provenance"] = data_fingerprint(window)
    if backtest_audit is not None:
        report["audit"] = backtest_audit.audit_run(
            report, bars=window, initial_cash=initial_cash)
    return report


def quant_prepare_ref(data_ref: str) -> Dict[str, Any]:
    """Load and verify a data_ref once for repeated parameter scans.

    The returned bars frame is shared read-only by the caller; nothing about
    checksum, volume normalization or the default backtest path changes.
    """
    symbol, adjust, start, end, sha = _parse_ref(data_ref)
    csv_path, meta_path = _cache_paths(symbol, adjust)
    cached = _read_cache(csv_path)
    if len(cached) == 0:
        raise RuntimeError("no cache for %s/%s; call quant_data_fetch first" % (symbol, adjust))
    window = cached[(cached["date"] >= pd.Timestamp(start)) & (cached["date"] <= pd.Timestamp(end))]
    window = window.reset_index(drop=True)
    if len(window) == 0:
        raise RuntimeError("data_ref window %s..%s is empty in cache" % (start, end))
    got = _frame_sha(window)
    if got != sha:
        raise RuntimeError("data_ref checksum mismatch (ref=%s cache=%s): cache was revised, "
                           "refusing to produce a non-reproducible backtest" % (sha, got))
    vol_info: Dict[str, Any] = {"applied": False, "fixed_rows": 0,
                                "policy": "volume_units_unavailable"}
    if volume_units is not None:
        window, vol_info = volume_units.to_declared_shares(
            window, _read_meta(meta_path), strict=False)
    return {
        "ok": True,
        "symbol": symbol,
        "adjust": adjust,
        "data_ref": data_ref,
        "data_sha": got,
        "bars": window,
        "data_audit": {
            "rows": int(len(window)),
            "first_bar": window["date"].min().strftime("%Y-%m-%d"),
            "last_bar": window["date"].max().strftime("%Y-%m-%d"),
            "frame_sha1_10": got,
            "cache_revision_match": True,
            "volume_normalization": vol_info,
        },
    }


# --------------------------------------------------------------------------
# risk gates
# --------------------------------------------------------------------------

def quant_risk_check(order_intent: Dict[str, Any], account: Dict[str, Any]) -> Dict[str, Any]:
    """Thin wrapper over workbench.core.risk.evaluate_risk (single source)."""
    from workbench.core.risk import evaluate_risk
    return evaluate_risk(
        order_intent,
        account,
        {
            "max_position_pct": RISK_POSITION_CAP,
            "max_trade_loss_pct": RISK_SINGLE_LOSS_CAP,
            "max_total_loss_pct": RISK_TOTAL_LOSS_CAP,
        },
    )


# --------------------------------------------------------------------------
# paper broker
# --------------------------------------------------------------------------

LIVE_MODES = {"live", "real", "prod", "production"}


def quant_execute_sim(order_intent: Dict[str, Any]) -> Dict[str, Any]:
    """Thin wrapper over the unified paper ledger executor. Live modes refuse."""
    from workbench.core.paper import execute_sim
    return execute_sim(order_intent, str(PAPER_DIR / "ledger.jsonl"))


# --------------------------------------------------------------------------
# MCP plumbing
# --------------------------------------------------------------------------

TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "quant_data_fetch",
        "description": ("Fetch A-share/ETF daily bars through a Point-in-Time cache. "
                        "Only bars with date <= as_of are ever returned. Returns a "
                        "data_ref to pass to quant_backtest_run."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "numeric code, e.g. 510300"},
                "start": {"type": "string", "description": "YYYY-MM-DD"},
                "end": {"type": "string", "description": "YYYY-MM-DD"},
                "as_of": {"type": "string",
                          "description": "decision date; nothing after it is visible. Defaults to min(end, today)"},
                "adjust": {"type": "string", "enum": ["none", "qfq", "hfq"],
                           "description": "default none = raw, never retroactively revised"},
                "refresh": {"type": "boolean", "description": "force a refetch"},
            },
            "required": ["symbol", "start", "end"],
            "additionalProperties": False,
        },
    },
    {
        "name": "quant_backtest_run",
        "description": ("Daily proxy: signals decided on close; next-open reference fills with "
                        "T+1, opening-limit checks and costs. Completed-day volume only "
                        "flags quality after execution; it does not model auction liquidity. "
                        "Returns annual return, Sharpe, max drawdown, trade count and win rate."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy_spec": {"type": "object",
                                  "description": "{type: buy_and_hold} or {type: bollinger_rsi, bb_window, bb_k, rsi_window, rsi_entry, rsi_exit}"},
                "data_ref": {"type": "string", "description": "data_ref from quant_data_fetch"},
                "cost_bps": {"type": "number", "description": "per side, default 10"},
                "t_plus_1": {"type": "boolean"},
                "limit_filter": {"type": "boolean"},
                "limit_pct": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1,
                              "description": "configured opening limit proxy; default 0.10, not a point-in-time board rule"},
                "initial_cash": {"type": "number"},
                "position_pct": {"type": "number"},
                "trailing_stop_pct": {"type": "number",
                                      "description": "decimal, e.g. 0.05 = exit next open after close falls 5% from post-entry peak; 0 disables"},
                "trailing_take_profit_pct": {"type": "number",
                                             "description": "decimal, e.g. 0.10 = trailing stop only arms after peak profit reaches 10%; 0 arms immediately"},
                "fee_model": {
                    "type": "object",
                    "description": ("optional fixed A-share fee schedule, not date-aware; when set, "
                                    "cost_bps is ignored and cash uses commission/stamp-duty/transfer-fee"),
                    "properties": {
                        "commission_rate": {"type": "number", "description": "default 0.00025 (万2.5)"},
                        "min_commission": {"type": "number", "description": "default 5 CNY per order"},
                        "stamp_duty": {"type": "number", "description": "default 0.0005, sell only"},
                        "transfer_fee": {"type": "number", "description": "default 0.00001, both sides"},
                    },
                    "additionalProperties": False,
                },
            },
            "required": ["strategy_spec", "data_ref"],
            "additionalProperties": False,
        },
    },
    {
        "name": "quant_risk_check",
        "description": ("Three hard gates: single position <= 20% of equity, ATR(14)*2 stop "
                        "implying <= 1% equity loss, strategy max drawdown * invested share "
                        "<= total loss tolerance (default 10%). Fails closed."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_intent": {"type": "object",
                                 "description": "{symbol, side, qty, price, atr14, stop_atr_mult}"},
                "account": {"type": "object",
                            "description": "{equity, strategy_max_dd, invested_pct, max_total_loss_pct}"},
            },
            "required": ["order_intent", "account"],
            "additionalProperties": False,
        },
    },
    {
        "name": "quant_execute_sim",
        "description": ("Paper broker bookkeeping, dry-run only. mode=live raises and never "
                        "reaches a broker."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_intent": {"type": "object",
                                 "description": "{symbol, side, qty, price, expected_slippage_bps, mode}"},
            },
            "required": ["order_intent"],
            "additionalProperties": False,
        },
    },
]


def _call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "quant_data_fetch":
        return quant_data_fetch(
            symbol=args["symbol"], start=args["start"], end=args["end"],
            as_of=args.get("as_of"), adjust=args.get("adjust", "none"),
            refresh=bool(args.get("refresh", False)))
    if name == "quant_backtest_run":
        return quant_backtest_run(
            strategy_spec=args.get("strategy_spec") or {"type": "buy_and_hold"},
            data_ref=args["data_ref"],
            cost_bps=float(args.get("cost_bps", DEFAULT_COST_BPS)),
            t_plus_1=bool(args.get("t_plus_1", True)),
            limit_filter=bool(args.get("limit_filter", True)),
            initial_cash=float(args.get("initial_cash", 1_000_000.0)),
            position_pct=float(args.get("position_pct", 1.0)),
            trailing_stop_pct=float(args.get("trailing_stop_pct", 0.0)),
            trailing_take_profit_pct=float(args.get("trailing_take_profit_pct", 0.0)),
            fee_model=args.get("fee_model"))
    if name == "quant_risk_check":
        return quant_risk_check(args.get("order_intent") or {}, args.get("account") or {})
    if name == "quant_execute_sim":
        return quant_execute_sim(args.get("order_intent") or {})
    raise KeyError("unknown tool %r" % name)


def _ok(rid: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def handle(message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = message.get("method")
    rid = message.get("id", None)
    is_notification = "id" not in message or rid is None
    if is_notification:
        return None

    if method == "initialize":
        params = message.get("params") or {}
        version = params.get("protocolVersion") or "2025-06-18"
        return _ok(rid, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    if method == "tools/list":
        return _ok(rid, {"tools": TOOL_SPECS})
    if method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            payload = _call_tool(str(name), args)
            return _ok(rid, {"content": [{"type": "text",
                                          "text": json.dumps(payload, ensure_ascii=False,
                                                             default=_json_default)}],
                             "isError": False,
                             "structuredContent": payload})
        except Exception as exc:
            body = {"ok": False, "tool": name,
                    "error": "%s: %s" % (type(exc).__name__, exc),
                    "traceback": traceback.format_exc(limit=4)}
            return _ok(rid, {"content": [{"type": "text",
                                          "text": json.dumps(body, ensure_ascii=False,
                                                             default=_json_default)}],
                             "isError": True})
    if method == "ping":
        return _ok(rid, {})
    if method in ("resources/list",):
        return _ok(rid, {"resources": []})
    if method in ("prompts/list",):
        return _ok(rid, {"prompts": []})
    if method in ("resources/templates/list",):
        return _ok(rid, {"resourceTemplates": []})
    if method == "logging/setLevel":
        return _ok(rid, {})
    return _err(rid, -32601, "method not found: %s" % method)


def main() -> int:
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass
    out = sys.stdout
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict):
            continue
        try:
            response = handle(message)
        except Exception:
            sys.stderr.write(traceback.format_exc())
            response = _err(message.get("id"), -32603, "internal error")
        if response is None:
            continue
        out.write(json.dumps(response, ensure_ascii=False, default=_json_default) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
