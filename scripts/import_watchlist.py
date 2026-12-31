#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared legacy quote and cache audit helpers. Use data_admin_v84 for new batches."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core.tencent_units import shares_per_unit  # noqa: E402
import quant_mcp as qm  # noqa: E402
from workbench.core.data import verify_ref  # noqa: E402

START = "2023-01-01"
END = "2026-10-23"
from workbench.core.data import WATCHLIST, UI_WATCHLIST

TENCENT_QFQ = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TENCENT_RAW = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
SOHU_HIS = "https://q.stock.sohu.com/hisHq"
SINA_QUOTE = "https://hq.sinajs.cn/list="
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
}
SOHU_HEADERS = dict(HEADERS, Referer="https://q.stock.sohu.com/")
ADJUST = "qfq"
SOURCE = "tencent qfq/raw + sohu amount"
AMOUNT_SOURCE = "sohu.hisHq daily amount"


def sina_symbol(symbol: str) -> str:
    s = symbol.strip().upper().replace(".SH", "").replace(".SZ", "")
    if s.startswith(("5", "6", "9")) or s.startswith("11"):
        return "sh" + s
    return "sz" + s


def tencent_symbol(symbol: str) -> str:
    s = symbol.strip().upper().replace(".SH", "").replace(".SZ", "")
    if s.startswith(("5", "6", "9")) or s.startswith(("11", "13", "18")):
        return "sh" + s
    return "sz" + s


def _request_json(url: str, headers: Dict[str, str], timeout: int = 25,
                  retries: int = 4) -> Any:
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
            if not raw.strip() or raw.strip() in ("null", "[]"):
                raise RuntimeError("empty payload")
            return json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - retry transient 5xx/rate limits
            last = exc
            if attempt + 1 >= retries:
                break
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("%s: %s" % (type(last).__name__, str(last)[:300]))


def fetch_names(symbols: List[str]) -> Dict[str, str]:
    if not symbols:
        return {}
    url = SINA_QUOTE + ",".join(sina_symbol(s) for s in symbols)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("gbk", "replace")
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for line in raw.splitlines():
        m = re.match(r'var hq_str_([a-z]{2})(\d+)="(.*)";?', line.strip())
        if not m:
            continue
        parts = m.group(3).split(",")
        if parts and parts[0].strip():
            out[m.group(2)] = parts[0].strip()
    return out


def _tencent_rows(symbol: str) -> Tuple[List[List[Any]], str, str, List[Dict[str, Any]]]:
    """Return (rows, mode, source_url, actions).

    mode is "qfq" when Tencent returned a qfqday series, otherwise "raw".
    """
    tsym = tencent_symbol(symbol)
    all_rows: List[List[Any]] = []
    modes: List[str] = []
    actions: List[Dict[str, Any]] = []
    source_url = TENCENT_QFQ
    for start, end in (("2023-01-01", "2024-12-31"), ("2025-01-01", END)):
        qurl = (
            "%s?param=%s,day,%s,%s,640,qfq" % (TENCENT_QFQ, tsym, start, end)
        )
        payload = _request_json(qurl, HEADERS)
        data = (payload.get("data") or {}).get(tsym) or {}
        rows = data.get("qfqday") or []
        mode = "qfq"
        if not rows:
            rurl = (
                "%s?param=%s,day,%s,%s,1023" % (TENCENT_RAW, tsym, start, end)
            )
            payload = _request_json(rurl, HEADERS)
            data = (payload.get("data") or {}).get(tsym) or {}
            rows = data.get("day") or []
            mode = "raw"
            source_url = TENCENT_RAW
        if not rows:
            # New listings can legitimately have no rows in the earlier
            # segment. Only fail when the whole requested window is empty.
            continue
        modes.append(mode)
        all_rows.extend(rows)
        for row in rows:
            if len(row) > 6 and isinstance(row[6], dict):
                action = dict(row[6])
                action["date"] = str(row[0])
                actions.append(action)
        time.sleep(0.25)
    if not all_rows:
        raise RuntimeError(
            "tencent returned no price rows for %s in %s..%s" % (symbol, START, END)
        )
    mode = "qfq" if all(m == "qfq" for m in modes) else (
        "raw" if all(m == "raw" for m in modes) else "mixed"
    )
    return all_rows, mode, source_url, actions


def _parse_tencent_price_rows(rows: List[List[Any]], symbol: str, mode: str,
                                 source_url: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    parsed: List[Dict[str, Any]] = []
    for row in rows:
        if len(row) < 6:
            continue
        try:
            parsed.append({
                "date": str(row[0])[:10],
                "open": float(row[1]),
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                # The cache stores shares for both provider units.
                "volume": float(row[5]) * shares_per_unit(symbol),
            })
        except (TypeError, ValueError):
            continue
    if not parsed:
        raise RuntimeError("tencent returned zero usable price rows for %s" % symbol)
    df = pd.DataFrame(parsed)
    df["date"] = pd.to_datetime(df["date"])
    df = (df.sort_values("date").drop_duplicates("date", keep="last")
          .reset_index(drop=True))
    start_ts, end_ts = pd.Timestamp(START), pd.Timestamp(END)
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("tencent returned no rows inside %s..%s" % (START, END))
    meta = {
        "price_mode": mode,
        "price_source": ("tencent.fqkline qfq" if mode == "qfq"
                         else "tencent.kline raw (qfq-equivalent)"),
        "price_source_url": source_url,
        "qfq_equivalent": mode != "qfq",
    }
    return df, meta


def fetch_tencent_prices(symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows, mode, source_url, actions = _tencent_rows(symbol)
    df, meta = _parse_tencent_price_rows(rows, symbol, mode, source_url)
    meta["corporate_actions"] = actions
    return df, meta


def fetch_tencent_name(symbol: str) -> str:
    """Best-effort display name from Tencent's quote block (never fatal)."""
    tsym = tencent_symbol(symbol)
    start = (pd.Timestamp(END) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    url = "%s?param=%s,day,%s,%s,5" % (TENCENT_RAW, tsym, start, END)
    try:
        payload = _request_json(url, HEADERS, retries=2)
        data = (payload.get("data") or {}).get(tsym) or {}
        qt = (data.get("qt") or {}).get(tsym) or []
        if len(qt) > 1 and str(qt[1]).strip():
            return str(qt[1]).strip()
    except Exception:
        pass
    return ""


def _tencent_raw_rows(symbol: str) -> Tuple[List[List[Any]], str]:
    tsym = tencent_symbol(symbol)
    all_rows: List[List[Any]] = []
    for start, end in (("2023-01-01", "2024-12-31"), ("2025-01-01", END)):
        url = "%s?param=%s,day,%s,%s,1023" % (TENCENT_RAW, tsym, start, end)
        payload = _request_json(url, HEADERS)
        data = (payload.get("data") or {}).get(tsym) or {}
        rows = data.get("day") or []
        if rows:
            all_rows.extend(rows)
        time.sleep(0.25)
    if not all_rows:
        raise RuntimeError(
            "tencent raw returned no price rows for %s in %s..%s"
            % (symbol, START, END)
        )
    return all_rows, TENCENT_RAW


def fetch_tencent_raw_prices(symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows, source_url = _tencent_raw_rows(symbol)
    df, meta = _parse_tencent_price_rows(rows, symbol, "raw", source_url)
    meta["price_source"] = "tencent.kline raw (unadjusted)"
    meta["qfq_equivalent"] = False
    meta["corporate_actions"] = []
    return df, meta


def fetch_sohu_amount(symbol: str) -> Dict[str, float]:
    params = (
        "code=cn_%s&start=%s&end=%s&stat=1&order=D&period=d&rt=json"
        % (symbol, START.replace("-", ""), END.replace("-", ""))
    )
    payload = _request_json(SOHU_HIS + "?" + params, SOHU_HEADERS)
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("sohu returned an empty payload")
    hq = payload[0].get("hq") if isinstance(payload[0], dict) else None
    if not hq:
        raise RuntimeError("sohu returned no hq rows")
    out: Dict[str, float] = {}
    for row in hq:
        if len(row) < 9:
            continue
        try:
            out[str(row[0])[:10]] = float(row[8]) * 10000.0  # 万元 -> 元
        except (TypeError, ValueError):
            continue
    if not out:
        raise RuntimeError("sohu returned zero usable amount rows")
    return out


def _merge_amount(prices: pd.DataFrame, info: Dict[str, Any], symbol: str
                 ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Join Sohu's actual traded amount onto the price frame by date."""
    amounts = fetch_sohu_amount(symbol)
    date_keys = prices["date"].dt.strftime("%Y-%m-%d").tolist()
    missing = [d for d in date_keys if d not in amounts]
    if missing:
        raise RuntimeError(
            "sohu amount missing for %d/%d price dates (first: %s); refusing to estimate"
            % (len(missing), len(date_keys), missing[0])
        )
    prices["amount"] = [float(amounts[d]) for d in date_keys]
    bad = prices[(prices["volume"] > 0) & (prices["amount"] <= 0)]
    if len(bad):
        raise RuntimeError(
            "amount <= 0 on %d rows with volume > 0 (first: %s); refusing to backfill"
            % (len(bad), bad["date"].iloc[0].date())
        )
    prices["pct_chg"] = (
        prices["close"].pct_change() * 100.0
    ).fillna(0.0).round(4)
    df = prices[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]
    df = df.reset_index(drop=True)
    info.update({
        "amount_source": AMOUNT_SOURCE,
        "amount_source_url": SOHU_HIS,
        "amount_unit": "CNY",
        "volume_unit": "shares",
        "amount_rows_matched": int(len(df)),
        "amount_missing_rows": 0,
    })
    return df, info


def fetch_daily(symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    prices, info = fetch_tencent_prices(symbol)
    return _merge_amount(prices, info, symbol)


def fetch_raw_daily(symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Unadjusted raw daily bars + actual amount, for the strict-PIT cache."""
    prices, info = fetch_tencent_raw_prices(symbol)
    return _merge_amount(prices, info, symbol)


def _full_sha(df: pd.DataFrame) -> str:
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()


def _audit_frame(symbol: str, frame: pd.DataFrame, meta: Dict[str, Any],
                 calendar: Optional[List[pd.Timestamp]] = None,
                 end: Optional[str] = None,
                 start: Optional[str] = None) -> Dict[str, Any]:
    # END is the legacy snapshot boundary; callers that hold newer data must
    # pass their actual window end so data_ref / PIT checks match the cache.
    # start defaults to the legacy 2023 snapshot; the V5.1 ten-year backfill
    # passes 2016-10-31 explicitly.
    window_start = str(start or START)
    window_end = str(end or END)
    start_ts, end_ts = pd.Timestamp(window_start), pd.Timestamp(window_end)
    view = frame[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)].copy()
    view = view.sort_values("date").reset_index(drop=True)
    if len(view) == 0:
        raise RuntimeError("cache has no rows inside %s..%s" % (window_start, window_end))
    cols = ["open", "high", "low", "close", "volume"]
    nan_cells = int(view[cols].isna().sum().sum())
    nan_amount_cells = int(view["amount"].isna().sum()) if "amount" in view else len(view)
    zero_volume = int((view["volume"].fillna(0) <= 0).sum())
    zero_amount = int((view["amount"].fillna(0) <= 0).sum())
    dup_dates = int(view["date"].duplicated().sum())
    bad_ohlc = int((
        (view["high"] < view[["open", "close"]].max(axis=1)) |
        (view["low"] > view[["open", "close"]].min(axis=1)) |
        (view["high"] < view["low"])
    ).sum())
    gaps = view["date"].diff().dt.days.dropna()
    max_gap = int(gaps.max()) if len(gaps) else 0
    long_gaps = [
        {"from": view["date"].iloc[i - 1].strftime("%Y-%m-%d"),
         "to": view["date"].iloc[i].strftime("%Y-%m-%d"),
         "days": int(gaps.iloc[i - 1])}
        for i in range(1, len(view)) if int(gaps.iloc[i - 1]) > 10
    ]
    sha = qm._frame_sha(view)
    adjust = str(meta.get("adjust") or "none")
    ref = qm._make_ref(symbol, adjust, window_start, window_end, sha)
    first, last = view["date"].min(), view["date"].max()
    span_days = int((last - first).days)
    missing_before = missing_after = 0
    if calendar:
        cal = pd.DatetimeIndex(calendar)
        have = set(view["date"].tolist())
        missing_before = int(len([d for d in cal if d < first and d not in have]))
        missing_after = int(len([d for d in cal if d >= first and d not in have]))
    return {
        "data_ref": ref,
        "sha10": sha,
        "sha1_full": _full_sha(view),
        "rows": int(len(view)),
        "first": first.strftime("%Y-%m-%d"),
        "last": last.strftime("%Y-%m-%d"),
        "span_days": span_days,
        "source": meta.get("source") or "local cache (source not recorded in meta)",
        "price_source": meta.get("price_source") or meta.get("source"),
        "amount_source": meta.get("amount_source"),
        "adjust": adjust,
        "adjust_note": meta.get("adjust_note") or "raw unadjusted close",
        "qfq_equivalent": bool(meta.get("qfq_equivalent", False)),
        "name": meta.get("name") or symbol,
        "cache_rows": int(len(frame)),
        "cache_first": frame["date"].min().strftime("%Y-%m-%d"),
        "cache_last": frame["date"].max().strftime("%Y-%m-%d"),
        "cache_after_end_rows": int((frame["date"] > end_ts).sum()),
        "pit_ok": bool(last <= end_ts),
        "lookahead_rows": int((view["date"] > end_ts).sum()),
        "nan_cells": nan_cells,
        "nan_amount_cells": nan_amount_cells,
        "zero_volume_days": zero_volume,
        "zero_amount_days": zero_amount,
        "duplicate_dates": dup_dates,
        "bad_ohlc_rows": bad_ohlc,
        "amount_available": bool((view["amount"].fillna(0) > 0).any()),
        "amount_coverage": round(float((view["amount"].fillna(0) > 0).mean()), 4),
        "max_calendar_gap_days": max_gap,
        "gaps_over_10d": long_gaps,
        "missing_before_first_vs_union": missing_before,
        "missing_after_first_vs_union": missing_after,
        "verify": verify_ref(ref, adjust),
    }


def _status(a: Dict[str, Any]) -> str:
    if not a["pit_ok"] or a["lookahead_rows"] != 0 or not a["verify"].get("ok"):
        return "不可用"
    if not a.get("amount_available"):
        return "仅可看（无成交额）"
    if a["rows"] < 200 or a["span_days"] < 365:
        return "仅可看（历史不足1年）"
    return "可直接用"


def _write_qfq(symbol: str, df: pd.DataFrame, name: str, info: Dict[str, Any]) -> None:
    csv_path, meta_path = qm._cache_paths(symbol, ADJUST)
    mode = info.get("price_mode")
    note = (
        "Tencent forward-adjusted (qfq); adjustment factors are a snapshot at "
        "fetch time, so future dividends can revise historical prices. The "
        "data_ref sha pins this snapshot."
        if mode == "qfq" else
        "Tencent has no qfqday series for this instrument; raw kline is used as "
        "qfq-equivalent (no corporate action found in the window). Re-check "
        "after any distribution."
    )
    extra = {
        "symbol": symbol,
        "adjust": ADJUST,
        "name": name,
        "source": "%s + %s" % (info.get("price_source"), AMOUNT_SOURCE),
        "price_source": info.get("price_source"),
        "price_source_url": info.get("price_source_url"),
        "amount_source": AMOUNT_SOURCE,
        "amount_source_url": SOHU_HIS,
        "adjust_note": note,
        "qfq_equivalent": bool(info.get("qfq_equivalent")),
        "unadjusted": False,
        "amount_available": True,
        "amount_unit": "CNY",
        "volume_unit": "shares",
        "requested_window": [START, END],
        "corporate_actions": info.get("corporate_actions") or [],
        "amount_rows_matched": info.get("amount_rows_matched"),
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    qm._write_cache(csv_path, meta_path, df, extra)


def _write_none(symbol: str, df: pd.DataFrame, name: str, info: Dict[str, Any]) -> None:
    """Write the unadjusted, strict-PIT backtest cache."""
    csv_path, meta_path = qm._cache_paths(symbol, "none")
    extra = {
        "symbol": symbol,
        "adjust": "none",
        "name": name,
        "source": "%s + %s" % (
            info.get("price_source") or "tencent.kline raw (unadjusted)",
            AMOUNT_SOURCE,
        ),
        "price_source": info.get("price_source") or "tencent.kline raw (unadjusted)",
        "price_source_url": info.get("price_source_url"),
        "amount_source": AMOUNT_SOURCE,
        "amount_source_url": SOHU_HIS,
        "adjust_note": (
            "Raw unadjusted close. Splits/dividends are NOT adjusted, so this "
            "series is the strict PIT view for backtests; qfq is display-only."
        ),
        "qfq_equivalent": False,
        "unadjusted": True,
        "amount_available": True,
        "amount_unit": "CNY",
        "volume_unit": "shares",
        "requested_window": [START, END],
        "corporate_actions": [],
        "amount_rows_matched": info.get("amount_rows_matched"),
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    qm._write_cache(csv_path, meta_path, df, extra)


def _cached_names(symbols: List[str]) -> Dict[str, str]:
    """Prefer names already recorded by a previous import (old none meta)."""
    out: Dict[str, str] = {}
    for sym in symbols:
        for adj in ("none", "qfq"):
            _, meta_path = qm._cache_paths(sym, adj)
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            name = str(meta.get("name") or "").strip()
            if name and name != sym:
                out[sym] = name
                break
    return out
