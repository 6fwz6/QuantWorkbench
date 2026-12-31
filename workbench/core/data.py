# -*- coding: utf-8 -*-
"""Offline PIT snapshot/audit helpers for the workbench.

The UI reads only local cached bars by default. The explicit refresh button is the
only path to Eastmoney, and it reports failure instead of synthesizing data.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_mcp as qm  # noqa: E402
from workbench.core import cache_guard, volume_units  # noqa: E402

CACHE_DIR = qm.CACHE_DIR

# Public examples only. No quote files or account data are bundled.
_DEFAULT_WATCHLIST = ['600519', '600036', '510050']
_WATCHLIST_FILE = ROOT / "config" / "watchlist.txt"
_HIDDEN_FILE = ROOT / "config" / "watchlist_hidden.json"


def _load_watchlist() -> List[str]:
    try:
        if not _WATCHLIST_FILE.is_file():
            return list(_DEFAULT_WATCHLIST)
        codes = []
        for line in _WATCHLIST_FILE.read_text(encoding="utf-8").splitlines():
            code = line.strip()
            if code and not code.startswith("#"):
                codes.append(code)
        return codes
    except OSError:
        return list(_DEFAULT_WATCHLIST)


def _load_hidden() -> set:
    """Symbols removed from the watchlist but deliberately kept in cache."""
    try:
        raw = json.loads(_HIDDEN_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    values = raw.get("symbols") if isinstance(raw, dict) else raw
    if not isinstance(values, list):
        return set()
    return {str(v).strip() for v in values if str(v).strip().isdigit()}


def _rebuild_watchlist() -> None:
    global WATCHLIST, UI_WATCHLIST, _WATCHLIST_INDEX, HIDDEN_SYMBOLS
    WATCHLIST = _load_watchlist()
    HIDDEN_SYMBOLS = _load_hidden()
    UI_WATCHLIST = [s for s in WATCHLIST if s not in HIDDEN_SYMBOLS]
    if "510300" not in HIDDEN_SYMBOLS and "510300" not in UI_WATCHLIST:
        UI_WATCHLIST.append("510300")
    _WATCHLIST_INDEX = {s: i for i, s in enumerate(UI_WATCHLIST)}


HIDDEN_SYMBOLS: set = set()
WATCHLIST: List[str] = []
UI_WATCHLIST: List[str] = []
_WATCHLIST_INDEX: Dict[str, int] = {}
_rebuild_watchlist()


def refresh_watchlist() -> None:
    """Re-read config after the UI removed/added a symbol."""
    _rebuild_watchlist()


def _write_hidden(symbols: set) -> None:
    _HIDDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"symbols": sorted(symbols)}
    tmp = _HIDDEN_FILE.with_name(_HIDDEN_FILE.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_HIDDEN_FILE)


def remove_from_watchlist(symbol: str) -> bool:
    """Hide a symbol from every picker without deleting its cache."""
    code = str(symbol or "").strip().zfill(6)
    if not (code.isdigit() and len(code) == 6):
        return False
    with cache_guard.watchlist_lock():
        hidden = set(HIDDEN_SYMBOLS)
        hidden.add(code)
        _write_hidden(hidden)
        if _WATCHLIST_FILE.is_file():
            try:
                lines = [
                    line for line in _WATCHLIST_FILE.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#") and line.strip() != code
                ]
                if lines:
                    _WATCHLIST_FILE.write_text(
                        "# Quant Workbench 自选股（每行一个代码）\n" + "\n".join(lines) + "\n",
                        encoding="utf-8",
                    )
            except OSError:
                pass
        refresh_watchlist()
    return True


def add_to_watchlist(symbol: str) -> bool:
    """Restore a hidden symbol, or append a new one, to the explicit watchlist."""
    code = str(symbol or "").strip().zfill(6)
    if not (code.isdigit() and len(code) == 6):
        return False
    with cache_guard.watchlist_lock():
        hidden = set(HIDDEN_SYMBOLS)
        if code in hidden:
            hidden.discard(code)
            _write_hidden(hidden)
        codes = list(_load_watchlist())
        if code not in codes:
            codes.append(code)
        _WATCHLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        _WATCHLIST_FILE.write_text(
            "# Quant Workbench 自选股（每行一个代码）\n" + "\n".join(codes) + "\n",
            encoding="utf-8",
        )
        refresh_watchlist()
    return True


def _meta_path(symbol: str, adjust: str = "none") -> Path:
    _, meta = qm._cache_paths(symbol, adjust)
    return meta


def read_meta(symbol: str, adjust: str = "none") -> Dict[str, Any]:
    p = _meta_path(symbol, adjust)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def cache_exists(symbol: str, adjust: str) -> bool:
    csv_path, _ = qm._cache_paths(symbol, adjust)
    return csv_path.exists()


def preferred_adjust(symbol: str) -> str:
    """Display preference: qfq when available, otherwise the old raw cache."""
    for adjust in ("qfq", "none"):
        if cache_exists(symbol, adjust):
            return adjust
    return "none"


def list_universe() -> List[Dict[str, Any]]:
    """Cached symbols with display metadata. Never triggers a network fetch.

    A symbol may have both a qfq (display) and a none (strict PIT backtest)
    cache; the display list prefers qfq and de-duplicates by symbol.
    """
    out: List[Dict[str, Any]] = []
    if not CACHE_DIR.exists():
        return out
    seen = set()
    hidden = HIDDEN_SYMBOLS
    for adjust in ("qfq", "none"):
        for csv_path in sorted(CACHE_DIR.glob("*_d1_%s.csv" % adjust)):
            symbol = csv_path.name.split("_d1_%s.csv" % adjust)[0]
            if symbol in seen or symbol in hidden:
                continue
            seen.add(symbol)
            meta = read_meta(symbol, adjust)
            out.append(
                {
                    "symbol": symbol,
                    "name": meta.get("name") or symbol,
                    "rows": meta.get("rows"),
                    "first": meta.get("first"),
                    "last": meta.get("last"),
                    "source": meta.get("source", "cache"),
                    "adjust": adjust,
                    "amount_available": meta.get("amount_available"),
                    "csv_path": str(csv_path),
                }
            )
    out.sort(key=lambda x: (_WATCHLIST_INDEX.get(x["symbol"], 10_000), x["symbol"]))
    return out


def list_symbols() -> List[str]:
    return [x["symbol"] for x in list_universe()]


# ---------------------------------------------------------------------------
# Dynamic "latest local trading day"
# ---------------------------------------------------------------------------
# The workbench used to ship a hard-coded default end date.  That made every
# page open on an old session even after a successful one-click update.  The
# helper below scans only the last bytes of each strict-PIT none cache, so it
# does not parse hundreds of full CSV files on every Streamlit rerun.
_LATEST_TRADE_DATE_CACHE: Dict[str, Any] = {
    "signature": None,
    "value": None,
    "source": None,
}
_LAST_BAR_READ_BYTES = 64 * 1024


def _none_cache_files() -> List[Path]:
    root = Path(CACHE_DIR)
    if not root.is_dir():
        return []
    return sorted(root.glob("*_d1_none.csv"))


def _cache_directory_signature() -> tuple:
    root = Path(CACHE_DIR)
    if not root.is_dir():
        return ()
    try:
        stat = root.stat()
    except OSError:
        return ()
    # Atomic cache writes replace a file, which updates the directory mtime.
    # That is enough to invalidate the scan without stat-ing every CSV here.
    return (str(root.resolve()), stat.st_mtime_ns)


def _last_bar_date(csv_path: Path) -> Optional[date]:
    """Read the date cell of the final non-empty line without parsing the CSV."""
    try:
        with csv_path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - _LAST_BAR_READ_BYTES))
            blob = handle.read()
    except OSError:
        return None
    for raw in reversed(blob.splitlines()):
        line = raw.decode("utf-8-sig", errors="ignore").strip()
        if not line:
            continue
        token = line.split(",", 1)[0].strip().strip('"')
        try:
            return date.fromisoformat(token[:10])
        except ValueError:
            continue
    return None


def invalidate_latest_trade_date() -> None:
    """Drop the memoized latest day after a cache write."""
    _LATEST_TRADE_DATE_CACHE["signature"] = None
    _LATEST_TRADE_DATE_CACHE["value"] = None
    _LATEST_TRADE_DATE_CACHE["source"] = None


def get_latest_trade_date(refresh: bool = False) -> date:
    """Return the newest last-bar date across all local none caches.

    The maximum is intentional: after a partial/incremental update one symbol
    may be ahead of the rest.  The radar then treats the older symbols as
    laggards and skips them instead of silently rolling the whole scan back.
    The result is memoized against the cache directory mtime and explicitly
    invalidated by the updater/add-symbol paths.
    """
    signature = _cache_directory_signature()
    if not refresh and _LATEST_TRADE_DATE_CACHE["signature"] == signature:
        cached = _LATEST_TRADE_DATE_CACHE.get("value")
        if cached is not None:
            return cached
    latest: Optional[date] = None
    source: Optional[str] = None
    for csv_path in _none_cache_files():
        candidate = _last_bar_date(csv_path)
        if candidate is None:
            continue
        if latest is None or candidate > latest:
            latest = candidate
            source = csv_path.name.split("_d1_none.csv")[0]
    if latest is None:
        raise RuntimeError("data/cache 下没有可用的 *_none.csv，无法确定最新交易日")
    _LATEST_TRADE_DATE_CACHE["signature"] = signature
    _LATEST_TRADE_DATE_CACHE["value"] = latest
    _LATEST_TRADE_DATE_CACHE["source"] = source
    return latest


def latest_trade_date_source() -> Optional[str]:
    """Symbol whose cache supplied the memoized latest day (for diagnostics)."""
    return _LATEST_TRADE_DATE_CACHE.get("source")


def symbol_name(symbol: str, adjust: str = "none") -> str:
    meta = read_meta(symbol, adjust)
    return str(meta.get("name") or symbol)


_LAG_CACHE: Dict[str, Any] = {"key": None, "value": None}


def data_lag_report(reference: Optional[date] = None) -> Dict[str, Any]:
    """List local watchlist symbols whose strict-PIT cache is behind the benchmark.

    Cheap enough for a page-level banner: only metadata JSON files are read, and
    the result is memoized until the cache directory changes.  It never forces a
    network refresh and never invents a last bar.
    """
    latest = reference or get_latest_trade_date()
    key = (
        _cache_directory_signature(),
        latest.isoformat(),
        len(list_symbols()),
    )
    if _LAG_CACHE.get("key") == key and _LAG_CACHE.get("value") is not None:
        return dict(_LAG_CACHE["value"])

    lagging: List[Dict[str, Any]] = []
    for symbol in list_symbols():
        meta = read_meta(symbol, "none") or read_meta(symbol, "qfq")
        raw_last = meta.get("last")
        if not raw_last:
            continue
        try:
            last_day = pd.Timestamp(raw_last).date()
        except Exception:
            continue
        if last_day < latest:
            lagging.append(
                {
                    "symbol": symbol,
                    "name": str(meta.get("name") or symbol),
                    "last": last_day.isoformat(),
                    "lag_days": int((latest - last_day).days),
                }
            )
    lagging.sort(key=lambda x: (x["last"], x["symbol"]))
    value = {
        "latest": latest.isoformat(),
        "latest_source": latest_trade_date_source(),
        "lagging": lagging,
        "total": len(list_symbols()),
        "lagging_count": len(lagging),
    }
    _LAG_CACHE["key"] = key
    _LAG_CACHE["value"] = value
    return dict(value)


def load_bars(
    symbol: str,
    start: str = "1990-01-01",
    end: str = "2100-01-01",
    as_of: Optional[str] = None,
    adjust: str = "none",
) -> pd.DataFrame:
    """Read local cache and apply the PIT gate. No network access."""
    csv_path, _ = qm._cache_paths(symbol, adjust)
    cached = qm._read_cache(csv_path)
    if len(cached) == 0:
        raise RuntimeError(
            "no local cache for %s/%s; use the explicit refresh action first"
            % (symbol, adjust)
        )
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must be <= end")
    as_of_ts = (
        pd.Timestamp(as_of).normalize()
        if as_of
        else min(end_ts, pd.Timestamp.today().normalize())
    )
    # Repair units on the PIT-safe history (not just the display window), so a
    # short 3-day request still gets the correct 60-bar local median.  No bar
    # after as_of is ever inspected.
    history = cached[cached["date"] <= as_of_ts]
    if len(history) == 0:
        raise RuntimeError(
            "as_of=%s leaves no bar; refuse to run on empty data" % as_of_ts.date()
        )
    _csv_for_meta, meta_path = qm._cache_paths(symbol, adjust)
    meta = qm._read_meta(meta_path)
    history, vol_info = volume_units.to_declared_shares(history, meta, strict=False)
    view = history[
        (history["date"] >= start_ts) & (history["date"] <= end_ts)
    ].reset_index(drop=True)
    if len(view) == 0:
        raise RuntimeError(
            "no cached rows inside %s..%s" % (start_ts.date(), end_ts.date())
        )
    return volume_units.apply_to_attrs(view, vol_info)


def effective_as_of(
    symbol: str,
    as_of: Optional[str] = None,
    *,
    adjust: str = "none",
    lookback_days: int = 400,
) -> Dict[str, Any]:
    """Resolve the newest local bar date at or before the requested decision day.

    V6.6.3: the AI desk may be opened while the market is still trading, so the
    user can pick today even though today's daily bar is not in the PIT cache.
    This helper silently rolls the decision day back to the newest local bar.
    It never refreshes, never reads beyond the requested as_of and never
    fabricates a bar.
    """
    requested_ts = (
        pd.Timestamp(as_of).normalize()
        if as_of
        else pd.Timestamp.today().normalize()
    )
    requested = requested_ts.date()
    result: Dict[str, Any] = {
        "requested": requested,
        "effective": requested,
        "fell_back": False,
        "bars": 0,
        "reason": "",
    }
    start_ts = requested_ts - pd.Timedelta(days=max(int(lookback_days), 30))
    try:
        view = load_bars(
            symbol,
            start=start_ts.date().isoformat(),
            end=requested.isoformat(),
            as_of=requested.isoformat(),
            adjust=adjust,
        )
    except Exception as exc:  # noqa: BLE001 - caller shows the real reason
        result["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return result
    if len(view) == 0:
        result["reason"] = "no local bars at or before %s" % requested.isoformat()
        return result
    last_day = pd.Timestamp(view.iloc[-1]["date"]).date()
    result.update(
        {
            "effective": last_day,
            "fell_back": last_day < requested,
            "bars": int(len(view)),
        }
    )
    return result


def snapshot(
    symbol: str,
    start: str,
    end: str,
    as_of: Optional[str] = None,
    adjust: str = "none",
) -> Dict[str, Any]:
    """Build an auditable PIT snapshot and a data_ref whose end is the PIT end.

    The ref end is deliberately min(as_of, end), not the requested end, so a
    later quant_backtest_run cannot pull bars after the decision date.
    """
    csv_path, _ = qm._cache_paths(symbol, adjust)
    cached = qm._read_cache(csv_path)
    if len(cached) == 0:
        raise RuntimeError(
            "no local cache for %s/%s; use the explicit refresh action first"
            % (symbol, adjust)
        )
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must be <= end")
    window = cached[
        (cached["date"] >= start_ts) & (cached["date"] <= end_ts)
    ].reset_index(drop=True)
    if len(window) == 0:
        raise RuntimeError(
            "no cached rows inside %s..%s" % (start_ts.date(), end_ts.date())
        )
    as_of_ts = (
        pd.Timestamp(as_of).normalize()
        if as_of
        else min(end_ts, pd.Timestamp.today().normalize())
    )
    raw_view = qm.pit_slice(window, as_of_ts)
    if len(raw_view) == 0:
        raise RuntimeError(
            "as_of=%s leaves no bar; refuse to run on empty data" % as_of_ts.date()
        )
    raw_sha = qm._frame_sha(raw_view)
    history = cached[cached["date"] <= as_of_ts]
    _csv_for_meta, meta_path = qm._cache_paths(symbol, adjust)
    meta = qm._read_meta(meta_path)
    history, vol_info = volume_units.to_declared_shares(history, meta, strict=False)
    view = history[
        (history["date"] >= start_ts) & (history["date"] <= end_ts)
    ].reset_index(drop=True)
    if len(view) != len(raw_view):
        raise RuntimeError("volume repair changed the PIT row count; refusing to proceed")
    gaps = view["date"].diff().dt.days.dropna()
    sha = raw_sha  # the ref always hashes the raw CSV bytes, never the repaired view
    ref_end_ts = min(as_of_ts, end_ts)
    ref = qm._make_ref(
        symbol,
        adjust,
        start_ts.strftime("%Y-%m-%d"),
        ref_end_ts.strftime("%Y-%m-%d"),
        sha,
    )

    head = view.head(3).copy()
    tail = view.tail(3).copy()
    for frame in (head, tail):
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")

    meta = read_meta(symbol, adjust)
    amount = (
        view["amount"].astype(float)
        if "amount" in view.columns
        else pd.Series([0.0] * len(view))
    )
    amount_available = bool((amount.fillna(0) > 0).any())
    audit = {
        "as_of": as_of_ts.strftime("%Y-%m-%d"),
        "requested_window": [
            start_ts.strftime("%Y-%m-%d"),
            end_ts.strftime("%Y-%m-%d"),
        ],
        "ref_window": [
            start_ts.strftime("%Y-%m-%d"),
            ref_end_ts.strftime("%Y-%m-%d"),
        ],
        "rows_returned": int(len(view)),
        "rows_in_cache_window": int(len(window)),
        "first_bar": view["date"].min().strftime("%Y-%m-%d"),
        "last_bar": view["date"].max().strftime("%Y-%m-%d"),
        "lookahead_rows": int((view["date"] > as_of_ts).sum()),
        "pit_ok": bool(view["date"].max() <= as_of_ts),
        # qfq factors are built from later dividends: the bar dates are PIT
        # clean but the adjusted price levels are not safe for backtests.
        "adjustment_lookahead": bool(adjust == "qfq"),
        "pit_strict": bool(view["date"].max() <= as_of_ts and adjust != "qfq"),
        "window_coverage": round(len(view) / max(len(window), 1), 4),
        "max_calendar_gap_days": int(gaps.max()) if len(gaps) else 0,
        "zero_volume_days": int((view["volume"].fillna(0) <= 0).sum()),
        "amount_available": amount_available,
        "amount_coverage": round(float((amount.fillna(0) > 0).mean()), 4),
        "zero_amount_days": int((amount.fillna(0) <= 0).sum()),
        "nan_amount_cells": int(amount.isna().sum()),
        "amount_source": str(meta.get("amount_source") or ""),
        "adjust": adjust,
        "frame_sha1_10": sha,
        "volume_normalization": vol_info,
        "cache_rows": int(len(cached)),
        "cache_first": cached["date"].min().strftime("%Y-%m-%d"),
        "cache_last": cached["date"].max().strftime("%Y-%m-%d"),
    }
    return {
        "ok": True,
        "data_ref": ref,
        "symbol": symbol,
        "name": meta.get("name") or symbol,
        "adjust": adjust,
        "adjust_note": str(
            meta.get("adjust_note")
            or (
                "qfq = forward-adjusted display series; qfq factors are a "
                "fetch-time snapshot and contain future dividend information, "
                "so strict PIT backtests must use the none cache"
            )
            if adjust == "qfq"
            else (
                "none = raw unadjusted close; strict PIT view used by backtests"
            )
        ),
        "amount_status": "可用" if amount_available else "缺失（无成交额）",
        "amount_source": str(meta.get("amount_source") or ""),
        "qfq_equivalent": bool(meta.get("qfq_equivalent", False)),
        "source": str(meta.get("source", "cache")),
        "csv_path": str(csv_path),
        "rows": int(len(view)),
        "head": head.to_dict("records"),
        "tail": tail.to_dict("records"),
        "audit": audit,
        "fetch": {
            "fetched": False,
            "source": str(meta.get("source", "cache")),
            "name": meta.get("name") or symbol,
        },
        "fetched_at": qm._now_iso(),
    }


def price_atr(
    symbol: str,
    as_of: Optional[str] = None,
    atr_window: int = 14,
    adjust: str = "none",
) -> Dict[str, Any]:
    """Last close and ATR(14) from local cache, using the PIT gate."""
    bars = load_bars(
        symbol,
        start="1990-01-01",
        end=as_of or "2100-01-01",
        as_of=as_of,
        adjust=adjust,
    )
    if len(bars) == 0:
        raise RuntimeError("no bars for %s" % symbol)
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = None
    if len(tr.dropna()) >= atr_window:
        atr = float(tr.dropna().tail(atr_window).mean())
    return {
        "symbol": symbol,
        "name": symbol_name(symbol, adjust),
        "date": pd.Timestamp(bars["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "price": float(close.iloc[-1]),
        "atr14": atr,
        "rows": int(len(bars)),
    }


def atr_percentile(
    symbol: str,
    as_of: Optional[str] = None,
    atr_window: int = 14,
    lookback: int = 252,
    adjust: str = "none",
) -> Dict[str, Any]:
    """Current ATR(14) and its percentile within the last N local ATR values.

    PIT-safe: reads only bars with date <= as_of.  Percentile is the share of
    trailing ATR values that are <= the current value, so 0.95 means the
    current volatility is above 95% of the lookback window.
    """
    bars = load_bars(
        symbol,
        start="1990-01-01",
        end=as_of or "2100-01-01",
        as_of=as_of,
        adjust=adjust,
    )
    if len(bars) == 0:
        return {
            "symbol": symbol,
            "date": None,
            "atr14": None,
            "atr_percentile": None,
            "samples": 0,
            "lookback": int(lookback),
        }
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    series = tr.rolling(int(atr_window), min_periods=int(atr_window)).mean().dropna()
    if series.empty:
        return {
            "symbol": symbol,
            "date": pd.Timestamp(bars["date"].iloc[-1]).strftime("%Y-%m-%d"),
            "atr14": None,
            "atr_percentile": None,
            "samples": 0,
            "lookback": int(lookback),
        }
    recent = series.tail(int(lookback))
    current = float(recent.iloc[-1])
    samples = int(len(recent))
    # A percentile built from a handful of ATR values is not a one-year
    # percentile. Fail closed below 200 observations instead of halving the
    # risk budget on a newly listed stock with a few weeks of history.
    pct = float((recent <= current).mean()) if samples >= 200 else None
    return {
        "symbol": symbol,
        "date": pd.Timestamp(bars["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "atr14": current,
        "atr_percentile": pct,
        "samples": samples,
        "lookback": int(lookback),
        "min_samples": 200,
        "note": (None if pct is not None
                 else "ATR 观测不足 200 个，无法计算近一年分位"),
    }


def verify_ref(data_ref: str, adjust: Optional[str] = None) -> Dict[str, Any]:
    """Check that a ref still matches the local cache byte-for-byte.

    By default the adjustment is taken from the ref itself, so qfq and none
    refs each verify against their own cache. Pass adjust explicitly only to
    override that mapping.
    """
    try:
        symbol, ref_adjust, start, end, sha = qm._parse_ref(data_ref)
    except Exception as exc:
        return {"ok": False, "reason": "cannot parse ref: %s" % exc}
    cache_adjust = adjust or ref_adjust
    csv_path, _ = qm._cache_paths(symbol, cache_adjust)
    cached = qm._read_cache(csv_path)
    if len(cached) == 0:
        return {"ok": False, "reason": "cache missing", "data_ref": data_ref}
    window = cached[
        (cached["date"] >= pd.Timestamp(start))
        & (cached["date"] <= pd.Timestamp(end))
    ].reset_index(drop=True)
    if len(window) == 0:
        return {"ok": False, "reason": "window empty", "data_ref": data_ref}
    got = qm._frame_sha(window)
    return {
        "ok": got == sha,
        "data_ref": data_ref,
        "expected_sha": sha,
        "cache_sha": got,
        "rows": int(len(window)),
    }
