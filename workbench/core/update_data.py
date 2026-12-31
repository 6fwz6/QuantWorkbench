#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1.3 incremental cache updater.

Every row already stored is kept unless a new bar is appended.  This module
deliberately does not rebuild a cache from a full download: a qfq revision
(a dividend/split changes old adjusted prices) is a conflict, and the symbol is
skipped rather than silently rewriting history.

Safety properties
-----------------
* only append bars dated after the cache's current last bar;
* overlap the last 10 calendar days and refuse to append when an old close
  changed (qfq factor revision or provider correction);
* join Sohu's actual traded amount to every new bar and fail on a missing
  amount instead of estimating it;
* write CSV+meta through temporary files and verify the sha before declaring
  success; on error restore the old files;
* resolve the target session from benchmark 510300's latest completed bar, so
  weekends and holidays naturally resolve to the previous trading day;
* isolate failures per symbol/view; one broken symbol never aborts the batch.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from workbench.core.tencent_units import shares_per_unit

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_mcp as qm  # noqa: E402
import import_watchlist as iw  # noqa: E402
from workbench.core import cache_guard  # noqa: E402
from workbench.core import volume_units  # noqa: E402
from workbench.core.data import invalidate_latest_trade_date, verify_ref  # noqa: E402
from workbench.core.fetchers import pool as source_pool  # noqa: E402
from workbench.core.fetchers.amount import fetch_amount as fetch_amount_source  # noqa: E402
from workbench.core.fetchers.config import ordered_sources  # noqa: E402

SESSION_CLOSE = dtime(15, 5)
TARGET_BENCHMARK = "510300"
LOOKBACK_DAYS = 10
PRICE_TOLERANCE_ABS = 0.005
PRICE_TOLERANCE_REL = 0.001
PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]
REPORT_DIR = qm.ROOT / "reports"

#: Resume ledger lives next to the cache so a re-run can skip finished views.
UPDATE_STATE_NAME = "update_state.json"
UPDATE_STATE_VERSION = 1
_OK_STATUSES = ("updated", "already_latest", "no_new_bar", "skipped_resume")
_RATE_LIMIT_TOKENS = (
    "rate limit", "rate_limit", "429", "4001", "限流", "请求过于频繁",
    "too many requests", "quota",
)
_NO_DATA_TOKENS = (
    "unknown thscode", "3001", "1002", "fund not found", "delist", "退市",
    "no data", "无数据", "not found", "zero usable", "empty payload",
    "no rows", "unknown symbol",
)


def classify_error(status: Optional[str], error: Optional[str]) -> str:
    """Map one view result to success / rate_limited / delisted_or_no_data / other."""
    if str(status or "") in _OK_STATUSES:
        return "success"
    text = str(error or "").lower()
    if any(token in text for token in _RATE_LIMIT_TOKENS):
        return "rate_limited"
    if any(token in text for token in _NO_DATA_TOKENS):
        return "delisted_or_no_data"
    return "other"


def state_path() -> Path:
    """Resolve the resume ledger lazily so tests can patch qm.CACHE_DIR."""
    return Path(qm.CACHE_DIR) / UPDATE_STATE_NAME


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default),
                   encoding="utf-8")
    os.replace(tmp, path)


def _load_update_state() -> Dict[str, Any]:
    path = state_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}

ProgressCallback = Callable[[int, int, str, str, str], None]
PriceFetcher = Callable[[str, str, str, str], Tuple[pd.DataFrame, Dict[str, Any]]]
AmountFetcher = Callable[[str, str, str], Dict[str, float]]


class RevisionConflict(RuntimeError):
    """The provider changed a historical close; refuse to splice the series."""


@dataclass(frozen=True)
class CacheView:
    symbol: str
    adjust: str
    csv_path: Path
    meta_path: Path

    @property
    def label(self) -> str:
        return "%s/%s" % (self.symbol, self.adjust)


@dataclass(frozen=True)
class TargetInfo:
    date: str
    source: str
    cutoff: str
    probe_error: Optional[str] = None


def _now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).astimezone().isoformat(timespec="seconds")


def _session_cutoff(now: Optional[datetime]) -> date:
    now = now or datetime.now()
    if now.timetz().replace(tzinfo=None) < SESSION_CLOSE:
        return (now - timedelta(days=1)).date()
    return now.date()


def market_phase(now: Optional[datetime] = None) -> Dict[str, Any]:
    """Classify the current moment for the updater's user-facing notice.

    A-share continuous trading is 09:30-11:30 / 13:00-15:00.  We use 15:05 as
    the conservative "today's daily bar should exist" boundary, matching the
    existing SESSION_CLOSE.
    """
    now = now or datetime.now()
    t = now.timetz().replace(tzinfo=None)
    weekday = now.weekday() < 5
    if not weekday:
        phase, note = "non_trading", "非交易日：更新至最近一个交易日。"
    elif t < dtime(9, 30):
        phase, note = "pre_open", "开盘前：今日日线尚未生成，更新至上一交易日。"
    elif t < dtime(11, 30) or dtime(13, 0) <= t < dtime(15, 0):
        phase, note = "intraday", "当前处于交易时段，今日K线尚未收盘，数据将更新至昨日。"
    elif t < SESSION_CLOSE:
        phase, note = "closing", "午盘已收，等待 15:05 数据源落盘；本次先更新至昨日。"
    else:
        phase, note = "after_close", "已收盘：强制请求当日日线，若数据源延迟会明确提示。"
    return {
        "phase": phase,
        "note": note,
        "weekday": weekday,
        "now": now.isoformat(timespec="seconds"),
        "cutoff": _session_cutoff(now).isoformat(),
        "can_force_today": bool(weekday and t >= SESSION_CLOSE),
    }


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def discover_views(symbols: Optional[Sequence[str]] = None) -> List[CacheView]:
    cache_dir = Path(qm.CACHE_DIR)
    if not cache_dir.exists():
        return []
    order = {s: i for i, s in enumerate(iw.UI_WATCHLIST)}
    wanted = set(symbols) if symbols else None
    found: List[CacheView] = []
    for adjust in ("qfq", "none"):
        for csv_path in sorted(cache_dir.glob("*_d1_%s.csv" % adjust)):
            symbol = csv_path.name.split("_d1_%s.csv" % adjust)[0]
            if not symbol.isdigit():
                continue
            if wanted is not None and symbol not in wanted:
                continue
            meta_path = csv_path.with_name("%s_d1_%s_meta.json" % (symbol, adjust))
            found.append(CacheView(symbol, adjust, csv_path, meta_path))
    found.sort(key=lambda v: (order.get(v.symbol, 10_000), v.symbol,
                              0 if v.adjust == "qfq" else 1))
    return found


def _parse_price_rows(rows: Sequence[Sequence[Any]], start: str, end: str,
                      symbol: str) -> pd.DataFrame:
    parsed: List[Dict[str, Any]] = []
    lo, hi = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    for row in rows or []:
        if len(row) < 6:
            continue
        try:
            d = pd.Timestamp(str(row[0])[:10]).normalize()
        except Exception:
            continue
        if d < lo or d > hi:
            continue
        try:
            parsed.append({
                "date": d,
                "open": float(row[1]),
                "close": float(row[2]),
                "high": float(row[3]),
                "low": float(row[4]),
                "volume": float(row[5]) * shares_per_unit(symbol),
            })
        except (TypeError, ValueError):
            continue
    frame = pd.DataFrame(parsed, columns=["date", "open", "high", "low", "close", "volume"])
    if len(frame):
        frame = (frame.sort_values("date").drop_duplicates("date", keep="last")
                 .reset_index(drop=True))
    return frame


def _fetch_prices(symbol: str, start: str, end: str, adjust: str,
                  allow_raw_fallback: bool = True,
                  require_last: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """V3.0 multi-source rows for an incremental window.

    Empty is legal when the window has no session; synthetic data is not. When
    require_last is set, a provider frame that stops earlier is a stale miss
    and the pool keeps trying the next source instead of returning it.
    """
    frame, meta = source_pool.fetch_daily(
        symbol, start, end, adjust=adjust, require_last=require_last
    )
    out = frame.copy()
    # The pool's public unit is "lots"; the cache stores shares.
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce") * 100.0
    mode = "qfq" if (adjust == "qfq" and not meta.qfq_equivalent) else "raw"
    if adjust == "qfq" and mode == "raw" and not allow_raw_fallback:
        raise RuntimeError(
            "all qfq sources failed for %s; refusing to splice a qfq-equivalent raw series"
            % symbol
        )
    return out, {
        "mode": mode,
        "amount_embedded": bool(getattr(meta, "amount_embedded", False)),
        "price_source": meta.price_source,
        "price_source_url": meta.price_source_url,
        "qfq_equivalent": bool(adjust == "qfq" and mode != "qfq"),
        "corporate_actions": [],
        "source_label": meta.source_label,
        "source_attempts": [a.as_dict() for a in meta.attempts],
    }


def _fetch_benchmark_last(cutoff: date) -> str:
    start = (cutoff - timedelta(days=30)).isoformat()
    frame, _ = _fetch_prices(TARGET_BENCHMARK, start, cutoff.isoformat(), "none")
    if frame is None or len(frame) == 0:
        raise RuntimeError("benchmark returned no bar in %s..%s" % (start, cutoff))
    dates = [d for d in frame["date"] if pd.Timestamp(d).date() <= cutoff]
    if not dates:
        raise RuntimeError("benchmark returned no completed bar")
    return max(dates).date().isoformat()


def _official_last_session(start: str, end: str) -> Optional[str]:
    """Newest exchange trading day in [start, end], from the official calendar."""
    from workbench.core import hithink_api

    days = hithink_api.trading_days(start, end) or []
    return max(str(day) for day in days if str(day)) if days else None


def resolve_target(
    now: Optional[datetime] = None,
    target: Optional[str] = None,
    benchmark_last: Optional[Callable[[date], str]] = None,
    views: Optional[Sequence[CacheView]] = None,
    calendar_last: Optional[Callable[[str, str], Optional[str]]] = None,
) -> TargetInfo:
    now = now or datetime.now()
    cutoff = _session_cutoff(now)
    if target:
        ts = pd.Timestamp(target).normalize()
        if ts.date() > cutoff:
            raise ValueError("target %s is after the completed-session cutoff %s"
                             % (ts.date(), cutoff))
        return TargetInfo(ts.strftime("%Y-%m-%d"), "explicit", cutoff.isoformat())

    phase = market_phase(now)
    calendar_error = None
    calendar_date: Optional[date] = None
    if calendar_last is not None:
        try:
            raw_day = calendar_last(
                (cutoff - timedelta(days=30)).isoformat(), cutoff.isoformat()
            )
            if raw_day:
                parsed = pd.Timestamp(str(raw_day)).date()
                if parsed <= cutoff:
                    calendar_date = parsed
        except Exception as exc:  # noqa: BLE001 - calendar is advisory, never fatal
            calendar_error = "%s: %s" % (type(exc).__name__, str(exc)[:240])
    if calendar_date is not None:
        return TargetInfo(
            calendar_date.isoformat(),
            "official_calendar_last",
            cutoff.isoformat(),
            calendar_error,
        )

    if phase["can_force_today"]:
        # V3.0: after 15:05 on a weekday, the requested session is today.  Do
        # not let a lagging benchmark (510300 was stuck on 10-28 at 16:22 on
        # 10-29) or the cache max silently roll the target back to yesterday.
        calendar_note = "盘后按交易日历强制请求当日；若所有源延迟，结果会标记为 delayed"
        if calendar_error:
            calendar_note += "；官方交易日历不可用：%s" % calendar_error
        return TargetInfo(
            cutoff.isoformat(),
            "session_calendar",
            cutoff.isoformat(),
            calendar_note,
        )

    probe_error = None
    probe_date: Optional[date] = None
    try:
        got = (benchmark_last or _fetch_benchmark_last)(cutoff)
        if got:
            d = pd.Timestamp(got).date()
            if d <= cutoff:
                probe_date = d
    except Exception as exc:  # noqa: BLE001 - fallback is reported
        probe_error = "%s: %s" % (type(exc).__name__, str(exc)[:240])

    candidates: List[date] = []
    if probe_date:
        candidates.append(probe_date)
    for view in views if views is not None else discover_views():
        try:
            frame = qm._read_cache(view.csv_path)
        except Exception:
            continue
        if len(frame):
            d = pd.Timestamp(frame["date"].max()).date()
            if d <= cutoff:
                candidates.append(d)

    if candidates:
        chosen = max(candidates)
        if probe_date and chosen == probe_date:
            source = "benchmark_510300"
        elif probe_date:
            source = "benchmark_510300+cache(probe=%s)" % probe_date.isoformat()
        else:
            source = "cache_fallback"
        combined_error = "；".join(x for x in (calendar_error, probe_error) if x) or None
        return TargetInfo(chosen.isoformat(), source, cutoff.isoformat(), combined_error)

    d = cutoff
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    combined_error = "；".join(x for x in (calendar_error, probe_error) if x) or None
    return TargetInfo(d.isoformat(), "calendar_fallback", cutoff.isoformat(), combined_error)


class AmountResult(dict):
    """Amount map with provenance, while staying dict-compatible for callers."""

    source = "sohu"


def _fetch_amount(symbol: str, start: str, end: str) -> Dict[str, float]:
    """V2.3 amount failover: Sohu -> AkShare -> Eastmoney; never estimate."""
    errors: List[str] = []
    for cfg in ordered_sources("amount"):
        if not cfg.enabled:
            continue
        try:
            data = fetch_amount_source(cfg.name, symbol, start, end, timeout=cfg.timeout)
        except Exception as exc:  # noqa: BLE001 - try the next configured source
            errors.append("%s: %s" % (cfg.name, str(exc)[:180]))
            continue
        if not data:
            errors.append("%s: empty payload" % cfg.name)
            continue
        out = AmountResult()
        for key, value in data.items():
            try:
                day = pd.Timestamp(str(key)[:10]).strftime("%Y-%m-%d")
                amount = float(value)
            except (TypeError, ValueError):
                continue
            if amount > 0:
                out[day] = amount
        if out:
            out.source = cfg.name
            return out
        errors.append("%s: no positive amount rows" % cfg.name)
    raise RuntimeError("all amount sources failed for %s: %s" % (symbol, "; ".join(errors)))


def _attach_amount(frame: pd.DataFrame, amounts: Dict[str, float],
                   symbol: str) -> pd.DataFrame:
    if len(frame) == 0:
        return frame
    keys = frame["date"].dt.strftime("%Y-%m-%d").tolist()
    missing = [d for d in keys if d not in amounts]
    if missing:
        raise RuntimeError(
            "amount missing for %d/%d new price dates (first: %s); refusing to estimate"
            % (len(missing), len(keys), missing[0])
        )
    out = frame.copy()
    out["amount"] = [float(amounts[d]) for d in keys]
    bad = out[(out["volume"] > 0) & (out["amount"] <= 0)]
    if len(bad):
        raise RuntimeError(
            "amount <= 0 on %d new rows with volume > 0 (first: %s); refusing to backfill"
            % (len(bad), pd.Timestamp(bad["date"].iloc[0]).date())
        )
    return out


def _validate_price_frame(frame: pd.DataFrame, symbol: str, label: str) -> None:
    if len(frame) == 0:
        return
    need = ["date", "open", "high", "low", "close", "volume", "amount"]
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise RuntimeError("%s %s: missing columns %s" % (symbol, label, missing))
    vals = frame[["open", "high", "low", "close", "volume", "amount"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if vals.isna().any().any():
        raise RuntimeError("%s %s: NaN price/volume/amount row" % (symbol, label))
    bad = (
        (frame["high"] < frame[["open", "close"]].max(axis=1))
        | (frame["low"] > frame[["open", "close"]].min(axis=1))
        | (frame["high"] < frame["low"])
    )
    if bool(bad.any()):
        raise RuntimeError("%s %s: invalid OHLC on %d rows" % (symbol, label, int(bad.sum())))
    if frame["date"].duplicated().any():
        raise RuntimeError("%s %s: duplicate dates" % (symbol, label))


def _revision_conflict(existing: pd.DataFrame, new: pd.DataFrame, symbol: str) -> None:
    if len(existing) == 0 or len(new) == 0:
        return
    cutoff = pd.Timestamp(new["date"].min()) - pd.Timedelta(days=LOOKBACK_DAYS)
    overlap = existing[existing["date"] >= cutoff][["date", "close"]].copy()
    if len(overlap) == 0:
        return
    joined = new[["date", "close"]].merge(overlap, on="date", suffixes=("_new", "_old"))
    bad: List[Dict[str, Any]] = []
    for _, row in joined.iterrows():
        old = float(row["close_old"])
        nw = float(row["close_new"])
        tol = max(PRICE_TOLERANCE_ABS, abs(old) * PRICE_TOLERANCE_REL)
        if abs(nw - old) > tol:
            bad.append({"date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                        "old": old, "new": nw})
    if bad:
        sample = bad[0]
        raise RevisionConflict(
            "%s: provider changed %d overlapping close(s); first %s old=%.6f new=%.6f. "
            "Refusing to splice (full re-fetch/review required)."
            % (symbol, len(bad), sample["date"], sample["old"], sample["new"])
        )


def merge_increment(existing: pd.DataFrame, new: pd.DataFrame, symbol: str,
                    target: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Append only new bars and prove the old prefix did not change."""
    if len(existing) == 0:
        raise RuntimeError("%s: empty existing cache" % symbol)
    _validate_price_frame(existing, symbol, "existing")
    _validate_price_frame(new, symbol, "new")
    _revision_conflict(existing, new, symbol)
    old_last = pd.Timestamp(existing["date"].max())
    if target is not None:
        target_ts = pd.Timestamp(target).normalize()
        if (new["date"] > target_ts).any():
            raise RuntimeError("%s: new rows extend past target %s" % (symbol, target))
    added = new[new["date"] > old_last].copy()
    if len(added) == 0:
        return existing.copy(), added
    for col in PRICE_COLUMNS:
        if col not in added.columns:
            added[col] = 0.0
    old_dates = set(existing["date"].tolist())
    if any(d in old_dates for d in added["date"].tolist()):
        raise RuntimeError("%s: attempted to overwrite an existing bar" % symbol)
    combined = pd.concat([existing[PRICE_COLUMNS], added[PRICE_COLUMNS]], ignore_index=True)
    combined = (combined.sort_values("date").drop_duplicates("date", keep="last")
                .reset_index(drop=True))
    if len(combined) != len(existing) + len(added):
        raise RuntimeError("%s: row-count mismatch after append" % symbol)
    prefix = combined.iloc[: len(existing)].reset_index(drop=True)
    if not prefix.equals(existing[PRICE_COLUMNS].reset_index(drop=True)):
        raise RuntimeError("%s: existing prefix changed during append" % symbol)
    prev_close = combined["close"].shift(1)
    new_mask = combined["date"] > old_last
    pct = (combined["close"] / prev_close - 1.0) * 100.0
    combined.loc[new_mask, "pct_chg"] = pct[new_mask].fillna(0.0).round(4)
    return combined, added.reset_index(drop=True)


_UNDECLARED_HINT = (
    "cache meta 未声明 volume_unit，拒绝猜测量纲；"
    "请先运行 scripts/clean_volume_units.py --apply"
)


def _declared_volume(view: CacheView, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Return the declared volume conversion; fail closed when it is missing.

    The cache itself is the source of truth for its historical unit, so the
    declaration is persisted in the meta file and never re-inferred from the
    data at runtime.
    """
    decl = volume_units.declared_unit(meta)
    if not decl["declared"]:
        raise RuntimeError("%s（%s，unit=%r）" % (_UNDECLARED_HINT, view.label, decl.get("unit")))
    return decl


def _append_factor(decl: Dict[str, Any]) -> float:
    """Provider-side shares -> stored unit multiplier (inverse of stored->shares)."""
    return 1.0 / float(decl["multiplier"])


def _audit_view(view: CacheView, target: str,
                now: Optional[datetime] = None) -> Dict[str, Any]:
    frame = qm._read_cache(view.csv_path)
    if "amount" not in frame.columns:
        frame = frame.assign(amount=0.0)
    meta = _read_json(view.meta_path)
    decl = volume_units.declared_unit(meta)
    out: Dict[str, Any] = {
        "symbol": view.symbol, "adjust": view.adjust,
        "csv_path": str(view.csv_path), "meta_path": str(view.meta_path),
        "rows": int(len(frame)), "first": None, "last": None, "sha1_10": None,
        "data_ref": None, "pit_ok": False, "pit_strict": False,
        "adjustment_lookahead": bool(view.adjust == "qfq"),
        "lookahead_rows": None, "duplicate_dates": None, "bad_ohlc_rows": None,
        "zero_volume_days": None, "amount_available": False, "amount_coverage": None,
        "volume_unit": None, "volume_unit_factor": None,
        "verify": {"ok": False, "reason": "empty or unreadable cache"},
        "meta_sha_ok": None, "target": target, "checked_at": _now_iso(now),
    }
    if len(frame) == 0:
        return out
    first = pd.Timestamp(frame["date"].min()).normalize()
    last = pd.Timestamp(frame["date"].max()).normalize()
    target_ts = pd.Timestamp(target).normalize()
    sha = qm._frame_sha(frame)
    ref = qm._make_ref(view.symbol, view.adjust, first.strftime("%Y-%m-%d"),
                       target_ts.strftime("%Y-%m-%d"), sha)
    amount = frame["amount"].fillna(0)
    bad_ohlc = (
        (frame["high"] < frame[["open", "close"]].max(axis=1))
        | (frame["low"] > frame[["open", "close"]].min(axis=1))
        | (frame["high"] < frame["low"])
    )
    meta_sha = str(meta.get("sha1") or "")
    full_sha = hashlib.sha1(frame.to_csv(index=False).encode("utf-8")).hexdigest()
    out.update({
        "first": first.strftime("%Y-%m-%d"), "last": last.strftime("%Y-%m-%d"),
        "sha1_10": sha, "data_ref": ref,
        "pit_ok": bool(last <= target_ts),
        "pit_strict": bool(view.adjust == "none" and last <= target_ts),
        "lookahead_rows": int((frame["date"] > target_ts).sum()),
        "duplicate_dates": int(frame["date"].duplicated().sum()),
        "bad_ohlc_rows": int(bad_ohlc.sum()),
        "zero_volume_days": int((frame["volume"].fillna(0) <= 0).sum()),
        "amount_available": bool((amount > 0).any()),
        "amount_coverage": round(float((amount > 0).mean()), 4),
        "volume_unit": decl["unit"] if decl["declared"] else None,
        "volume_unit_factor": decl["factor"] if decl["declared"] else None,
        "volume_unit_policy": decl["policy"],
        "verify": verify_ref(ref, view.adjust),
        "meta_sha_ok": (None if not meta_sha else bool(meta_sha == full_sha)),
    })
    return out


def _meta_for_update(view: CacheView, old_meta: Dict[str, Any],
                     combined: pd.DataFrame, info: Dict[str, Any],
                     added: pd.DataFrame, target: str,
                     now: Optional[datetime],
                     volume_unit: str = volume_units.UNIT_SHARES,
                     volume_unit_factor: float = 1.0) -> Dict[str, Any]:
    extra = dict(old_meta)
    for key in ("rows", "first", "last", "sha1", "updated_at", "sha1_10"):
        extra.pop(key, None)
    first = pd.Timestamp(combined["date"].min()).strftime("%Y-%m-%d")
    price_source = str(info.get("price_source") or old_meta.get("price_source") or "")
    amount_source = str(info.get("amount_source") or old_meta.get("amount_source") or iw.AMOUNT_SOURCE)
    amount_source_url = str(info.get("amount_source_url") or old_meta.get("amount_source_url") or iw.SOHU_HIS)
    amount_available = bool((combined["amount"].fillna(0) > 0).any())
    actions = list(old_meta.get("corporate_actions") or [])
    seen = {json.dumps(a, ensure_ascii=False, sort_keys=True)
            for a in actions if isinstance(a, dict)}
    for action in info.get("corporate_actions") or []:
        key = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            actions.append(action)
            seen.add(key)
    extra.update({
        "symbol": view.symbol, "adjust": view.adjust,
        "name": old_meta.get("name") or view.symbol,
        "source": "%s + %s" % (price_source, amount_source),
        "price_source": price_source,
        "price_source_url": info.get("price_source_url") or old_meta.get("price_source_url"),
        "amount_source": amount_source, "amount_source_url": amount_source_url,
        "amount_unit": "CNY", "volume_unit": str(volume_unit),
        "volume_unit_factor": float(volume_unit_factor),
        "qfq_equivalent": bool(view.adjust == "qfq" and info.get("qfq_equivalent", False)),
        "unadjusted": bool(view.adjust == "none"),
        "amount_available": amount_available,
        "amount_coverage": round(float((combined["amount"].fillna(0) > 0).mean()), 4),
        "requested_window": [first, target],
        "corporate_actions": actions,
        "fetched_at": old_meta.get("fetched_at") or _now_iso(now),
        "last_incremental_at": _now_iso(now),
        "last_incremental_added_rows": int(len(added)),
        "last_incremental_window": [
            pd.Timestamp(added["date"].min()).strftime("%Y-%m-%d"),
            pd.Timestamp(added["date"].max()).strftime("%Y-%m-%d"),
        ],
        "sha1_10": qm._frame_sha(combined),
    })
    if view.adjust == "qfq" and not extra.get("adjust_note"):
        extra["adjust_note"] = (
            "Tencent forward-adjusted (qfq); factors are a fetch-time snapshot. "
            "A changed historical close is a revision conflict, never silently overwritten."
        )
    if view.adjust == "none" and not extra.get("adjust_note"):
        extra["adjust_note"] = (
            "Raw unadjusted close. Splits/dividends are NOT adjusted; this is the "
            "strict PIT view for backtests."
        )
    return extra


def _restore_bytes(path: Path, data: Optional[bytes]) -> None:
    if data is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    tmp = path.with_name(path.name + ".restore.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write(view: CacheView, combined: pd.DataFrame, extra: Dict[str, Any],
                  expected_sha: str) -> None:
    csv_path, meta_path = view.csv_path, view.meta_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    old_csv = csv_path.read_bytes() if csv_path.exists() else None
    old_meta = meta_path.read_bytes() if meta_path.exists() else None
    try:
        qm._write_cache(tmp_csv, tmp_meta, combined, extra)
        if qm._frame_sha(qm._read_cache(tmp_csv)) != expected_sha:
            raise RuntimeError("temporary cache sha mismatch")
        os.replace(tmp_meta, meta_path)
        os.replace(tmp_csv, csv_path)
        if qm._frame_sha(qm._read_cache(csv_path)) != expected_sha:
            raise RuntimeError("post-write cache sha mismatch")
    except Exception:
        _restore_bytes(csv_path, old_csv)
        _restore_bytes(meta_path, old_meta)
        raise
    finally:
        for p in (tmp_csv, tmp_meta):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def _mark_delay(result: Dict[str, Any]) -> None:
    latest = result.get("new_last") or result.get("old_last")
    result["latest_available"] = latest
    result["delayed"] = bool(latest and str(latest) < str(result.get("target") or ""))
    result["error_class"] = classify_error(result.get("status"), result.get("error"))


def update_view(view: CacheView, target: str, now: Optional[datetime] = None,
                fetch_prices: Optional[PriceFetcher] = None,
                fetch_amount: Optional[AmountFetcher] = None,
                require_last: Optional[str] = None) -> Dict[str, Any]:
    """Incrementally update one cache view. Never raises for this view."""
    custom_price_fetcher = fetch_prices is not None
    fetch_prices = fetch_prices or _fetch_prices
    fetch_amount = fetch_amount or _fetch_amount
    result: Dict[str, Any] = {
        "symbol": view.symbol, "adjust": view.adjust, "status": "failed",
        "old_last": None, "new_last": None, "added_rows": 0,
        "old_sha1_10": None, "new_sha1_10": None, "data_ref": None,
        "volume_factor": 1.0, "volume_unit": None, "error": None,
        "error_class": "success", "target": target,
    }
    try:
        existing = qm._read_cache(view.csv_path)
        if len(existing) == 0:
            raise RuntimeError("empty cache")
        result["old_last"] = pd.Timestamp(existing["date"].max()).strftime("%Y-%m-%d")
        result["old_sha1_10"] = qm._frame_sha(existing)
        meta = _read_json(view.meta_path)
        decl = _declared_volume(view, meta)
        result["volume_unit"] = decl["unit"]
        result["volume_unit_factor"] = decl["factor"]
        old_full = hashlib.sha1(existing.to_csv(index=False).encode("utf-8")).hexdigest()
        if meta.get("sha1") and str(meta["sha1"]) != old_full:
            raise RuntimeError(
                "cache/meta sha mismatch before update; refusing to append to a corrupt cache"
            )
        target_ts = pd.Timestamp(target).normalize()
        old_last = pd.Timestamp(existing["date"].max()).normalize()
        if old_last >= target_ts:
            audit = _audit_view(view, target, now)
            result.update({"status": "already_latest", "new_last": audit.get("last"),
                           "new_sha1_10": audit.get("sha1_10"),
                           "data_ref": audit.get("data_ref"), "audit": audit})
            _mark_delay(result)
            return result

        probe_start = (old_last - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        allow_raw = bool(view.adjust == "qfq" and meta.get("qfq_equivalent", False))
        if custom_price_fetcher:
            prices, info = fetch_prices(view.symbol, probe_start, target, view.adjust)
        else:
            prices, info = fetch_prices(
                view.symbol, probe_start, target, view.adjust,
                require_last=require_last or target,
            )
        if prices is None:
            prices = pd.DataFrame()
        if view.adjust == "qfq" and len(prices):
            mode = str((info or {}).get("mode") or "")
            if mode != "qfq" and not allow_raw:
                raise RuntimeError(
                    "Tencent returned no qfqday for a strict qfq cache; refusing to splice raw prices"
                )
        if len(prices) == 0:
            audit = _audit_view(view, target, now)
            result.update({"status": "no_new_bar", "new_last": audit.get("last"),
                           "new_sha1_10": audit.get("sha1_10"),
                           "data_ref": audit.get("data_ref"), "audit": audit})
            _mark_delay(result)
            return result

        # Check the full probe window before dropping overlap rows: a provider
        # revision of an old close must fail even when there is no new bar yet.
        _revision_conflict(existing, prices, view.symbol)
        new_dates = prices[prices["date"] > old_last]
        if len(new_dates) == 0:
            audit = _audit_view(view, target, now)
            result.update({"status": "no_new_bar", "new_last": audit.get("last"),
                           "new_sha1_10": audit.get("sha1_10"),
                           "data_ref": audit.get("data_ref"), "audit": audit})
            _mark_delay(result)
            return result

        append_factor = _append_factor(decl)
        result["volume_factor"] = append_factor
        if append_factor != 1.0:
            # Keep the appended bars in the cache's declared unit; old rows must
            # not be rewritten just because the provider side is shares.
            new_dates = new_dates.copy()
            new_dates["volume"] = pd.to_numeric(
                new_dates["volume"], errors="coerce"
            ) * append_factor
        amount_start = pd.Timestamp(new_dates["date"].min()).strftime("%Y-%m-%d")
        if info.get("amount_embedded") and "amount" in new_dates.columns:
            # V3.0: the official API returns turnover in the same payload as the
            # bars.  Do not immediately ask Sohu/AkShare/Eastmoney for the same
            # dates; that path is routinely rate-limited and used to throw away
            # a perfectly good official response.
            new = new_dates.copy()
            new["amount"] = pd.to_numeric(new["amount"], errors="coerce")
            bad_amount = new[
                (pd.to_numeric(new["volume"], errors="coerce") > 0)
                & (~(new["amount"] > 0))
            ]
            if len(bad_amount):
                raise RuntimeError(
                    "official turnover missing on %d/%d new rows (first: %s); "
                    "refusing to estimate"
                    % (len(bad_amount), len(new),
                       pd.Timestamp(bad_amount["date"].iloc[0]).date())
                )
        else:
            amounts = fetch_amount(view.symbol, amount_start, target)
            new = _attach_amount(new_dates, amounts, view.symbol)
        _validate_price_frame(new, view.symbol, "new")
        combined, added = merge_increment(existing, new, view.symbol, target)
        if len(added) == 0:
            audit = _audit_view(view, target, now)
            result.update({"status": "no_new_bar", "new_last": audit.get("last"),
                           "new_sha1_10": audit.get("sha1_10"),
                           "data_ref": audit.get("data_ref"), "audit": audit})
            _mark_delay(result)
            return result
        expected_sha = qm._frame_sha(combined)
        meta_info = dict(info or {})
        if info.get("amount_embedded"):
            meta_info["amount_source"] = info.get("source_label") or "官方API"
            meta_info["amount_source_url"] = "https://fuyao.aicubes.cn"
        else:
            amount_source = str(getattr(amounts, "source", "") or "")
            if amount_source:
                meta_info["amount_source"] = amount_source
                meta_info["amount_source_url"] = {
                    "sohu": iw.SOHU_HIS,
                    "eastmoney": "https://push2his.eastmoney.com/api/qt/stock/kline/get",
                    "akshare": "https://akshare.akfamily.xyz/",
                    "hithink": "https://fuyao.aicubes.cn",
                }.get(amount_source, "")
        extra = _meta_for_update(view, meta, combined, meta_info, added, target, now,
                                 volume_unit=decl["unit"],
                                 volume_unit_factor=decl["factor"])
        try:
            with cache_guard.symbol_lock(view.symbol,
                                         cache_dir=view.csv_path.parent):
                _atomic_write(view, combined, extra, expected_sha)
                audit = _audit_view(view, target, now)
        except cache_guard.CacheBusyError as exc:
            result["status"] = "busy"
            result["error"] = str(exc) or cache_guard.BUSY_MESSAGE
            _mark_delay(result)
            return result
        if not audit.get("verify", {}).get("ok"):
            raise RuntimeError("post-write ref verification failed: %s" % audit.get("verify"))
        result.update({
            "status": "updated", "new_last": audit.get("last"),
            "added_rows": int(len(added)), "new_sha1_10": audit.get("sha1_10"),
            "data_ref": audit.get("data_ref"), "audit": audit,
            "added_dates": [pd.Timestamp(d).strftime("%Y-%m-%d")
                            for d in added["date"].tolist()],
        })
    except Exception as exc:  # noqa: BLE001 - per-view isolation is the contract
        result["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:500])
        try:
            result["audit"] = _audit_view(view, target, now)
            result["new_last"] = result["audit"].get("last")
        except Exception as audit_exc:  # noqa: BLE001 - keep the primary error visible
            result["audit_error"] = "%s: %s" % (type(audit_exc).__name__, audit_exc)
    _mark_delay(result)
    return result


def _group_by_symbol(results: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by.setdefault(str(r["symbol"]), []).append(r)
    return by


def _symbol_summary(results: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    by = _group_by_symbol(results)
    out = {"success": [], "partial": [], "failed": []}
    for symbol, rows in by.items():
        ok = all(r["status"] in _OK_STATUSES for r in rows)
        bad = all(r["status"] == "failed" for r in rows)
        if ok:
            out["success"].append(symbol)
        elif bad:
            out["failed"].append(symbol)
        else:
            out["partial"].append(symbol)
    return out


def _short_error(err: Optional[str]) -> str:
    if not err:
        return "unknown"
    part = err.split(": ", 1)
    return (part[1] if len(part) > 1 else part[0])[:160]


def _summarize(target: TargetInfo, results: Sequence[Dict[str, Any]],
               views: Sequence[CacheView]) -> Dict[str, Any]:
    groups = _symbol_summary(results)
    failures = [
        {"symbol": r["symbol"], "adjust": r["adjust"], "status": r["status"],
         "error": r.get("error")}
        for r in results if r["status"] == "failed"
    ]
    updated = [r for r in results if r["status"] == "updated"]
    already = [r for r in results if r["status"] == "already_latest"]
    no_new = [r for r in results if r["status"] == "no_new_bar"]
    all_aligned = bool(results) and not failures and all(
        (r.get("new_last") or "") >= target.date for r in results
    )
    latest_values = [
        str(r.get("new_last") or r.get("old_last") or "")
        for r in results if (r.get("new_last") or r.get("old_last"))
    ]
    latest_available = max(latest_values) if latest_values else target.date
    delayed_views = sum(
        1 for r in results
        if str(r.get("new_last") or r.get("old_last") or "") < target.date
    )
    reason = "；".join(
        "%s/%s: %s" % (f["symbol"], f["adjust"], _short_error(f.get("error")))
        for f in failures[:6]
    ) or "全部成功"
    class_by_symbol: Dict[str, str] = {}
    for symbol, rows in _group_by_symbol(results).items():
        symbol_classes = [str(r.get("error_class") or "other") for r in rows]
        non_success = [c for c in symbol_classes if c != "success"]
        class_by_symbol[symbol] = non_success[0] if non_success else "success"
    error_classes = {"rate_limited": 0, "delisted_or_no_data": 0, "other": 0}
    for symbol_class in class_by_symbol.values():
        if symbol_class in error_classes:
            error_classes[symbol_class] += 1
    resumed = sum(1 for r in results if r.get("resumed"))
    skipped_resume = [r for r in results if r["status"] == "skipped_resume"]
    brief = "成功更新 %d 只，失败 %d 只（%s）" % (
        len(groups["success"]), len(groups["failed"]), reason)
    if groups["partial"]:
        brief += "；部分成功 %d 只" % len(groups["partial"])
    if resumed:
        brief += "；断点续传跳过已成功视图 %d 个" % resumed
    if error_classes["rate_limited"] or error_classes["delisted_or_no_data"]:
        brief += "；接口限流 %d 只 / 退市或无数据 %d 只" % (
            error_classes["rate_limited"], error_classes["delisted_or_no_data"])
    return {
        "brief": brief, "success": len(groups["success"]),
        "partial": len(groups["partial"]), "failed": len(groups["failed"]),
        "success_symbols": groups["success"], "partial_symbols": groups["partial"],
        "failed_symbols": groups["failed"], "views": len(views),
        "updated_views": len(updated), "already_latest_views": len(already),
        "no_new_bar_views": len(no_new),
        "skipped_resume_views": len(skipped_resume),
        "resumed_views": resumed,
        "error_classes": error_classes,
        "class_by_symbol": class_by_symbol,
        "added_rows": int(sum(int(r.get("added_rows") or 0) for r in results)),
        "failures": failures, "all_aligned": all_aligned,
        "latest_available": latest_available,
        "delayed": bool(latest_available < target.date),
        "delayed_views": delayed_views,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(1, 1000):
        candidate = path.with_name("%s_%d%s" % (stem, i, suffix))
        if not candidate.exists():
            return candidate
    raise RuntimeError("cannot allocate report filename")


def _render_markdown(result: Dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        "# 数据增量更新与 PIT 校验报告", "",
        "- 生成时间：%s" % result["generated_at"],
        "- 目标交易日：**%s**（来源：%s；完成判定截止：%s）" % (
            result["target_date"], result["target_source"], result["cutoff"]),
        "- 目标探测：%s" % (
            "命令显式指定（未联网探测基准）" if result["target_source"] == "explicit"
            else (result.get("target_probe_error") or "benchmark 510300 最近已完成日线")),
        "- 交易时段：**%s**；%s" % (result.get("session_phase", "-"),
                                    result.get("session_note", "")),
        "- 实际最新可用：**%s**；延迟视图：%d" % (
            result.get("latest_available", result["target_date"]),
            int(result.get("delayed_views") or 0)),
        "- 范围：%d 个缓存视图（qfq + none）" % s["views"],
        "- 简报：**%s**" % s["brief"], "",
    ]
    if result.get("delayed"):
        lines += [
            "> ⚠️ 数据源尚未生成目标交易日 %s 的日线，当前最新可用为 %s；"
            "系统未用合成数据、未静默回退。" % (
                result["target_date"], result.get("latest_available")),
            "",
        ]
    lines += [
        "## PIT 结论", "",
        "- 所有读取/增量拼接均按目标交易日截断，未来 bar 数见下表 lookahead。",
        "- none 视图是严格 PIT；qfq 仅展示，pit_strict=false 是预期行为。",
        "- 每个视图写入后都重算 sha1，并用 data_ref 窗口重算校验。", "",
        "## 逐视图结果", "",
        "| 标的 | 视图 | 状态 | 错误分类 | 旧末根 | 新末根 | 新增 | 行数 | 量纲 | PIT | 严格 | lookahead | 校验 | sha1(10) |",
        "|---|---|---|---|---|---|---:|---:|---|---|---|---|---:|---|---|",
    ]
    refs: List[str] = []
    for r in result["views"]:
        a = r.get("audit") or {}
        lines.append("| %s | %s | %s | %s | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["symbol"], r["adjust"], r["status"], r.get("error_class") or "-",
            r.get("old_last") or "-",
            r.get("new_last") or "-", int(r.get("added_rows") or 0), a.get("rows", "-"),
            a.get("volume_unit") or "-",
            "PASS" if a.get("pit_ok") else "FAIL",
            "PASS" if a.get("pit_strict") else "N/A",
            a.get("lookahead_rows", "-"),
            "PASS" if (a.get("verify") or {}).get("ok") else "FAIL",
            a.get("sha1_10") or "-"))
        if r.get("data_ref"):
            refs.append("- %s/%s：%s" % (r["symbol"], r["adjust"], r["data_ref"]))
    lines += ["", "### data_ref", ""] + (refs or ["- 无。"])
    lines += ["", "## 失败明细", ""]
    if s["failures"]:
        for f in s["failures"]:
            lines.append("- %s/%s：%s" % (f["symbol"], f["adjust"],
                                           f.get("error") or "unknown"))
    else:
        lines.append("- 无。")
    lines += [
        "", "## 参数与复现", "",
        "- 增量窗口：从旧末根前 %d 个日历日开始重叠校验，只追加旧末根之后的 bar。" % LOOKBACK_DAYS,
        "- 价格源：腾讯 fqkline（有 qfqday 时）或 kline raw；成交额源：Sohu hisHq（万元 × 10000）。",
        "- 重叠容差：绝对 %.3f 元或相对 %.3f%%；任一根旧 close 被改动即拒绝拼接。" % (
            PRICE_TOLERANCE_ABS, PRICE_TOLERANCE_REL * 100),
        "- 复现：python scripts\\update_all_data.py --target %s" % result["target_date"],
        "- 安全：不接实盘、不接 QMT、不采购；只改本地 data/cache，失败不降级。",
    ]
    return "\n".join(lines) + "\n"


def _write_report(result: Dict[str, Any], report_dir: Optional[Path] = None) -> Dict[str, str]:
    out_dir = Path(report_dir or REPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = _unique_path(out_dir / ("data_update_%s.json" % stamp))
    md_path = _unique_path(out_dir / ("DATA_UPDATE_%s.md" % stamp))
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                    default=_json_default), encoding="utf-8")
    md_text = _render_markdown(result)
    md_path.write_text(md_text, encoding="utf-8")
    latest_json = out_dir / "data_update_latest.json"
    latest_md = out_dir / "DATA_UPDATE_LATEST.md"
    latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path),
            "latest_json": str(latest_json), "latest_markdown": str(latest_md)}


def _resume_result(view: CacheView, target: str,
                   state: Dict[str, Any],
                   now: Optional[datetime]) -> Optional[Dict[str, Any]]:
    """Return a skipped_resume result when the ledger proves this view is done.

    The ledger is only trusted when it belongs to the same target session, the
    recorded status was a success, the cache meta full sha and the frame sha1(10)
    both still match, and the cache last bar is not older than the target.
    """
    entries = state.get("views")
    entry = entries.get(view.label) if isinstance(entries, dict) else None
    if not isinstance(entry, dict):
        return None
    if str(entry.get("status") or "") not in _OK_STATUSES:
        return None
    new_last = str(entry.get("new_last") or "")
    if not new_last or new_last < str(target):
        return None
    meta = _read_json(view.meta_path)
    if not meta or str(meta.get("sha1") or "") != str(entry.get("meta_sha1") or ""):
        return None
    try:
        frame = qm._read_cache(view.csv_path)
    except Exception:  # noqa: BLE001 - an unreadable cache is simply not resumable
        return None
    if len(frame) == 0:
        return None
    sha = qm._frame_sha(frame)
    if sha != str(entry.get("new_sha1_10") or ""):
        return None
    if pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d") != new_last:
        return None
    first = pd.Timestamp(frame["date"].min()).strftime("%Y-%m-%d")
    decl = volume_units.declared_unit(meta)
    result: Dict[str, Any] = {
        "symbol": view.symbol, "adjust": view.adjust, "status": "skipped_resume",
        "old_last": new_last, "new_last": new_last, "added_rows": 0,
        "old_sha1_10": sha, "new_sha1_10": sha, "data_ref": None,
        "volume_factor": 1.0,
        "volume_unit": decl["unit"] if decl["declared"] else None,
        "volume_unit_factor": decl["factor"] if decl["declared"] else None,
        "resumed": True, "error": None, "error_class": "success", "target": target,
        "audit": {
            "symbol": view.symbol, "adjust": view.adjust, "rows": int(len(frame)),
            "first": first, "last": new_last, "sha1_10": sha, "pit_ok": True,
            "volume_unit": decl["unit"] if decl["declared"] else None,
            "verify": {"ok": True, "policy": "resumed_from_state"},
        },
    }
    _mark_delay(result)
    return result


def _save_update_state(target_info: TargetInfo, results: Sequence[Dict[str, Any]],
                       views: Sequence[CacheView],
                       now: Optional[datetime]) -> Dict[str, Any]:
    """Persist the resume ledger atomically; a failure never aborts the update."""
    path = state_path()
    by_label = {v.label: v for v in views}
    entries: Dict[str, Dict[str, Any]] = {}
    for r in results:
        view = by_label.get("%s/%s" % (r["symbol"], r["adjust"]))
        meta = _read_json(view.meta_path) if view is not None else {}
        entries["%s/%s" % (r["symbol"], r["adjust"])] = {
            "status": r.get("status"),
            "error_class": r.get("error_class"),
            "new_last": r.get("new_last"),
            "new_sha1_10": r.get("new_sha1_10"),
            "meta_sha1": meta.get("sha1"),
            "added_rows": int(r.get("added_rows") or 0),
            "recorded_at": _now_iso(now),
        }
    payload = {
        "version": UPDATE_STATE_VERSION,
        "target_date": target_info.date,
        "target_source": target_info.source,
        "generated_at": _now_iso(now),
        "views": entries,
    }
    _atomic_write_json(path, payload)
    return {"path": str(path), "saved": True,
            "resumed_views": int(sum(1 for r in results if r.get("resumed")))}


def update_all(
    target: Optional[str] = None,
    now: Optional[datetime] = None,
    symbols: Optional[Sequence[str]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    fetch_prices: Optional[PriceFetcher] = None,
    fetch_amount: Optional[AmountFetcher] = None,
    benchmark_last: Optional[Callable[[date], str]] = None,
    report_dir: Optional[Path] = None,
    write_report_files: bool = True,
    calendar_last: Optional[Callable[[str, str], Optional[str]]] = None,
    resume: bool = True,
    sync_duckdb: bool = False,
) -> Dict[str, Any]:
    """Update every discovered qfq/none view; isolate each failure.

    resume=True reads data/cache/update_state.json and skips a view whose
    recorded success still matches the cache on disk for the same target date.
    """
    started = now or datetime.now()
    views = discover_views(symbols)
    total = len(views)
    if calendar_last is None and fetch_prices is None:
        calendar_last = _official_last_session
    target_info = resolve_target(now=started, target=target,
                                 benchmark_last=benchmark_last, views=views,
                                 calendar_last=calendar_last)
    phase = market_phase(started)
    if progress_callback:
        progress_callback(0, total, "-", "-",
                          "目标交易日 %s（%s）" % (target_info.date, phase["phase"]))
    results: List[Dict[str, Any]] = []
    require_last = target_info.date if fetch_prices is None else None
    state = _load_update_state() if resume else {}
    same_target = bool(state) and str(state.get("target_date") or "") == target_info.date
    for i, view in enumerate(views, 1):
        if progress_callback:
            progress_callback(i - 1, total, view.symbol, view.adjust, "拉取增量…")
        result = _resume_result(view, target_info.date, state, started) if same_target else None
        if result is None:
            result = update_view(view, target_info.date, now=started,
                                 fetch_prices=fetch_prices, fetch_amount=fetch_amount,
                                 require_last=require_last)
        results.append(result)
        if progress_callback:
            progress_callback(i, total, view.symbol, view.adjust,
                              result.get("error") or result["status"])
    summary = _summarize(target_info, results, views)
    # Even a partial update can advance one cache; never let the UI keep an
    # old "latest day" memo after this function returns.
    invalidate_latest_trade_date()
    try:
        state_info = _save_update_state(target_info, results, views, started)
    except Exception as exc:  # noqa: BLE001 - the ledger is an optimization, not the update
        state_info = {"path": str(state_path()), "saved": False,
                      "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
    out: Dict[str, Any] = {
        "version": "V6.0", "generated_at": _now_iso(started),
        "target_date": target_info.date, "target_source": target_info.source,
        "target_probe_error": target_info.probe_error,
        "cutoff": target_info.cutoff, "cache_dir": str(qm.CACHE_DIR),
        "session_phase": phase["phase"], "session_note": phase["note"],
        "session_now": phase["now"],
        "latest_available": summary["latest_available"],
        "delayed": summary["delayed"],
        "delayed_views": summary["delayed_views"],
        "params": {
            "benchmark": TARGET_BENCHMARK, "lookback_days": LOOKBACK_DAYS,
            "price_tolerance_abs": PRICE_TOLERANCE_ABS,
            "price_tolerance_rel": PRICE_TOLERANCE_REL,
            "price_source": "tencent qfq/raw",
            "amount_source": iw.AMOUNT_SOURCE,
            "volume_unit": "per-view declared in cache meta (volume_unit/volume_unit_factor)",
            "amount_unit": "CNY",
        },
        "views": results, "summary": summary, "update_state": state_info,
    }
    if sync_duckdb:
        changed_etfs = [
            r["symbol"] for r in results
            if r.get("status") == "updated"
            and str(r.get("symbol") or "").startswith(("5", "15", "16", "18"))
        ]
        if changed_etfs:
            try:
                from workbench.core import market_dump

                out["etf_duckdb_sync"] = market_dump.sync_cache_views(changed_etfs)
            except Exception as exc:  # noqa: BLE001 - DuckDB is an acceleration layer
                out["etf_duckdb_sync"] = {
                    "ok": False, "symbols": [],
                    "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                }
    if write_report_files:
        out["report_paths"] = _write_report(out, report_dir)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="V1.3 一键增量更新所有 qfq/none 缓存")
    ap.add_argument("--target", help="目标交易日 YYYY-MM-DD；默认用 510300 最近已完成日线判定")
    ap.add_argument("--symbols", help="只更新这些代码，逗号分隔")
    ap.add_argument("--report-dir", help="报告目录；默认 reports/")
    ap.add_argument("--no-report", action="store_true", help="只打印，不写报告文件")
    args = ap.parse_args(argv)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    report_dir = Path(args.report_dir) if args.report_dir else None

    def cb(done: int, total: int, symbol: str, adjust: str, stage: str) -> None:
        if symbol == "-":
            print("[目标] %s" % stage, flush=True)
            return
        print("[%02d/%02d] %s/%s %s" % (done, total, symbol, adjust, stage), flush=True)

    try:
        result = update_all(target=args.target, symbols=symbols,
                            progress_callback=cb, report_dir=report_dir,
                            write_report_files=not args.no_report)
    except Exception as exc:  # noqa: BLE001 - CLI reports instead of a traceback
        print("[错误] 更新未完成：%s: %s" % (type(exc).__name__, exc), flush=True)
        return 2

    print("", flush=True)
    print(result["summary"]["brief"], flush=True)
    print("目标交易日：%s（%s）" % (result["target_date"], result["target_source"]), flush=True)
    print("交易时段：%s；%s" % (result.get("session_phase"), result.get("session_note")), flush=True)
    if result.get("delayed"):
        print("WARN: 数据源尚未生成今日数据，当前最新可用为 %s" % result.get("latest_available"), flush=True)
    elif result.get("delayed_views"):
        print("部分视图延迟（%d 个），当前最新可用为 %s" % (
            result.get("delayed_views"), result.get("latest_available")), flush=True)
    for r in result["views"]:
        print("  %-6s %-4s %-13s 新增 %3d 根  %s -> %s" % (
            r["symbol"], r["adjust"], r["status"], int(r.get("added_rows") or 0),
            r.get("old_last") or "-", r.get("new_last") or "-"), flush=True)
        if r.get("error"):
            print("        错误：%s" % r["error"], flush=True)
    if result.get("report_paths"):
        print("报告：%s" % result["report_paths"]["markdown"], flush=True)
        print("JSON：%s" % result["report_paths"]["json"], flush=True)
    print("实盘开关：关闭；本次只更新本地数据缓存，不下单。", flush=True)
    return 1 if result["summary"]["failed"] or result["summary"]["partial"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
