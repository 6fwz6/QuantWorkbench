# -*- coding: utf-8 -*-
"""Add one symbol through the V2.3 multi-source failover layer.

The flow is:
    user code -> source pool (Tencent -> Sina -> Baostock -> AkShare)
              -> real turnover amount (K-line embedded -> Sohu -> AkShare -> Eastmoney)
              -> PIT audit
              -> atomic cache write (both qfq and none)
              -> sector classification
A failed fetch never writes a partial cache.  A forced refresh backs up the old
files in memory and restores them if the audit fails.
"""
from __future__ import annotations

from contextlib import contextmanager
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_mcp as qm  # noqa: E402
import import_watchlist as iw  # noqa: E402
from workbench.core import cache_guard  # noqa: E402
from workbench.core import data as data_core  # noqa: E402
from workbench.core import labels  # noqa: E402
from workbench.core import market_dump  # noqa: E402
from workbench.core import sector_classifier  # noqa: E402
from workbench.core.fetchers import pool  # noqa: E402
from workbench.core.fetchers.base import FetchMeta  # noqa: E402
from workbench.core.fetchers.config import ordered_sources  # noqa: E402
from workbench.core.fetchers.hithink_fetcher import HithinkFetcher  # noqa: E402
from workbench.core.fetchers.normalize import to_cache_frame  # noqa: E402

LOCAL_HISTORY_START = "2016-10-31"


class AddSymbolError(RuntimeError):
    """User-facing add-symbol failure; the caller shows it as red text."""

    def __init__(self, message: str, result: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.result = result or {}


def normalize_symbol(raw: str) -> str:
    """Accept 600519 / sh600519 / 600519.SH and return six digits."""
    text = str(raw or "").strip().upper()
    text = text.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
    if text.startswith(("SH", "SZ", "BJ")) and len(text) == 8:
        text = text[2:]
    if not re.fullmatch(r"\d{6}", text):
        raise ValueError("股票代码必须是 6 位数字，例如 600519 或 510300。")
    return text


def _cache_paths(symbol: str, adjust: str) -> Tuple[Path, Path]:
    csv_path, meta_path = qm._cache_paths(symbol, adjust)
    return Path(csv_path), Path(meta_path)


def _read_existing(symbol: str, adjust: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    csv_path, _ = _cache_paths(symbol, adjust)
    frame = qm._read_cache(csv_path)
    meta = dict(data_core.read_meta(symbol, adjust))
    return frame, meta


def _audit_cached(symbol: str, adjust: str, start: str = iw.START) -> Dict[str, Any]:
    csv_path, _ = _cache_paths(symbol, adjust)
    frame = qm._read_cache(csv_path)
    if len(frame) == 0:
        raise AddSymbolError("缓存为空：%s/%s" % (symbol, adjust))
    meta = dict(data_core.read_meta(symbol, adjust))
    meta["adjust"] = adjust
    last = pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d")
    return iw._audit_frame(symbol, frame, meta, end=last, start=start)


def _assert_force_covers(symbol: str, adjust: str,
                         frame: pd.DataFrame) -> None:
    """Refuse a force refresh that would shorten the existing history."""
    csv_path, _ = _cache_paths(symbol, adjust)
    if not csv_path.exists():
        return
    existing, _meta = _read_existing(symbol, adjust)
    if existing.empty:
        return
    old_first = pd.Timestamp(existing["date"].min())
    old_last = pd.Timestamp(existing["date"].max())
    new_first = pd.Timestamp(frame["date"].min())
    new_last = pd.Timestamp(frame["date"].max())
    if new_first > old_first or new_last < old_last:
        raise AddSymbolError(
            "拒绝写入 %s/%s：本次拉取 %s..%s 会缩短已有历史 %s..%s。"
            "请扩大拉取窗口或先手工备份，绝不用残缺数据覆盖旧缓存。"
            % (symbol, adjust,
               new_first.strftime("%Y-%m-%d"), new_last.strftime("%Y-%m-%d"),
               old_first.strftime("%Y-%m-%d"), old_last.strftime("%Y-%m-%d")))


def _quality(audit: Dict[str, Any]) -> str:
    try:
        return iw._status(audit)
    except Exception:
        return "不可用"


def _assert_audit(symbol: str, adjust: str, audit: Dict[str, Any]) -> None:
    if not audit.get("pit_ok") or int(audit.get("lookahead_rows") or 0) != 0:
        raise AddSymbolError("%s/%s PIT 审计失败：存在未来数据。" % (symbol, adjust))
    if not (audit.get("verify") or {}).get("ok"):
        raise AddSymbolError("%s/%s 缓存校验失败：sha 不匹配。" % (symbol, adjust))
    if not audit.get("amount_available"):
        raise AddSymbolError("%s/%s 成交额缺失，拒绝加入。" % (symbol, adjust))


def _import_end(now: Optional[datetime] = None) -> str:
    """Upper request bound only. The cache end is the last actual returned bar."""
    from workbench.core.data_update_v84 import _session_cutoff
    local = timezone(timedelta(hours=8))
    stamp = now.astimezone(local) if now is not None else datetime.now(local)
    return _session_cutoff(stamp).isoformat()


def _resolve_name(symbol: str, allow_network: bool = True) -> str:
    getters = [
        # labels.stock_name() checks DuckDB ticker_meta first.  data.symbol_name()
        # can return the bare code for a freshly materialised local cache, which
        # would make "[金融行业] 000776 - 000776" and mask the real name.
        lambda: labels.stock_name(symbol),
        lambda: data_core.symbol_name(symbol),
        lambda: (iw._cached_names([symbol]) or {}).get(symbol) or "",
    ]
    if allow_network:
        getters.extend([
            lambda: (iw.fetch_names([symbol]) or {}).get(symbol) or "",
            lambda: iw.fetch_tencent_name(symbol) or "",
        ])
    for getter in getters:
        try:
            value = str(getter() or "").strip()
        except Exception:
            value = ""
        if value and value != symbol:
            return value
    return symbol


def _amount_url(source: str) -> str:
    return {
        "sohu": "https://q.stock.sohu.com/hisHq",
        "akshare": "https://akshare.akfamily.xyz/",
        "eastmoney": "https://push2his.eastmoney.com/",
        "embedded": "",
    }.get(str(source), "")


def _view_info(symbol: str, adjust: str, name: str, meta, start: str,
               end: str) -> Dict[str, Any]:
    amount_label = meta.amount_source_label or meta.amount_source or "未记录"
    if adjust == "qfq":
        note = (
            "Multi-source forward-adjusted (qfq) snapshot: %s. Adjustment "
            "factors are a snapshot at fetch time, so a future dividend can "
            "revise historical prices; data_ref pins this exact snapshot."
            % meta.price_source
        )
    else:
        note = (
            "Raw unadjusted close from %s. Splits/dividends are NOT adjusted, "
            "so this is the strict-PIT series for backtests; qfq is display-only."
            % meta.price_source
        )
    return {
        "symbol": symbol,
        "adjust": adjust,
        "name": name,
        "source": "%s + %s" % (meta.price_source, amount_label),
        "price_source": meta.price_source,
        "price_source_url": meta.price_source_url,
        "amount_source": meta.amount_source or "embedded",
        "amount_source_label": meta.amount_source_label,
        "amount_source_url": _amount_url(meta.amount_source),
        "adjust_note": note,
        "qfq_equivalent": bool(meta.qfq_equivalent),
        "unadjusted": adjust == "none",
        "amount_available": True,
        "amount_unit": "CNY",
        "volume_unit": "shares",
        "requested_window": [start, end],
        "corporate_actions": [],
        "amount_rows_matched": int(meta.amount_rows_matched),
        "source_attempts": [a.as_dict() for a in meta.attempts],
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _write_view(symbol: str, adjust: str, name: str, frame: pd.DataFrame,
                meta, start: str, end: str, volume_scale: float = 100.0) -> Dict[str, Any]:
    csv_path, meta_path = _cache_paths(symbol, adjust)
    cache_frame = to_cache_frame(frame, volume_scale=volume_scale)
    info = _view_info(symbol, adjust, name, meta, start, end)
    qm._write_cache(csv_path, meta_path, cache_frame, info)
    return info


def _snapshot_paths(paths: List[Path]) -> Dict[Path, Optional[bytes]]:
    backup: Dict[Path, Optional[bytes]] = {}
    for path in paths:
        if path.is_symlink():
            raise AddSymbolError("行情文件路径异常，请先核对缓存。")
        try:
            backup[path] = path.read_bytes()
        except FileNotFoundError:
            backup[path] = None
        except OSError as exc:
            raise AddSymbolError("无法读取已有日线，请先核对文件权限。") from exc
    return backup


def _restore_paths(backup: Dict[Path, Optional[bytes]]) -> None:
    damaged = False
    for path, payload in backup.items():
        try:
            if payload is None:
                if path.exists():
                    path.unlink()
            else:
                path.write_bytes(payload)
        except OSError:
            damaged = True
    if damaged:
        raise CacheConflict("缓存恢复不完整，请检查磁盘和备份后再操作。")


class CacheConflict(AddSymbolError):
    """Abort the whole import, including fallback to a different provider."""


def _before_fetch(symbol):
    paths = [p for adj in ("none", "qfq") for p in _cache_paths(symbol, adj)]
    state = _snapshot_paths(paths)
    for adj in ("none", "qfq"):
        csv, meta = _cache_paths(symbol, adj)
        if (state[csv] is None) != (state[meta] is None):
            raise CacheConflict("日线文件与说明文件不成对，请检查备份。")
    return state


@contextmanager
def _write_pair(symbol, expected, paths):
    # Local-only critical section. An unsuccessful lock attempt must never
    # restore stale data over the work of the actual lock holder.
    directory = _cache_paths(symbol, "none")[0].parent
    try:
        with cache_guard.symbol_lock(symbol, cache_dir=directory):
            if _snapshot_paths(list(expected)) != expected:
                raise CacheConflict("获取行情期间缓存发生变化，未覆盖新记录。")
            try:
                yield
            except BaseException:
                _restore_paths({p:expected[p] for p in paths})
                raise
            finally:
                data_core.invalidate_latest_trade_date()
    except cache_guard.CacheBusyError as exc:
        raise CacheConflict(cache_guard.BUSY_MESSAGE) from exc


def _is_switch(meta, failed_sources: List[str]) -> bool:
    if failed_sources:
        return True
    enabled = [
        s.name for s in ordered_sources("daily")
        if s.enabled and not (s.name == "hithink" and not HithinkFetcher.configured())
    ]
    return bool(enabled and meta.source != enabled[0])


def _with_sector(payload: Dict[str, Any], symbol: str, name: str,
                 allow_network: bool = True) -> Dict[str, Any]:
    try:
        result = sector_classifier.classify_and_save(
            symbol, name=name, timeout=6.0, allow_network=allow_network)
    except Exception as exc:  # noqa: BLE001 - classification is auxiliary metadata
        result = {
            "symbol": symbol,
            "name": name or symbol,
            "asset_type": sector_classifier.asset_type_for(symbol, name),
            "raw_industry": "",
            "industry": sector_classifier.FALLBACK_STOCK_SECTOR,
            "market_sector": sector_classifier.FALLBACK_STOCK_SECTOR,
            "display_sector": sector_classifier.FALLBACK_STOCK_SECTOR,
            "theme": "",
            "concept": "",
            "confidence": "unclassified",
            "source": "add_symbol.fallback",
            "error": str(exc),
            "note": "自动分类失败，未影响数据保存；可稍后运行 scripts/classify_all.py。",
        }
    payload["sector"] = result
    payload["sector_name"] = (
        result.get("display_sector") or result.get("market_sector")
        or sector_classifier.FALLBACK_STOCK_SECTOR
    )
    payload["sector_source"] = result.get("source") or ""
    return payload


def _merge_history(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Old cache wins on overlapping dates; DuckDB only fills missing days."""
    columns = ["date", "open", "high", "low", "close", "volume", "amount"]
    frames = []
    for frame in (old, new):
        if frame is None or len(frame) == 0:
            continue
        part = frame.copy()
        part["date"] = pd.to_datetime(part["date"])
        for col in columns[1:]:
            if col not in part:
                part[col] = float("nan")
        if "pct_chg" not in part:
            part["pct_chg"] = float("nan")
        frames.append(part[["date", "open", "high", "low", "close", "volume",
                            "amount", "pct_chg"]])
    if not frames:
        return pd.DataFrame(columns=columns + ["pct_chg"])
    merged = pd.concat(frames, ignore_index=True)
    # Resolve conflicts in input order before an unstable sort can reorder ties.
    merged = (merged.drop_duplicates("date", keep="first")
              .sort_values("date")
              .reset_index(drop=True))
    calc = (merged["close"].astype(float).pct_change() * 100.0).round(4)
    merged["pct_chg"] = merged["pct_chg"].where(merged["pct_chg"].notna(), calc)
    merged["pct_chg"] = merged["pct_chg"].fillna(0.0)
    return merged


def _local_meta(adjust: str, frame: pd.DataFrame) -> FetchMeta:
    return FetchMeta(
        source="local.duckdb",
        source_label="本地DuckDB",
        price_source="local.duckdb " + ("qfq" if adjust == "qfq" else "none"),
        price_source_url="",
        adjust=adjust,
        adjusted=adjust == "qfq",
        qfq_equivalent=adjust == "qfq",
        amount_embedded=True,
        amount_source="local.duckdb",
        amount_source_label="本地DuckDB",
        amount_rows_matched=int(len(frame)),
        attempts=[],
        notes=["V5.1 local-first ten-year warehouse history"],
    )


def _fetch_missing_tail(symbol: str, last_day: str, latest_day: str,
                        adjust: str) -> Tuple[Optional[pd.DataFrame], Optional[FetchMeta]]:
    """Fetch only the days after the local warehouse last bar."""
    start = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if start > latest_day:
        return None, None
    frame, meta = pool.fetch_with_amount(symbol, start, latest_day, adjust=adjust)
    if frame is None or len(frame) == 0:
        return None, meta
    frame = frame.copy()
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce") * 100.0
    return frame, meta


def _try_local_stock(symbol: str, name: str, force: bool) -> Optional[Dict[str, Any]]:
    """A-share fast path: DuckDB ten-year history, no sector network call."""
    if not market_dump.db_ready():
        return None
    expected = _before_fetch(symbol)
    had_q = data_core.cache_exists(symbol, "qfq")
    had_n = data_core.cache_exists(symbol, "none")
    try:
        con = market_dump.connect(read_only=True)
        try:
            q_frame = market_dump.load_symbol_history(
                symbol, LOCAL_HISTORY_START, "2100-01-01", "qfq", con=con)
            n_frame = market_dump.load_symbol_history(
                symbol, LOCAL_HISTORY_START, "2100-01-01", "none", con=con)
        finally:
            con.close()
    except Exception:
        return None
    if q_frame.empty or n_frame.empty:
        return None

    old_q, _ = _read_existing(symbol, "qfq")
    old_n, _ = _read_existing(symbol, "none")
    q_frame = _merge_history(old_q, q_frame)
    n_frame = _merge_history(old_n, n_frame)
    warnings: List[str] = []
    tail_sources: List[str] = []

    try:
        latest_day = data_core.get_latest_trade_date().strftime("%Y-%m-%d")
    except Exception:
        latest_day = ""
    for adjust, frame in (("qfq", q_frame), ("none", n_frame)):
        if not latest_day or frame.empty:
            continue
        last_day = pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d")
        if last_day >= latest_day:
            continue
        try:
            tail, _tail_meta = _fetch_missing_tail(symbol, last_day, latest_day, adjust)
        except Exception as exc:
            warnings.append("%s 最新缺失 bar 补拉失败：%s" % (adjust, str(exc)[:120]))
            tail = None
        if tail is not None and len(tail):
            merged = _merge_history(frame, tail)
            tail_sources.append(adjust)
            if adjust == "qfq":
                q_frame = merged
            else:
                n_frame = merged

    end = max(
        pd.Timestamp(q_frame["date"].max()).strftime("%Y-%m-%d"),
        pd.Timestamp(n_frame["date"].max()).strftime("%Y-%m-%d"),
    )
    paths: List[Path] = []
    for adjust in ("qfq", "none"):
        paths.extend(_cache_paths(symbol, adjust))
    try:
        with _write_pair(symbol, expected, paths):
            _write_view(symbol, "qfq", name, q_frame, _local_meta("qfq", q_frame),
                        LOCAL_HISTORY_START, end, volume_scale=1.0)
            _write_view(symbol, "none", name, n_frame, _local_meta("none", n_frame),
                        LOCAL_HISTORY_START, end, volume_scale=1.0)
            qa = _audit_cached(symbol, "qfq", start=LOCAL_HISTORY_START)
            na = _audit_cached(symbol, "none", start=LOCAL_HISTORY_START)
            _assert_audit(symbol, "qfq", qa)
            _assert_audit(symbol, "none", na)
    except CacheConflict:
        raise
    except Exception:
        return None

    if force and had_q and had_n:
        status = "refreshed"
    elif had_q or had_n:
        status = "extended"
    else:
        status = "added"
    if tail_sources:
        tail_note = "外部仅补拉最新缺失 bar（%s）。" % "/".join(tail_sources)
    else:
        tail_note = "未调用外部行情源。"
    actual_start = str((qa or {}).get("first") or (na or {}).get("first") or LOCAL_HISTORY_START)
    window_note = (
        "" if actual_start == LOCAL_HISTORY_START
        else "（该标的实际数据起点为 %s）" % actual_start
    )
    message = (
        "✅ 本地优先：已从 DuckDB 提取 %s..%s 日线（qfq %d 行 / none %d 行）%s。%s%s"
        % (actual_start, end, len(q_frame), len(n_frame), window_note, tail_note,
           " ".join(warnings) if warnings else "")
    )
    payload = {
        "symbol": symbol,
        "name": name,
        "status": status,
        "message": message,
        "source": "local.duckdb",
        "source_label": "本地DuckDB",
        "sources": {"qfq": "本地DuckDB", "none": "本地DuckDB"},
        "price_source": "local.duckdb",
        "amount_source": "local.duckdb",
        "amount_source_label": "本地DuckDB",
        "switched": False,
        "failed_sources": [],
        "attempts": [],
        "qfq": qa,
        "none": na,
        "quality": _quality(na),
        "window": [LOCAL_HISTORY_START, end],
        "warnings": warnings,
    }
    return _with_sector(payload, symbol, name, allow_network=False)


def _collect_failed_labels(attempts, success_labels) -> List[str]:
    """Daily sources that failed without later succeeding for the other view.

    A forced refresh fetches qfq and none separately.  If hithink serves qfq
    but fails for none (and ETFDataHub takes over), reporting "官方API源失败"
    would contradict the same success message.  Only keep labels that are not
    among the final successful sources.
    """
    succeeded = {str(x) for x in (success_labels or set()) if x}
    failed: List[str] = []
    for attempt in attempts:
        if attempt.kind == "daily" and not attempt.ok and not attempt.skipped:
            if attempt.label not in succeeded and attempt.label not in failed:
                failed.append(attempt.label)
    return failed


def _success_message(source_label: str, sector_name: str,
                     failed: List[str], sources: Optional[Dict[str, str]] = None,
                     is_etf: bool = False) -> str:
    suffix = "，已自动归类至：【%s】" % sector_name
    detail = ""
    if sources:
        qfq_label = str(sources.get("qfq") or "").strip()
        none_label = str(sources.get("none") or "").strip()
        if qfq_label and none_label and qfq_label != none_label:
            detail = "（qfq 源：%s；none 源：%s）" % (qfq_label, none_label)
        if is_etf:
            labels: List[str] = []
            for label in (qfq_label, none_label):
                if label and label not in labels:
                    labels.append(label)
            if labels:
                degraded = any(label != "官方API" for label in labels)
                detail += "；ETF 数据源：%s%s" % (
                    " / ".join(labels), "（已降级/备源）" if degraded else "")
    if failed:
        return "⚠️ %s源失败，已自动切换至%s源拉取成功%s%s" % (
            "、".join(failed), source_label, suffix, detail)
    return "✅ 数据拉取成功（数据源：%s）%s%s" % (source_label, suffix, detail)


def _cache_dir_for(symbol: str) -> Path:
    return _cache_paths(symbol, "qfq")[0].parent


def _maybe_mark_temporary(payload: Dict[str, Any], symbol: str,
                          temporary: bool) -> Dict[str, Any]:
    """V5.3: a radar-only cache carries temporary_radar/temporary_since in meta."""
    if not temporary:
        return payload
    if str(payload.get("status") or "") == "exists":
        payload["temporary_radar"] = False
        return payload
    try:
        marked = cache_guard.mark_temporary(
            symbol, cache_dir=_cache_dir_for(symbol))
    except Exception as exc:  # noqa: BLE001 - the flag is auxiliary metadata
        warnings = payload.get("warnings")
        if not isinstance(warnings, list):
            warnings = []
            payload["warnings"] = warnings
        warnings.append("临时缓存标记失败：%s" % str(exc)[:120])
        payload["temporary_radar"] = False
        return payload
    payload["temporary_radar"] = bool(marked.get("count"))
    return payload


def add_symbol(raw: str, force: bool = False,
               temporary: bool = False) -> Dict[str, Any]:
    """Fetch and cache one symbol through the failover pool.

    force=True re-fetches both views even when they already exist, preserving
    the old files if any step fails.  temporary=True marks a newly written
    radar-only cache so cleanup_temp_cache may expire it after the TTL.
    """
    symbol = normalize_symbol(raw)
    offline_name = _resolve_name(symbol, allow_network=False)
    asset_type = sector_classifier.asset_type_for(symbol, offline_name)
    if asset_type == "stock":
        local = _try_local_stock(symbol, offline_name, force)
        if local is not None:
            return _maybe_mark_temporary(local, symbol, temporary)
    expected = _before_fetch(symbol)
    name = _resolve_name(symbol, allow_network=True)
    q_exists = expected[_cache_paths(symbol,"qfq")[0]] is not None
    n_exists = expected[_cache_paths(symbol,"none")[0]] is not None

    if q_exists and n_exists and not force:
        qa = _audit_cached(symbol, "qfq")
        na = _audit_cached(symbol, "none")
        meta = data_core.read_meta(symbol, "none")
        payload = {
            "symbol": symbol,
            "name": name,
            "status": "exists",
            "message": "该股票已在本地缓存中（价格源：%s），无需重复拉取。" % (
                meta.get("price_source") or meta.get("source") or "历史缓存"),
            "source": meta.get("price_source") or "",
            "source_label": "",
            "amount_source": meta.get("amount_source") or "",
            "amount_source_label": meta.get("amount_source_label") or "",
            "switched": False,
            "failed_sources": [],
            "attempts": [],
            "qfq": qa,
            "none": na,
            "quality": _quality(na),
        }
        return _maybe_mark_temporary(
            _with_sector(payload, symbol, name), symbol, temporary)

    ends: List[str] = [_import_end()]
    try:
        ends.append(str(data_core.get_latest_trade_date()))
    except Exception:
        pass
    # A forced refresh must never move the window backwards: include the first
    # and last bar of both existing views as well as the latest trading day.
    old_first: Dict[str, str] = {}
    for _adjust in ("qfq", "none"):
        try:
            if data_core.cache_exists(symbol, _adjust):
                _old, _old_meta = _read_existing(symbol, _adjust)
                if not _old.empty:
                    old_first[_adjust] = pd.Timestamp(_old["date"].min()).strftime("%Y-%m-%d")
                    ends.append(pd.Timestamp(_old["date"].max()).strftime("%Y-%m-%d"))
        except Exception:
            continue
    end = max(ends)
    start = iw.START

    q_meta = n_meta = None
    q_frame = n_frame = None
    try:
        if force or not q_exists:
            q_frame, q_meta = pool.fetch_with_amount(
                symbol, start, end, adjust="qfq",
                require_first=old_first.get("qfq") if force else None,
                snapshot_fill=True,
            )
        if force or not n_exists:
            n_frame, n_meta = pool.fetch_with_amount(
                symbol, start, end, adjust="none",
                require_first=old_first.get("none") if force else None,
                snapshot_fill=True,
            )
    except Exception as exc:
        result = {
            "symbol": symbol,
            "name": name,
            "status": "failed",
            "message": "所有数据源均失败，未写入任何缓存。",
            "error": str(exc),
            "attempts": [a.as_dict() for a in getattr(exc, "attempts", [])],
        }
        raise AddSymbolError(str(exc), result) from exc

    all_attempts = ((q_meta.attempts if q_meta else [])
                    + (n_meta.attempts if n_meta else []))
    success_labels = {
        meta.source_label for meta in (q_meta, n_meta) if meta is not None
    }
    failed = _collect_failed_labels(all_attempts, success_labels)
    success_meta = q_meta or n_meta
    switched = _is_switch(success_meta, failed)

    paths: List[Path] = []
    for adjust, frame in (("qfq", q_frame), ("none", n_frame)):
        if frame is not None:
            paths.extend(_cache_paths(symbol, adjust))
    with _write_pair(symbol, expected, paths):
        if q_frame is not None:
            _assert_force_covers(symbol, "qfq", q_frame)
        if n_frame is not None:
            _assert_force_covers(symbol, "none", n_frame)
        if q_frame is not None and q_meta is not None:
            _write_view(symbol, "qfq", name, q_frame, q_meta, start, end)
        if n_frame is not None and n_meta is not None:
            _write_view(symbol, "none", name, n_frame, n_meta, start, end)
        qa = _audit_cached(symbol, "qfq")
        na = _audit_cached(symbol, "none")
        _assert_audit(symbol, "qfq", qa)
        _assert_audit(symbol, "none", na)

    sector = _with_sector({}, symbol, name)
    sector_name = sector.get("sector_name") or sector_classifier.FALLBACK_STOCK_SECTOR
    status = "refreshed" if (force and q_exists and n_exists) else "added"
    sources: Dict[str, str] = {}
    if q_meta is not None:
        sources["qfq"] = q_meta.source_label
    if n_meta is not None:
        sources["none"] = n_meta.source_label
    payload = {
        "symbol": symbol,
        "name": name,
        "status": status,
        "message": _success_message(
            success_meta.source_label, sector_name, failed, sources=sources,
            is_etf=asset_type in ("etf", "lof")),
        "source": success_meta.source,
        "source_label": success_meta.source_label,
        "sources": sources,
        "price_source": success_meta.price_source,
        "amount_source": success_meta.amount_source,
        "amount_source_label": success_meta.amount_source_label,
        "switched": switched,
        "failed_sources": failed,
        "attempts": [a.as_dict() for a in all_attempts],
        "qfq": qa,
        "none": na,
        "quality": _quality(na),
        "window": [start, end],
    }
    payload.update(sector)
    return _maybe_mark_temporary(payload, symbol, temporary)
