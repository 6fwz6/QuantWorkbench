# -*- coding: utf-8 -*-
"""V5.1 ten-year cache backfill.

Old CSV caches are never discarded: their rows win on overlapping dates and
DuckDB/external data only fills missing days.  A failure on one symbol is
isolated and reported; the caller decides whether to continue.
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from workbench.core import add_symbol
from workbench.core import data as data_core
from workbench.core import market_dump
from workbench.core import sector_classifier
from workbench.core.fetchers import pool

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
LOCAL_HISTORY_START = add_symbol.LOCAL_HISTORY_START
_NAME_RE = re.compile(r"^(\d{6})_d1_(qfq|none)\.csv$")


def cache_symbols(directory: Optional[Path] = None) -> List[str]:
    """Return every six-digit symbol that has at least one cache CSV."""
    target = Path(directory) if directory is not None else CACHE_DIR
    found = set()
    if not target.is_dir():
        return []
    for path in target.glob("*_d1_*.csv"):
        match = _NAME_RE.match(path.name)
        if match:
            found.add(match.group(1))
    return sorted(found)


def _external_backfill(symbol: str, name: str) -> Dict[str, Any]:
    """ETF/LOF or DB-missing A-share: fetch both views, then merge old rows."""
    expected = add_symbol._before_fetch(symbol)
    try:
        latest_day = data_core.get_latest_trade_date().strftime("%Y-%m-%d")
    except Exception:
        latest_day = datetime.now().astimezone().date().isoformat()
    end = str(latest_day)
    q_frame, q_meta = pool.fetch_with_amount(
        symbol, LOCAL_HISTORY_START, end, adjust="qfq")
    n_frame, n_meta = pool.fetch_with_amount(
        symbol, LOCAL_HISTORY_START, end, adjust="none")
    if q_frame is None or n_frame is None or q_frame.empty or n_frame.empty:
        raise RuntimeError("外部源未返回完整的 qfq/none 数据")
    for frame in (q_frame, n_frame):
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce") * 100.0
    old_q, _ = add_symbol._read_existing(symbol, "qfq")
    old_n, _ = add_symbol._read_existing(symbol, "none")
    q_frame = add_symbol._merge_history(old_q, q_frame)
    n_frame = add_symbol._merge_history(old_n, n_frame)
    end = max(
        pd.Timestamp(q_frame["date"].max()).strftime("%Y-%m-%d"),
        pd.Timestamp(n_frame["date"].max()).strftime("%Y-%m-%d"),
    )
    paths: List[Path] = []
    for adjust in ("qfq", "none"):
        paths.extend(add_symbol._cache_paths(symbol, adjust))
    with add_symbol._write_pair(symbol, expected, paths):
        add_symbol._write_view(symbol, "qfq", name, q_frame, q_meta,
                               LOCAL_HISTORY_START, end, volume_scale=1.0)
        add_symbol._write_view(symbol, "none", name, n_frame, n_meta,
                               LOCAL_HISTORY_START, end, volume_scale=1.0)
        qa = add_symbol._audit_cached(symbol, "qfq", start=LOCAL_HISTORY_START)
        na = add_symbol._audit_cached(symbol, "none", start=LOCAL_HISTORY_START)
        add_symbol._assert_audit(symbol, "qfq", qa)
        add_symbol._assert_audit(symbol, "none", na)
    payload = {
        "symbol": symbol,
        "name": name,
        "status": "backfilled",
        "message": "✅ 外部源补全 %s..%s（qfq %d 行 / none %d 行）" % (
            LOCAL_HISTORY_START, end, len(q_frame), len(n_frame)),
        "source": "%s + %s" % (q_meta.price_source, q_meta.amount_source_label),
        "source_label": "外部API",
        "qfq": qa,
        "none": na,
        "window": [LOCAL_HISTORY_START, end],
        "warnings": [],
    }
    return add_symbol._with_sector(payload, symbol, name, allow_network=False)


def backfill_symbol(symbol: str, *, name: str = "") -> Dict[str, Any]:
    """Backfill one symbol, preferring DuckDB for A-shares."""
    code = add_symbol.normalize_symbol(symbol)
    resolved = name or add_symbol._resolve_name(code, allow_network=False)
    kind = sector_classifier.asset_type_for(code, resolved)
    local = add_symbol._try_local_stock(code, resolved, False) if kind == "stock" else None
    if local is not None:
        return local
    return _external_backfill(code, resolved)


def backfill_all(
    symbols: Optional[List[str]] = None,
    *,
    directory: Optional[Path] = None,
    progress: Optional[Callable[[str, int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Backfill every old cache symbol, isolating individual failures."""
    codes = list(symbols) if symbols is not None else cache_symbols(directory)
    total = len(codes)
    success: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    started = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    for index, code in enumerate(codes, 1):
        try:
            result = backfill_symbol(code)
            row = {
                "symbol": code,
                "name": result.get("name") or code,
                "status": result.get("status"),
                "window": result.get("window"),
                "message": result.get("message"),
            }
            success.append(row)
            state = "success"
        except Exception as exc:  # noqa: BLE001 - per-symbol isolation
            failed.append({
                "symbol": code,
                "error": type(exc).__name__ + ": " + str(exc)[:240],
            })
            state = "failed"
        if progress is not None:
            try:
                progress(code, index, total, state)
            except Exception:
                pass
    return {
        "ok": True,
        "started_at": started_at,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "total": total,
        "success_count": len(success),
        "failed_count": len(failed),
        "success": success,
        "failed": failed,
    }


_LIMIT_KEYWORDS = (
    "无数据", "没有数据", "未返回", "返回空", "空列表", "缺少", "缺 ",
    "not enough", "no data", "empty", "unsupported", "not supported",
    "无权限", "权限", "限流", "timeout", "timed out", "RemoteDisconnected",
    "HTTP Error", "404", "Sohu", "sina", "baostock", "akshare", "amount",
    "ETF", "LOF", "交易日不足", "历史不足",
)


def classify_failure(error: Any) -> str:
    """Return 'limited' for data-source limits, 'system' for code failures.

    This is deliberately conservative: an unrecognised message is a system
    failure and must be investigated, never excused as a provider limit.
    """
    text = str(error or "").lower()
    for keyword in _LIMIT_KEYWORDS:
        if keyword.lower() in text:
            return "limited"
    return "system"


__all__ = ["cache_symbols", "backfill_symbol", "backfill_all", "classify_failure"]
