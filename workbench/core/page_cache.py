"""Atomic JSON cache for the high-frequency dashboard pages (V6.4.0).

Three files back the 0.1s page-open path:

* data/cache/market_dashboard.json
* data/cache/macro_context.json
* data/cache/portfolio_snapshot.json

Writes go to a sibling temp file and are committed with os.replace, so a
reader never sees a half-written JSON document.  Every failure is non-fatal:
the caller falls back to a live computation and the page still renders.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
SCHEMA = "page_cache.v1"

CACHE_FILES: Dict[str, str] = {
    "market_dashboard": "market_dashboard.json",
    "macro_context": "macro_context.json",
    "portfolio_snapshot": "portfolio_snapshot.json",
    "official_market": "official_market.json",
}


def cache_dir(directory: Optional[Path] = None) -> Path:
    path = Path(directory) if directory is not None else CACHE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_path(name: str, directory: Optional[Path] = None) -> Path:
    key = str(name or "").strip()
    filename = CACHE_FILES.get(key)
    if not filename:
        raise ValueError("未知缓存文件：%s" % key)
    return cache_dir(directory) / filename


def _now_iso(now: Optional[datetime] = None) -> str:
    moment = now if isinstance(now, datetime) else datetime.now()
    return moment.isoformat(timespec="seconds")


def read_cache(name: str, directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Read a cache document; corrupt or missing files return None."""
    try:
        target = cache_path(name, directory)
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def delete_cache(name: str, directory: Optional[Path] = None) -> bool:
    try:
        cache_path(name, directory).unlink()
        return True
    except OSError:
        return False


def write_cache(
    name: str,
    payload: Mapping[str, Any],
    *,
    generated_at: Optional[str] = None,
    trade_date: Optional[str] = None,
    directory: Optional[Path] = None,
) -> Path:
    """Atomically write one cache document, returning its path.

    The envelope always carries schema/generated_at/trade_date so pages can
    tell the user exactly how fresh a fast render is.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("缓存内容必须是 dict")
    target = cache_path(name, directory)
    body = dict(payload)
    body["cache_schema"] = SCHEMA
    body["cache_generated_at"] = str(generated_at or body.get("generated_at") or _now_iso())
    if trade_date:
        body["cache_trade_date"] = str(trade_date)[:10]
    tmp = target.with_suffix(target.suffix + ".tmp")
    text = json.dumps(body, ensure_ascii=False, indent=2, default=str)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target


def cache_generated_at(payload: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(payload, Mapping):
        return ""
    return str(payload.get("cache_generated_at") or payload.get("generated_at") or "")


def cache_trade_date(payload: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(payload, Mapping):
        return ""
    direct = str(payload.get("cache_trade_date") or payload.get("trade_date") or "")[:10]
    if direct:
        return direct
    breadth = payload.get("breadth") if isinstance(payload.get("breadth"), Mapping) else {}
    return str(breadth.get("trade_date") or "")[:10]


def cache_stale(payload: Optional[Mapping[str, Any]], latest_trade_date: Optional[str]) -> bool:
    """True when the cached trade date is older than the local latest day."""
    latest = str(latest_trade_date or "")[:10]
    cached = cache_trade_date(payload)
    return bool(latest and cached and cached < latest)


def cache_summary(
    payload: Optional[Mapping[str, Any]],
    latest_trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "generated_at": cache_generated_at(payload),
        "trade_date": cache_trade_date(payload),
        "stale": cache_stale(payload, latest_trade_date),
        "exists": bool(payload),
    }


def _date_or_empty(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value or "")[:10]
