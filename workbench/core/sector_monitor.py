# -*- coding: utf-8 -*-
"""Rolling monitor for sector-snapshot coverage in AI prompts (V6.11.4).

Every AI prompt records one event: was the symbol mapped to a sector, and did
the local sector snapshot contain a usable pct (exact *or* an explicit
child-industry aggregate)?  A rolling window over the last N mapped events
raises a warning when the miss ratio exceeds 10%.

This module is deliberately local, deterministic and network-free.  A monitor
write failure must never block prompt generation.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
MONITOR_PATH = ROOT / "data" / "cache" / "sector_monitor.json"

WINDOW = 20
MAX_EVENTS = 500
# V6.12.2: target is <10% missing; keep the alert just above that target.
ALERT_THRESHOLD = 0.10
ALERT_MESSAGE = (
    "⚠️ 板块快照匹配率过低，可能是数据源接口口径变更或抓取失败，请检查。"
)


def _now_text(now: Optional[Any] = None) -> str:
    if now is None:
        return datetime.now().isoformat(timespec="seconds")
    if isinstance(now, datetime):
        return now.isoformat(timespec="seconds")
    return str(now)


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:
        return None
    return result


def _load(path: Path) -> List[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return []
    return [item for item in events if isinstance(item, dict)]


def _save(path: Path, events: List[Dict[str, Any]], status: Dict[str, Any], now: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "updated_at": now,
        "window": int(status.get("window") or WINDOW),
        "threshold": ALERT_THRESHOLD,
        "status": status,
        "events": events[-MAX_EVENTS:],
    }
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _mapped(sector: Dict[str, Any]) -> bool:
    sector = sector or {}
    # ETF has no stock-industry snapshot semantics; counting it as a miss
    # pollutes the stock-sector coverage ratio.
    if sector.get("is_etf"):
        return False
    return bool(sector.get("sector_mapped"))


def _hit(sector: Dict[str, Any]) -> bool:
    sector = sector or {}
    # V6.12.2: the effective pct may come from the industry-divergence median
    # (same number as Prompt section 7.3), not only from the daily snapshot.
    if _num(sector.get("sector_pct")) is not None:
        return True
    if sector.get("sector_pct_source") == "industry_divergence":
        return True
    if "sector_snapshot_hit" in sector:
        return bool(sector.get("sector_snapshot_hit"))
    if sector.get("matched"):
        return _num((sector.get("matched") or {}).get("pct")) is not None
    aggregate = sector.get("sector_aggregate") or {}
    return _num(aggregate.get("pct")) is not None


def _status_from(events: List[Dict[str, Any]], window: int = WINDOW) -> Dict[str, Any]:
    window = max(1, int(window or WINDOW))
    mapped_events = [item for item in events if item.get("mapped")]
    recent = mapped_events[-window:]
    total = len(recent)
    misses = sum(1 for item in recent if not item.get("hit"))
    ratio = (float(misses) / float(total)) if total else 0.0
    alert = bool(total > 0 and ratio > ALERT_THRESHOLD)
    return {
        "window": window,
        "threshold": ALERT_THRESHOLD,
        "mapped_total": total,
        "misses": misses,
        "hits": total - misses,
        "miss_ratio": ratio,
        "hit_ratio": 1.0 - ratio if total else 0.0,
        "alert": alert,
        "message": ALERT_MESSAGE if alert else "",
        "recent": recent[-window:],
    }


def status(*, path: Optional[Path] = None, window: int = WINDOW) -> Dict[str, Any]:
    target = Path(path) if path is not None else MONITOR_PATH
    return _status_from(_load(target), window=window)


def record(
    symbol: str,
    sector: Dict[str, Any],
    *,
    path: Optional[Path] = None,
    now: Optional[Any] = None,
    window: int = WINDOW,
) -> Dict[str, Any]:
    target = Path(path) if path is not None else MONITOR_PATH
    sector = sector if isinstance(sector, dict) else {}
    timestamp = _now_text(now)
    event = {
        "ts": timestamp,
        "symbol": str(symbol or ""),
        "mapped": _mapped(sector),
        "hit": _hit(sector),
        "match_mode": str(sector.get("sector_match_mode") or "unknown"),
        "display_sector": str(sector.get("display_sector") or ""),
        "industry": str(sector.get("industry") or ""),
        "aggregate_count": int(
            ((sector.get("sector_aggregate") or {}).get("count") or 0)
        ),
        "sector_pct": _num(sector.get("sector_pct")),
    }
    events = _load(target)
    events.append(event)
    result = _status_from(events, window=window)
    _save(target, events, result, timestamp)
    return result


def summary_line(result: Optional[Dict[str, Any]] = None) -> str:
    result = result or {}
    if not result.get("alert"):
        return ""
    return (
        ALERT_MESSAGE
        + " 最近 %d 次已映射 Prompt 中 %d 次未命中快照（%.1f%%）。"
        % (
            int(result.get("mapped_total") or 0),
            int(result.get("misses") or 0),
            float(result.get("miss_ratio") or 0.0) * 100.0,
        )
    )
