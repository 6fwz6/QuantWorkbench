# -*- coding: utf-8 -*-
"""V7.2.0 P1: one trading calendar, with the source always disclosed.

Priority: exchange_calendars (XSHG) when installed, else the real session
dates stored in market.duckdb, else a weekday heuristic that reports itself
as weekday_fallback. Callers never get a silent guess.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "v7.2.0"

ROOT = Path(__file__).resolve().parents[2]

SOURCE_EXCHANGE = "exchange_calendars"
SOURCE_DUCKDB = "market_duckdb"
SOURCE_WEEKDAY = "weekday_fallback"

MIN_SESSIONS = 60
MAX_STEPS = 400

_STATE: Dict[str, Any] = {}
_WARNINGS: Set[str] = set()

_WARNING_TEXT = {
    "future": "查询区间超出本地日线覆盖，超出部分按工作日启发式补足（未剔除未来节假日）",
    "past": "查询区间早于本地日线覆盖，早期部分按工作日启发式补足",
    "weekday": "无 exchange_calendars 且本地日线不可用，全部按工作日启发式推算（节假日会算错）",
}


def _to_date(value: Any) -> Optional[date]:
    if value is None:
        return date.today()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _warn(kind: str) -> None:
    if kind in _WARNING_TEXT:
        _WARNINGS.add(kind)


def warnings() -> List[str]:
    return [_WARNING_TEXT[kind] for kind in sorted(_WARNINGS)]


def _has_exchange() -> bool:
    if "exchange" not in _STATE:
        try:
            import exchange_calendars  # noqa: F401
        except Exception:
            _STATE["exchange"] = False
        else:
            _STATE["exchange"] = True
    return bool(_STATE["exchange"])


def _exchange_calendar() -> Any:
    if "calendar" in _STATE:
        return _STATE["calendar"]
    calendar = None
    try:
        import exchange_calendars as xcals

        for name in ("XSHG", "SSE"):
            try:
                calendar = xcals.get_calendar(name)
                break
            except Exception:
                calendar = None
    except Exception:
        calendar = None
    _STATE["calendar"] = calendar
    return calendar


def _exchange_days(start: date, end: date) -> Optional[List[date]]:
    calendar = _exchange_calendar()
    if calendar is None:
        return None
    try:
        sessions = calendar.sessions_in_range(str(start), str(end))
    except Exception:
        return None
    days = []
    for session in sessions:
        day = session.date() if hasattr(session, "date") else session
        if isinstance(day, date):
            days.append(day)
    return days


def _history() -> Tuple[Set[date], Optional[date], Optional[date]]:
    if "days" in _STATE:
        return _STATE["days"], _STATE["first"], _STATE["last"]
    days: Set[date] = set()
    try:
        from workbench.core import market_dump

        con = market_dump.connect(read_only=True)
        try:
            rows = con.execute(
                "SELECT DISTINCT trade_date FROM daily_bars ORDER BY trade_date"
            ).fetchall()
        finally:
            try:
                con.close()
            except Exception:
                pass
        for row in rows:
            day = _to_date(row[0])
            if day is not None:
                days.add(day)
    except Exception:
        days = set()
    first = min(days) if len(days) >= MIN_SESSIONS else None
    last = max(days) if len(days) >= MIN_SESSIONS else None
    _STATE.update({"days": days, "first": first, "last": last})
    return days, first, last


def source() -> str:
    if _has_exchange() and _exchange_calendar() is not None:
        return SOURCE_EXCHANGE
    days, _first, _last = _history()
    return SOURCE_DUCKDB if len(days) >= MIN_SESSIONS else SOURCE_WEEKDAY


def trading_days(start: Any, end: Any) -> List[date]:
    """Sessions in [start, end], ascending."""
    first_day = _to_date(start)
    last_day = _to_date(end)
    if first_day is None or last_day is None or last_day < first_day:
        return []

    if _has_exchange():
        days = _exchange_days(first_day, last_day)
        if days is not None:
            return [day for day in days if first_day <= day <= last_day]

    known, coverage_start, coverage_end = _history()
    if len(known) >= MIN_SESSIONS and coverage_start and coverage_end:
        inside = sorted(day for day in known if first_day <= day <= last_day)
        if last_day > coverage_end:
            cursor = max(first_day, coverage_end + timedelta(days=1))
            while cursor <= last_day:
                if cursor.weekday() < 5:
                    inside.append(cursor)
                cursor += timedelta(days=1)
            _warn("future")
        if first_day < coverage_start:
            cursor = first_day
            while cursor < coverage_start:
                if cursor.weekday() < 5:
                    inside.append(cursor)
                cursor += timedelta(days=1)
            _warn("past")
        return sorted(set(inside))

    _warn("weekday")
    days = []
    cursor = first_day
    while cursor <= last_day:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def is_trading_day(value: Any) -> bool:
    day = _to_date(value)
    if day is None:
        return False
    return bool(trading_days(day, day))


def last_trading_day(value: Any = None) -> Optional[date]:
    cursor = _to_date(value)
    if cursor is None:
        return None
    for _ in range(MAX_STEPS):
        if is_trading_day(cursor):
            return cursor
        cursor -= timedelta(days=1)
    return None


def next_trading_day(value: Any = None) -> Optional[date]:
    """First session strictly after value (2023-12-29 -> 2024-01-02)."""
    cursor = _to_date(value)
    if cursor is None:
        return None
    cursor += timedelta(days=1)
    for _ in range(MAX_STEPS):
        if is_trading_day(cursor):
            return cursor
        cursor += timedelta(days=1)
    return None


def shift(value: Any, steps: int) -> Optional[date]:
    """Move steps sessions from the session on or before value (negative = back)."""
    try:
        count = int(steps)
    except (TypeError, ValueError):
        return None
    cursor = last_trading_day(value)
    if cursor is None:
        return None
    if count == 0:
        return cursor
    step = timedelta(days=1) if count > 0 else timedelta(days=-1)
    remaining = abs(count)
    guard = 0
    while remaining > 0 and guard < MAX_STEPS:
        guard += 1
        cursor += step
        if is_trading_day(cursor):
            remaining -= 1
    return None if remaining > 0 else cursor


def sessions_between(start: Any, end: Any) -> int:
    """Number of sessions s with start < s <= end (a same-day holding is 0)."""
    first_day = _to_date(start)
    last_day = _to_date(end)
    if first_day is None or last_day is None or last_day <= first_day:
        return 0
    return len([day for day in trading_days(first_day, last_day) if day > first_day])


def forward_coverage() -> Dict[str, Any]:
    _days, coverage_start, coverage_end = _history()
    return {
        "source": source(),
        "first": coverage_start.isoformat() if coverage_start else None,
        "last": coverage_end.isoformat() if coverage_end else None,
        "sessions": len(_days) if _days else 0,
        "warnings": warnings(),
        "note": "超出 last 的日期按工作日启发式补足，节假日未知" if coverage_end else "无本地日线，全部为工作日启发式",
        "schema_version": SCHEMA_VERSION,
    }


def reset_cache() -> None:
    """Drop memoised history (tests and long-running processes only)."""
    _STATE.clear()
    _WARNINGS.clear()
