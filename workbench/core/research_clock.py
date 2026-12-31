"""Day-level evidence cutoff for the modern A-share market (China time, UTC+08).

A decision day and an availability time are different facts. A past decision
means end of that calendar day, not the opening auction or an intraday claim.
A research cutoff never runs ahead of the observation clock. Naive workbench
stamps are legacy China-local time; offset-aware stamps are converted first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

CHINA = timezone(timedelta(hours=8), "Asia/Shanghai")
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ISO_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}")


def _china(moment: datetime) -> datetime:
    return moment.replace(tzinfo=CHINA) if moment.utcoffset() is None else moment.astimezone(CHINA)


def market_datetime(value: Any, *, date_only: bool = False) -> datetime | None:
    """Parse a genuine timestamp; date-only publication stamps mean day-end."""
    try:
        if isinstance(value, datetime):
            return _china(value)
        if isinstance(value, date):
            return datetime.combine(value, time.max, tzinfo=CHINA) if date_only else None
        if not isinstance(value, str):
            return None
        text = value.strip()
        if date_only and _ISO_DAY.fullmatch(text):
            return datetime.combine(date.fromisoformat(text), time.max, tzinfo=CHINA)
        if _ISO_TIME.match(text):
            return _china(datetime.fromisoformat(text))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def market_day(value: Any) -> date | None:
    moment = market_datetime(value, date_only=True)
    return moment.date() if moment is not None else None


def provider_datetime(value: Any) -> datetime | None:
    """Explicit provider disclosure time; supports ISO, YYYYMMDD and epochs."""
    parsed = market_datetime(value, date_only=True)
    if parsed is not None:
        return parsed
    text = str(value).strip()
    try:
        if len(text) == 8 and text.isascii() and text.isdigit():
            return market_datetime(date(int(text[:4]), int(text[4:6]), int(text[6:])), date_only=True)
        if re.fullmatch(r"[0-9]{10}(?:[.][0-9]+)?", text):
            return datetime.fromtimestamp(float(text), tz=CHINA)
        if re.fullmatch(r"[0-9]{13}(?:[.][0-9]+)?", text):
            return datetime.fromtimestamp(float(text) / 1000, tz=CHINA)
    except (ValueError, OverflowError, OSError):
        pass
    return None


@dataclass(frozen=True)
class ResearchClock:
    as_of: date | None
    now: datetime
    historical: bool

    @property
    def cutoff(self) -> datetime | None:
        if not self.historical:
            return self.now
        if self.as_of is None:
            return None
        return min(self.now, datetime.combine(self.as_of, time.max, tzinfo=CHINA))

    def has_day(self, value: Any, *, exact: bool = False) -> bool:
        day = market_day(value)
        return bool(day and self.as_of and (day == self.as_of if exact else day <= self.as_of))

    def available(self, value: Any, *, date_only: bool = False) -> bool:
        moment = market_datetime(value, date_only=date_only)
        cutoff = self.cutoff
        return bool(moment is not None and cutoff is not None and moment <= cutoff)


def research_clock(as_of: Any = None, *, historical: bool | None = None,
                   now: datetime | None = None) -> ResearchClock:
    observed = _china(now) if now is not None else datetime.now(CHINA)
    day = market_day(as_of)
    # Missing dates mean the caller asked for a current view; malformed and
    # future nonempty dates cannot silently become a current evidence view.
    if as_of is not None and str(as_of).strip() and (day is None or day > observed.date()):
        return ResearchClock(None, observed, True)
    return ResearchClock(day, observed, (day is not None and day < observed.date())
                         if historical is None else historical)
