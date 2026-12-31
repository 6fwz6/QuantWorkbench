# -*- coding: utf-8 -*-
"""V7.5.0: pre-backtest data gate.

Checks a price window before a backtest starts: row count, duplicate dates,
non-positive prices, zero-volume share, extreme single-day moves, stale tail
and calendar gaps. Blocking issues stop the run instead of silently producing
a number on broken data.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

import pandas as pd

MIN_BARS = 60
MAX_ZERO_VOLUME_PCT = 0.50
MAX_EXTREME_MOVE_PCT = 0.50
MAX_STALE_DAYS = 10
BLOCK_STALE_DAYS = 45
MAX_GAP_DAYS = 20


class DataGateError(RuntimeError):
    """Raised when a caller asks to hard-stop on a blocking data issue."""


def _as_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()[:10]
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def _issue(code: str, level: str, message: str, detail: Any = None) -> Dict[str, Any]:
    return {"code": code, "level": level, "message": message, "detail": detail}


def check_bars(
    bars: Optional[pd.DataFrame],
    *,
    as_of: Any = None,
    min_bars: int = MIN_BARS,
    max_zero_volume_pct: float = MAX_ZERO_VOLUME_PCT,
    max_extreme_move_pct: float = MAX_EXTREME_MOVE_PCT,
    max_stale_days: int = MAX_STALE_DAYS,
    max_gap_days: int = MAX_GAP_DAYS,
) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    rows = 0 if bars is None else int(len(bars))
    if bars is None or rows == 0:
        return {
            "ok": False, "rows": 0, "issues": [_issue("empty", "block", "没有行情数据。")],
            "blocking": ["没有行情数据。"], "warnings": [], "summary": "数据体检不通过：没有行情。",
        }
    frame = bars.copy()
    if "close" not in frame.columns:
        return {
            "ok": False, "rows": rows,
            "issues": [_issue("no_close", "block", "行情缺少 close 列。")],
            "blocking": ["行情缺少 close 列。"], "warnings": [],
            "summary": "数据体检不通过：缺少收盘价。",
        }
    close = pd.to_numeric(frame["close"], errors="coerce")
    if rows < int(min_bars):
        issues.append(_issue(
            "too_short", "block",
            "只有 %d 根日线，少于 %d 根；样本太短，回测结论不可用。" % (rows, int(min_bars)),
            {"rows": rows, "required": int(min_bars)},
        ))
    if "date" in frame.columns:
        dates = frame["date"].astype(str).str[:10]
        duplicates = int(dates.duplicated().sum())
        if duplicates:
            issues.append(_issue(
                "duplicate_dates", "block",
                "有 %d 个重复交易日；同一根 bar 被算了两次。" % duplicates,
                {"duplicate_dates": duplicates},
            ))
    invalid = int(((close <= 0) | close.isna()).sum())
    if invalid:
        issues.append(_issue(
            "nonpositive_close", "block",
            "有 %d 根 bar 的收盘价缺失或不为正。" % invalid,
            {"rows": invalid},
        ))
    clean = close.dropna()
    if len(clean) >= 2:
        moves = clean.pct_change().dropna().abs()
        extreme = int((moves >= float(max_extreme_move_pct)).sum())
        if extreme:
            worst = float(moves.max()) * 100.0
            issues.append(_issue(
                "extreme_move", "warn",
                "有 %d 天单日涨跌超过 %.0f%%（最大 %.1f%%）；请确认不是未复权或数据错位。"
                % (extreme, float(max_extreme_move_pct) * 100.0, worst),
                {"days": extreme, "worst_pct": round(worst, 2)},
            ))
    if "volume" in frame.columns:
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        zero_share = float((volume.fillna(0) <= 0).mean())
        if zero_share > float(max_zero_volume_pct):
            issues.append(_issue(
                "zero_volume", "warn",
                "%.1f%% 的交易日成交量为 0，流动性检查会失真。" % (zero_share * 100.0),
                {"share": round(zero_share, 4)},
            ))
    if "date" in frame.columns:
        parsed = [item for item in (_as_date(value) for value in frame["date"]) if item is not None]
        if parsed:
            target = _as_date(as_of)
            if target is not None:
                stale = (target - parsed[-1]).days
                if stale > BLOCK_STALE_DAYS:
                    issues.append(_issue(
                        "stale_tail", "block",
                        "最后一根日线是 %s，距 as_of 已 %d 天；数据没有更新。" % (parsed[-1], stale),
                        {"last": str(parsed[-1]), "days": stale},
                    ))
                elif stale > int(max_stale_days):
                    issues.append(_issue(
                        "stale_tail", "warn",
                        "最后一根日线是 %s，距 as_of 已 %d 天。" % (parsed[-1], stale),
                        {"last": str(parsed[-1]), "days": stale},
                    ))
            gaps = [(parsed[i] - parsed[i - 1]).days for i in range(1, len(parsed))]
            if gaps:
                longest = max(gaps)
                if longest > int(max_gap_days):
                    issues.append(_issue(
                        "calendar_gap", "warn",
                        "相邻两段行情最长间隔 %d 个自然日，可能有停牌或数据缺口。" % longest,
                        {"gap_days": longest},
                    ))
    blocking = [item["message"] for item in issues if item["level"] == "block"]
    warnings = [item["message"] for item in issues if item["level"] == "warn"]
    ok = not blocking
    if not issues:
        summary = "数据体检通过：%d 根日线，无阻断项。" % rows
    else:
        summary = "数据体检%s：阻断 %d 项，提示 %d 项。" % (
            "通过" if ok else "不通过", len(blocking), len(warnings))
    return {
        "ok": ok,
        "rows": rows,
        "issues": issues,
        "blocking": blocking,
        "warnings": warnings,
        "summary": summary,
    }


def format_lines(result: Dict[str, Any]) -> List[str]:
    lines = [str(result.get("summary") or "")]
    for item in result.get("issues") or []:
        mark = "阻断" if item.get("level") == "block" else "提示"
        lines.append("· [%s] %s" % (mark, item.get("message")))
    return lines


def require(result: Dict[str, Any]) -> Dict[str, Any]:
    if not result.get("ok"):
        raise DataGateError("；".join(result.get("blocking") or ["数据体检不通过"]))
    return result


__all__ = [
    "BLOCK_STALE_DAYS",
    "DataGateError",
    "MAX_EXTREME_MOVE_PCT",
    "MAX_GAP_DAYS",
    "MAX_STALE_DAYS",
    "MAX_ZERO_VOLUME_PCT",
    "MIN_BARS",
    "check_bars",
    "format_lines",
    "require",
]
