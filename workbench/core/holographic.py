# -*- coding: utf-8 -*-
"""Holographic context for AI diagnosis (V6.7.0).

Three blocks:
* long-term percentile  -> local qfq/none daily cache only (offline)
* industry divergence   -> local DuckDB daily_bars + ticker_meta (offline)
* chips / events        -> Eastmoney public data-center endpoints (optional)

The iFinD REST surface documented for this project does not expose
stk_quota_shszhk_infos or stk_get_shareholder_num; no public contract
exists for those names. This module therefore uses Eastmoney public
data-center endpoints as the fallback and records the provider explicitly.
Every network call is bounded, cached, and fail-open: a failure becomes
"暂缺" in the prompt, never an exception.

No order is ever generated here. This is read-only research context.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from workbench.core.research_clock import CHINA, ResearchClock, market_datetime, provider_datetime, research_clock

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "holographic"
EASTMONEY_DATACENTER = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HTTP_TIMEOUT = 6.0
CACHE_TTL_SECONDS = 6 * 3600
SCHEMA_VERSION = "holographic.v1"

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
)


def _num(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def _int(value: Any) -> Optional[int]:
    number = _num(value)
    return int(number) if number is not None else None


def _date_text(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip().replace("/", "-")
    return text[:10] if len(text) >= 10 else text


def _pct(value: Any, digits: int = 2) -> str:
    number = _num(value)
    if number is None:
        return "暂缺"
    return ("%+." + str(digits) + "f%%") % number


def _fixed(value: Any, digits: int = 2) -> str:
    number = _num(value)
    if number is None:
        return "暂缺"
    return ("%." + str(digits) + "f") % number


def _load_bars(symbol: str, as_of: str, adjust: str) -> List[Dict[str, Any]]:
    from workbench.core import data

    frame = data.load_bars(
        symbol,
        start="2016-01-01",
        end=as_of,
        as_of=as_of,
        adjust=adjust,
    )
    if frame is None or len(frame) == 0:
        return []
    rows: List[Dict[str, Any]] = []
    dates = frame["date"].tolist()
    closes = frame["close"].tolist()
    for raw_date, raw_close in zip(dates, closes):
        day = _date_text(raw_date)
        close = _num(raw_close)
        if day and close is not None and close > 0:
            rows.append({"date": day, "close": close})
    rows.sort(key=lambda item: item["date"])
    return rows


def _window_stats(rows: List[Dict[str, Any]], start: str, min_bars: int, label: str) -> Dict[str, Any]:
    window = [item for item in rows if item["date"] >= start]
    if len(window) < min_bars:
        return {
            "available": False,
            "bars": len(window),
            "reason": "区间内仅 %d 根日线，少于 %d 根，无法计算分位" % (len(window), min_bars),
        }
    current = window[-1]["close"]
    low = min(item["close"] for item in window)
    high = max(item["close"] for item in window)
    if high <= low:
        percentile = 50.0
    else:
        percentile = (current - low) / (high - low) * 100.0
        percentile = max(0.0, min(100.0, percentile))
    return {
        "available": True,
        "label": label,
        "start": window[0]["date"],
        "end": window[-1]["date"],
        "bars": len(window),
        "price": round(current, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "percentile": round(percentile, 2),
        "position_text": "%s %.2f%% 分位" % (label, percentile),
        "definition": "(当前价 - 区间最低) / (区间最高 - 区间最低) × 100%",
    }


def long_term_context(symbol: str, as_of: str, *, historical: bool = False) -> Dict[str, Any]:
    """Compute local price percentiles; historical mode never uses latest qfq."""
    as_of = _date_text(as_of)
    try:
        start_day = date.fromisoformat(as_of)
    except ValueError:
        return {"available": False, "reason": "决策日格式无效：%s" % as_of}
    rows: List[Dict[str, Any]] = []
    adjust_used = "none" if historical else "qfq"
    errors: List[str] = []
    for adjust in (("none",) if historical else ("qfq", "none")):
        try:
            rows = [row for row in _load_bars(symbol, as_of, adjust) if row["date"] <= as_of]
        except Exception as exc:  # noqa: BLE001
            errors.append("%s: %s" % (type(exc).__name__, exc))
            rows = []
        if len(rows) >= 30:
            adjust_used = adjust
            break
    if len(rows) < 30:
        return {
            "available": False,
            "adjust": adjust_used,
            "reason": "本地日线不足 30 根，无法计算长周期分位"
            + ("；" + "；".join(errors[:2]) if errors else ""),
        }

    one_year = _window_stats(
        rows, (start_day - timedelta(days=365)).isoformat(), 30, "近1年"
    )
    three_year = _window_stats(
        rows, (start_day - timedelta(days=1095)).isoformat(), 120, "近3年"
    )
    available = bool(one_year.get("available") or three_year.get("available"))
    notes: List[str] = []
    if one_year.get("available"):
        notes.append("当前价近1年 %.2f%% 分位" % one_year["percentile"])
    if three_year.get("available"):
        notes.append("当前价近3年 %.2f%% 分位" % three_year["percentile"])
    return {
        "available": available,
        "symbol": symbol,
        "as_of": as_of,
        "adjust": adjust_used,
        "price": round(rows[-1]["close"], 4),
        "year1": one_year,
        "year3": three_year,
        "summary": "；".join(notes) if notes else "长周期分位暂缺",
        "definition": "(当前价 - 区间最低) / (区间最高 - 区间最低) × 100%",
        "note": "本地 %s 日线缓存；分位是区间位置，不是收益率，也不是估值分位。" % adjust_used,
    }


def _guess_thscode(symbol: str) -> str:
    """Best-effort exchange suffix when ticker_meta is missing or blank."""
    code = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    if len(code) != 6:
        return ""
    if code.startswith(("6", "5", "9")):
        return code + ".SH"
    if code.startswith(("0", "1", "2", "3")):
        return code + ".SZ"
    if code.startswith(("4", "8")):
        return code + ".BJ"
    return ""


def _self_member_row(con: Any, thscode: str, as_of: str, start: str,
                     fallback_name: str) -> Optional[Dict[str, Any]]:
    """Load the subject's own 21 bars even when its sector label is blank."""
    if not thscode:
        return None
    row = con.execute(
        """
        WITH d AS (
          SELECT b.thscode, m.name, b.close,
                 row_number() OVER (ORDER BY b.trade_date DESC) AS rn
          FROM daily_bars b
          LEFT JOIN ticker_meta m ON m.thscode = b.thscode
          WHERE b.thscode = ?
            AND b.trade_date <= ?
            AND b.trade_date >= ?
            AND b.adjusted = 'none'
            AND b.close > 0
        ), p AS (
          SELECT max(name) AS name,
                 max(CASE WHEN rn = 1 THEN close END) AS latest,
                 max(CASE WHEN rn = 21 THEN close END) AS first,
                 count(*) AS bars
          FROM d WHERE rn <= 21
        )
        SELECT name, latest, first, bars FROM p
        """,
        [thscode, as_of, start],
    ).fetchone()
    if not row or int(row[3] or 0) < 21:
        return None
    first = float(row[2])
    latest = float(row[1])
    if first <= 0:
        return None
    return {
        "thscode": thscode,
        "name": str(row[0] or fallback_name or thscode),
        "last": round(latest, 4),
        "first": round(first, 4),
        "bars": int(row[3]),
        "return_pct": round((latest / first - 1.0) * 100.0, 2),
    }


def _industry_rows(symbol: str, as_of: str, sector: str) -> Tuple[List[Dict[str, Any]], str]:
    from workbench.core import market_dump

    con = market_dump.connect(read_only=True)
    try:
        meta = con.execute(
            "SELECT thscode, name FROM ticker_meta WHERE ticker = ? LIMIT 1",
            [symbol],
        ).fetchone()
        thscode = str(meta[0]).strip() if meta else ""
        if not thscode:
            thscode = _guess_thscode(symbol)
        fallback_name = str(meta[1]).strip() if meta and meta[1] else symbol
        start = (date.fromisoformat(as_of) - timedelta(days=45)).isoformat()
        rows = con.execute(
            """
            WITH d AS (
              SELECT b.thscode, b.trade_date, b.close, m.name,
                     row_number() OVER (
                       PARTITION BY b.thscode ORDER BY b.trade_date DESC
                     ) AS rn
              FROM daily_bars b
              JOIN ticker_meta m ON m.thscode = b.thscode
              WHERE b.trade_date <= ?
                AND b.trade_date >= ?
                AND m.sector = ?
                AND b.adjusted = 'none'
                AND b.close > 0
            ), p AS (
              SELECT thscode, max(name) AS name,
                     max(CASE WHEN rn = 1 THEN close END) AS latest,
                     max(CASE WHEN rn = 21 THEN close END) AS first,
                     count(*) AS bars
              FROM d WHERE rn <= 21
              GROUP BY thscode
            )
            SELECT thscode, name, latest, first, bars,
                   CASE WHEN first > 0 THEN latest / first - 1 END AS ret
            FROM p WHERE bars >= 21 AND first > 0
            ORDER BY ret
            """,
            [as_of, start, sector],
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "thscode": str(row[0]),
                    "name": str(row[1] or ""),
                    "last": round(float(row[2]), 4),
                    "first": round(float(row[3]), 4),
                    "bars": int(row[4]),
                    "return_pct": round(float(row[5]) * 100.0, 2),
                }
            )
        # V6.8.2: sector may be blank in ticker_meta (601229).  Always add the
        # subject's own bars so a cached stock is never reported as "行情缺失".
        own = _self_member_row(con, thscode, as_of, start, fallback_name)
        if own is not None:
            out = [item for item in out if item["thscode"] != thscode]
            out.append(own)
            out.sort(key=lambda item: item["return_pct"])
        return out, thscode
    finally:
        con.close()


def industry_context(
    symbol: str,
    as_of: str,
    sector: Optional[str] = None,
) -> Dict[str, Any]:
    """20-day stock vs sector return, using DuckDB none prices."""
    as_of = _date_text(as_of)
    if not sector:
        try:
            from workbench.core import labels

            sector = labels.sector_name(symbol)
        except Exception:  # noqa: BLE001
            sector = ""
    if not sector:
        return {"available": False, "reason": "行业归属缺失，无法计算行业背离"}
    try:
        members, thscode = _industry_rows(symbol, as_of, sector)
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "sector": sector,
            "reason": "DuckDB 行业数据读取失败（%s: %s）" % (type(exc).__name__, exc),
        }
    if len(members) < 2:
        return {
            "available": False,
            "sector": sector,
            "member_count": len(members),
            "reason": "行业内可用日线不足 2 只，无法计算行业收益",
        }
    values = sorted(item["return_pct"] for item in members)
    mid = len(values) // 2
    median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0
    mean = sum(values) / len(values)
    stock = next((item for item in members if item["thscode"] == thscode), None)
    if stock is None:
        return {
            "available": False,
            "sector": sector,
            "member_count": len(members),
            "reason": "行业成分中找到 %s 只，但缺少本标的 20 日行情" % len(members),
        }
    stock_ret = float(stock["return_pct"])
    excess_median = stock_ret - median
    excess_mean = stock_ret - mean
    if excess_median <= -5.0:
        signal = "个股显著跑输行业（独立利空嫌疑）"
    elif excess_median >= 5.0:
        signal = "个股显著强于行业（独立强势）"
    else:
        signal = "个股与行业同步"
    outliers = [
        item for item in members
        if abs(float(item["return_pct"])) >= 40.0 and item["thscode"] != thscode
    ]
    note = "行业收益按成分股中位数；等权均值 %+.2f%% 易受异常样本放大。" % mean
    if outliers:
        note += "异常样本：" + "、".join(
            "%s %s（%+.2f%%）" % (item["thscode"], item["name"], item["return_pct"])
            for item in outliers[:3]
        )
    return {
        "available": True,
        "sector": sector,
        "as_of": as_of,
        "member_count": len(members),
        "stock_return_pct": round(stock_ret, 2),
        "industry_return_pct": round(median, 2),
        "industry_mean_pct": round(mean, 2),
        "excess_pct": round(excess_median, 2),
        "excess_mean_pct": round(excess_mean, 2),
        "signal": signal,
        "members": members,
        "note": note,
        "source": "DuckDB daily_bars(none) + ticker_meta",
    }


def _eastmoney_rows(
    report_name: str,
    symbol: str,
    *,
    sort_column: str,
    page_size: int = 20,
    timeout: float = HTTP_TIMEOUT,
) -> List[Dict[str, Any]]:
    params = {
        "reportName": report_name,
        "columns": "ALL",
        "filter": '(SECURITY_CODE="%s")' % symbol,
        "pageNumber": "1",
        "pageSize": str(int(page_size)),
        "sortColumns": sort_column,
        "sortTypes": "-1",
        "source": "WEB",
        "client": "WEB",
    }
    response = requests.get(
        EASTMONEY_DATACENTER,
        params=params,
        headers={"User-Agent": _UA, "Referer": "https://data.eastmoney.com/"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("东方财富返回非 JSON 对象")
    if payload.get("success") is False:
        raise RuntimeError(str(payload.get("message") or "东方财富返回 success=false"))
    result = payload.get("result") or {}
    rows = result.get("data") or []
    return [item for item in rows if isinstance(item, dict)]


def fetch_shareholder(symbol: str, as_of: str, *, timeout: float = HTTP_TIMEOUT) -> Dict[str, Any]:
    """Latest shareholder count and QoQ change (Eastmoney RPT_HOLDERNUM_DET)."""
    try:
        rows = _eastmoney_rows(
            "RPT_HOLDERNUM_DET", symbol, sort_column="END_DATE", page_size=10, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": "股东户数接口失败（%s: %s）" % (type(exc).__name__, exc)}
    if not rows:
        return {"available": False, "reason": "股东户数接口无数据"}
    row = rows[0]
    latest = _date_text(row.get("END_DATE"))
    holder = _int(row.get("HOLDER_NUM"))
    prev = _int(row.get("PRE_HOLDER_NUM"))
    ratio = _num(row.get("HOLDER_NUM_RATIO"))
    change = _int(row.get("HOLDER_NUM_CHANGE"))
    if change is None and holder is not None and prev is not None:
        change = holder - prev
    if ratio is None and holder is not None and prev:
        ratio = (holder - prev) / prev * 100.0
    return {
        "available": True,
        "latest_date": latest,
        "prev_date": _date_text(row.get("PRE_END_DATE")),
        "holder_num": holder,
        "prev_holder_num": prev,
        "change": change,
        "change_pct_points": round(ratio, 4) if ratio is not None else None,
        "notice_date": _date_text(row.get("HOLD_NOTICE_DATE")),
        "report": str(row.get("REPORT") or ""),
        "source": "东方财富 RPT_HOLDERNUM_DET",
    }


def fetch_northbound(symbol: str, as_of: str, *, timeout: float = HTTP_TIMEOUT) -> Dict[str, Any]:
    """Northbound 5-day trend. Individual-stock disclosure stopped in 2024."""
    try:
        rows = _eastmoney_rows(
            "RPT_MUTUAL_HOLD_DET", symbol, sort_column="HOLD_DATE", page_size=500, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": "北向持股接口失败（%s: %s）" % (type(exc).__name__, exc)}
    if not rows:
        return {"available": False, "reason": "北向持股接口无数据"}
    by_date: Dict[str, float] = {}
    for row in rows:
        day = _date_text(row.get("HOLD_DATE"))
        hold = _num(row.get("HOLD_NUM"))
        if day and hold is not None:
            by_date[day] = by_date.get(day, 0.0) + hold
    if not by_date:
        return {"available": False, "reason": "北向持股接口无有效 HOLD_NUM"}
    dates = sorted(by_date, reverse=True)
    latest = dates[0]
    latest_hold = by_date[latest]
    try:
        stale_days = (date.fromisoformat(as_of) - date.fromisoformat(latest)).days
    except ValueError:
        stale_days = None
    result: Dict[str, Any] = {
        "available": False,
        "status": "stale",
        "latest_date": latest,
        "latest_hold_shares": round(latest_hold, 0),
        "org_rows": len(rows),
        "stale_days": stale_days,
        "reason": "个股北向持仓披露已停止，最新 %s（距决策日 %s 天），近5日不可得"
        % (latest, stale_days if stale_days is not None else "未知"),
        "source": "东方财富 RPT_MUTUAL_HOLD_DET",
    }
    if stale_days is not None and stale_days > 10:
        return result
    if len(dates) < 5:
        result["reason"] = "北向披露可用日期不足 5 个（最新 %s）" % latest
        return result
    recent = dates[:5]
    oldest = recent[-1]
    oldest_hold = by_date[oldest]
    change = latest_hold - oldest_hold
    change_pct = (change / oldest_hold * 100.0) if oldest_hold else None
    result.update(
        {
            "available": True,
            "status": "ok",
            "window_start": oldest,
            "change_5d_shares": round(change, 0),
            "change_5d_pct": round(change_pct, 2) if change_pct is not None else None,
            "reason": "",
        }
    )
    return result


def fetch_disclosure(symbol: str, as_of: str, *, timeout: float = HTTP_TIMEOUT) -> Dict[str, Any]:
    """Latest scheduled/actual report disclosure date (Eastmoney)."""
    try:
        rows = _eastmoney_rows(
            "RPT_PUBLIC_BS_APPOIN", symbol, sort_column="REPORT_DATE", page_size=12, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": "财报预约披露接口失败（%s: %s）" % (type(exc).__name__, exc)}
    if not rows:
        return {"available": False, "reason": "财报预约披露接口无数据（停牌/未上市/接口限制）"}
    row = rows[0]
    report_period = _date_text(row.get("REPORT_DATE"))
    appoint = _date_text(row.get("FIRST_APPOINT_DATE") or row.get("APPOINT_PUBLISH_DATE"))
    actual = _date_text(row.get("ACTUAL_PUBLISH_DATE"))
    published = str(row.get("IS_PUBLISH") or "").strip().lower() in ("1", "true", "yes") or bool(actual)
    next_appoint = ""
    for item in rows[1:]:
        period = _date_text(item.get("REPORT_DATE"))
        if period and period > as_of:
            next_appoint = _date_text(item.get("FIRST_APPOINT_DATE") or item.get("APPOINT_PUBLISH_DATE"))
            break
    return {
        "available": True,
        "report_period": report_period,
        "appoint_date": appoint,
        "actual_date": actual,
        "published": published,
        "next_appoint_date": next_appoint or None,
        "report_type": str(row.get("REPORT_TYPE_NAME") or ""),
        "board_name": str(row.get("BOARD_NAME") or ""),
        "board_code": str(row.get("NEW_BOARD_CODE") or row.get("BOARD_CODE") or ""),
        "source": "东方财富 RPT_PUBLIC_BS_APPOIN",
    }


def fetch_unlock(symbol: str, as_of: str, *, timeout: float = HTTP_TIMEOUT) -> Dict[str, Any]:
    """Future restricted-share unlock dates (Eastmoney RPT_LIFT_STAGE)."""
    try:
        rows = _eastmoney_rows(
            "RPT_LIFT_STAGE", symbol, sort_column="FREE_DATE", page_size=20, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": "限售解禁接口失败（%s: %s）" % (type(exc).__name__, exc)}
    if not rows:
        return {
            "available": True,
            "future": [],
            "latest_date": "",
            "next_date": None,
            "summary": "暂无解禁记录",
            "source": "东方财富 RPT_LIFT_STAGE",
        }
    dates = sorted(_date_text(row.get("FREE_DATE")) for row in rows if _date_text(row.get("FREE_DATE")))
    latest = dates[-1] if dates else ""
    future = [item for item in rows if _date_text(item.get("FREE_DATE")) > as_of]
    future.sort(key=lambda item: _date_text(item.get("FREE_DATE")))
    if future:
        first = future[0]
        summary = "未来解禁 %d 次，最近 %s（%s 股）" % (
            len(future),
            _date_text(first.get("FREE_DATE")),
            _int(first.get("ABLE_FREE_SHARES")) or "数量暂缺",
        )
        next_date = _date_text(first.get("FREE_DATE"))
    else:
        summary = "未来无解禁（最近一次 %s 已实施）" % (latest or "未知")
        next_date = None
    return {
        "available": True,
        "future": [
            {
                "date": _date_text(item.get("FREE_DATE")),
                "shares": _int(item.get("ABLE_FREE_SHARES")),
                "market_cap": _num(item.get("LIFT_MARKET_CAP")),
                "type": str(item.get("FREE_SHARES_TYPE") or ""),
                "ratio": _num(item.get("FREE_RATIO")),
            }
            for item in future[:5]
        ],
        "latest_date": latest,
        "next_date": next_date,
        "summary": summary,
        "source": "东方财富 RPT_LIFT_STAGE",
    }


def _historical_cache_miss(as_of: str) -> str:
    return (
        "历史缓存未命中（as_of=%s；未找到 fetched_at <= as_of 的本地全息快照；"
        "禁止用今日实时数据回填）" % _date_text(as_of)
    )


def _mask_future_pit(external: Dict[str, Any], as_of: str) -> Dict[str, Any]:
    """Mask cache records whose announcement date is after the decision date.

    The cache file itself is only PIT-valid when fetched_at <= as_of, but a
    provider can still carry an announcement dated later than the fetch (for
    example a holder-count notice scheduled for the next day).  Such a record
    is not knowable at as_of and must be replaced by an explicit PIT miss.
    """
    out = dict(external or {})
    clock = research_clock(as_of, historical=True)
    chips = dict(out["chips"]) if isinstance(out.get("chips"), dict) else {}
    events = dict(out["events"]) if isinstance(out.get("events"), dict) else {}

    def _valid(block: Any, observed_keys: tuple[str, ...], *, observation_required: bool = False) -> bool:
        if not isinstance(block, dict):
            return False
        dates = [block[key] for key in observed_keys if block.get(key)]
        return ((bool(dates) or not observation_required)
                and all(clock.available(provider_datetime(value)) for value in dates)
                and all(not block.get(key) or clock.available(block[key])
                        for key in ("available_at", "generated_at", "fetched_at")))

    for source, key, dates, required in (
        (chips, "northbound", ("latest_date",), True),
        (chips, "shareholder", ("notice_date",), True),
        (events, "disclosure", ("actual_date",), False),
        # These are schedules announced in the cache, so a future event date
        # itself does not imply a future publication.
        (events, "unlock", (), False),
    ):
        block = source.get(key) or {}
        has_observation = not (key == "disclosure" and isinstance(block, dict)
                               and block.get("published") and not block.get("actual_date"))
        if not isinstance(block, dict) or (block.get("available") and (
                not has_observation or not _valid(block, dates, observation_required=required))):
            source[key] = {"available": False, "status": "pit_miss",
                           "reason": "历史缓存未命中（实际观测日期缺失或晚于决策日）"}
    chips["available"] = bool(
        (chips.get("northbound") or {}).get("available")
        or (chips.get("shareholder") or {}).get("available")
    )
    events["available"] = bool(
        (events.get("disclosure") or {}).get("available")
        or (events.get("unlock") or {}).get("available")
    )
    out["chips"] = chips
    out["events"] = events
    out["ok"] = bool(chips.get("available") or events.get("available"))
    return out


def _external_unavailable(reason: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "chips": {
            "available": False,
            "northbound": {"available": False, "reason": reason},
            "shareholder": {"available": False, "reason": reason},
        },
        "events": {
            "available": False,
            "disclosure": {"available": False, "reason": reason},
            "unlock": {"available": False, "reason": reason},
        },
        "reason": reason,
    }


def _fetch_external(symbol: str, as_of: str, timeout: float = HTTP_TIMEOUT) -> Dict[str, Any]:
    """Fetch all four external blocks in parallel; one failure never aborts."""
    jobs = {
        "northbound": fetch_northbound,
        "shareholder": fetch_shareholder,
        "disclosure": fetch_disclosure,
        "unlock": fetch_unlock,
    }
    out: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="holo") as pool:
        futures = {
            key: pool.submit(fn, symbol, as_of, timeout=timeout)
            for key, fn in jobs.items()
        }
        for key, future in futures.items():
            try:
                out[key] = future.result()
            except Exception as exc:  # noqa: BLE001
                out[key] = {
                    "available": False,
                    "reason": "%s 失败（%s: %s）" % (key, type(exc).__name__, exc),
                }
    chips = {
        "available": bool(
            (out.get("northbound") or {}).get("available")
            or (out.get("shareholder") or {}).get("available")
        ),
        "northbound": out.get("northbound") or {"available": False, "reason": "未返回"},
        "shareholder": out.get("shareholder") or {"available": False, "reason": "未返回"},
        "source": "东方财富公开数据中心（iFinD 同名接口未开放外部 REST）",
    }
    events = {
        "available": bool(
            (out.get("disclosure") or {}).get("available")
            or (out.get("unlock") or {}).get("available")
        ),
        "disclosure": out.get("disclosure") or {"available": False, "reason": "未返回"},
        "unlock": out.get("unlock") or {"available": False, "reason": "未返回"},
        "source": "东方财富公开数据中心",
    }
    return {
        "ok": bool(chips["available"] or events["available"]),
        "chips": chips,
        "events": events,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "reason": "" if (chips["available"] or events["available"]) else "四项外部数据均未返回",
    }


def _cache_file(symbol: str, cache_dir: Optional[Path]) -> Path:
    base = Path(cache_dir) if cache_dir else CACHE_DIR
    return base / ("%s.json" % symbol)


def _read_cache(
    symbol: str, as_of: str, cache_dir: Optional[Path]
) -> Optional[Dict[str, Any]]:
    path = _cache_file(symbol, cache_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        return None
    if _date_text(payload.get("as_of")) != _date_text(as_of):
        return None
    if not isinstance(payload.get("external"), dict):
        return None
    return payload


def _cache_age_seconds(payload: Dict[str, Any], now: Optional[datetime] = None) -> Optional[float]:
    stamp = payload.get("fetched_at") if isinstance(payload, dict) else None
    if not stamp:
        return None
    then = market_datetime(stamp)
    if then is None:
        return None
    current = market_datetime(now) if now else datetime.now(CHINA)
    return (current - then).total_seconds()


def _write_cache(
    symbol: str,
    as_of: str,
    external: Dict[str, Any],
    cache_dir: Optional[Path],
) -> None:
    path = _cache_file(symbol, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "symbol": symbol,
        "as_of": _date_text(as_of),
        "fetched_at": external.get("fetched_at") or datetime.now().isoformat(timespec="seconds"),
        "external": external,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


_HISTORICAL_INDUSTRY_MISSING = "缺少历史时点行业成分版本；不使用现时 ticker_meta 重构行业背离。"


def historical_context(payload: Any, clock: ResearchClock, *, symbol: str = "") -> Dict[str, Any]:
    """Keep raw decision-day price windows and proven external cache vintages only."""
    if not isinstance(payload, dict) or not payload:
        return {}
    if not clock.historical:
        return payload
    if not clock.has_day(payload.get("as_of"), exact=True) or (symbol and payload.get("symbol") != symbol):
        return {}
    result = {"symbol": payload.get("symbol"), "as_of": payload.get("as_of"),
              "industry": {"available": False, "reason": _HISTORICAL_INDUSTRY_MISSING}}
    long_term = payload.get("long_term")
    if (isinstance(long_term, dict) and long_term.get("available") and long_term.get("adjust") == "none"
            and clock.has_day(long_term.get("as_of"), exact=True)
            and all(not long_term.get(key) or clock.available(long_term[key])
                    for key in ("available_at", "generated_at", "fetched_at"))):
        safe_terms = dict(long_term)
        for key in ("year1", "year3"):
            window = safe_terms.get(key)
            if (not isinstance(window, dict)
                    or not all(clock.has_day(window.get(edge)) for edge in ("start", "end"))
                    or any(window.get(stamp) and not clock.available(window[stamp])
                           for stamp in ("available_at", "generated_at", "fetched_at"))):
                safe_terms[key] = {"available": False, "reason": "缺少符合截止日的日线窗口"}
        if any(safe_terms[key].get("available") for key in ("year1", "year3")):
            # The free-form headline may describe an excluded window.
            safe_terms.pop("summary", None)
            result["long_term"] = safe_terms
    stamp = payload.get("fetched_at")
    if (clock.available(stamp)
            and all(not payload.get(key) or clock.available(payload[key])
                    for key in ("available_at", "generated_at"))):
        external = _mask_future_pit(payload, clock.as_of.isoformat())
        result.update(chips=external["chips"], events=external["events"], fetched_at=stamp,
                      cache_hit=bool(payload.get("cache_hit")), cache_stale=bool(payload.get("cache_stale")))
    else:
        missing = _external_unavailable(_historical_cache_miss(clock.as_of.isoformat()))
        result.update(chips=missing["chips"], events=missing["events"], warning="历史日期全息外部证据未通过可用时刻校验。")
    result["ok"] = any((result.get(key) or {}).get("available") for key in ("long_term", "chips", "events"))
    return result


def _local_bundle(symbol: str, as_of: str, sector: Optional[str], *, historical: bool = False) -> Dict[str, Any]:
    try:
        long_term = long_term_context(symbol, as_of, historical=True) if historical else long_term_context(symbol, as_of)
    except Exception as exc:  # noqa: BLE001
        long_term = {"available": False, "reason": "长周期分位异常（%s: %s）" % (type(exc).__name__, exc)}
    if historical:
        return {"long_term": long_term, "industry": {"available": False, "reason": _HISTORICAL_INDUSTRY_MISSING}}
    try:
        industry = industry_context(symbol, as_of, sector)
    except Exception as exc:  # noqa: BLE001
        industry = {"available": False, "reason": "行业背离异常（%s: %s）" % (type(exc).__name__, exc)}
    return {"long_term": long_term, "industry": industry}


def build(
    symbol: str,
    as_of: Optional[str] = None,
    *,
    sector: Optional[str] = None,
    name: Optional[str] = None,
    network: bool = False,
    cache_dir: Optional[Path] = None,
    now: Optional[datetime] = None,
    timeout: float = HTTP_TIMEOUT,
) -> Dict[str, Any]:
    """Assemble the holographic bundle. Never raises for data failures."""
    clock = research_clock(as_of, now=now)
    as_of_text = clock.as_of.isoformat() if clock.as_of else (clock.now.date().isoformat() if not clock.historical else "")
    symbol = str(symbol)
    if clock.historical and clock.as_of is None:
        return {"ok": False, "symbol": symbol, "as_of": "", "warning": "历史决策日期无效；全息证据暂缺。"}
    local = _local_bundle(symbol, as_of_text, None, historical=True) if clock.historical else _local_bundle(symbol, as_of_text, sector)
    cached = _read_cache(symbol, as_of_text, cache_dir)
    age = _cache_age_seconds(cached, now) if cached else None
    cache_fresh = bool(cached and age is not None and 0 <= age <= CACHE_TTL_SECONDS)
    cache_hit = False
    cache_stale = False
    warning = ""
    external: Optional[Dict[str, Any]] = None

    cache_pit = bool(cached and clock.available(cached.get("fetched_at")) and (
        not cached["external"].get("fetched_at") or clock.available(cached["external"]["fetched_at"])
    ))

    if clock.historical:
        if cached and cache_pit:
            external = _mask_future_pit(dict(cached.get("external") or {}), as_of_text)
            cache_hit = True
            cache_stale = not cache_fresh
            if not (external.get("chips") or {}).get("available") and not (external.get("events") or {}).get("available"):
                warning = "历史缓存已命中但公告日均晚于决策日，相关字段按“历史缓存未命中”处理。"
        else:
            reason = _historical_cache_miss(as_of_text)
            external = _external_unavailable(reason)
            warning = (
                "决策日为历史日期，外部筹码/事件不联网抓取以避免未来数据；"
                "本地无 fetched_at <= as_of 的快照，相关字段显示“历史缓存未命中”。"
            )
    elif cache_fresh:
        external = dict(cached.get("external") or {})
        cache_hit = True
    elif network:
        fetched = _fetch_external(symbol, as_of_text, timeout=timeout)
        if fetched.get("ok"):
            external = fetched
            try:
                _write_cache(symbol, as_of_text, fetched, cache_dir)
            except OSError:
                pass
        elif cached:
            external = dict(cached.get("external") or {})
            cache_hit = True
            cache_stale = True
            warning = "全息外部接口本次抓取失败，已使用本地旧缓存（%s），请勿当作最新数据。" % (
                cached.get("fetched_at") or "时间未知"
            )
        else:
            external = fetched
            warning = "全息外部数据抓取失败（%s）；相关字段显示“暂缺”，不影响本地技术面诊断。" % (
                fetched.get("reason") or "原因未返回"
            )
    elif cached:
        external = dict(cached.get("external") or {})
        cache_hit = True
        cache_stale = not cache_fresh
    else:
        external = _external_unavailable(
            "未联网抓取全息外部数据（北向/股东户数/预约披露/解禁）"
        )
        warning = "全息外部数据未抓取：Prompt 中相关字段显示“暂缺”。"

    external = external or _external_unavailable("无全息外部数据")
    chips = external.get("chips") or {"available": False}
    events = external.get("events") or {"available": False}
    long_term = local["long_term"]
    industry = ({"available": False, "reason": _HISTORICAL_INDUSTRY_MISSING}
                if clock.historical else local["industry"])
    ok = bool(
        long_term.get("available")
        or industry.get("available")
        or chips.get("available")
        or events.get("available")
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "symbol": symbol,
        "name": str(name or ""),
        "as_of": as_of_text,
        "sector": "" if clock.historical else sector or industry.get("sector") or "",
        "long_term": long_term,
        "chips": chips,
        "events": events,
        "industry": industry,
        "cache_hit": cache_hit,
        "cache_stale": cache_stale,
        "fetched_at": (cached or {}).get("fetched_at") if cache_hit and cached else external.get("fetched_at"),
        "sources": {
            "long_term": "本地 %s 日线缓存" % (long_term.get("adjust") or "qfq"),
            "industry": "DuckDB daily_bars(none) + ticker_meta",
            "chips_events": "东方财富公开数据中心（iFinD 同名接口未开放外部 REST）",
        },
        "warning": warning,
    }


def local_context(symbol: str, as_of: str, sector: Optional[str] = None) -> Dict[str, Any]:
    """Offline-only convenience wrapper used by collect_context."""
    return build(symbol, as_of, sector=sector, network=False)
