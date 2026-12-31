# -*- coding: utf-8 -*-
"""10-year PE_TTM percentile reconstructed from the official statements.

The official Fuyao API exposes only a *current* valuation snapshot, not a
historical valuation series.  This module therefore rebuilds an approximate
daily PE series from three local/official inputs:

* quarterly cumulative parent-holder net profit (turned into single quarters and
  then a report-date-aware TTM series, so a quarter is never used before it was
  published);
* local DuckDB unadjusted daily closes;
* the official current PE_TTM snapshot.

PE_t = PE_now * (close_t / close_now) * (shares_t / shares_now) * (TTM_now / TTM_t).

The balance sheet does not publish total_share, so the historical (weighted
average) share count is derived from the cumulative parent-holder net profit
divided by basic_eps, both reported year-to-date at the same period.  The share
base therefore rolls on each statement's report_date instead of assuming a
constant share count.  All failures are returned as an explicit status; the
caller must never invent a percentile.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from workbench.core import market_dump


def _ms_date(value: Any) -> Optional[str]:
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return None
    if ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _quarter_number(text: Any) -> Optional[int]:
    raw = str(text or "").strip().upper()
    for prefix in ("Q", ""):
        if raw.startswith(prefix) and raw[len(prefix):].isdigit():
            number = int(raw[len(prefix):])
            if 1 <= number <= 4:
                return number
    return None


def single_quarter_reports(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cumulative YTD statements -> one record per single fiscal quarter.

    The upstream quarterly endpoint returns cumulative year-to-date values
    (Q3 = 9 months).  Subtraction happens inside one fiscal year only.
    """
    by_year: Dict[int, List[Dict[str, Any]]] = {}
    for raw in rows or []:
        try:
            year = int(raw.get("fiscal_year"))
        except (TypeError, ValueError):
            continue
        quarter = _quarter_number(raw.get("fiscal_period"))
        if quarter is None:
            continue
        value = raw.get("parent_holder_net_profit")
        try:
            cumulative = float(value)
        except (TypeError, ValueError):
            continue
        report_date = _ms_date(raw.get("report_date_ms"))
        period_end = _ms_date(raw.get("period_end_ms"))
        if not report_date:
            continue
        by_year.setdefault(year, []).append(
            {
                "fiscal_year": year,
                "quarter": quarter,
                "cumulative": cumulative,
                "report_date": report_date,
                "period_end": period_end or report_date,
            }
        )
    out: List[Dict[str, Any]] = []
    for year, items in by_year.items():
        items.sort(key=lambda r: r["quarter"])
        prior = 0.0
        for item in items:
            single = item["cumulative"] - prior
            prior = item["cumulative"]
            out.append(
                {
                    "fiscal_year": year,
                    "quarter": item["quarter"],
                    "single_np": single,
                    "report_date": item["report_date"],
                    "period_end": item["period_end"],
                }
            )
    out.sort(key=lambda r: (r["period_end"], r["report_date"]))
    return out


def cumulative_share_reports(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Derive the weighted-average share count from official statements.

    The balance sheet carries no total_share column.  Cumulative parent-holder
    net profit and basic_eps are both year-to-date and share the same period, so
    shares = cumulative_np / basic_eps is the weighted average share count of
    that period.  Records with a missing/zero eps or a non-positive profit are
    skipped (not guessed).
    """
    out: List[Dict[str, Any]] = []
    for raw in rows or []:
        try:
            year = int(raw.get("fiscal_year"))
        except (TypeError, ValueError):
            continue
        quarter = _quarter_number(raw.get("fiscal_period"))
        if quarter is None:
            continue
        try:
            cumulative = float(raw.get("parent_holder_net_profit"))
            eps = float(raw.get("basic_eps"))
        except (TypeError, ValueError):
            continue
        if not eps or eps != eps or eps in (float("inf"), float("-inf")):
            continue
        shares = cumulative / eps
        if shares != shares or shares in (float("inf"), float("-inf")) or shares <= 0:
            continue
        report_date = _ms_date(raw.get("report_date_ms"))
        if not report_date:
            continue
        period_end = _ms_date(raw.get("period_end_ms")) or report_date
        out.append(
            {
                "fiscal_year": year,
                "quarter": quarter,
                "cumulative_np": cumulative,
                "basic_eps": eps,
                "shares": shares,
                "report_date": report_date,
                "period_end": period_end,
            }
        )
    out.sort(key=lambda r: (r["period_end"], r["report_date"]))
    return out


def shares_series(
    share_rows: Sequence[Dict[str, Any]], days: Sequence[str]
) -> List[Optional[float]]:
    """Share count usable on each day (latest report_date <= day), else None."""
    ordered = sorted(share_rows, key=lambda r: (r["report_date"], r["period_end"]))
    out: List[Optional[float]] = []
    for day in days:
        usable = [r for r in ordered if str(r["report_date"]) <= day]
        out.append(float(usable[-1]["shares"]) if usable else None)
    return out


def ttm_series(
    quarters: Sequence[Dict[str, Any]], days: Sequence[str]
) -> List[Optional[float]]:
    """Trailing-twelve-month net profit available on each calendar day.

    A report is usable strictly from its report_date (inclusive).  The TTM at a
    day is the sum of the latest four *single-quarter* records available then.
    """
    ordered = sorted(quarters, key=lambda r: (r["report_date"], r["period_end"]))
    out: List[Optional[float]] = []
    for day in days:
        usable = [r for r in ordered if str(r["report_date"]) <= day]
        usable.sort(key=lambda r: (r["period_end"], r["report_date"]))
        if len(usable) < 4:
            out.append(None)
            continue
        last4 = usable[-4:]
        out.append(float(sum(float(r["single_np"]) for r in last4)))
    return out


def _percentile(values: Sequence[float], current: float) -> Optional[float]:
    usable = [float(v) for v in values if v is not None and float(v) > 0]
    if not usable or current <= 0:
        return None
    below = sum(1 for v in usable if v <= current)
    return below / len(usable)


def build_pe_history(
    symbol: str,
    as_of: Optional[str] = None,
    *,
    years: int = 10,
    api: Any = None,
    close_loader: Any = None,
) -> Dict[str, Any]:
    """Return an approximate PE_TTM percentile, or an explicit failure status."""
    if api is None:
        from workbench.core import hithink_api as api  # noqa: F811

    end_day = str(as_of or date.today().isoformat())[:10]
    try:
        end = date.fromisoformat(end_day)
    except ValueError:
        return {"ok": False, "status": "BAD_AS_OF", "reason": "as_of 不是有效日期：%s" % as_of}
    start = end - timedelta(days=365 * int(years))
    start_day = start.isoformat()
    start_ms = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)

    try:
        statements = api.income_statements(
            symbol, period="quarterly", start_ms=start_ms, end_ms=end_ms
        )
    except Exception as exc:  # noqa: BLE001 - caller shows the exact status
        return {
            "ok": False,
            "status": "API_FAILED",
            "reason": "官方季度利润表获取失败：%s" % exc,
        }
    quarters = single_quarter_reports(statements)
    if len(quarters) < 8:
        return {
            "ok": False,
            "status": "INSUFFICIENT_HISTORY",
            "reason": "单季归母净利润记录不足（%d 条，至少需要 8 条）。" % len(quarters),
        }
    share_rows = cumulative_share_reports(statements)
    if not share_rows:
        return {
            "ok": False,
            "status": "SHARE_BASE_EMPTY",
            "reason": "财报缺少 basic_eps 或累计归母净利润，无法反推历史股本。",
        }

    try:
        if close_loader is not None:
            frame = close_loader(symbol, start_day, end_day)
        else:
            frame = market_dump.load_symbol_history(symbol, start_day, end_day, "none")
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": "LOCAL_DATA_FAILED",
            "reason": "本地 DuckDB 日线读取失败：%s" % exc,
        }
    if frame is None or len(frame) < 250:
        return {
            "ok": False,
            "status": "LOCAL_DATA_EMPTY",
            "reason": "本地 DuckDB 近 %d 年日线不足（%d 根）。" % (years, 0 if frame is None else len(frame)),
        }
    days = [str(x)[:10] for x in frame["date"].tolist()]
    closes = [float(x) for x in frame["close"].tolist()]
    ttm = ttm_series(quarters, days)
    shares = shares_series(share_rows, days)
    if not shares or shares[-1] is None:
        return {
            "ok": False,
            "status": "SHARE_BASE_EMPTY",
            "reason": "决策日前没有可用的 basic_eps / 累计归母净利润记录，无法反推当期股本。",
        }

    try:
        snapshot = api.valuation_snapshot([symbol])
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": "API_FAILED",
            "reason": "官方估值快照获取失败：%s" % exc,
        }
    code = str(symbol).split(".")[0]
    val = (snapshot or {}).get(code) or {}
    pe_now = val.get("pe_ttm")
    try:
        pe_now = float(pe_now)
    except (TypeError, ValueError):
        return {"ok": False, "status": "VALUATION_EMPTY", "reason": "官方估值快照没有 PE(TTM)。"}
    if pe_now <= 0:
        return {
            "ok": False,
            "status": "PE_NEGATIVE",
            "reason": "当前 PE 为负，公司亏损，估值失效。",
            "current_pe": pe_now,
        }

    current_ttm = ttm[-1]
    current_close = closes[-1]
    if not current_ttm or current_ttm <= 0 or current_close <= 0:
        return {
            "ok": False,
            "status": "TTM_EMPTY",
            "reason": "决策日缺少可用 TTM 归母净利润或收盘价，无法重建历史 PE。",
        }

    current_shares = shares[-1]
    series: List[Optional[float]] = []
    for close, profit, share_t in zip(closes, ttm, shares):
        if profit is None or profit <= 0 or close <= 0 or share_t is None or share_t <= 0:
            series.append(None)
            continue
        series.append(
            pe_now
            * (close / current_close)
            * (share_t / current_shares)
            * (current_ttm / profit)
        )
    usable = [v for v in series if v is not None and v > 0]
    if len(usable) < 250:
        return {
            "ok": False,
            "status": "SAMPLE_TOO_SHORT",
            "reason": "可计算 PE 的交易日不足（%d 天，至少需要 250 天）。" % len(usable),
        }
    current_pe = pe_now
    percentile = _percentile(usable, current_pe)
    usable_sorted = sorted(usable)
    median = usable_sorted[len(usable_sorted) // 2]
    latest_quarter = quarters[-1]
    return {
        "ok": True,
        "status": "OK",
        "current_pe": round(current_pe, 4),
        "percentile": round(float(percentile), 4) if percentile is not None else None,
        "sample_days": len(usable),
        "sample_start": days[0],
        "sample_end": days[-1],
        "min_pe": round(min(usable), 4),
        "median_pe": round(median, 4),
        "max_pe": round(max(usable), 4),
        "ttm_np": round(current_ttm, 2),
        "ttm_report": "%sQ%d" % (latest_quarter["fiscal_year"], latest_quarter["quarter"]),
        "ttm_report_date": latest_quarter["report_date"],
        "shares_current": round(float(current_shares), 2),
        "share_method": "累计归母净利润/basic_eps",
        "share_observations": len(share_rows),
        "share_period": "%sQ%d" % (share_rows[-1]["fiscal_year"], share_rows[-1]["quarter"]),
        "assumption": (
            "股本按财报累计归母净利润/basic_eps 反推（当期加权平均股本），于报告披露日滚动；"
            "PE_t = PE_now × (close_t / close_now) × (shares_t / shares_now) × (TTM_now / TTM_t)，"
            "当前 PE 锚定官方快照"
        ),
    }
