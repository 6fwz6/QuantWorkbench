# -*- coding: utf-8 -*-
"""V6.9.2 deep financial quality: PIT statements, safe ratios, forecast anchor.

All public functions are pure in the sense that every network edge can be
injected; the default path uses the official THS API and falls back to
AkShare only when the official statements fail.  No value is ever estimated:
a missing source field produces None plus an explicit status string.

PIT convention
--------------
The official statement payload has no field literally named pub_date.  Its
report_date_ms is the publication timestamp used by the provider (verified
for a 2026Q3 release: 2026-10-29 vs period end 2026-09-30).  We therefore treat
report_date_ms as the disclosure day and require it to be <= as_of.  If it
is absent, never substitute the accounting period for its disclosure date.
Historical analysis drops undisclosed and future rows. The current view may
still show missing-date source rows, explicitly marked as unverified.
"""
from __future__ import annotations

import math
import re
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from workbench.core.research_clock import ResearchClock, provider_datetime, research_clock

QUARTERS = 8
CACHE_TTL_SECONDS = 1800.0
TARGET_PRICE_LOOKBACK_DAYS = 180
# V7.4.1: a single stock cannot carry thousands of broker notes, and a 3600x
# min/max spread means the interface returned unrelated instruments.
TARGET_PRICE_MAX_SPREAD = 20.0
TARGET_PRICE_MAX_ROWS = 500
STATEMENT_ERROR_LABEL = "暂缺"

FINANCIAL_SECTOR_KEYWORDS = (
    "银行", "保险", "证券", "多元金融", "金融服务", "资本市场服务", "金融行业",
)
FINANCIAL_NOT_APPLICABLE = "金融行业不适用深度财务质量指标"

_METRIC_INDEX_CACHE: Dict[str, Any] = {}
_METRIC_INDEX_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _num(value: Any) -> Optional[float]:
    """Finite float or None; never raises and never coerces blank to zero."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip().replace(",", "").replace("，", "")
    if not text or text.lower() in {"nan", "none", "null", "--", "-", "暂缺", "缺失"}:
        return None
    multiplier = 1.0
    if text.endswith("亿"):
        multiplier = 100000000.0
        text = text[:-1]
    elif text.endswith("万"):
        multiplier = 10000.0
        text = text[:-1]
    elif text.endswith("%"):
        text = text[:-1]
    try:
        number = float(text) * multiplier
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_div(numerator: Any, denominator: Any) -> Optional[float]:
    """Guarded division: None on missing input or a zero denominator."""
    top = _num(numerator)
    bottom = _num(denominator)
    if top is None or bottom is None:
        return None
    if abs(bottom) < 1e-12:
        return None
    result = top / bottom
    return result if math.isfinite(result) else None


def _day(value: Any) -> Optional[str]:
    """Normalize ms / yyyyMMdd / ISO date to YYYY-MM-DD."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        try:
            if number > 100000000000:
                number = number / 1000.0
            if number > 100000000:
                # Provider timestamps are midnight Beijing time; UTC would
                # shift 2026-09-30 to 2026-09-29 and break period matching.
                tz = timezone(timedelta(hours=8))
                return datetime.fromtimestamp(number, tz=tz).date().isoformat()
        except (OverflowError, OSError, ValueError):
            return None
        return None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{8}", text):
        try:
            return datetime.strptime(text, "%Y%m%d").date().isoformat()
        except ValueError:
            return None
    if re.fullmatch(r"\d{10,13}", text):
        try:
            return _day(float(text))
        except (TypeError, ValueError):
            return None
    match = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
        except ValueError:
            return None
    return None


def _lower_map(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in row.items()}


def _get(row: Mapping[str, Any], *names: Any) -> Any:
    if not isinstance(row, Mapping):
        return None
    lowered = _lower_map(row)
    for name in names:
        if name is None:
            continue
        key = str(name).strip().lower()
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return None


def _find_col(row: Mapping[str, Any], *needles: str) -> Any:
    if not isinstance(row, Mapping):
        return None
    for name in row.keys():
        text = str(name)
        if all(needle in text for needle in needles):
            return row.get(name)
    return None


def _disclosure(row: Mapping[str, Any]) -> Optional[datetime]:
    # report_date/REPORT_DATE describe accounting periods, not publication.
    dates = (provider_datetime(_get(row, field)) for field in (
        "report_date_ms", "published_at", "pub_date", "notice_date", "publish_date", "公告日期", "披露日期",
    ))
    return max((value for value in dates if value is not None), default=None)


def _publication_usable(moment: Optional[datetime], clock: ResearchClock) -> bool:
    if moment is None:
        return not clock.historical
    cutoff = clock.cutoff
    if cutoff is None or moment.date() > (clock.as_of or clock.now.date()):
        return False
    # In a live feed the row is already observable; a date-only label on the
    # current day is not a prediction of a future time. Historical is day-end.
    return moment <= cutoff or (not clock.historical and moment.time() == datetime.max.time())


def period_available(period: Mapping[str, Any], clock: ResearchClock) -> bool:
    if not isinstance(period, Mapping) or not clock.has_day(period.get("period_end")):
        return False
    if not clock.historical:
        return True
    publication = _disclosure(period)
    return bool(not period.get("pub_date_inferred") and period.get("publication_verified") is not False
                and clock.available(publication) and publication.date().isoformat() >= period["period_end"])


def _normalize_period_row(row: Mapping[str, Any], kind: str) -> Optional[Dict[str, Any]]:
    """One raw statement row -> compact normalized row (no estimation)."""
    if not isinstance(row, Mapping):
        return None
    period_end = _day(_get(
        row, "period_end_ms", "period_end", "report_date", "REPORT_DATE",
        "end_date",
    ))
    if period_end is None:
        return None
    publication = _disclosure(row)
    fiscal_year = _num(_get(row, "fiscal_year"))
    fiscal_period = _clean_text(_get(row, "fiscal_period", "report_type", "REPORT_TYPE"))
    out: Dict[str, Any] = {
        "period_end": period_end,
        "pub_date": publication.date().isoformat() if publication is not None else None,
        "published_at": publication.isoformat() if publication is not None else None,
        "publication_verified": publication is not None,
        "pub_date_inferred": False,
        "fiscal_year": int(fiscal_year) if fiscal_year is not None else None,
        "fiscal_period": fiscal_period or None,
        "kind": kind,
    }
    if kind == "income":
        out.update({
            "revenue": _num(_get(row, "operating_income", "OPERATING_INCOME", "TOTAL_OPERATE_INCOME")),
            "operating_profit": _num(_get(row, "operating_profit", "OPERATE_PROFIT")),
            "net_profit": _num(_get(row, "net_profit", "NETPROFIT")),
            "parent_net_profit": _num(_get(row, "parent_holder_net_profit", "PARENT_NETPROFIT")),
            "deducted_net_profit": _num(_get(row, "deducted_net_profit", "DEDUCT_PARENT_NETPROFIT")),
            "basic_eps": _num(_get(row, "basic_eps", "BASIC_EPS")),
        })
    elif kind == "balance":
        out.update({
            "assets_total": _num(_get(row, "assets_total", "TOTAL_ASSETS")),
            "total_debt": _num(_get(row, "total_debt", "TOTAL_LIABILITIES")),
            "current_assets": _num(_get(row, "total_current_assets", "TOTAL_CURRENT_ASSETS")),
            "cash": _num(_get(row, "cash", "MONETARYFUNDS")),
            "accounts_receivable": _num(_get(row, "accounts_receivable", "ACCOUNTS_RECE")),
            "advance_receipts": _num(_get(
                row, "advance_receipts", "pre_receipts", "ADVANCE_RECEIVABLES",
            )),
            "contract_liabilities": _num(_get(row, "contract_liabilities", "CONTRACT_LIAB")),
            "holder_equity_total": _num(_get(row, "holder_equity_total", "TOTAL_EQUITY")),
        })
    elif kind == "cash":
        out.update({
            "ocf": _num(_get(row, "act_cash_flow_net", "NETCASH_OPERATE")),
            "icf": _num(_get(row, "invest_cash_flow_net", "NETCASH_INVEST")),
            "fcf_net": _num(_get(row, "financing_cash_flow_net", "NETCASH_FINANCE")),
            "capex": _num(_get(
                row, "pay_fixed_assets_etc_cash", "CONSTRUCT_LONG_ASSET",
                "pay_construct_long_asset",
            )),
        })
    return out


def _rows_from(value: Any) -> List[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        for key in ("item", "items", "data", "rows", "list"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                return [r for r in candidate if isinstance(r, Mapping)]
        return []
    if isinstance(value, (list, tuple)):
        return [r for r in value if isinstance(r, Mapping)]
    return []


def _pick_periods(rows: Iterable[Mapping[str, Any]], kind: str, as_of: str,
                  *, clock: Optional[ResearchClock] = None) -> List[Dict[str, Any]]:
    clock = clock or research_clock(as_of)
    by_period: Dict[str, Dict[str, Any]] = {}
    for raw in rows:
        item = _normalize_period_row(raw, kind)
        if item is None or not clock.has_day(item["period_end"]):
            continue
        publication = provider_datetime(item["published_at"])
        if not _publication_usable(publication, clock) or (publication and publication.date().isoformat() < item["period_end"]):
            continue
        current = by_period.get(item["period_end"])
        if current is None or (item["published_at"] or "") > (current["published_at"] or ""):
            by_period[item["period_end"]] = item
    return sorted(by_period.values(), key=lambda r: r["period_end"], reverse=True)[:QUARTERS]


def _merge_periods(income: List[Dict[str, Any]], balance: List[Dict[str, Any]],
                   cash: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    map_: Dict[str, Dict[str, Any]] = {}
    for kind, rows in (("income", income), ("balance", balance), ("cash", cash)):
        for row in rows:
            key = row["period_end"]
            target = map_.setdefault(key, {
                "period_end": key,
                "pub_date": row["pub_date"],
                "published_at": row["published_at"],
                "publication_verified": row["publication_verified"],
                "pub_date_inferred": False,
                "fiscal_year": row.get("fiscal_year"),
                "fiscal_period": row.get("fiscal_period"),
            })
            if (row["published_at"] or "") > (target["published_at"] or ""):
                target["pub_date"] = row["pub_date"]
                target["published_at"] = row["published_at"]
            target["publication_verified"] &= row["publication_verified"]
            target[kind] = row
    return sorted(map_.values(), key=lambda r: r["period_end"], reverse=True)


# --------------------------------------------------------------------------- #
# official API
# --------------------------------------------------------------------------- #
def _official_bundle(symbol: str, as_of: str, api: Any,
                     errors: List[Dict[str, Any]]) -> Dict[str, Any]:
    tables: Dict[str, List[Mapping[str, Any]]] = {}
    for kind, attr in (
        ("income", "income_statements"),
        ("balance", "balance_sheets"),
        ("cash", "cash_flow_statements"),
    ):
        fn = getattr(api, attr, None) if api is not None else None
        if fn is None:
            errors.append({"section": "official:%s" % kind, "error": "official API has no %s" % attr})
            tables[kind] = []
            continue
        try:
            tables[kind] = _rows_from(fn(symbol, period="quarterly", limit=QUARTERS))
        except Exception as exc:  # noqa: BLE001 - explicit degradation
            errors.append({"section": "official:%s" % kind, "error": "%s: %s" % (type(exc).__name__, exc)})
            tables[kind] = []
    income = _pick_periods(tables["income"], "income", as_of)
    balance = _pick_periods(tables["balance"], "balance", as_of)
    cash = _pick_periods(tables["cash"], "cash", as_of)
    periods = _merge_periods(income, balance, cash)
    return {
        "source": "hithink" if any((income, balance, cash)) else "none",
        "periods": periods,
        "count": len(periods),
        "ok": any((income, balance, cash)),
    }


# --------------------------------------------------------------------------- #
# AkShare fallback / external audit
# --------------------------------------------------------------------------- #
def _ak_symbol(symbol: str) -> str:
    code = re.sub(r"\D", "", str(symbol or ""))[:6]
    if not code:
        raise ValueError("empty symbol")
    if code.startswith(("6", "9", "5")):
        return "SH" + code
    if code.startswith(("4", "8", "92")):
        return "BJ" + code
    return "SZ" + code


def _ak_frame(value: Any) -> List[Mapping[str, Any]]:
    if value is None:
        return []
    try:
        if hasattr(value, "to_dict"):
            return [r for r in value.to_dict("records") if isinstance(r, Mapping)]
    except Exception:  # noqa: BLE001 - a bad frame is a data error, not a crash
        return []
    return []


def _akshare_bundle(symbol: str, as_of: str, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "akshare", "error": "import akshare failed: %s" % exc})
        return {"source": "none", "periods": [], "count": 0, "ok": False}
    thscode = _ak_symbol(symbol)
    specs = (
        ("income", "stock_profit_sheet_by_report_em"),
        ("balance", "stock_balance_sheet_by_report_em"),
        ("cash", "stock_cash_flow_sheet_by_report_em"),
    )
    tables: Dict[str, List[Mapping[str, Any]]] = {}
    for kind, attr in specs:
        fn = getattr(ak, attr, None)
        if fn is None:
            errors.append({"section": "akshare:%s" % kind, "error": "akshare has no %s" % attr})
            tables[kind] = []
            continue
        try:
            tables[kind] = _ak_frame(fn(symbol=thscode))
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "akshare:%s" % kind, "error": "%s: %s" % (type(exc).__name__, exc)})
            tables[kind] = []
    income = _pick_periods(tables["income"], "income", as_of)
    balance = _pick_periods(tables["balance"], "balance", as_of)
    cash = _pick_periods(tables["cash"], "cash", as_of)
    periods = _merge_periods(income, balance, cash)
    return {
        "source": "akshare" if any((income, balance, cash)) else "none",
        "periods": periods,
        "count": len(periods),
        "ok": any((income, balance, cash)),
        "tables": tables,
    }


def _external_bundle(symbol: str, as_of: str,
                     errors: List[Dict[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    """Eastmoney income + balance rows, PIT-filtered by NOTICE_DATE.

    The balance sheet is needed because the official API has no
    advance-receipts / contract-liability field, and the task requires a
    real debt ratio.  A missing piece simply stays None.
    """
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "external", "error": "import akshare failed: %s" % exc})
        return {"income": [], "balance": []}
    out: Dict[str, List[Mapping[str, Any]]] = {"income": [], "balance": []}
    for kind, attr in (
        ("income", "stock_profit_sheet_by_report_em"),
        ("balance", "stock_balance_sheet_by_report_em"),
    ):
        fn = getattr(ak, attr, None)
        if fn is None:
            errors.append({"section": "external:%s" % kind, "error": "akshare has no %s" % attr})
            continue
        try:
            rows = _ak_frame(fn(symbol=_ak_symbol(symbol)))
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "external:%s" % kind, "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        out[kind] = _eligible_external(rows, research_clock(as_of))
    return out


def _eligible_external(rows: Iterable[Mapping[str, Any]], clock: ResearchClock) -> List[Mapping[str, Any]]:
    usable = []
    for row in rows:
        report_day = _day(_get(row, "REPORT_DATE", "report_date"))
        publication = provider_datetime(_get(row, "NOTICE_DATE", "公告日期", "披露日期"))
        if (clock.has_day(report_day) and _publication_usable(publication, clock)
                and (publication is None or publication.date().isoformat() >= report_day)):
            usable.append((publication.isoformat() if publication else "", row))
    usable.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in usable]


def _external_rows(symbol: str, as_of: str, errors: List[Dict[str, Any]]) -> List[Mapping[str, Any]]:
    return _external_bundle(symbol, as_of, errors).get("income") or []


def _supplement_balance(latest: Dict[str, Any],
                        balance_rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Fill official balance gaps from the external balance sheet (same period).

    Only fields that are actually missing are filled, and the source is
    recorded; nothing is overwritten and nothing is estimated.
    """
    balance = latest.get("balance")
    if not isinstance(balance, dict) or not balance_rows:
        return []
    period = str(latest.get("period_end") or "")
    match = None
    for row in balance_rows:
        if _day(_get(row, "REPORT_DATE", "report_date")) == period:
            match = row
            break
    if match is None:
        return []
    filled: List[str] = []
    aliases = {
        "advance_receipts": ("ADVANCE_RECEIVABLES", "advance_receipts"),
        "contract_liabilities": ("CONTRACT_LIAB", "contract_liabilities"),
        "total_debt": ("TOTAL_LIABILITIES", "total_debt"),
        "assets_total": ("TOTAL_ASSETS", "assets_total"),
    }
    for field, names in aliases.items():
        if _num(balance.get(field)) is not None:
            continue
        value = _num(_get(match, *names))
        if value is not None:
            balance[field] = value
            filled.append(field)
    if filled:
        balance["supplemented_fields"] = filled
        balance["supplemented_source"] = "东方财富资产负债表"
        publication = _disclosure(match)
        if publication is not None:
            balance["supplement_published_at"] = publication.isoformat()
            original = _disclosure(latest)
            if original is None or publication > original:
                latest["published_at"] = publication.isoformat()
                latest["pub_date"] = publication.date().isoformat()
    return filled


def _audit_external(official_latest: Mapping[str, Any], external_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    income = official_latest.get("income") or {}
    official = _num(income.get("parent_net_profit"))
    period = str(official_latest.get("period_end") or "")
    if official is None:
        return {
            "ok": False, "status": "暂缺", "conflict": False,
            "reason": "官方归母净利润缺失，无法做多源交叉审计。",
            "official": None, "external": None, "diff_pct": None,
        }
    external = None
    publication = None
    for row in external_rows:
        if _day(_get(row, "REPORT_DATE", "report_date")) == period:
            external = _num(_get(row, "PARENT_NETPROFIT", "parent_net_profit"))
            publication = _disclosure(row)
            break
    if external is None:
        return {
            "ok": False, "status": "暂缺", "conflict": False,
            "reason": "东方财富未返回同期（%s）归母净利润，无法交叉审计。" % period,
            "official": official, "external": None, "diff_pct": None,
        }
    diff = external - official
    diff_pct = _safe_div(diff, official)
    conflict = bool(diff_pct is not None and abs(diff_pct) > 0.05)
    return {
        "ok": True, "status": "OK", "conflict": conflict,
        "reason": "" if diff_pct is not None else "官方净利润为 0，无法计算相对差异。",
        "official": official, "external": external,
        "diff": diff, "diff_pct": diff_pct,
        "published_at": publication.isoformat() if publication is not None else None,
        "warning": (
            "⚠️ 财务数据多源冲突（官方 vs 外源），请查阅原始财报核实。"
            if conflict else ""
        ),
    }


# --------------------------------------------------------------------------- #
# forecast and target price
# --------------------------------------------------------------------------- #
def _forecast(symbol: str, as_of: str, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "forecast", "error": "import akshare failed: %s" % exc})
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（AkShare 不可用）"}
    code = re.sub(r"\D", "", str(symbol or ""))[:6]
    try:
        frame = ak.stock_profit_forecast_ths(symbol=code, indicator="业绩预测详表-机构")
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "forecast", "error": "%s: %s" % (type(exc).__name__, exc)})
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（同花顺预测接口失败）"}
    rows = _ak_frame(frame)
    if not rows:
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（同花顺未返回机构预测）"}
    sample = rows[0]
    date_col = next((c for c in sample.keys()
                     if any(label in str(c) for label in ("报告日期", "发布日期", "公告日期"))), None)
    year_cols: List[tuple] = []
    for col in sample.keys():
        text = str(col)
        if "预测年报净利润" in text and "预测" in text:
            match = re.search(r"(20\d{2})", text)
            if match:
                year_cols.append((int(match.group(1)), col))
    if not year_cols:
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（预测明细无净利润列）"}
    year_cols.sort()
    cutoff_year = int(as_of[:4]) if re.match(r"\d{4}", as_of or "") else 9999
    eligible_years = [y for y, _ in year_cols if y >= cutoff_year]
    target_year = eligible_years[0] if eligible_years else year_cols[-1][0]
    value_col = dict(year_cols)[target_year]
    values: List[float] = []
    publications: List[datetime] = []
    used_rows = 0
    clock = research_clock(as_of)
    for row in rows:
        publication = provider_datetime(_get(row, date_col)) if date_col else None
        if not _publication_usable(publication, clock):
            continue
        value = _num(_get(row, value_col))
        if value is not None:
            values.append(value)
            if publication is not None:
                publications.append(publication)
            used_rows += 1
    if not values:
        return {
            "ok": False, "status": "暂缺", "year": int(target_year),
            "reason": "预期数据暂缺（无 %d 年预测值满足 as_of 时点）" % int(target_year),
        }
    return {
        "ok": True, "status": "OK", "source": "同花顺机构预测",
        "year": int(target_year), "count": used_rows,
        "mean": sum(values) / len(values),
        "min": min(values), "max": max(values),
        "published_at": max(publications).isoformat() if len(publications) == used_rows else None,
        "pit_note": "按机构报告日期 <= as_of 过滤；预测本身不是已披露事实，仅作预期锚。",
    }


def _target_price(symbol: str, as_of: str, errors: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "target_price", "error": "import akshare failed: %s" % exc})
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（AkShare 不可用）"}
    code = re.sub(r"\D", "", str(symbol or ""))[:6]
    try:
        frame = ak.stock_institute_recommend_detail(symbol=code)
    except Exception as exc:  # noqa: BLE001
        errors.append({"section": "target_price", "error": "%s: %s" % (type(exc).__name__, exc)})
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（目标价接口失败）"}
    rows = _ak_frame(frame)
    return _aggregate_target_prices(rows, as_of=as_of)


def _aggregate_target_prices(rows: List[Mapping[str, Any]], *,
                             as_of: str) -> Dict[str, Any]:
    """V7.4.1: pure aggregation so the dedupe and plausibility gate are testable."""
    values: List[float] = []
    publications: List[datetime] = []
    used_rows = 0
    # V7.4.1: the raw table is one row per research note, not per institution,
    # and an occasional malformed row carries a nonsensical target price.  Keep
    # both facts visible instead of silently averaging them into a fake "1322 家".
    latest_by_org: Dict[str, Any] = {}
    lower_day = None
    as_of_day = _day(as_of)
    if as_of_day:
        try:
            lower_day = (date.fromisoformat(as_of_day) - timedelta(days=TARGET_PRICE_LOOKBACK_DAYS)).isoformat()
        except ValueError:
            lower_day = None
    clock = research_clock(as_of)
    for row in rows:
        publication = provider_datetime(_get(row, "评级日期", "报告日期", "日期"))
        report_day = publication.date().isoformat() if publication else None
        if not _publication_usable(publication, clock):
            continue
        if report_day is not None and lower_day is not None and report_day < lower_day:
            continue
        value = _num(_get(row, "目标价", "目标价格"))
        if value is None:
            continue
        values.append(value)
        if publication is not None:
            publications.append(publication)
        used_rows += 1
        org = _clean_text(_get(row, "评级机构", "机构名称", "研究机构", "机构"))
        if org:
            kept = latest_by_org.get(org)
            if kept is None or str(report_day or "") >= str(kept[0] or ""):
                latest_by_org[org] = (report_day or "", value)
    if not values:
        return {"ok": False, "status": "暂缺", "reason": "预期数据暂缺（无 as_of 前有效目标价）"}
    sample = [item[1] for item in latest_by_org.values()] if latest_by_org else list(values)
    low, high = min(sample), max(sample)
    spread = None
    if low > 0:
        spread = high / low
    anomaly_reasons: List[str] = []
    if low <= 0:
        anomaly_reasons.append("样本含非正目标价（%.2f）" % low)
    if spread is not None and spread > TARGET_PRICE_MAX_SPREAD:
        anomaly_reasons.append("最高/最低相差 %.0f 倍（> %.0f 倍）" % (spread, TARGET_PRICE_MAX_SPREAD))
    if used_rows > TARGET_PRICE_MAX_ROWS:
        anomaly_reasons.append("原始记录 %d 条（> %d 条），单只个股不可能有这么多有效研报" % (
            used_rows, TARGET_PRICE_MAX_ROWS))
    return {
        "ok": True,
        "status": "口径异常" if anomaly_reasons else "OK",
        "source": "东方财富机构评级",
        "count": len(latest_by_org) if latest_by_org else used_rows,
        "rows": used_rows,
        "institutions": len(latest_by_org),
        "sample": len(sample),
        "mean": sum(sample) / len(sample),
        "min": low, "max": high,
        "published_at": max(publications).isoformat() if len(publications) == used_rows else None,
        "spread_ratio": spread,
        "anomaly": bool(anomaly_reasons),
        "anomaly_reason": "；".join(anomaly_reasons),
        "pit_note": "按评级日期 <= as_of 过滤；同一机构只保留最新一条，条数不等于机构家数；仅代表卖方预期，不是事实。",
    }


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _metric_status(value: Any) -> str:
    return "OK" if _num(value) is not None else STATEMENT_ERROR_LABEL


def _metrics(period: Mapping[str, Any], financial_sector: bool) -> Dict[str, Any]:
    if financial_sector:
        return {
            "applicable": False,
            "not_applicable": FINANCIAL_NOT_APPLICABLE,
            "accrual_margin": None,
            "fcf": None,
            "real_debt_ratio": None,
            "status": FINANCIAL_NOT_APPLICABLE,
        }
    income = period.get("income") or {}
    balance = period.get("balance") or {}
    cash = period.get("cash") or {}
    net_profit = _num(income.get("parent_net_profit"))
    ocf = _num(cash.get("ocf"))
    assets = _num(balance.get("assets_total"))
    total_debt = _num(balance.get("total_debt"))
    capex = _num(cash.get("capex"))
    advance = _num(balance.get("advance_receipts"))
    contract = _num(balance.get("contract_liabilities"))
    advances = None
    if advance is not None or contract is not None:
        advances = (advance or 0.0) + (contract or 0.0)

    accrual = _safe_div((net_profit - ocf) if (net_profit is not None and ocf is not None) else None, assets)
    fcf = (ocf - capex) if (ocf is not None and capex is not None) else None
    real_debt = _safe_div((total_debt - advances) if (total_debt is not None and advances is not None) else None, assets)

    reasons = []
    if accrual is None:
        reasons.append("应计利润率暂缺（净利润/经营现金流/总资产任一缺失或总资产为 0）")
    if fcf is None:
        reasons.append("自由现金流暂缺（经营现金流或资本开支缺失）")
    if real_debt is None:
        reasons.append("真实负债率暂缺（总负债/预收或合同负债/总资产任一缺失或总资产为 0）")
    return {
        "applicable": True,
        "not_applicable": "",
        "accrual_basis": {
            "period_end": str(period.get("period_end") or ""),
            "net_profit": net_profit,
            "ocf": ocf,
            "assets_total": assets,
            "same_period": True,
            "note": "归母净利润、经营现金流净额与总资产同取该报告期（年初至今口径）；"
                    "跨报告期不混算。",
        },
        "accrual_margin": accrual,
        "accrual_status": _metric_status(accrual),
        "fcf": fcf,
        "fcf_status": _metric_status(fcf),
        "real_debt_ratio": real_debt,
        "real_debt_status": _metric_status(real_debt),
        "raw": {
            "net_profit": net_profit,
            "ocf": ocf,
            "assets_total": assets,
            "total_debt": total_debt,
            "capex": capex,
            "advance_receipts": advance,
            "contract_liabilities": contract,
        },
        "reasons": reasons,
        "status": "OK" if all(_num(v) is not None for v in (accrual, fcf, real_debt)) else "PARTIAL",
    }


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def analyze(symbol: str, as_of: str, *, sector: str = "",
            api: Any = None, allow_network: bool = True,
            official_provider: Any = None, akshare_provider: Any = None,
            external_provider: Any = None, forecast_provider: Any = None,
            target_provider: Any = None) -> Dict[str, Any]:
    """Build the deep-financial bundle consumed by ai_prompt_builder.

    Every provider is injectable for tests.  When allow_network is False
    the function never imports AkShare and never touches the network.
    """
    as_of_day = _day(as_of) or str(as_of or "").strip()
    clock = research_clock(as_of_day or None)
    if not as_of_day:
        as_of_day = clock.now.date().isoformat()
        clock = research_clock(as_of_day, now=clock.now)
    symbol_text = re.sub(r"\D", "", str(symbol or ""))[:6]
    errors: List[Dict[str, Any]] = []
    warnings: List[str] = []
    sector_text = _clean_text(sector)

    financial_sector = any(word in sector_text for word in FINANCIAL_SECTOR_KEYWORDS)
    if financial_sector:
        bundle = {
            "ok": True, "source": "not_applicable", "periods": [], "count": 0,
        }
    else:
        if official_provider is not None:
            try:
                bundle = official_provider(symbol_text, as_of_day)
            except Exception as exc:  # noqa: BLE001
                errors.append({"section": "official", "error": "%s: %s" % (type(exc).__name__, exc)})
                bundle = {"source": "none", "periods": [], "count": 0, "ok": False}
        elif allow_network:
            if api is None:
                try:
                    from workbench.core import hithink_api as api_mod
                    api = api_mod
                except Exception as exc:  # noqa: BLE001
                    errors.append({"section": "official", "error": "import hithink_api failed: %s" % exc})
                    api = None
            bundle = _official_bundle(symbol_text, as_of_day, api, errors) if api is not None else {
                "source": "none", "periods": [], "count": 0, "ok": False,
            }
        else:
            bundle = {"source": "none", "periods": [], "count": 0, "ok": False}
            errors.append({"section": "official", "error": "network disabled and no official_provider"})

        if not bundle.get("ok") and allow_network:
            if akshare_provider is not None:
                try:
                    alt = akshare_provider(symbol_text, as_of_day)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"section": "akshare_fallback", "error": "%s: %s" % (type(exc).__name__, exc)})
                    alt = {"source": "none", "periods": [], "count": 0, "ok": False}
            else:
                alt = _akshare_bundle(symbol_text, as_of_day, errors)
            if alt.get("ok"):
                bundle = alt
                warnings.append("官方三表不可用，已降级至 AkShare；披露日字段为 NOTICE_DATE。")

    periods = sorted((p for p in bundle.get("periods") or [] if period_available(p, clock)),
                     key=lambda p: p["period_end"], reverse=True)
    latest = dict(periods[0]) if periods else {}
    if latest:
        latest["balance"] = dict(latest.get("balance") or {})
        periods[0] = latest
    if clock.historical:
        warnings.append("历史财报仅使用截止日已披露的数据；没有公告日的三表、外部补充和研报不得入模。")
    elif any(p.get("publication_verified") is False for p in periods):
        warnings.append("部分现时财报缺失公告日，仅供当前查询，不可用作历史证据。")

    external = {"ok": False, "status": "暂缺", "reason": "外部审计未执行"}
    forecast = {"ok": False, "status": "暂缺", "reason": "预期数据暂缺"}
    target = {"ok": False, "status": "暂缺", "reason": "预期数据暂缺"}
    supplemented: List[str] = []
    if not financial_sector and allow_network:
        try:
            if external_provider is not None:
                ext_bundle = external_provider(symbol_text, as_of_day)
                if isinstance(ext_bundle, list):
                    ext_bundle = {"income": ext_bundle, "balance": []}
                elif not isinstance(ext_bundle, dict):
                    ext_bundle = {"income": [], "balance": []}
            else:
                ext_bundle = _external_bundle(symbol_text, as_of_day, errors)
            ext_rows = _eligible_external(ext_bundle.get("income") or [], clock)
            if latest:
                supplemented = _supplement_balance(latest, _eligible_external(ext_bundle.get("balance") or [], clock))
            external = _audit_external(latest, ext_rows) if latest else {
                "ok": False, "status": "暂缺", "conflict": False,
                "reason": "无官方报告期，无法交叉审计。",
            }
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "external", "error": "%s: %s" % (type(exc).__name__, exc)})
        try:
            forecast = forecast_provider(symbol_text, as_of_day) if forecast_provider else _forecast(symbol_text, as_of_day, errors)
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "forecast", "error": "%s: %s" % (type(exc).__name__, exc)})
        try:
            target = target_provider(symbol_text, as_of_day) if target_provider else _target_price(symbol_text, as_of_day, errors)
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "target_price", "error": "%s: %s" % (type(exc).__name__, exc)})

    if clock.historical:
        if not isinstance(forecast, dict) or not clock.available(provider_datetime(forecast.get("published_at"))):
            forecast = {"ok": False, "reason": "无可证实在决策日截止前已知的机构预测。"}
        if not isinstance(target, dict) or not clock.available(provider_datetime(target.get("published_at"))):
            target = {"ok": False, "reason": "无可证实在决策日截止前已知的目标价研报。"}
    if latest:
        metrics = _metrics(latest, financial_sector)
    elif financial_sector:
        metrics = _metrics({}, True)
    else:
        metrics = {
            "applicable": True,
            "not_applicable": "",
            "accrual_margin": None, "fcf": None, "real_debt_ratio": None,
            "status": "暂缺", "reasons": ["三表数据暂缺，无法计算深度财务指标。"],
        }
    if periods and (not latest.get("income") or not latest.get("balance") or not latest.get("cash")):
        warnings.append("最新可用报告期三表不完整；缺失指标已标记为暂缺，未做估算。")
    if supplemented:
        warnings.append(
            "真实负债率补用了东方财富资产负债表的预收/合同负债字段（%s），已在指标原始字段中标注来源。"
            % "、".join(supplemented)
        )
    if external.get("warning"):
        warnings.append(external["warning"])

    return {
        "ok": bool(periods) or financial_sector,
        "symbol": symbol_text,
        "as_of": as_of_day,
        "sector": sector_text,
        "financial_sector": financial_sector,
        "applicable": not financial_sector,
        "not_applicable": FINANCIAL_NOT_APPLICABLE if financial_sector else "",
        "source": bundle.get("source") or "none",
        "quarters_requested": QUARTERS,
        "quarters_fetched": len(periods),
        "periods": periods,
        "latest": latest,
        "metrics": metrics,
        "forecast": forecast,
        "target_price": target,
        "audit": external,
        "supplemented_fields": supplemented,
        "errors": errors,
        "warnings": warnings,
        "status": (
            FINANCIAL_NOT_APPLICABLE if financial_sector
            else ("OK" if periods else "暂缺")
        ),
        "pit_note": "官方 report_date_ms 为披露时间，不得以报告期末替代；历史以中国时间所选日结束为截止，不保证来源保留后续修订版本。",
    }


def build(symbol: str, as_of: str, *, sector: str = "", api: Any = None,
          allow_network: bool = True) -> Dict[str, Any]:
    """Convenience wrapper with no injectable edges (production path)."""
    return analyze(symbol, as_of, sector=sector, api=api, allow_network=allow_network)


__all__ = [
    "QUARTERS", "FINANCIAL_NOT_APPLICABLE", "analyze", "build", "_safe_div",
    "_day", "_audit_external",
]
