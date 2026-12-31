# -*- coding: utf-8 -*-
"""Eastmoney monthly macro reports (CPI / PPI / M2).

The official Fuyao API has no China monthly macro endpoint.  AkShare's macro
functions are frequently rate-limited and can block for 40s+, so V6.5.1 uses
Eastmoney's public data-center reports for the three indicators it actually
serves and reports everything else as "指标暂缺" rather than substituting an
annual World Bank value.

No module in this file estimates, interpolates, or backfills a missing value.
"""
from __future__ import annotations

import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
import urllib3.util.connection as _urllib3_connection

# This host has an IPv6 route that silently blackholes Eastmoney; urllib3
# would otherwise spend ~15s per request before falling back to IPv4.
_urllib3_connection.HAS_IPV6 = False

ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
TIMEOUT = 12.0
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
REFERER = "https://data.eastmoney.com/cjsj/"

SPECS: Tuple[Dict[str, str], ...] = (
    {"key": "cpi_yoy", "label": "CPI同比", "report": "RPT_ECONOMY_CPI",
     "field": "NATIONAL_SAME", "unit": "%"},
    {"key": "ppi_yoy", "label": "PPI同比", "report": "RPT_ECONOMY_PPI",
     "field": "BASE_SAME", "unit": "%"},
    {"key": "m2_yoy", "label": "M2同比", "report": "RPT_ECONOMY_CURRENCY_SUPPLY",
     "field": "BASIC_CURRENCY_SAME", "unit": "%"},
    {"key": "shrzgm", "label": "社会融资规模增量", "report": "",
     "field": "", "unit": "亿元"},
    {"key": "lpr_1y", "label": "1年期LPR", "report": "", "field": "", "unit": "%"},
    {"key": "lpr_5y", "label": "5年期LPR", "report": "", "field": "", "unit": "%"},
)


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _now(now: Optional[datetime] = None) -> datetime:
    return now or datetime.now().astimezone()


def _item(spec: Dict[str, str], *, ok: bool, error: str = "") -> Dict[str, Any]:
    return {
        "key": spec["key"], "label": spec["label"], "value": None,
        "unit": spec.get("unit", ""), "period": "", "released": False,
        "stale": False, "source": "eastmoney", "ok": bool(ok),
        "error": str(error or "")[:180], "previous": None,
        "previous_period": "", "note": "",
    }


def _row_payload(report: str, *, timeout: float,
                 http_get: Optional[Callable[..., Any]]) -> Dict[str, Any]:
    params = urllib.parse.urlencode({
        "reportName": report, "columns": "ALL", "pageNumber": "1",
        "pageSize": "6", "sortColumns": "REPORT_DATE", "sortTypes": "-1",
    })
    url = ENDPOINT + "?" + params
    if http_get is not None:
        raw = http_get(url)
        if isinstance(raw, tuple):
            raw = raw[0]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        return raw if isinstance(raw, dict) else json.loads(str(raw or "{}"))
    response = requests.get(
        url,
        headers={"User-Agent": UA, "Referer": REFERER, "Accept": "application/json, text/plain, */*"},
        timeout=max(2.0, float(timeout)),
    )
    response.raise_for_status()
    return json.loads(response.text)


def fetch_eastmoney_domestic(
    *,
    now: Optional[datetime] = None,
    timeout: float = TIMEOUT,
    http_get: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Return a domestic-macro section; never raises for an upstream failure.

    The three Eastmoney reports are fetched concurrently with a hard wall-clock
    budget: the macro page allows 35s per task, so a single hung HTTP request
    must not consume the whole slot.
    """
    now_dt = _now(now)
    bounded = max(3.0, min(float(timeout), 10.0))
    per_request = max(2.0, min(bounded - 1.0, 6.0))
    reports = [spec for spec in SPECS if spec.get("report")]
    payloads: Dict[str, Any] = {}
    failures: Dict[str, str] = {}

    if reports:
        executor = ThreadPoolExecutor(max_workers=len(reports), thread_name_prefix="em-macro")
        futures = {
            executor.submit(_row_payload, spec["report"], timeout=per_request, http_get=http_get): spec["report"]
            for spec in reports
        }
        done, pending = wait(futures, timeout=bounded)
        for future in done:
            report = futures[future]
            try:
                payloads[report] = future.result()
            except Exception as exc:  # noqa: BLE001
                failures[report] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
        for future, report in futures.items():
            if future in pending:
                failures[report] = "接口超时（>%.1fs）" % bounded
        executor.shutdown(wait=False, cancel_futures=True)

    items: List[Dict[str, Any]] = []
    errors: List[str] = []
    for spec in SPECS:
        report = spec.get("report") or ""
        if not report:
            items.append(_item(spec, ok=False,
                               error="指标暂缺：东方财富未提供该月频接口"))
            continue
        try:
            if report in failures:
                raise RuntimeError(failures[report])
            payload = payloads.get(report)
            if not isinstance(payload, dict) or not payload.get("success"):
                detail = payload.get("message") if isinstance(payload, dict) else "非 JSON 对象"
                raise RuntimeError("success=false（%s）" % (detail or "-"))
            result = payload.get("result")
            rows = (result or {}).get("data") if isinstance(result, dict) else None
            if not isinstance(rows, list) or not rows:
                raise RuntimeError("空 result.data")
            entries: List[Tuple[Tuple[int, int], float, Dict[str, Any]]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                raw_date = str(row.get("REPORT_DATE") or "")
                value = _num(row.get(spec["field"]))
                if len(raw_date) < 7 or value is None:
                    continue
                try:
                    key = (int(raw_date[:4]), int(raw_date[5:7]))
                except (TypeError, ValueError):
                    continue
                entries.append((key, value, {"period": "%04d-%02d" % key}))
            if not entries:
                raise RuntimeError("未解析到 %s 数值" % spec["label"])
            entries.sort(key=lambda entry: entry[0], reverse=True)
            key, value, row = entries[0]
            previous = round(float(entries[1][1]), 6) if len(entries) > 1 else None
            previous_period = entries[1][2].get("period", "") if len(entries) > 1 else ""
            stale = (key[0], key[1]) < (now_dt.year, now_dt.month)
            item = _item(spec, ok=True)
            item.update({
                "value": round(float(value), 6),
                "period": row.get("period", ""),
                "released": True,
                "stale": bool(stale),
                "previous": previous,
                "previous_period": previous_period,
                "note": "官方尚未发布最新一期，展示上期" if stale else "",
            })
            items.append(item)
        except Exception as exc:  # noqa: BLE001 - per-indicator isolation
            errors.append("%s：%s: %s" % (spec["label"], type(exc).__name__, str(exc)[:160]))
            items.append(_item(spec, ok=False,
                               error="指标暂缺（东方财富：%s）" % str(exc)[:120]))
    ok_items = [item for item in items if item.get("ok")]
    available = bool(ok_items)
    summary = "；".join(
        "%s %s%s（%s%s）" % (
            item["label"], ("%.4f" % float(item["value"])).rstrip("0").rstrip("."),
            item.get("unit", ""), item.get("period") or "-",
            "，上期" if item.get("stale") else "",
        )
        for item in ok_items
    )
    reason = ""
    if not available:
        reason = "暂缺：国内宏观数据不可用（%s）" % ("；".join(errors[:2]) or "东方财富无返回")
    return {
        "available": available,
        "as_of": now_dt.isoformat(timespec="seconds"),
        "fetched_at": now_dt.isoformat(timespec="seconds"),
        "summary": summary,
        "items": items,
        "count": len(items),
        "reason": reason,
        "source_label": "东方财富",
        "fallback_chain": ["eastmoney"],
        "degraded": False,
        "duration_seconds": 0.0,
        "errors": errors,
    }
