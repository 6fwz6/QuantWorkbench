# -*- coding: utf-8 -*-
"""V6.7.2 ETF intelligence.

ETF products do not have individual-company financial statements, shareholder
counts, unlock calendars or stock news.  This module replaces those endpoints
with ETF-relevant data:

* tracking-index PE from the CSIndex valuation file (when configured),
* exchange-traded premium/discount and IOPV from the Tencent public quote,
* exchange fund-share changes (SSE daily file; SZSE latest snapshot only),
* fund announcements (periodic reports, dividends, personnel),
* local ETF price long-term percentile.

The module never raises for a missing upstream: every block carries a status
and a human-readable reason.  Network access can be disabled completely; in
that mode the caller gets local-only data and no external request is made.

This module is read-only and dry-run.  It never writes a portfolio, never
imports the backtest engine and never places an order.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from workbench.core import asset_router, research_clock

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "etf_index_map.yaml"
CACHE_DIR = ROOT / "data" / "cache" / "etf_intel"
SCHEMA_VERSION = "etf.intel.v1"


class _HistoricalLocalContext(dict):
    """In-memory producer provenance; a serialized bool cannot confer it."""


CACHE_TTL_SECONDS = 6 * 3600
HTTP_TIMEOUT = 10.0
AK_TIMEOUT = 45.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip().replace(",", "").replace("，", "")
    if not text or text in ("-", "--", "None", "nan", "NaN", "null", "暂无"):
        return None
    try:
        out = float(text)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _date_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    match = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", text)
    if match:
        return "%s-%s-%s" % match.groups()
    return ""


def _now_text(now: Any = None) -> str:
    if isinstance(now, datetime):
        return now.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(now, date):
        return datetime(now.year, now.month, now.day).strftime("%Y-%m-%dT%H:%M:%S")
    if now:
        return str(now)
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _call(fn: Callable[[], Any], timeout: float = AK_TIMEOUT) -> Any:
    """Run one upstream call with a wall-clock timeout.

    A timed-out thread is abandoned (Python cannot kill it); the process keeps
    going and the caller gets a normal missing-data block.  This is enough to
    keep one slow public endpoint from blocking the whole prompt.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(1.0, float(timeout)))
    except FutureTimeout:
        raise TimeoutError("上游 %.0f 秒未返回" % timeout)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _pick_col(frame: pd.DataFrame, candidates: Tuple[str, ...]) -> str:
    if frame is None or len(frame.columns) == 0:
        return ""
    cols = [str(x) for x in frame.columns]
    for cand in candidates:
        for col in cols:
            if cand == col:
                return col
    for cand in candidates:
        for col in cols:
            if cand in col:
                return col
    return ""


def _try(label: str, fn: Callable[[], Any], timeout: float = AK_TIMEOUT) -> Tuple[Any, str]:
    try:
        return _call(fn, timeout=timeout), ""
    except Exception as exc:  # noqa: BLE001 - upstream failures are data
        return None, "%s: %s: %s" % (label, type(exc).__name__, exc)


def _config() -> Dict[str, Any]:
    try:
        import yaml

        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        raw = {}
    if not isinstance(raw, dict):
        return {}
    etfs = raw.get("etfs")
    return etfs if isinstance(etfs, dict) else {}


def tracking_index(symbol: Any) -> Dict[str, Any]:
    code = asset_router.code6(symbol)
    entry = _config().get(code) or {}
    if not isinstance(entry, dict):
        entry = {}
    index_code = str(entry.get("index_code") or "").strip()
    name = str(entry.get("index_name") or "").strip()
    short = str(entry.get("index_short") or "").strip()
    market = str(entry.get("index_market") or "").strip()
    if not entry:
        status = "跟踪指数暂缺（config/etf_index_map.yaml 未登记该 ETF）"
    elif not index_code:
        status = "跟踪指数为%s；无中证指数估值代码，指数 PE 暂缺" % (name or "未登记")
    elif market != "中证":
        status = "跟踪指数为%s（%s）；不在中证指数估值文件覆盖范围，指数 PE 暂缺" % (
            name or index_code,
            market or "未知市场",
        )
    else:
        status = "OK"
    return {
        "code": index_code,
        "name": name,
        "short": short,
        "market": market,
        "configured": bool(entry),
        "status": status,
        "source": "config/etf_index_map.yaml（人工维护）",
        "csindex_supported": bool(index_code) and market == "中证",
    }


def _empty_quote(status: str, source: str = "腾讯行情 qt.gtimg.cn") -> Dict[str, Any]:
    return {
        "ok": False,
        "name": "",
        "price": None,
        "prev_close": None,
        "open": None,
        "high": None,
        "low": None,
        "change_pct": None,
        "volume_lots": None,
        "amount_yuan": None,
        "quote_time": "",
        "iopv": None,
        "premium_pct": None,
        "premium_label": "",
        "source": source,
        "status": status,
    }


def fetch_quote(symbol: Any) -> Dict[str, Any]:
    code = asset_router.code6(symbol)
    prefix = "sh" if code[:1] in ("5", "6", "9") else "sz"
    url = "https://qt.gtimg.cn/q=%s%s" % (prefix, code)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Referer": "https://gu.qq.com/",
            "Accept": "*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            raw = resp.read()
    except Exception as exc:  # noqa: BLE001
        return _empty_quote("暂缺（腾讯行情未返回：%s）" % type(exc).__name__)
    text = raw.decode("gbk", "replace")
    if '="' not in text:
        return _empty_quote("暂缺（腾讯行情返回格式无法识别）")
    payload = text.split('="', 1)[1].rsplit('";', 1)[0]
    parts = payload.split("~")
    if len(parts) < 35:
        return _empty_quote("暂缺（腾讯行情字段不足 %d 个）" % len(parts))

    def field(index: int) -> Any:
        return parts[index] if 0 <= index < len(parts) else None

    price = _num(field(3))
    prev_close = _num(field(4))
    if price is None or price <= 0:
        return _empty_quote("暂缺（腾讯行情现价无效）")
    amount_wan = _num(field(57))
    iopv = _num(field(78))
    premium = _num(field(77))
    if premium is None and iopv and iopv > 0:
        premium = (price / iopv - 1.0) * 100.0
    quote_time = ""
    raw_time = str(field(30) or "")
    if len(raw_time) >= 14 and raw_time[:14].isdigit():
        quote_time = "%s-%s-%s %s:%s:%s" % (
            raw_time[0:4], raw_time[4:6], raw_time[6:8],
            raw_time[8:10], raw_time[10:12], raw_time[12:14],
        )
    return {
        "ok": True,
        "name": str(field(1) or "").strip(),
        "price": price,
        "prev_close": prev_close,
        "open": _num(field(5)),
        "high": _num(field(33)),
        "low": _num(field(34)),
        "change_pct": _num(field(32)),
        "volume_lots": _num(field(36)),
        "amount_yuan": amount_wan * 10000.0 if amount_wan is not None else None,
        "quote_time": quote_time,
        "iopv": iopv,
        "premium_pct": premium,
        "premium_label": (
            "折价" if premium is not None and premium < 0 else
            "溢价" if premium is not None and premium > 0 else
            "平价" if premium is not None else ""
        ),
        "source": "腾讯行情 qt.gtimg.cn（公开实时快照，非官方 API）",
        "status": "OK",
    }


def _quote_from_local(symbol: Any, as_of: str) -> Dict[str, Any]:
    try:
        from workbench.core import data

        start = (date.fromisoformat(as_of) - timedelta(days=40)).isoformat()
        frame = data.load_bars(symbol, start=start, end=as_of, as_of=as_of, adjust="none")
    except Exception as exc:  # noqa: BLE001
        return _empty_quote("本地 ETF 缓存不可用（%s）" % type(exc).__name__, "本地 none 日线缓存")
    if frame is None or len(frame) == 0:
        return _empty_quote("本地 ETF 缓存为空", "本地 none 日线缓存")
    last = frame.iloc[-1]
    prev_close = float(frame.iloc[-2]["close"]) if len(frame) >= 2 else None
    close = _num(last.get("close"))
    return {
        "ok": close is not None,
        "name": "",
        "price": close,
        "prev_close": prev_close,
        "open": _num(last.get("open")),
        "high": _num(last.get("high")),
        "low": _num(last.get("low")),
        "change_pct": (
            (close / prev_close - 1.0) * 100.0
            if close is not None and prev_close not in (None, 0)
            else None
        ),
        "volume_lots": (
            float(last.get("volume")) / 100.0
            if _num(last.get("volume")) is not None
            else None
        ),
        "amount_yuan": _num(last.get("amount")),
        "quote_time": "%s 15:00:00" % str(last.get("date") or frame.index[-1])[:10],
        "iopv": None,
        "premium_pct": None,
        "premium_label": "",
        "source": "本地 data/cache none 日线（交易日截断）",
        "status": "OK（本地收盘；折溢价需联网行情）" if close is not None else "暂缺（本地收盘价无效）",
    }


def _empty_valuation(index: Dict[str, Any], status: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "index_code": index.get("code") or "",
        "index_name": index.get("name") or index.get("short") or "",
        "index_short": index.get("short") or "",
        "as_of": "",
        "pe_1": None,
        "pe_2": None,
        "pe_ttm": None,
        "pb": None,
        "pb_status": "暂缺（中证指数估值文件不提供 PB，不估算）",
        "pe_20d_percentile": None,
        "window_bars": 0,
        "window_start": "",
        "window_end": "",
        "source": "中证指数官网估值文件（AkShare stock_zh_index_value_csindex）",
        "status": status,
    }


def fetch_index_valuation(index: Dict[str, Any], as_of: str) -> Dict[str, Any]:
    if not index.get("configured"):
        return _empty_valuation(index, index.get("status") or "跟踪指数暂缺")
    if not index.get("csindex_supported"):
        return _empty_valuation(index, index.get("status") or "该指数不在中证估值文件覆盖范围")
    code = str(index.get("code") or "")
    try:
        import akshare as ak
    except Exception as exc:  # noqa: BLE001
        return _empty_valuation(index, "暂缺（AkShare 未安装：%s）" % type(exc).__name__)
    frame, error = _try(
        "csindex",
        lambda: ak.stock_zh_index_value_csindex(symbol=code),
        timeout=AK_TIMEOUT,
    )
    if error:
        return _empty_valuation(index, "暂缺（中证指数估值文件未返回）")
    if frame is None or len(frame) == 0:
        return _empty_valuation(index, "暂缺（中证指数估值文件为空）")
    frame = frame.copy()
    date_col = _pick_col(frame, ("日期", "交易日期", "date"))
    pe_col = _pick_col(frame, ("市盈率1", "市盈率", "PE1", "pe_1"))
    pe2_col = _pick_col(frame, ("市盈率2", "PE2", "pe_2"))
    if not date_col or not pe_col:
        return _empty_valuation(index, "暂缺（中证估值文件字段无法识别）")
    frame["_date"] = frame[date_col].map(_date_text)
    frame = frame[frame["_date"] != ""]
    frame = frame[frame["_date"] <= as_of].sort_values("_date")
    if len(frame) == 0:
        return _empty_valuation(index, "暂缺（中证估值文件没有 %s 及之前的数据）" % as_of)
    latest = frame.iloc[-1]
    pe_1 = _num(latest.get(pe_col))
    pe_2 = _num(latest.get(pe2_col)) if pe2_col else None
    values: List[float] = []
    for value in frame[pe_col].tolist():
        number = _num(value)
        if number is not None and number > 0:
            values.append(number)
    values = values[-20:]
    percentile = None
    if len(values) >= 5:
        low, high = min(values), max(values)
        if high > low:
            percentile = round((values[-1] - low) / (high - low) * 100.0, 2)
    return {
        "ok": pe_1 is not None,
        "index_code": code,
        "index_name": str(index.get("name") or ""),
        "index_short": str(index.get("short") or ""),
        "as_of": str(latest.get("_date") or ""),
        "pe_1": pe_1,
        "pe_2": pe_2,
        "pe_ttm": pe_1,
        "pb": None,
        "pb_status": "暂缺（中证指数估值文件不提供 PB，不估算）",
        "pe_20d_percentile": percentile,
        "window_bars": len(values),
        "window_start": str(frame.iloc[-len(values)]["_date"]) if values else "",
        "window_end": str(latest.get("_date") or ""),
        "source": "中证指数官网估值文件（AkShare stock_zh_index_value_csindex）",
        "status": "OK" if pe_1 is not None else "暂缺（PE 字段为空）",
    }


def _empty_nav(status: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "unit_nav": None,
        "accumulated_nav": None,
        "nav_date": "",
        "source": "东方财富基金净值（AkShare fund_etf_fund_info_em）",
        "status": status,
    }


def fetch_nav(symbol: Any, as_of: str) -> Dict[str, Any]:
    code = asset_router.code6(symbol)
    start = (date.fromisoformat(as_of) - timedelta(days=60)).isoformat()
    try:
        import akshare as ak
    except Exception as exc:  # noqa: BLE001
        return _empty_nav("暂缺（AkShare 未安装：%s）" % type(exc).__name__)
    frame, error = _try(
        "nav",
        lambda: ak.fund_etf_fund_info_em(
            fund=code,
            start_date=start.replace("-", ""),
            end_date=as_of.replace("-", ""),
        ),
        timeout=AK_TIMEOUT,
    )
    if error or frame is None or len(frame) == 0:
        return _empty_nav("暂缺（基金净值接口未返回）")
    date_col = _pick_col(frame, ("净值日期", "日期"))
    nav_col = _pick_col(frame, ("单位净值", "单位份额净值"))
    acc_col = _pick_col(frame, ("累计净值",))
    if not date_col or not nav_col:
        return _empty_nav("暂缺（净值字段无法识别）")
    frame = frame.copy()
    frame["_date"] = frame[date_col].map(_date_text)
    frame = frame[(frame["_date"] != "") & (frame["_date"] <= as_of)].sort_values("_date")
    if len(frame) == 0:
        return _empty_nav("暂缺（没有 %s 及之前的净值）" % as_of)
    latest = frame.iloc[-1]
    return {
        "ok": True,
        "unit_nav": _num(latest.get(nav_col)),
        "accumulated_nav": _num(latest.get(acc_col)) if acc_col else None,
        "nav_date": str(latest.get("_date") or ""),
        "source": "东方财富基金净值（AkShare fund_etf_fund_info_em）",
        "status": "OK",
    }


def previous_trading_day(as_of: str) -> str:
    """Previous A-share trading day, official calendar first, weekdays fallback."""
    try:
        from workbench.core import hithink_api

        start = (date.fromisoformat(as_of) - timedelta(days=30)).strftime("%Y%m%d")
        end = (date.fromisoformat(as_of) - timedelta(days=1)).strftime("%Y%m%d")
        days = hithink_api.trading_days(start, end) or []
        text = [str(x) for x in days if _date_text(x) < as_of]
        if text:
            return max(_date_text(x) for x in text)
    except Exception:  # noqa: BLE001
        pass
    cursor = date.fromisoformat(as_of) - timedelta(days=1)
    for _ in range(15):
        if cursor.weekday() < 5:
            return cursor.isoformat()
        cursor -= timedelta(days=1)
    return ""


def _empty_flow(status: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "shares": None,
        "previous_shares": None,
        "change_shares": None,
        "change_pct": None,
        "net_subscribe_amount": None,
        "shares_date": "",
        "previous_date": "",
        "source": "上交所/深交所 ETF 份额文件（AkShare）",
        "status": status,
        "history": [],
        "history_days": 0,
        "window_start": "",
        "window_end": "",
        "net_subscribe_shares_20d": None,
        "net_subscribe_pct_20d": None,
        "net_subscribe_amount_20d": None,
        "price_change_pct": None,
        "flow_label": "暂缺",
        "interpretation": "",
        "history_source": "",
        "warnings": [],
    }


def _scale_frame(symbol: Any, day: str) -> Tuple[Any, str]:
    code = asset_router.code6(symbol)
    try:
        import akshare as ak
    except Exception as exc:  # noqa: BLE001
        return None, "AkShare 未安装：%s" % type(exc).__name__
    if code[:1] in ("5", "6"):
        return _try(
            "sse_scale",
            lambda: ak.fund_etf_scale_sse(date=day.replace("-", "")),
            timeout=60.0,
        )
    return _try(
        "szse_scale",
        lambda: ak.fund_etf_scale_szse(),
        timeout=60.0,
    )


def _scale_value(frame: Any, symbol: Any, day: str) -> Tuple[Optional[float], str]:
    if frame is None or len(frame) == 0:
        return None, ""
    code = asset_router.code6(symbol)
    code_col = _pick_col(frame, ("基金代码", "证券代码", "代码"))
    share_col = _pick_col(frame, ("基金份额", "份额", "基金份额(份)", "基金份额（份）"))
    if not share_col:
        return None, ""
    work = frame
    if code_col:
        mask = work[code_col].map(lambda x: asset_router.code6(x) == code)
        work = work[mask]
    if len(work) == 0:
        return None, ""
    value = _num(work.iloc[0].get(share_col))
    if value is None or value <= 0:
        return None, ""
    date_col = _pick_col(frame, ("日期", "交易日期", "统计日期"))
    actual_day = _date_text(work.iloc[0].get(date_col)) if date_col else day
    return value, actual_day or day


def _share_weekdays(as_of: str, days: int) -> List[str]:
    try:
        cursor = date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return []
    out: List[str] = []
    while len(out) < max(1, int(days)) and cursor.year >= 2000:
        if cursor.weekday() < 5:
            out.append(cursor.isoformat())
        cursor -= timedelta(days=1)
    out.reverse()
    return out


def _resolve_ts_code(code: str) -> str:
    try:
        from workbench.core import capital_flow

        resolved = capital_flow.resolve_ts_code(code)
        text = str((resolved or {}).get("ts_code") or "")
        return text if text.endswith((".SH", ".SZ", ".BJ")) else ""
    except Exception:  # noqa: BLE001
        return ""


def _history_from_tushare(code: str, as_of: str, days: int) -> Tuple[List[Dict[str, Any]], str]:
    try:
        from workbench.core import tushare_client
    except Exception as exc:  # noqa: BLE001
        return [], "Tushare 客户端不可用（%s）" % type(exc).__name__
    try:
        status = tushare_client.status()
    except Exception as exc:  # noqa: BLE001
        return [], "Tushare 状态读取失败（%s）" % type(exc).__name__
    if not status.get("configured"):
        return [], "未配置 Tushare Token"
    ts_code = _resolve_ts_code(code)
    if not ts_code:
        return [], "ticker_meta 无法解析 .SH/.SZ 后缀"
    try:
        end = date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return [], "决策日无效"
    start = (end - timedelta(days=max(40, int(days) * 2))).strftime("%Y%m%d")
    try:
        frame = tushare_client.query(
            "etf_share_size",
            timeout=20.0,
            ts_code=ts_code,
            start_date=start,
            end_date=end.strftime("%Y%m%d"),
        )
    except Exception as exc:  # noqa: BLE001
        return [], "Tushare etf_share_size 失败（%s: %s）" % (type(exc).__name__, exc)
    if frame is None or getattr(frame, "empty", True):
        return [], "Tushare etf_share_size 返回为空"
    try:
        records = frame.to_dict("records")
    except Exception:  # noqa: BLE001
        return [], "Tushare etf_share_size 返回格式异常"
    out: Dict[str, Dict[str, Any]] = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        day = _date_text(row.get("trade_date") or row.get("end_date"))
        if not day or day > str(as_of)[:10]:
            continue
        shares = _num(row.get("total_share"))
        if shares is None or shares <= 0:
            continue
        # Tushare documents total_share in 万份; tolerate a provider that already
        # returns shares by checking the magnitude once.
        if shares < 1e7:
            shares *= 1e4
        nav = _num(row.get("nav") or row.get("unit_nav"))
        out[day] = {"date": day, "shares": round(shares, 2), "nav": nav}
    rows = [out[key] for key in sorted(out)][-max(2, int(days)):]
    return rows, ""


def _history_from_exchange(symbol: str, as_of: str, days: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    wanted = _share_weekdays(as_of, days)
    if not wanted:
        return [], ["决策日无效"]
    errors: List[str] = []
    found: Dict[str, Dict[str, Any]] = {}

    def one(day: str) -> Tuple[str, Optional[float], str, str]:
        frame, error = _scale_frame(symbol, day)
        if error:
            return day, None, "", error
        value, actual = _scale_value(frame, symbol, day)
        return day, value, actual, ""

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(one, day) for day in wanted]
            for future in futures:
                try:
                    requested, value, actual, error = future.result(timeout=30.0)
                except Exception as exc:  # noqa: BLE001
                    errors.append("%s" % type(exc).__name__)
                    continue
                if error and len(errors) < 3:
                    # Non-trading days can return a frame with different columns;
                    # this is not a data failure and must not pollute the prompt.
                    if "KeyError" not in error and "None of" not in error:
                        errors.append(error)
                if value is None or value <= 0:
                    continue
                real_day = actual or requested
                if real_day > str(as_of)[:10]:
                    continue
                found[real_day] = {"date": real_day, "shares": round(float(value), 2), "nav": None}
    except Exception as exc:  # noqa: BLE001
        errors.append("%s: %s" % (type(exc).__name__, exc))
    rows = [found[key] for key in sorted(found)][-max(2, int(days)):]
    return rows, errors[:3]


def _local_price_change_pct(code: str, as_of: str, days: int = 21) -> Optional[float]:
    try:
        from workbench.core import data

        bars = data.load_bars(code, start="1990-01-01", end=as_of, as_of=as_of, adjust="none")
        closes = [float(x) for x in bars["close"].dropna().tolist() if x is not None]
        if len(closes) < 2:
            return None
        window = closes[-min(len(closes), max(2, int(days))):]
        first, last = window[0], window[-1]
        if not first:
            return None
        return (last / first - 1.0) * 100.0
    except Exception:  # noqa: BLE001
        return None


def _flow_label(net_change: Optional[float], price_change: Optional[float]) -> str:
    if net_change is None:
        return "暂缺"
    if abs(net_change) < 1:
        return "份额持平"
    if price_change is None:
        return "份额净申购" if net_change > 0 else "份额净赎回"
    if net_change > 0 and price_change < 0:
        return "逆势净申购"
    if net_change > 0:
        return "顺势净申购"
    if price_change < 0:
        return "净赎回"
    return "逢高净赎回"


_FLOW_NOTES = {
    "逆势净申购": "价格下跌但份额增加，资金逆势净申购；仅描述份额变化，不构成买卖建议。",
    "顺势净申购": "价格上涨且份额增加，资金顺势净申购；仅描述份额变化，不构成买卖建议。",
    "净赎回": "价格下跌且份额减少，场内资金净赎回；仅描述份额变化，不构成买卖建议。",
    "逢高净赎回": "价格上涨但份额减少，存在逢高净赎回；仅描述份额变化，不构成买卖建议。",
    "份额净申购": "份额增加，但本地日线不足，无法判断价格方向。",
    "份额净赎回": "份额减少，但本地日线不足，无法判断价格方向。",
    "份额持平": "区间份额基本持平。",
}


def fetch_shares(
    symbol: Any,
    as_of: str,
    previous_day: str = "",
    *,
    days: int = 20,
    network: bool = True,
) -> Dict[str, Any]:
    """Fetch a 20-trading-day ETF share series (Tushare, then exchange files)."""
    if not network:
        return _empty_flow("暂缺（未联网：本次使用本地缓存）")
    code = asset_router.code6(symbol)
    if not code:
        return _empty_flow("证券代码无效")
    history, tushare_error = _history_from_tushare(code, as_of, days)
    source = "Tushare etf_share_size"
    warnings: List[str] = []
    if len(history) < 2:
        exchange, exchange_errors = _history_from_exchange(code, as_of, days)
        if len(exchange) >= len(history):
            if history:
                warnings.append("Tushare 份额历史不足，已回退交易所份额文件。")
            history = exchange
            source = "上交所/深交所 ETF 份额文件（AkShare）"
        if exchange_errors:
            warnings.append("交易所份额文件部分日期失败：%s" % "；".join(exchange_errors[:2]))
        if tushare_error and not tushare_error.startswith("未配置"):
            warnings.append(tushare_error)
    if not history:
        flow = _empty_flow("暂缺（Tushare 与交易所份额文件均未返回该代码）")
        flow["warnings"] = warnings
        return flow
    price_change = _local_price_change_pct(code, as_of)
    if price_change is None:
        warnings.append("本地日线不足，无法判断份额变化对应的价格方向。")
    ordered = sorted(history, key=lambda x: str(x.get("date") or ""))
    current = settled = None
    current_day = str(ordered[-1].get("date") or "")
    for row in reversed(ordered):
        shares = _num(row.get("shares"))
        if shares is None:
            continue
        if current is None:
            current = shares
        elif settled is None:
            settled = shares
            break
    if current is None:
        return _empty_flow("份额文件未包含有效份额")
    first = _num(ordered[0].get("shares"))
    net_20d = (current - first) if first is not None else None
    net_20d_pct = (net_20d / first * 100.0) if net_20d is not None and first else None
    change = (current - settled) if settled is not None else None
    change_pct = (change / settled * 100.0) if change is not None and settled else None
    label = _flow_label(net_20d, price_change)
    return {
        "ok": True,
        "shares": current,
        "previous_shares": settled,
        "change_shares": change,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "net_subscribe_amount": None,
        "shares_date": current_day or str(as_of)[:10],
        "previous_date": str(ordered[-2].get("date") or "") if len(ordered) >= 2 else "",
        "source": source,
        "status": ("OK（%d 个交易日份额序列）" % len(ordered)) if len(ordered) >= 2
                  else "仅最新份额（历史份额接口未返回序列）",
        "history": ordered,
        "history_days": len(ordered),
        "window_start": str(ordered[0].get("date") or ""),
        "window_end": current_day,
        "net_subscribe_shares_20d": round(net_20d, 2) if net_20d is not None else None,
        "net_subscribe_pct_20d": round(net_20d_pct, 4) if net_20d_pct is not None else None,
        "net_subscribe_amount_20d": None,
        "price_change_pct": round(price_change, 4) if price_change is not None else None,
        "flow_label": label,
        "interpretation": _FLOW_NOTES.get(label, ""),
        "history_source": source,
        "warnings": warnings,
    }


def fetch_announcements(symbol: Any, as_of: str, limit: int = 8) -> Dict[str, Any]:
    code = asset_router.code6(symbol)
    try:
        import akshare as ak
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "items": [],
            "source": "东方财富基金公告（AkShare）",
            "status": "暂缺（AkShare 未安装：%s）" % type(exc).__name__,
        }
    specs = (
        ("fund_announcement_report_em", "定期报告"),
        ("fund_announcement_dividend_em", "分红/拆分"),
        ("fund_announcement_personnel_em", "人事/其他"),
    )
    items: List[Dict[str, Any]] = []
    errors: List[str] = []
    for func_name, label in specs:
        func = getattr(ak, func_name, None)
        if func is None:
            continue
        frame, error = _try(label, lambda f=func: f(code), timeout=30.0)
        if error:
            errors.append(error)
            continue
        if frame is None or len(frame) == 0:
            continue
        date_col = _pick_col(frame, ("公告日期", "发布日期", "日期"))
        title_col = _pick_col(frame, ("公告标题", "标题", "公告内容", "内容"))
        if not date_col:
            continue
        for _, row in frame.iterrows():
            day = _date_text(row.get(date_col))
            if not day or day > as_of:
                continue
            title = str(row.get(title_col) or "").strip() if title_col else label
            if not title:
                title = label
            items.append({
                "date": day,
                "type": label,
                "title": title[:180],
                "age_days": max(0, (date.fromisoformat(as_of) - date.fromisoformat(day)).days),
            })
    # Deduplicate by date + title, newest first.
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in items:
        dedup[(item["date"], item["title"])] = item
    ordered = sorted(dedup.values(), key=lambda x: (x["date"], x["title"]), reverse=True)[:limit]
    return {
        "ok": bool(ordered),
        "items": ordered,
        "source": "东方财富基金公告（AkShare）",
        "status": "OK" if ordered else "暂缺（近期无基金公告或接口未返回）",
        "errors": errors[:3],
    }


def long_term(symbol: Any, as_of: str) -> Dict[str, Any]:
    try:
        from workbench.core import holographic

        clock = research_clock.research_clock(as_of)
        data = (holographic.long_term_context(symbol, as_of, historical=True) if clock.historical
                else holographic.long_term_context(symbol, as_of))
        if isinstance(data, dict):
            data.setdefault("status", "OK" if data.get("available") else "暂缺（本地日线不足）")
            return data
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "status": "暂缺（%s）" % type(exc).__name__}
    return {"available": False, "status": "暂缺（本地日线不足）"}


def _cache_path(symbol: Any, cache_dir: Optional[Any] = None) -> Path:
    code = asset_router.code6(symbol) or str(symbol)
    directory = Path(cache_dir) if cache_dir else CACHE_DIR
    return directory / ("%s.json" % code)


def _read_cache(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _write_cache(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def _cache_fresh(cached: Dict[str, Any], now: Any = None) -> bool:
    fetched = research_clock.market_datetime(cached.get("fetched_at"))
    if fetched is None:
        return False
    current = research_clock.research_clock(now=now if isinstance(now, datetime) else None).now
    return 0 <= (current - fetched).total_seconds() <= CACHE_TTL_SECONDS


def _empty_flow_with_nav(flow: Dict[str, Any], nav: Dict[str, Any], quote: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(flow)
    unit = _num(nav.get("unit_nav"))
    price = _num(quote.get("price"))

    def _amount(change: Optional[float]) -> Tuple[Optional[float], str]:
        if change is None:
            return None, ""
        if unit is not None:
            return round(change * unit, 2), "份额变化 × 单位净值"
        if price is not None:
            return round(change * price, 2), "份额变化 × 场内收盘价（净值暂缺时的近似）"
        return None, ""

    change = _num(out.get("change_shares"))
    out["net_subscribe_amount"], out["net_subscribe_basis"] = _amount(change)
    change_20d = _num(out.get("net_subscribe_shares_20d"))
    out["net_subscribe_amount_20d"], out["net_subscribe_amount_20d_basis"] = _amount(change_20d)
    return out


def _assemble(
    *,
    symbol: str,
    name: str,
    as_of: str,
    fetched_at: str,
    quote: Dict[str, Any],
    index: Dict[str, Any],
    valuation: Dict[str, Any],
    nav: Dict[str, Any],
    flow: Dict[str, Any],
    announcements: Dict[str, Any],
    long_term_data: Dict[str, Any],
    errors: List[str],
    extra_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    premium_ok = quote.get("premium_pct") is not None
    premium = {
        "ok": bool(premium_ok),
        "premium_pct": quote.get("premium_pct"),
        "premium_label": quote.get("premium_label") or "",
        "iopv": quote.get("iopv"),
        "price": quote.get("price"),
        "quote_time": quote.get("quote_time") or "",
        "source": quote.get("source") or "",
        "status": "OK" if premium_ok else "暂缺（行情源未提供 IOPV/折溢价率）",
    }
    flow = _empty_flow_with_nav(flow, nav, quote)
    status = {
        "quote": quote.get("status") or "暂缺",
        "tracking_index": index.get("status") or "暂缺",
        "index_valuation": valuation.get("status") or "暂缺",
        "premium_discount": premium.get("status") or "暂缺",
        "fund_flow": flow.get("status") or "暂缺",
        "announcements": announcements.get("status") or "暂缺",
        "nav": nav.get("status") or "暂缺",
        "long_term": long_term_data.get("status") or ("OK" if long_term_data.get("available") else "暂缺"),
    }
    warnings: List[str] = list(extra_warnings or [])
    if not valuation.get("ok"):
        warnings.append("跟踪指数 PE 暂缺；未用其他指数或行业均值替代。")
    if not premium_ok:
        warnings.append("折溢价率暂缺；未用净值估算替代实时 IOPV。")
    if not flow.get("ok"):
        warnings.append("基金份额/净申赎暂缺；未估算资金流。")
    if not announcements.get("ok"):
        warnings.append("基金公告暂缺；未编造公告内容。")
    if not nav.get("ok"):
        warnings.append("基金单位净值暂缺；未估算。")
    resolved_name = str(quote.get("name") or name or "")
    if not resolved_name:
        try:
            from workbench.core import data

            resolved_name = data.symbol_name(symbol, "qfq")
        except Exception:  # noqa: BLE001
            resolved_name = ""
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": bool(quote.get("ok") or valuation.get("ok") or flow.get("ok")),
        "asset_type": "etf",
        "is_etf": True,
        "symbol": symbol,
        "name": resolved_name,
        "as_of": as_of,
        "fetched_at": fetched_at,
        "source_note": (
            "ETF 专属数据：指数估值来自中证指数官网估值文件；折溢价/IOPV 来自腾讯公开行情；"
            "份额来自上交所/深交所文件；公告与净值来自东方财富公开接口。"
            "以上均为公开数据，不是同花顺官方 API，也不会产生交易指令。"
        ),
        "quote": quote,
        "tracking_index": index,
        "valuation": valuation,
        "premium_discount": premium,
        "fund_flow": flow,
        "nav": nav,
        "announcements": {
            "ok": bool(announcements.get("ok")),
            "items": announcements.get("items") or [],
            "source": announcements.get("source") or "",
            "status": announcements.get("status") or "暂缺",
        },
        "long_term": long_term_data,
        "status": status,
        "warnings": warnings,
        "errors": errors[:8],
    }


def local_context(
    symbol: Any,
    as_of: Optional[str] = None,
    *,
    name: str = "",
    cache_dir: Optional[Any] = None,
    now: Any = None,
) -> Dict[str, Any]:
    """Build an ETF context without any network request.

    A historical same-day cache also needs a timestamp known at the cutoff.
    The current tracking-index mapping is not historical data.
    """
    code = asset_router.code6(symbol)
    day = _date_text(as_of) or date.today().isoformat()
    today = _date_text(now) or date.today().isoformat()
    cached = _read_cache(_cache_path(code, cache_dir))
    clock = research_clock.research_clock(day, historical=day < today,
                                           now=now if isinstance(now, datetime) else None)
    historical = clock.historical
    same_day = bool(cached and cached.get("as_of") == day
                    and code and asset_router.code6(cached.get("symbol")) == code
                    and (not historical or clock.available(cached.get("fetched_at"))))
    quote = _quote_from_local(code, day)
    index = ((cached.get("tracking_index") or {}) if same_day else {}) if historical else tracking_index(code)
    valuation = (
        cached.get("valuation") if same_day and cached.get("valuation")
        else _empty_valuation(index, "暂缺（本地模式不联网抓取指数估值）")
    )
    nav = (
        cached.get("nav") if same_day and cached.get("nav")
        else _empty_nav("暂缺（本地模式不联网抓取净值）")
    )
    flow = (
        cached.get("fund_flow") if same_day and cached.get("fund_flow")
        else _empty_flow("暂缺（本地模式不联网抓取份额）")
    )
    announcements = (
        cached.get("announcements") if same_day and cached.get("announcements")
        else {"ok": False, "items": [], "source": "东方财富基金公告（AkShare）", "status": "暂缺（本地模式不联网抓取公告）"}
    )
    long_term_data = long_term(code, day)
    warnings = []
    if historical:
        warnings.append(
            "决策日 %s 为历史日期，ETF 外部证据只使用截止前已获取的同日缓存；"
            "无可证明快照的字段显示“暂缺”。" % day
        )
    else:
        warnings.append("本次为本地模式：未联网抓取 ETF 指数估值、折溢价、份额与公告。")
    out = _assemble(
        symbol=code,
        name=name,
        as_of=day,
        fetched_at=_now_text(now),
        quote=quote,
        index=index,
        valuation=valuation,
        nav=nav,
        flow=flow,
        announcements=announcements,
        long_term_data=long_term_data,
        errors=[],
        extra_warnings=warnings,
    )
    if historical:
        out = _HistoricalLocalContext(out)
        out["evidence_fetched_at"] = cached.get("fetched_at") if same_day else None
    return historical_context(out, day, clock=clock, symbol=code)


def historical_context(value: Any, as_of: Any, *, clock=None, symbol: Any = None) -> Dict[str, Any]:
    """Bound both the cache vintage and the observations inside each ETF block."""
    if not isinstance(value, dict) or not value:
        return {}
    clock = clock or research_clock.research_clock(as_of)
    if not clock.historical:
        return value

    observed_symbol = asset_router.code6(value.get("symbol"))
    if not observed_symbol or (symbol is not None and observed_symbol != asset_router.code6(symbol)):
        return {}
    same_day = clock.has_day(value.get("as_of"), exact=True)
    local = same_day and isinstance(value, _HistoricalLocalContext)
    captured = research_clock.market_datetime(value.get("evidence_fetched_at") if local else value.get("fetched_at"))
    timely = same_day and clock.available(captured)
    missing = "历史截止前无可证明快照"

    def block(key):
        raw = value.get(key)
        return dict(raw) if isinstance(raw, dict) else {}

    def bounded(item, *required, historical_local=False):
        limit = clock.cutoff if historical_local else captured
        if limit is None or not (same_day if historical_local else timely):
            return False
        if not all(item.get(key) for key in required):
            return False
        # Data dates must not outrun observation. Explicit availability fields
        # must also be no later than the snapshot that claimed to see them.
        dates = ("as_of", "date", "nav_date", "shares_date", "previous_date", "window_start", "window_end", "start", "end")
        times = ("quote_time", "fetched_at", "available_at", "published_at", "observed_at", "generated_at")
        for key in dates:
            if item.get(key):
                day = research_clock.market_day(item[key])
                if day is None or day > limit.date() or not clock.has_day(day):
                    return False
                stamp = research_clock.market_datetime(item[key])
                if stamp is not None and (stamp > limit or not clock.available(stamp)):
                    return False
        for key in times:
            if item.get(key):
                stamp = research_clock.market_datetime(item[key], date_only=key == "published_at")
                if stamp is None or stamp > limit or not clock.available(stamp):
                    return False
        for lo, hi in (("start", "end"), ("window_start", "window_end"), ("previous_date", "shares_date")):
            if item.get(lo) and item.get(hi) and research_clock.market_day(item[lo]) > research_clock.market_day(item[hi]):
                return False
        return True

    def unavailable():
        return {"ok": False, "status": missing}

    quote = block("quote")
    local_quote = local and quote.get("source") == "本地 data/cache none 日线（交易日截断）"
    if not quote.get("ok") or not bounded(quote, "quote_time", historical_local=local_quote):
        quote = unavailable()
    elif local_quote:
        quote.update(iopv=None, premium_pct=None, premium_label="")

    tracking = block("tracking_index")
    valuation = block("valuation")
    if not tracking or not bounded(tracking):
        tracking = unavailable()
    if not valuation.get("ok") or not bounded(valuation, "as_of"):
        valuation = unavailable()
    elif valuation.get("pe_20d_percentile") is not None and not (valuation.get("window_start") and valuation.get("window_end")):
        valuation.update(pe_20d_percentile=None, window_bars=None)

    nav = block("nav")
    if not nav.get("ok") or not bounded(nav, "nav_date"):
        nav = unavailable()

    flow = block("fund_flow")
    history = flow.get("history")
    if (not flow.get("ok") or not bounded(flow, "shares_date") or
            (history is not None and (not isinstance(history, list) or not all(
                isinstance(row, dict) and bounded(row, "date") for row in history)))):
        flow = unavailable()
    else:
        shares, previous = _num(flow.get("shares")), _num(flow.get("previous_shares"))
        delta = shares - previous if shares is not None and previous is not None and flow.get("previous_date") else None
        flow.update(previous_shares=previous if flow.get("previous_date") else None, change_shares=delta,
                    change_pct=round(delta / previous * 100, 4) if delta is not None and previous else None)
        if not (flow.get("window_start") and flow.get("window_end") and history):
            flow.update(net_subscribe_shares_20d=None, net_subscribe_pct_20d=None,
                        price_change_pct=None, flow_label="", interpretation="")
        shares_day = research_clock.market_day(flow["shares_date"])
        # Never derive an earlier session's amount from a later quote or NAV.
        amount_nav = nav if shares_day == research_clock.market_day(nav.get("nav_date")) else {}
        amount_quote = quote if shares_day == research_clock.market_day(quote.get("quote_time")) else {}
        flow = _empty_flow_with_nav(flow, amount_nav, amount_quote)

    announcements = block("announcements")
    items = announcements.get("items")
    if isinstance(items, list) and bounded(announcements):
        items = [item for item in items if isinstance(item, dict) and bounded(item, "date")]
    else:
        items = []
    announcements = {"ok": bool(items), "items": items,
                     "source": announcements.get("source", "") if items else "", "status": "OK" if items else missing}

    long_term_data = block("long_term")
    if (long_term_data.get("available") and long_term_data.get("adjust") == "none"
            and bounded(long_term_data, "as_of", historical_local=local)):
        for key in ("year1", "year3"):
            window = long_term_data.get(key)
            if not isinstance(window, dict) or not bounded(window, "start", "end", historical_local=local):
                long_term_data[key] = {"available": False}
        long_term_data["available"] = any(long_term_data[key].get("available") for key in ("year1", "year3"))
        long_term_data.pop("summary", None)
    else:
        long_term_data = {"available": False, "status": missing}

    price, iopv = _num(quote.get("price")), _num(quote.get("iopv"))
    pct = (price / iopv - 1) * 100 if price is not None and iopv and iopv > 0 else None
    premium = ({"ok": True, "premium_pct": pct, "iopv": iopv, "price": price,
                "premium_label": "折价" if pct < 0 else ("溢价" if pct > 0 else "平价"),
                "quote_time": quote["quote_time"], "status": "OK"} if pct is not None else unavailable())
    quote.update(premium_pct=pct, premium_label=premium.get("premium_label", ""))
    out = _HistoricalLocalContext(value) if local else dict(value)
    out.pop("historical_local", None)
    out.update(quote=quote, tracking_index=tracking, valuation=valuation, nav=nav, fund_flow=flow,
               announcements=announcements, long_term=long_term_data, premium_discount=premium)
    labels = {"tracking_index": "tracking_index", "valuation": "index_valuation", "nav": "nav",
              "fund_flow": "fund_flow", "announcements": "announcements", "premium_discount": "premium_discount",
              "quote": "quote", "long_term": "long_term"}
    out["status"] = {label: out[key].get("status") or "OK" for key, label in labels.items()}
    out["ok"] = any(out[key].get("ok") for key in ("quote", "valuation", "fund_flow"))
    out["warnings"] = ["ETF 历史证据按观测时刻与子字段的有效日期筛选；无可证明快照时留空。"]
    out["errors"] = []
    return out


def build(
    symbol: Any,
    as_of: Optional[str] = None,
    *,
    name: str = "",
    network: bool = True,
    cache_dir: Optional[Any] = None,
    now: Any = None,
    use_cache: bool = True,
    force_etf: bool = False,
) -> Dict[str, Any]:
    """Build the ETF data bundle.

    * non-ETF symbols return ok=False and never make a network call;
    * a historical as_of disables external calls even when network=True;
    * every upstream is isolated, so one missing source never breaks the
      prompt;
    * force_etf is used when the official API reports Unknown thscode for a
      code outside the ETF prefix table: the caller has already proved it is
      a fund, so quote/share/NAV lookups still apply.
    """
    code = asset_router.code6(symbol)
    asset = asset_router.resolve(symbol, name)
    day = _date_text(as_of) or date.today().isoformat()
    today = _date_text(now) or date.today().isoformat()
    if not asset.get("is_etf") and not force_etf:
        return {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "asset_type": asset.get("asset_type") or "unknown",
            "is_etf": False,
            "symbol": code,
            "name": name,
            "as_of": day,
            "status": {"asset_type": "非 ETF：%s" % (asset.get("reason") or "")},
            "warnings": [],
            "errors": [],
        }
    historical = research_clock.research_clock(day, historical=day < today,
                                                 now=now if isinstance(now, datetime) else None).historical
    path = _cache_path(code, cache_dir)
    cached = _read_cache(path)
    if (not historical and use_cache and cached and cached.get("as_of") == day
            and code and asset_router.code6(cached.get("symbol")) == code and _cache_fresh(cached, now)):
        return cached
    if not network or historical:
        out = local_context(code, day, name=name, cache_dir=cache_dir, now=now)
        if historical and network:
            out["status"]["network"] = "已禁用（历史决策日 PIT 保护）"
        return out

    quote = fetch_quote(code)
    index = tracking_index(code)
    valuation = fetch_index_valuation(index, day)
    nav = fetch_nav(code, day)
    previous = previous_trading_day(day)
    flow = fetch_shares(code, day, previous)
    announcements = fetch_announcements(code, day)
    long_term_data = long_term(code, day)
    errors: List[str] = []
    if not quote.get("ok"):
        errors.append(str(quote.get("status") or ""))
    if not valuation.get("ok"):
        errors.append(str(valuation.get("status") or ""))
    if not flow.get("ok"):
        errors.append(str(flow.get("status") or ""))
    out = _assemble(
        symbol=code,
        name=name,
        as_of=day,
        fetched_at=_now_text(now),
        quote=quote,
        index=index,
        valuation=valuation,
        nav=nav,
        flow=flow,
        announcements=announcements,
        long_term_data=long_term_data,
        errors=errors,
        extra_warnings=[],
    )
    try:
        _write_cache(path, out)
    except Exception:  # noqa: BLE001 - a cache failure must not break the prompt
        pass
    return out


def as_prompt_lines(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalise an ETF context into the small dict consumed by the prompt."""
    ctx = context or {}
    if not ctx.get("is_etf"):
        return {"available": False}
    valuation = ctx.get("valuation") or {}
    premium = ctx.get("premium_discount") or {}
    flow = ctx.get("fund_flow") or {}
    long_term_data = ctx.get("long_term") or {}
    items = (ctx.get("announcements") or {}).get("items") or []
    return {
        "available": bool(ctx.get("ok")),
        "symbol": ctx.get("symbol") or "",
        "name": ctx.get("name") or "",
        "tracking_index": ctx.get("tracking_index") or {},
        "valuation": valuation,
        "premium_discount": premium,
        "fund_flow": flow,
        "announcements": items[:5],
        "long_term": long_term_data,
        "status": ctx.get("status") or {},
        "warnings": ctx.get("warnings") or [],
        "source_note": ctx.get("source_note") or "",
        "fetched_at": ctx.get("fetched_at") or "",
    }
