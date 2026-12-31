# -*- coding: utf-8 -*-
"""Read-only realtime quote board (V8.2.0).

The board is a display layer only.  It polls public snapshot endpoints, never
talks to a broker, never writes a ledger and never creates an order.  Three
independent providers are supported so a single endpoint outage degrades to a
labelled fallback instead of a blank page:

* Sina hq.sinajs.cn - one batched request, GBK text, quote timestamp included;
* Tencent qt.gtimg.cn - one batched request, GBK text, 88 fields;
* Eastmoney push2 ulist - one batched JSON request with market id.

None of them is an exchange Level-1 feed.  Latency is usually seconds to tens
of seconds; the UI must keep that limitation visible.  The 1-minute chart uses
Tencent's public minute endpoint because Eastmoney trends2 proved unstable in
the feasibility probe (RemoteDisconnected on repeated requests).
"""
from __future__ import annotations

from workbench.core.tencent_units import shares_per_unit

import json
import math
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from workbench.core import trading_calendar as trading_calendar

SCHEMA_VERSION = "v8.3.0"
DEFAULT_TIMEOUT = 6.0
MAX_SYMBOLS = 80
MARKET_TZ = timezone(timedelta(hours=8))
STALE_SECONDS = 180.0
CLOCK_SKEW_SECONDS = 30.0
SESSION_STARTS = {"morning": dtime(9, 30), "afternoon": dtime(13, 0)}
PROVIDER_AUTO = "auto"
PROVIDERS = ("auto", "sina", "tencent", "eastmoney")
PROVIDER_LABELS = {
    "auto": "自动（新浪 → 腾讯 → 东财）",
    "sina": "新浪行情快照",
    "tencent": "腾讯行情快照",
    "eastmoney": "东方财富行情快照",
}
SINA_ENDPOINT = "https://hq.sinajs.cn/list="
TENCENT_ENDPOINT = "https://qt.gtimg.cn/q="
EASTMONEY_ENDPOINT = "https://push2.eastmoney.com/api/qt/ulist.np/get"
MINUTE_ENDPOINT = "https://web.ifzq.gtimg.cn/appstock/app/minute/query"

INDEX_SPECS: Tuple[Dict[str, str], ...] = (
    {"key": "idx_sh000001", "symbol": "000001", "query": "sh000001", "secid": "1.000001", "name": "上证指数", "short": "上证"},
    {"key": "idx_sz399001", "symbol": "399001", "query": "sz399001", "secid": "0.399001", "name": "深证成指", "short": "深成"},
    {"key": "idx_sz399006", "symbol": "399006", "query": "sz399006", "secid": "0.399006", "name": "创业板指", "short": "创业板"},
    {"key": "idx_sh000688", "symbol": "000688", "query": "sh000688", "secid": "1.000688", "name": "科创50", "short": "科创50"},
    {"key": "idx_sh000300", "symbol": "000300", "query": "sh000300", "secid": "1.000300", "name": "沪深300", "short": "沪深300"},
)
_INDEX_BY_QUERY = {item["query"]: item for item in INDEX_SPECS}
_INDEX_BY_KEY = {item["key"]: item for item in INDEX_SPECS}

_SINA_RE = re.compile(r'var hq_str_([a-z]{2}\d{6})="(.*?)";')
_CODE_RE = re.compile(r"^\d{6}$")


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "" or value == "-":
            return None
        number = float(str(value).replace(",", "").strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    number = _safe_float(value)
    return int(number) if number is not None else None


def code6(value: Any) -> str:
    """Normalize 600519 / sh600519 / 600519.SH to a six-digit code."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = text.split(".", 1)[0]
    if text.startswith(("sh", "sz", "bj")):
        text = text[2:]
    text = text.zfill(6) if text.isdigit() else text
    return text if _CODE_RE.match(text) else ""


def stock_query(code: Any) -> str:
    clean = code6(code)
    if not clean:
        return ""
    if clean[0] in "569":
        return "sh" + clean
    if clean[0] in "0123":
        return "sz" + clean
    if clean[0] in "48":
        return "bj" + clean
    return ""


def stock_secid(code: Any) -> str:
    clean = code6(code)
    if not clean:
        return ""
    return ("1." if clean[0] in "569" else "0.") + clean


def _headers(referer: str, *, accept: str = "*/*") -> Dict[str, str]:
    return {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
        "Referer": referer,
        "Accept": accept,
    }


def _http_get(url: str, headers: Mapping[str, str], timeout: float) -> Tuple[bytes, float]:
    started = time.perf_counter()
    request = urllib.request.Request(url, headers=dict(headers))
    with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:  # noqa: S310 - fixed public endpoints
        raw = response.read()
    return raw, round((time.perf_counter() - started) * 1000.0, 1)


def market_now(now: Optional[datetime] = None) -> datetime:
    """Return Beijing wall-clock time; naive inputs are already Beijing time."""
    if not isinstance(now, datetime):
        return datetime.now(MARKET_TZ).replace(tzinfo=None)
    if now.utcoffset() is None:
        return now
    return now.astimezone(MARKET_TZ).replace(tzinfo=None)


def _parse_clock(date_text: Any, time_text: Any) -> Tuple[str, str, Optional[datetime]]:
    day = str(date_text or "").strip()
    clock = str(time_text or "").strip()
    if day and clock:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y%m%d %H%M%S"):
            try:
                stamp = datetime.strptime(f"{day} {clock}", fmt)
            except ValueError:
                continue
            return stamp.date().isoformat(), stamp.strftime("%H:%M:%S"), stamp
    return day, clock, None


def _calendar_snapshot(day: date) -> Dict[str, Any]:
    """Describe the trading-calendar source and whether this day is confirmed."""
    try:
        info = trading_calendar.forward_coverage()
        source = str(info.get("source") or trading_calendar.SOURCE_WEEKDAY)
        first, last = info.get("first"), info.get("last")
        if source == trading_calendar.SOURCE_EXCHANGE:
            confirmed = True
            note = "交易日历来自 exchange_calendars 交易所日历"
        elif source == trading_calendar.SOURCE_DUCKDB and first and last:
            confirmed = str(first) <= day.isoformat() <= str(last)
            note = ("交易日历来自本地日线（%s 至 %s）" % (first, last)
                    + ("；此日在覆盖内" if confirmed else "；超出覆盖，按工作日估算，节假日可能误判"))
        else:
            confirmed = False
            note = "无可用交易日历，按工作日估算，节假日会算错"
        return {
            "calendar_source": source,
            "calendar_confirmed": bool(confirmed),
            "calendar_note": note,
            "calendar_last": last,
        }
    except Exception as exc:
        return {
            "calendar_source": trading_calendar.SOURCE_WEEKDAY,
            "calendar_confirmed": False,
            "calendar_note": "交易日历不可用：%s" % exc,
            "calendar_last": None,
        }


def market_state(now: Optional[datetime] = None) -> Dict[str, Any]:
    """Return the A-share session label in Beijing time.

    The trading calendar is resolved from the local session store (or an
    installed exchange calendar). Dates beyond that coverage are estimated as
    weekdays and flagged as unconfirmed, so a future holiday is never silently
    presented as a confirmed session.
    """
    moment = market_now(now)
    weekday = moment.weekday()
    clock = moment.time()
    calendar_info = _calendar_snapshot(moment.date())
    try:
        session_day = weekday < 5 and trading_calendar.is_trading_day(moment.date())
    except Exception:
        session_day = weekday < 5
    code = "pre_open"
    label = "未开盘"
    next_event = "09:15 集合竞价"
    session = ""
    if weekday >= 5:
        code, label, next_event = "weekend", "周末休市", "下周一 09:15 集合竞价"
    elif not session_day:
        code, label, next_event = "holiday", "节假日休市", "下一交易日 09:15 集合竞价"
    elif clock < dtime(9, 15):
        code, label, next_event = "pre_open", "未开盘", "09:15 集合竞价"
    elif clock < dtime(9, 25):
        code, label, next_event = "auction", "集合竞价", "09:25 竞价结束"
    elif clock < dtime(9, 30):
        code, label, next_event = "waiting", "等待开盘", "09:30 开盘"
    elif clock < dtime(11, 30):
        code, label, next_event, session = "trading", "交易中", "11:30 午间休市", "morning"
    elif clock < dtime(13, 0):
        code, label, next_event = "lunch", "午间休市", "13:00 恢复交易"
    elif clock < dtime(15, 0):
        code, label, next_event, session = "trading", "交易中", "15:00 收盘", "afternoon"
    else:
        code, label, next_event = "closed", "已收盘", "下一交易日 09:15 集合竞价"
    return {
        "code": code,
        "label": label,
        "is_trading": code == "trading",
        "weekday": weekday,
        "session": session,
        "next_event": next_event,
        "as_of": moment.isoformat(timespec="seconds"),
        "calendar_source": calendar_info["calendar_source"],
        "calendar_confirmed": calendar_info["calendar_confirmed"],
        "calendar_note": calendar_info["calendar_note"],
        "calendar_last": calendar_info["calendar_last"],
    }


def is_trading_session(now: Optional[datetime] = None) -> bool:
    return bool(market_state(now).get("is_trading"))


def expected_quote_date(now: Optional[datetime] = None, state: Optional[Mapping[str, Any]] = None) -> str:
    """Return the trading date a fresh quote should carry.

    Weekends, holidays and the pre-open window use the previous confirmed
    session so quotes are not marked stale before the first tick. During and
    after a session the expected date is today.
    """
    moment = market_now(now)
    snapshot = state if isinstance(state, Mapping) else market_state(moment)
    day = moment.date()
    code = str(snapshot.get("code") or "")

    def _last_session(anchor: date) -> date:
        try:
            found = trading_calendar.last_trading_day(anchor)
        except Exception:
            found = None
        if found is not None:
            return found
        while anchor.weekday() >= 5:
            anchor -= timedelta(days=1)
        return anchor

    if code in ("weekend", "holiday"):
        expected = _last_session(day)
    elif code in ("pre_open", "auction", "waiting"):
        expected = _last_session(day - timedelta(days=1))
    else:
        expected = day
    return expected.isoformat()


def _build_targets(watchlist: Iterable[Any], include_indices: bool = True) -> List[Dict[str, str]]:
    targets: List[Dict[str, str]] = []
    if include_indices:
        for spec in INDEX_SPECS:
            targets.append({
                "key": spec["key"],
                "symbol": spec["symbol"],
                "query": spec["query"],
                "secid": spec["secid"],
                "kind": "index",
                "name": spec["name"],
            })
    seen = set()
    for raw in watchlist or []:
        code = code6(raw)
        if not code or code in seen:
            continue
        query = stock_query(code)
        if not query:
            continue
        seen.add(code)
        targets.append({
            "key": code,
            "symbol": code,
            "query": query,
            "secid": stock_secid(code),
            "kind": "stock",
            "name": "",
        })
    return targets


def _parse_sina(raw: bytes) -> Dict[str, Dict[str, Any]]:
    text = raw.decode("gbk", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    out: Dict[str, Dict[str, Any]] = {}
    for match in _SINA_RE.finditer(text):
        query = match.group(1)
        fields = match.group(2).split(",")
        if len(fields) < 32:
            continue
        price = _safe_float(fields[3])
        prev_close = _safe_float(fields[2])
        if price is None or price <= 0:
            continue
        day = str(fields[30] or "").strip()
        clock = str(fields[31] or "").strip()
        out[query] = {
            "name": str(fields[0] or "").strip(),
            "price": price,
            "prev_close": prev_close,
            "open": _safe_float(fields[1]),
            "high": _safe_float(fields[4]),
            "low": _safe_float(fields[5]),
            "volume": _safe_float(fields[8]),
            "amount": _safe_float(fields[9]),
            "date": day,
            "time": clock,
            "source": "sina",
            "source_label": "新浪行情快照",
        }
    return out


def _parse_tencent(raw: bytes) -> Dict[str, Dict[str, Any]]:
    text = raw.decode("gbk", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    out: Dict[str, Dict[str, Any]] = {}
    for chunk in text.split(";"):
        if '="' not in chunk:
            continue
        head, body = chunk.split('="', 1)
        query = head.strip().split("v_")[-1].strip()
        if not query:
            continue
        fields = body.rsplit('";', 1)[0].split("~")
        if len(fields) < 35:
            continue
        price = _safe_float(fields[3])
        prev_close = _safe_float(fields[4])
        if price is None or price <= 0:
            continue
        raw_time = str(fields[30] or "").strip()
        day = ""
        clock = ""
        if len(raw_time) >= 14 and raw_time[:14].isdigit():
            day = "%s-%s-%s" % (raw_time[0:4], raw_time[4:6], raw_time[6:8])
            clock = "%s:%s:%s" % (raw_time[8:10], raw_time[10:12], raw_time[12:14])
        quantity = _safe_float(fields[6])
        amount_wan = _safe_float(fields[37]) if len(fields) > 37 else None
        out[query] = {
            "name": str(fields[1] or "").strip(),
            "price": price,
            "prev_close": prev_close,
            "open": _safe_float(fields[5]),
            "high": _safe_float(fields[33]) if len(fields) > 33 else None,
            "low": _safe_float(fields[34]) if len(fields) > 34 else None,
            "volume": quantity * shares_per_unit(query) if quantity is not None else None,
            "amount": amount_wan * 10000.0 if amount_wan is not None else None,
            "date": day,
            "time": clock,
            "source": "tencent",
            "source_label": "腾讯行情快照",
        }
    return out


def _parse_eastmoney(payload: Mapping[str, Any], targets: Sequence[Mapping[str, str]]) -> Dict[str, Dict[str, Any]]:
    data = (payload or {}).get("data") or {}
    rows = data.get("diff") or []
    by_market: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    target_code_counts = Counter(str(target.get("secid") or "").partition(".")[2] for target in targets)
    returned_code_counts: Counter[str] = Counter()
    for row in rows:
        code = str(row.get("f12") or "")
        market = str(row.get("f13") if row.get("f13") is not None else "")
        by_market[(market, code)] = row
        returned_code_counts[code] += 1
    out: Dict[str, Dict[str, Any]] = {}
    for target in targets:
        secid = str(target.get("secid") or "")
        market, _, code = secid.partition(".")
        row = by_market.get((market, code))
        if row is None and target_code_counts[code] == returned_code_counts[code] == 1:
            # Never substitute a known different exchange's quote.
            row = by_market.get(("", code))
        if row is None:
            continue
        price = _safe_float(row.get("f2"))
        prev_close = _safe_float(row.get("f18"))
        if price is None or price <= 0:
            continue
        stamp = _safe_float(row.get("f124"))
        day = ""
        clock = ""
        if stamp:
            try:
                moment = datetime.fromtimestamp(stamp, tz=MARKET_TZ)
                day = moment.strftime("%Y-%m-%d")
                clock = moment.strftime("%H:%M:%S")
            except (OverflowError, OSError, ValueError):
                day = clock = ""
        volume_lots = _safe_float(row.get("f5"))
        out[str(target["key"])] = {
            "name": str(row.get("f14") or "").strip(),
            "price": price,
            "prev_close": prev_close,
            "open": _safe_float(row.get("f17")),
            "high": _safe_float(row.get("f15")),
            "low": _safe_float(row.get("f16")),
            "volume": volume_lots * 100.0 if volume_lots is not None else None,
            "amount": _safe_float(row.get("f6")),
            "date": day,
            "time": clock,
            "source": "eastmoney",
            "source_label": "东方财富行情快照",
        }
    return out


def _call_provider(provider: str, targets: Sequence[Mapping[str, str]], timeout: float) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    started = time.perf_counter()
    meta: Dict[str, Any] = {"provider": provider, "provider_label": PROVIDER_LABELS.get(provider, provider), "ok": False, "latency_ms": 0.0, "bytes": 0, "rows": 0, "requested": len(targets), "matched": 0, "error": ""}
    raw: Optional[bytes] = None
    latency = 0.0
    try:
        if provider == "sina":
            url = SINA_ENDPOINT + ",".join(str(item["query"]) for item in targets)
            raw, latency = _http_get(url, _headers("https://finance.sina.com.cn"), timeout)
            parsed = _parse_sina(raw)
        elif provider == "tencent":
            url = TENCENT_ENDPOINT + ",".join(str(item["query"]) for item in targets)
            raw, latency = _http_get(url, _headers("https://gu.qq.com/"), timeout)
            parsed = _parse_tencent(raw)
        elif provider == "eastmoney":
            url = EASTMONEY_ENDPOINT + "?" + urllib.parse.urlencode({
                "secids": ",".join(str(item["secid"]) for item in targets),
                "fields": "f2,f3,f4,f5,f6,f12,f13,f14,f15,f16,f17,f18,f124",
                "fltt": "2",
                "invt": "2",
            })
            raw, latency = _http_get(url, _headers("https://quote.eastmoney.com/"), timeout)
            payload = json.loads(raw.decode("utf-8", "replace"))
            parsed = _parse_eastmoney(payload, targets)
        else:
            raise ValueError("unknown provider: %r" % provider)
        meta.update({"ok": bool(parsed), "latency_ms": latency, "bytes": len(raw), "rows": len(parsed), "error": "" if parsed else "接口返回空数据"})
        return parsed, meta
    except Exception as exc:  # noqa: BLE001 - provider errors are data, never page-fatal
        elapsed = latency if raw is not None else round((time.perf_counter() - started) * 1000.0, 1)
        meta.update({"ok": False, "latency_ms": elapsed, "bytes": len(raw) if raw is not None else 0, "error": "%s: %s" % (type(exc).__name__, str(exc)[:180])})
        return {}, meta


def _provider_order(provider: str) -> List[str]:
    key = str(provider or PROVIDER_AUTO).strip().lower()
    if key in ("sina", "tencent", "eastmoney"):
        return [key]
    return ["sina", "tencent", "eastmoney"]


def _quote_recency(item: Mapping[str, Any], state: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
    day, clock, stamp = _parse_clock(item.get("date"), item.get("time"))
    expected = date.fromisoformat(expected_quote_date(now, state))
    try:
        quote_date = stamp.date() if stamp else date.fromisoformat(day)
    except ValueError:
        quote_date = None
    elapsed = (now - stamp).total_seconds() if stamp is not None else None
    issue = ""
    if quote_date is not None and (quote_date > now.date() or (elapsed is not None and elapsed < -CLOCK_SKEW_SECONDS)):
        issue, stamp, elapsed = "行情时间晚于当前北京时间", None, None
    elif not day or not clock:
        issue = "来源未提供完整行情时间"
    elif stamp is None:
        issue = "来源行情时间格式无效"

    stale_reason = ""
    if quote_date is not None and quote_date < expected:
        stale_reason = f"行情日期落后应有交易日 {expected.isoformat()}"
    elif state.get("is_trading") and stamp is not None:
        start_time = SESSION_STARTS.get(str(state.get("session")))
        session_start = datetime.combine(now.date(), start_time) if start_time else stamp
        # Lunch must not count towards the afternoon's freshness window.
        if (now - max(stamp, session_start)).total_seconds() > STALE_SECONDS:
            stale_reason = f"本交易时段内行情超过 {STALE_SECONDS:.0f} 秒未更新"
    return {
        "date": day, "time": clock, "stale": bool(stale_reason), "stale_reason": stale_reason,
        "age_seconds": max(0.0, elapsed) if elapsed is not None else None,
        "quote_time_issue": issue,
    }


def _finalize_quote(raw: Mapping[str, Any], target: Mapping[str, str], state: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
    price = _safe_float(raw.get("price"))
    prev_close = _safe_float(raw.get("prev_close"))
    if price is None or price <= 0:
        return {}
    change = price - prev_close if prev_close is not None and prev_close > 0 else None
    change_pct = (change / prev_close * 100.0) if change is not None else None
    open_price = _safe_float(raw.get("open"))
    high = _safe_float(raw.get("high"))
    low = _safe_float(raw.get("low"))
    amplitude = ((high - low) / prev_close * 100.0) if (high is not None and low is not None and prev_close and prev_close > 0) else None
    recency = _quote_recency(raw, state, now)
    alert = ""
    if change_pct is not None:
        if abs(change_pct) >= 9.8:
            alert = "极端波动"
        elif change_pct >= 5.0:
            alert = "大涨"
        elif change_pct <= -5.0:
            alert = "大跌"
    if not alert and amplitude is not None and amplitude >= 8.0:
        alert = "振幅大"
    return {
        "key": str(target.get("key")),
        "symbol": str(target.get("symbol")),
        "query": str(target.get("query")),
        "secid": str(target.get("secid")),
        "kind": str(target.get("kind") or "stock"),
        "name": str(raw.get("name") or target.get("name") or target.get("symbol")),
        "price": price,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "open": open_price,
        "high": high,
        "low": low,
        "amplitude_pct": amplitude,
        "volume": _safe_float(raw.get("volume")),
        "amount": _safe_float(raw.get("amount")),
        "source": str(raw.get("source") or ""),
        "source_label": str(raw.get("source_label") or ""),
        **recency,
    }


def breadth(quotes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    stocks = [dict(item) for item in quotes if str(item.get("kind")) == "stock"]
    pcts = [float(item["change_pct"]) for item in stocks if item.get("change_pct") is not None]
    up = sum(1 for value in pcts if value > 0)
    down = sum(1 for value in pcts if value < 0)
    flat = len(pcts) - up - down
    ordered = sorted(pcts)
    median = ordered[len(ordered) // 2] if ordered else None
    if ordered and len(ordered) % 2 == 0:
        median = (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0
    comparable = [item for item in stocks if item.get("change_pct") is not None]
    amounts = [float(item["amount"]) for item in stocks if item.get("amount") is not None]
    strongest = max(comparable, key=lambda item: float(item["change_pct"]), default=None)
    weakest = min(comparable, key=lambda item: float(item["change_pct"]), default=None)
    return {
        "total": len(stocks),
        "with_change": len(pcts),
        "up": up,
        "down": down,
        "flat": flat,
        "up_ratio": (up / len(pcts)) if pcts else None,
        "avg_pct": (sum(pcts) / len(pcts)) if pcts else None,
        "median_pct": median,
        "alerts": sum(1 for item in stocks if item.get("alert")),
        "amount_total": sum(amounts) if amounts else None,
        "with_amount": len(amounts),
        "strongest": ({"symbol": strongest.get("symbol"), "name": strongest.get("name"), "change_pct": strongest.get("change_pct")} if strongest else None),
        "weakest": ({"symbol": weakest.get("symbol"), "name": weakest.get("name"), "change_pct": weakest.get("change_pct")} if weakest else None),
    }


def _quote_summary(quotes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    valid_times = []
    for item in quotes:
        if not item.get("quote_time_issue"):
            stamp = _parse_clock(item.get("date"), item.get("time"))[2]
            if stamp is not None:
                valid_times.append(stamp)
    latest = max(valid_times, default=None)
    return {
        "latest_date": latest.date().isoformat() if latest else "",
        "latest_time": latest.strftime("%H:%M:%S") if latest else "",
        "stale_count": sum(1 for item in quotes if item.get("stale")),
        "time_unknown_count": sum(1 for item in quotes if item.get("quote_time_issue")),
    }


def dashboard_as_of(payload: Mapping[str, Any], now: Optional[datetime] = None, *, state: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Recheck displayed dates and ages without fetching or mutating the cache."""
    moment = market_now(now)
    market = state if state is not None else market_state(moment)
    indices = [{**item, **_quote_recency(item, market, moment)} for item in payload.get("indices") or []]
    stocks = [{**item, **_quote_recency(item, market, moment)} for item in payload.get("stocks") or []]
    quotes = indices + stocks
    return {**payload, "market": market, "quotes": quotes, "indices": indices, "stocks": stocks, **_quote_summary(quotes)}


def fetch_dashboard(
    watchlist: Iterable[Any],
    *,
    provider: str = PROVIDER_AUTO,
    timeout: float = DEFAULT_TIMEOUT,
    now: Optional[datetime] = None,
    include_indices: bool = True,
    max_symbols: int = MAX_SYMBOLS,
) -> Dict[str, Any]:
    moment = market_now(now)
    state = market_state(moment)
    targets = _build_targets(watchlist, include_indices=include_indices)[:max(1, int(max_symbols))]
    settings = {"provider": provider, "timeout": timeout, "include_indices": include_indices}
    if not targets:
        return {
            "ok": False, "schema": SCHEMA_VERSION, "error": "没有可请求的标的",
            "generated_at": moment.isoformat(timespec="seconds"), "market": state,
            "quotes": [], "indices": [], "stocks": [], "breadth": breadth([]), "requested": 0,
            "received": 0, "watchlist_size": 0, "missing": [], "missing_targets": [], "warnings": ["自选为空，且没有指数请求。"],
            "attempts": [], "provider": "", "provider_label": "", "source_label": "", "latency_ms": 0.0,
            "request_ms": None, "bytes": 0, "settings": settings, **_quote_summary([]),
        }
    attempts: List[Dict[str, Any]] = []
    chosen = ""
    quotes: List[Dict[str, Any]] = []
    for name in _provider_order(provider):
        parsed, meta = _call_provider(name, targets, timeout)
        attempts.append(meta)
        if not parsed:
            continue
        candidate: List[Dict[str, Any]] = []
        for target in targets:
            # Sina/Tencent key parsed rows by query ("sh600519"), Eastmoney by
            # the stable target key ("600519"/"idx_sh000001").  Try both so a
            # successful provider response can never be silently dropped.
            raw = parsed.get(str(target["key"])) or parsed.get(str(target["query"]))
            if not raw:
                continue
            clean = _finalize_quote(raw, target, state, moment)
            if clean:
                candidate.append(clean)
        meta["matched"] = len(candidate)
        if candidate:
            # Keep the fullest answer instead of stopping at the first one.
            # A partial source is common when one endpoint lags a few codes;
            # the next source may cover the rest.  Only pay for extra requests
            # when the current best still has gaps.
            if len(candidate) > len(quotes):
                chosen = name
                quotes = candidate
            if len(quotes) >= len(targets):
                break
        else:
            meta.update({"ok": False, "error": meta.get("error") or "解析到行情但无法匹配价格或代码"})
    quotes.sort(key=lambda item: (0 if item.get("kind") == "index" else 1, str(item.get("symbol"))))
    received_keys = {item["key"] for item in quotes}
    missing_targets = [target for target in targets if target["key"] not in received_keys]
    missing = [item["name"] or item["symbol"] for item in missing_targets]
    warnings: List[str] = []
    if missing and quotes:
        warnings.append("缺少 %d 个标的：%s" % (len(missing), "、".join(missing[:8])))
    chosen_index = next((index for index, item in enumerate(attempts) if item.get("provider") == chosen), -1)
    previous = attempts[:chosen_index] if chosen_index > 0 else []
    failed_previous = [item for item in previous if not item.get("ok")]
    partial_previous = [item for item in previous if item.get("ok") and int(item.get("matched") or 0) < len(targets)]
    if failed_previous and chosen:
        warnings.append("前序行情源失败，已切换到 %s。" % PROVIDER_LABELS.get(chosen, chosen))
    elif partial_previous and chosen:
        warnings.append("前序行情源覆盖不足，已切换到覆盖更多标的的 %s。" % PROVIDER_LABELS.get(chosen, chosen))
    chosen_meta = next((item for item in attempts if item.get("provider") == chosen), {})
    indices = [item for item in quotes if item.get("kind") == "index"]
    stocks = [item for item in quotes if item.get("kind") == "stock"]
    error = ""
    if not chosen:
        if len(attempts) == 1:
            item = attempts[0]
            label = item.get("provider_label") or PROVIDER_LABELS[_provider_order(provider)[0]]
            error = "%s未返回可用行情：%s" % (label, item.get("error") or "没有可用价格")
        else:
            error = "本轮三个公开行情源均未返回可用行情"
    return {
        "ok": bool(quotes),
        "schema": SCHEMA_VERSION,
        "error": error,
        "generated_at": moment.isoformat(timespec="seconds"),
        "market": state,
        "provider": chosen,
        "provider_label": PROVIDER_LABELS.get(chosen, chosen),
        "source_label": (quotes[0].get("source_label") if quotes else ""),
        "latency_ms": chosen_meta.get("latency_ms") or 0.0,
        "request_ms": round(sum(float(item.get("latency_ms") or 0.0) for item in attempts), 1) if attempts else None,
        "bytes": chosen_meta.get("bytes") or 0,
        "requested": len(targets),
        "received": len(quotes),
        "watchlist_size": len(stocks),
        "indices": indices,
        "stocks": stocks,
        "quotes": quotes,
        "breadth": breadth(quotes),
        "missing": missing,
        "missing_targets": missing_targets,
        "warnings": warnings,
        "attempts": attempts,
        **_quote_summary(quotes),
        "settings": settings,
    }


def _minute_query(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in _INDEX_BY_KEY:
        return _INDEX_BY_KEY[text]["query"]
    if text.startswith(("sh", "sz", "bj")) and len(text) == 8 and text[2:].isdigit():
        return text
    code = code6(text)
    return stock_query(code) if code else ""


def fetch_minute(value: Any, *, timeout: float = DEFAULT_TIMEOUT, now: Optional[datetime] = None) -> Dict[str, Any]:
    query = _minute_query(value)
    moment = market_now(now)
    if not query:
        return {"ok": False, "error": "分时标的无效", "points": [], "query": "", "request_ms": None}
    started = time.perf_counter()
    raw: Optional[bytes] = None
    latency = 0.0
    try:
        url = MINUTE_ENDPOINT + "?" + urllib.parse.urlencode({"code": query})
        raw, latency = _http_get(url, _headers("https://gu.qq.com/"), timeout)
        payload = json.loads(raw.decode("utf-8", "replace"))
        node = (payload.get("data") or {}).get(query) or {}
        qt = ((node.get("qt") or {}).get(query) or [])
        name = str(qt[1] if len(qt) > 1 else "")
        pre_close = _safe_float(qt[4]) if len(qt) > 4 else None
        block = node.get("data") or {}
        raw_rows = block.get("data") or []
        date_text = str(block.get("date") or "")
        day = ""
        if len(date_text) == 8 and date_text.isdigit():
            day = "%s-%s-%s" % (date_text[0:4], date_text[4:6], date_text[6:8])
        points: List[Dict[str, Any]] = []
        prev_volume = 0.0
        prev_amount = 0.0
        for row in raw_rows:
            parts = str(row or "").strip().split()
            if len(parts) < 3:
                continue
            clock = parts[0]
            if len(clock) != 4 or not clock.isdigit() or clock > "1500":
                continue
            price = _safe_float(parts[1])
            if price is None or price <= 0:
                continue
            cum_volume = _safe_float(parts[2]) or 0.0
            cum_amount = _safe_float(parts[3]) if len(parts) > 3 else 0.0
            volume = max(0.0, cum_volume - prev_volume)
            amount = max(0.0, (cum_amount or 0.0) - prev_amount)
            points.append({
                "time": "%s:%s" % (clock[:2], clock[2:]),
                "price": price,
                "volume": volume,
                "amount": amount,
                "cum_volume": cum_volume,
            })
            prev_volume = cum_volume
            prev_amount = cum_amount or 0.0
        warnings: List[str] = []
        if len(points) < 100 and (market_state(moment).get("code") == "closed" or day != moment.date().isoformat()):
            warnings.append("该数据日仅返回 %d 个分时点，可能停牌或来源不完整。" % len(points))
        return {
            "ok": bool(points),
            "query": query,
            "name": name or query,
            "date": day,
            "pre_close": pre_close,
            "points": points,
            "latest": points[-1] if points else None,
            "request_ms": latency,
            "latency_ms": latency,
            "bytes": len(raw),
            "source": "tencent_minute",
            "source_label": "腾讯公开分时（1 分钟）",
            "warnings": warnings,
            "error": "" if points else "分时接口返回空数据",
            "generated_at": moment.isoformat(timespec="seconds"),
        }
    except Exception as exc:  # noqa: BLE001
        elapsed = latency if raw is not None else round((time.perf_counter() - started) * 1000.0, 1)
        return {"ok": False, "query": query, "points": [], "request_ms": elapsed,
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:180]),
                "generated_at": moment.isoformat(timespec="seconds")}


def table_rows(quotes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in quotes:
        rows.append({
            "类型": "指数" if item.get("kind") == "index" else "自选",
            "代码": item.get("symbol") or "",
            "名称": item.get("name") or "",
            "现价": item.get("price"),
            "涨跌幅": item.get("change_pct"),
            "涨跌额": item.get("change"),
            "今开": item.get("open"),
            "最高": item.get("high"),
            "最低": item.get("low"),
            "成交额": item.get("amount"),
            "成交量": item.get("volume"),
            "行情时间": item.get("time") or "",
            "异动": item.get("alert") or "",
            "过期": "是" if item.get("stale") else "",
        })
    return rows


def format_amount(value: Any) -> str:
    number = _safe_float(value)
    if number is None:
        return "—"
    if abs(number) >= 1e8:
        return "%.2f 亿" % (number / 1e8)
    if abs(number) >= 1e4:
        return "%.1f 万" % (number / 1e4)
    return "%.0f" % number


def format_volume(value: Any) -> str:
    number = _safe_float(value)
    if number is None:
        return "—"
    lots = number / 100.0
    if abs(lots) >= 1e4:
        return "%.2f 万手" % (lots / 1e4)
    return "%.0f 手" % lots


def format_pct(value: Any, *, signed: bool = True) -> str:
    number = _safe_float(value)
    if number is None:
        return "—"
    return ("%+.2f%%" if signed else "%.2f%%") % number


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_TIMEOUT",
    "MAX_SYMBOLS",
    "PROVIDER_AUTO",
    "PROVIDERS",
    "PROVIDER_LABELS",
    "INDEX_SPECS",
    "code6",
    "stock_query",
    "stock_secid",
    "market_now",
    "market_state",
    "is_trading_session",
    "expected_quote_date",
    "breadth",
    "fetch_dashboard",
    "dashboard_as_of",
    "fetch_minute",
    "table_rows",
    "format_amount",
    "format_volume",
    "format_pct",
]
