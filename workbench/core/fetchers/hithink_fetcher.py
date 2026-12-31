# -*- coding: utf-8 -*-
"""Official Tonghuashun (Hithink) Fuyao daily-bar API adapter.

Endpoint contract (verified against the public docs and a live probe):
    A-share: GET https://fuyao.aicubes.cn/api/a-share/prices/historical
             thscode=600519.SH&interval=1d&start=<ms>&end=<ms>&adjust=none|forward
    Fund/ETF: GET https://fuyao.aicubes.cn/api/fund/market/historical
             thscode=510300.SH&interval=1d&start=<ms>&end=<ms>

The exchange suffix is mandatory on both endpoints (510300 -> code 3001 Fund
not found; 510300.SH -> ok; the A-share endpoint answers 1002 Unknown thscode
for an ETF).  The fund endpoint only serves forward-adjusted (qfq) prices and
caps a window at five calendar years; A-share windows may span eight.  Both
report volume in shares, turnover in CNY, one symbol per request; this adapter
converts volume to the workbench's lots contract and never estimates a missing
bar or amount.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .. import local_secrets
from .base import DataFetcher, DataSourceError, UnsupportedAdjustment, market_prefix
from .health import record_attempt
from .normalize import normalize_frame

BASE_URL = "https://fuyao.aicubes.cn"
HISTORICAL_URL = BASE_URL + "/api/a-share/prices/historical"
FUND_HISTORICAL_URL = BASE_URL + "/api/fund/market/historical"
FUND_SNAPSHOT_URL = BASE_URL + "/api/fund/market/snapshot"
SNAPSHOT_URL = BASE_URL + "/api/a-share/prices/snapshot"
ASHARE_SPAN_YEARS = 8
FUND_SPAN_YEARS = 5
SOURCE_NAME = "hithink"
SOURCE_LABEL = "官方API"
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "QuantWorkbench/2.4 (+local research; dry-run)",
}
_ERROR_HINTS = {
    1002: "参数格式错误，请检查代码后缀、毫秒时间戳与 adjust 取值",
    1003: "参数超出范围（ETF 历史单次窗口最长 5 个自然年）",
    2001: "API Key 缺失或无效",
    2003: "API Key 缺失、无效、被撤销或无数据权限",
    4001: "请求过于频繁，已触发官方 API 限流",
}


def _bare_code(symbol: str) -> str:
    code = str(symbol or "").strip().upper()
    code = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
    if code.startswith(("SH", "SZ", "BJ")) and len(code) == 8:
        code = code[2:]
    if not (len(code) == 6 and code.isdigit()):
        raise DataSourceError(SOURCE_NAME, "invalid six-digit symbol: %s" % symbol)
    return code


def is_fund_symbol(symbol: str) -> bool:
    """True for exchange-traded funds: SH 5xxxxx and SZ 15/16/18xxxx.

    The A-share endpoint rejects an ETF with 1002 Unknown thscode, so the symbol
    must be routed to /api/fund/market/historical instead.
    """
    code = _bare_code(symbol)
    return code.startswith("5") or code.startswith(("15", "16", "18"))


def _fund_thscode(symbol: str) -> str:
    """Fund codes take a mandatory suffix; 5xxxxx is Shanghai, the rest Shenzhen."""
    code = _bare_code(symbol)
    return code + (".SH" if code.startswith("5") else ".SZ")


def to_thscode(symbol: str) -> str:
    """Return the exchange-qualified code required by the official A-share API."""
    code = _bare_code(symbol)
    return code + (".SH" if market_prefix(code) == "sh" else ".SZ")


def _segments(start: str, end: str, span_years: int = ASHARE_SPAN_YEARS) -> List[tuple[str, str]]:
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if first > last:
        raise ValueError("start %s is after end %s" % (start, end))
    if span_years <= 0:
        raise ValueError("span_years must be positive")
    out: List[tuple[str, str]] = []
    cursor = first
    while cursor <= last:
        stop = min(cursor + pd.DateOffset(years=int(span_years)) - pd.Timedelta(days=1), last)
        out.append((cursor.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        cursor = stop + pd.Timedelta(days=1)
    return out


def _ms_start(day: str) -> int:
    return int(pd.Timestamp(day, tz="Asia/Shanghai").timestamp() * 1000)


def _ms_end(day: str) -> int:
    stop = pd.Timestamp(day, tz="Asia/Shanghai") + pd.Timedelta(days=1)
    return int(stop.timestamp() * 1000) - 1


def _safe_body(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace").strip().replace("\n", " ")
    return text[:400]


def _request_json(url: str, api_key: str, timeout: float) -> Dict[str, Any]:
    """One authenticated GET; errors are sanitized and never echo the key."""
    headers = dict(HEADERS)
    headers["X-api-key"] = str(api_key)
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            status = int(getattr(response, "status", 200))
            raw = response.read()
    except urllib.error.HTTPError as exc:
        body = _safe_body(exc.read() or b"")
        raise DataSourceError(
            SOURCE_NAME, "HTTP %s from official API: %s" % (exc.code, body or exc.reason)
        )
    except Exception as exc:  # noqa: BLE001 - network boundary
        raise DataSourceError(
            SOURCE_NAME, "%s: %s" % (type(exc).__name__, str(exc)[:300])
        )
    if status != 200:
        raise DataSourceError(SOURCE_NAME, "HTTP %s from official API" % status)
    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataSourceError(SOURCE_NAME, "invalid JSON: %s" % str(exc)[:200])
    if not isinstance(payload, dict):
        raise DataSourceError(SOURCE_NAME, "unexpected payload type")
    code = payload.get("code")
    if code not in (0, "0"):
        try:
            code_int = int(code)
        except (TypeError, ValueError):
            code_int = -1
        message = str(payload.get("message") or "official API error")
        hint = _ERROR_HINTS.get(code_int)
        detail = "code=%s %s" % (code, message)
        if hint:
            detail += "（%s）" % hint
        request_id = str(payload.get("request_id") or "")
        if request_id:
            detail += " request_id=%s" % request_id
        raise DataSourceError(SOURCE_NAME, detail)
    return payload


def _items(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = payload.get("data")
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        raw = data.get("item")
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
    return []


def _parse_history(payload: Dict[str, Any], symbol: str,
                   allow_empty: bool = False) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for item in _items(payload):
        try:
            raw_ms = item.get("date_ms")
            if raw_ms is None:
                continue
            day = pd.to_datetime(float(raw_ms), unit="ms", utc=True)
            day = day.tz_convert("Asia/Shanghai").tz_localize(None).normalize()
            records.append({
                "date": day,
                "open": float(item.get("open_price")),
                "high": float(item.get("high_price")),
                "low": float(item.get("low_price")),
                "close": float(item.get("close_price")),
                # Official API reports shares; the canonical contract is lots.
                "volume": float(item.get("volume")) / 100.0,
                "amount": float(item.get("turnover")),
            })
        except (TypeError, ValueError):
            continue
    if not records:
        if allow_empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close",
                                         "volume", "amount"])
        raise DataSourceError(SOURCE_NAME, "zero usable history rows for %s" % symbol)
    return pd.DataFrame(records)


class HithinkFetcher(DataFetcher):
    name = SOURCE_NAME
    label = SOURCE_LABEL
    supports_raw = {"none", "qfq"}
    supports_qfq = True
    source_url = HISTORICAL_URL

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = str(api_key or "").strip()
        self.last_request_id = ""

    @staticmethod
    def configured() -> bool:
        return bool(local_secrets.get_hithink_api_key())

    def _key(self) -> str:
        key = self._api_key or local_secrets.get_hithink_api_key()
        if not key:
            raise DataSourceError(SOURCE_NAME, "未配置官方 API Key，已跳过")
        return key

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust not in self.supports_raw:
            raise UnsupportedAdjustment(SOURCE_NAME, "unsupported adjustment %s" % adjust)
        fund = is_fund_symbol(symbol)
        if fund and adjust == "none":
            # The fund endpoint only serves forward-adjusted prices.  Returning
            # them as "none" would fake an unadjusted series and corrupt the PIT
            # audit, so let the source pool fall through to a real raw source.
            raise UnsupportedAdjustment(
                SOURCE_NAME,
                "官方基金端点只提供前复权价，无原始价（%s 的 none 视图需其他数据源）" % symbol,
            )
        key = self._key()
        self.last_request_id = ""
        frames: List[pd.DataFrame] = []
        empty_windows: List[str] = []
        if fund:
            thscode = _fund_thscode(symbol)
            url = FUND_HISTORICAL_URL
            windows = _segments(start, end, FUND_SPAN_YEARS)
        else:
            thscode = to_thscode(symbol)
            url = HISTORICAL_URL
            windows = _segments(start, end, ASHARE_SPAN_YEARS)
        for seg_start, seg_end in windows:
            frame, request_id = self._fetch_window(
                url, thscode, seg_start, seg_end, adjust, fund, key, timeout,
                symbol, allow_empty=fund,
            )
            self.last_request_id = request_id or self.last_request_id
            if frame.empty and fund:
                # The official fund endpoint returns an empty item list when a
                # window starts before its coverage (ETF history starts around
                # 2022).  Retry that window one year at a time so an old empty
                # head cannot poison the whole 5-year segment.
                subframes: List[pd.DataFrame] = []
                sub_windows = _segments(seg_start, seg_end, 1)
                if len(sub_windows) > 1:
                    for sub_start, sub_end in sub_windows:
                        sub, sub_rid = self._fetch_window(
                            url, thscode, sub_start, sub_end, adjust, fund, key,
                            timeout, symbol, allow_empty=True,
                        )
                        self.last_request_id = sub_rid or self.last_request_id
                        if not sub.empty:
                            subframes.append(sub)
                if subframes:
                    frame = pd.concat(subframes, ignore_index=True)
            if frame.empty:
                empty_windows.append("%s..%s" % (seg_start, seg_end))
            else:
                frames.append(frame)
        if not frames:
            detail = "，".join(empty_windows[:6]) or "%s..%s" % (start, end)
            hint = ""
            if fund:
                hint = "（官方 ETF 历史覆盖约从 2022 年起；已按 5 年/1 年分段重试，仍无可用行）"
            raise DataSourceError(
                SOURCE_NAME,
                "zero usable history rows for %s in %s%s" % (symbol, detail, hint),
            )
        merged = pd.concat(frames, ignore_index=True)
        return normalize_frame(
            merged, symbol=str(symbol), source=SOURCE_NAME, start=start, end=end
        )

    def _fetch_window(self, url: str, thscode: str, seg_start: str, seg_end: str,
                      adjust: str, fund: bool, key: str, timeout: float,
                      symbol: str,
                      allow_empty: bool = False) -> tuple[pd.DataFrame, str]:
        """One official request.  Empty ETF windows are returned, not raised."""
        params = {
            "thscode": thscode,
            "interval": "1d",
            "start": _ms_start(seg_start),
            "end": _ms_end(seg_end),
        }
        if not fund:
            params["adjust"] = "forward" if adjust == "qfq" else "none"
        query = urllib.parse.urlencode(params)
        payload = _request_json(url + "?" + query, key, timeout)
        request_id = str(payload.get("request_id") or "")
        return _parse_history(payload, symbol, allow_empty=allow_empty), request_id

    def fetch_fund_snapshot(self, symbol: str, timeout: float = 5.0,
                            now: Optional[datetime] = None) -> Dict[str, Any]:
        """Official ETF/LOF snapshot, normalized to one real daily bar.

        The fund snapshot endpoint accepts one exchange-qualified code and
        rejects comma-separated lists.  It reports volume in shares and
        turnover in CNY; this adapter converts volume to lots and never fills
        an intraday quote as if it were a completed daily bar.
        """
        if not is_fund_symbol(symbol):
            raise DataSourceError(SOURCE_NAME, "not an ETF/LOF symbol: %s" % symbol)
        key = self._key()
        params = {"thscode": _fund_thscode(symbol)}
        query = urllib.parse.urlencode(params)
        payload = _request_json(FUND_SNAPSHOT_URL + "?" + query, key, timeout)
        items = _items(payload)
        if not items:
            raise DataSourceError(SOURCE_NAME, "empty fund snapshot for %s" % symbol)
        item = items[0]
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        try:
            raw_ts = item.get("timestamp") or data.get("timestamp")
            if raw_ts is None:
                raise ValueError("missing timestamp")
            stamp = pd.Timestamp(float(raw_ts), unit="ms", tz="UTC")
            stamp = stamp.tz_convert("Asia/Shanghai")
            snap_date = stamp.normalize().tz_localize(None)
            open_price = float(item.get("open_price"))
            high_price = float(item.get("high_price"))
            low_price = float(item.get("low_price"))
            close_price = float(item.get("last_price"))
            raw_volume = item.get("volume")
            raw_turnover = item.get("turnover")
            volume_lots = float(raw_volume) / 100.0 if raw_volume is not None else 0.0
            amount = float(raw_turnover) if raw_turnover is not None else 0.0
        except (TypeError, ValueError) as exc:
            raise DataSourceError(
                SOURCE_NAME, "invalid fund snapshot for %s: %s" % (symbol, str(exc)[:160])
            )
        if min(open_price, high_price, low_price, close_price) <= 0:
            raise DataSourceError(SOURCE_NAME, "non-positive fund snapshot price for %s" % symbol)
        prev_raw = item.get("prev_price")
        try:
            prev_close = float(prev_raw) if prev_raw is not None else None
        except (TypeError, ValueError):
            prev_close = None
        current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Shanghai")
        if current.tzinfo is None:
            current = current.tz_localize("Asia/Shanghai")
        else:
            current = current.tz_convert("Asia/Shanghai")
        closed = bool(
            snap_date.date() < current.date()
            or (snap_date.date() == current.date()
                and (current.hour * 60 + current.minute) >= 15 * 60)
        )
        return {
            "date": snap_date.strftime("%Y-%m-%d"),
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "prev_close": prev_close,
            "volume": volume_lots,
            "amount": amount if amount > 0 else None,
            "closed": closed,
            "thscode": str(item.get("thscode") or _fund_thscode(symbol)),
            "timestamp": str(raw_ts or ""),
            "source": SOURCE_NAME,
            "source_label": SOURCE_LABEL + " 基金快照",
            "request_id": str(payload.get("request_id") or ""),
        }


def append_snapshot_bar(frame: pd.DataFrame, snapshot: Dict[str, Any],
                        adjust: str = "none",
                        end: Optional[str] = None) -> tuple[pd.DataFrame, str]:
    """Append one completed official snapshot bar only when it really joins.

    This is a real bar, not a synthetic row.  For qfq the previous close must
    equal the frame's last close (within 1e-4); that proves there was no
    corporate-action gap between the last source bar and the snapshot date.
    """
    if frame is None or len(frame) == 0 or not snapshot:
        return frame, ""
    if not snapshot.get("closed"):
        return frame, ""
    if snapshot.get("date") is None:
        return frame, ""
    last_ts = pd.Timestamp(frame["date"].iloc[-1]).normalize()
    snap_ts = pd.Timestamp(snapshot["date"]).normalize()
    if snap_ts <= last_ts:
        return frame, ""
    if end is not None and snap_ts > pd.Timestamp(end).normalize():
        return frame, ""
    if (snap_ts - last_ts).days > 7:
        return frame, ""
    prev_close = snapshot.get("prev_close")
    if prev_close is None:
        return frame, ""
    last_close = float(frame["close"].iloc[-1])
    tolerance = max(1e-6, abs(last_close) * 1e-4)
    if abs(float(prev_close) - last_close) > tolerance:
        return frame, ""
    row = {
        "date": snap_ts,
        "open": float(snapshot["open"]),
        "high": float(snapshot["high"]),
        "low": float(snapshot["low"]),
        "close": float(snapshot["close"]),
        "volume": float(snapshot.get("volume") or 0.0),
        "amount": float(snapshot["amount"]) if snapshot.get("amount") else float("nan"),
    }
    if min(row["open"], row["high"], row["low"], row["close"]) <= 0:
        return frame, ""
    merged = pd.concat([frame.copy(), pd.DataFrame([row])], ignore_index=True)
    merged = (merged.sort_values("date").drop_duplicates("date", keep="last")
              .reset_index(drop=True))
    note = ("官方基金快照补齐 %s 一根%s（前收 %.6f 与本地末根一致，无除权缺口）"
            % (snapshot["date"], "前复权" if str(adjust).lower() == "qfq" else "未复权",
               float(prev_close)))
    return merged, note


def test_connection(api_key: Optional[str] = None, symbol: str = "600519",
                    timeout: float = 8.0, record: bool = True) -> Dict[str, Any]:
    """Verify the key against the real historical endpoint and return a summary.

    The key is only used in the request header.  The returned payload contains
    no credential; the UI can safely display it.  This function never raises for
    an expected connection/auth failure.
    """
    started = time.perf_counter()
    key = str(api_key or local_secrets.get_hithink_api_key()).strip()
    result: Dict[str, Any] = {
        "ok": False, "source": SOURCE_NAME, "label": SOURCE_LABEL,
        "symbol": str(symbol), "elapsed_ms": 0, "error": "",
    }
    if not key:
        result["error"] = "未配置官方 API Key"
        return result
    today = datetime.now().astimezone().date()
    end = today.isoformat()
    start = (pd.Timestamp(today) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    fetcher = HithinkFetcher(api_key=key)
    # An ETF has no raw (none) view on the official fund endpoint; verify the
    # key against its only supported adjustment instead of reporting a false
    # failure.
    probe_adjust = "qfq" if is_fund_symbol(symbol) else "none"
    try:
        frame = fetcher.fetch_daily(symbol, start, end, adjust=probe_adjust, timeout=timeout)
        last = frame.iloc[-1]
        result.update({
            "ok": True,
            "rows": int(len(frame)),
            "first": pd.Timestamp(frame["date"].min()).strftime("%Y-%m-%d"),
            "last": pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d"),
            "last_close": float(last["close"]),
            "request_id": fetcher.last_request_id,
        })
    except Exception as exc:  # noqa: BLE001 - the UI shows the failure
        result["error"] = str(exc)
    result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    if record:
        record_attempt(
            kind="daily", source=SOURCE_NAME, label=SOURCE_LABEL,
            ok=bool(result["ok"]), elapsed_ms=int(result["elapsed_ms"]),
            symbol=str(symbol), error=str(result.get("error") or ""),
        )
    return result


__all__ = [
    "BASE_URL", "HISTORICAL_URL", "FUND_HISTORICAL_URL", "SOURCE_NAME",
    "SOURCE_LABEL", "HithinkFetcher", "to_thscode", "is_fund_symbol",
    "test_connection",
]
