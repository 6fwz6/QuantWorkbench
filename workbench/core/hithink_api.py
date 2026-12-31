# -*- coding: utf-8 -*-
"""V5.2 read-only client for the official Tonghuashun (Fuyao) special-data API.

Scope
-----
Only the *special* A-share endpoints that the radar / market / portfolio /
AI-prompt layers need are wrapped here; the daily-bar adapter
(workbench.core.fetchers.hithink_fetcher) stays the owner of historical
prices.  Every function returns plain dict / list payloads that are
JSON-serialisable, so nothing here depends on pandas or on the host locale.

Contract (verified against tmp/hithink_llms_full.txt)
-----------------------------------------------------
* Base URL https://fuyao.aicubes.cn, required header X-api-key.
* Envelope {code, message, request_id, data}; code == 0 is success and every
  other value is a business error carried by HithinkAPIError.
* Business errors normally arrive with HTTP 200; HTTP 429 also means "rate
  limited", whether or not the body holds a standard envelope, and business
  code=4001 means the same thing.
* code=3002 ("数据未就绪") is not fatal for the helpers below: the membership
  and anomaly queries turn it into empty results.

Endpoint notes / documented uncertainty
---------------------------------------
* limit-up-pool and limit-break-pool are documented with date_ms (millisecond
  Unix stamp at Asia/Shanghai midnight), not date.  This module converts a
  YYYY-MM-DD argument into date_ms and sends only that key.
* concept_snapshot uses GET /api/a-share-index/prices/snapshot (the documented
  index snapshot).  That response carries no board name, so names are joined
  from concept_catalog(); a catalog failure leaves the name None instead of
  failing the snapshot.
* There is no documented "recent dragon tiger for these stocks" endpoint.
  recent_dragon_tiger_for walks back from today over at most three weekday
  candidates and aggregates the per-day board_type=all boards.
* stock_news reads data.items (the news domain nests items, not item) and
  derives publish_time from publish_time_ms.
* income-statements / balance-sheets / cash-flow-statements share one contract:
  either `limit` recent periods (1..20) or a `start`/`end` millisecond window,
  never both.  Rows are surfaced untouched so callers see every documented
  field, including ones added upstream after this module was written.
* The financial-indicator table lists operating_income_yoy_growth_ratio /
  net_profit_yoy_growth_ratio, but the live service answers with the
  calculate_* ids.  Both spellings are accepted, calculate_* first.
* trading-days and ths-stock-list are small read-only GETs; their answers are
  cached with the same TTL discipline as the census helpers.

Security
--------
The key is read with workbench.core.local_secrets.get_hithink_api_key and only
ever written into the request header.  It must never reach a log, an exception,
a cache entry or a return value; error text is scrubbed defensively because a
gateway may echo the header back.

Timestamps
----------
Asia/Shanghai has been a fixed +08:00 offset since 1991, so this module uses
timezone(timedelta(hours=8)) instead of zoneinfo (the Windows stdlib build
ships no tz database) and never converts to host-local time.
"""
from __future__ import annotations

import copy
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date as _date
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import local_secrets

BASE_URL = "https://fuyao.aicubes.cn"
SOURCE_NAME = "hithink"
USER_AGENT = "QuantWorkbench/5.0 (+local research; read-only)"

DEFAULT_TIMEOUT = 10.0
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 0.6

CODE_OK = 0
CODE_NOT_READY = 3002
CODE_RATE_LIMIT = 4001
#: Business codes worth a bounded retry: rate limiting plus transient upstream
#: failures.  Everything else is deterministic and raised on the first reply.
_RETRYABLE_BUSINESS_CODES = frozenset({CODE_RATE_LIMIT, 5001, 5002, 5003})

#: Documented per-request token limits (counted before de-duplication upstream).
BATCH_STOCKS = 100
BATCH_ANOMALY = 50
#: Our own conservative chunk for the index snapshot (no documented limit).
BATCH_SNAPSHOT = 100
MAX_DRAGON_TIGER_DAYS = 3

CONCEPT_CACHE_TTL = 3600.0
MEMBERSHIP_CACHE_TTL = 1800.0
MEMBERSHIP_NOT_READY_TTL = 300.0
DRAGON_TIGER_CACHE_TTL = 600.0

#: Endpoint paths (also patchable through the module in tests).
CONCEPT_CATALOG_PATH = "/api/a-share-index/catalog/ths-index-list"
CONCEPT_BY_STOCK_PATH = "/api/a-share-index/constituents/ths-index-list-by-stock"
CONCEPT_SNAPSHOT_PATH = "/api/a-share-index/prices/snapshot"
HOT_STOCK_PATH = "/api/a-share/special-data/hot-stock-list"
SKYROCKET_PATH = "/api/a-share/special-data/skyrocket-list"
LIMIT_UP_STATISTICS_PATH = "/api/a-share/special-data/limit-up-statistics"
LIMIT_UP_POOL_PATH = "/api/a-share/special-data/limit-up-pool"
LIMIT_BREAK_POOL_PATH = "/api/a-share/special-data/limit-break-pool"
DRAGON_TIGER_PATH = "/api/a-share/special-data/dragon-tiger-list"
ANOMALY_PATH = "/api/a-share/special-data/anomaly-analysis-stock"
FINANCIAL_PATH = "/api/a-share/financials/indicators"
VALUATION_SNAPSHOT_PATH = "/api/a-share/valuations/snapshot"
NEWS_PATH = "/api/news/stock/timeline-list"
INCOME_STATEMENTS_PATH = "/api/a-share/financials/income-statements"
BALANCE_SHEETS_PATH = "/api/a-share/financials/balance-sheets"
CASH_FLOW_STATEMENTS_PATH = "/api/a-share/financials/cash-flow-statements"
TRADING_DAYS_PATH = "/api/a-share/calendar/trading-days"
CONCEPT_CONSTITUENTS_PATH = "/api/a-share-index/constituents/ths-stock-list"
#: Whole-market ticker/name catalogue (limit 5000, offset paginated).
TICKERS_PATH = "/api/meta/tickers/list"
#: CFFEX index-futures contracts, daily basis and member positions.
FUTURES_MAIN_LIST_PATH = "/api/futures/contracts/main-list"
FUTURES_PRICES_DAILY_PATH = "/api/futures/prices/daily"
FUTURES_WAREHOUSE_PATH = "/api/futures/warehouse-receipts/historical"
FUTURES_BASIS_HISTORY_PATH = "/api/futures/basis/historical"
FUTURES_POSITIONS_VARIETY_PATH = "/api/futures/positions/variety-daily"
FUTURES_POSITIONS_COMPANY_PATH = "/api/futures/positions/company-variety-daily"

#: Statement rows describe already-reported periods (historical facts).
STATEMENT_CACHE_TTL = 3600.0
#: The trading calendar for [start, end] is fixed once the exchange publishes
#: the year, so one hour avoids repeating identical narrow-range queries.
TRADING_DAYS_CACHE_TTL = 3600.0
#: Constituents only change on an index rebalance, announced in advance.
CONSTITUENTS_CACHE_TTL = 1800.0
#: The ticker catalogue changes on listings/delistings/renames only.
TICKERS_CACHE_TTL = 3600.0

CONCEPT_TAG = "cn_concept"
INDUSTRY_TAG = "industry"

#: Fixed +08:00 (China has had no DST since 1991); see the module docstring.
_CST = timezone(timedelta(hours=8))

#: Metric name -> index_id in /api/a-share/financials/indicators.  The growth
#: ids are the calculate_* spelling the live service actually returns.
_METRIC_INDEX_IDS = {
    "roe": "index_weighted_avg_roe",
    "roe_deducted": "index_deduct_weighted_avg_roe",
    "gross_margin": "sale_gross_margin",
    "assets_debt_ratio": "assets_debt_ratio",
    "revenue_yoy": "calculate_operating_income_yoy_growth_ratio",
    "net_profit_yoy": "calculate_parent_holder_net_profit_yoy_growth_ratio",
}

#: Documented-but-stale index_ids some deployments still answer with.  Tried
#: only when the primary id is absent, so both answer shapes resolve to the
#: same metric name instead of silently turning the metric into None.
_METRIC_INDEX_FALLBACKS = {
    "revenue_yoy": ("operating_income_yoy_growth_ratio",),
    "net_profit_yoy": ("net_profit_yoy_growth_ratio",),
}

_CACHE: Dict[str, Tuple[float, Any]] = {}

_six_digit = re.compile(r"[0-9]{6}")
_report_pattern = re.compile(r"[0-9]{4}-[1-4]")
_compact_day = re.compile(r"[0-9]{8}")
_header_key = re.compile(r"(?i)(x-api-key\s*[:=]\s*)\S+")

#: Indirection so tests can replace the backoff without sleeping.
_sleep = time.sleep


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class HithinkAPIError(RuntimeError):
    """One official-API call failed.

    code is the business code from the envelope; an HTTP 429 that never produced
    an envelope is normalised to 4001 so callers only need one rate-limit test.
    endpoint is the path (never the full URL, never the key) and request_id is
    the server-provided trace id when present.
    """

    is_rate_limit = False

    def __init__(self, message: Any, code: Optional[int] = None, endpoint: str = "",
                 request_id: str = "", status: Optional[int] = None,
                 retryable: bool = False):
        self.code = _as_int(code)
        self.message = str(message or "official API error")
        self.endpoint = str(endpoint or "")
        self.request_id = str(request_id or "")
        self.status = _as_int(status)
        self.retryable = bool(retryable)
        super().__init__(self.render())

    def render(self) -> str:
        parts = ["[%s]" % SOURCE_NAME]
        if self.endpoint:
            parts.append("endpoint=%s" % self.endpoint)
        if self.status is not None:
            parts.append("http=%s" % self.status)
        if self.code is not None:
            parts.append("code=%s" % self.code)
        parts.append("message=%s" % " ".join(str(self.message).split()))
        if self.request_id:
            parts.append("request_id=%s" % self.request_id)
        return " ".join(parts)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "endpoint": self.endpoint,
            "request_id": self.request_id,
            "status": self.status,
            "is_rate_limit": bool(self.is_rate_limit),
        }


class HithinkAuthError(HithinkAPIError):
    """The API key is missing or rejected; retrying cannot help."""


class HithinkRateLimitError(HithinkAPIError):
    """HTTP 429 or business code=4001; the caller should slow down."""

    is_rate_limit = True


# --------------------------------------------------------------------------- #
# Value helpers (tolerant on purpose: a missing field is None, never a guess)
# --------------------------------------------------------------------------- #
def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"--", "-", "null", "none", "nan", "n/a"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _as_int(value: Any) -> Optional[int]:
    number = _as_float(value)
    return None if number is None else int(number)


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _first_float(data: Mapping[str, Any], *names: str) -> Optional[float]:
    for name in names:
        number = _as_float(data.get(name))
        if number is not None:
            return number
    return None


def _first_int(data: Mapping[str, Any], *names: str) -> Optional[int]:
    for name in names:
        number = _as_int(data.get(name))
        if number is not None:
            return number
    return None


# --------------------------------------------------------------------------- #
# Code helpers
# --------------------------------------------------------------------------- #
def _code6(value: Any) -> Optional[str]:
    """Return the bare six-digit code from 600519 / 600519.SH / SH600519."""
    text = str(value or "").strip().upper()
    if not text:
        return None
    for suffix in (".SH", ".SZ", ".BJ", ".TI"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    if len(text) == 8 and text[:2] in {"SH", "SZ", "BJ", "TI"}:
        text = text[2:]
    return text if _six_digit.fullmatch(text) else None


def _exchange_suffix(code6: str) -> str:
    """Exchange suffix for a six-digit code (Beijing boards first: 43/83/87/88/92)."""
    if code6.startswith(("43", "83", "87", "88", "92")):
        return ".BJ"
    if code6[0] in {"5", "6", "9"} or code6.startswith(("11", "13", "18")):
        return ".SH"
    return ".SZ"


def to_thscode(value: Any) -> str:
    """Return the exchange-qualified code the official API expects.

    Accepts 600519, 600519.SH, sh600519 or SZ000001; raises ValueError for
    anything that is not a six-digit A-share code.
    """
    code = _code6(value)
    if code is None:
        raise ValueError("invalid six-digit A-share code: %r" % (value,))
    return code + _exchange_suffix(code)


def _to_index_code(value: Any) -> str:
    """Normalise a THS board/index code: 886042 -> 886042.TI."""
    text = str(value or "").strip().upper()
    if not text:
        raise ValueError("empty index code")
    for suffix in (".TI", ".SH", ".SZ", ".BJ"):
        if text.endswith(suffix):
            body = _code6(text)
            if body is None:
                raise ValueError("invalid index code: %r" % (value,))
            return body + suffix
    body = _code6(text)
    if body is None:
        raise ValueError("invalid index code: %r" % (value,))
    return body + (".TI" if body.startswith("88") else _exchange_suffix(body))


def _as_sequence(values: Any) -> List[Any]:
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    if isinstance(values, (set, frozenset)):
        return sorted(values, key=lambda item: str(item))
    try:
        return list(values)
    except TypeError:
        return [values]


def _chunks(values: Sequence[Any], size: int) -> List[List[Any]]:
    step = max(1, int(size))
    return [list(values[index:index + step]) for index in range(0, len(values), step)]


def _resolve_stock_map(codes: Any) -> Dict[str, str]:
    """Ordered {six-digit: thscode}; unusable inputs are skipped, not fatal."""
    resolved: Dict[str, str] = {}
    for raw in _as_sequence(codes):
        try:
            thscode = to_thscode(raw)
        except ValueError:
            continue
        resolved.setdefault(thscode.split(".")[0], thscode)
    return resolved


def _date_str(value: Any) -> Optional[str]:
    """Normalise date / datetime / YYYY-MM-DD / YYYYMMDD; None stays None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, _date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    if _compact_day.fullmatch(text):
        text = "%s-%s-%s" % (text[:4], text[4:6], text[6:])
    try:
        return datetime.strptime(text, "%Y-%m-%d").date().isoformat()
    except ValueError:
        raise ValueError("date must be YYYY-MM-DD, got %r" % (value,))


def _day_ms(day: str) -> int:
    """Millisecond Unix stamp of Asia/Shanghai midnight for YYYY-MM-DD."""
    stamp = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=_CST)
    return int(stamp.timestamp() * 1000)


def _ms_to_text(value: Any) -> Optional[str]:
    """Millisecond Unix stamp -> YYYY-MM-DD HH:MM:SS in Asia/Shanghai."""
    millis = _as_int(value)
    if millis is None:
        return None
    try:
        return datetime.fromtimestamp(millis / 1000.0, _CST).strftime("%Y-%m-%d %H:%M:%S")
    except (OverflowError, OSError, ValueError):
        return None


def _today() -> _date:
    return datetime.now(_CST).date()


def _report_period(value: Any) -> str:
    text = str(value or "").strip()
    if not _report_pattern.fullmatch(text):
        raise ValueError("report must look like 2025-4 (YYYY-N, N in 1..4), got %r" % (value,))
    return text


def _list_limit(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("limit must be an integer, got %r" % (value,))
    if not 1 <= number <= 100:
        raise ValueError("limit must be between 1 and 100, got %r" % (value,))
    return number


def _pool_size(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("size must be an integer, got %r" % (value,))
    if number < 1:
        raise ValueError("size must be at least 1, got %r" % (value,))
    return min(number, 200)


def _period(value: Any) -> str:
    text = str(value or "day").strip().lower()
    if text not in {"day", "hour"}:
        raise ValueError("period must be 'day' or 'hour', got %r" % (value,))
    return text


def _board_type(value: Any) -> str:
    text = str(value or "all").strip().lower()
    if text not in {"all", "org", "hot_money"}:
        raise ValueError("board_type must be all/org/hot_money, got %r" % (value,))
    return text


# --------------------------------------------------------------------------- #
# Payload helpers
# --------------------------------------------------------------------------- #
def _data(payload: Mapping[str, Any]) -> Dict[str, Any]:
    data = payload.get("data") if isinstance(payload, Mapping) else None
    return data if isinstance(data, dict) else {}


def _rows(payload: Mapping[str, Any], key: str = "item") -> List[Dict[str, Any]]:
    """Return the row list of an envelope; tolerates item / items nesting."""
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for candidate in (key, "item", "items"):
            raw = data.get(candidate)
            if isinstance(raw, list):
                return [row for row in raw if isinstance(row, dict)]
    return []


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
def _redact(text: Any, key: Optional[str]) -> str:
    """Remove the API key (and any echoed header) from text bound for an error."""
    out = str(text or "")
    if key:
        out = out.replace(str(key), "***")
    return _header_key.sub(r"\1***", out)


def _safe_body(raw: Any, key: Optional[str]) -> str:
    if raw is None:
        return ""
    try:
        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception:  # noqa: BLE001 - a broken body must not mask the real error
        return ""
    return _redact(" ".join(text.split())[:300], key)


def _error_body(exc: Any, key: Optional[str]) -> str:
    try:
        return _safe_body(exc.read(), key)
    except Exception:  # noqa: BLE001 - HTTPError without a readable fp
        return ""


def _resolve_key(api_key: Optional[str]) -> str:
    if api_key is not None:
        key = str(api_key).strip()
    else:
        try:
            key = str(local_secrets.get_hithink_api_key() or "").strip()
        except Exception:  # noqa: BLE001 - a corrupt secrets file means "no key"
            key = ""
    if not key:
        raise HithinkAuthError(
            "Hithink API key is not configured; save it in the workbench settings dialog."
        )
    return key


def _query_string(params: Optional[Mapping[str, Any]]) -> str:
    if not params:
        return ""
    pairs: List[Tuple[str, str]] = []
    for name, value in params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (list, tuple)):
            text = ",".join(str(item) for item in value)
        else:
            text = str(value)
        text = text.strip()
        if not text:
            continue
        pairs.append((str(name), text))
    # safe="," keeps CSV query values readable (the API accepts either form).
    return urllib.parse.urlencode(pairs, safe=",")


def _fetch_once(url: str, key: str, endpoint: str, timeout: float) -> Dict[str, Any]:
    """One GET plus envelope validation; raises HithinkAPIError."""
    headers = {
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
        "X-api-key": key,
    }
    request = urllib.request.Request(url, headers=headers, method="GET")
    status = 200
    try:
        with urllib.request.urlopen(request, timeout=max(0.5, float(timeout))) as response:
            status = int(getattr(response, "status", 200) or 200)
            raw = response.read()
    except urllib.error.HTTPError as exc:
        body = _error_body(exc, key)
        detail = (": " + body) if body else ""
        code = int(getattr(exc, "code", 0) or 0)
        if code == 429:
            raise HithinkRateLimitError(
                "HTTP 429 from the official API" + detail,
                code=CODE_RATE_LIMIT, endpoint=endpoint, status=429, retryable=True,
            ) from None
        raise HithinkAPIError(
            "HTTP %s from the official API%s" % (code, detail),
            endpoint=endpoint, status=code, retryable=500 <= code < 600,
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HithinkAPIError(
            "%s: %s" % (type(exc).__name__, _redact(str(exc), key)[:300]),
            endpoint=endpoint, retryable=True,
        ) from None
    except Exception as exc:  # noqa: BLE001 - unknown transport failure, no retry
        raise HithinkAPIError(
            "unexpected transport failure %s: %s"
            % (type(exc).__name__, _redact(str(exc), key)[:200]),
            endpoint=endpoint, retryable=False,
        ) from None

    if status != 200:
        raise HithinkAPIError(
            "HTTP %s from the official API" % status,
            endpoint=endpoint, status=status, retryable=500 <= status < 600,
        )

    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        snippet = _redact(" ".join(text.split())[:200], key)
        raise HithinkAPIError(
            "invalid JSON envelope from the official API%s" % ((": " + snippet) if snippet else ""),
            endpoint=endpoint, status=status, retryable=False,
        ) from None
    if not isinstance(payload, dict):
        raise HithinkAPIError(
            "unexpected payload type %s" % type(payload).__name__,
            endpoint=endpoint, status=status,
        )

    code = _as_int(payload.get("code"))
    if code is None:
        raise HithinkAPIError(
            "envelope without an integer business code", endpoint=endpoint, status=status,
        )
    if code != CODE_OK:
        message = _redact(_clean_str(payload.get("message")) or "official API business error", key)
        request_id = _clean_str(payload.get("request_id")) or ""
        if code == CODE_RATE_LIMIT:
            raise HithinkRateLimitError(
                message, code=code, endpoint=endpoint, request_id=request_id,
                status=status, retryable=True,
            )
        raise HithinkAPIError(
            message, code=code, endpoint=endpoint, request_id=request_id,
            status=status, retryable=code in _RETRYABLE_BUSINESS_CODES,
        )
    return payload


def _get(path: str, params: Optional[Mapping[str, Any]] = None, *,
         api_key: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT,
         retries: int = MAX_RETRIES) -> Dict[str, Any]:
    """One authenticated GET with envelope validation and bounded retries.

    Module-level on purpose: every public helper goes through this single
    function, so tests patch it (mock.patch.object(module, "_get")) or patch
    urllib.request.urlopen underneath it -- never the network.
    """
    endpoint = "/" + str(path or "").strip().lstrip("/")
    url = BASE_URL + endpoint
    query = _query_string(params)
    if query:
        url += "?" + query
    key = _resolve_key(api_key)
    attempts = max(0, int(retries)) + 1
    last: Optional[HithinkAPIError] = None
    for attempt in range(attempts):
        if attempt:
            _sleep(RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1)))
        try:
            return _fetch_once(url, key, endpoint, timeout)
        except HithinkAPIError as exc:
            last = exc
            if not exc.retryable or attempt >= attempts - 1:
                raise
    if last is not None:  # pragma: no cover - defensive, the loop always raises
        raise last
    raise HithinkAPIError("official API request failed", endpoint=endpoint)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _cache_get(key: str) -> Any:
    entry = _CACHE.get(key)
    if entry is None:
        return None
    expires, value = entry
    if time.monotonic() >= expires:
        _CACHE.pop(key, None)
        return None
    return copy.deepcopy(value)


def _cache_set(key: str, value: Any, ttl: float) -> None:
    _CACHE[key] = (time.monotonic() + max(0.0, float(ttl)), copy.deepcopy(value))


def clear_cache() -> None:
    """Drop every in-memory cache entry (tests, and the settings dialog)."""
    _CACHE.clear()


_TICKERS_KEY = "tickers:%d:%d"


def tickers(limit: int = 5000, offset: int = 0) -> List[Dict[str, Any]]:
    """Raw ticker-catalogue rows (thscode/ticker/name/exchange/asset_type).

    The official endpoint caps limit at 5000 and paginates with offset; rows are
    returned exactly as the service sent them so callers see any extra field too.
    A one-hour cache keeps a full-market refresh to two requests.
    """
    try:
        size = int(limit)
        start = int(offset)
    except (TypeError, ValueError):
        raise ValueError("limit/offset must be integers")
    if not 1 <= size <= 5000:
        raise ValueError("limit must be within 1..5000, got %r" % (limit,))
    if start < 0:
        raise ValueError("offset must be non-negative, got %r" % (offset,))
    cache_key = _TICKERS_KEY % (size, start)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(TICKERS_PATH, {"limit": size, "offset": start})
    rows = [dict(raw) for raw in _rows(payload)]
    _cache_set(cache_key, rows, TICKERS_CACHE_TTL)
    return copy.deepcopy(rows)


_CATALOG_KEY = "catalog:%s" % CONCEPT_TAG


def _membership_key(thscode: str) -> str:
    return "membership:%s:%s" % (CONCEPT_TAG, thscode)


def _dragon_tiger_key(day: Optional[str], board: str) -> str:
    return "dragon-tiger:%s:%s" % (day or "-", board)


# --------------------------------------------------------------------------- #
# 1. Concept catalog
# --------------------------------------------------------------------------- #
def concept_catalog() -> List[Dict[str, Any]]:
    """[{thscode, name}] for every A-share concept board (1h cache)."""
    cached = _cache_get(_CATALOG_KEY)
    if cached is not None:
        return cached
    payload = _get(CONCEPT_CATALOG_PATH, {"tag": CONCEPT_TAG})
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        thscode = _clean_str(raw.get("thscode"))
        if not thscode:
            continue
        rows.append({"thscode": thscode, "name": _clean_str(raw.get("name"))})
    _cache_set(_CATALOG_KEY, rows, CONCEPT_CACHE_TTL)
    return copy.deepcopy(rows)


# --------------------------------------------------------------------------- #
# 2. Concept membership for stocks
# --------------------------------------------------------------------------- #
def _membership_entry(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "thscode": _clean_str(raw.get("thscode")),
        "name": _clean_str(raw.get("name")),
        "type": _clean_str(raw.get("type")),
    }


def concepts_for_stocks(codes: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{six-digit code: [{thscode, name, type}]} for concept boards.

    Accepts bare codes or thscodes, chunks by 100, and reports [] for a batch
    the server answers with code=3002 (relationship not ready).  Successful
    answers are cached per code for 30 minutes.
    """
    resolved = _resolve_stock_map(codes)
    result: Dict[str, List[Dict[str, Any]]] = {code6: [] for code6 in resolved}
    if not resolved:
        return result
    by_thscode = {thscode: code6 for code6, thscode in resolved.items()}

    pending: List[str] = []
    for code6, thscode in resolved.items():
        cached = _cache_get(_membership_key(thscode))
        if cached is None:
            pending.append(thscode)
        else:
            result[code6] = cached

    for chunk in _chunks(pending, BATCH_STOCKS):
        try:
            payload = _get(CONCEPT_BY_STOCK_PATH, {
                "thscode": ",".join(chunk), "type": CONCEPT_TAG,
            })
        except HithinkAPIError as exc:
            if exc.code != CODE_NOT_READY:
                raise
            for thscode in chunk:
                result[by_thscode[thscode]] = []
                _cache_set(_membership_key(thscode), [], MEMBERSHIP_NOT_READY_TTL)
            continue
        found: Dict[str, List[Dict[str, Any]]] = {}
        for raw in _rows(payload):
            thscode = _clean_str(raw.get("thscode"))
            if not thscode:
                continue
            index_list = raw.get("index_list")
            entries = index_list if isinstance(index_list, list) else []
            found[thscode] = [_membership_entry(item)
                              for item in entries if isinstance(item, Mapping)]
        for thscode in chunk:
            rows = found.get(thscode, [])
            result[by_thscode[thscode]] = copy.deepcopy(rows)
            _cache_set(_membership_key(thscode), rows, MEMBERSHIP_CACHE_TTL)
    return result


def _industry_membership_key(thscode: str) -> str:
    return "membership:%s:%s" % (INDUSTRY_TAG, thscode)


def industries_for_stocks(codes: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{six-digit code: [{thscode, name, type}]} for official industry boards.

    The same membership endpoint accepts type=industry; this is the first
    level of the sector classifier.  Failures degrade to an empty list for the
    affected code, so a stock lookup can never break the caller.
    """
    resolved = _resolve_stock_map(codes)
    result: Dict[str, List[Dict[str, Any]]] = {code6: [] for code6 in resolved}
    if not resolved:
        return result
    by_thscode = {thscode: code6 for code6, thscode in resolved.items()}

    pending: List[str] = []
    for code6, thscode in resolved.items():
        cached = _cache_get(_industry_membership_key(thscode))
        if cached is None:
            pending.append(thscode)
        else:
            result[code6] = cached

    for chunk in _chunks(pending, BATCH_STOCKS):
        try:
            payload = _get(CONCEPT_BY_STOCK_PATH, {
                "thscode": ",".join(chunk), "type": INDUSTRY_TAG,
            })
        except HithinkAPIError as exc:
            if exc.code != CODE_NOT_READY:
                raise
            for thscode in chunk:
                result[by_thscode[thscode]] = []
                _cache_set(_industry_membership_key(thscode), [], MEMBERSHIP_NOT_READY_TTL)
            continue
        found: Dict[str, List[Dict[str, Any]]] = {}
        for raw in _rows(payload):
            thscode = _clean_str(raw.get("thscode"))
            if not thscode:
                continue
            index_list = raw.get("index_list")
            entries = index_list if isinstance(index_list, list) else []
            found[thscode] = [_membership_entry(item)
                              for item in entries if isinstance(item, Mapping)]
        for thscode in chunk:
            rows = found.get(thscode, [])
            result[by_thscode[thscode]] = copy.deepcopy(rows)
            _cache_set(_industry_membership_key(thscode), rows, MEMBERSHIP_CACHE_TTL)
    return result


# --------------------------------------------------------------------------- #
# 3./4. Heat boards
# --------------------------------------------------------------------------- #
def _heat_row(raw: Mapping[str, Any]) -> Dict[str, Any]:
    thscode = _clean_str(raw.get("thscode"))
    heat = raw.get("heat")
    if isinstance(heat, (int, float)) and not isinstance(heat, bool):
        heat_text = str(heat)
    else:
        heat_text = _clean_str(heat)
    trend = _clean_str(raw.get("rank_trend"))
    trend = trend.lower() if trend else None
    if trend is not None and trend not in {"up", "down", "flat", "unknown"}:
        trend = "unknown"
    return {
        "thscode": thscode,
        "ticker": _clean_str(raw.get("ticker")) or _code6(thscode),
        "name": _clean_str(raw.get("name")),
        "rank": _as_int(raw.get("rank")),
        "heat": heat_text,
        "heat_value": _as_float(heat),
        "rank_change": _as_int(raw.get("rank_change")),
        "rank_trend": trend,
    }


def _heat_list(path: str, period: Any, limit: Any) -> List[Dict[str, Any]]:
    payload = _get(path, {"period": _period(period), "limit": _list_limit(limit)})
    return [_heat_row(raw) for raw in _rows(payload)]


def hot_stock_list(period: str = "day", limit: int = 10) -> List[Dict[str, Any]]:
    """A-share heat board (period day/hour, limit 1..100)."""
    return _heat_list(HOT_STOCK_PATH, period, limit)


def skyrocket_list(period: str = "day", limit: int = 10) -> List[Dict[str, Any]]:
    """A-share heat-rank skyrocket board, same row shape as hot_stock_list."""
    return _heat_list(SKYROCKET_PATH, period, limit)


# --------------------------------------------------------------------------- #
# 5. Limit-up market statistics
# --------------------------------------------------------------------------- #
def limit_up_statistics(date: Any = None) -> Dict[str, Any]:
    """Seal rate, limit-up / broken / touched counts and the ladder counts.

    raw keeps the server object untouched; the named keys are our stable
    projection over the documented field names (alternative spellings are
    accepted when upstream renames a field).
    """
    day = _date_str(date)
    params: Dict[str, Any] = {}
    if day:
        params["date"] = day
    data = _data(_get(LIMIT_UP_STATISTICS_PATH, params))

    boards: List[Dict[str, Any]] = []
    board_counts: Dict[str, Optional[int]] = {}
    promotion_rates: Dict[str, Optional[float]] = {}
    page_boards = data.get("page_boards")
    for raw in page_boards if isinstance(page_boards, list) else []:
        if not isinstance(raw, Mapping):
            continue
        level = _clean_str(raw.get("board_level"))
        entry = {
            "board_level": level,
            "stock_count": _as_int(raw.get("stock_count")),
            "promotion_rate": _as_float(raw.get("promotion_rate")),
        }
        boards.append(entry)
        if level:
            board_counts[level] = entry["stock_count"]
            promotion_rates[level] = entry["promotion_rate"]

    exact: Dict[int, Optional[int]] = {}
    exact_boards = data.get("exact_boards")
    for raw in exact_boards if isinstance(exact_boards, list) else []:
        if not isinstance(raw, Mapping):
            continue
        board_num = _as_int(raw.get("board_num"))
        if board_num:
            exact[board_num] = _as_int(raw.get("stock_count"))

    return {
        "trade_date": _clean_str(data.get("trade_date")) or day,
        "seal_rate": _first_float(data, "seal_rate", "sealRate", "seal_rate_pct"),
        "limit_up_count": _first_int(
            data, "limit_up_stock_count", "limit_up_count", "limitUpStockCount", "limitUpCount"),
        "break_count": _first_int(
            data, "open_stock_count", "break_count", "open_count", "openStockCount"),
        "touch_count": _first_int(
            data, "touched_limit_up_stock_count", "touch_count", "touched_count",
            "touchedLimitUpStockCount"),
        "boards": boards,
        "board_counts": board_counts,
        "promotion_rates": promotion_rates,
        "exact_board_counts": exact,
        "max_board": max(exact) if exact else None,
        "raw": copy.deepcopy(data),
    }


# --------------------------------------------------------------------------- #
# 6./7. Limit-up and broken-board pools
# --------------------------------------------------------------------------- #
def _pool_params(date: Any, size: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = {"page": 1, "size": _pool_size(size)}
    day = _date_str(date)
    if day:
        # Documented contract is date_ms (Asia/Shanghai midnight), not date.
        params["date_ms"] = _day_ms(day)
    return params


def limit_up_pool(date: Any = None, size: int = 200) -> List[Dict[str, Any]]:
    """Limit-up / continuation board rows for one trading day."""
    rows = _rows(_get(LIMIT_UP_POOL_PATH, _pool_params(date, size)))
    return [{
        "thscode": _clean_str(raw.get("thscode")),
        "ticker": _clean_str(raw.get("ticker")) or _code6(raw.get("thscode")),
        "name": _clean_str(raw.get("name")),
        "is_st": _as_bool(raw.get("is_st")),
        "is_new": _as_bool(raw.get("is_new")),
        "last_price": _as_float(raw.get("last_price")),
        "price_change_ratio_pct": _as_float(raw.get("price_change_ratio_pct")),
        "limit_up_time": _clean_str(raw.get("limit_up_time")),
        "open_times": _as_int(raw.get("open_times")),
        "limit_up_reason": _clean_str(raw.get("limit_up_reason")),
        "continue_day_text": _clean_str(raw.get("continue_day_text")),
        "continue_day_cnt": _as_int(raw.get("continue_day_cnt")),
        "seal_money": _as_float(raw.get("seal_money")),
        "max_seal_money": _as_float(raw.get("max_seal_money")),
    } for raw in rows]


def limit_break_pool(date: Any = None, size: int = 200) -> List[Dict[str, Any]]:
    """Broken-board (limit-up opened) rows for one trading day."""
    rows = _rows(_get(LIMIT_BREAK_POOL_PATH, _pool_params(date, size)))
    return [{
        "thscode": _clean_str(raw.get("thscode")),
        "ticker": _clean_str(raw.get("ticker")) or _code6(raw.get("thscode")),
        "name": _clean_str(raw.get("name")),
        "last_price": _as_float(raw.get("last_price")),
        "price_change_ratio_pct": _as_float(raw.get("price_change_ratio_pct")),
        "open_times": _as_int(raw.get("open_times")),
        "first_seal_time": _clean_str(raw.get("first_seal_time")),
        "last_seal_time": _clean_str(raw.get("last_seal_time")),
        "turnover_ratio_pct": _as_float(raw.get("turnover_ratio_pct")),
        "turnover": _as_float(raw.get("turnover")),
    } for raw in rows]


# --------------------------------------------------------------------------- #
# 8./9. Dragon tiger board
# --------------------------------------------------------------------------- #
_DT_FLOAT_FIELDS = (
    "change", "net_value", "net_rate", "buy_value", "sell_value", "amount",
    "org_net_value", "org_net_rate", "hot_money_net_value", "hot_money_net_rate",
    "hot_money_item_net_value", "hot_money_item_net_rate",
)
_DT_INT_FIELDS = ("hot_rank", "range_days", "org_buy_num", "org_sell_num")
_DT_TEXT_FIELDS = ("limit_reason",)


def _dt_concept_list(value: Any) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    entries: List[Dict[str, Any]] = []
    for item in value:
        if isinstance(item, Mapping):
            entry = dict(item)
            entry["name"] = _clean_str(item.get("name"))
            entries.append(entry)
        else:
            entries.append({"name": _clean_str(item)})
    return entries


def _dt_stock(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalise one dragon-tiger stock row; unknown upstream keys pass through."""
    row: Dict[str, Any] = dict(raw)
    row["thscode"] = _clean_str(raw.get("thscode"))
    row["ticker"] = _clean_str(raw.get("ticker")) or _code6(row["thscode"])
    row["name"] = _clean_str(raw.get("name"))
    row["concept_list"] = _dt_concept_list(raw.get("concept_list"))
    for field in _DT_FLOAT_FIELDS:
        row[field] = _as_float(raw.get(field))
    for field in _DT_INT_FIELDS:
        row[field] = _as_int(raw.get(field))
    for field in _DT_TEXT_FIELDS:
        row[field] = _clean_str(raw.get(field))
    return row


def _dt_hot_money(raw: Mapping[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = dict(raw)
    row["name"] = _clean_str(raw.get("name"))
    row["buying"] = _as_float(raw.get("buying"))
    rows = raw.get("rows")
    row["rows"] = [_dt_stock(item) for item in rows if isinstance(item, Mapping)] \
        if isinstance(rows, list) else []
    return row


def dragon_tiger_list(date: Any = None, board_type: str = "all") -> Dict[str, Any]:
    """One trading day of the dragon-tiger board (10min cache).

    board_type=all carries stock rows, hot_money carries the aggregated
    hot-money rows; the documented raw fields are preserved on every row.
    """
    board = _board_type(board_type)
    day = _date_str(date)
    cache_key = _dragon_tiger_key(day, board)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    params: Dict[str, Any] = {"board_type": board}
    if day:
        params["date"] = day
    data = _data(_get(DRAGON_TIGER_PATH, params))
    stock_items = data.get("stock_items")
    hot_items = data.get("hot_money_items")
    result = {
        "trade_date": _clean_str(data.get("trade_date")) or day,
        "board_type": _clean_str(data.get("board_type")) or board,
        "timestamp": _as_int(data.get("timestamp")),
        "count": _as_int(data.get("count")),
        "stock_count": _as_int(data.get("stock_count")),
        "stock_items": [_dt_stock(raw) for raw in stock_items if isinstance(raw, Mapping)]
        if isinstance(stock_items, list) else [],
        "hot_money_items": [_dt_hot_money(raw) for raw in hot_items if isinstance(raw, Mapping)]
        if isinstance(hot_items, list) else [],
    }
    _cache_set(cache_key, result, DRAGON_TIGER_CACHE_TTL)
    return copy.deepcopy(result)


def _trading_day_candidates(days: Any, as_of: Any = None) -> List[str]:
    """At most days (<=3) recent weekday dates, newest first; weekends skipped."""
    try:
        wanted = int(days)
    except (TypeError, ValueError):
        wanted = MAX_DRAGON_TIGER_DAYS
    limit = min(max(1, wanted), MAX_DRAGON_TIGER_DAYS)
    days_out: List[str] = []
    anchor = _date_str(as_of) if as_of is not None else None
    cursor = _date.fromisoformat(anchor) if anchor else _today()
    guard = 0
    while len(days_out) < limit and guard < 12:
        guard += 1
        if cursor.weekday() < 5:
            days_out.append(cursor.isoformat())
        cursor -= timedelta(days=1)
    return days_out


def recent_dragon_tiger_for(
    codes: Iterable[Any], days: int = 3, as_of: Any = None
) -> Dict[str, Dict[str, Any]]:
    """{six-digit code: {org_net_value, hot_money_net_value, net_value, last_date, on_board}}.

    Fetches at most three weekday boards (board_type=all), newest first.  Money
    values are summed across the window; last_date is the most recent day the
    stock appeared.  A code that never appeared keeps None values and
    on_board=False; non-trading days and failing calls are skipped.
    """
    resolved = _resolve_stock_map(codes)
    if not resolved:
        return {}
    result: Dict[str, Dict[str, Any]] = {
        code6: {
            "org_net_value": None,
            "hot_money_net_value": None,
            "net_value": None,
            "last_date": None,
            "on_board": False,
        }
        for code6 in resolved
    }
    for day in _trading_day_candidates(days, as_of=as_of):
        try:
            board = dragon_tiger_list(date=day, board_type="all")
        except HithinkAPIError:
            continue  # non-trading day, out-of-range date, or transient failure
        trade_date = board.get("trade_date") or day
        for row in board.get("stock_items") or []:
            code6 = row.get("ticker") or _code6(row.get("thscode"))
            if code6 not in result:
                continue
            entry = result[code6]
            entry["on_board"] = True
            if entry["last_date"] is None:  # newest first, so the first hit wins
                entry["last_date"] = trade_date
            for field in ("org_net_value", "hot_money_net_value", "net_value"):
                value = _as_float(row.get(field))
                if value is None:
                    continue
                entry[field] = value if entry[field] is None else entry[field] + value
    return result


# --------------------------------------------------------------------------- #
# 10. Anomaly (异动) analysis
# --------------------------------------------------------------------------- #
def anomaly_analysis(codes: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """{six-digit code: {tag_name, analysis_content, keyword_list}} for today.

    Batches of at most 50 codes; code=3002 or an empty answer for a batch
    contributes nothing (an empty dict for that batch, never a crash).
    """
    resolved = _resolve_stock_map(codes)
    result: Dict[str, Dict[str, Any]] = {}
    if not resolved:
        return result
    by_thscode = {thscode: code6 for code6, thscode in resolved.items()}
    for chunk in _chunks(list(resolved.values()), BATCH_ANOMALY):
        try:
            payload = _get(ANOMALY_PATH, {"thscodes": ",".join(chunk)})
        except HithinkAPIError as exc:
            if exc.code != CODE_NOT_READY:
                raise
            continue
        for raw in _rows(payload):
            thscode = _clean_str(raw.get("thscode"))
            code6 = by_thscode.get(thscode) if thscode else None
            if code6 is None or code6 in result:
                continue
            keywords = raw.get("keyword_list")
            result[code6] = {
                "tag_name": _clean_str(raw.get("tag_name")),
                "analysis_content": _clean_str(raw.get("analysis_content")),
                "keyword_list": [str(item).strip() for item in keywords
                                 if str(item).strip()] if isinstance(keywords, list) else [],
            }
    return result


# --------------------------------------------------------------------------- #
# 11. Financial indicators
# --------------------------------------------------------------------------- #
def financial_indicators(code: Any, report: Any) -> Dict[str, Any]:
    """Key metrics plus the flat indicator map and the untouched raw payload.

    report is the documented YYYY-N report period (N in 1..4).  ``indicators``
    keeps every index_id the answer carries (including assets_debt_ratio,
    index_deduct_weighted_avg_roe and sale_gross_margin); the named keys on the
    result prefer the calculate_* growth ids and fall back to the older
    documented spelling when that is all the service returned.
    """
    thscode = to_thscode(code)
    period = _report_period(report)
    data = _data(_get(FINANCIAL_PATH, {"thscode": thscode, "report": period}))

    indicators: Dict[str, Optional[float]] = {}
    abilities = data.get("abilities")
    if isinstance(abilities, list):
        for block in abilities:
            if not isinstance(block, Mapping):
                continue
            block_indicators = block.get("indicators")
            for raw in block_indicators if isinstance(block_indicators, list) else []:
                if not isinstance(raw, Mapping):
                    continue
                index_id = _clean_str(raw.get("index_id"))
                if not index_id:
                    continue
                indicators.setdefault(index_id, _as_float(raw.get("value")))

    result: Dict[str, Any] = {
        "thscode": _clean_str(data.get("thscode")) or thscode,
        "report": _clean_str(data.get("report")) or period,
        "indicators": indicators,
        "abilities": copy.deepcopy(abilities) if isinstance(abilities, list) else [],
        "raw": copy.deepcopy(data),
    }
    for name, index_id in _METRIC_INDEX_IDS.items():
        value = indicators.get(index_id)
        if value is None:
            for fallback in _METRIC_INDEX_FALLBACKS.get(name, ()):
                value = indicators.get(fallback)
                if value is not None:
                    break
        result[name] = value
    return result


# --------------------------------------------------------------------------- #
# 12. Stock news timeline
# --------------------------------------------------------------------------- #
def valuation_snapshot(codes: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """{six-digit code: {pe_ttm, pe_mrq, pb_mrq, ps_ttm, pcf_ttm, total_mv, circ_mv}}.

    The endpoint accepts a comma-separated thscode batch.  Missing fields stay
    None; a code absent from the answer keeps an all-None row rather than being
    silently dropped.
    """
    resolved = _resolve_stock_map(codes)
    if not resolved:
        return {}
    by_thscode = {thscode: code6 for code6, thscode in resolved.items()}
    result: Dict[str, Dict[str, Any]] = {
        code6: {
            "thscode": resolved[code6],
            "pe_ttm": None,
            "pe_mrq": None,
            "pb_mrq": None,
            "ps_ttm": None,
            "pcf_ttm": None,
            "total_mv": None,
            "circ_mv": None,
        }
        for code6 in resolved
    }
    for chunk in _chunks(list(resolved.values()), BATCH_STOCKS):
        payload = _get(VALUATION_SNAPSHOT_PATH, {"thscodes": ",".join(chunk)})
        for raw in _rows(payload):
            code6 = _code6(raw.get("ticker")) or by_thscode.get(
                _clean_str(raw.get("thscode")) or ""
            )
            if code6 not in result:
                continue
            row = result[code6]
            row["thscode"] = _clean_str(raw.get("thscode")) or row["thscode"]
            row["pe_ttm"] = _first_float(raw, "pe_ttm", "peTTM")
            row["pe_mrq"] = _first_float(raw, "pe_mrq", "peMRQ")
            row["pb_mrq"] = _first_float(raw, "pb_mrq", "pbMRQ")
            row["ps_ttm"] = _first_float(raw, "ps_ttm", "psTTM")
            row["pcf_ttm"] = _first_float(raw, "pcf_ttm", "pcfTTM")
            row["total_mv"] = _first_float(raw, "total_mv", "totalMarketValue")
            row["circ_mv"] = _first_float(raw, "circ_mv", "circulatingMarketValue")
    return result


def stock_news(code: Any, size: int = 10) -> List[Dict[str, Any]]:
    """[{title, source, publish_time, publish_time_ms, url}], newest first.

    The API pages with an opaque offset; this helper always asks for the first
    page and leaves paging to a future caller.
    """
    thscode = to_thscode(code)
    limit = _list_limit(size)
    payload = _get(NEWS_PATH, {"thscode": thscode, "offset": "first", "size": limit})
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload, "items"):
        rows.append({
            "title": _clean_str(raw.get("title")),
            "source": _clean_str(raw.get("source")),
            "publish_time": _ms_to_text(raw.get("publish_time_ms")),
            "publish_time_ms": _as_int(raw.get("publish_time_ms")),
            "url": _clean_str(raw.get("jump_url")) or _clean_str(raw.get("url")),
        })
    return rows


# --------------------------------------------------------------------------- #
# 13. Concept snapshot
# --------------------------------------------------------------------------- #
def _concept_names() -> Dict[str, Optional[str]]:
    try:
        catalog = concept_catalog()
    except HithinkAPIError:
        return {}
    names: Dict[str, Optional[str]] = {}
    for row in catalog:
        thscode = row.get("thscode")
        if thscode:
            names[thscode] = row.get("name")
    return names


def concept_snapshot(concept_codes: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """{thscode: {name, change_pct, last_price}} from the index snapshot.

    The snapshot endpoint has no board name, so the name is joined from
    concept_catalog(); a catalog failure degrades to None names.  Requested
    codes missing from the response keep None values.
    """
    codes: List[str] = []
    for raw in _as_sequence(concept_codes):
        try:
            code = _to_index_code(raw)
        except ValueError:
            continue
        if code not in codes:
            codes.append(code)
    if not codes:
        return {}

    names = _concept_names()
    result: Dict[str, Dict[str, Any]] = {
        code: {"name": names.get(code), "change_pct": None, "last_price": None}
        for code in codes
    }
    for chunk in _chunks(codes, BATCH_SNAPSHOT):
        payload = _get(CONCEPT_SNAPSHOT_PATH, {"thscodes": ",".join(chunk)})
        for raw in _rows(payload):
            code = _clean_str(raw.get("thscode"))
            if code is None:
                try:
                    code = _to_index_code(raw.get("ticker"))
                except ValueError:
                    code = None
            if code is None or code not in result:
                continue
            change = _as_float(raw.get("price_change_ratio_pct"))
            if change is None:
                change = _as_float(raw.get("change_pct"))
            result[code] = {
                "name": _clean_str(raw.get("name")) or names.get(code),
                "change_pct": change,
                "last_price": _as_float(raw.get("last_price")),
            }
    return result


# --------------------------------------------------------------------------- #
# 14. Financial statements (income / balance sheet / cash flow)
# --------------------------------------------------------------------------- #
def _statement_period(value: Any) -> str:
    text = str(value or "quarterly").strip().lower()
    if text not in {"annual", "quarterly"}:
        raise ValueError("period must be 'annual' or 'quarterly', got %r" % (value,))
    return text


def _statement_limit(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("limit must be an integer, got %r" % (value,))
    if not 1 <= number <= 20:
        raise ValueError("limit must be between 1 and 20, got %r" % (value,))
    return number


def _window_ms(value: Any, name: str) -> int:
    number = _as_int(value)
    if number is None or number <= 0:
        raise ValueError("%s must be a positive millisecond timestamp, got %r" % (name, value))
    return number


def _statement_params(code: Any, period: Any, limit: Any,
                      start_ms: Any, end_ms: Any) -> Dict[str, Any]:
    """Query parameters shared by the three documented statement endpoints.

    limit (recent-period mode) and start/end (window mode) are mutually
    exclusive, as documented.  The default limit of 8 is dropped as soon as a
    window is requested; any other limit alongside a window is rejected here
    instead of spending a business-error round trip.
    """
    params: Dict[str, Any] = {
        "thscode": to_thscode(code),
        "period": _statement_period(period),
    }
    if start_ms is None and end_ms is None:
        params["limit"] = _statement_limit(8 if limit is None else limit)
        return params
    if start_ms is None or end_ms is None:
        raise ValueError("start_ms and end_ms must be supplied together")
    explicit: Optional[int] = None
    if limit is not None:
        try:
            explicit = int(limit)
        except (TypeError, ValueError):
            explicit = None
        if explicit != 8:
            raise ValueError("limit cannot be combined with start_ms/end_ms")
    start = _window_ms(start_ms, "start_ms")
    end = _window_ms(end_ms, "end_ms")
    if end < start:
        raise ValueError("end_ms must not be earlier than start_ms")
    params["start"] = start
    params["end"] = end
    return params


def _statements(path: str, code: Any, period: Any, limit: Any,
                start_ms: Any, end_ms: Any) -> List[Dict[str, Any]]:
    params = _statement_params(code, period, limit, start_ms, end_ms)
    cache_key = "statements:%s:%s" % (path, _query_string(params))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    rows = _rows(_get(path, params))
    _cache_set(cache_key, rows, STATEMENT_CACHE_TTL)
    return copy.deepcopy(rows)


def income_statements(code: Any, period: str = "quarterly", limit: Any = 8,
                      start_ms: Any = None, end_ms: Any = None) -> List[Dict[str, Any]]:
    """Raw income-statement rows, newest period first (one hour cached).

    The server default is 4 periods; 8 gives the dashboard two years of
    quarterly data.  Pass start_ms/end_ms instead to select a closed window.
    """
    return _statements(INCOME_STATEMENTS_PATH, code, period, limit, start_ms, end_ms)


def balance_sheets(code: Any, period: str = "quarterly", limit: Any = 8,
                   start_ms: Any = None, end_ms: Any = None) -> List[Dict[str, Any]]:
    """Raw balance-sheet rows (newest first); same contract as income_statements."""
    return _statements(BALANCE_SHEETS_PATH, code, period, limit, start_ms, end_ms)


def cash_flow_statements(code: Any, period: str = "quarterly", limit: Any = 8,
                         start_ms: Any = None, end_ms: Any = None) -> List[Dict[str, Any]]:
    """Raw cash-flow-statement rows (newest first); same contract as income_statements."""
    return _statements(CASH_FLOW_STATEMENTS_PATH, code, period, limit, start_ms, end_ms)


# --------------------------------------------------------------------------- #
# 15. Trading calendar
# --------------------------------------------------------------------------- #
def _compact_date(value: Any) -> Optional[str]:
    """Normalise yyyyMMdd / YYYY-MM-DD / millisecond stamp to yyyyMMdd."""
    if value is None:
        return None
    text = str(value).strip()
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    if not text:
        return None
    day: Optional[str] = None
    if _compact_day.fullmatch(text):
        day = text
    elif len(text) >= 10 and text[4] == "-" and text[7] == "-":
        day = text[:10].replace("-", "")
    else:
        millis = _as_float(text)
        if millis is not None and millis >= 100000000000.0:
            stamp = _ms_to_text(millis)
            if stamp:
                day = stamp[:10].replace("-", "")
    if day is None or not _compact_day.fullmatch(day):
        return None
    try:
        datetime.strptime(day, "%Y%m%d")
    except ValueError:
        return None
    return day


def _trading_day_value(raw: Any) -> Optional[str]:
    """One calendar row -> yyyyMMdd; tolerates scalar rows and field aliases."""
    if isinstance(raw, Mapping):
        for name in ("date", "trade_date", "trading_day", "day"):
            day = _compact_date(raw.get(name))
            if day:
                return day
        for name in ("date_ms", "trade_date_ms", "timestamp", "time"):
            day = _compact_date(raw.get(name))
            if day:
                return day
        return None
    return _compact_date(raw)


def _trading_day_rows(payload: Mapping[str, Any]) -> List[str]:
    data = payload.get("data") if isinstance(payload, Mapping) else None
    items: Any = None
    if isinstance(data, list):
        items = data
    elif isinstance(data, Mapping):
        for name in ("item", "items", "days", "trading_days", "list"):
            candidate = data.get(name)
            if isinstance(candidate, list):
                items = candidate
                break
    days: List[str] = []
    for raw in items if isinstance(items, list) else []:
        day = _trading_day_value(raw)
        if day and day not in days:
            days.append(day)
    return days


def trading_days(start_date: Any, end_date: Any) -> List[str]:
    """Trading days inside the inclusive [start_date, end_date] range.

    Accepts date objects, YYYY-MM-DD or yyyyMMdd strings; returns yyyyMMdd
    strings in the order the exchange reports them (ascending).  A range whose
    days are all closed legitimately yields an empty list.  Cached for one hour.
    """
    start = _date_str(start_date)
    end = _date_str(end_date)
    if start is None or end is None:
        raise ValueError("start_date and end_date are required")
    if start > end:
        raise ValueError("start_date must not be later than end_date")
    start_compact = start.replace("-", "")
    end_compact = end.replace("-", "")
    cache_key = "trading-days:%s:%s" % (start_compact, end_compact)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(TRADING_DAYS_PATH, {
        "start_date": start_compact, "end_date": end_compact,
    })
    days = _trading_day_rows(payload)
    _cache_set(cache_key, days, TRADING_DAYS_CACHE_TTL)
    return copy.deepcopy(days)


# --------------------------------------------------------------------------- #
# 16. Index / concept constituents
# --------------------------------------------------------------------------- #
def concept_constituents(thscode: Any) -> List[Dict[str, Any]]:
    """Constituent stocks of one THS board or standard index (30 min cache).

    Accepts 886042 / 886042.TI / 000300.SH and returns the documented
    {thscode, ticker, name} records with every extra upstream field preserved.
    Standard indices keep the given exchange suffix; for a CSI index whose bare
    code is ambiguous (000300) pass 000300.SH explicitly, because this helper
    infers THS .TI for 88-prefixed boards and otherwise the stock exchange.
    """
    code = _to_index_code(thscode)
    cache_key = "constituents:%s" % code
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(CONCEPT_CONSTITUENTS_PATH, {"thscode": code})
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        row = dict(raw)
        stock = _clean_str(raw.get("thscode"))
        row["thscode"] = stock
        row["ticker"] = _clean_str(raw.get("ticker")) or _code6(stock)
        row["name"] = _clean_str(raw.get("name"))
        rows.append(row)
    _cache_set(cache_key, rows, CONSTITUENTS_CACHE_TTL)
    return copy.deepcopy(rows)


# --------------------------------------------------------------------------- #
# 17. Index futures: contracts, basis and member positions
# --------------------------------------------------------------------------- #
FUTURES_CACHE_TTL = 300.0


def _variety_codes(varieties: Any) -> Tuple[str, ...]:
    vals = _as_sequence(varieties) if varieties is not None else ("IF", "IH", "IM")
    out: List[str] = []
    for raw in vals:
        text = _clean_str(raw).upper()
        if text and text not in out:
            out.append(text)
    return tuple(out)


def _futures_iso(value: Any) -> str:
    day = _compact_date(value)
    if not day:
        return ""
    return "%s-%s-%s" % (day[:4], day[4:6], day[6:])


def _futures_contract_code(value: Any) -> str:
    text = _clean_str(value).upper()
    if not text:
        raise ValueError("empty futures contract code")
    if "." not in text:
        text += ".CFE"
    return text


def futures_main_contracts(varieties: Any = None) -> List[Dict[str, Any]]:
    """List the current main contract per futures variety (5 min cache).

    The official main-list endpoint returns every listed main contract; callers
    normally pass ("IF", "IH", "IM").  Rows are normalised to the fields the
    macro layer needs while the documented extras are kept.
    """
    wanted = set(_variety_codes(varieties))
    cache_key = "futures-main:%s" % ",".join(sorted(wanted))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_MAIN_LIST_PATH)
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        code = _clean_str(raw.get("variety_code")).upper()
        if wanted and code not in wanted:
            continue
        row = dict(raw)
        row["variety_code"] = code
        row["thscode"] = _clean_str(raw.get("thscode")).upper()
        row["ticker"] = _clean_str(raw.get("ticker")).upper()
        row["variety_name"] = _clean_str(raw.get("variety_name"))
        row["last_trade_date"] = _futures_iso(raw.get("last_trade_date"))
        if row["thscode"]:
            rows.append(row)
    _cache_set(cache_key, rows, FUTURES_CACHE_TTL)
    return copy.deepcopy(rows)


def _futures_row_date(value: Any) -> str:
    """Futures timestamps are milliseconds, but tolerate seconds and dates."""
    millis = _as_float(value)
    if millis is not None and 0 < millis < 100000000000.0:
        value = millis * 1000.0
    return _futures_iso(value)


def futures_prices_daily(
    thscode: Any,
    limit: int = 100,
    *,
    start: Any = None,
    end: Any = None,
) -> List[Dict[str, Any]]:
    """Recent daily bars for one futures contract (5 min cache).

    The documented default is the latest 100 bars.  Supplying both `start`
    and `end` (YYYY-MM-DD / yyyyMMdd / ms) requests that window; a lone bound
    is rejected rather than silently ignored.  Commodity price rows are all we
    need for MA20/ATR14 and 5-day changes, never for a PIT backtest.
    """
    code = _futures_contract_code(thscode)
    try:
        tail = max(1, min(int(limit), 1000))
    except (TypeError, ValueError):
        raise ValueError("limit must be an integer")
    if (start is None) != (end is None):
        raise ValueError("start and end must be supplied together")
    params: Dict[str, Any] = {"thscode": code}
    start_day = _compact_date(start) if start is not None else ""
    end_day = _compact_date(end) if end is not None else ""
    if start_day and end_day:
        if start_day > end_day:
            raise ValueError("start must not be after end")
        params["start"] = _day_ms("%s-%s-%s" % (start_day[:4], start_day[4:6], start_day[6:]))
        params["end"] = _day_ms("%s-%s-%s" % (end_day[:4], end_day[4:6], end_day[6:]))
    cache_key = "futures-daily:%s:%d:%s:%s" % (code, tail, start_day, end_day)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_PRICES_DAILY_PATH, params)
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        day = _futures_row_date(raw.get("timestamp") or raw.get("date") or raw.get("date_ms"))
        close = _as_float(raw.get("close_price"))
        if not day or close is None or close <= 0:
            continue
        rows.append({
            "date": day,
            "open": _as_float(raw.get("open_price")),
            "high": _as_float(raw.get("high_price")),
            "low": _as_float(raw.get("low_price")),
            "close": close,
            "volume": _as_int(raw.get("volume")),
            "turnover": _as_float(raw.get("turnover")),
            "open_interest": _as_int(raw.get("open_interest")),
        })
    rows.sort(key=lambda item: item["date"])
    rows = rows[-tail:]
    _cache_set(cache_key, rows, FUTURES_CACHE_TTL)
    return copy.deepcopy(rows)


def futures_warehouse_receipts(
    thscode: Any,
    *,
    days: int = 60,
    start_date: Any = None,
    end_date: Any = None,
) -> List[Dict[str, Any]]:
    """Recent warehouse-receipt history for one futures contract.

    The official endpoint needs both dates.  The default window is `days`
    calendar days ending today.  A missing permission or unknown contract
    raises HithinkAPIError, which callers must catch and turn into an AkShare
    fallback.
    """
    code = _futures_contract_code(thscode)
    try:
        span = max(1, min(int(days), 730))
    except (TypeError, ValueError):
        raise ValueError("days must be an integer")
    if (start_date is None) != (end_date is None):
        raise ValueError("start_date and end_date must be supplied together")
    if start_date is not None:
        start_day = _compact_date(start_date)
        end_day = _compact_date(end_date)
        if not start_day or not end_day:
            raise ValueError("warehouse dates must be YYYY-MM-DD or yyyyMMdd")
    else:
        today = _today()
        end_day = today.strftime("%Y%m%d")
        start_day = (today - timedelta(days=span)).strftime("%Y%m%d")
    if start_day > end_day:
        raise ValueError("start_date must not be after end_date")
    start_text = "%s-%s-%s" % (start_day[:4], start_day[4:6], start_day[6:])
    end_text = "%s-%s-%s" % (end_day[:4], end_day[4:6], end_day[6:])
    cache_key = "futures-warehouse:%s:%s:%s" % (code, start_text, end_text)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_WAREHOUSE_PATH, {
        "thscode": code,
        "start_date": start_text,
        "end_date": end_text,
    })
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        day = _futures_row_date(raw.get("date") or raw.get("date_ms"))
        amount = _as_float(raw.get("amount"))
        if not day or amount is None:
            continue
        rows.append({
            "date": day,
            "inventory": amount,
            "change": _as_float(raw.get("amount_change")),
            "equivalent_lots": _as_float(raw.get("equivalent_lots")),
        })
    rows.sort(key=lambda item: item["date"])
    _cache_set(cache_key, rows, 3600.0)
    return copy.deepcopy(rows)


def futures_basis_history(thscode: Any, days: int = 10) -> List[Dict[str, Any]]:
    """Recent daily basis series for one futures contract (5 min cache).

    Returned values are the service's own convention: close_basis is
    spot - futures (positive = futures discount / 现货升水) and
    close_basis_rate is the same value in percent (1.44 means 1.44%).
    """
    code = _futures_contract_code(thscode)
    try:
        tail = max(1, min(int(days), 60))
    except (TypeError, ValueError):
        raise ValueError("days must be an integer")
    cache_key = "futures-basis:%s:%d" % (code, tail)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_BASIS_HISTORY_PATH, {"thscode": code})
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        day = _futures_iso(raw.get("date") or raw.get("date_ms"))
        if not day:
            continue
        rows.append({
            "date": day,
            "spot_price": _as_float(raw.get("spot_price")),
            "converted_spot_price": _as_float(raw.get("converted_spot_price")),
            "close_price": _as_float(raw.get("close_price")),
            "settle_price": _as_float(raw.get("settle_price")),
            "close_basis": _as_float(raw.get("close_basis")),
            "settle_basis": _as_float(raw.get("settle_basis")),
            "close_basis_rate": _as_float(raw.get("close_basis_rate")),
            "settle_basis_rate": _as_float(raw.get("settle_basis_rate")),
        })
    rows.sort(key=lambda item: item["date"])
    rows = rows[-tail:]
    _cache_set(cache_key, rows, FUTURES_CACHE_TTL)
    return copy.deepcopy(rows)


def _positions_date(value: Any = None) -> str:
    if value is not None:
        day = _date_str(value)
        if day is None:
            raise ValueError("date must be YYYY-MM-DD")
        return day
    today = _today()
    start = today - timedelta(days=14)
    try:
        days = trading_days(start.isoformat(), today.isoformat())
    except HithinkAPIError:
        days = []
    if days:
        return "%s-%s-%s" % (days[-1][:4], days[-1][4:6], days[-1][6:])
    return today.isoformat()


def futures_positions_daily(date: Any = None, varieties: Any = None) -> List[Dict[str, Any]]:
    """Whole-variety long/short positions for one trading day (5 min cache)."""
    day = _positions_date(date)
    wanted = set(_variety_codes(varieties))
    cache_key = "futures-pos:%s:%s" % (day, ",".join(sorted(wanted)))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_POSITIONS_VARIETY_PATH, {"date": day})
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        code = _clean_str(raw.get("variety_code")).upper()
        if wanted and code not in wanted:
            continue
        rows.append({
            "date": _futures_iso(raw.get("date")) or day,
            "variety_code": code,
            "variety_name": _clean_str(raw.get("variety_name")),
            "volume": _as_int(raw.get("volume")),
            "volume_change": _as_int(raw.get("volume_change")),
            "long_position": _as_int(raw.get("long_position")),
            "long_position_change": _as_int(raw.get("long_position_change")),
            "short_position": _as_int(raw.get("short_position")),
            "short_position_change": _as_int(raw.get("short_position_change")),
            "net_position": _as_int(raw.get("net_position")),
            "net_position_change": _as_int(raw.get("net_position_change")),
            "main_close_price": _as_float(raw.get("main_close_price")),
            "main_change_ratio": _as_float(raw.get("main_change_ratio")),
        })
    _cache_set(cache_key, rows, FUTURES_CACHE_TTL)
    return copy.deepcopy(rows)


def futures_company_positions(date: Any = None, varieties: Any = None) -> List[Dict[str, Any]]:
    """Per-member long/short positions for the requested varieties (5 min cache)."""
    day = _positions_date(date)
    codes = _variety_codes(varieties)
    cache_key = "futures-company:%s:%s" % (day, ",".join(codes))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    payload = _get(FUTURES_POSITIONS_COMPANY_PATH, {
        "date": day,
        "varieties": ",".join(codes),
    })
    rows: List[Dict[str, Any]] = []
    for raw in _rows(payload):
        code = _clean_str(raw.get("variety_code")).upper()
        if codes and code not in set(codes):
            continue
        rows.append({
            "date": _futures_iso(raw.get("date")) or day,
            "variety_code": code,
            "company_name": _clean_str(raw.get("company_name")),
            "volume": _as_int(raw.get("volume")),
            "long_position": _as_int(raw.get("long_position")),
            "long_position_change": _as_int(raw.get("long_position_change")),
            "short_position": _as_int(raw.get("short_position")),
            "short_position_change": _as_int(raw.get("short_position_change")),
            "net_position": _as_int(raw.get("net_position")),
            "net_position_change": _as_int(raw.get("net_position_change")),
            "three_day_net_change": _as_int(raw.get("three_day_net_change")),
            "five_day_net_change": _as_int(raw.get("five_day_net_change")),
        })
    _cache_set(cache_key, rows, FUTURES_CACHE_TTL)
    return copy.deepcopy(rows)


__all__ = [
    "BASE_URL", "SOURCE_NAME", "DEFAULT_TIMEOUT", "MAX_RETRIES", "RETRY_BACKOFF_SECONDS",
    "CODE_OK", "CODE_NOT_READY", "CODE_RATE_LIMIT",
    "BATCH_STOCKS", "BATCH_ANOMALY", "BATCH_SNAPSHOT", "MAX_DRAGON_TIGER_DAYS",
    "CONCEPT_CACHE_TTL", "MEMBERSHIP_CACHE_TTL", "DRAGON_TIGER_CACHE_TTL",
    "STATEMENT_CACHE_TTL", "TRADING_DAYS_CACHE_TTL", "CONSTITUENTS_CACHE_TTL",
    "CONCEPT_CATALOG_PATH", "CONCEPT_BY_STOCK_PATH", "CONCEPT_SNAPSHOT_PATH",
    "HOT_STOCK_PATH", "SKYROCKET_PATH", "LIMIT_UP_STATISTICS_PATH",
    "LIMIT_UP_POOL_PATH", "LIMIT_BREAK_POOL_PATH", "DRAGON_TIGER_PATH",
    "ANOMALY_PATH", "FINANCIAL_PATH", "VALUATION_SNAPSHOT_PATH", "NEWS_PATH",
    "INCOME_STATEMENTS_PATH", "BALANCE_SHEETS_PATH", "CASH_FLOW_STATEMENTS_PATH",
    "TRADING_DAYS_PATH", "CONCEPT_CONSTITUENTS_PATH", "CONCEPT_TAG", "INDUSTRY_TAG",
    "TICKERS_PATH", "TICKERS_CACHE_TTL",
    "FUTURES_MAIN_LIST_PATH", "FUTURES_PRICES_DAILY_PATH", "FUTURES_WAREHOUSE_PATH",
    "FUTURES_BASIS_HISTORY_PATH",
    "FUTURES_POSITIONS_VARIETY_PATH", "FUTURES_POSITIONS_COMPANY_PATH",
    "FUTURES_CACHE_TTL",
    "HithinkAPIError", "HithinkAuthError", "HithinkRateLimitError",
    "to_thscode", "clear_cache",
    "concept_catalog", "concepts_for_stocks", "industries_for_stocks", "hot_stock_list", "skyrocket_list",
    "limit_up_statistics", "limit_up_pool", "limit_break_pool", "dragon_tiger_list",
    "recent_dragon_tiger_for", "anomaly_analysis", "financial_indicators",
    "income_statements", "balance_sheets", "cash_flow_statements",
    "trading_days", "concept_constituents", "tickers",
    "futures_main_contracts", "futures_prices_daily", "futures_warehouse_receipts",
    "futures_basis_history",
    "futures_positions_daily", "futures_company_positions",
    "valuation_snapshot", "stock_news", "concept_snapshot",
]
