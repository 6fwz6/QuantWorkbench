"""Quote resolution for the portfolio page (V6.4.0).

Priority is intentionally strict so the ledger never silently marks positions
with an unlabelled price:

1. an in-memory realtime snapshot captured during the A-share session;
2. the local DuckDB market dump (latest close);
3. the local PIT CSV cache.

The module never fabricates a price.  Every layer is injectable, which keeps
the unit tests entirely offline.
"""
from __future__ import annotations

import time
from datetime import date, datetime, time as dtime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.request import Request, urlopen

from . import data, market_dump
from .stock_names import SINA_QUOTE, HEADERS, sina_symbol

QUOTE_SCHEMA = "quotes.v1"
MEMORY_TTL_SECONDS = 120.0
DEFAULT_TIMEOUT = 8.0
SESSIONS: Tuple[Tuple[dtime, dtime], ...] = (
    (dtime(9, 30), dtime(11, 30)),
    (dtime(13, 0), dtime(15, 0)),
)

# symbol -> {"saved_at": monotonic, "quote": {...}}
_MEMORY: Dict[str, Dict[str, Any]] = {}


def _now(now: Optional[datetime] = None) -> datetime:
    return now if isinstance(now, datetime) else datetime.now()


def _code6(symbol: Any) -> str:
    text = str(symbol or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    text = text.zfill(6) if text.isdigit() else text
    return text if len(text) == 6 and text.isdigit() else ""


def is_trading_session(now: Optional[datetime] = None) -> bool:
    """True for weekday 09:30-11:30 / 13:00-15:00 (exchange holidays excluded)."""
    moment = _now(now)
    if moment.weekday() >= 5:
        return False
    clock = moment.time()
    return any(start <= clock <= end for start, end in SESSIONS)


def clear_memory() -> None:
    _MEMORY.clear()


def remember_quotes(quotes: Mapping[str, Mapping[str, Any]], *, now: Optional[datetime] = None) -> None:
    stamp = time.monotonic()
    for symbol, quote in (quotes or {}).items():
        code = _code6(symbol)
        if not code or not isinstance(quote, Mapping):
            continue
        close = _as_float(quote.get("close"))
        if close is None or close <= 0:
            continue
        payload = dict(quote)
        payload["symbol"] = code
        payload["close"] = close
        payload.setdefault("date", _now(now).date().isoformat())
        payload.setdefault("source", "realtime")
        _MEMORY[code] = {"saved_at": stamp, "quote": payload}


def memory_quote(symbol: Any, *, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    code = _code6(symbol)
    entry = _MEMORY.get(code)
    if not entry:
        return None
    if time.monotonic() - float(entry.get("saved_at") or 0.0) > MEMORY_TTL_SECONDS:
        _MEMORY.pop(code, None)
        return None
    return dict(entry.get("quote") or {})


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _exchange_code(symbol: str) -> str:
    code = _code6(symbol)
    if not code:
        return ""
    if code[0] in "659":
        return code + ".SH"
    if code[0] in "0123":
        return code + ".SZ"
    if code[0] in "48":
        return code + ".BJ"
    return code


def _parse_sina(raw: str) -> Dict[str, Dict[str, Any]]:
    """Parse var hq_str_sh600519="..." blocks into quote dicts."""
    out: Dict[str, Dict[str, Any]] = {}
    for line in str(raw or "").splitlines():
        line = line.strip()
        if not line.startswith("var hq_str_") or '="' not in line:
            continue
        head, body = line.split('="', 1)
        code = head.rsplit("_", 1)[-1][-6:]
        fields = body.rstrip('";').split(",")
        if len(fields) < 32:
            continue
        price = _as_float(fields[3])
        prev_close = _as_float(fields[2])
        day = str(fields[30] or "").strip()
        if not code or price is None or price <= 0 or not day:
            continue
        out[code] = {
            "symbol": code,
            "name": str(fields[0] or "").strip(),
            "close": price,
            "prev_close": prev_close,
            "open": _as_float(fields[1]),
            "high": _as_float(fields[4]),
            "low": _as_float(fields[5]),
            "date": day,
            "time": str(fields[31] or "").strip(),
            "source": "realtime",
            "source_label": "新浪实时快照",
            "stale": False,
            "lag_days": 0,
        }
    return out


def _sina_fetch(codes: Iterable[str], timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Dict[str, Any]]:
    pairs: List[Tuple[str, str]] = []
    for symbol in codes:
        code = _code6(symbol)
        target = sina_symbol(code) if code else None
        if code and target:
            pairs.append((code, target))
    if not pairs:
        return {}
    url = SINA_QUOTE + ",".join(symbol for _, symbol in pairs)
    request = Request(url, headers=HEADERS)
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed public endpoint
        raw = response.read().decode("gbk", "replace")
    parsed = _parse_sina(raw)
    return {code: parsed[code] for code, _ in pairs if code in parsed}


def fetch_realtime_quotes(
    symbols: Iterable[str],
    *,
    now: Optional[datetime] = None,
    fetcher: Optional[Callable[[Iterable[str]], Mapping[str, Mapping[str, Any]]]] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Dict[str, Any]]:
    """Fetch a realtime snapshot only during the trading session.

    Outside the session returns an empty dict; callers must fall back to the
    local layers.  A network failure is returned as an empty dict, never raised.
    """
    if not is_trading_session(now):
        return {}
    codes = [code for code in (_code6(x) for x in symbols) if code]
    if not codes:
        return {}
    try:
        raw = (fetcher or (lambda items: _sina_fetch(items, timeout=timeout)))(codes)
    except Exception:
        return {}
    quotes: Dict[str, Dict[str, Any]] = {}
    if not isinstance(raw, Mapping):
        return quotes
    for code, quote in raw.items():
        clean = _code6(code)
        if not clean or not isinstance(quote, Mapping):
            continue
        close = _as_float(quote.get("close"))
        if close is None or close <= 0:
            continue
        payload = dict(quote)
        payload.update({
            "symbol": clean,
            "close": close,
            "source": str(payload.get("source") or "realtime"),
            "source_label": str(payload.get("source_label") or "实时快照"),
        })
        payload.setdefault("date", _now(now).date().isoformat())
        payload.setdefault("prev_close", None)
        payload["stale"] = False
        payload["lag_days"] = 0
        quotes[clean] = payload
    if quotes:
        remember_quotes(quotes, now=now)
    return quotes


def load_duckdb_quote(
    symbol: str,
    as_of: str,
    *,
    con: Any = None,
) -> Optional[Dict[str, Any]]:
    """Latest close at or before as_of from the local DuckDB dump."""
    code = _code6(symbol)
    if not code or not market_dump.db_ready():
        return None
    own = con is None
    try:
        if own:
            con = market_dump.connect(read_only=True)
    except Exception:
        return None
    try:
        rows = con.execute(
            "SELECT trade_date, close FROM daily_bars "
            "WHERE thscode = ? AND trade_date <= CAST(? AS DATE) "
            "ORDER BY trade_date DESC LIMIT 2",
            [_exchange_code(code), str(as_of)],
        ).fetchall()
    except Exception:
        return None
    finally:
        if own and con is not None:
            try:
                con.close()
            except Exception:
                pass
    if not rows:
        return None
    day = str(rows[0][0])
    close = _as_float(rows[0][1])
    if close is None or close <= 0:
        return None
    prev_close = _as_float(rows[1][1]) if len(rows) > 1 else None
    return {
        "symbol": code,
        "close": close,
        "date": day,
        "prev_close": prev_close,
        "source": "duckdb",
        "source_label": "本地 DuckDB 收盘",
        "stale": False,
        "lag_days": 0,
    }


def load_csv_quote(symbol: str, as_of: str) -> Optional[Dict[str, Any]]:
    """Latest PIT close at or before as_of from the local CSV cache."""
    code = _code6(symbol)
    if not code:
        return None
    try:
        bars = data.load_bars(code, start="1990-01-01", end=str(as_of), as_of=str(as_of), adjust="none")
    except Exception:
        return None
    if bars is None or getattr(bars, "empty", True):
        return None
    try:
        last = bars.iloc[-1]
        day = str(last.get("date") or "")[:10]
        close = _as_float(last.get("close"))
        prev_close = _as_float(bars.iloc[-2].get("close")) if len(bars) > 1 else None
    except Exception:
        return None
    if not day or close is None or close <= 0:
        return None
    return {
        "symbol": code,
        "close": close,
        "date": day,
        "prev_close": prev_close,
        "source": "csv",
        "source_label": "本地 CSV 缓存",
        "stale": False,
        "lag_days": 0,
    }


def _mark_stale(quote: Dict[str, Any], latest_trade_date: Optional[str]) -> Dict[str, Any]:
    out = dict(quote)
    latest = str(latest_trade_date or "")[:10]
    day = str(out.get("date") or "")[:10]
    out["stale"] = bool(latest and day and day < latest)
    out["lag_days"] = 0
    if out["stale"]:
        try:
            out["lag_days"] = max(
                0,
                (date.fromisoformat(latest) - date.fromisoformat(day)).days,
            )
        except ValueError:
            out["lag_days"] = 0
    return out


def resolve_quote(
    symbol: str,
    as_of: str,
    *,
    latest_trade_date: Optional[str] = None,
    use_memory: bool = True,
    duck_loader: Optional[Callable[[str, str], Optional[Mapping[str, Any]]]] = None,
    csv_loader: Optional[Callable[[str, str], Optional[Mapping[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve one quote using memory -> DuckDB -> CSV, choosing the freshest."""
    code = _code6(symbol)
    if not code:
        return None
    if use_memory:
        quote = memory_quote(code)
        if quote and str(quote.get("date") or "")[:10] <= str(as_of)[:10]:
            return _mark_stale(quote, latest_trade_date)

    duck_fn = duck_loader or load_duckdb_quote
    csv_fn = csv_loader or load_csv_quote
    duck_quote = duck_fn(code, str(as_of)) if duck_fn else None
    latest_day = str(latest_trade_date or "")[:10]
    # DuckDB is the documented first local fallback, but a stale DuckDB day
    # must not mask a fresher CSV bar.  Keep the later date.
    if duck_quote and latest_day and str(duck_quote.get("date") or "")[:10] >= latest_day:
        return _mark_stale(dict(duck_quote), latest_trade_date)
    csv_quote = csv_fn(code, str(as_of)) if csv_fn else None
    if duck_quote and csv_quote:
        chosen = duck_quote if str(duck_quote.get("date") or "") >= str(csv_quote.get("date") or "") else csv_quote
        return _mark_stale(dict(chosen), latest_trade_date)
    chosen = duck_quote or csv_quote
    return _mark_stale(dict(chosen), latest_trade_date) if chosen else None


def resolve_quotes(
    symbols: Iterable[str],
    as_of: str,
    *,
    latest_trade_date: Optional[str] = None,
    use_memory: bool = True,
    duck_loader: Optional[Callable[[str, str], Optional[Mapping[str, Any]]]] = None,
    csv_loader: Optional[Callable[[str, str], Optional[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Resolve all holdings; missing symbols are reported, never guessed."""
    codes = [code for code in (_code6(x) for x in symbols) if code]
    quotes: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    for code in codes:
        quote = resolve_quote(
            code,
            as_of,
            latest_trade_date=latest_trade_date,
            use_memory=use_memory,
            duck_loader=duck_loader,
            csv_loader=csv_loader,
        )
        if quote:
            quotes[code] = quote
        else:
            errors[code] = "无可用行情（内存/DuckDB/CSV 均缺失）"
    stale = [code for code, quote in quotes.items() if quote.get("stale")]
    return {
        "schema": QUOTE_SCHEMA,
        "as_of": str(as_of)[:10],
        "latest_trade_date": str(latest_trade_date or "")[:10],
        "quotes": quotes,
        "errors": errors,
        "stale": stale,
        "stale_message": (
            "当前价格非最新，盈亏计算可能失真，请点击刷新。" if stale else ""
        ),
    }
