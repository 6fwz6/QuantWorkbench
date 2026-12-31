# -*- coding: utf-8 -*-
"""Ticker metadata: official names/sectors joined onto the local warehouse.

data/market.duckdb only stores codes.  ticker_meta (created by
workbench.core.market_dump.ensure_schema) stores one row per ticker with the
display name, sector, source and updated_at so the radar, the label module and
the data page can all join the same metadata instead of asking the network.

Public API:
    sync_from_official(con=None, max_rows=10000)  paginate /api/meta/tickers/list
    sync_local(con=None)                          fill names/sectors from local files
    ensure_seeded(con=None)                       create + seed from local data only
    lookup(ticker, con=None)                      one row or {}
    labels_map(tickers=None, con=None)            {ticker: {thscode,ticker,name,sector}}
    clear_cache()                                 drop the in-process read cache

Every network/database failure is caught: callers get {"ok": False, ...} or an
empty mapping and the UI keeps working.  sync_from_official never writes rows
it did not fetch, and a locally known sector is never erased by an official
sync that has no sector column.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
UNCLASSIFIED = "未分类"
#: The official endpoint accepts at most 5000 rows per request.
OFFICIAL_PAGE_SIZE = 5000
#: A full A-share catalogue is ~5300 rows; two pages is enough, the cap guards
#: against a runaway pagination loop if the service ever stops honouring offset.
MAX_OFFICIAL_ROWS = 10000
#: labels/radar read this map on every label render, so cache it briefly and
#: invalidate on the database file signature (syncs also call clear_cache()).
CACHE_TTL = 30.0

_CACHE: Dict[str, Any] = {"key": None, "at": 0.0, "value": {}}


def _clean(value: Any) -> str:
    try:
        return str(value or "").strip()
    except Exception:
        return ""


def _code6(value: Any) -> str:
    """Bare six-digit ticker from 600519 / 600519.SH / sh600519; "" otherwise."""
    text = _clean(value).upper()
    if not text:
        return ""
    for suffix in (".SH", ".SZ", ".BJ", ".TI"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    if len(text) == 8 and text[:2] in {"SH", "SZ", "BJ", "TI"}:
        text = text[2:]
    if text.isdigit() and len(text) < 6:
        text = text.zfill(6)
    return text if len(text) == 6 and text.isdigit() else ""


def _ticker_list(values: Optional[Iterable[Any]]) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: List[str] = []
    for raw in values or []:
        code = _code6(raw)
        if code and code not in out:
            out.append(code)
    return out


def _market_dump():
    from workbench.core import market_dump

    return market_dump


def _hithink_api():
    from workbench.core import hithink_api

    return hithink_api


def _cache_key() -> tuple:
    try:
        path = Path(_market_dump().DB_PATH)
        stat = path.stat()
        return (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    except Exception:
        return ("", 0, 0)


def clear_cache() -> None:
    """Drop the cached metadata map (tests, config/sync invalidation)."""
    _CACHE["key"] = None
    _CACHE["at"] = 0.0
    _CACHE["value"] = {}


def _read_map(tickers: Optional[Iterable[Any]] = None, con: Any = None) -> Dict[str, Dict[str, str]]:
    return _market_dump().load_ticker_meta(tickers, con=con) or {}


def labels_map(
    tickers: Optional[Iterable[Any]] = None,
    con: Any = None,
) -> Dict[str, Dict[str, str]]:
    """Return {ticker: {thscode, ticker, name, sector}}; never raises.

    Without con the whole table is cached for CACHE_TTL against the database
    file signature, which keeps a page full of labels to one query.  With con
    the caller's connection is used directly (no cache, no second connection,
    no lock conflict with an open read-write connection).
    """
    try:
        if con is not None:
            return _read_map(tickers, con=con)
        now = time.monotonic()
        key = _cache_key()
        value = _CACHE.get("value")
        cached = _CACHE.get("key") == key and isinstance(value, dict)
        if cached and (now - float(_CACHE.get("at") or 0.0)) < CACHE_TTL:
            full = value
        else:
            full = _read_map(None)
            _CACHE["key"] = key
            _CACHE["at"] = now
            _CACHE["value"] = full
        if tickers is None:
            return dict(full)
        wanted = _ticker_list(tickers)
        return {code: dict(full[code]) for code in wanted if code in full}
    except Exception:
        return {}


def lookup(ticker: Any, con: Any = None) -> Dict[str, Any]:
    """One metadata row for a ticker (accepts 600519.SH); {} when unknown."""
    code = _code6(ticker)
    if not code:
        return {}
    entry = labels_map([code], con=con).get(code)
    return dict(entry) if isinstance(entry, dict) else {}


def _local_stock_names() -> Dict[str, str]:
    try:
        from workbench.core import stock_names

        raw = stock_names.load_cache() or {}
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for key, value in raw.items():
        code = _code6(key)
        name = _clean(value)
        if code and name and name != code:
            out[code] = name
    return out


def sync_local(con: Any = None) -> Dict[str, Any]:
    """Fill ticker_meta from the local warehouse + config/name caches.

    Names come from stock_names.load_cache and the watchlist metadata JSON;
    sectors come from config/symbol_sector.json (via labels._config_sector, the
    network-free path).  Unknown names/sectors are written as empty strings so a
    later unknown-by-local sync cannot overwrite an official name or sector.
    """
    md = _market_dump()
    own = con is None
    started = time.perf_counter()
    try:
        if own:
            con = md.connect()
        md.ensure_schema(con)
        rows = con.execute(
            "SELECT DISTINCT thscode FROM daily_bars ORDER BY thscode"
        ).fetchall()
        pairs: List[tuple] = []
        seen = set()
        for (raw,) in rows:
            thscode = _clean(raw)
            code = _code6(thscode)
            if not code or code in seen:
                continue
            seen.add(code)
            if "." not in thscode:
                try:
                    thscode = _hithink_api().to_thscode(code)
                except Exception:
                    thscode = thscode or code
            pairs.append((code, thscode))

        names = _local_stock_names()
        try:
            from workbench.core import data

            for code, _ in pairs:
                if names.get(code):
                    continue
                for adjust in ("none", "qfq"):
                    try:
                        candidate = _clean(data.symbol_name(code, adjust))
                    except Exception:
                        candidate = ""
                    if candidate and candidate != code:
                        names[code] = candidate
                        break
        except Exception:
            pass

        try:
            from workbench.core import labels

            config_sector = labels._config_sector
        except Exception:
            config_sector = None

        records: List[Dict[str, str]] = []
        for code, thscode in pairs:
            sector = ""
            if config_sector is not None:
                try:
                    value = _clean(config_sector(code))
                except Exception:
                    value = ""
                if value and value != UNCLASSIFIED:
                    sector = value
            records.append(
                {
                    "thscode": thscode,
                    "ticker": code,
                    "name": names.get(code, ""),
                    "sector": sector,
                    "source": "local",
                }
            )
        upserted = md.upsert_ticker_meta(records, con=con)
        clear_cache()
        return {
            "ok": True,
            "source": "local",
            "rows": int(upserted),
            "symbols": len(pairs),
            "named": sum(1 for row in records if row["name"]),
            "sectors": sum(1 for row in records if row["sector"]),
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    except Exception as exc:  # noqa: BLE001 - a metadata refresh must not break the UI
        return {
            "ok": False,
            "source": "local",
            "error": str(exc)[:300],
            "rows": 0,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    finally:
        if own and con is not None:
            try:
                con.close()
            except Exception:
                pass


def sync_from_official(con: Any = None, max_rows: int = MAX_OFFICIAL_ROWS) -> Dict[str, Any]:
    """Paginate the official ticker catalogue into ticker_meta.

    Only asset_type == "a-share" rows are stored: the catalogue also lists
    indices/options/futures under six-digit tickers (the 000001 index collides
    with 平安银行) and ticker_meta keys one row per six-digit ticker.  The
    service has no sector column, so an existing local sector is preserved by
    the upsert.  Network failures return {"ok": False, "error": ...} and leave
    the table untouched.
    """
    md = _market_dump()
    own = con is None
    started = time.perf_counter()
    try:
        wanted = max(1, int(max_rows))
    except (TypeError, ValueError):
        return {"ok": False, "source": "official", "error": "max_rows must be an integer", "rows": 0}
    try:
        api = _hithink_api()
    except Exception as exc:
        return {"ok": False, "source": "official", "error": str(exc)[:300], "rows": 0}

    pages = 0
    offset = 0
    collected: List[Dict[str, Any]] = []
    try:
        while len(collected) < wanted:
            limit = min(OFFICIAL_PAGE_SIZE, wanted - len(collected))
            rows = api.tickers(limit=limit, offset=offset)
            pages += 1
            if not isinstance(rows, list) or not rows:
                break
            collected.extend(dict(row) for row in rows if isinstance(row, dict))
            offset += len(rows)
            if len(rows) < limit:
                break
    except Exception as exc:  # noqa: BLE001 - degrade to local metadata
        return {
            "ok": False,
            "source": "official",
            "error": "%s: %s" % (type(exc).__name__, str(exc)[:200]),
            "rows": 0,
            "pages": pages,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    if not collected:
        return {
            "ok": False,
            "source": "official",
            "error": "官方接口未返回股票列表",
            "rows": 0,
            "pages": pages,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    records: List[Dict[str, str]] = []
    for raw in collected:
        # The catalogue also lists indices, options, futures and forex under
        # six-digit tickers (e.g. the 000001 index colliding with 平安银行).
        # ticker_meta keys one row per six-digit ticker, so only tradeable
        # A-shares may enter it.
        asset_type = _clean(raw.get("asset_type")).lower()
        if asset_type and asset_type != "a-share":
            continue
        code = _code6(raw.get("ticker")) or _code6(raw.get("thscode"))
        if not code:
            continue
        thscode = _clean(raw.get("thscode"))
        if not thscode:
            try:
                thscode = api.to_thscode(code)
            except Exception:
                thscode = code
        records.append(
            {
                "thscode": thscode,
                "ticker": code,
                "name": _clean(raw.get("name")),
                "sector": "",
                "source": "official",
            }
        )
    try:
        if own:
            con = md.connect()
        md.ensure_schema(con)
        upserted = md.upsert_ticker_meta(records, con=con)
        # Drop rows written by an earlier, unfiltered sync (options/futures/
        # forex/HK codes) so a bad page can never leak into a display label.
        pruned = con.execute(
            "DELETE FROM ticker_meta WHERE source = 'official' "
            "AND NOT regexp_matches(thscode, '^[0-9]{6}[.](SH|SZ|BJ)$')"
        ).fetchone()
        clear_cache()
        return {
            "ok": True,
            "source": "official",
            "rows": int(upserted),
            "pruned": int(pruned[0]) if pruned else 0,
            "fetched": len(collected),
            "pages": pages,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    except Exception as exc:  # noqa: BLE001 - never raise into the UI
        return {
            "ok": False,
            "source": "official",
            "error": str(exc)[:300],
            "rows": 0,
            "pages": pages,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    finally:
        if own and con is not None:
            try:
                con.close()
            except Exception:
                pass


def ensure_seeded(con: Any = None) -> Dict[str, Any]:
    """Create the table and seed it from local data when it is still empty."""
    md = _market_dump()
    own = con is None
    try:
        if own:
            con = md.connect()
        md.ensure_schema(con)
        count = int(con.execute("SELECT COUNT(*) FROM ticker_meta").fetchone()[0])
        seeded = False
        if count == 0:
            stats = sync_local(con=con)
            seeded = bool(stats.get("ok")) and int(stats.get("rows") or 0) > 0
            count = int(con.execute("SELECT COUNT(*) FROM ticker_meta").fetchone()[0])
        return {"ok": True, "rows": count, "seeded": seeded}
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        return {"ok": False, "rows": 0, "seeded": False, "error": str(exc)[:300]}
    finally:
        if own and con is not None:
            try:
                con.close()
            except Exception:
                pass
