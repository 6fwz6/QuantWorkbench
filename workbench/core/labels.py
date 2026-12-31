# -*- coding: utf-8 -*-
"""Unified display labels: "[板块] 代码 - 名称" for every local picker.

Presentation-only: labels are resolved from local metadata/config files and are
never written into PIT snapshots, backtests or risk arithmetic.  The module
never raises: any missing, unreadable or malformed input degrades to 未分类 /
the plain code.  V6.6.3 adds one lazy, one-shot name backfill (Sina batch quote,
written to data/stock_names.json) only when a local daily cache exists and every
local metadata source still returns the code itself.

Priority:
  * name:    explicit name -> DuckDB ticker_meta -> local cache metadata
             (none, then qfq) -> stock_names cache -> one-shot local backfill
             -> code
  * sector:  explicit sector -> DuckDB ticker_meta -> config/symbol_sector.json
             -> the optional symbol mapping in config/sector_universe.json
             -> 未分类

ticker_meta lives in data/market.duckdb and is read read-only inside a
try/except; an absent table, a locked database or a missing row degrades to the
previous local JSON lookup.  Explicit path/universe_path overrides bypass it so
tests and previews stay hermetic.

Examples:


"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
SECTOR_CONFIG_PATH = ROOT / "config" / "symbol_sector.json"
SECTOR_UNIVERSE_PATH = ROOT / "config" / "sector_universe.json"
UNCLASSIFIED = "未分类"

# market_sector is the field the sector page shows; display_sector is the same
# value when present, and industry is the raw THS label used as a last resort.
_SECTOR_FIELD_ORDER = ("market_sector", "display_sector", "industry")
_UNIVERSE_MAPPING_KEYS = (
    "symbols",
    "symbol_sector",
    "symbol_sectors",
    "mapping",
    "by_symbol",
)
# Whitespace, punctuation and quote characters removed before sector matching.
# chr() keeps this literal escape-free so the module stays copy-paste safe.
_STRIP_CHARS = "".join(
    (
        " ", "-", "_", "/", chr(92), "(", ")", "（", "）", "[", "]", "【", "】",
        "·", "、", ",", "，", ".", "。", ":", "：", ";", "；", chr(34), chr(39),
        "“", "”", "‘", "’", chr(9), chr(13), chr(10),
    )
)


def _clean_symbol(symbol: Any) -> str:
    """Return a stripped code, zero-padding short numeric codes like tags.py."""
    try:
        text = str(symbol).strip() if symbol is not None else ""
    except Exception:
        return ""
    if not text:
        return ""
    if text.isdigit() and len(text) < 6:
        return text.zfill(6)
    return text


def _clean_text(value: Any) -> str:
    try:
        return str(value or "").strip()
    except Exception:
        return ""


@lru_cache(maxsize=16)
def _load_json_cached(path_text: str, mtime_ns: int) -> Dict[str, Any]:
    """Parse one JSON object, keyed by path+mtime; any error -> {}."""
    del mtime_ns  # part of the cache key only
    try:
        raw = Path(path_text).read_text(encoding="utf-8")
        payload = json.loads(raw)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_json(path: Optional[Path], default_path: Path) -> Dict[str, Any]:
    try:
        target = Path(path) if path is not None else default_path
    except Exception:
        target = default_path
    try:
        stat = target.stat()
    except Exception:
        return {}
    try:
        payload = _load_json_cached(str(target), stat.st_mtime_ns)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _symbol_entry(symbol: str, path: Optional[Path]) -> Dict[str, Any]:
    payload = _read_json(path, SECTOR_CONFIG_PATH)
    rows = payload.get("symbols")
    if isinstance(rows, dict):
        entry = rows.get(symbol)
        if isinstance(entry, dict):
            return entry
    top = payload.get(symbol)
    if isinstance(top, dict):
        return top
    return {}


def _first_sector_field(entry: Dict[str, Any]) -> str:
    for key in _SECTOR_FIELD_ORDER:
        text = _clean_text(entry.get(key))
        if text and text != UNCLASSIFIED:
            return text
    return ""


def _universe_names(payload: Dict[str, Any]) -> list:
    names = payload.get("names")
    out = []
    if isinstance(names, list):
        out = [_clean_text(item) for item in names]
    if not any(out):
        sectors = payload.get("sectors")
        if isinstance(sectors, list):
            out = [
                _clean_text(item.get("name"))
                for item in sectors
                if isinstance(item, dict)
            ]
    return [name for name in out if name]


def _normalise_sector(value: Any) -> str:
    text = _clean_text(value).lower()
    for char in _STRIP_CHARS:
        text = text.replace(char, "")
    for suffix in ("行业", "板块"):
        if len(text) > len(suffix) and text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


@lru_cache(maxsize=1)
def _sector_aliases() -> Dict[str, str]:
    """Pure constant from sector_classifier; never its network functions."""
    try:
        from workbench.core import sector_classifier

        aliases = getattr(sector_classifier, "SECTOR_ALIASES", {})
    except Exception:
        return {}
    if not isinstance(aliases, dict):
        return {}
    cleaned: Dict[str, str] = {}
    for key, value in aliases.items():
        k = _clean_text(key)
        v = _clean_text(value)
        if k and v:
            cleaned[k] = v
    return cleaned


def _standard_sector(raw: Any, universe: Dict[str, Any]) -> str:
    """Map a raw sector label onto a name of the local sector universe."""
    text = _clean_text(raw)
    if not text:
        return ""
    names = _universe_names(universe)
    if not names:
        return text
    if text in names:
        return text
    aliases = _sector_aliases()
    alias = aliases.get(text) or aliases.get(_normalise_sector(text))
    alias_text = _clean_text(alias)
    if alias_text in names:
        return alias_text
    key = _normalise_sector(text)
    for name in names:
        if _normalise_sector(name) == key:
            return name
    target = _normalise_sector(alias_text) or key
    for name in names:
        norm = _normalise_sector(name)
        if norm and target and (target in norm or norm in target):
            return name
    return text


def _universe_symbol_sector(symbol: str, universe: Dict[str, Any]) -> str:
    for field in _UNIVERSE_MAPPING_KEYS:
        rows = universe.get(field)
        if not isinstance(rows, dict):
            continue
        value = rows.get(symbol)
        if isinstance(value, dict):
            text = _first_sector_field(value)
        else:
            text = _clean_text(value)
        if text and text != UNCLASSIFIED:
            return _standard_sector(text, universe)
    return ""


def _config_sector(
    code: str,
    path: Optional[Path] = None,
    universe_path: Optional[Path] = None,
) -> str:
    """Local JSON sector (config/symbol_sector.json + sector_universe.json)."""
    try:
        universe = _read_json(universe_path, SECTOR_UNIVERSE_PATH)
        entry = _symbol_entry(code, path)
        raw = _first_sector_field(entry)
        if raw:
            mapped = _standard_sector(raw, universe)
            if mapped:
                return mapped
        mapped = _universe_symbol_sector(code, universe)
        if mapped:
            return mapped
    except Exception:
        return UNCLASSIFIED
    return UNCLASSIFIED


def _ticker_meta_entry(symbol: str) -> Dict[str, Any]:
    """ticker_meta row for one symbol; {} when the warehouse is unavailable."""
    try:
        from workbench.core import ticker_meta

        entry = ticker_meta.lookup(symbol)
    except Exception:
        return {}
    return entry if isinstance(entry, dict) else {}


def sector_name(
    symbol: Any,
    path: Optional[Path] = None,
    universe_path: Optional[Path] = None,
) -> str:
    """Return the locally known sector, or 未分类.  Never raises, never networks.

    The DuckDB metadata wins only for the default lookup; passing path or
    universe_path keeps the call hermetic and reads exactly those JSON files.
    """
    code = _clean_symbol(symbol)
    if not code:
        return ""
    if path is None and universe_path is None:
        entry = _ticker_meta_entry(code)
        text = _clean_text(entry.get("sector"))
        if text and text != UNCLASSIFIED:
            return text
    return _config_sector(code, path, universe_path)


def _meta_name(symbol: str, adjust: str) -> str:
    try:
        from workbench.core import data

        raw = data.symbol_name(symbol, adjust)
    except Exception:
        return ""
    name = _clean_text(raw)
    return "" if not name or name == symbol else name


_NAME_BACKFILL_ATTEMPTED = set()


def _stock_names_cache_name(code: str) -> str:
    try:
        from workbench.core import stock_names

        name = _clean_text((stock_names.load_cache() or {}).get(code))
    except Exception:
        return ""
    return "" if not name or name == code else name


def _has_local_daily_cache(code: str) -> bool:
    try:
        from workbench.core import data

        return any(data.cache_exists(code, adjust) for adjust in ("none", "qfq"))
    except Exception:
        return False


def _one_shot_stock_name(code: str) -> str:
    """Fetch a missing name once per process, but only for a cached symbol.

    The list/dropdown path is rendered on every Streamlit rerun, so a failed or
    empty lookup is remembered too: no repeated network calls, no UI stall.
    """
    if not code or code in _NAME_BACKFILL_ATTEMPTED:
        return ""
    if not _has_local_daily_cache(code):
        return ""
    _NAME_BACKFILL_ATTEMPTED.add(code)
    try:
        from workbench.core import stock_names

        resolved = stock_names.resolve_names([code], allow_network=True) or {}
    except Exception:
        return ""
    name = _clean_text(resolved.get(code))
    return "" if not name or name == code else name


def stock_name(symbol: Any) -> str:
    """Return the display name (ticker_meta, local cache, else the code)."""
    code = _clean_symbol(symbol)
    if not code:
        return ""
    entry = _ticker_meta_entry(code)
    meta_name = _clean_text(entry.get("name"))
    if meta_name and meta_name != code:
        return meta_name
    for adjust in ("none", "qfq"):
        name = _meta_name(code, adjust)
        if name:
            return name
    cached = _stock_names_cache_name(code)
    if cached:
        return cached
    backfilled = _one_shot_stock_name(code)
    if backfilled:
        return backfilled
    return code


def display_label(
    symbol: Any,
    name: Optional[str] = None,
    sector: Optional[str] = None,
    path: Optional[Path] = None,
    universe_path: Optional[Path] = None,
) -> str:
    """Return "[板块] 代码 - 名称"; blank/None symbol -> "".

    Explicit name/sector always win, then local cache/config, then the code and
    未分类 respectively.  path overrides symbol_sector.json and universe_path
    overrides sector_universe.json (tests / previews only).
    """
    code = _clean_symbol(symbol)
    if not code:
        return ""
    explicit_name = _clean_text(name)
    # A ledger row may store the code in its name field.  Treating that as an
    # explicit name produced the V6.6.2 bug "301183 - 301183"; resolve real
    # metadata instead, then fall back to the code only when nothing is known.
    label_name = (
        explicit_name
        if explicit_name and explicit_name != code
        else stock_name(code) or code
    )
    label_sector = _clean_text(sector)
    if not label_sector:
        label_sector = sector_name(code, path=path, universe_path=universe_path)
    label_sector = label_sector or UNCLASSIFIED
    return "[%s] %s - %s" % (label_sector, code, label_name)


def clear_cache() -> None:
    """Drop cached JSON payloads and the ticker_meta map (tests / syncs)."""
    _load_json_cached.cache_clear()
    _sector_aliases.cache_clear()
    try:
        from workbench.core import ticker_meta

        ticker_meta.clear_cache()
    except Exception:
        pass
