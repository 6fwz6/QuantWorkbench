# -*- coding: utf-8 -*-
"""V5.3 T3 cache guard: per-symbol file locks, temporary-cache GC and lag checks.

The cache is written by two independent entry points (add_symbol and
update_data).  Both read-check-write the same CSV/meta pair, so a second
writer must wait instead of splicing a bar onto a half-written file.  This
module is deliberately dependency-light (stdlib + optional filelock): the
workbench must stay importable even in a minimal environment.

Public API
----------
symbol_lock(symbol, timeout=5)      context manager; raises CacheBusyError.
global_lock()                       alias for the batch updater's "update_all".
mark_temporary(symbol, ttl_days=7)  flag the meta JSON of a radar-only cache.
cleanup_temp_cache(...)             delete expired temporary qfq/none pairs.
stale_status(symbol, duck_latest)   compare the cache's last bar with DuckDB.
"""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:  # pragma: no cover - the production venv ships filelock>=3.13
    from filelock import FileLock, Timeout as _FileLockTimeout
except Exception:  # noqa: BLE001 - keep the module importable without the wheel
    FileLock = None  # type: ignore[assignment]
    _FileLockTimeout = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]

#: The cache lives at data/cache unless QUANT_DATA_DIR redirects the whole data
#: tree; this mirrors scripts/quant_mcp.py::CACHE_DIR exactly.
CACHE_DIR = Path(os.environ.get("QUANT_DATA_DIR", str(ROOT / "data"))) / "cache"
LOCK_DIR = CACHE_DIR / ".locks"

BUSY_MESSAGE = "数据同步中，请稍后"
STALE_MESSAGE = "⚠️ 该标的数据滞后，请先一键更新！"
GLOBAL_LOCK_NAME = "update_all"
TEMP_TTL_DAYS = 7

_SYMBOL_RE = re.compile(r"^[0-9A-Za-z_.-]{1,64}$")
_ADJUSTS = ("qfq", "none")


class CacheBusyError(RuntimeError):
    """Another writer owns the symbol lock; the caller should show BUSY_MESSAGE."""


class _LockTimeout(Exception):
    """Fallback lock timeout when the filelock wheel is unavailable."""


class _StdlibLock:
    """Tiny O_CREAT|O_EXCL lock used only when filelock cannot be imported."""

    def __init__(self, path: Path, timeout: float = 5.0):
        self.path = Path(path)
        self.timeout = float(timeout)
        self._fd = None

    def acquire(self, timeout=None):
        wait = self.timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + max(0.0, wait)
        while True:
            try:
                self._fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._fd, str(os.getpid()).encode("ascii"))
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise _LockTimeout("lock timeout: %s" % self.path)
                time.sleep(0.02)

    def release(self):
        if self._fd is None:
            return
        try:
            os.close(self._fd)
        except OSError:
            pass
        self._fd = None
        try:
            self.path.unlink()
        except OSError:
            pass


def _make_lock(path: Path, timeout: float):
    if FileLock is not None:
        return FileLock(str(path), timeout=float(timeout))
    return _StdlibLock(path, timeout=timeout)


def _is_timeout(exc: BaseException) -> bool:
    if _FileLockTimeout is not None and isinstance(exc, _FileLockTimeout):
        return True
    return isinstance(exc, (TimeoutError, _LockTimeout))


def _clean_symbol(symbol) -> str:
    text = str(symbol or "").strip()
    if not _SYMBOL_RE.match(text):
        raise ValueError("非法标的代码：%r" % (symbol,))
    return text


def _cache_root(cache_dir) -> Path:
    return Path(cache_dir) if cache_dir is not None else Path(CACHE_DIR)


def _lock_dir(cache_dir) -> Path:
    return _cache_root(cache_dir) / ".locks"


def _cache_paths_in(root: Path, symbol: str, adjust: str):
    """Mirror scripts/quant_mcp.py::_cache_paths without importing it."""
    key = symbol.strip()
    return (root / ("%s_d1_%s.csv" % (key, adjust)),
            root / ("%s_d1_%s_meta.json" % (key, adjust)))


@contextmanager
def symbol_lock(symbol, timeout: float = 5.0, cache_dir=None):
    """Serialise writers of one symbol's cache; raise CacheBusyError on timeout."""
    sym = _clean_symbol(symbol)
    lock_dir = _lock_dir(cache_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = _make_lock(lock_dir / ("%s.lock" % sym), timeout)
    try:
        try:
            lock.acquire()
        except Exception as exc:  # noqa: BLE001 - only a timeout is busy
            if _is_timeout(exc):
                raise CacheBusyError(BUSY_MESSAGE) from exc
            raise
        yield lock
    finally:
        try:
            lock.release()
        except Exception:  # noqa: BLE001 - release must never mask the body
            pass


def global_lock(timeout: float = 5.0, cache_dir=None):
    """The batch updater's process-wide lock (named after its entry point)."""
    return symbol_lock(GLOBAL_LOCK_NAME, timeout=timeout, cache_dir=cache_dir)


def watchlist_lock(timeout: float = 5.0, cache_dir=None):
    """Serialise read-modify-write cycles of config/watchlist.txt.

    Separate from the batch updater's global lock: adding a watchlist entry must
    not wait behind a 30-symbol data refresh, but two UI clicks must not lose one
    another's append.
    """
    return symbol_lock("watchlist", timeout=timeout, cache_dir=cache_dir)


def _parse_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _parse_datetime(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, dtime.min)
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def mark_temporary(symbol, ttl_days: int = TEMP_TTL_DAYS, cache_dir=None):
    """Flag an existing qfq/none meta JSON as radar-only temporary data."""
    sym = _clean_symbol(symbol)
    root = _cache_root(cache_dir)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    marked: List[str] = []
    for adjust in _ADJUSTS:
        _csv_path, meta_path = _cache_paths_in(root, sym, adjust)
        if not meta_path.is_file():
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        payload["temporary_radar"] = True
        payload["temporary_since"] = payload.get("temporary_since") or stamp
        try:
            payload["temporary_ttl_days"] = max(1, int(ttl_days))
        except (TypeError, ValueError):
            payload["temporary_ttl_days"] = TEMP_TTL_DAYS
        try:
            _write_json_atomic(meta_path, payload)
        except OSError:
            continue
        marked.append(str(meta_path))
    return {"symbol": sym, "marked": marked, "count": len(marked)}


def _read_watchlist_file() -> set:
    path = ROOT / "config" / "watchlist.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return set()
    out = set()
    for line in text.splitlines():
        code = line.strip()
        if re.fullmatch(r"\d{6}", code):
            out.add(code)
    return out


def _initial_cache_symbols(root: Path) -> set:
    """Symbols shipped in data/initial_cache must survive any cleanup."""
    initial = root.parent / "initial_cache"
    if not initial.is_dir():
        return set()
    out = set()
    for name in initial.iterdir():
        if not name.is_file():
            continue
        base = name.name
        if "_d1_" in base:
            out.add(base.split("_d1_", 1)[0])
    return out


def _protected_symbols(root: Path, watchlist) -> set:
    protected = set()
    if watchlist is not None:
        for item in watchlist:
            code = str(item or "").strip()
            if code:
                protected.add(code)
    else:
        protected |= _read_watchlist_file()
    protected |= _initial_cache_symbols(root)
    return protected


def cleanup_temp_cache(cache_dir=None, now=None, days: int = TEMP_TTL_DAYS,
                       watchlist=None):
    """Delete expired radar-only caches; never touch watchlist/initial_cache data."""
    root = _cache_root(cache_dir)
    out = {"scanned": 0, "deleted": 0, "kept": 0,
           "bytes_freed": 0, "errors": []}
    if not root.is_dir():
        return out
    current = _parse_datetime(now) or datetime.now().astimezone()
    try:
        ttl = max(0, int(days))
    except (TypeError, ValueError):
        ttl = TEMP_TTL_DAYS
    cutoff = current - timedelta(days=ttl)
    protected = _protected_symbols(root, watchlist)
    for meta_path in sorted(root.glob("*_d1_*_meta.json")):
        if not meta_path.is_file():
            continue
        stem = meta_path.name[: -len("_meta.json")]
        if "_d1_" not in stem:
            continue
        symbol, adjust = stem.rsplit("_d1_", 1)
        if adjust not in _ADJUSTS:
            continue
        out["scanned"] += 1
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            out["errors"].append("%s: corrupted meta (%s: %s)"
                                 % (meta_path.name, type(exc).__name__, exc))
            out["kept"] += 1
            continue
        if not isinstance(payload, dict) or not payload.get("temporary_radar"):
            out["kept"] += 1
            continue
        if symbol in protected or payload.get("temporary_protected"):
            out["kept"] += 1
            continue
        since = _parse_datetime(payload.get("temporary_since"))
        if since is None:
            out["errors"].append("%s: temporary_since missing or invalid"
                                 % meta_path.name)
            out["kept"] += 1
            continue
        if since > cutoff:
            out["kept"] += 1
            continue
        csv_path, _meta = _cache_paths_in(root, symbol, adjust)
        try:
            freed = 0
            for path in (csv_path, meta_path):
                if path.is_file():
                    freed += int(path.stat().st_size)
                    path.unlink()
            out["deleted"] += 1
            out["bytes_freed"] += freed
        except OSError as exc:
            out["errors"].append("%s: delete failed (%s)" % (meta_path.name, exc))
    return out


def stale_status(symbol, duck_latest=None, cache_dir=None):
    """Report whether the local cache's last bar lags DuckDB's latest session."""
    sym = _clean_symbol(symbol)
    root = _cache_root(cache_dir)
    lasts: List[date] = []
    for adjust in _ADJUSTS:
        _csv_path, meta_path = _cache_paths_in(root, sym, adjust)
        if not meta_path.is_file():
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        parsed = _parse_date(payload.get("last"))
        if parsed is not None:
            lasts.append(parsed)
    cache_last = min(lasts) if lasts else None
    duck = _parse_date(duck_latest)
    if cache_last is None:
        return {"stale": False, "cache_last": None,
                "duck_last": duck.isoformat() if duck else None,
                "lag_days": None, "message": "无本地缓存"}
    if duck is None:
        return {"stale": False, "cache_last": cache_last.isoformat(),
                "duck_last": None, "lag_days": None, "message": "无参考交易日"}
    stale = cache_last < duck
    lag_days = (duck - cache_last).days if stale else 0
    return {"stale": stale, "cache_last": cache_last.isoformat(),
            "duck_last": duck.isoformat(), "lag_days": lag_days,
            "message": STALE_MESSAGE if stale else "数据已是最新"}
