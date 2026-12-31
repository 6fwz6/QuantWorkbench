# -*- coding: utf-8 -*-
"""Market-wide DuckDB warehouse built from official Fuyao market dumps.

The module is the only writer of data/market.duckdb.  It obtains a
short-lived presigned URL, streams the Parquet dump to disk with resume
support, then ingests it in Arrow batches so the ten-million-row dump is never
loaded into pandas.

The dump contains raw (none) daily bars.  The forward-adjusted view keeps
the latest bar unchanged and multiplies older bars by the cumulative factor of
all ex-dates after that bar.  A missing or invalid factor falls back to 1.0 and
is recorded in adj_events.note instead of inventing a price.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from workbench.core import local_secrets

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "market.duckdb"
DUMP_DIR = ROOT / "data" / "market_dumps"
#: Warehouse schema revision; ticker_meta joined in 5.3, volume declaration in 5.4.
SCHEMA_VERSION = "5.4"
BASE_URL = "https://fuyao.aicubes.cn"
API_PREFIX = "/api/dump/market-dumps"
TIMEOUT = 30.0
DOWNLOAD_TIMEOUT = 120.0
CHUNK = 1024 * 1024
DB_BATCH = 200_000

KINDS: Dict[str, Dict[str, Any]] = {
    "daily-k": {
        "path": "/daily-k/download-url",
        "filename": "a_share_daily_k_10y.parquet",
        "label": "全市场 10 年日 K",
    },
    "daily-k-10d": {
        "path": "/daily-k-10d/download-url",
        "filename": "a_share_daily_k_10d.parquet",
        "label": "全市场最近 10 交易日日 K",
    },
    "adjustment-factors": {
        "path": "/adjustment-factors/download-url",
        "filename": "a_share_adjustment_factors.parquet",
        "label": "全市场复权因子事件",
    },
}

_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "QuantWorkbench/5.0 (+local research; dry-run)",
}
_DOWNLOAD_HEADERS = {
    "User-Agent": "QuantWorkbench/5.0 (+local research; dry-run)",
    "Accept": "application/octet-stream",
}
_WRITE_LOCK = threading.Lock()


class MarketDumpError(RuntimeError):
    """Raised for a failed download, invalid dump, or DuckDB operation."""


class DownloadError(MarketDumpError):
    """Raised when a dump file cannot be downloaded completely."""


class DatabaseBusyError(MarketDumpError):
    """Raised when DuckDB is locked by a reader during maintenance."""

    def __init__(self, detail: str = "") -> None:
        super().__init__("当前数据库正被占用，请稍后再试")
        self.detail = str(detail or "")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_ok(path: Path) -> bool:
    try:
        meta = pq.ParquetFile(path).metadata
        return bool(meta and meta.num_rows > 0)
    except Exception:
        return False


def _api_json(path: str, params: Optional[Dict[str, Any]] = None,
              timeout: float = TIMEOUT, retries: int = 2) -> Dict[str, Any]:
    key = str(local_secrets.get_hithink_api_key() or "").strip()
    if not key:
        raise MarketDumpError("未配置官方 API Key，无法获取市场数据下载链接")
    query = ("?" + urllib.parse.urlencode(params)) if params else ""
    url = BASE_URL + path + query
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        headers = dict(_HEADERS)
        headers["X-api-key"] = key
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
                raw = response.read()
                status = int(getattr(response, "status", 200))
            if status != 200:
                raise MarketDumpError("HTTP %s from %s" % (status, path))
            payload = json.loads(raw.decode("utf-8", "replace"))
            if not isinstance(payload, dict):
                raise MarketDumpError("官方接口返回非 JSON 对象：%s" % path)
            code = payload.get("code")
            if code not in (0, "0"):
                code_int = int(code) if str(code).lstrip("-").isdigit() else -1
                if code_int in (4001, 429) and attempt < retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise MarketDumpError(
                    "官方接口错误 code=%s message=%s request_id=%s"
                    % (code, payload.get("message"), payload.get("request_id"))
                )
            return payload
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise MarketDumpError("HTTP %s from %s" % (exc.code, path)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise MarketDumpError("网络错误 %s: %s" % (type(exc).__name__, str(exc)[:200])) from exc
    raise MarketDumpError("官方接口不可达：%s" % type(last).__name__)


def get_download_url(kind: str) -> Dict[str, Any]:
    """Return a fresh short-lived download descriptor; the URL is not logged."""
    spec = KINDS.get(str(kind))
    if not spec:
        raise ValueError("unknown market dump kind: %s" % kind)
    payload = _api_json(API_PREFIX + spec["path"])
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise MarketDumpError("下载链接响应缺少 data")
    url = str(data.get("presigned_url") or "").strip()
    if not url:
        raise MarketDumpError("下载链接响应缺少 presigned_url")
    return {
        "kind": str(kind),
        "label": spec["label"],
        "url": url,
        "expires_in_seconds": int(data.get("expires_in_seconds") or 300),
        "dump_id": data.get("dump_id"),
        "request_id": payload.get("request_id"),
    }


DISK_RESERVE_BYTES = 64 * 1024 * 1024
DISK_SAFETY_RATIO = 1.15


class DiskSpaceError(RuntimeError):
    """Raised before a download that cannot fit on disk."""


def free_bytes(path: Optional[Path] = None) -> int:
    """Free bytes on the volume that holds the dump directory."""
    target = Path(path) if path is not None else DUMP_DIR
    while not target.exists() and target.parent != target:
        target = target.parent
    return int(shutil.disk_usage(str(target)).free)


def _ensure_headroom(path: Path, needed: int) -> None:
    need = max(int(needed or 0), 0)
    free = free_bytes(path)
    required = int(need * DISK_SAFETY_RATIO) + DISK_RESERVE_BYTES
    if free < required:
        raise DiskSpaceError(
            "磁盘剩余 %.1f GB，本次下载至少需要 %.1f GB（含 15%% 余量 + 64 MB 保留）。"
            "请先到【数据】页点“清理下载缓存”，或腾出空间后重试。"
            % (free / 1024.0 ** 3, required / 1024.0 ** 3))

def _content_total(headers: Any, existing: int) -> Optional[int]:
    content_range = str(headers.get("Content-Range") or "")
    if "/" in content_range:
        try:
            return int(content_range.rsplit("/", 1)[1])
        except (TypeError, ValueError):
            pass
    length = headers.get("Content-Length")
    if length is not None:
        try:
            return existing + int(length)
        except (TypeError, ValueError):
            return None
    return None


def download_dump(
    kind: str,
    *,
    dest: Optional[Path] = None,
    force: bool = False,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    retries: int = 3,
) -> Dict[str, Any]:
    """Download a dump with resume.

    A stale .part file is reused through an HTTP Range request.  The presigned
    URL is fetched again for every retry, so a 300-second expiry cannot poison
    the download.
    """
    spec = KINDS.get(str(kind))
    if not spec:
        raise ValueError("unknown market dump kind: %s" % kind)
    target = Path(dest) if dest is not None else DUMP_DIR / spec["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force and _parquet_ok(target):
        return {
            "kind": str(kind), "path": str(target), "bytes": target.stat().st_size,
            "sha256": _sha256(target), "reused": True, "resumed": False,
            "elapsed_seconds": 0.0, "rows": int(pq.ParquetFile(target).metadata.num_rows),
        }

    part = target.with_name(target.name + ".part")
    started = time.perf_counter()
    last_error: Optional[Exception] = None
    for attempt in range(max(1, int(retries))):
        existing = part.stat().st_size if part.exists() else 0
        try:
            descriptor = get_download_url(kind)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            break
        headers = dict(_DOWNLOAD_HEADERS)
        if existing > 0:
            headers["Range"] = "bytes=%d-" % existing
        request = urllib.request.Request(descriptor["url"], headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                status = int(getattr(response, "status", 200))
                if existing and status == 200:
                    existing = 0
                    mode = "wb"
                elif existing and status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                total = _content_total(response.headers, existing)
                if total is not None:
                    _ensure_headroom(target.parent, max(total - existing, 0))
                downloaded = existing
                with part.open(mode) as handle:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        handle.write(block)
                        downloaded += len(block)
                        if progress is not None:
                            try:
                                progress(downloaded, total)
                            except Exception:
                                pass
                    handle.flush()
                    os.fsync(handle.fileno())
            if total is not None and part.stat().st_size < total:
                raise DownloadError(
                    "下载不完整：%d/%d 字节" % (part.stat().st_size, total)
                )
            if not _parquet_ok(part):
                raise DownloadError("下载文件不是可读 Parquet")
            os.replace(part, target)
            return {
                "kind": str(kind), "path": str(target), "bytes": target.stat().st_size,
                "sha256": _sha256(target), "reused": False,
                "resumed": existing > 0, "elapsed_seconds": round(time.perf_counter() - started, 2),
                "rows": int(pq.ParquetFile(target).metadata.num_rows),
            }
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    raise DownloadError("下载失败 %s：%s" % (kind, str(last_error)[:300]))


# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------
def _remove_dump_file(path: Path) -> Dict[str, Any]:
    """Delete one ingested dump (and its .part), never anything outside DUMP_DIR."""
    removed: List[str] = []
    freed = 0
    try:
        target = Path(path).resolve()
        base = DUMP_DIR.resolve()
    except OSError:
        return {"removed": [], "files": 0, "bytes": 0}
    if base not in target.parents:
        return {"removed": [], "files": 0, "bytes": 0}
    for candidate in (target, target.with_name(target.name + ".part")):
        try:
            if candidate.is_file():
                size = candidate.stat().st_size
                candidate.unlink()
                removed.append(candidate.name)
                freed += size
        except OSError:
            continue
    return {"removed": removed, "files": len(removed), "bytes": freed}


def dump_dir_bytes() -> int:
    """Bytes currently held by downloaded dump files (disk hygiene)."""
    if not DUMP_DIR.is_dir():
        return 0
    total = 0
    for path in DUMP_DIR.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def cleanup_downloaded_dumps(*, keep: Iterable[str] = (), include_part: bool = True) -> Dict[str, Any]:
    """Delete ingested Parquet dumps so repeated syncs cannot fill the disk.

    Only files directly inside DUMP_DIR are touched.  Callers name files to keep
    (the adjustment-factor dump is small and reused).  Locked files are skipped,
    never raised: cleanup must not break a finished sync.
    """
    keep_set = {str(name) for name in keep}
    removed: List[str] = []
    freed = 0
    if not DUMP_DIR.is_dir():
        return {"removed": [], "files": 0, "bytes": 0}
    for path in sorted(DUMP_DIR.iterdir()):
        if not path.is_file() or path.name in keep_set:
            continue
        if not (path.name.endswith(".parquet") or (include_part and path.name.endswith(".part"))):
            continue
        try:
            size = path.stat().st_size
            path.unlink()
        except OSError:
            continue
        removed.append(path.name)
        freed += size
    return {"removed": removed, "files": len(removed), "bytes": freed}


def connect(*, read_only: bool = False, retries: int = 4) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with a short lock-contention retry (UI reads vs maintenance).

    A reader can collide with a writer holding the file lock.  Retrying a few
    times avoids a hard failure during a page refresh; if the lock persists,
    callers get a clear DatabaseBusyError instead of a raw DuckDB exception.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    attempts = max(1, int(retries))
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            con = duckdb.connect(str(DB_PATH), read_only=bool(read_only))
        except Exception as exc:  # noqa: BLE001 - lock retry boundary
            last_error = exc
            if _is_lock_error(exc) and attempt + 1 < attempts:
                time.sleep(0.15 * (2 ** attempt))
                continue
            if _is_lock_error(exc):
                raise DatabaseBusyError(str(exc)) from exc
            raise
        try:
            con.execute("SET TimeZone='Asia/Shanghai'")
        except Exception:
            pass
        return con
    raise DatabaseBusyError(str(last_error or "")) from last_error


def db_ready() -> bool:
    return DB_PATH.is_file() and DB_PATH.stat().st_size > 0


def _wal_path() -> Path:
    return Path(str(DB_PATH) + ".wal")


def _wal_bytes() -> int:
    path = _wal_path()
    try:
        return int(path.stat().st_size) if path.is_file() else 0
    except OSError:
        return 0


def _is_lock_error(exc: BaseException) -> bool:
    text = str(exc or "").lower()
    return (
        "database is locked" in text
        or "could not set lock" in text
        or "conflicting lock" in text
        or "can't open a connection to same database file" in text
        or "different configuration" in text
        or "file is already open in" in text
        or "另一个程序" in text
        or "being used by another process" in text
        or "sharing violation" in text
        or "process cannot access the file" in text
    )


def _maintenance_error(exc: BaseException, action: str) -> Exception:
    if _is_lock_error(exc):
        return DatabaseBusyError(str(exc))
    return MarketDumpError("%s失败：%s" % (action, str(exc)[:300]))


def checkpoint(*, con: Optional[duckdb.DuckDBPyConnection] = None) -> Dict[str, Any]:
    """Force a DuckDB WAL checkpoint, mapping lock contention to a safe error."""
    own = con is None
    if own:
        try:
            con = connect()
        except Exception as exc:  # noqa: BLE001 - maintenance boundary
            raise _maintenance_error(exc, "数据库检查点") from exc
    try:
        before = _wal_bytes()
        try:
            con.execute("CHECKPOINT")
        except Exception as exc:  # noqa: BLE001 - maintenance boundary
            raise _maintenance_error(exc, "数据库检查点") from exc
        return {
            "ok": True,
            "wal_bytes_before": before,
            "wal_bytes_after": _wal_bytes(),
            "db_bytes": DB_PATH.stat().st_size if DB_PATH.is_file() else 0,
        }
    finally:
        if own:
            con.close()


def vacuum_database(*, con: Optional[duckdb.DuckDBPyConnection] = None) -> Dict[str, Any]:
    """CHECKPOINT + VACUUM + ANALYZE, never crashing on a reader lock."""
    own = con is None
    if own:
        try:
            con = connect()
        except Exception as exc:  # noqa: BLE001 - maintenance boundary
            raise _maintenance_error(exc, "数据库瘦身") from exc
    started = time.perf_counter()
    before = int(DB_PATH.stat().st_size) if DB_PATH.is_file() else 0
    try:
        for statement, action in (
            ("CHECKPOINT", "数据库检查点"),
            ("VACUUM", "数据库 VACUUM"),
            ("ANALYZE", "数据库 ANALYZE"),
            ("CHECKPOINT", "数据库检查点"),
        ):
            try:
                con.execute(statement)
            except Exception as exc:  # noqa: BLE001 - maintenance boundary
                raise _maintenance_error(exc, action) from exc
        after = int(DB_PATH.stat().st_size) if DB_PATH.is_file() else 0
        return {
            "ok": True,
            "before_bytes": before,
            "after_bytes": after,
            "saved_bytes": max(0, before - after),
            "wal_bytes": _wal_bytes(),
            "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    finally:
        if own:
            con.close()


_COMPACT_LOCK = threading.Lock()
COMPACT_MIN_FREE_BYTES = 64 * 1024 * 1024


def _database_size(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    """Return block accounting from DuckDB's database_size pragma."""
    try:
        rows = con.execute("PRAGMA database_size").fetchall()
    except Exception:  # noqa: BLE001 - diagnostics must never break maintenance
        return {}
    if not rows:
        return {}
    row = rows[0]
    try:
        block_size = int(row[2])
        total_blocks = int(row[3])
        used_blocks = int(row[4])
        free_blocks = int(row[5])
    except (IndexError, TypeError, ValueError):
        return {}
    return {
        "name": str(row[0]),
        "block_size": block_size,
        "total_blocks": total_blocks,
        "used_blocks": used_blocks,
        "free_blocks": free_blocks,
        "free_bytes": max(0, free_blocks) * block_size,
        "used_bytes": max(0, used_blocks) * block_size,
    }


def compact_database(*, min_free_bytes: int = 0) -> Dict[str, Any]:
    """Rebuild the warehouse into a fresh DuckDB file and atomically replace it.

    DuckDB's VACUUM does not give file blocks back to the filesystem, so the only
    reliable way to shrink a bloated file is to copy live tables into a new
    database.  The old file is replaced only after the copy is verified.  Any
    open reader makes the final os.replace fail on Windows; that is mapped to a
    friendly DatabaseBusyError instead of crashing.
    """
    if not db_ready():
        raise MarketDumpError("数据库不存在，无法瘦身")
    if not _COMPACT_LOCK.acquire(blocking=False):
        raise DatabaseBusyError("当前数据库正被占用，请稍后再试")

    started = time.perf_counter()
    before = int(DB_PATH.stat().st_size)
    temp = DB_PATH.with_name(DB_PATH.name + ".compact.tmp.duckdb")
    source: Optional[duckdb.DuckDBPyConnection] = None
    verifier: Optional[duckdb.DuckDBPyConnection] = None
    replaced = False
    try:
        if temp.exists():
            temp.unlink()
        try:
            source = connect()
        except DatabaseBusyError:
            raise
        except Exception as exc:  # noqa: BLE001 - maintenance boundary
            raise _maintenance_error(exc, "数据库紧凑复制") from exc
        size = _database_size(source)
        free_bytes = int(size.get("free_bytes") or 0)
        if free_bytes < int(min_free_bytes):
            return {
                "ok": True,
                "skipped": True,
                "reason": "free_blocks_below_threshold",
                "before_bytes": before,
                "after_bytes": before,
                "saved_bytes": 0,
                "free_bytes": free_bytes,
                "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
            }
        db_name = str(size.get("name") or "market")
        rows_before = int(source.execute("SELECT COUNT(*) FROM daily_bars").fetchone()[0])
        factors_before = int(source.execute("SELECT COUNT(*) FROM qfq_factors").fetchone()[0])
        try:
            source.execute("CHECKPOINT")
            source.execute("ATTACH '%s' AS compact" % str(temp).replace("'", "''"))
            source.execute('COPY FROM DATABASE "%s" TO compact' % db_name.replace('"', '""'))
            source.execute("DETACH compact")
        except Exception as exc:  # noqa: BLE001 - maintenance boundary
            raise _maintenance_error(exc, "数据库紧凑复制") from exc
        source.close()
        source = None

        verifier = duckdb.connect(str(temp), read_only=True)
        rows_after = int(verifier.execute("SELECT COUNT(*) FROM daily_bars").fetchone()[0])
        factors_after = int(verifier.execute("SELECT COUNT(*) FROM qfq_factors").fetchone()[0])
        has_qfq_view = bool(verifier.execute(
            "SELECT COUNT(*) FROM duckdb_views() WHERE view_name = 'v_daily_qfq'"
        ).fetchone()[0])
        verifier.close()
        verifier = None
        if rows_after != rows_before or factors_after != factors_before:
            raise MarketDumpError(
                "数据库紧凑复制校验失败：daily_bars %d→%d，qfq_factors %d→%d"
                % (rows_before, rows_after, factors_before, factors_after)
            )
        if not has_qfq_view:
            raise MarketDumpError("数据库紧凑复制校验失败：v_daily_qfq 视图缺失")

        try:
            os.replace(str(temp), str(DB_PATH))
        except PermissionError as exc:
            raise DatabaseBusyError("当前数据库正被占用，请稍后再试") from exc
        except OSError as exc:
            raise DatabaseBusyError("当前数据库正被占用，请稍后再试") from exc
        replaced = True

        # Re-open the fresh file once to normalise metadata / WAL state.
        con = connect()
        try:
            ensure_schema(con)
            con.execute("ANALYZE")
            con.execute("CHECKPOINT")
        finally:
            con.close()
        after = int(DB_PATH.stat().st_size) if DB_PATH.is_file() else 0
        return {
            "ok": True,
            "skipped": False,
            "before_bytes": before,
            "after_bytes": after,
            "saved_bytes": max(0, before - after),
            "rows": rows_after,
            "free_bytes_before": free_bytes,
            "wal_bytes": _wal_bytes(),
            "elapsed_ms": int(round((time.perf_counter() - started) * 1000)),
        }
    finally:
        if verifier is not None:
            try:
                verifier.close()
            except Exception:
                pass
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        if not replaced and temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass
        _COMPACT_LOCK.release()


def deep_shrink_database(*, min_free_bytes: int = COMPACT_MIN_FREE_BYTES) -> Dict[str, Any]:
    """VACUUM/ANALYZE, then compact the file when free blocks are significant."""
    vacuum = vacuum_database()
    try:
        con = connect(read_only=True)
        try:
            size = _database_size(con)
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001 - maintenance boundary
        raise _maintenance_error(exc, "数据库瘦身") from exc
    free_bytes = int(size.get("free_bytes") or 0)
    if free_bytes < int(min_free_bytes):
        return {
            **vacuum,
            "compacted": False,
            "free_bytes": free_bytes,
            "skipped_reason": "free_blocks_below_threshold",
        }
    compact = compact_database(min_free_bytes=0)
    return {
        "ok": bool(compact.get("ok")),
        "compacted": not bool(compact.get("skipped")),
        "before_bytes": vacuum.get("before_bytes", 0),
        "after_bytes": compact.get("after_bytes", vacuum.get("after_bytes", 0)),
        "saved_bytes": max(0, int(vacuum.get("before_bytes", 0)) - int(compact.get("after_bytes", 0))),
        "vacuum_saved_bytes": int(vacuum.get("saved_bytes") or 0),
        "free_bytes": free_bytes,
        "rows": compact.get("rows"),
        "wal_bytes": compact.get("wal_bytes", vacuum.get("wal_bytes", 0)),
        "elapsed_ms": int(vacuum.get("elapsed_ms") or 0) + int(compact.get("elapsed_ms") or 0),
        "compact_elapsed_ms": compact.get("elapsed_ms"),
    }


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS daily_bars (
            thscode VARCHAR NOT NULL,
            trade_date DATE NOT NULL,
            date_ms BIGINT NOT NULL,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            turnover DOUBLE,
            currency VARCHAR,
            interval VARCHAR,
            adjusted VARCHAR,
            ingested_at TIMESTAMP,
            PRIMARY KEY (thscode, date_ms)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS adj_events (
            thscode VARCHAR NOT NULL,
            ex_date_ms BIGINT NOT NULL,
            ex_date DATE,
            dividend_per_share DOUBLE,
            per_share_bonus DOUBLE,
            allotment_ratio DOUBLE,
            allotment_price DOUBLE,
            currency VARCHAR,
            prev_close DOUBLE,
            factor DOUBLE,
            note VARCHAR,
            PRIMARY KEY (thscode, ex_date_ms)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS qfq_factors (
            thscode VARCHAR NOT NULL,
            date_ms BIGINT NOT NULL,
            factor DOUBLE NOT NULL,
            PRIMARY KEY (thscode, date_ms)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            key VARCHAR PRIMARY KEY,
            value VARCHAR,
            updated_at TIMESTAMP
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS ticker_meta (
            thscode VARCHAR NOT NULL,
            ticker VARCHAR NOT NULL,
            name VARCHAR,
            sector VARCHAR,
            updated_at TIMESTAMP,
            source VARCHAR,
            volume_unit VARCHAR DEFAULT 'shares',
            volume_factor DOUBLE DEFAULT 1.0,
            PRIMARY KEY (ticker)
        )
    """)
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_ticker_meta_thscode ON ticker_meta(thscode)"
    )
    # 1.4 GB warehouses created before 5.4 already have ticker_meta without the
    # volume declaration columns; CREATE TABLE IF NOT EXISTS will not add them.
    for column, ddl in (
        ("volume_unit", "ALTER TABLE ticker_meta ADD COLUMN volume_unit VARCHAR DEFAULT 'shares'"),
        ("volume_factor", "ALTER TABLE ticker_meta ADD COLUMN volume_factor DOUBLE DEFAULT 1.0"),
    ):
        exists = con.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_name = 'ticker_meta' AND column_name = ?",
            [column],
        ).fetchone()[0]
        if not exists:
            con.execute(ddl)
    con.execute("""
        CREATE OR REPLACE VIEW v_daily_qfq AS
        SELECT b.thscode, b.trade_date, b.date_ms, b.currency, b.interval, b.adjusted,
               b.open * COALESCE(f.factor, 1.0) AS open,
               b.high * COALESCE(f.factor, 1.0) AS high,
               b.low * COALESCE(f.factor, 1.0) AS low,
               b.close * COALESCE(f.factor, 1.0) AS close,
               b.volume, b.turnover, b.ingested_at
        FROM daily_bars b
        LEFT JOIN qfq_factors f USING (thscode, date_ms)
    """)
    con.execute(
        "INSERT OR REPLACE INTO meta VALUES ('schema_version', ?, now())",
        [SCHEMA_VERSION],
    )


def _set_meta(con: duckdb.DuckDBPyConnection, key: str, value: Any) -> None:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?, now())", [str(key), text])


def _meta_code(value: Any) -> str:
    """Bare six-digit ticker from 600519 / 600519.SH / sh600519; "" when unusable."""
    text = str(value or "").strip().upper()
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


_TICKER_META_SQL = """
INSERT INTO ticker_meta (thscode, ticker, name, sector, updated_at, source)
VALUES (?, ?, ?, ?, now(), ?)
ON CONFLICT (ticker) DO UPDATE SET
    thscode = COALESCE(NULLIF(excluded.thscode, ''), ticker_meta.thscode),
    name = COALESCE(NULLIF(excluded.name, ''), ticker_meta.name),
    sector = COALESCE(NULLIF(excluded.sector, ''), ticker_meta.sector),
    source = COALESCE(NULLIF(excluded.source, ''), ticker_meta.source),
    updated_at = now()
"""


def upsert_ticker_meta(rows: Iterable[Mapping[str, Any]],
                       con: Optional[duckdb.DuckDBPyConnection] = None) -> int:
    """Insert/update ticker names and sectors; an empty field keeps the old value.

    Both the local baseline (label config / name cache) and the official ticker
    list call this, so the source column records who wrote the row last while a
    later sync cannot erase a name or sector it does not know.
    """
    own = con is None
    if own:
        con = connect()
    try:
        ensure_schema(con)
        params: List[List[Any]] = []
        for raw in rows or []:
            if not isinstance(raw, Mapping):
                continue
            ticker = _meta_code(raw.get("ticker")) or _meta_code(raw.get("thscode"))
            if not ticker:
                continue
            thscode = str(raw.get("thscode") or "").strip() or ticker
            params.append([
                thscode,
                ticker,
                str(raw.get("name") or "").strip(),
                str(raw.get("sector") or "").strip(),
                str(raw.get("source") or "").strip(),
            ])
        if not params:
            return 0
        con.executemany(_TICKER_META_SQL, params)
        return len(params)
    finally:
        if own:
            con.close()


VOLUME_UNITS = ("shares", "lots", "shares_x100_legacy", "lots_100_shares_legacy")


def _ticker_meta_has_volume_columns(con: duckdb.DuckDBPyConnection) -> bool:
    try:
        found = con.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_name = 'ticker_meta' AND column_name = 'volume_unit'",
        ).fetchone()[0]
    except duckdb.Error:
        return False
    return bool(found)


def load_ticker_meta(
    tickers: Optional[Iterable[Any]] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return {ticker: {thscode, ticker, name, sector, volume_unit, volume_factor}}.

    A ticker filter is normalised (600519.SH / sh600519 -> 600519) and de-duped.
    Missing names fall back to the ticker and missing sectors to 未分类 so callers
    can render the label without extra guards.  Warehouses older than 5.4 lack
    the volume columns; they are reported as the historical default (shares/1.0)
    instead of failing the read.
    """
    own = con is None
    if own:
        if not db_ready():
            return {}
        con = connect(read_only=True)
    try:
        try:
            has_volume = _ticker_meta_has_volume_columns(con)
            columns = "thscode, ticker, name, sector"
            if has_volume:
                columns += ", volume_unit, volume_factor"
            if tickers is None:
                rows = con.execute(
                    "SELECT %s FROM ticker_meta ORDER BY ticker" % columns
                ).fetchall()
            else:
                if isinstance(tickers, str):
                    tickers = [tickers]
                wanted: List[str] = []
                for raw in tickers or []:
                    code = _meta_code(raw)
                    if code and code not in wanted:
                        wanted.append(code)
                if not wanted:
                    return {}
                placeholders = ",".join("?" for _ in wanted)
                rows = con.execute(
                    "SELECT %s FROM ticker_meta WHERE ticker IN (%s) ORDER BY ticker"
                    % (columns, placeholders),
                    wanted,
                ).fetchall()
        except duckdb.CatalogException:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            thscode, ticker, name, sector = row[:4]
            unit = row[4] if has_volume and len(row) > 4 else None
            factor = row[5] if has_volume and len(row) > 5 else None
            key = _meta_code(ticker)
            if not key:
                continue
            out[key] = {
                "thscode": str(thscode or ""),
                "ticker": key,
                "name": str(name or "").strip() or key,
                "sector": str(sector or "").strip() or "未分类",
                "volume_unit": str(unit or "shares"),
                "volume_factor": float(factor) if factor is not None else 1.0,
            }
        return out
    finally:
        if own:
            con.close()


def set_ticker_volume_unit(
    tickers: Iterable[Any],
    unit: str = "shares",
    factor: float = 1.0,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> int:
    """Declare the stored volume unit for tickers; returns the number of codes.

    This is the supported write path for the volume-unit migration: the unit is
    declared once per ticker and every reader converts from the declaration
    instead of guessing from the data.
    """
    if unit not in VOLUME_UNITS:
        raise ValueError("unknown volume unit: %r" % (unit,))
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        raise ValueError("volume factor must be a positive number")
    if factor <= 0 or factor != factor or factor in (float("inf"), float("-inf")):
        raise ValueError("volume factor must be a positive finite number")
    codes: List[str] = []
    if isinstance(tickers, str):
        tickers = [tickers]
    for raw in tickers or []:
        code = _meta_code(raw)
        if code and code not in codes:
            codes.append(code)
    if not codes:
        return 0
    own = con is None
    if own:
        con = connect()
    try:
        ensure_schema(con)
        placeholders = ",".join("?" for _ in codes)
        con.execute(
            "UPDATE ticker_meta SET volume_unit = ?, volume_factor = ?, updated_at = now() "
            "WHERE ticker IN (%s)" % placeholders,
            [unit, factor] + codes,
        )
        return len(codes)
    finally:
        if own:
            con.close()


_DAILY_COLUMNS = [
    "thscode", "currency", "interval", "adjusted", "date_ms",
    "open_price", "high_price", "low_price", "close_price", "volume", "turnover",
]


def _daily_arrow_table(batch: pa.RecordBatch) -> pa.Table:
    names = set(batch.schema.names)
    missing = [c for c in _DAILY_COLUMNS if c not in names]
    if missing:
        raise MarketDumpError("日 K Parquet 缺少字段：%s" % ",".join(missing))
    return batch.select(_DAILY_COLUMNS)


def sync_daily(
    parquet_path: Path,
    *,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    batch_size: int = DB_BATCH,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Stream a daily-K Parquet dump into DuckDB by primary key."""
    path = Path(parquet_path)
    if not path.is_file():
        raise MarketDumpError("Parquet 不存在：%s" % path)
    own = con is None
    if own:
        con = connect()
    try:
        ensure_schema(con)
        before = int(con.execute("SELECT COUNT(*) FROM daily_bars").fetchall()[0][0])
        read_rows = 0
        total_rows = int(pq.ParquetFile(path).metadata.num_rows)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=max(10_000, int(batch_size))):
            table = _daily_arrow_table(batch)
            if table.num_rows == 0:
                continue
            con.register("_incoming_daily", table)
            con.execute("""
                INSERT OR REPLACE INTO daily_bars
                SELECT thscode,
                       CAST(to_timestamp((date_ms + 28800000) / 1000.0) AS DATE) AS trade_date,
                       date_ms, open_price, high_price, low_price, close_price,
                       volume, turnover, currency, interval, adjusted, now()
                FROM _incoming_daily
                WHERE thscode IS NOT NULL AND date_ms IS NOT NULL
            """)
            con.unregister("_incoming_daily")
            read_rows += int(table.num_rows)
            if progress is not None:
                try:
                    progress(read_rows, total_rows)
                except Exception:
                    pass
        after = int(con.execute("SELECT COUNT(*) FROM daily_bars").fetchall()[0][0])
        last = con.execute("SELECT MAX(trade_date) FROM daily_bars").fetchall()[0][0]
        _set_meta(con, "last_daily_sync", {
            "at": _now(), "path": str(path), "rows_read": read_rows,
            "rows_in_db": after, "last_trade_date": str(last) if last else None,
        })
        try:
            con.execute("ANALYZE")
        except Exception:
            pass
        checkpoint(con=con)
        return {"rows_read": read_rows, "rows_before": before, "rows_after": after,
                "last_trade_date": str(last) if last else None,
                "source_rows": total_rows, "path": str(path)}
    finally:
        if own:
            con.close()


def _is_etf_code(ticker: str) -> bool:
    code = _meta_code(ticker)
    return bool(code) and (
        code.startswith("5") or code.startswith(("15", "16", "18"))
    )


def _etf_thscode(ticker: str) -> str:
    code = _meta_code(ticker)
    suffix = "SH" if code.startswith("5") else "SZ"
    return "%s.%s" % (code, suffix)


def sync_cache_views(
    symbols: Optional[Iterable[Any]] = None,
    *,
    cache_dir: Optional[Path] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Any]:
    """Ingest ETF raw caches into the market warehouse.

    The Fuyao A-share dump has no ETF rows, so radar/review lookups for 510300
    and similar funds used to silently fall back to CSV.  This copies only the
    canonical unadjusted (none) cache into ``daily_bars``; it never rewrites the
    cache and never fabricates a bar.  ``symbols`` defaults to every ETF view
    found under ``data/cache``.
    """
    base = Path(cache_dir) if cache_dir is not None else ROOT / "data" / "cache"
    if symbols is None:
        names = sorted(base.glob("*_d1_none.csv"))
        wanted = [p.name.split("_d1_none.csv")[0] for p in names]
        wanted = [s for s in wanted if _is_etf_code(s)]
    else:
        wanted = []
        for raw in symbols:
            code = _meta_code(raw)
            if code and _is_etf_code(code) and code not in wanted:
                wanted.append(code)
    own = con is None
    if own:
        con = connect()
    synced: List[str] = []
    skipped: List[str] = []
    errors: List[Dict[str, str]] = []
    rows_written = 0
    try:
        ensure_schema(con)
        for code in wanted:
            csv_path = base / ("%s_d1_none.csv" % code)
            meta_path = base / ("%s_d1_none_meta.json" % code)
            if not csv_path.is_file():
                skipped.append(code)
                continue
            try:
                frame = pd.read_csv(csv_path)
                if frame.empty or "date" not in frame.columns:
                    skipped.append(code)
                    continue
                for column in ("open", "high", "low", "close", "volume", "amount"):
                    if column not in frame.columns:
                        raise MarketDumpError("ETF 缓存缺少 %s 列：%s" % (column, code))
                frame = frame.copy()
                frame["trade_date"] = pd.to_datetime(frame["date"], errors="coerce")
                frame = frame.dropna(subset=["trade_date"])
                for column in ("open", "high", "low", "close", "volume", "amount"):
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
                frame = frame.dropna(subset=["close"])
                if frame.empty:
                    skipped.append(code)
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 - name is optional
                    meta = {}
                name = str(meta.get("name") or code)
                thscode = _etf_thscode(code)
                frame["thscode"] = thscode
                frame["currency"] = "CNY"
                frame["interval"] = "1d"
                frame["adjusted"] = "none"
                frame["date_ms"] = (
                    frame["trade_date"].dt.tz_localize("Asia/Shanghai").astype("int64") // 1_000_000
                )
                table = pa.table({
                    "thscode": pa.array(frame["thscode"].astype(str)),
                    "trade_date": pa.array(frame["trade_date"].dt.date),
                    "date_ms": pa.array(frame["date_ms"].astype("int64")),
                    "open": pa.array(frame["open"].astype("float64")),
                    "high": pa.array(frame["high"].astype("float64")),
                    "low": pa.array(frame["low"].astype("float64")),
                    "close": pa.array(frame["close"].astype("float64")),
                    "volume": pa.array(frame["volume"].astype("float64")),
                    "turnover": pa.array(frame["amount"].astype("float64")),
                    "currency": pa.array(frame["currency"].astype(str)),
                    "interval": pa.array(frame["interval"].astype(str)),
                    "adjusted": pa.array(frame["adjusted"].astype(str)),
                })
                con.register("_incoming_etf", table)
                con.execute("""
                    INSERT OR REPLACE INTO daily_bars
                    SELECT thscode, trade_date, date_ms, open, high, low, close,
                           volume, turnover, currency, interval, adjusted, now()
                    FROM _incoming_etf
                """)
                con.unregister("_incoming_etf")
                # Do not write a generic "ETF" sector: labels.py would then
                # shadow the curated 宽基ETF/行业ETF names in
                # config/symbol_sector.json.  The CSV meta already supplies the
                # display name, and the config supplies the sector.
                con.execute(
                    "DELETE FROM ticker_meta WHERE thscode = ? AND sector = 'ETF'",
                    [thscode],
                )
                rows_written += int(len(frame))
                synced.append(code)
            except Exception as exc:  # noqa: BLE001 - one ETF must not abort the rest
                errors.append({"symbol": code, "error": "%s: %s" % (type(exc).__name__, exc)})
        last = con.execute("SELECT MAX(trade_date) FROM daily_bars").fetchone()[0]
        _set_meta(con, "last_etf_cache_sync", {
            "at": _now(), "symbols": synced, "rows_written": rows_written,
            "errors": errors,
        })
        try:
            checkpoint(con=con)
        except Exception:
            pass
        return {
            "ok": not errors, "symbols": synced, "skipped": skipped,
            "rows_written": rows_written, "errors": errors,
            "last_trade_date": str(last) if last else None,
        }
    finally:
        if own:
            con.close()


def _event_arrow_table(batch: pa.RecordBatch) -> pa.Table:
    names = set(batch.schema.names)
    if "thscode" not in names or "ex_date_ms" not in names:
        raise MarketDumpError("复权因子 Parquet 缺少主键字段")
    n = batch.num_rows

    def col(name: str, default: Any) -> Any:
        if name in names:
            return batch.column(name)
        if isinstance(default, (int, float)):
            return pa.array([default] * n, type=pa.float64())
        return pa.array([default] * n, type=pa.string())

    return pa.table({
        "thscode": col("thscode", ""),
        "ex_date_ms": col("ex_date_ms", 0),
        "dividend_per_share": col("dividend_per_share", 0.0),
        "per_share_bonus": col("per_share_bonus", 0.0),
        "allotment_ratio": col("allotment_ratio", 0.0),
        "allotment_price": col("allotment_price", 0.0),
        "currency": col("currency", ""),
    })


def _insert_events(con: duckdb.DuckDBPyConnection, path: Path, batch_size: int = DB_BATCH) -> int:
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _raw_events (
            thscode VARCHAR, ex_date_ms BIGINT,
            dividend_per_share DOUBLE, per_share_bonus DOUBLE,
            allotment_ratio DOUBLE, allotment_price DOUBLE, currency VARCHAR
        )
    """)
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=max(10_000, int(batch_size))):
        table = _event_arrow_table(batch)
        con.register("_incoming_events", table)
        con.execute("""
            INSERT INTO _raw_events
            SELECT thscode, ex_date_ms,
                   COALESCE(dividend_per_share, 0),
                   COALESCE(per_share_bonus, 0),
                   COALESCE(allotment_ratio, 0),
                   COALESCE(allotment_price, 0),
                   currency
            FROM _incoming_events
            WHERE thscode IS NOT NULL AND ex_date_ms IS NOT NULL
        """)
        con.unregister("_incoming_events")
        count += int(table.num_rows)
    return count


def rebuild_adjustment_factors(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    """Recompute event factors and the per-bar forward-adjustment factor table."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _ev_with_prev AS
        SELECT e.thscode, e.ex_date_ms,
               CAST(to_timestamp((e.ex_date_ms + 28800000) / 1000.0) AS DATE) AS ex_date,
               SUM(e.dividend_per_share) AS dividend_per_share,
               SUM(e.per_share_bonus) AS per_share_bonus,
               SUM(e.allotment_ratio) AS allotment_ratio,
               MAX(e.allotment_price) AS allotment_price,
               MAX(e.currency) AS currency, MAX(b.close) AS prev_close
        FROM _raw_events e
        ASOF LEFT JOIN daily_bars b
          ON e.thscode = b.thscode AND e.ex_date_ms > b.date_ms
        GROUP BY e.thscode, e.ex_date_ms, ex_date
    """)
    con.execute("DELETE FROM adj_events")
    con.execute("""
        INSERT INTO adj_events
        SELECT thscode, ex_date_ms, ex_date, dividend_per_share, per_share_bonus,
               allotment_ratio, allotment_price, currency, prev_close,
               CASE
                 WHEN prev_close IS NULL OR prev_close <= 0 THEN 1.0
                 WHEN (prev_close * (1 + per_share_bonus + allotment_ratio)) <= 0 THEN 1.0
                 WHEN (prev_close - dividend_per_share + allotment_ratio * allotment_price) <= 0 THEN 1.0
                 ELSE (prev_close - dividend_per_share + allotment_ratio * allotment_price)
                      / (prev_close * (1 + per_share_bonus + allotment_ratio))
               END AS factor,
               CASE WHEN prev_close IS NULL OR prev_close <= 0 THEN 'missing_prev_close' ELSE '' END AS note
        FROM _ev_with_prev
    """)
    con.execute("DELETE FROM qfq_factors")
    con.execute("""
        INSERT INTO qfq_factors
        WITH ev AS (
            SELECT thscode, ex_date_ms, factor,
                   exp(sum(ln(factor)) OVER (
                       PARTITION BY thscode ORDER BY ex_date_ms
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   )) AS cum_incl
            FROM adj_events
            WHERE factor IS NOT NULL AND factor > 0
        ),
        totals AS (
            SELECT thscode, arg_max(cum_incl, ex_date_ms) AS total FROM ev GROUP BY thscode
        ),
        joined AS (
            SELECT b.thscode, b.date_ms, e.cum_incl
            FROM daily_bars b
            ASOF LEFT JOIN ev e
              ON b.thscode = e.thscode AND b.date_ms >= e.ex_date_ms
        )
        SELECT j.thscode, j.date_ms,
               CASE WHEN t.total IS NULL OR t.total <= 0 THEN 1.0
                    WHEN j.cum_incl IS NULL OR j.cum_incl <= 0 THEN t.total
                    ELSE t.total / j.cum_incl END AS factor
        FROM joined j
        LEFT JOIN totals t USING (thscode)
    """)
    counts = {
        "events": int(con.execute("SELECT COUNT(*) FROM adj_events").fetchall()[0][0]),
        "bad_events": int(con.execute("SELECT COUNT(*) FROM adj_events WHERE note <> ''").fetchall()[0][0]),
        "factor_rows": int(con.execute("SELECT COUNT(*) FROM qfq_factors").fetchall()[0][0]),
    }
    _set_meta(con, "last_factor_sync", {"at": _now(), **counts})
    return counts


def sync_adjustment_factors(
    parquet_path: Path,
    *,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Any]:
    path = Path(parquet_path)
    if not path.is_file():
        raise MarketDumpError("复权因子 Parquet 不存在：%s" % path)
    own = con is None
    if own:
        con = connect()
    try:
        ensure_schema(con)
        con.execute("BEGIN")
        try:
            raw = _insert_events(con, path)
            counts = rebuild_adjustment_factors(con)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        counts["raw_rows"] = raw
        counts["path"] = str(path)
        return counts
    finally:
        if own:
            con.close()


def sync_market(
    *,
    full: bool = True,
    download: bool = True,
    force_download: Optional[bool] = None,
    keep_dump: bool = False,
    progress: Optional[Callable[[str, int, Optional[int]], None]] = None,
) -> Dict[str, Any]:
    """One-call sync: download + ingest daily bars + rebuild factors.

    V6.6.1: the incremental daily-k-10d file is a moving snapshot.  The old
    code reused the cached file whenever it was a valid Parquet, so after the
    first run the database could stay frozen forever.  Incremental syncs now
    force a fresh download by default; force_download remains explicit for
    callers that really want to reuse a file.

    V7.4.1: a freshly downloaded dump is deleted right after it is ingested
    (keep_dump=True opts out).  Leaving a 180 MB Parquet behind on every run
    filled the disk; the tiny adjustment-factor file is kept for reuse.
    """
    kind = "daily-k" if full else "daily-k-10d"
    started = time.perf_counter()
    dest = DUMP_DIR / KINDS[kind]["filename"]
    if download:
        force = bool(force_download) if force_download is not None else not full

        def _dl(done: int, total: Optional[int]) -> None:
            if progress is not None:
                progress("download:" + kind, done, total)
        dl = download_dump(kind, dest=dest, force=force, progress=_dl)
    else:
        dl = {"path": str(dest), "reused": True, "rows": None,
              "sha256": _sha256(dest) if dest.is_file() else ""}
    factor_path = DUMP_DIR / KINDS["adjustment-factors"]["filename"]
    if download and not factor_path.is_file():
        download_dump("adjustment-factors", dest=factor_path)
    if progress is not None:
        progress("ingest:" + kind, 0, None)
    con = connect()
    try:
        daily = sync_daily(Path(dl["path"]), con=con,
                           progress=lambda done, total: progress("ingest:" + kind, done, total) if progress else None)
        factors = (sync_adjustment_factors(factor_path, con=con)
                   if factor_path.is_file() else
                   {"events": 0, "bad_events": 0, "factor_rows": 0,
                    "note": "复权因子文件缺失，前复权视图等同未复权"})
        _set_meta(con, "last_full_sync", {"at": _now(), **daily, **factors})
        checkpoint(con=con)
    finally:
        con.close()
    cleaned = {"removed": [], "files": 0, "bytes": 0}
    if download and not dl.get("reused") and not keep_dump:
        # The dump is only an input for this ingest; keeping ~180 MB per run
        # filled the disk.  The tiny adjustment-factor file stays for reuse.
        cleaned = _remove_dump_file(Path(dl["path"]))
    return {"kind": kind, "download": dl, "daily": daily, "factors": factors,
            "cleaned": cleaned,
            "elapsed_seconds": round(time.perf_counter() - started, 2)}


# ---------------------------------------------------------------------------
# query helpers
# ---------------------------------------------------------------------------
def parse_trade_date(value: Any) -> date:
    """Parse a civil trading date, never compare an unnormalised date string."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    pieces = text.replace("/", "-").split("-")
    if (len(pieces) == 3 and len(pieces[0]) == 4
            and all(piece.isascii() and piece.isdigit() for piece in pieces)
            and all(len(piece) <= 2 for piece in pieces[1:])):
        try:
            return date(*(int(piece) for piece in pieces))
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        raise ValueError("invalid trade date %r; expected YYYY-MM-DD" % (value,)) from None


def bar_window(start: Any, end: Any, as_of: Any = None) -> tuple[str, str]:
    """Return ISO bounds; a supplied decision date is an inclusive ceiling."""
    first, last = parse_trade_date(start), parse_trade_date(end)
    if as_of is not None:
        last = min(last, parse_trade_date(as_of))
    return first.isoformat(), last.isoformat()


def load_symbol_history(
    symbol: str,
    start: str = "2016-10-31",
    end: str = "2100-01-01",
    adjust: str = "none",
    *,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """Load one symbol from the local warehouse, in cache-column format.

    qfq reads the forward-adjusted view; none reads raw daily_bars.  The
    returned volume is already in shares (never lots), so callers must write
    it with volume_scale=1.0.
    """
    mode = str(adjust or "none").lower()
    if mode not in {"none", "qfq"}:
        raise ValueError("adjust must be none or qfq, got %r" % (adjust,))
    if not db_ready() and con is None:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close",
                                     "volume", "amount", "pct_chg"])
    from workbench.core.hithink_api import to_thscode
    code = to_thscode(symbol)
    own = con is None
    if own:
        con = connect(read_only=True)
    try:
        table = "v_daily_qfq" if mode == "qfq" else "daily_bars"
        frame = con.execute(
            "SELECT trade_date AS date, open, high, low, close, volume, "
            "turnover AS amount FROM %s WHERE thscode = ? "
            "AND trade_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) "
            "ORDER BY trade_date" % table,
            [code, str(start), str(end)],
        ).fetchdf()
    finally:
        if own:
            con.close()
    if len(frame) == 0:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close",
                                     "volume", "amount", "pct_chg"])
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("open", "high", "low", "close", "volume", "amount"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    frame["pct_chg"] = (frame["close"].pct_change() * 100.0).fillna(0.0).round(4)
    return frame[["date", "open", "high", "low", "close", "volume", "amount",
                  "pct_chg"]].reset_index(drop=True)


ETF_SQL_FILTER = (
    "NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' "
    "OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')"
)
ETF = ETF_SQL_FILTER


def latest_trade_date(as_of: Optional[str] = None,
                      *, con: Optional[duckdb.DuckDBPyConnection] = None,
                      include_etf: bool = False) -> Optional[str]:
    cutoff = parse_trade_date(as_of).isoformat() if as_of is not None else None
    own = con is None
    if own:
        con = connect(read_only=True)
    try:
        etf_filter = "" if include_etf else " AND " + ETF
        if cutoff is not None:
            row = con.execute(
                "SELECT MAX(trade_date) FROM daily_bars WHERE trade_date <= CAST(? AS DATE)" + etf_filter,
                [cutoff],
            ).fetchall()
        else:
            row = con.execute("SELECT MAX(trade_date) FROM daily_bars WHERE 1=1" + etf_filter).fetchall()
        return str(row[0][0]) if row and row[0] and row[0][0] else None
    finally:
        if own:
            con.close()



def _day_value(value: Any) -> Optional[date]:
    """Parse a date/compact string to a date without raising."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    text = text[:10].replace("/", "-")
    if len(text) == 8 and text.isdigit():
        text = text[:4] + "-" + text[4:6] + "-" + text[6:8]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _local_now(now: Optional[datetime] = None) -> datetime:
    value = now or datetime.now()
    if value.tzinfo is not None:
        value = value.astimezone().replace(tzinfo=None)
    return value


def _weekday_previous(day: date, *, before_today: bool, cutoff: dtime) -> date:
    cursor = day - timedelta(days=1) if before_today else day
    while cursor.weekday() >= 5:
        cursor -= timedelta(days=1)
    return cursor


def expected_trade_date(
    now: Optional[datetime] = None,
    *,
    calendar_fetcher: Optional[Callable[[str, str], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Return the latest *completed* A-share session expected locally.

    V6.6.1: the official trading calendar is authoritative when available.
    Before 15:05 the current day's daily bar is not complete, so the expected
    date is the previous session.  If the calendar call fails we fall back to
    weekdays only and mark the source honestly in the returned payload.
    """
    current = _local_now(now)
    today = current.date()
    cutoff = dtime(15, 5)
    before_close = current.time() < cutoff
    days: List[date] = []
    source = "weekday_fallback"
    error = ""
    if calendar_fetcher is None:
        def calendar_fetcher(start_text: str, end_text: str) -> Iterable[str]:
            from workbench.core import hithink_api
            return hithink_api.trading_days(start_text, end_text)
    try:
        start = today - timedelta(days=45)
        end = today + timedelta(days=1)
        raw = calendar_fetcher(start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
        parsed = [_day_value(item) for item in (raw or [])]
        days = sorted({item for item in parsed if item is not None and item <= today})
        if days:
            source = "official_calendar"
    except Exception as exc:  # noqa: BLE001 - fallback must never break the page
        error = "%s: %s" % (type(exc).__name__, exc)
    if not days:
        cursor = today
        while cursor.weekday() >= 5:
            cursor -= timedelta(days=1)
        days = [cursor]
    if before_close:
        candidates = [item for item in days if item < today]
        expected = candidates[-1] if candidates else _weekday_previous(today, before_today=True, cutoff=cutoff)
        note = "盘中未收盘，今日 K 线不纳入；预期最新已完成交易日 %s" % expected.isoformat()
    else:
        expected = days[-1]
        note = "15:05 后按已完成日线口径；预期最新交易日 %s" % expected.isoformat()
    return {
        "expected": expected.isoformat(),
        "today": today.isoformat(),
        "before_close": before_close,
        "source": source,
        "note": note,
        "error": error,
    }


def trade_date_status(
    now: Optional[datetime] = None,
    *,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    calendar_fetcher: Optional[Callable[[str, str], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Compare the DuckDB A-share latest date with the expected session."""
    expected = expected_trade_date(now, calendar_fetcher=calendar_fetcher)
    latest: Optional[str] = None
    error = ""
    try:
        latest = latest_trade_date(con=con)
    except Exception as exc:  # noqa: BLE001 - missing/busy DB is a status, not a crash
        error = "%s: %s" % (type(exc).__name__, exc)
    stale = bool(expected.get("expected")) and (latest is None or latest < expected["expected"])
    message = ""
    if stale:
        message = "⚠️ 本地全市场底座最新日期为 %s，请先执行数据更新！" % (latest or "—")
    return {
        "latest": latest,
        "expected": expected.get("expected"),
        "stale": stale,
        "message": message,
        "today": expected.get("today"),
        "before_close": expected.get("before_close"),
        "source": expected.get("source"),
        "note": expected.get("note"),
        "error": error or expected.get("error") or "",
    }


def _liquid_symbols_for_fallback(
    *,
    con: duckdb.DuckDBPyConnection,
    before: Optional[str],
    target: str,
    limit: int,
) -> List[str]:
    rows = con.execute(
        "WITH dates AS ("
        "  SELECT DISTINCT trade_date FROM daily_bars "
        "  WHERE trade_date <= CAST(? AS DATE) ORDER BY trade_date DESC LIMIT 20"
        ") "
        "SELECT thscode, SUM(turnover) AS amt FROM daily_bars "
        "WHERE trade_date IN (SELECT trade_date FROM dates) AND " + ETF + " "
        "GROUP BY thscode ORDER BY amt DESC LIMIT ?",
        [target, int(limit)],
    ).fetchall()
    return [str(row[0]) for row in rows if row and row[0]]


def fill_missing_daily(
    target: str,
    *,
    before: Optional[str] = None,
    max_symbols: int = 1000,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    fetcher: Optional[Callable[..., Any]] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """Fill one missing A-share session for the liquid top N.

    This is an explicit fallback for the official dump's T+1 delay.  It only
    writes a bar when the source actually returned the requested date; it never
    forward-fills, estimates, or silently drops a symbol.
    """
    started = time.perf_counter()
    target_day = _day_value(target)
    if target_day is None:
        return {"ok": False, "error": "target date is invalid", "symbols": 0,
                "rows": 0, "errors": []}
    own = con is None
    if own:
        con = connect()
    if fetcher is None:
        from workbench.core.fetchers import pool as source_pool
        fetcher = source_pool.fetch_daily
    try:
        symbols = _liquid_symbols_for_fallback(
            con=con, before=before, target=target_day.isoformat(),
            limit=max(1, int(max_symbols)),
        )
        if not symbols:
            return {"ok": False, "error": "DuckDB 中没有可补齐的流动性股票",
                    "symbols": 0, "rows": 0, "errors": [], "target": target_day.isoformat()}
        start = (date.fromisoformat(before) + timedelta(days=1)).isoformat() if before else (
            target_day - timedelta(days=10)
        ).isoformat()
        errors: List[Dict[str, str]] = []
        records: List[Dict[str, Any]] = []
        done = 0

        def _one(thscode: str) -> Optional[Dict[str, Any]]:
            symbol = str(thscode).split(".")[0]
            try:
                frame, meta = fetcher(
                    symbol, start, target_day.isoformat(), "none",
                    require_last=target_day.isoformat(),
                )
                if frame is None or len(frame.index) == 0:
                    raise RuntimeError("empty frame")
                frame = frame.copy()
                frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
                hit = frame[frame["date"] == target_day.isoformat()]
                if hit.empty:
                    raise RuntimeError("requested date missing")
                row = hit.iloc[-1]
                volume_lots = float(row.get("volume") or 0.0)
                amount = row.get("amount")
                amount = float(amount) if pd.notna(amount) else 0.0
                return {
                    "thscode": str(thscode), "currency": "CNY", "interval": "1d",
                    "adjusted": "none", "date_ms": int(pd.Timestamp(target_day).value // 1_000_000),
                    "open_price": float(row["open"]), "high_price": float(row["high"]),
                    "low_price": float(row["low"]), "close_price": float(row["close"]),
                    "volume": volume_lots * 100.0, "turnover": amount,
                    "_source": str(getattr(meta, "source", "") or ""),
                }
            except Exception as exc:  # noqa: BLE001 - isolate one symbol
                errors.append({"symbol": symbol, "error": "%s: %s" % (type(exc).__name__, exc)})
                return None

        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = min(8, max(1, len(symbols)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="duckdb-fill") as pool:
            futures = [pool.submit(_one, code) for code in symbols]
            for future in as_completed(futures):
                item = future.result()
                done += 1
                if item is not None:
                    records.append(item)
                if progress is not None and (done == len(symbols) or done % 20 == 0):
                    progress("补齐 %s" % target_day.isoformat(), done, len(symbols))
        rows_written = 0
        if records:
            frame = pd.DataFrame(records).drop(columns=["_source"], errors="ignore")
            with tempfile.TemporaryDirectory(prefix="qb-fill-") as tmp:
                path = Path(tmp) / "fill.parquet"
                pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
                sync_daily(path, con=con)
                rows_written = len(records)
        try:
            _set_meta(con, "last_fallback_fill", {
                "at": _now(), "target": target_day.isoformat(),
                "symbols_requested": len(symbols), "rows_written": rows_written,
                "errors": len(errors),
            })
        except Exception:
            pass
        return {
            "ok": bool(records),
            "target": target_day.isoformat(),
            "symbols": len(symbols),
            "rows": rows_written,
            "errors": errors[:20],
            "error_count": len(errors),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
    finally:
        if own:
            con.close()


def sync_incremental(
    *,
    now: Optional[datetime] = None,
    max_symbols: int = 1000,
    progress: Optional[Callable[[str, int, int], None]] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    calendar_fetcher: Optional[Callable[[str, str], Iterable[str]]] = None,
    fetcher: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Refresh the A-share DuckDB baseline and, if needed, fill the last gap.

    The official daily-k-10d dump is authoritative but can lag by T+1.  The
    helper always tries it first; only when the local A-share max date is still
    behind the expected completed session does it fetch the liquid top N.
    """
    started = time.perf_counter()
    status_before = trade_date_status(now, con=con, calendar_fetcher=calendar_fetcher)
    before = status_before.get("latest")
    expected = status_before.get("expected")
    base = {
        "before": before,
        "expected": expected,
        "status_before": status_before,
        "dump": None,
        "dump_error": "",
        "fallback": None,
    }
    if before and expected and before >= expected:
        base.update({"ok": True, "after": before, "already_latest": True,
                     "elapsed_seconds": round(time.perf_counter() - started, 2)})
        return base
    if progress is not None:
        progress("下载并合并官方 10 日增量 dump", 0, 1)
    try:
        base["dump"] = sync_market(full=False, force_download=True)
    except Exception as exc:  # noqa: BLE001 - fallback is the point of this helper
        base["dump_error"] = "%s: %s" % (type(exc).__name__, exc)
    after_dump = latest_trade_date(con=con)
    base["after_dump"] = after_dump
    if (not after_dump or not expected or after_dump < expected):
        if progress is not None:
            progress("官方 dump 仍缺 %s，启动流动性前 1000 只兜底" % (expected or "最新"), 0, 1)
        base["fallback"] = fill_missing_daily(
            expected or after_dump or (now or datetime.now()).date().isoformat(),
            before=after_dump or before,
            max_symbols=max_symbols,
            con=con,
            fetcher=fetcher,
            progress=progress,
        )
    after = latest_trade_date(con=con)
    ok = bool(after and expected and after >= expected)
    base.update({
        "ok": ok,
        "after": after,
        "already_latest": False,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    })
    return base


def load_bars(
    symbols: Iterable[str],
    start: str,
    end: str,
    *,
    as_of: Optional[str] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """Read native (unadjusted) warehouse bars through the inclusive cutoff."""
    codes = sorted({str(s).strip() for s in symbols if str(s).strip()})
    columns = ["thscode", "trade_date", "open", "high", "low", "close", "volume", "turnover"]
    if not codes:
        return pd.DataFrame(columns=columns)
    first, cutoff = bar_window(start, end, as_of)
    own = con is None
    if own:
        con = connect(read_only=True)
    try:
        placeholders = ",".join("?" for _ in codes)
        return con.execute(
            "SELECT thscode, trade_date, open, high, low, close, volume, turnover "
            "FROM daily_bars WHERE thscode IN (%s) "
            "AND trade_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) "
            "ORDER BY thscode, trade_date" % placeholders,
            codes + [first, cutoff],
        ).df()
    finally:
        if own:
            con.close()


def scan_universe(
    as_of: Optional[str] = None,
    *,
    bb_window: int = 20,
    bb_k: float = 2.0,
    rsi_window: int = 14,
    rsi_prefilter: float = 40.0,
    min_turnover: float = 1e8,
    top_n: int = 1000,
    prefilter: bool = True,
    need_bars: Optional[int] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Any]:
    """Return the liquid universe plus optional SQL-prefiltered candidates.

    With prefilter=True the original Bollinger/RSI SQL filter is kept.  When
    it is false the query only applies liquidity and history-depth filters;
    the caller recomputes the exact strategy on those candidates.  need_bars
    widens the history window for strategies with a longer warmup (momentum).
    """
    own = con is None
    if own:
        con = connect(read_only=True)
    started = time.perf_counter()
    try:
        scan_date = latest_trade_date(as_of, con=con)
        if not scan_date:
            return {"ok": False, "error": "DuckDB 中没有日线数据", "candidates": [], "scanned": 0}
        bb_prev = max(1, int(bb_window) - 1)
        rsi_prev = max(1, int(rsi_window) - 1)
        history = max(1, int(need_bars or max(int(bb_window), int(rsi_window) + 1)))
        filters = ""
        if prefilter:
            filters = """
          AND ma IS NOT NULL AND sd IS NOT NULL AND sd > 0
          AND close < ma - ? * sd
          AND (
              CASE WHEN COALESCE(avg_gain, 0) + COALESCE(avg_loss, 0) <= 0 THEN 50.0
                   WHEN COALESCE(avg_loss, 0) <= 0 THEN 100.0
                   ELSE 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) END
          ) < ?"""
        sql = """
        WITH dates AS (
            SELECT DISTINCT trade_date FROM daily_bars
            WHERE trade_date <= CAST(? AS DATE) AND adjusted = 'none'
              AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')
            ORDER BY trade_date DESC LIMIT {history}
        ),
        liq AS (
            SELECT thscode, AVG(turnover) AS avg_turnover, COUNT(*) AS n
            FROM daily_bars
            WHERE trade_date IN (SELECT trade_date FROM dates) AND adjusted = 'none'
              AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')
            GROUP BY thscode
            HAVING COUNT(*) = COUNT(DISTINCT trade_date) AND COUNT(*) >= 15 AND AVG(turnover) >= ?
            ORDER BY avg_turnover DESC, thscode LIMIT ?
        ),
        bars AS (
            SELECT b.thscode, b.trade_date, b.close, b.turnover,
                   ROW_NUMBER() OVER (PARTITION BY b.thscode ORDER BY b.trade_date) AS rn
            FROM daily_bars b JOIN liq USING (thscode)
            WHERE b.trade_date IN (SELECT trade_date FROM dates) AND b.adjusted = 'none'
        ),
        calc AS (
            SELECT *,
                   AVG(close) OVER (PARTITION BY thscode ORDER BY trade_date
                                    ROWS BETWEEN {bb} PRECEDING AND CURRENT ROW) AS ma,
                   STDDEV_POP(close) OVER (PARTITION BY thscode ORDER BY trade_date
                                    ROWS BETWEEN {bb} PRECEDING AND CURRENT ROW) AS sd,
                   close - LAG(close) OVER (PARTITION BY thscode ORDER BY trade_date) AS chg
            FROM bars
        ),
        rsi AS (
            SELECT *,
                   AVG(GREATEST(chg, 0)) OVER (PARTITION BY thscode ORDER BY trade_date
                                    ROWS BETWEEN {rsi} PRECEDING AND CURRENT ROW) AS avg_gain,
                   AVG(GREATEST(-chg, 0)) OVER (PARTITION BY thscode ORDER BY trade_date
                                    ROWS BETWEEN {rsi} PRECEDING AND CURRENT ROW) AS avg_loss,
                   MAX(rn) OVER (PARTITION BY thscode) AS max_rn
            FROM calc
        )
        SELECT thscode, trade_date, close, turnover, ma, sd, avg_gain, avg_loss, max_rn
        FROM rsi
        WHERE rn = max_rn AND trade_date = (SELECT MAX(trade_date) FROM dates)
          AND max_rn >= {history}{filters}
        ORDER BY thscode
        """.format(bb=bb_prev, rsi=rsi_prev, history=history, filters=filters)
        sql_params: list = [scan_date, float(min_turnover), int(top_n)]
        if prefilter:
            sql_params.extend([float(bb_k), float(rsi_prefilter)])
        candidates = con.execute(sql, sql_params).df()
        universe = int(con.execute("""
            WITH dates AS (
                SELECT DISTINCT trade_date FROM daily_bars
                WHERE trade_date <= CAST(? AS DATE) AND adjusted = 'none'
                  AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')
                ORDER BY trade_date DESC LIMIT 20
            )
            SELECT COUNT(*) FROM (
                SELECT thscode FROM daily_bars WHERE trade_date IN (SELECT trade_date FROM dates)
                  AND adjusted = 'none'
                  AND NOT (thscode LIKE '5%.SH' OR thscode LIKE '15%.SZ' OR thscode LIKE '16%.SZ' OR thscode LIKE '18%.SZ')
                GROUP BY thscode HAVING COUNT(*) = COUNT(DISTINCT trade_date)
                    AND COUNT(*) >= 15 AND AVG(turnover) >= ?
                ORDER BY AVG(turnover) DESC LIMIT ?
            )
        """, [scan_date, float(min_turnover), int(top_n)]).fetchall()[0][0])
        db_symbols = int(con.execute(
            "SELECT COUNT(DISTINCT thscode) FROM daily_bars WHERE trade_date <= CAST(? AS DATE) AND " + ETF,
            [scan_date],
        ).fetchone()[0])
        return {
            "ok": True, "scan_date": scan_date, "db_symbols": db_symbols,
            "universe": universe, "top_n": int(top_n),
            "min_turnover": float(min_turnover),
            "candidates": candidates.to_dict("records"),
            "prefilter": bool(prefilter),
            "need_bars": history,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    finally:
        if own:
            con.close()


def strong_stocks(
    as_of: Optional[str] = None,
    *,
    threshold_pct: float = 5.0,
    limit: int = 300,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Any]:
    """Latest-day gainers used to count concept strength."""
    own = con is None
    if own:
        con = connect(read_only=True)
    try:
        day = latest_trade_date(as_of, con=con)
        if not day:
            return {"trade_date": None, "rows": []}
        rows = con.execute("""
            WITH dates AS (
                SELECT DISTINCT trade_date FROM daily_bars
                WHERE trade_date <= CAST(? AS DATE) ORDER BY trade_date DESC LIMIT 2
            ),
            bars AS (
                SELECT thscode, trade_date, close, turnover,
                       LAG(close) OVER (PARTITION BY thscode ORDER BY trade_date) AS prev_close
                FROM daily_bars WHERE trade_date IN (SELECT trade_date FROM dates)
            )
            SELECT thscode, close, prev_close,
                   CASE WHEN prev_close > 0 THEN close / prev_close - 1 ELSE NULL END AS pct
            FROM bars
            WHERE trade_date = (SELECT MAX(trade_date) FROM dates) AND prev_close > 0
              AND close / prev_close - 1 >= ?
            ORDER BY pct DESC, thscode LIMIT ?
        """, [day, float(threshold_pct) / 100.0, int(limit)]).df()
        return {"trade_date": day, "rows": rows.to_dict("records")}
    finally:
        if own:
            con.close()


def db_stats(*, con: Optional[duckdb.DuckDBPyConnection] = None,
             as_of: Optional[str] = None) -> Dict[str, Any]:
    """Summarise stored rows, optionally through a trading day (not a data vintage)."""
    cutoff = parse_trade_date(as_of).isoformat() if as_of is not None else None
    if not db_ready() and con is None:
        return {"path": str(DB_PATH), "rows": 0, "symbols": 0,
                "first_date": None, "last_date": None, "size_mb": 0.0,
                "wal_bytes": _wal_bytes(), "meta": {}}
    own = con is None
    if own:
        con = connect(read_only=True)
    try:
        sql = """
            SELECT COUNT(*) AS rows, COUNT(DISTINCT thscode) AS symbols,
                   MIN(trade_date) AS first_date, MAX(trade_date) AS last_date
            FROM daily_bars
        """
        if cutoff is not None:
            sql += " WHERE trade_date <= CAST(? AS DATE)"
        rows = con.execute(sql, [cutoff] if cutoff is not None else []).fetchall()
        row = rows[0] if rows else (0, 0, None, None)
        meta = {str(k): str(v) for k, v in con.execute("SELECT key,value FROM meta").fetchall()}
        return {
            "path": str(DB_PATH), "rows": int(row[0] or 0), "symbols": int(row[1] or 0),
            "first_date": str(row[2]) if row[2] else None,
            "last_date": str(row[3]) if row[3] else None,
            "size_mb": round(DB_PATH.stat().st_size / 1024 / 1024, 1) if DB_PATH.is_file() else 0.0,
            "wal_bytes": _wal_bytes(),
            "meta": meta,
        }
    finally:
        if own:
            con.close()


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Sync Fuyao market dumps into DuckDB")
    parser.add_argument("--full", action="store_true", help="download + sync 10-year daily K")
    parser.add_argument("--incremental", action="store_true", help="download + sync recent 10 trading days")
    parser.add_argument("--factors", action="store_true", help="download + sync adjustment factors")
    parser.add_argument("--daily-file", default="", help="ingest an existing daily Parquet file")
    parser.add_argument("--factor-file", default="", help="ingest an existing factor Parquet file")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--vacuum", action="store_true", help="CHECKPOINT + VACUUM + ANALYZE")
    args = parser.parse_args(argv)
    if args.stats:
        print(json.dumps(db_stats(), ensure_ascii=False, indent=2))
        return 0
    if args.checkpoint:
        print(json.dumps(checkpoint(), ensure_ascii=False, indent=2))
        return 0
    if args.vacuum:
        print(json.dumps(vacuum_database(), ensure_ascii=False, indent=2))
        return 0
    if args.daily_file:
        print(json.dumps(sync_daily(Path(args.daily_file)), ensure_ascii=False, indent=2))
        return 0
    if args.factor_file:
        print(json.dumps(sync_adjustment_factors(Path(args.factor_file)), ensure_ascii=False, indent=2))
        return 0
    if args.factors:
        dl = download_dump("adjustment-factors")
        print(json.dumps(sync_adjustment_factors(Path(dl["path"])), ensure_ascii=False, indent=2))
        return 0
    if args.full or args.incremental:
        result = sync_market(full=bool(args.full))
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
