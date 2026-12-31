"""Local, transactional one-use control for WFA hold-out evaluations.

A committed reservation consumes an inclusive symbol/date interval before the
engine runs. An evaluation failure or a crash does not make it virgin again.
This is a research-process control, not a security boundary against an owner
with access to the raw history or permission to replace the local database.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4

FILENAME = "holdout_access.sqlite3"
_LEGACY_NAME = re.compile(r"[0-9a-f]{12}\.json")
_SYMBOL = re.compile(r"(?:SH|SZ|BJ)?([0-9]{6})(?:\.(?:SH|SZ|BJ|SS|XSHG|XSHE|XBSE))?")


def symbol_key(symbol: Any) -> str:
    """Unify bare and common qualified forms of the same domestic code."""
    text = str(symbol or "").strip().upper()
    match = _SYMBOL.fullmatch(text)
    return match.group(1) if match else text


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _bounds(start: Any, end: Any) -> tuple[str, str]:
    first, last = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if first > last:
        raise ValueError("holdout start is after end")
    return first.isoformat(), last.isoformat()


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS access_events (
        seq INTEGER PRIMARY KEY, request_id TEXT NOT NULL, action TEXT NOT NULL,
        symbol TEXT NOT NULL, start_day TEXT NOT NULL, end_day TEXT NOT NULL,
        at TEXT NOT NULL, report_hash TEXT NOT NULL, data_fingerprint TEXT NOT NULL,
        details TEXT NOT NULL, UNIQUE(request_id, action)
    )""",
    "CREATE INDEX IF NOT EXISTS by_interval ON access_events(symbol, action, start_day, end_day)",
    """CREATE TABLE IF NOT EXISTS development_intervals (
        seq INTEGER PRIMARY KEY, request_id TEXT NOT NULL, symbol TEXT NOT NULL,
        start_day TEXT NOT NULL, end_day TEXT NOT NULL, role TEXT NOT NULL,
        window INTEGER NOT NULL, at TEXT NOT NULL, report_hash TEXT NOT NULL,
        UNIQUE(request_id, window, role)
    )""",
    "CREATE INDEX IF NOT EXISTS development_by_interval ON development_intervals(symbol, start_day, end_day)",
)


def _connect(root: Path) -> sqlite3.Connection:
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / FILENAME, timeout=10.0)
    db.row_factory = sqlite3.Row
    return db


def _append(db: sqlite3.Connection, request_id: str, action: str, symbol: str,
            start: str, end: str, at: str, report_hash: str, fingerprint: str,
            details: Mapping[str, Any]) -> None:
    db.execute(
        """INSERT INTO access_events(request_id,action,symbol,start_day,end_day,at,
                  report_hash,data_fingerprint,details) VALUES(?,?,?,?,?,?,?,?,?)""",
        (request_id, action, symbol, start, end, at, report_hash, fingerprint,
         json.dumps(details, ensure_ascii=False, sort_keys=True, allow_nan=False)),
    )


def _legacy_accesses(root: Path) -> Iterator[dict[str, Any]]:
    # An unreadable legacy-shaped report cannot establish that an interval is new.
    for path in sorted(root.glob("*.json")):
        if not _LEGACY_NAME.fullmatch(path.name):
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("schema_version") != "v7.2.0":
            continue
        holdout = report.get("holdout") or {}
        if holdout.get("status") != "ok":
            continue
        first, last = _bounds(holdout.get("start"), holdout.get("end"))
        symbol = symbol_key(report.get("symbol"))
        if not symbol:
            raise ValueError("legacy holdout has no symbol")
        yield {"request_id": "legacy-" + path.stem, "state": "legacy_opened", "symbol": symbol,
               "start": first, "end": last, "report_hash": path.stem,
               "first_access_at": str(holdout.get("used_at") or report.get("generated_at") or "")}


def _prepare(db: sqlite3.Connection, root: Path) -> None:
    for statement in _SCHEMA:
        db.execute(statement)
    if db.execute("SELECT 1 FROM meta WHERE key='legacy_v72_imported'").fetchone():
        return
    for old in _legacy_accesses(root):
        _append(db, old["request_id"], old["state"], old["symbol"], old["start"], old["end"],
                old["first_access_at"] or _now(), old["report_hash"], "",
                {"source": old["report_hash"] + ".json"})
    db.execute("INSERT INTO meta(key,value) VALUES('legacy_v72_imported',?)", (_now(),))


def _consumed(db: sqlite3.Connection, key: str, first: str, last: str) -> list[dict[str, Any]]:
    rows = db.execute(
        """SELECT old.request_id, old.start_day AS start, old.end_day AS end,
                  old.at AS first_access_at, old.report_hash,
                  COALESCE((SELECT close.action FROM access_events close
                            WHERE close.request_id=old.request_id
                            AND close.action IN ('opened','failed')),
                           old.action) AS state
           FROM access_events old
           WHERE old.symbol=? AND old.action IN ('reserved','legacy_opened')
             AND old.start_day<=? AND old.end_day>=?
           ORDER BY old.seq""", (key, last, first),
    ).fetchall()
    return [dict(row) for row in rows]


def _research_matches(consumed: Sequence[Mapping[str, Any]],
                      intervals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for old in consumed:
        overlaps = []
        for interval in intervals:
            start = max(old["start"], interval["start"])
            end = min(old["end"], interval["end"])
            if start <= end:
                overlaps.append({**interval, "start": start, "end": end})
        if overlaps:
            result.append({**old, "overlaps": overlaps})
    return result


def _research_conflicts(db: sqlite3.Connection, key: str,
                        intervals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not intervals:
        return []
    first = min(x["start"] for x in intervals)
    last = max(x["end"] for x in intervals)
    return _research_matches(_consumed(db, key, first, last), intervals)


def research_conflicts(directory: Path, *, symbol: str,
                       intervals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Check planned research coverage without reserving any data."""
    if not intervals:
        return []
    root = Path(directory)
    key = symbol_key(symbol)
    if not key:
        raise ValueError("research symbol is missing")
    db_path = root / FILENAME
    if not db_path.exists():
        legacy = [{field: value for field, value in old.items() if field != "symbol"}
                  for old in _legacy_accesses(root) if old["symbol"] == key]
        if not db_path.exists():
            return _research_matches(legacy, intervals)
    with closing(_connect(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _prepare(db, root)
        return _research_conflicts(db, key, intervals)


def record_research(directory: Path, *, symbol: str, report_hash: str,
                    intervals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Register planned development before execution; failures do not erase exposure."""
    root = Path(directory)
    key = symbol_key(symbol)
    if not key or not intervals:
        raise ValueError("research symbol and coverage are required")
    request_id = uuid4().hex
    with closing(_connect(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _prepare(db, root)
        conflicts = _research_conflicts(db, key, intervals)
        at = _now()
        db.executemany(
            """INSERT INTO development_intervals(request_id,symbol,start_day,end_day,role,window,at,report_hash)
               VALUES(?,?,?,?,?,?,?,?)""",
            [(request_id, key, *_bounds(covered["start"], covered["end"]), covered["role"],
              int(covered["window"]), at, report_hash) for covered in intervals],
        )
    return {"request_id": request_id, "registered_at": at,
            "intervals": len(intervals), "conflicts": conflicts}


def _development_conflicts(db: sqlite3.Connection, key: str, first: str, last: str) -> list[dict[str, Any]]:
    rows = db.execute(
        """SELECT request_id, start_day, end_day, role, window, at, report_hash
           FROM development_intervals WHERE symbol=? AND start_day<=? AND end_day>=?
           ORDER BY seq""", (key, last, first),
    )
    by_request: dict[str, Any] = {}
    for row in rows:
        entry = by_request.setdefault(row["request_id"], {"request_id": row["request_id"],
            "registered_at": row["at"], "report_hash": row["report_hash"], "overlaps": []})
        entry["overlaps"].append({"window": row["window"], "role": row["role"],
            "start": max(first, row["start_day"]), "end": min(last, row["end_day"])})
    return list(by_request.values())


def reserve(directory: Path, *, symbol: str, start: str, end: str, report_hash: str,
            data_fingerprint: str, frozen_spec: Mapping[str, Any],
            research_intervals: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Commit a reservation or an overlap denial, returning metadata only."""
    root = Path(directory)
    key = symbol_key(symbol)
    if not key:
        raise ValueError("holdout symbol is missing")
    first, last = _bounds(start, end)
    request_id = uuid4().hex
    attempt_hash = hashlib.sha1((report_hash + "|" + request_id).encode("ascii")).hexdigest()[:12]
    with closing(_connect(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _prepare(db, root)
        at = _now()
        conflicts = _consumed(db, key, first, last)
        research = _research_conflicts(db, key, research_intervals)
        development = _development_conflicts(db, key, first, last)
        action = "denied" if conflicts or research or development else "reserved"
        _append(db, request_id, action, key, first, last, at, attempt_hash, data_fingerprint,
                {"config_hash": report_hash, "frozen_spec": dict(frozen_spec),
                 "blocked_by": [row["request_id"] for row in conflicts],
                 "research_blocked_by": [row["request_id"] for row in research],
                 "development_blocked_by": [row["request_id"] for row in development]})
    return {"state": action, "request_id": request_id, "report_hash": attempt_hash,
            "symbol": key, "start": first,
            "end": last, "requested_at": at, "last_access_at": at,
            "first_access_at": conflicts[0]["first_access_at"] if conflicts else (
                at if action == "reserved" else None),
            "conflicts": conflicts, "research_conflicts": research, "development_conflicts": development}


def finish(directory: Path, request_id: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Append (never update) the terminal outcome; a crash leaves reserved."""
    with closing(_connect(Path(directory))) as db, db:
        db.execute("BEGIN IMMEDIATE")
        opened = db.execute("SELECT * FROM access_events WHERE request_id=? AND action='reserved'",
                            (request_id,)).fetchone()
        terminal = db.execute("SELECT 1 FROM access_events WHERE request_id=? AND action IN ('opened','failed')",
                              (request_id,)).fetchone()
        if opened is None or terminal:
            raise ValueError("holdout reservation does not exist or is already final")
        action = "opened" if result.get("status") == "ok" else "failed"
        at = _now()
        _append(db, request_id, action, opened["symbol"], opened["start_day"], opened["end_day"], at,
                opened["report_hash"], opened["data_fingerprint"], {"result": dict(result)})
    return {"state": action, "completed_at": at, "last_access_at": at}


def history(directory: Path, symbol: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return visible audit receipts; do not expose the archived metric payload."""
    path = Path(directory) / FILENAME
    if not path.exists():
        return []
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT request_id, action AS state, symbol, start_day AS start,
                      end_day AS end, at, report_hash, data_fingerprint
               FROM access_events WHERE symbol=? ORDER BY seq DESC LIMIT ?""",
            (symbol_key(symbol), min(max(int(limit), 1), 250)),
        )
        return [dict(row) for row in rows]
