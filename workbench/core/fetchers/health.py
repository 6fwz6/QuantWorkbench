# -*- coding: utf-8 -*-
"""Persistent health snapshots and the unified data-source error log."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import logging_paths

ERROR_DIR, HEALTH_PATH = logging_paths()

_LOCK = threading.Lock()


def configure_paths(*, error_dir: Optional[Path] = None,
                    health_path: Optional[Path] = None) -> None:
    """Used by tests and by a portable build with a different report root."""
    global ERROR_DIR, HEALTH_PATH
    if error_dir is not None:
        ERROR_DIR = Path(error_dir)
    if health_path is not None:
        HEALTH_PATH = Path(health_path)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _load() -> Dict[str, Any]:
    try:
        payload = json.loads(HEALTH_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    payload.setdefault("version", 1)
    payload.setdefault("sources", {})
    payload.setdefault("last_success", {})
    return payload


def _write(payload: Dict[str, Any]) -> None:
    try:
        HEALTH_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HEALTH_PATH.with_name(HEALTH_PATH.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        os.replace(tmp, HEALTH_PATH)
    except OSError:
        # Health telemetry must never break a data fetch or a unit test.
        pass


def _log_failure(kind: str, source: str, symbol: str, elapsed_ms: int,
                 error: str) -> Path:
    try:
        ERROR_DIR.mkdir(parents=True, exist_ok=True)
        path = ERROR_DIR / (datetime.now().strftime("%Y-%m-%d") + ".log")
        line = "%s kind=%s source=%s symbol=%s elapsed_ms=%d error=%s\n" % (
            _now(), kind, source, symbol or "-", int(elapsed_ms),
            str(error or "").replace("\n", " ")[:1200],
        )
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return path
    except OSError:
        return ERROR_DIR / (datetime.now().strftime("%Y-%m-%d") + ".log")


def record_attempt(*, kind: str, source: str, label: str, ok: bool,
                   elapsed_ms: int, symbol: str = "", error: str = "",
                   skipped: bool = False) -> Dict[str, Any]:
    """Record one call, update the last-success pointer, and log failures."""
    status = "skipped" if skipped else ("ok" if ok else "failed")
    at = _now()
    with _LOCK:
        payload = _load()
        bucket = payload["sources"].setdefault(kind, {})
        item = bucket.get(source) if isinstance(bucket.get(source), dict) else {}
        item.update({
            "source": source,
            "label": label,
            "status": status,
            "elapsed_ms": int(elapsed_ms),
            "symbol": symbol,
            "at": at,
            "error": "" if ok else str(error or "")[:1200],
            "success_count": int(item.get("success_count") or 0) + (1 if ok else 0),
            "failure_count": int(item.get("failure_count") or 0) + (0 if (ok or skipped) else 1),
        })
        bucket[source] = item
        if ok:
            payload["last_success"][kind] = source
        payload["updated_at"] = at
        _write(payload)
    if not ok and not skipped:
        _log_failure(kind, source, symbol, elapsed_ms, error)
    return payload


def reset_source(kind: str, source: str) -> None:
    """Forget one source's telemetry (used when the official key is cleared)."""
    with _LOCK:
        payload = _load()
        bucket = payload["sources"].get(kind)
        if isinstance(bucket, dict):
            bucket.pop(source, None)
        if (payload.get("last_success") or {}).get(kind) == source:
            payload["last_success"].pop(kind, None)
        payload["updated_at"] = _now()
        _write(payload)


def snapshot() -> Dict[str, Any]:
    with _LOCK:
        return _load()


def last_success(kind: str) -> str:
    return str((_load().get("last_success") or {}).get(kind) or "")
