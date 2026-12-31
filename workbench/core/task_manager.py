# -*- coding: utf-8 -*-
"""QuantWorkbench V8.4 - persistent, process-backed task manager.

The manager process is the ONLY writer of the SQLite queue.  Each task runs in
its own short-lived child process (Windows spawn) that receives a JSON spec on
stdin and streams JSON-lines events on stdout.  Handlers are a closed
whitelist: only names resolved from handler_modules (or explicit
register_handler calls) can be submitted; no shell, no eval, no executable
path and no arbitrary module/function name ever enters a task.

Private per task storage (never a global path)::

    <root_dir>/tasks/<32 hex task_id>/
        result.json
        commit.ack
        cancel.flag
        heartbeat
        checkpoints/cp-0001.json

Cancellation is a gate file plus a hard kill after a grace period.  A business
handler must perform irreversible side effects inside ctx.commit_boundary()
only; afterwards cancellation can no longer claim the task was aborted.
Process anomalies converge to 'lost' - this module never retries and never
claims generic resume of a partially executed handler.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA_VERSION = 1
TASK_ID_RE = re.compile(r"^[0-9a-f]{32}$")
HANDLER_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
STATUS_TIMED_OUT = "timed_out"
STATUS_LOST = "lost"
TERMINAL_STATUSES = (
    STATUS_SUCCEEDED,
    STATUS_FAILED,
    STATUS_CANCELLED,
    STATUS_TIMED_OUT,
    STATUS_LOST,
)
COMMIT_NONE = "none"
COMMIT_COMMITTED = "committed"
COMMIT_UNKNOWN = "unknown"

DEFAULT_TIMEOUT_S = 300.0
MAX_TIMEOUT_S = 86400.0
MAX_PARAMS_BYTES = 64 * 1024
MAX_LOGS_PER_TASK = 500
MAX_CHECKPOINTS_PER_TASK = 50
MAX_CHECKPOINT_BYTES = 1024 * 1024
STDERR_TAIL_BYTES = 4096
HARD_KILL_AFTER_S = 2.0
PROGRESS_THROTTLE_S = 0.05

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

_WORKER_BOOTSTRAP = (
    "import sys;"
    "sys.path.insert(0, sys.argv[1]);"
    "from workbench.core.task_manager import worker_main as _w;"
    "raise SystemExit(_w(sys.argv[2:]))"
)

_HANDLERS: Dict[str, Callable[..., Any]] = {}
_HANDLERS_LOCK = threading.RLock()

_MANAGERS: Dict[str, "TaskManager"] = {}
_MANAGERS_LOCK = threading.RLock()


# --------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------
class TaskManagerError(Exception):
    """Base class for task-manager failures."""


class TaskRejected(TaskManagerError):
    """A submission was refused before it was queued."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = str(code)
        self.message = str(message or code)
        super().__init__("%s: %s" % (self.code, self.message))


class TaskCancelled(Exception):
    """Raised inside a handler when the cancellation gate is observed."""


# --------------------------------------------------------------------------
# handler registry (callables never travel; only names cross the process line)
# --------------------------------------------------------------------------
def register_handler(name: str, fn: Callable[..., Any], *, replace: bool = False) -> None:
    if not isinstance(name, str) or not HANDLER_NAME_RE.match(name) or len(name) > 64:
        raise ValueError("invalid handler name: %r" % (name,))
    if not callable(fn):
        raise TypeError("handler must be callable")
    with _HANDLERS_LOCK:
        if name in _HANDLERS and not replace:
            raise ValueError("handler already registered: %s" % (name,))
        _HANDLERS[name] = fn


def unregister_handler(name: str) -> bool:
    with _HANDLERS_LOCK:
        return _HANDLERS.pop(name, None) is not None


def registered_handlers() -> Tuple[str, ...]:
    with _HANDLERS_LOCK:
        return tuple(sorted(_HANDLERS))


def _resolve_handlers(
    modules: Tuple[str, ...] | List[str],
    *,
    include_test: bool,
    strict: bool = True,
) -> Dict[str, Callable[..., Any]]:
    resolved: Dict[str, Callable[..., Any]] = dict(_HANDLERS)
    for module_name in modules or ():
        if not isinstance(module_name, str) or not MODULE_NAME_RE.match(module_name):
            raise ValueError("invalid handler module name: %r" % (module_name,))
        if module_name in ("os", "sys", "subprocess", "importlib", "builtins"):
            raise ValueError("handler module not allowed: %s" % (module_name,))
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - reported to the integrator
            if strict:
                raise ValueError("cannot import handler module %s: %s: %s"
                                 % (module_name, type(exc).__name__, exc)) from exc
            continue
        table = getattr(module, "HANDLERS", None)
        if isinstance(table, dict):
            for name, fn in table.items():
                if not isinstance(name, str) or not HANDLER_NAME_RE.match(name):
                    raise ValueError("%s exports invalid handler name %r" % (module_name, name))
                if not callable(fn):
                    raise ValueError("%s handler %s is not callable" % (module_name, name))
                resolved[name] = fn
    if include_test:
        resolved.update(_test_handlers())
    return resolved


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(tmp), str(path))


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number:  # NaN
        return 0.0
    return 0.0 if number < 0.0 else (1.0 if number > 1.0 else number)


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _pid_alive(pid: Optional[int]) -> bool:
    """Best-effort liveness check that never raises (Windows + POSIX)."""
    if not pid or int(pid) <= 0:
        return False
    pid = int(pid)
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            handle = kernel32.OpenProcess(0x1000, 0, pid)  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = ctypes.c_uint32(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True  # cannot tell - do not declare it dead
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001 - conservative: assume alive
            return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _last_lines(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    return text[-limit:]


# --------------------------------------------------------------------------
# read models (stable attribute names for the UI integration)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskView:
    id: str
    handler: str
    status: str
    progress: float
    progress_message: Optional[str]
    owner: str
    priority: int
    submitted_at: float
    started_at: Optional[float]
    finished_at: Optional[float]
    worker_pid: Optional[int]
    timeout_s: float
    cancel_requested: bool
    commit_state: str
    error_code: Optional[str]
    error_message: Optional[str]
    result_bytes: Optional[int]
    result_path: Optional[str]
    result_sha256: Optional[str]
    result_pruned: bool
    schema_version: int = SCHEMA_VERSION

    @property
    def resume_supported(self) -> bool:
        return False

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def has_result(self) -> bool:
        return self.result_bytes is not None or self.result_path is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "handler": self.handler,
            "status": self.status,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "owner": self.owner,
            "priority": self.priority,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "worker_pid": self.worker_pid,
            "timeout_s": self.timeout_s,
            "cancel_requested": self.cancel_requested,
            "commit_state": self.commit_state,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "result_bytes": self.result_bytes,
            "result_path": self.result_path,
            "result_sha256": self.result_sha256,
            "result_pruned": self.result_pruned,
            "has_result": self.has_result,
            "resume_supported": False,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class LogEntry:
    seq: int
    ts: float
    level: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {"seq": self.seq, "ts": self.ts, "level": self.level, "message": self.message}


@dataclass(frozen=True)
class ResultView:
    task_id: str
    status: str
    value: Any
    payload_path: Optional[str]
    bytes: Optional[int]
    sha256: Optional[str]
    pruned: bool
    truncated: bool
    commit_state: str
    error_code: Optional[str]
    error_message: Optional[str]

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCEEDED and not self.pruned

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "value": self.value,
            "payload_path": self.payload_path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "pruned": self.pruned,
            "truncated": self.truncated,
            "commit_state": self.commit_state,
            "ok": self.ok,
        }


# --------------------------------------------------------------------------
# handler-facing context (used by the worker process and by run_inline)
# --------------------------------------------------------------------------
class TaskContext:
    """Explicit, minimal surface a business handler may rely on."""

    def __init__(
        self,
        task_id: str,
        run_dir: Path,
        emit: Callable[[Dict[str, Any]], None],
        gate: Callable[[], bool],
        deadline_at: float,
    ) -> None:
        self.task_id = task_id
        self.run_dir = Path(run_dir)
        self._emit = emit
        self._gate = gate
        self._deadline_at = float(deadline_at)
        self._commit_state = COMMIT_NONE
        self._commit_path = self.run_dir / "commit.ack"
        self._checkpoint_seq = 0
        self._last_progress_at = 0.0

    @property
    def commit_state(self) -> str:
        return self._commit_state

    @property
    def deadline_s(self) -> float:
        return max(0.0, self._deadline_at - time.monotonic())

    @property
    def cancelled(self) -> bool:
        if self._commit_state == COMMIT_COMMITTED:
            return False  # commit wins; a late cancel cannot abort the task
        return bool(self._gate())

    def report(self, progress: float, message: str = "") -> None:
        value = _clamp01(progress)
        now = time.monotonic()
        if now - self._last_progress_at < PROGRESS_THROTTLE_S and value < 1.0:
            return
        self._last_progress_at = now
        self._emit({"v": 1, "task_id": self.task_id, "type": "progress",
                    "progress": value, "message": str(message or "")[:2000]})

    progress = report

    def log(self, message: str, level: str = "info") -> None:
        level = level if level in ("debug", "info", "warn", "error") else "info"
        self._emit({"v": 1, "task_id": self.task_id, "type": "log",
                    "level": level, "message": str(message)[:4000]})

    def check_cancel(self) -> None:
        if self._commit_state == COMMIT_COMMITTED:
            return
        if self._gate():
            raise TaskCancelled("cancellation requested")

    raise_if_cancelled = check_cancel

    @contextlib.contextmanager
    def commit_boundary(self, label: str = ""):
        self.check_cancel()
        payload = {"task_id": self.task_id, "pid": os.getpid(),
                   "label": str(label)[:200], "ts": time.time()}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            fd = os.open(str(self._commit_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise TaskManagerError("competing commit ack for %s" % (self.task_id,)) from exc
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._commit_state = COMMIT_COMMITTED
        self._emit({"v": 1, "task_id": self.task_id, "type": "commit",
                    "state": COMMIT_COMMITTED, "label": str(label)[:200]})
        yield self

    commit = commit_boundary

    def commit_checkpoint(self, payload: Dict[str, Any]) -> Path:
        if not isinstance(payload, dict):
            raise TypeError("checkpoint payload must be a dict")
        self._checkpoint_seq += 1
        seq = self._checkpoint_seq
        data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        if len(data) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint larger than %d bytes" % (MAX_CHECKPOINT_BYTES,))
        path = self.run_dir / "checkpoints" / ("cp-%04d.json" % seq)
        _atomic_write_bytes(path, data)
        self._emit({"v": 1, "task_id": self.task_id, "type": "checkpoint", "seq": seq,
                    "path": str(path), "bytes": len(data), "sha256": _sha256(data)})
        return path

    checkpoint = commit_checkpoint


# --------------------------------------------------------------------------
# manager
# --------------------------------------------------------------------------
class _WorkerConn:
    def __init__(self, task_id: str, token: str, proc: Any,
                 started_at: float, timeout_s: float) -> None:
        self.task_id = task_id
        self.token = token
        self.proc = proc
        self.started_at = float(started_at)
        self.timeout_s = float(timeout_s)
        self.events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self.stderr = bytearray()
        self.eof = False
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[Dict[str, Any]] = None
        self.done: Optional[Dict[str, Any]] = None
        self.commit_acked = False
        self.cancel_late = False
        self.reason: Optional[str] = None
        self.hard_deadline: Optional[float] = None
        self.terminated_at: Optional[float] = None
        self.reader: Optional[threading.Thread] = None
        self.err_reader: Optional[threading.Thread] = None


class TaskManager:
    """Persistent queue with white-listed, process-isolated handlers."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        root_dir: Optional[str | Path] = None,
        handler_modules: Tuple[str, ...] | List[str] | str = (),
        max_concurrent: int = 2,
        max_queue: int = 64,
        max_results: int = 200,
        max_result_bytes: int = 8 * 1024 * 1024,
        inline_result_limit: int = 16384,
        lease_seconds: float = 30.0,
        cancel_grace_seconds: float = 5.0,
        commit_grace_seconds: float = 30.0,
        poll_interval: float = 0.05,
        allow_test_handlers: bool = False,
        project_root: Optional[str | Path] = None,
        executable: Optional[str] = None,
    ) -> None:
        if int(max_concurrent) < 1:
            raise ValueError("max_concurrent must be >= 1")
        if int(max_queue) < 1:
            raise ValueError("max_queue must be >= 1")
        if int(max_results) < 1:
            raise ValueError("max_results must be >= 1")
        if float(cancel_grace_seconds) < 0 or float(commit_grace_seconds) < 0:
            raise ValueError("grace values must be >= 0")
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.root_dir = (Path(root_dir).resolve() if root_dir is not None
                         else self.db_path.parent / (self.db_path.stem + "_runs"))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_concurrent = int(max_concurrent)
        self.max_queue = int(max_queue)
        self.max_results = int(max_results)
        self.max_result_bytes = int(max_result_bytes)
        self.inline_result_limit = int(inline_result_limit)
        self.lease_seconds = float(lease_seconds)
        self.cancel_grace_seconds = float(cancel_grace_seconds)
        self.commit_grace_seconds = float(commit_grace_seconds)
        self.poll_interval = max(0.01, float(poll_interval))
        self.allow_test_handlers = bool(allow_test_handlers)
        self.project_root = Path(project_root).resolve() if project_root else _PACKAGE_ROOT
        self.executable = str(executable or sys.executable)

        self._lock = threading.RLock()
        self._tick_lock = threading.RLock()
        self._procs: Dict[str, _WorkerConn] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._handler_modules = (handler_modules,) if isinstance(handler_modules, str) \
            else tuple(handler_modules or ())

        self._conn = sqlite3.connect(str(self.db_path), isolation_level=None,
                                     check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._ensure_schema()
        self._handlers = _resolve_handlers(self._handler_modules,
                                           include_test=self.allow_test_handlers)

    # -- plumbing ----------------------------------------------------------
    @property
    def handlers(self) -> Tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def _ensure_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    handler TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    owner TEXT NOT NULL DEFAULT 'local',
                    submitted_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    worker_pid INTEGER,
                    worker_token TEXT,
                    progress REAL NOT NULL DEFAULT 0.0,
                    progress_message TEXT,
                    heartbeat_at REAL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    commit_state TEXT NOT NULL DEFAULT 'none',
                    error_code TEXT,
                    error_message TEXT,
                    timeout_s REAL NOT NULL DEFAULT 300.0,
                    result_inline TEXT,
                    result_path TEXT,
                    result_bytes INTEGER,
                    result_sha256 TEXT,
                    result_pruned INTEGER NOT NULL DEFAULT 0,
                    schema_version INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_pick
                    ON tasks (status, priority DESC, submitted_at);
                CREATE INDEX IF NOT EXISTS idx_logs_task ON logs (task_id, id);
                CREATE INDEX IF NOT EXISTS idx_cp_task ON checkpoints (task_id, seq);
                """
            )

    @contextlib.contextmanager
    def _tx(self):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _closed_error(self, exc: sqlite3.ProgrammingError) -> Exception:
        """Map a closed-connection error to TaskRejected; keep real faults visible.

        Only the "closed database" condition produced after stop() is mapped.
        Any other sqlite3.ProgrammingError (bad SQL, misuse of parameters, ...)
        is returned unchanged so the caller re-raises the genuine fault.
        """
        if self._closed and "closed" in str(exc).lower():
            return TaskRejected("CLOSED", "task manager is closed")
        return exc

    def _query(self, sql: str, params: Tuple[Any, ...] = ()) -> List[sqlite3.Row]:
        try:
            with self._lock:
                return list(self._conn.execute(sql, params).fetchall())
        except sqlite3.ProgrammingError as exc:
            mapped = self._closed_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

    def _query_one(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        try:
            with self._lock:
                return self._conn.execute(sql, params).fetchone()
        except sqlite3.ProgrammingError as exc:
            mapped = self._closed_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

    def _ensure_open(self) -> None:
        if self._closed:
            raise TaskRejected("CLOSED", "task manager is closed")

    def _run_dir(self, task_id: str) -> Path:
        if not TASK_ID_RE.match(str(task_id)):
            raise ValueError("invalid task id")
        return self.root_dir / "tasks" / str(task_id)

    def _child_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        existing = env.get("PYTHONPATH", "")
        root = str(self.project_root)
        env["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
        return env

    # -- submission --------------------------------------------------------
    def _validate_submission(self, handler: str, payload: Optional[Dict[str, Any]],
                             timeout_s: float, owner: str) -> Tuple[str, float]:
        if not isinstance(handler, str) or len(handler) > 64 or not HANDLER_NAME_RE.match(handler):
            raise TaskRejected("INVALID_HANDLER", "handler name %r is not allowed" % (handler,))
        if handler not in self._handlers:
            raise TaskRejected("UNKNOWN_HANDLER", "handler %r is not in the whitelist" % (handler,))
        payload = {} if payload is None else payload
        if not isinstance(payload, dict):
            raise TaskRejected("INVALID_PARAMS", "payload must be a dict")
        try:
            params_json = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise TaskRejected("INVALID_PARAMS", "payload is not JSON serialisable: %s"
                               % (exc,)) from exc
        if len(params_json.encode("utf-8")) > MAX_PARAMS_BYTES:
            raise TaskRejected("INVALID_PARAMS", "payload exceeds %d bytes" % (MAX_PARAMS_BYTES,))
        try:
            timeout_value = float(timeout_s)
        except (TypeError, ValueError) as exc:
            raise TaskRejected("INVALID_TIMEOUT", "timeout must be numeric") from exc
        if not (0.0 < timeout_value <= MAX_TIMEOUT_S):
            raise TaskRejected("INVALID_TIMEOUT", "timeout must be in (0, %s]" % (MAX_TIMEOUT_S,))
        if not isinstance(owner, str) or not (1 <= len(owner) <= 64):
            raise TaskRejected("INVALID_OWNER", "owner must be a 1..64 char string")
        return params_json, timeout_value

    def create(
        self,
        handler: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        priority: int = 0,
        owner: str = "local",
    ) -> TaskView:
        self._ensure_open()
        params_json, timeout_value = self._validate_submission(handler, payload, timeout_s, owner)
        task_id = uuid.uuid4().hex
        now = time.time()
        with self._tx() as conn:
            queued = conn.execute("SELECT COUNT(*) FROM tasks WHERE status='queued'").fetchone()[0]
            if int(queued) >= self.max_queue:
                raise TaskRejected("QUEUE_FULL", "queue already holds %d tasks" % (queued,))
            conn.execute(
                "INSERT INTO tasks (id, handler, params_json, status, priority, owner, "
                "submitted_at, timeout_s, schema_version) VALUES (?,?,?,?,?,?,?,?,?)",
                (task_id, handler, params_json, STATUS_QUEUED, int(priority), owner,
                 now, timeout_value, SCHEMA_VERSION),
            )
        self._run_dir(task_id).mkdir(parents=True, exist_ok=True)
        view = self.get(task_id)
        assert view is not None
        return view

    submit = create

    # -- reads -------------------------------------------------------------
    @staticmethod
    def _row_to_view(row: sqlite3.Row) -> TaskView:
        return TaskView(
            id=row["id"],
            handler=row["handler"],
            status=row["status"],
            progress=float(row["progress"] or 0.0),
            progress_message=row["progress_message"],
            owner=row["owner"],
            priority=int(row["priority"] or 0),
            submitted_at=float(row["submitted_at"] or 0.0),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            worker_pid=row["worker_pid"],
            timeout_s=float(row["timeout_s"] or DEFAULT_TIMEOUT_S),
            cancel_requested=bool(row["cancel_requested"]),
            commit_state=row["commit_state"] or COMMIT_NONE,
            error_code=row["error_code"],
            error_message=row["error_message"],
            result_bytes=row["result_bytes"],
            result_path=row["result_path"],
            result_sha256=row["result_sha256"],
            result_pruned=bool(row["result_pruned"]),
            schema_version=int(row["schema_version"] or SCHEMA_VERSION),
        )

    def get(self, task_id: str, *, owner: Optional[str] = None) -> Optional[TaskView]:
        self._ensure_open()
        if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
            return None
        row = self._query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
        if row is None or (owner is not None and row["owner"] != owner):
            return None
        return self._row_to_view(row)

    def list(self, *, status: Optional[str] = None, owner: Optional[str] = None,
             limit: int = 50) -> List[TaskView]:
        self._ensure_open()
        sql = "SELECT * FROM tasks WHERE 1=1"
        params: List[Any] = []
        if status is not None:
            sql += " AND status=?"
            params.append(status)
        if owner is not None:
            sql += " AND owner=?"
            params.append(owner)
        sql += " ORDER BY submitted_at DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        return [self._row_to_view(row) for row in self._query(sql, tuple(params))]

    def _owned_row(self, task_id: str, owner: Optional[str]) -> Optional[sqlite3.Row]:
        if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
            return None
        row = self._query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
        if row is None or (owner is not None and row["owner"] != owner):
            return None
        return row

    def logs(self, task_id: str, *, owner: Optional[str] = None,
             offset: int = 0, limit: int = 100) -> List[LogEntry]:
        self._ensure_open()
        if self._owned_row(task_id, owner) is None:
            return []
        rows = self._query(
            "SELECT id, ts, level, message FROM logs WHERE task_id=? "
            "ORDER BY id ASC LIMIT ? OFFSET ?",
            (task_id, max(1, min(1000, int(limit))), max(0, int(offset))),
        )
        return [LogEntry(seq=int(r["id"]), ts=float(r["ts"]), level=r["level"],
                         message=r["message"]) for r in rows]

    def progress(self, task_id: str, *, owner: Optional[str] = None) -> float:
        self._ensure_open()
        row = self._owned_row(task_id, owner)
        return float(row["progress"] or 0.0) if row is not None else 0.0

    def result(self, task_id: str, *, owner: Optional[str] = None) -> Optional[ResultView]:
        self._ensure_open()
        row = self._owned_row(task_id, owner)
        if row is None:
            return None
        if row["result_pruned"]:
            return ResultView(task_id=task_id, status=row["status"], value=None,
                              payload_path=row["result_path"], bytes=row["result_bytes"],
                              sha256=row["result_sha256"], pruned=True, truncated=False,
                              commit_state=row["commit_state"] or COMMIT_NONE,
                              error_code=row["error_code"], error_message=row["error_message"])
        value: Any = None
        truncated = False
        if row["result_inline"]:
            try:
                value = json.loads(row["result_inline"])
            except ValueError:
                value = row["result_inline"]
        elif row["result_path"]:
            path = Path(row["result_path"])
            if self._path_inside_task(path, task_id) and path.is_file():
                data = path.read_bytes()
                try:
                    value = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    value = None
                    truncated = True
        return ResultView(task_id=task_id, status=row["status"], value=value,
                          payload_path=row["result_path"], bytes=row["result_bytes"],
                          sha256=row["result_sha256"], pruned=False, truncated=truncated,
                          commit_state=row["commit_state"] or COMMIT_NONE,
                          error_code=row["error_code"], error_message=row["error_message"])

    def _path_inside_task(self, path: Path, task_id: str) -> bool:
        try:
            path.resolve().relative_to(self._run_dir(task_id).resolve())
            return True
        except (ValueError, OSError):
            return False

    def stats(self) -> Dict[str, Any]:
        self._ensure_open()
        rows = self._query("SELECT status, COUNT(*) AS n FROM tasks GROUP BY status")
        counts = {row["status"]: int(row["n"]) for row in rows}
        return {
            "counts": counts,
            "queue_depth": counts.get(STATUS_QUEUED, 0),
            "running": counts.get(STATUS_RUNNING, 0),
            "active_workers": len(self._procs),
            "max_concurrent": self.max_concurrent,
            "max_queue": self.max_queue,
            "handlers": list(self.handlers),
            "db_path": str(self.db_path),
            "root_dir": str(self.root_dir),
        }

    # -- cancellation ------------------------------------------------------
    def cancel(self, task_id: str, *, owner: Optional[str] = None) -> bool:
        row = self._owned_row(task_id, owner)
        if row is None:
            return False
        status = row["status"]
        now = time.time()
        if status == STATUS_QUEUED:
            with self._tx() as db:
                cur = db.execute(
                    "UPDATE tasks SET status=?, finished_at=?, cancel_requested=1, "
                    "commit_state=?, error_code=?, error_message=? "
                    "WHERE id=? AND status=?",
                    (STATUS_CANCELLED, now, COMMIT_NONE, "CANCELLED",
                     "cancelled before start", task_id, STATUS_QUEUED),
                )
                changed = cur.rowcount == 1
            if changed:
                self._append_log(task_id, "warn", "cancelled while queued")
                return True
            # The supervisor claimed the task between the read above and this
            # UPDATE (queued -> running).  Returning False here would silently
            # drop the user's request, so fall through and record the
            # cancellation against the run that has just started.
            row = self._owned_row(task_id, owner)
            if row is None:
                return False
            status = row["status"]
        if status != STATUS_RUNNING:
            # Already terminal before the request landed: report the truth.
            return status == STATUS_CANCELLED and bool(row["cancel_requested"])
        with self._tx() as conn:
            conn.execute(
                "UPDATE tasks SET cancel_requested=1 WHERE id=? AND status=?",
                (task_id, STATUS_RUNNING),
            )
        self._write_cancel_flag(task_id)
        conn = self._procs.get(task_id)
        if conn is not None:
            conn.cancel_late = True
            if conn.commit_acked or self._commit_ack_exists(task_id):
                conn.commit_acked = True  # commit wins: recorded, never killed
        return True

    def _write_cancel_flag(self, task_id: str) -> None:
        run_dir = self._run_dir(task_id)
        _atomic_write_bytes(run_dir / "cancel.flag", b"1")

    def _commit_ack_exists(self, task_id: str) -> bool:
        return (self._run_dir(task_id) / "commit.ack").is_file()

    # -- supervisor --------------------------------------------------------
    def start(self) -> None:
        self._ensure_open()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="task-manager-supervisor",
                                            daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:  # noqa: BLE001 - supervisor must survive
                pass
            self._stop.wait(self.poll_interval)

    def _tick(self) -> None:
        with self._tick_lock:
            if self._closed:
                return
            self._promote()
            self._drain_all()
            now = time.time()
            for conn in list(self._procs.values()):
                self._enforce(conn, now)
            self._reap_all()
            self.converge()
            self._prune_results()

    def _promote(self) -> None:
        while len(self._procs) < self.max_concurrent:
            claimed = self._claim_next()
            if claimed is None:
                return
            self._spawn(*claimed)

    def _claim_next(self) -> Optional[Tuple[str, str]]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT id FROM tasks WHERE status='queued' "
                    "ORDER BY priority DESC, submitted_at ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                task_id = row["id"]
                token = uuid.uuid4().hex
                started = time.time()
                cur = self._conn.execute(
                    "UPDATE tasks SET status=?, worker_token=?, started_at=?, heartbeat_at=? "
                    "WHERE id=? AND status=?",
                    (STATUS_RUNNING, token, started, started, task_id, STATUS_QUEUED),
                )
                if cur.rowcount != 1:
                    self._conn.execute("ROLLBACK")
                    return None
                self._conn.execute(
                    "INSERT INTO logs (task_id, ts, level, message) VALUES (?,?,?,?)",
                    (task_id, started, "info", "claimed by supervisor"),
                )
                self._conn.execute("COMMIT")
                return task_id, token
            except BaseException:
                with contextlib.suppress(Exception):
                    self._conn.execute("ROLLBACK")
                raise

    def _spawn(self, task_id: str, token: str) -> None:
        row = self._query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
        if row is None or row["worker_token"] != token:
            return
        run_dir = self._run_dir(task_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        spec = {
            "v": 1,
            "task_id": task_id,
            "handler": row["handler"],
            "params": json.loads(row["params_json"] or "{}"),
            "handler_modules": list(self._handler_modules),
            "run_dir": str(run_dir),
            "timeout_s": float(row["timeout_s"]),
            "heartbeat_s": 2.0,
            "inline_limit": self.inline_result_limit,
            "max_result_bytes": self.max_result_bytes,
            "test_handlers": self.allow_test_handlers,
        }
        cmd = [self.executable, "-X", "utf8", "-c", _WORKER_BOOTSTRAP,
               str(self.project_root), "worker"]
        creationflags = 0
        if os.name == "nt":
            creationflags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                             | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=self._child_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._finalize_task(task_id, token, STATUS_FAILED, "SPAWN_FAILED",
                                "%s: %s" % (type(exc).__name__, exc), None, COMMIT_NONE)
            return
        conn = _WorkerConn(task_id, token, proc, float(row["started_at"] or time.time()),
                           float(row["timeout_s"]))
        self._procs[task_id] = conn
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(spec, ensure_ascii=False, default=str))
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        with self._lock:
            self._conn.execute(
                "UPDATE tasks SET worker_pid=?, heartbeat_at=? WHERE id=? AND worker_token=?",
                (proc.pid, time.time(), task_id, token),
            )
        conn.reader = threading.Thread(target=self._read_stdout, args=(conn,),
                                       name="tm-out-%s" % task_id[:8], daemon=True)
        conn.err_reader = threading.Thread(target=self._read_stderr, args=(conn,),
                                           name="tm-err-%s" % task_id[:8], daemon=True)
        conn.reader.start()
        conn.err_reader.start()

    def _read_stdout(self, conn: _WorkerConn) -> None:
        proc = conn.proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    event = {"type": "log", "level": "warn",
                             "message": "non-json stdout: %s" % (line[:500],)}
                if isinstance(event, dict):
                    conn.events.put(event)
        except (OSError, ValueError):
            pass
        finally:
            conn.events.put(None)

    def _read_stderr(self, conn: _WorkerConn) -> None:
        proc = conn.proc
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                conn.stderr.extend(line.encode("utf-8", "replace"))
                if len(conn.stderr) > STDERR_TAIL_BYTES:
                    del conn.stderr[:-STDERR_TAIL_BYTES]
        except (OSError, ValueError):
            pass

    def _drain_all(self) -> None:
        for conn in list(self._procs.values()):
            self._drain(conn)

    def _drain(self, conn: _WorkerConn) -> None:
        for _ in range(500):
            try:
                event = conn.events.get_nowait()
            except queue.Empty:
                return
            if event is None:
                conn.eof = True
                continue
            self._apply_event(conn, event)

    def _apply_event(self, conn: _WorkerConn, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        task_id = event.get("task_id")
        if task_id is not None and task_id != conn.task_id:
            return
        now = time.time()
        if kind == "started":
            pid = event.get("pid")
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET worker_pid=?, heartbeat_at=? "
                    "WHERE id=? AND worker_token=?",
                    (int(pid) if isinstance(pid, int) else None, now, conn.task_id, conn.token),
                )
            return
        if kind == "heartbeat":
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET heartbeat_at=? WHERE id=? AND worker_token=?",
                    (now, conn.task_id, conn.token),
                )
            return
        if kind == "progress":
            value = _clamp01(event.get("progress"))
            message = str(event.get("message") or "")[:2000]
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET progress=?, progress_message=?, heartbeat_at=? "
                    "WHERE id=? AND worker_token=? AND status=?",
                    (value, message, now, conn.task_id, conn.token, STATUS_RUNNING),
                )
            return
        if kind == "log":
            self._append_log(conn.task_id, str(event.get("level") or "info"),
                             str(event.get("message") or "")[:4000])
            return
        if kind == "checkpoint":
            path = str(event.get("path") or "")
            if not path:
                return
            try:
                resolved = Path(path).resolve()
                resolved.relative_to(self._run_dir(conn.task_id).resolve())
            except (ValueError, OSError):
                self._append_log(conn.task_id, "warn", "checkpoint outside run_dir ignored")
                return
            seq = int(event.get("seq") or 0)
            size = int(event.get("bytes") or 0)
            digest = str(event.get("sha256") or "")
            with self._tx() as db:
                db.execute(
                    "INSERT INTO checkpoints (task_id, seq, path, bytes, sha256, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (conn.task_id, seq, str(resolved), size, digest, now),
                )
                db.execute(
                    "DELETE FROM checkpoints WHERE task_id=? AND id NOT IN "
                    "(SELECT id FROM checkpoints WHERE task_id=? ORDER BY seq DESC LIMIT ?)",
                    (conn.task_id, conn.task_id, MAX_CHECKPOINTS_PER_TASK),
                )
            return
        if kind == "commit":
            conn.commit_acked = True
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET commit_state=? WHERE id=? AND worker_token=?",
                    (COMMIT_COMMITTED, conn.task_id, conn.token),
                )
            return
        if kind == "result":
            conn.result = dict(event)
            return
        if kind == "error":
            payload = event.get("error")
            conn.error = dict(payload) if isinstance(payload, dict) else {"message": str(payload)}
            return
        if kind == "done":
            conn.done = dict(event)
            return

    def _append_log(self, task_id: str, level: str, message: str) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO logs (task_id, ts, level, message) VALUES (?,?,?,?)",
                       (task_id, time.time(), level, message))
            db.execute(
                "DELETE FROM logs WHERE task_id=? AND id NOT IN "
                "(SELECT id FROM logs WHERE task_id=? ORDER BY id DESC LIMIT ?)",
                (task_id, task_id, MAX_LOGS_PER_TASK),
            )

    def _enforce(self, conn: _WorkerConn, now: float) -> None:
        if conn.proc.poll() is not None:
            return
        cancel_req = conn.cancel_late or self._db_cancel_requested(conn.task_id)
        if cancel_req and not conn.cancel_late:
            conn.cancel_late = True
            self._write_cancel_flag(conn.task_id)
        acked = conn.commit_acked or self._commit_ack_exists(conn.task_id)
        if acked:
            conn.commit_acked = True
        timed_out = (now - conn.started_at) >= conn.timeout_s
        if cancel_req and not acked:
            if conn.hard_deadline is None:
                conn.reason = "cancel"
                conn.hard_deadline = now + self.cancel_grace_seconds
            if now >= conn.hard_deadline:
                self._terminate(conn)
        elif timed_out and not acked:
            if conn.hard_deadline is None:
                conn.reason = "timeout"
                conn.hard_deadline = now + self.cancel_grace_seconds
            if now >= conn.hard_deadline:
                self._terminate(conn)
        elif cancel_req and acked:
            return  # commit ack wins; request is recorded, worker is never killed
        elif timed_out and acked:
            stall_deadline = conn.started_at + conn.timeout_s + self.commit_grace_seconds
            if now >= stall_deadline:
                conn.reason = "timeout"
                self._terminate(conn)

    def _db_cancel_requested(self, task_id: str) -> bool:
        row = self._query_one("SELECT cancel_requested FROM tasks WHERE id=?", (task_id,))
        return bool(row is not None and row["cancel_requested"])

    def _terminate(self, conn: _WorkerConn) -> None:
        if conn.proc.poll() is not None:
            return
        if conn.terminated_at is None:
            try:
                conn.proc.terminate()
            except OSError:
                pass
            conn.terminated_at = time.time()
            return
        if time.time() - conn.terminated_at >= HARD_KILL_AFTER_S:
            try:
                conn.proc.kill()
            except OSError:
                pass

    def _reap_all(self) -> None:
        for conn in list(self._procs.values()):
            if conn.proc.poll() is None:
                continue
            self._drain(conn)
            if not conn.eof:
                continue
            status, code, message, commit_state = self._decide(conn)
            if status == STATUS_RUNNING:
                continue
            self._finalize(conn, status, code, message, commit_state)

    def _decide(self, conn: _WorkerConn) -> Tuple[str, Optional[str], Optional[str], str]:
        acked = conn.commit_acked or self._commit_ack_exists(conn.task_id)
        tail = _last_lines(conn.stderr.decode("utf-8", "replace"))
        if conn.done is not None:
            done_status = str(conn.done.get("status") or "")
            commit_state = str(conn.done.get("commit_state")
                               or (COMMIT_COMMITTED if acked else COMMIT_NONE))
            if done_status in (STATUS_SUCCEEDED, STATUS_FAILED, STATUS_CANCELLED, STATUS_TIMED_OUT):
                if done_status == STATUS_SUCCEEDED:
                    return STATUS_SUCCEEDED, None, None, commit_state
                error = conn.done.get("error")
                if not isinstance(error, dict):
                    error = conn.error if isinstance(conn.error, dict) else {}
                default_code = "CANCELLED" if done_status == STATUS_CANCELLED else "HANDLER_FAILED"
                return (done_status, str(error.get("code") or default_code),
                        str(error.get("message") or ""), commit_state)
            return STATUS_FAILED, "PROTOCOL_ERROR", "worker sent invalid done status", commit_state
        if conn.reason == "cancel":
            return (STATUS_LOST, "CANCEL_UNCONFIRMED",
                    "cancelled after hard kill; commit state unknown",
                    COMMIT_COMMITTED if acked else COMMIT_UNKNOWN)
        if conn.reason == "timeout":
            return (STATUS_TIMED_OUT, "TIMEOUT", "hard-killed after timeout",
                    COMMIT_COMMITTED if acked else COMMIT_UNKNOWN)
        rc = conn.proc.poll()
        if rc is None:
            return STATUS_RUNNING, None, None, COMMIT_UNKNOWN
        commit_state = COMMIT_COMMITTED if acked else COMMIT_UNKNOWN
        if rc == 0:
            return (STATUS_FAILED, "WORKER_EXITED",
                    "worker exited without a done event %s" % (tail,), commit_state)
        return (STATUS_FAILED, "WORKER_CRASHED",
                "worker exit code %s %s" % (rc, tail), commit_state)

    def _finalize(self, conn: _WorkerConn, status: str, code: Optional[str],
                  message: Optional[str], commit_state: str) -> None:
        self._finalize_task(conn.task_id, conn.token, status, code, message,
                            conn.result if status == STATUS_SUCCEEDED else None, commit_state)
        self._procs.pop(conn.task_id, None)
        for stream in (conn.proc.stdout, conn.proc.stderr, conn.proc.stdin):
            with contextlib.suppress(Exception):
                if stream is not None:
                    stream.close()
        with contextlib.suppress(Exception):
            conn.proc.wait(timeout=1.0)

    def _finalize_task(self, task_id: str, token: str, status: str,
                       code: Optional[str], message: Optional[str],
                       result: Optional[Dict[str, Any]], commit_state: str) -> bool:
        now = time.time()
        inline_text = None
        result_path = None
        result_bytes = None
        result_sha = None
        if result is not None:
            if result.get("inline") is not None:
                try:
                    candidate = json.dumps(result["inline"], ensure_ascii=False, default=str)
                except (TypeError, ValueError):
                    candidate = None
                if candidate is not None and len(candidate.encode("utf-8")) <= self.inline_result_limit:
                    inline_text = candidate
            path_text = result.get("path")
            if isinstance(path_text, str) and path_text:
                try:
                    resolved = Path(path_text).resolve()
                    resolved.relative_to(self._run_dir(task_id).resolve())
                    result_path = str(resolved)
                except (ValueError, OSError):
                    result_path = None
            try:
                result_bytes = int(result.get("bytes")) if result.get("bytes") is not None else None
            except (TypeError, ValueError):
                result_bytes = None
            result_sha = result.get("sha256") or None
        finished_progress = 1.0 if status == STATUS_SUCCEEDED else None
        with self._tx() as db:
            cur = db.execute(
                "UPDATE tasks SET status=?, finished_at=?, error_code=?, error_message=?, "
                "result_inline=?, result_path=?, result_bytes=?, result_sha256=?, "
                "commit_state=?, progress=COALESCE(?, progress) "
                "WHERE id=? AND status=? AND worker_token=?",
                (status, now, code, message, inline_text, result_path, result_bytes,
                 result_sha, commit_state, finished_progress, task_id, STATUS_RUNNING, token),
            )
            changed = cur.rowcount == 1
            if changed:
                db.execute("INSERT INTO logs (task_id, ts, level, message) VALUES (?,?,?,?)",
                           (task_id, now, "info" if status == STATUS_SUCCEEDED else "error",
                            "finished: %s%s" % (status, " (%s)" % code if code else "")))
        if changed:
            self._prune_results()
        return changed

    # -- convergence -------------------------------------------------------
    def converge(self) -> int:
        # Serialized against the supervisor: a task claimed by _promote() may not
        # be registered in _procs yet, and must never be declared lost mid-spawn.
        with self._tick_lock:
            return self._converge_locked()

    def _converge_locked(self) -> int:
        now = time.time()
        rows = self._query("SELECT * FROM tasks WHERE status=?", (STATUS_RUNNING,))
        lost = 0
        for row in rows:
            task_id = row["id"]
            if task_id in self._procs:
                continue
            if str(row["worker_token"] or "").startswith("inline-"):
                continue
            pid = row["worker_pid"]
            started_at = float(row["started_at"] or 0.0)
            heartbeat = row["heartbeat_at"]
            age = (now - float(heartbeat)) if heartbeat else float("inf")
            if pid is None and (now - started_at) < max(self.lease_seconds * 3, 30.0):
                continue  # between claim and spawn; give the supervisor time
            if not _pid_alive(pid):
                if self._mark_lost(row, "WORKER_LOST",
                                   "worker pid %s is gone; task is not retried" % (pid,)):
                    lost += 1
            elif age > self.lease_seconds * 3:
                if self._mark_lost(row, "HEARTBEAT_STALE",
                                   "no heartbeat for %.1fs; task is not retried" % (age,)):
                    lost += 1
        return lost

    def _mark_lost(self, row: sqlite3.Row, code: str, message: str) -> bool:
        acked = self._commit_ack_exists(row["id"])
        with self._tx() as db:
            cur = db.execute(
                "UPDATE tasks SET status=?, finished_at=?, error_code=?, error_message=?, "
                "commit_state=? WHERE id=? AND status=? AND worker_token=?",
                (STATUS_LOST, time.time(), code, message,
                 COMMIT_COMMITTED if acked else COMMIT_UNKNOWN,
                 row["id"], STATUS_RUNNING, row["worker_token"]),
            )
            changed = cur.rowcount == 1
            if changed:
                db.execute("INSERT INTO logs (task_id, ts, level, message) VALUES (?,?,?,?)",
                           (row["id"], time.time(), "error", "lost: %s %s" % (code, message)))
        return changed

    # -- result retention --------------------------------------------------
    def _prune_results(self) -> None:
        rows = self._query(
            "SELECT id, result_bytes, result_path, result_inline FROM tasks "
            "WHERE status IN (?,?,?,?,?) AND result_pruned=0 "
            "AND (result_inline IS NOT NULL OR result_path IS NOT NULL) "
            "ORDER BY finished_at DESC",
            TERMINAL_STATUSES,
        )
        kept = 0
        total = 0
        pruned: List[sqlite3.Row] = []
        for row in rows:
            size = int(row["result_bytes"] or 0)
            if kept < self.max_results and (total + size) <= self.max_result_bytes:
                kept += 1
                total += size
                continue
            pruned.append(row)
        if not pruned:
            return
        with self._tx() as db:
            for row in pruned:
                db.execute("UPDATE tasks SET result_inline=NULL, result_pruned=1 WHERE id=?",
                           (row["id"],))
        for row in pruned:
            path_text = row["result_path"]
            if not path_text:
                continue
            path = Path(path_text)
            if self._path_inside_task(path, row["id"]):
                with contextlib.suppress(OSError):
                    path.unlink()

    # -- inline (no spawn) compatibility mode ------------------------------
    def run_inline(
        self,
        handler: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        owner: str = "local",
    ) -> ResultView:
        self._ensure_open()
        params_json, timeout_value = self._validate_submission(handler, payload, timeout_s, owner)
        task_id = uuid.uuid4().hex
        token = "inline-" + uuid.uuid4().hex
        started = time.time()
        with self._tx() as db:
            db.execute(
                "INSERT INTO tasks (id, handler, params_json, status, priority, owner, "
                "submitted_at, started_at, heartbeat_at, worker_pid, worker_token, "
                "timeout_s, schema_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, handler, params_json, STATUS_RUNNING, 0, owner, started, started,
                 started, os.getpid(), token, timeout_value, SCHEMA_VERSION),
            )
        run_dir = self._run_dir(task_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = TaskContext(task_id, run_dir,
                          self._inline_emitter(task_id, token),
                          lambda: self._db_cancel_requested(task_id),
                          time.monotonic() + timeout_value)
        status, code, message = STATUS_SUCCEEDED, None, None
        result: Optional[Dict[str, Any]] = None
        try:
            value = self._handlers[handler](ctx, payload or {})
            data = json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")
            if len(data) > self.max_result_bytes:
                status, code, message = (STATUS_FAILED, "RESULT_TOO_LARGE",
                                         "result exceeds %d bytes" % (self.max_result_bytes,))
            else:
                path = run_dir / "result.json"
                _atomic_write_bytes(path, data)
                result = {"path": str(path), "bytes": len(data), "sha256": _sha256(data),
                          "inline": value if len(data) <= self.inline_result_limit else None}
        except TaskCancelled:
            status, code, message = STATUS_CANCELLED, "CANCELLED", "cancelled by request"
        except BaseException as exc:  # noqa: BLE001 - handler failures are data
            status, code, message = (STATUS_FAILED, "HANDLER_FAILED",
                                     "%s: %s" % (type(exc).__name__, exc))
        self._finalize_task(task_id, token, status, code, message, result, ctx.commit_state)
        final = self.result(task_id)
        assert final is not None
        return final

    def _inline_emitter(self, task_id: str, token: str) -> Callable[[Dict[str, Any]], None]:
        def emit(event: Dict[str, Any]) -> None:
            self._apply_inline_event(task_id, token, event)
        return emit

    def _apply_inline_event(self, task_id: str, token: str, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        now = time.time()
        if kind == "progress":
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET progress=?, progress_message=?, heartbeat_at=? "
                    "WHERE id=? AND worker_token=?",
                    (_clamp01(event.get("progress")), str(event.get("message") or "")[:2000],
                     now, task_id, token),
                )
        elif kind == "log":
            self._append_log(task_id, str(event.get("level") or "info"),
                             str(event.get("message") or "")[:4000])
        elif kind == "commit":
            with self._lock:
                self._conn.execute(
                    "UPDATE tasks SET commit_state=? WHERE id=? AND worker_token=?",
                    (COMMIT_COMMITTED, task_id, token),
                )
        elif kind == "checkpoint":
            path = str(event.get("path") or "")
            try:
                resolved = Path(path).resolve()
                resolved.relative_to(self._run_dir(task_id).resolve())
            except (ValueError, OSError):
                return
            with self._tx() as db:
                seq = int(event.get("seq") or 0)
                db.execute(
                    "INSERT INTO checkpoints (task_id, seq, path, bytes, sha256, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (task_id, seq, str(resolved), int(event.get("bytes") or 0),
                     str(event.get("sha256") or ""), now),
                )
                db.execute(
                    "DELETE FROM checkpoints WHERE task_id=? AND id NOT IN "
                    "(SELECT id FROM checkpoints WHERE task_id=? ORDER BY seq DESC LIMIT ?)",
                    (task_id, task_id, MAX_CHECKPOINTS_PER_TASK),
                )

    # -- lifecycle ---------------------------------------------------------
    def stop(self, *, grace: float = 15.0) -> None:
        if self._closed:
            return
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(1.0, float(grace)))
        deadline = time.time() + max(1.0, float(grace))
        while self._procs and time.time() < deadline:
            with self._tick_lock:
                for conn in list(self._procs.values()):
                    conn.cancel_late = True
                    self._write_cancel_flag(conn.task_id)
                    self._enforce(conn, time.time())
                self._drain_all()
                self._reap_all()
            time.sleep(self.poll_interval)
        with self._tick_lock:
            for conn in list(self._procs.values()):
                with contextlib.suppress(OSError):
                    conn.proc.kill()
                self._drain(conn)
                acked = conn.commit_acked or self._commit_ack_exists(conn.task_id)
                self._finalize(conn, STATUS_LOST, "SHUTDOWN",
                               "manager stopped while the task was running",
                               COMMIT_COMMITTED if acked else COMMIT_UNKNOWN)
        self._closed = True
        with contextlib.suppress(Exception):
            self._conn.close()
        with _MANAGERS_LOCK:
            for key, manager in list(_MANAGERS.items()):
                if manager is self:
                    _MANAGERS.pop(key, None)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "TaskManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


# --------------------------------------------------------------------------
# storage defaults + process-wide cache (Streamlit rerun safe)
# --------------------------------------------------------------------------
def default_storage(project_root: Optional[str | Path] = None) -> Tuple[Path, Path]:
    root = Path(project_root).resolve() if project_root else _PACKAGE_ROOT
    base = root / "reports" / "tasks_v84"
    return base / "queue.sqlite3", base / "runs"


def get_manager(db_path: str | Path, **kwargs: Any) -> TaskManager:
    key = str(Path(db_path).resolve())
    with _MANAGERS_LOCK:
        manager = _MANAGERS.get(key)
        if manager is None or manager._closed:
            manager = TaskManager(key, **kwargs)
            manager.start()
            _MANAGERS[key] = manager
        return manager


def shutdown_managers(grace: float = 10.0) -> None:
    with _MANAGERS_LOCK:
        managers = list(_MANAGERS.values())
    for manager in managers:
        manager.stop(grace=grace)


# --------------------------------------------------------------------------
# worker process (stdin spec -> stdout JSONL)
# --------------------------------------------------------------------------
def _worker_emit(event: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def _worker_run(spec: Dict[str, Any]) -> int:
    task_id = str(spec.get("task_id") or "")
    run_dir = Path(str(spec.get("run_dir") or ""))
    timeout_s = _coerce_float(spec.get("timeout_s"), DEFAULT_TIMEOUT_S)
    inline_limit = int(spec.get("inline_limit") or 16384)
    max_result_bytes = int(spec.get("max_result_bytes") or 8 * 1024 * 1024)
    handlers = _resolve_handlers(tuple(spec.get("handler_modules") or ()),
                                 include_test=bool(spec.get("test_handlers")),
                                 strict=False)
    if not TASK_ID_RE.match(task_id) or not run_dir.is_dir():
        sys.stderr.write("worker: invalid spec\n")
        return 2
    started = time.monotonic()

    def emit(event: Dict[str, Any]) -> None:
        payload = {"v": 1, "task_id": task_id}
        payload.update({k: v for k, v in event.items() if k != "task_id"})
        _worker_emit(payload)

    cancel_flag = run_dir / "cancel.flag"
    heartbeat_stop = threading.Event()

    def gate() -> bool:
        return cancel_flag.is_file()

    def heartbeat() -> None:
        while not heartbeat_stop.wait(_coerce_float(spec.get("heartbeat_s"), 2.0)):
            try:
                (run_dir / "heartbeat").write_text(str(time.time()), encoding="utf-8")
            except OSError:
                pass
            emit({"type": "heartbeat"})

    emit({"type": "started", "pid": os.getpid()})
    hb_thread = threading.Thread(target=heartbeat, name="tm-heartbeat", daemon=True)
    hb_thread.start()
    ctx = TaskContext(task_id, run_dir, emit, gate, time.monotonic() + timeout_s)
    fn = handlers.get(str(spec.get("handler") or ""))
    if fn is None:
        heartbeat_stop.set()
        emit({"type": "error", "error": {"code": "HANDLER_UNKNOWN",
                                         "message": "handler is not whitelisted in the worker"}})
        emit({"type": "done", "status": STATUS_FAILED, "commit_state": COMMIT_NONE,
              "elapsed_s": round(time.monotonic() - started, 3),
              "error": {"code": "HANDLER_UNKNOWN", "message": "handler not whitelisted"}})
        return 2
    status = STATUS_SUCCEEDED
    code: Optional[str] = None
    message: Optional[str] = None
    result_event: Optional[Dict[str, Any]] = None
    try:
        value = fn(ctx, dict(spec.get("params") or {}))
        try:
            data = json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")
        except (TypeError, ValueError) as exc:
            status, code, message = (STATUS_FAILED, "INVALID_RESULT",
                                     "result is not JSON serialisable: %s" % (exc,))
            data = b""
        if status == STATUS_SUCCEEDED:
            if len(data) > max_result_bytes:
                status, code, message = (STATUS_FAILED, "RESULT_TOO_LARGE",
                                         "result exceeds %d bytes" % (max_result_bytes,))
            else:
                path = run_dir / "result.json"
                _atomic_write_bytes(path, data)
                result_event = {"path": str(path), "bytes": len(data), "sha256": _sha256(data)}
                if len(data) <= inline_limit:
                    result_event["inline"] = value
    except TaskCancelled:
        status, code, message = STATUS_CANCELLED, "CANCELLED", "cancelled by request"
    except BaseException as exc:  # noqa: BLE001 - handler errors are data
        status, code, message = (STATUS_FAILED, "HANDLER_FAILED",
                                 "%s: %s" % (type(exc).__name__, exc))
    heartbeat_stop.set()
    commit_state = ctx.commit_state if ctx.commit_state == COMMIT_COMMITTED else COMMIT_NONE
    if result_event is not None and status == STATUS_SUCCEEDED:
        emit({"type": "result", **result_event})
    emit({"type": "done", "status": status, "commit_state": commit_state,
          "elapsed_s": round(time.monotonic() - started, 3),
          "error": {"code": code, "message": message} if code else None})
    return 0


def worker_main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] != ["worker"]:
        sys.stderr.write("usage: task_manager worker\n")
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    try:
        raw = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode()
    except Exception:  # noqa: BLE001
        raw = b""
    try:
        spec = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError):
        sys.stderr.write("worker: spec is not valid JSON\n")
        return 2
    if not isinstance(spec, dict) or spec.get("v") != 1:
        sys.stderr.write("worker: unsupported spec\n")
        return 2
    try:
        return _worker_run(spec)
    except BaseException as exc:  # noqa: BLE001 - never leak protocol-breaking stdout
        sys.stderr.write("worker: fatal %s: %s\n" % (type(exc).__name__, exc))
        try:
            _worker_emit({"v": 1, "task_id": str(spec.get("task_id") or ""), "type": "done",
                          "status": STATUS_FAILED, "commit_state": COMMIT_UNKNOWN,
                          "error": {"code": "WORKER_FATAL",
                                    "message": "%s: %s" % (type(exc).__name__, exc)}})
        except Exception:  # noqa: BLE001
            pass
        return 1


# --------------------------------------------------------------------------
# deterministic test handlers (only when allow_test_handlers=True)
# --------------------------------------------------------------------------
def _test_handlers() -> Dict[str, Callable[..., Any]]:
    def echo(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        ctx.report(0.5, "echo")
        ctx.log("echo handler")
        return {"echo": payload}

    def sleep(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        seconds = min(max(_coerce_float(payload.get("seconds"), 1.0), 0.0), 600.0)
        steps = max(1, int(payload.get("steps") or 5))
        for index in range(steps):
            ctx.check_cancel()
            ctx.report((index + 1) / float(steps), "step %d/%d" % (index + 1, steps))
            ctx.log("step %d/%d" % (index + 1, steps))
            time.sleep(seconds / steps)
        return {"slept": seconds, "steps": steps}

    def crash(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        ctx.log("crashing on purpose", level="error")
        os._exit(int(payload.get("code") or 17))

    def checkpoint(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        steps = max(1, int(payload.get("steps") or 3))
        pause = min(max(_coerce_float(payload.get("pause_s"), 0.0), 0.0), 5.0)
        for index in range(steps):
            ctx.check_cancel()
            ctx.commit_checkpoint({"step": index + 1, "total": steps})
            ctx.report((index + 1) / float(steps), "checkpoint %d" % (index + 1))
            time.sleep(pause)
        return {"steps": steps}

    def blob(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        return {"blob": "x" * max(0, int(payload.get("n") or 1000))}

    def boom(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        raise RuntimeError("handler exploded")

    def hang(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        deadline = time.monotonic() + min(max(_coerce_float(payload.get("seconds"), 30.0), 0.0), 600.0)
        while time.monotonic() < deadline:
            time.sleep(0.05)
        return {"hung": True}

    def commit_then_work(ctx: TaskContext, payload: Dict[str, Any]) -> Any:
        with ctx.commit_boundary("report-write"):
            time.sleep(min(max(_coerce_float(payload.get("seconds"), 0.2), 0.0), 5.0))
        return {"committed": True}

    return {
        "test.echo": echo,
        "test.sleep": sleep,
        "test.crash": crash,
        "test.checkpoint": checkpoint,
        "test.blob": blob,
        "test.boom": boom,
        "test.hang": hang,
        "test.commit": commit_then_work,
    }


if __name__ == "__main__":
    raise SystemExit(worker_main())
