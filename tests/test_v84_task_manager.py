# -*- coding: utf-8 -*-
"""V8.4 task manager tests - real Windows spawn, no pytest dependency.

Run from the repository root:
    python -m unittest tests.test_v84_task_manager -v
"""
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import task_manager as tm  # noqa: E402


class TaskManagerTestBase(unittest.TestCase):
    manager_kwargs = dict(
        allow_test_handlers=True,
        max_concurrent=2,
        poll_interval=0.02,
        lease_seconds=2.0,
        cancel_grace_seconds=0.4,
        commit_grace_seconds=5.0,
    )

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="qw-tm-test-"))
        self.db = self.tmp / "queue.sqlite3"
        self.runs = self.tmp / "runs"
        self.mgr = self.make_manager()
        self.mgr.start()

    def tearDown(self):
        try:
            self.mgr.stop(grace=5.0)
        finally:
            import shutil
            shutil.rmtree(self.tmp, ignore_errors=True)

    def make_manager(self, db_path=None, root_dir=None, **overrides):
        kwargs = dict(self.manager_kwargs)
        kwargs.update(overrides)
        return tm.TaskManager(db_path or self.db, root_dir=root_dir or self.runs, **kwargs)

    def wait_until(self, predicate, timeout=20.0, interval=0.02):
        deadline = time.time() + timeout
        while time.time() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(interval)
        self.fail("condition not met within %.1fs" % (timeout,))

    def wait_terminal(self, task_id, timeout=25.0):
        return self.wait_until(
            lambda: (lambda v: v if v is not None and v.is_terminal else None)(
                self.mgr.get(task_id)),
            timeout=timeout,
        )

    def wait_manager_terminal(self, manager, task_id, timeout=25.0):
        return self.wait_until(
            lambda: (lambda v: v if v is not None and v.is_terminal else None)(
                manager.get(task_id)),
            timeout=timeout,
        )

    def wait_status(self, task_id, status, timeout=15.0):
        return self.wait_until(
            lambda: (lambda v: v if v is not None and v.status == status else None)(
                self.mgr.get(task_id)),
            timeout=timeout,
        )


class SubmissionValidationTests(TaskManagerTestBase):
    def test_unknown_handler_rejected(self):
        with self.assertRaises(tm.TaskRejected) as ctx:
            self.mgr.create("evil.handler")
        self.assertEqual(ctx.exception.code, "UNKNOWN_HANDLER")

    def test_path_like_handler_rejected(self):
        with self.assertRaises(tm.TaskRejected) as ctx:
            self.mgr.create("../escape")
        self.assertEqual(ctx.exception.code, "INVALID_HANDLER")

    def test_non_dict_payload_rejected(self):
        with self.assertRaises(tm.TaskRejected) as ctx:
            self.mgr.create("test.echo", ["not", "a", "dict"])
        self.assertEqual(ctx.exception.code, "INVALID_PARAMS")

    def test_bad_timeout_rejected(self):
        for value in (0, -1, 10 ** 7, "soon"):
            with self.assertRaises(tm.TaskRejected) as ctx:
                self.mgr.create("test.echo", {}, timeout_s=value)
            self.assertEqual(ctx.exception.code, "INVALID_TIMEOUT")

    def test_bad_owner_rejected(self):
        with self.assertRaises(tm.TaskRejected) as ctx:
            self.mgr.create("test.echo", {}, owner="")
        self.assertEqual(ctx.exception.code, "INVALID_OWNER")

    def test_queue_quota(self):
        manager = self.make_manager(db_path=self.tmp / "quota.sqlite3",
                                    root_dir=self.tmp / "quota-runs",
                                    max_concurrent=1, max_queue=2)
        try:
            manager.create("test.echo")
            manager.create("test.echo")
            with self.assertRaises(tm.TaskRejected) as ctx:
                manager.create("test.echo")
            self.assertEqual(ctx.exception.code, "QUEUE_FULL")
        finally:
            manager.stop(grace=5.0)

    def test_unloaded_module_fails_fast(self):
        with self.assertRaises(ValueError):
            tm.TaskManager(self.tmp / "other.sqlite3", root_dir=self.tmp / "other-runs",
                           handler_modules=("workbench.core.does_not_exist_v84",))


class SpawnExecutionTests(TaskManagerTestBase):
    def test_echo_runs_in_child_process(self):
        view = self.mgr.create("test.echo", {"a": 1})
        final = self.wait_terminal(view.id)
        self.assertEqual(final.status, tm.STATUS_SUCCEEDED, final.error_message)
        self.assertIsNotNone(final.worker_pid)
        self.assertNotEqual(final.worker_pid, os.getpid())
        result = self.mgr.result(view.id)
        self.assertTrue(result.ok)
        self.assertEqual(result.value, {"echo": {"a": 1}})
        messages = [entry.message for entry in self.mgr.logs(view.id)]
        self.assertIn("echo handler", messages)

    def test_handler_exception_becomes_failed(self):
        view = self.mgr.create("test.boom")
        final = self.wait_terminal(view.id)
        self.assertEqual(final.status, tm.STATUS_FAILED)
        self.assertEqual(final.error_code, "HANDLER_FAILED")
        self.assertIn("handler exploded", final.error_message or "")

    def test_child_crash_is_detected_and_not_retried(self):
        view = self.mgr.create("test.crash", {"code": 17})
        final = self.wait_terminal(view.id)
        self.assertEqual(final.status, tm.STATUS_FAILED)
        self.assertIn(final.error_code, ("WORKER_CRASHED", "WORKER_EXITED"))
        counts = self.mgr.stats()["counts"]
        self.assertEqual(counts.get(tm.STATUS_FAILED), 1)
        self.assertEqual(counts.get(tm.STATUS_QUEUED, 0), 0)

    def test_two_tasks_run_concurrently(self):
        first = self.mgr.create("test.sleep", {"seconds": 0.8, "steps": 4})
        second = self.mgr.create("test.sleep", {"seconds": 0.8, "steps": 4})
        seen_both = self.wait_until(
            lambda: len([1 for task_id in (first.id, second.id)
                         if (self.mgr.get(task_id) or first).status == tm.STATUS_RUNNING]) == 2,
            timeout=10.0,
        )
        self.assertTrue(seen_both)
        for task_id in (first.id, second.id):
            self.assertEqual(self.wait_terminal(task_id).status, tm.STATUS_SUCCEEDED)

    def test_checkpoints_are_persisted_inside_run_dir(self):
        view = self.mgr.create("test.checkpoint", {"steps": 3})
        self.assertEqual(self.wait_terminal(view.id).status, tm.STATUS_SUCCEEDED)
        rows = self.mgr._query("SELECT seq, path FROM checkpoints WHERE task_id=? ORDER BY seq",
                               (view.id,))
        self.assertEqual([int(row["seq"]) for row in rows], [1, 2, 3])
        run_dir = self.runs / "tasks" / view.id
        for row in rows:
            path = Path(row["path"]).resolve()
            self.assertTrue(path.is_file())
            path.relative_to(run_dir.resolve())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["total"], 3)

    def test_inline_mode_does_not_spawn(self):
        result = self.mgr.run_inline("test.echo", {"mode": "inline"})
        self.assertTrue(result.ok)
        self.assertEqual(result.value, {"echo": {"mode": "inline"}})
        view = self.mgr.get(result.task_id)
        self.assertEqual(view.status, tm.STATUS_SUCCEEDED)
        self.assertEqual(view.worker_pid, os.getpid())
        self.assertEqual(view.commit_state, tm.COMMIT_NONE)

    def test_inline_handler_failure_is_reported(self):
        result = self.mgr.run_inline("test.boom")
        self.assertFalse(result.ok)
        self.assertEqual(result.status, tm.STATUS_FAILED)


class CancellationTests(TaskManagerTestBase):
    def test_cancel_queued_task(self):
        manager = self.make_manager(db_path=self.tmp / "cancel-queue.sqlite3",
                                    root_dir=self.tmp / "cancel-queue-runs",
                                    max_concurrent=1, max_queue=8)
        manager.start()
        try:
            blocker = manager.create("test.sleep", {"seconds": 1.5, "steps": 15})
            queued = manager.create("test.echo")
            self.assertTrue(manager.cancel(queued.id))
            final = manager.get(queued.id)
            self.assertEqual(final.status, tm.STATUS_CANCELLED)
            self.assertEqual(final.commit_state, tm.COMMIT_NONE)
            self.assertEqual(self.wait_manager_terminal(manager, blocker.id).status,
                             tm.STATUS_SUCCEEDED)
        finally:
            manager.stop(grace=5.0)

    def test_cooperative_cancel_is_cancelled(self):
        view = self.mgr.create("test.sleep", {"seconds": 10.0, "steps": 50})
        self.wait_status(view.id, tm.STATUS_RUNNING)
        self.assertTrue(self.mgr.cancel(view.id))
        final = self.wait_terminal(view.id, timeout=20.0)
        self.assertEqual(final.status, tm.STATUS_CANCELLED)
        self.assertEqual(final.commit_state, tm.COMMIT_NONE)
        self.assertTrue(final.cancel_requested)
        self.assertEqual(self.mgr.result(view.id).value, None)

    def test_cancel_after_commit_is_never_reported_cancelled(self):
        view = self.mgr.create("test.commit", {"seconds": 1.0})
        self.wait_status(view.id, tm.STATUS_RUNNING)
        ack = self.runs / "tasks" / view.id / "commit.ack"
        self.wait_until(ack.is_file, timeout=10.0)
        self.assertTrue(self.mgr.cancel(view.id))
        final = self.wait_terminal(view.id, timeout=15.0)
        self.assertEqual(final.status, tm.STATUS_SUCCEEDED)
        self.assertEqual(final.commit_state, tm.COMMIT_COMMITTED)
        self.assertTrue(final.cancel_requested)

    def test_hard_kill_after_cancel_is_lost_not_cancelled(self):
        view = self.mgr.create("test.hang", {"seconds": 30.0})
        self.wait_status(view.id, tm.STATUS_RUNNING)
        self.assertTrue(self.mgr.cancel(view.id))
        final = self.wait_terminal(view.id, timeout=20.0)
        self.assertEqual(final.status, tm.STATUS_LOST)
        self.assertEqual(final.error_code, "CANCEL_UNCONFIRMED")
        self.assertEqual(final.commit_state, tm.COMMIT_UNKNOWN)

    def test_timeout_hard_kill(self):
        view = self.mgr.create("test.hang", {"seconds": 30.0}, timeout_s=0.8)
        final = self.wait_terminal(view.id, timeout=20.0)
        self.assertEqual(final.status, tm.STATUS_TIMED_OUT)
        self.assertEqual(final.error_code, "TIMEOUT")

    def test_cancel_unknown_or_foreign_task(self):
        self.assertFalse(self.mgr.cancel("0" * 32))
        view = self.mgr.create("test.echo", owner="alice")
        self.assertFalse(self.mgr.cancel(view.id, owner="bob"))
        self.assertEqual(self.wait_terminal(view.id).status, tm.STATUS_SUCCEEDED)


class ConvergenceTests(TaskManagerTestBase):
    def test_converge_marks_dead_worker_lost(self):
        task_id = "a" * 32
        now = time.time()
        with sqlite3.connect(str(self.db)) as conn:
            conn.execute(
                "INSERT INTO tasks (id, handler, params_json, status, owner, submitted_at, "
                "started_at, worker_pid, worker_token, heartbeat_at, timeout_s, schema_version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, "test.echo", "{}", tm.STATUS_RUNNING, "local", now, now, 999999,
                 "dead-token", now, 300.0, tm.SCHEMA_VERSION),
            )
        self.assertEqual(self.mgr.converge(), 1)
        final = self.mgr.get(task_id)
        self.assertEqual(final.status, tm.STATUS_LOST)
        self.assertEqual(final.error_code, "WORKER_LOST")
        self.assertFalse(final.resume_supported)

    def test_converge_ignores_live_worker(self):
        view = self.mgr.create("test.sleep", {"seconds": 1.0, "steps": 5})
        self.wait_status(view.id, tm.STATUS_RUNNING)
        self.assertEqual(self.mgr.converge(), 0)
        self.assertEqual(self.wait_terminal(view.id).status, tm.STATUS_SUCCEEDED)


class PersistenceAndIsolationTests(TaskManagerTestBase):
    def test_result_and_status_survive_restart(self):
        view = self.mgr.create("test.echo", {"persisted": True})
        self.assertEqual(self.wait_terminal(view.id).status, tm.STATUS_SUCCEEDED)
        self.mgr.stop(grace=5.0)
        reopened = self.make_manager()
        try:
            reopened.start()
            stored = reopened.get(view.id)
            self.assertEqual(stored.status, tm.STATUS_SUCCEEDED)
            self.assertEqual(reopened.result(view.id).value, {"echo": {"persisted": True}})
        finally:
            reopened.stop(grace=5.0)

    def test_owner_isolation(self):
        view = self.mgr.create("test.echo", owner="alice")
        self.assertIsNotNone(self.mgr.get(view.id, owner="alice"))
        self.assertIsNone(self.mgr.get(view.id, owner="bob"))
        self.assertEqual(self.mgr.logs(view.id, owner="bob"), [])
        self.assertIsNone(self.mgr.result(view.id, owner="bob"))
        self.assertEqual(self.wait_terminal(view.id).status, tm.STATUS_SUCCEEDED)

    def test_result_pruning_keeps_latest_only(self):
        manager = self.make_manager(db_path=self.tmp / "prune.sqlite3",
                                    root_dir=self.tmp / "prune-runs",
                                    max_results=1, inline_result_limit=8)
        manager.start()
        try:
            first = manager.create("test.blob", {"n": 200})
            self.wait_manager_terminal(manager, first.id)
            second = manager.create("test.blob", {"n": 200})
            self.wait_manager_terminal(manager, second.id)
            pruned = manager.get(first.id)
            kept = manager.get(second.id)
            self.assertTrue(pruned.result_pruned)
            self.assertFalse(manager.result(first.id).ok)
            self.assertFalse(kept.result_pruned)
            self.assertTrue(manager.result(second.id).ok)
        finally:
            manager.stop(grace=5.0)

    def test_get_manager_is_reused_across_reruns(self):
        other_db = self.tmp / "streamlit.sqlite3"
        manager = tm.get_manager(other_db, root_dir=self.tmp / "streamlit-runs",
                                 allow_test_handlers=True)
        try:
            again = tm.get_manager(other_db)
            self.assertIs(manager, again)
            manager.create("test.echo")
        finally:
            tm.shutdown_managers(grace=5.0)
        self.assertNotIn(str(other_db.resolve()), tm._MANAGERS)

    def test_stats_reports_limits(self):
        stats = self.mgr.stats()
        self.assertEqual(stats["max_concurrent"], 2)
        self.assertEqual(stats["max_queue"], 64)
        self.assertIn("test.echo", stats["handlers"])
        self.assertEqual(stats["active_workers"], 0)


class ClosedManagerTests(TaskManagerTestBase):
    """After stop() the read API must raise a typed CLOSED error, not a bare
    sqlite3 error, and real SQLite faults must still surface unchanged."""

    def test_reads_raise_closed_after_stop(self):
        view = self.mgr.create("test.echo", {"x": 1})
        self.wait_terminal(view.id)
        self.mgr.stop(grace=5.0)
        calls = (
            ("get", lambda: self.mgr.get(view.id)),
            ("list", lambda: self.mgr.list()),
            ("logs", lambda: self.mgr.logs(view.id)),
            ("progress", lambda: self.mgr.progress(view.id)),
            ("result", lambda: self.mgr.result(view.id)),
            ("stats", lambda: self.mgr.stats()),
        )
        for name, call in calls:
            with self.assertRaises(tm.TaskRejected, msg=name) as ctx:
                call()
            self.assertEqual(ctx.exception.code, "CLOSED", name)

    def test_create_after_stop_is_rejected_as_before(self):
        self.mgr.stop(grace=5.0)
        with self.assertRaises(tm.TaskRejected) as ctx:
            self.mgr.create("test.echo")
        self.assertEqual(ctx.exception.code, "CLOSED")

    def test_open_manager_still_raises_real_sqlite_errors(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.mgr._query("SELECT * FROM table_that_does_not_exist_v84")


class CancelRaceTests(TaskManagerTestBase):
    """A queued -> running claim that wins the race inside cancel() must not
    swallow the user's request (and a task that already finished must not be
    reported as cancelled)."""

    manager_kwargs = dict(TaskManagerTestBase.manager_kwargs, max_concurrent=1)

    def _wait_running(self, manager, task_id, timeout=15.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            view = manager.get(task_id)
            if view is not None and view.status == tm.STATUS_RUNNING:
                return view
            time.sleep(0.02)
        self.fail("task %s never reached running" % (task_id,))

    def _queue_behind_running_task(self, manager, queued_handler="test.sleep",
                                   queued_payload=None):
        blocker = manager.create("test.sleep", {"seconds": 6, "steps": 60})
        self._wait_running(manager, blocker.id)
        queued = manager.create(queued_handler, queued_payload or {"seconds": 4, "steps": 40})
        self.assertEqual(manager.get(queued.id).status, tm.STATUS_QUEUED)
        return blocker, queued

    def test_cancel_after_supervisor_claim_is_recorded(self):
        # setUp already started the single-worker supervisor on this queue.
        manager = self.mgr
        try:
            _, queued = self._queue_behind_running_task(manager)
            original = manager._owned_row
            flip = {"done": False}

            def racing_owned_row(task_id, owner=None):
                row = original(task_id, owner)
                if task_id == queued.id and not flip["done"]:
                    flip["done"] = True
                    # Simulate the supervisor claiming the task between the read
                    # and the conditional UPDATE inside cancel().
                    with manager._tx() as db:
                        db.execute(
                            "UPDATE tasks SET status=?, started_at=?, worker_token=? "
                            "WHERE id=? AND status=?",
                            (tm.STATUS_RUNNING, time.time(), "manual-token-v84",
                             queued.id, tm.STATUS_QUEUED),
                        )
                return row

            with mock.patch.object(manager, "_owned_row", racing_owned_row):
                accepted = manager.cancel(queued.id)
            self.assertTrue(accepted)
            view = manager.get(queued.id)
            self.assertTrue(view.cancel_requested)
            self.assertEqual(view.status, tm.STATUS_RUNNING)
            self.assertTrue((manager._run_dir(queued.id) / "cancel.flag").is_file())
        finally:
            manager.stop(grace=5.0)

    def test_cancel_after_task_finished_reports_false(self):
        # setUp already started the single-worker supervisor on this queue.
        manager = self.mgr
        try:
            _, queued = self._queue_behind_running_task(manager, "test.echo", {"x": 1})
            original = manager._owned_row
            flip = {"done": False}

            def racing_owned_row(task_id, owner=None):
                row = original(task_id, owner)
                if task_id == queued.id and not flip["done"]:
                    flip["done"] = True
                    with manager._tx() as db:
                        db.execute(
                            "UPDATE tasks SET status=?, finished_at=? "
                            "WHERE id=? AND status=?",
                            (tm.STATUS_SUCCEEDED, time.time(), queued.id, tm.STATUS_QUEUED),
                        )
                return row

            with mock.patch.object(manager, "_owned_row", racing_owned_row):
                self.assertFalse(manager.cancel(queued.id))
            view = manager.get(queued.id)
            self.assertEqual(view.status, tm.STATUS_SUCCEEDED)
            self.assertFalse(view.cancel_requested)
            self.assertFalse((manager._run_dir(queued.id) / "cancel.flag").is_file())
        finally:
            manager.stop(grace=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
