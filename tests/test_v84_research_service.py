"""V8.4 service contract and real worker integration; no private ledger or network."""
from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from workbench.core import research_engine as eng, research_jobs as jobs, research_service as svc
from workbench.core.task_manager import TERMINAL_STATUSES, TaskManager


WINDOW = eng.ResearchWindow("2023-01-01", "2026-12-03", "2026-11-30")
ACTUAL = {"start": "2023-01-01", "end": "2026-12-03", "as_of": "2026-12-03"}


class ResearchContractsTest(unittest.TestCase):
    def test_headless_import(self):
        code = ("import sys; from workbench.core import research_jobs, research_engine, research_service; "
                "assert 'streamlit' not in sys.modules; assert len(research_jobs.HANDLERS) >= 7")
        child = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=15, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_effective_end_and_types(self):
        self.assertEqual(WINDOW.effective_end, "2026-11-30")
        self.assertEqual(WINDOW.as_dict()["as_of"], "2026-11-30")
        for args in [("2023-02-30", "2023-12-31", "2023-12-31"),
                     ("2023-02-28", "2023-12-31", "2023-01-01")]:
            with self.assertRaises(eng.ResearchError):
                eng.ResearchWindow(*args)

    def test_json_no_nonfinite_and_no_arbitrary_artifacts(self):
        import numpy as np

        obj = jobs.json_value({"nan": float("nan"), "inf": np.float64("inf"), "dates": [date(2026, 5, 5)]})
        self.assertEqual(json.loads(json.dumps(obj, allow_nan=False)),
                         {"nan": None, "inf": None, "dates": ["2026-05-05"]})
        for candidate in ("../portfolio.json", "C:/ResearchUser/portfolio.json", "ffffffff"):
            with self.assertRaises(eng.ResearchError) as err:
                svc.ResearchService.report(candidate)
            self.assertEqual(err.exception.code, "invalid_run_id")

    def test_pit_failure_stops_before_prepare(self):
        class Repo:
            @staticmethod
            def pit_snapshot(symbol, start, end, *, cutoff):
                return {"audit": {"pit_ok": False}, "data_ref": "invalid"}
            @staticmethod
            def prepare_pit_ref(ref):
                raise AssertionError("unchecked snapshot reached parser")

        with self.assertRaises(eng.ResearchError) as err:
            svc.ResearchService(Repo()).prepare_csv("600519", WINDOW)
        self.assertEqual(err.exception.code, "pit_rejected")

    def test_prepare_ref_checksum_error_preserved(self):
        repo = SimpleNamespace(
            pit_snapshot=lambda *a, **k: {"audit": {"pit_ok": True}, "data_ref": "a"},
            prepare_pit_ref=lambda ref: {"ok": False, "error": {"code": "REF_CHECKSUM_MISMATCH", "message": "changed"}},
        )
        with self.assertRaises(eng.ResearchError) as err:
            svc.ResearchService(repo).prepare_csv("600519", WINDOW)
        self.assertEqual(err.exception.code, "REF_CHECKSUM_MISMATCH")

    def test_sweep_calls_one_connection_and_preserves_cancellation(self):
        import pandas as pd

        window = WINDOW
        calls = []
        class Market:
            observed_after = None
            def __enter__(self):
                calls.append("open")
                return self
            def __exit__(self, *exc):
                self.observed_after = {"size": 800}
                calls.append("close")
            def observed(self):
                return {"pinned_transaction": True, "session_id": "one"}
            def sweep_pool(self, limit, *, cutoff):
                calls.append((limit, cutoff))
                return [{"symbol": "600519", "last_day": cutoff}, {"symbol": "600036", "last_day": cutoff}]
            def bars(self, symbol, start, end, *, cutoff):
                calls.append((symbol, start, end, cutoff))
                return {"ok": True, "bars": pd.DataFrame()}

        market = Market()
        def session(*, cutoff):
            self.assertEqual(cutoff, window.effective_end)
            return market
        runner = svc.ResearchService(SimpleNamespace(market_session=session))
        req = svc.SweepRequest(window, "bollinger_rsi", {"type": "bollinger_rsi"}, "布林带", 10.0, 2, 1)
        res = runner.sweep(req, persist=False)["result"]
        self.assertEqual(res["coverage"]["missing"], 2)
        self.assertEqual(calls, ["open", (2, window.effective_end),
                                 ("600519", window.start, window.effective_end, window.effective_end),
                                 ("600036", window.start, window.effective_end, window.effective_end), "close"])
        self.assertEqual(res["data_provenance"]["database"]["observed_after"], {"size": 800})
        calls.clear()
        class Cancel(Exception): pass
        def stopped(): raise Cancel()
        with self.assertRaises(Cancel):
            runner.sweep(req, persist=False, cancel_check=stopped)
        self.assertEqual(calls, ["open", (2, window.effective_end), "close"])

    def test_worker_refuses_external_strategy_and_holdout(self):
        ctx = SimpleNamespace(log=lambda *a, **k: None)
        with self.assertRaises(eng.ResearchError):
            jobs.HANDLERS["research.backtest"](ctx, {"symbol": "600519", "window": ACTUAL,
                                                    "strategy": {"type": "external", "path": "private"}})
        with self.assertRaises(eng.ResearchError):
            jobs.HANDLERS["research.wfa"](ctx, {"symbol": "600519", "window": ACTUAL, "evaluate_holdout": True})

    def test_update_preview_returns_counts_without_live_source_or_writes(self):
        from workbench.core import data_update_v84 as update

        ctx = SimpleNamespace(report=lambda *a: None, check_cancel=lambda: None)
        with TemporaryDirectory() as tmp:
            paths = update.paths_for(Path(tmp) / "data")
            with patch.object(update, "paths_for", return_value=paths),                     patch.object(update, "LiveSource", side_effect=AssertionError("network source")):
                payload = jobs.HANDLERS["data.update-preview"](ctx, {
                    "mode": "symbols", "symbols": ["600519"], "target": "2023-12-29",
                })
            self.assertEqual(payload["operation"], "preview")
            self.assertEqual(payload["result"]["target_date"], "2023-12-29")
            self.assertEqual(payload["result"]["counts"]["ready"], 0)
            self.assertFalse(paths.data_dir.exists())

    def test_update_apply_requires_boolean_network_opt_in_and_binds_safe_gate(self):
        from contextlib import contextmanager
        from workbench.core import data_update_v84 as update

        events = []

        @contextmanager
        def boundary(label):
            events.append(label)
            yield

        ctx = SimpleNamespace(report=lambda *a: None, log=lambda *a, **k: None,
                              check_cancel=lambda: None, cancelled=False, commit_boundary=boundary)
        with self.assertRaises(eng.ResearchError):
            jobs.HANDLERS["data.update"](ctx, {"mode": "all", "allow_network": "yes"})
        with TemporaryDirectory() as tmp:
            paths = update.paths_for(Path(tmp) / "data")
            plan, source = object(), object()

            def run_plan(path_arg, plan_arg, **kwargs):
                self.assertEqual(path_arg, paths)
                self.assertIs(plan_arg, plan)
                self.assertIs(kwargs["source"], source)
                self.assertFalse(kwargs["recover_on_start"])
                self.assertFalse(kwargs["cancel_check"]())
                self.assertEqual(events, [])
                with kwargs["commit_context"]():
                    self.assertEqual(len(events), 1)
                return {"run_id": "fixture", "status": "partial", "committed_views": ["600519:none"]}

            with patch.object(update, "paths_for", return_value=paths),                     patch.object(update, "build_plan", return_value=plan),                     patch.object(update, "LiveSource", return_value=source),                     patch.object(update, "run_plan", side_effect=run_plan):
                payload = jobs.HANDLERS["data.update"](ctx, {"allow_network": True})
        self.assertEqual(payload["result"]["status"], "partial")
        self.assertEqual(payload["result"]["committed_views"], ["600519:none"])

    def test_wfa_report_replacement_failure_preserves_previous_json(self):
        from workbench.core import validation_engine as validation

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = {"report_hash": "0123456789ab", "status": "baseline"}
            path = validation.save_report(old, folder)
            with patch.object(validation.os, "replace", side_effect=PermissionError("injected")):
                with self.assertRaises(PermissionError):
                    validation.save_report(dict(old, status="new"), folder)
            self.assertEqual(validation.load_report(old["report_hash"], folder), old)
            self.assertEqual(list(folder.iterdir()), [path])

    def test_deferred_wfa_explicitly_registers_development(self):
        sample = SimpleNamespace(snapshot={}, gate={"ok": True})
        request = svc.WfaRequest("600519", WINDOW)
        with patch.object(eng, "run_validation", return_value={}) as method:
            svc.ResearchService.wfa_prepared(request, sample)
        self.assertIs(method.call_args.kwargs["record_development"], True)
        self.assertIs(method.call_args.kwargs["evaluate_holdout"], False)
        self.assertIs(method.call_args.kwargs["persist"], False)
        with self.assertRaises(eng.ResearchError):
            svc.ResearchService.wfa_prepared(request, sample, evaluate_holdout=True)


@unittest.skipUnless(os.environ.get("QUANT_COMPARE_LOCAL_BARS") == "1", "fixed local sample is opt-in")
class LocalRealRegressionTest(unittest.TestCase):
    def test_actual_single_and_independent_worker_equal_to_direct_core(self):
        # Older suites set QUANT_DATA_DIR during import and some modules bind it
        # immediately. Start a clean interpreter, not just a patched worker.
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, QUANT_DATA_DIR=str(root / "data"), PYTHONIOENCODING="utf-8",
                   PYTHONPATH=os.pathsep.join((str(root), str(root / "tests"))))
        proc = subprocess.run([sys.executable, "-B", "-m", "unittest",
                               "test_v84_research_service.LocalRealRegressionTest._compare_clean"],
                              cwd=root, env=env, encoding="utf-8", errors="replace",
                              capture_output=True, timeout=90)
        self.assertEqual(proc.returncode, 0, proc.stderr[-8000:])

    def _compare_clean(self):
        from workbench.core import backtest, bar_reader

        win = eng.ResearchWindow(**ACTUAL)
        spec = {"type": "buy_and_hold"}
        snapshot = bar_reader.pit_snapshot("600519", win.start, win.end, as_of=win.as_of)
        old = backtest.run_backtest(snapshot["data_ref"], spec)
        new = svc.ResearchService().backtest(svc.SingleRequest("600519", win, spec))["result"]
        for name in ("metrics", "trades", "equity", "audit"):
            self.assertEqual(new.get(name), old.get(name), name)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manager = TaskManager(path / "queue.sqlite3", root_dir=path / "runs", max_concurrent=1,
                                  handler_modules=("workbench.core.research_jobs",))
            try:
                manager.start()
                view = manager.create("research.backtest", {"symbol": "600519", "window": ACTUAL, "strategy": spec},
                                      timeout_s=60)
                deadline = time.monotonic() + 75
                while True:
                    final = manager.get(view.id)
                    if final and final.status in TERMINAL_STATUSES:
                        break
                    if time.monotonic() >= deadline:
                        self.fail(f"worker did not settle: {final}")
                    time.sleep(0.05)
                result = manager.result(view.id)
                self.assertTrue(result and result.ok, (final, manager.logs(view.id)))
                self.assertEqual(result.value["schema"], svc.SCHEMA)
                for name in ("metrics", "trades", "equity", "audit"):
                    self.assertEqual(result.value["result"].get(name), jobs.json_value(new.get(name)), name)
            finally:
                manager.stop()
