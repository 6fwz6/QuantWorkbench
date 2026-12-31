"""Offline regression coverage for RI-06, RI-07, and RI-13."""
from __future__ import annotations

import concurrent.futures
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from workbench.core import holdout_access, integrity_stats, overfit, validation_engine as ve


def _bars(n=112):
    return pd.DataFrame({"date": pd.bdate_range("2023-01-02", periods=n),
                         "close": np.linspace(10.0, 30.0, n)})


def _scan(win, bars, cfg, ref):
    assert bars["date"].max().strftime("%Y-%m-%d") < win.test_start
    return {"rows": [{"bb_window": 20, "bb_k": 2.0, "sharpe": 0.6, "trades": 10}]}


def _report(win, bars, spec, cfg, ref):
    assert bars["date"].min().strftime("%Y-%m-%d") == win.test_start
    assert bars["date"].max().strftime("%Y-%m-%d") == win.test_end
    return {"metrics": {"total_return": 0.09, "sharpe": 0.2, "max_drawdown": -0.03, "trades": 8},
            "equity_curve": [{"date": day, "equity": 1.0 + 0.01 * i * (-1 if i % 4 == 0 else 1)}
                             for i, day in enumerate(bars["date"])]}


def _run(cfg=None, *, runner=_report, **kwargs):
    cfg = cfg or ve.WfaConfig(train_days=20, test_days=20, step_days=20, holdout_days=24)
    return ve.run_wfa("600000.SH", cfg, bars=_bars(), scan_runner=_scan,
                      backtest_runner=runner, **kwargs)


class EquityIntegrity(unittest.TestCase):
    def test_display_sampling_does_not_hide_the_trough(self):
        days = pd.bdate_range("2012-01-02", periods=2002).strftime("%Y-%m-%d").tolist()
        values = [1.0] * len(days)
        values[1001] = 0.4  # the even-index display projection does not contain this observation
        stitched = ve.stitch_equity([{"index": 7, "test_start": days[0], "equity": [
            {"date": day, "equity": value} for day, value in zip(days, values)]}], trading_dates=days)
        self.assertEqual(stitched["metrics"]["oos_max_dd"], -0.6)
        self.assertEqual(stitched["metrics"]["oos_total_return"], 0.0)
        self.assertEqual(stitched["full_points"], 2002)
        self.assertLess(stitched["points"], 2002)
        self.assertEqual(len(stitched["return_intervals"]), 2001)
        self.assertEqual(stitched["segments"], [{"start": days[0], "end": days[-1]}])
        self.assertEqual(stitched["return_intervals"][1000],
                         {"from": days[1000], "to": days[1001], "window": 7})

    def test_weekend_and_window_reset_add_no_observation(self):
        days = ["2023-06-01", "2023-06-02", "2023-06-05", "2023-06-06", "2023-06-07"]
        values = [[1.0, 1.10], [1.0, 0.95], [1.0]]
        results = []
        first = 0
        for index, row in enumerate(values):
            results.append({"index": index, "test_start": days[first], "equity": [
                {"date": days[first + i], "equity": v} for i, v in enumerate(row)]})
            first += len(row)
        result = ve.stitch_equity(results, trading_dates=days)
        expected = np.array([0.10, -0.05])
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["points"], len(days))
        self.assertEqual(result["return_intervals"], [
            {"from": days[0], "to": days[1], "window": 0},
            {"from": days[2], "to": days[3], "window": 1},
        ])
        self.assertAlmostEqual(result["metrics"]["oos_sharpe"],
                               expected.mean() / expected.std(ddof=1) * np.sqrt(252), places=4)

    def test_skipped_trading_date_is_a_gap_not_flat_return(self):
        days = ["2023-06-02", "2023-06-05", "2023-06-06", "2023-06-07"]
        stitched = ve.stitch_equity([
            {"test_start": days[0], "equity": [{"date": days[0], "equity": 100}]},
            {"test_start": days[2], "equity": [{"date": days[2], "equity": 100},
                                               {"date": days[3], "equity": 103}]},
        ], trading_dates=days)
        self.assertEqual(stitched["gaps"], [{"from": days[0], "to": days[2], "days": 4}])
        self.assertEqual(stitched["points"], 3)
        self.assertEqual(stitched["return_observations"], 1)
        self.assertAlmostEqual(stitched["metrics"]["oos_total_return"], 0.03)

    def test_duplicate_bars_and_equity_dates_rejected(self):
        days = list(_bars()["date"])
        days[10] = days[9]
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            ve.plan_windows(days, ve.WfaConfig())
        point = {"date": "2022-01-01", "equity": 1.0}
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            ve.stitch_equity([{"test_start": point["date"], "equity": [point, point]}])
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            ve.stitch_equity([{"test_start": point["date"], "equity": [point]}] * 2)


class HoldoutIntegrity(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ve, "VALIDATION_DIR", self.root))

    def test_default_deferred_then_one_open_and_overlap_denial(self):
        calls = []

        def spy(win, *args):
            if win.index == -1:
                calls.append(win)
            return _report(win, *args)

        deferred = _run(runner=spy, persist=True)
        self.assertEqual(deferred["holdout"]["status"], "deferred")
        self.assertTrue((self.root / holdout_access.FILENAME).exists())
        self.assertEqual(holdout_access.history(self.root, "600000"), [])
        self.assertGreater(deferred["development_access"]["intervals"], 0)
        first = _run(runner=spy, persist=True, evaluate_holdout=True)
        cfg = ve.WfaConfig(train_days=20, test_days=20, step_days=20, holdout_days=23,
                           cost_bps=25.0, strategy="momentum_breakout")
        denied = _run(cfg, runner=spy, persist=True, evaluate_holdout=True)
        repeated = _run(runner=spy, persist=True, evaluate_holdout=True)
        self.assertEqual(len(calls), 1)
        self.assertLess(calls[0].train_end, calls[0].test_start)
        self.assertEqual(first["holdout"]["mode"], "one_shot")
        self.assertEqual(first["holdout"]["status"], "ok")
        self.assertEqual(denied["holdout"]["status"], "locked")
        self.assertNotIn("total_return", denied["holdout"])
        self.assertEqual(repeated["holdout"]["status"], "locked")
        self.assertEqual(denied["holdout"]["access"]["conflicts"][0]["report_hash"], first["report_hash"])
        self.assertNotEqual(first["report_path"], repeated["report_path"])
        self.assertEqual(ve.load_report(first["report_hash"])["holdout"]["status"], "ok")
        self.assertEqual([event["state"] for event in holdout_access.history(self.root, "SH600000")],
                         ["denied", "denied", "opened", "reserved"])

    def test_persisted_snapshot_symbol_cannot_be_relabelled_to_bypass_lock(self):
        ref = "600000.XSHG/none/2023-01-01/2023-12-31/f1"
        first = _run(data_ref=ref, persist=True, evaluate_holdout=True)
        self.assertEqual(first["holdout"]["status"], "ok")
        alternate_ref = "SH600000/qfq/2023-01-01/2023-12-31/changed"
        second = _run(data_ref=alternate_ref, persist=True, evaluate_holdout=True)
        self.assertEqual(second["holdout"]["status"], "locked")
        self.assertEqual(second["holdout"]["access"]["conflicts"][0]["report_hash"], first["report_hash"])
        with self.assertRaisesRegex(ValueError, "symbol does not match"):
            _run(data_ref=ref.replace("600000", "600001"), persist=True, evaluate_holdout=True)

    def test_duplicate_holdout_dates_consume_but_do_not_release_metrics(self):
        def duplicate(win, *args):
            report = _report(win, *args)
            if win.index == -1:
                report["equity_curve"][2]["date"] = report["equity_curve"][1]["date"]
            return report

        result = _run(runner=duplicate, persist=True, evaluate_holdout=True)["holdout"]
        self.assertEqual(result["status"], "error")
        self.assertIn("duplicate dates", result["error"])
        self.assertNotIn("total_return", result)
        denied = _run(persist=True, evaluate_holdout=True)["holdout"]
        self.assertEqual(denied["status"], "locked")
        self.assertEqual(denied["access"]["conflicts"][0]["state"], "failed")

    def test_failed_attempt_stays_consumed_and_partial_oos_never_opens(self):
        def broken(win, *args):
            if win.index == -1:
                raise RuntimeError("fixture failure during holdout")
            return _report(win, *args)

        def partial(win, *args):
            if win.index == 0:
                raise RuntimeError("fixture failure during OOS")
            return _report(win, *args)

        not_opened = _run(runner=partial, persist=True, evaluate_holdout=True)
        self.assertEqual(not_opened["holdout"]["status"], "insufficient")
        self.assertEqual(holdout_access.history(self.root, "600000"), [])
        self.assertGreater(not_opened["development_access"]["intervals"], 0)
        result = _run(runner=broken, persist=True, evaluate_holdout=True)
        self.assertEqual(result["holdout"]["status"], "error")
        self.assertEqual(result["holdout"]["access"]["state"], "failed")
        denied = _run(persist=True, evaluate_holdout=True)
        self.assertEqual(denied["holdout"]["access"]["conflicts"][0]["state"], "failed")

    def test_concurrent_production_calls_only_run_one_holdout(self):
        entered = threading.Event()
        release = threading.Event()

        def gated(win, *args):
            if win.index == -1:
                entered.set()
                if not release.wait(10):
                    raise RuntimeError("test failed to release holdout")
            return _report(win, *args)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            first = pool.submit(_run, runner=gated, persist=True, evaluate_holdout=True)
            try:
                self.assertTrue(entered.wait(10))
                second = pool.submit(_run, runner=gated, persist=True, evaluate_holdout=True).result(10)
                self.assertEqual(second["holdout"]["status"], "locked")
                self.assertEqual(second["holdout"]["access"]["conflicts"][0]["state"], "reserved")
            finally:
                release.set()
        self.assertEqual(first.result()["holdout"]["status"], "ok")

    def test_old_holdout_is_imported_and_endpoint_overlap_blocks(self):
        (self.root / "abcdef123456.json").write_text(json.dumps({
            "schema_version": "v7.2.0", "symbol": "600000.XSHG",
            "holdout": {"status": "ok", "start": "2023-01-01", "end": "2023-02-01"},
        }), encoding="utf-8")
        args = {"symbol": "SH600000", "report_hash": "run", "data_fingerprint": "different",
                "frozen_spec": {"cost_bps": 25}}
        locked = holdout_access.reserve(self.root, start="2023-02-01", end="2023-03-01", **args)
        fresh = holdout_access.reserve(self.root, start="2023-02-02", end="2023-03-01", **args)
        self.assertEqual(locked["state"], "denied")
        self.assertEqual(locked["conflicts"][0]["state"], "legacy_opened")
        self.assertEqual(fresh["state"], "reserved")

    def test_offline_replay_is_labeled_and_unchanged_db_has_no_records(self):
        plain = _run(evaluate_holdout=True)["holdout"]
        self.assertEqual(plain["status"], "locked")
        self.assertNotIn("total_return", plain)
        replay = _run(evaluate_holdout=True, diagnostic_holdout_replay=True)["holdout"]
        self.assertEqual(replay["mode"], "diagnostic_replay")
        self.assertIs(replay["independent"], False)
        self.assertFalse((self.root / holdout_access.FILENAME).exists())
        untracked = _run(evaluate_holdout=True, diagnostic_holdout_replay=True,
                         data_ref="600000.SH/none/2023-01-01/2023-12-31/f1")["holdout"]
        self.assertEqual(untracked["status"], "locked")
        self.assertNotIn("total_return", untracked)

    def test_first_holdout_cannot_overlap_prior_development(self):
        cfg = ve.WfaConfig(train_days=20, test_days=20, step_days=20, holdout_days=0)
        enrolled = threading.Event()
        continue_research = threading.Event()

        def blocked_runner(win, *args):
            if win.index == 0:
                enrolled.set()
                if not continue_research.wait(10):
                    raise RuntimeError("test failed to release development")
            return _report(win, *args)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            prior = pool.submit(_run, cfg, runner=blocked_runner, persist=True)
            try:
                self.assertTrue(enrolled.wait(10))
                requested = pool.submit(_run, persist=True, evaluate_holdout=True).result(10)
                self.assertEqual(requested["holdout"]["status"], "locked")
                self.assertNotIn("total_return", requested["holdout"])
                access = requested["holdout"]["access"]
                self.assertEqual(access["conflicts"], [])
                hits = access["development_conflicts"]
                self.assertEqual(len(hits), 1)
                self.assertIn("test", {overlap["role"] for overlap in hits[0]["overlaps"]})
            finally:
                continue_research.set()
        self.assertEqual(prior.result()["development_access"]["request_id"], hits[0]["request_id"])

    def test_old_holdout_used_in_research_is_not_independent(self):
        cfg = ve.WfaConfig(train_days=20, test_days=20, step_days=20, holdout_days=24)
        bars = _bars(180)
        previous_cutoff = bars["date"][111].strftime("%Y-%m-%d")
        opens = []

        def spy(win, *args):
            if win.index == -1:
                opens.append(win)
            return _report(win, *args)

        def run(config, **kwargs):
            return ve.run_wfa("SH600000", config, bars=bars, scan_runner=_scan,
                              backtest_runner=spy, persist=True, **kwargs)

        opened = run(replace(cfg, as_of=previous_cutoff), evaluate_holdout=True)
        self.assertEqual(opened["holdout"]["status"], "ok")
        self.assertEqual(opened["holdout_reuse"]["status"], "clear")
        bare = run(replace(cfg, as_of=previous_cutoff, holdout_days=0))
        self.assertEqual(bare["holdout"]["status"], "not_configured")
        self.assertEqual(bare["holdout_reuse"]["status"], "exposed")
        self.assertIs(bare["holdout_reuse"]["independent"], False)
        self.assertTrue(any(overlap["role"] == "test" for conflict in bare["holdout_reuse"]["conflicts"]
                            for overlap in conflict["overlaps"]))
        later = run(cfg, evaluate_holdout=True)
        self.assertGreater(later["holdout"]["start"], opened["holdout"]["end"])
        self.assertEqual(later["holdout"]["status"], "locked")
        self.assertEqual(later["holdout"]["access"]["conflicts"], [])
        self.assertEqual(later["holdout"]["access"]["research_conflicts"][0]["report_hash"], opened["report_hash"])
        self.assertEqual({item["role"] for item in later["holdout_reuse"]["conflicts"][0]["overlaps"]},
                         {"train", "test"})
        self.assertEqual(len(opens), 1)

    def test_invalid_sqlite_fails_closed(self):
        (self.root / holdout_access.FILENAME).write_text("not sqlite", encoding="utf-8")
        opened = []

        def spy(win, *args):
            opened.append(win)
            return _report(win, *args)

        result = _run(runner=spy, persist=True, evaluate_holdout=True)
        self.assertEqual(result["holdout"]["status"], "locked")
        self.assertEqual(result["holdout_reuse"]["status"], "unknown")
        self.assertEqual(result["status"], ve.STATUS_INSUFFICIENT)
        self.assertFalse(opened)


class StatisticalIntegrity(unittest.TestCase):
    def test_single_trial_returns_psr_against_zero(self):
        result = overfit.deflated_sharpe([-0.01, 0.01] * 30, n_trials=1)
        self.assertEqual(result["expected_max_sharpe"], 0.0)
        self.assertEqual(result["dsr"], result["psr"])
        self.assertEqual(result["dsr"], 0.5)

    def test_bootstrap_has_initial_peak_and_never_wraps(self):
        result = overfit.block_bootstrap([-0.01] * 20, block=4, paths=24)
        self.assertEqual(result["curve"]["checkpoints"][0], 0)
        self.assertAlmostEqual(result["max_drawdown"]["p50"], 0.99 ** 20 - 1.0)
        self.assertEqual(result["candidate_start_count"], 17)
        segments = [np.full(20, -0.01), np.full(20, 0.03)]
        segmented = overfit.block_bootstrap(np.concatenate(segments), segments=segments, block=5, paths=24)
        self.assertEqual(segmented["candidate_start_count"], 32)
        self.assertEqual(segmented["eligible_segments"], 2)

    def test_sample_floors_and_no_adaptive_significance_claim(self):
        blocks = [np.linspace(-0.02, 0.04, 30) for _ in range(3)]
        insufficient = integrity_stats.assess(blocks, fills=2, complete=False, run_bootstrap=True)
        self.assertEqual(insufficient["status"], "insufficient")
        self.assertEqual(insufficient["bootstrap"]["status"], "insufficient")
        result = integrity_stats.assess(blocks, fills=12, complete=True, run_bootstrap=True)
        self.assertEqual(result["status"], "descriptive")
        self.assertEqual(result["bootstrap"]["status"], "ok")
        self.assertEqual(result["dsr"]["status"], "insufficient")
        self.assertIsNone(result["dsr"]["dsr"])
        self.assertEqual(result["fdr"]["status"], "not_applicable")
        self.assertIsNone(result["fdr"]["q_value"])


if __name__ == "__main__":
    unittest.main()
