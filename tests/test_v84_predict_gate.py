# -*- coding: utf-8 -*-
"""V8.4 RI-20 gate: purged CV must isolate labels by real maturity.

The purge in `workbench/core/predict.py` used to drop a fixed number of union
trading dates. A label, however, matures on the *symbol's own* fifth forward bar,
so a suspended symbol can mature a training label inside the test block. These
tests drive the real `predict.build_panel` / `predict.run` path; only the PIT
loader, the snapshot verifier and the LightGBM fitter are deterministic doubles.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from workbench.core import predict

TRACE = pd.bdate_range("2023-01-02", periods=520)
BENCH = "B_BENCH"
SPARSE = "A_SPARSE"
# Symbol A_SPARSE is suspended on these calendar days; the gap crosses the fold
# boundary at 2024-02-05.
SUSPEND = set(range(278, 290))


def _frame(days, base):
    rows = []
    for i, day in enumerate(days):
        close = base * (1.0 + 0.0007 * i) + 0.05 * math.sin(i * 0.7)
        volume = 1.0e6 * (1.0 + 0.3 * math.sin(i * 1.3))
        rows.append(
            {
                "date": pd.Timestamp(day),
                "open": close * (0.999 + 0.001 * math.sin(i * 0.3)),
                "high": close * 1.004,
                "low": close * 0.996,
                "close": close,
                "volume": volume,
                "amount": close * volume,
            }
        )
    return pd.DataFrame(rows)


def _make_bars(suspend=()):
    skip = set(suspend)
    sparse_days = [day for i, day in enumerate(TRACE) if i not in skip]
    return {BENCH: _frame(list(TRACE), 4.0), SPARSE: _frame(sparse_days, 10.0)}


class _FakeBooster:
    def __init__(self, n_features):
        self.n_features = n_features

    def predict(self, X, num_iteration=None):
        return np.full(len(X), 0.5, dtype=float)

    def current_iteration(self):
        return 1

    def feature_importance(self, importance_type="gain"):
        return np.ones(self.n_features, dtype=float)


def _fake_fit_fold(X_train, y_train, X_valid):
    return _FakeBooster(X_train.shape[1]), np.full(len(X_valid), 0.5, dtype=float)


class _RunCase(unittest.TestCase):
    suspend = ()

    def _run(self):
        bars = _make_bars(self.suspend)
        self.bars = bars
        captured = {}
        real_build = predict.build_panel

        def recording_build(*args, **kwargs):
            panel, audit = real_build(*args, **kwargs)
            captured["panel"] = panel
            return panel, audit

        def load_bars(symbol, start="1990-01-01", end="2100-01-01", as_of=None, adjust="none"):
            out = bars[symbol]
            out = out[out["date"] >= pd.Timestamp(start).normalize()]
            out = out[out["date"] <= pd.Timestamp(end).normalize()]
            if as_of:
                out = out[out["date"] <= pd.Timestamp(as_of).normalize()]
            return out.reset_index(drop=True).copy()

        def snapshot(symbol, start, end, as_of=None, adjust="none"):
            last = bars[symbol]["date"].max()
            return {
                "data_ref": "ref:test:%s" % symbol,
                "audit": {
                    "pit_ok": True,
                    "lookahead_rows": 0,
                    "frame_sha1_10": "test000000",
                    "window_coverage": 1.0,
                    "cache_last": last.strftime("%Y-%m-%d"),
                },
                "source": "test-double",
            }

        end = TRACE[-1].strftime("%Y-%m-%d")
        with mock.patch.object(predict.data, "load_bars", load_bars), \
                mock.patch.object(predict.data, "snapshot", snapshot), \
                mock.patch.object(predict.data, "verify_ref",
                                  lambda ref, adjust=None: {"ok": True}), \
                mock.patch.object(predict, "build_panel", recording_build), \
                mock.patch.object(predict, "_fit_fold", _fake_fit_fold), \
                mock.patch.object(predict, "RUN_DIR", Path(tempfile.mkdtemp(prefix="v84_gate_"))):
            payload = predict.run(symbols=[BENCH, SPARSE], start="2023-01-01", end=end, as_of=end)
        return payload, captured["panel"]

    def _fold_dates(self, panel):
        dates = np.array(sorted(panel["date"].unique()))
        block = len(dates) // (predict.N_SPLITS + 1)
        edges = [block * i for i in range(predict.N_SPLITS + 1)] + [len(dates)]
        return dates, edges

    @staticmethod
    def _candidate(dates, edges, k):
        idx = int(edges[k + 1])
        start = pd.Timestamp(dates[idx])
        dates_before = [pd.Timestamp(d) for d in dates[: max(0, idx - predict.PURGE_DAYS)]]
        return start, dates_before

    def _independent_leaks(self, candidate, test_start):
        """Rows whose label matures at/after the test window, measured from bars."""
        leaks = 0
        for frame in self.bars.values():
            own = [pd.Timestamp(d) for d in frame["date"]]
            pos = {d: i for i, d in enumerate(own)}
            for day in candidate:
                i = pos.get(day)
                if i is None or i + predict.LABEL_HORIZON >= len(own):
                    continue
                if own[i + predict.LABEL_HORIZON] >= test_start:
                    leaks += 1
        return leaks


class LabelMaturityTest(_RunCase):
    suspend = SUSPEND

    def test_label_end_is_the_symbols_own_fifth_forward_bar(self):
        bars = _make_bars(self.suspend)[SPARSE]
        feats = predict.make_features(bars).reset_index(drop=True)
        own = [pd.Timestamp(d) for d in bars["date"]]
        horizon = predict.LABEL_HORIZON
        self.assertGreater(len(own), horizon + 60)
        for i in range(len(own) - horizon):
            self.assertEqual(pd.Timestamp(feats.loc[i, "label_end"]), own[i + horizon])
            expected = float(bars["close"].iloc[i + horizon]) / float(bars["close"].iloc[i]) - 1.0
            self.assertAlmostEqual(float(feats.loc[i, "fwd_ret_5d"]), expected, places=12)
        for i in range(len(own) - horizon, len(own)):
            self.assertTrue(pd.isna(feats.loc[i, "label_end"]))

    def test_label_end_crosses_a_suspension_gap(self):
        bars = _make_bars(self.suspend)[SPARSE]
        feats = predict.make_features(bars).reset_index(drop=True)
        row = sorted(SUSPEND)[0] - predict.LABEL_HORIZON
        self.assertEqual(pd.Timestamp(feats.loc[row, "label_end"]), pd.Timestamp(TRACE[290]))


class SparseCalendarPurgeTest(_RunCase):
    suspend = SUSPEND

    def test_every_late_training_label_is_purged(self):
        payload, panel = self._run()
        dates, edges = self._fold_dates(panel)
        total_purged = 0
        for k, record in enumerate(payload["cv"]["folds"]):
            test_start, candidate = self._candidate(dates, edges, k)
            self.assertEqual(record["train_dates"], len(candidate))
            self.assertEqual(record["purge_rule"], "label_maturity")
            expected = self._independent_leaks(candidate, test_start)
            self.assertEqual(
                record["purged_label_overlap_rows"], expected,
                "fold %d purged %r rows, calendar says %r"
                % (k + 1, record["purged_label_overlap_rows"], expected),
            )
            total_purged += expected
            if record["train_rows"]:
                self.assertLess(pd.Timestamp(record["train_last_label_end"]), test_start)
        self.assertGreater(total_purged, 0, "fixture must exercise the suspension gap")

    def test_panel_never_keeps_an_immature_row(self):
        """Every kept label matures no later than the last bar of the universe."""
        _, panel = self._run()
        last_bar = max(pd.Timestamp(frame["date"].max()) for frame in self.bars.values())
        self.assertLessEqual(pd.Timestamp(panel["label_end"].max()), last_bar)
        self.assertEqual(int(panel["label_end"].isna().sum()), 0)


class ContiguousCalendarTest(_RunCase):
    suspend = ()

    def test_purge_leaves_a_continuous_calendar_untouched(self):
        payload, panel = self._run()
        dates, edges = self._fold_dates(panel)
        for k, record in enumerate(payload["cv"]["folds"]):
            test_start, candidate = self._candidate(dates, edges, k)
            self.assertEqual(record["train_dates"], len(candidate))
            self.assertEqual(record["train_dates_used"], record["train_dates"])
            self.assertEqual(record["purged_label_overlap_rows"], 0)
            self.assertEqual(self._independent_leaks(candidate, test_start), 0)
            self.assertLess(pd.Timestamp(record["train_last_label_end"]), test_start)


if __name__ == "__main__":
    unittest.main(verbosity=2)
