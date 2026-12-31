"""Synthetic regression tests: no market service or portfolio account reads."""
from __future__ import annotations

import unittest

import pandas as pd

from workbench.core import portfolio_research_data as research, volume_units


class VolumePrefixTest(unittest.TestCase):
    def test_appending_future_bars_cannot_repair_past_missing_amount_dips(self):
        prefix = pd.DataFrame({"volume": [10.] * 20 + [30.], "amount": 0., "close": 10.})
        high_volume = pd.DataFrame({"volume": [10000.] * 30, "amount": 0., "close": 10.})
        # Different look-ahead path: a new full tail would reclassify all past rows.
        lots_tail = pd.DataFrame({"volume": [100.] * 60, "amount": 100000., "close": 10.})
        base, _ = volume_units.normalize_volume(prefix)
        self.assertEqual(base["volume"].iloc[-1], 30.)
        for future in (high_volume, lots_tail):
            with self.subTest(future=future["volume"].iloc[0]):
                longer, _ = volume_units.normalize_volume(pd.concat([prefix, future], ignore_index=True))
                pd.testing.assert_series_equal(base["volume"], longer["volume"].iloc[:len(prefix)])

    def test_mixed_units_use_only_same_bar_evidence(self):
        frame = pd.DataFrame({"volume": [30., 1000., 20., 15.],
                              "amount": [30000., 10000., 0., 15000.], "close": 10.})
        expected = [3000., 1000., 20., 1500.]
        for n in range(1, len(frame) + 1):
            normalized, _ = volume_units.normalize_volume(frame.iloc[:n])
            self.assertEqual(normalized["volume"].tolist(), expected[:n])
        normalized, _ = volume_units.normalize_volume(frame)
        again, _ = volume_units.normalize_volume(normalized)
        pd.testing.assert_frame_equal(normalized, again)
        self.assertEqual(frame["volume"].tolist(), [30., 1000., 20., 15.])


class BenchmarkEndpointsTest(unittest.TestCase):
    def _sample(self, missing_benchmark_day=None):
        days = pd.bdate_range("2025-01-06", periods=100)
        base = pd.DataFrame({"date": days, "close": [100. + n for n in range(len(days))], "amount": 100000.})
        frames = {
            "A": base,
            "B": base.loc[base["date"] != pd.Timestamp("2025-01-20")],
            "IDX": base.loc[base["date"] != missing_benchmark_day],
        }
        return research.load_sample(["A", "B"], days[0].date(), days[-1].date(),
                                    get_bars=lambda symbol, *args, **kwargs: frames[symbol],
                                    benchmark="IDX")

    def test_unmatched_interval_start_disables_comparison_only(self):
        sample = self._sample(pd.Timestamp("2025-01-21"))
        self.assertAlmostEqual(sample.returns.loc["2025-01-22", "A"], 112 / 111 - 1)
        self.assertIsNone(sample.benchmark_returns)
        self.assertIn("起点或终点", sample.benchmark_error)
        self.assertFalse(research.benchmark_stats(sample)["available"])

    def test_matching_intervals_keep_comparison(self):
        sample = self._sample()
        self.assertEqual(sample.benchmark_error, "")
        pd.testing.assert_series_equal(sample.benchmark_returns, sample.returns["A"], check_names=False)


if __name__ == "__main__":
    unittest.main()
