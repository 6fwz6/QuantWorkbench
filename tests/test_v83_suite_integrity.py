"""Local Lab Suite input identity and development-exposure tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import pandas as pd

from workbench.core import holdout_access, lab_suite, validation_engine


class SuiteIntegrityTests(TestCase):
    def setUp(self):
        self.bars = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=350),
                                  "open": 10.0, "high": 11.0, "low": 9.0,
                                  "close": 10.0, "volume": 5000.0})

    def test_data_stamp_uses_more_than_close(self):
        for field in ("open", "high", "low", "volume"):
            with self.subTest(field=field):
                changed = self.bars.copy()
                changed.loc[0, field] += 0.125
                self.assertNotEqual(lab_suite._data_stamp(self.bars), lab_suite._data_stamp(changed))

    def test_suite_cache_and_execution_both_register_development(self):
        for cache_hit in (False, True):
            with self.subTest(cache_hit=cache_hit), TemporaryDirectory() as temp:
                root = Path(temp)
                checks = []

                def check_exposure(*args, **kwargs):
                    attempt = holdout_access.reserve(
                        root, symbol="600000.SH", start="2024-04-01", end="2024-05-01",
                        report_hash="holdout", data_fingerprint="bars", frozen_spec={})
                    self.assertEqual(attempt["state"], "denied")
                    self.assertEqual(attempt["development_conflicts"][0]["overlaps"][0]["role"], "lab_suite")
                    checks.append(attempt)
                    return {}

                with mock.patch.object(validation_engine, "VALIDATION_DIR", root),                      mock.patch.object(lab_suite, "_bars", return_value=self.bars),                      mock.patch.object(lab_suite, "load_cached", return_value={"status": "ok"} if cache_hit else {}),                      mock.patch.object(lab_suite, "save_cache", return_value=""),                      mock.patch.object(lab_suite, "_wfa", side_effect=check_exposure),                      mock.patch.object(lab_suite, "_regime", return_value={}),                      mock.patch.object(lab_suite, "_sensitivity", return_value={}):
                    result = lab_suite.run_suite("600000", as_of="2025-06-01")
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["development_access"]["intervals"], 1)
                if cache_hit:
                    self.assertTrue(result["cached"])
                    self.assertEqual(checks, [])
                    check_exposure()
                self.assertTrue(checks)

    def test_missing_registry_does_not_run_or_return_cached_experiment(self):
        with mock.patch.object(lab_suite, "_bars", return_value=self.bars),              mock.patch.object(holdout_access, "record_research", side_effect=OSError("unavailable")),              mock.patch.object(lab_suite, "load_cached") as cache,              mock.patch.object(lab_suite, "_wfa") as wfa:
            result = lab_suite.run_suite("600000", as_of="2025-06-01")
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["strategies"], [])
        cache.assert_not_called()
        wfa.assert_not_called()
