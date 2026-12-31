"""The community build must terminate even when a quote SDK never returns."""
import json
from datetime import datetime, timezone
import subprocess
import sys
import time
import unittest
from unittest import mock

from workbench.core.fetchers import config, industry, pool
from workbench.core.fetchers.base import DataSourceError, SourceTimeout


class ProviderDeadlineTests(unittest.TestCase):
    def test_import_cutoff_uses_shanghai_clock_instead_of_the_old_snapshot(self):
        from workbench.core.add_symbol import _import_end
        self.assertEqual(_import_end(datetime(2026, 12, 31, 7, 4, tzinfo=timezone.utc)), "2026-12-30")
        self.assertEqual(_import_end(datetime(2026, 12, 31, 7, 5, tzinfo=timezone.utc)), "2026-12-31")
        self.assertEqual(_import_end(datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)), "2026-12-25")

    def test_one_budget_covers_multiple_daily_segments(self):
        daily = {s.name: s.timeout for s in config.ordered_sources("daily")}
        amounts = {s.name: s.timeout for s in config.ordered_sources("amount")}
        self.assertGreaterEqual(daily["tencent"], 15)
        self.assertGreaterEqual(amounts["sohu"], 8)

    def test_sdk_lockup_does_not_capture_output_and_is_reaped(self):
        from workbench.core.fetchers import bounded
        original = sys.stdout
        # Replace the child with a slow local process. No external network.
        actual = subprocess.Popen
        spawned = []

        def fake_process(argv, *args, **kwargs):
            self.assertIsInstance(argv, list)
            self.assertFalse(kwargs.get("shell"))
            proc = actual([sys.executable, "-c", "import time;time.sleep(45)"], *args, **kwargs)
            spawned.append(proc)
            return proc

        start = time.monotonic()
        with mock.patch.object(subprocess, "Popen", side_effect=fake_process):
            with self.assertRaises(SourceTimeout):
                industry.fetch_industry("baostock", "600519", timeout=1.)
        self.assertLess(time.monotonic() - start, 8.)
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll())
        self.assertIs(sys.stdout, original)

    def test_sdk_failover_keeps_source_and_numbers(self):
        from workbench.core.fetchers import bounded
        config_rows = [config.SourceConfig("baostock", True, 2.),
                       config.SourceConfig("akshare", True, 2.)]
        reply = [["2024-01-04", 10., 10.25, 9.75, 10.1, 115.12, 115120.58]]
        with mock.patch.object(pool, "ordered_sources", return_value=config_rows), \
             mock.patch.object(pool.health, "record_attempt"), \
             mock.patch.object(bounded, "_exchange", side_effect=[
                 SourceTimeout("baostock", "deadline"), reply]) as child:
            frame, meta = pool.fetch_daily("600519", "2024-01-04", "2024-01-04")
        self.assertEqual(child.call_count, 2)
        self.assertEqual([a.source for a in meta.attempts], ["baostock", "akshare"])
        self.assertEqual([a.ok for a in meta.attempts], [False, True])
        self.assertEqual(frame.date.iloc[0].strftime("%Y-%m-%d"), "2024-01-04")
        self.assertEqual(frame.volume.iloc[0], 115.12)
        self.assertEqual(frame.amount.iloc[0], 115120.58)

    def test_strict_protocol_and_unknown_provider(self):
        from workbench.core.fetchers import bounded
        with mock.patch.object(subprocess, "run") as run:
            with self.assertRaises(DataSourceError):
                bounded.query("industry", "unknown", "600519", timeout=2.)
            run.assert_not_called()
            run.return_value = subprocess.CompletedProcess([], 0, stdout=b"broken\n")
            with self.assertRaises(DataSourceError):
                industry.fetch_industry("akshare", "600519", timeout=3.)
            run.return_value = subprocess.CompletedProcess([], 0, stdout=b'{"ok":true,"value":""}')
            with self.assertRaises(DataSourceError):
                industry.fetch_industry("baostock", "600519", timeout=3.)

    def test_amount_passes_only_the_requested_code_and_days(self):
        from workbench.core.fetchers import bounded
        from workbench.core.fetchers import amount
        with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=b'{"ok":true,"value":{"2024-01-04":123.45}}')) as run:
            out = amount.fetch_amount("akshare", "600519", "2024-01-04", "2024-01-04", timeout=3.)
        payload = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(out, {"2024-01-04": 123.45})
        self.assertEqual(payload["symbol"], "600519")
        self.assertFalse(set(payload) - {"name", "kind", "symbol", "start", "end", "timeout", "adjust"})
        self.assertNotIn("600519", run.call_args.args[0])
