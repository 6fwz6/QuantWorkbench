# -*- coding: utf-8 -*-
"""V8.4.0: immutable sweep archives, pool evidence and provenance hand-off."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from workbench.core import factor_engine, lab_context, market_diagnosis

ROOT = Path(__file__).resolve().parents[1]


def _sweep(run_id: str = "run-001", caption: str = "布林带均值回归") -> dict:
    return {
        "run_id": run_id,
        "generated_at": "2026-12-03T19:35:05+08:00",
        "strategy": "bb_mean_reversion",
        "caption": caption,
        "source": "duckdb_daily",
        "window": {"start": "2024-01-01", "end": "2024-12-31",
                   "effective_end": "2024-12-31", "as_of": "2024-12-31"},
        "spec": {"window": 20},
        "costs": {"cost_bps": 10.0},
        "requested": 3,
        "funnel": {"requested": 3, "ran": 2, "missing": 1, "short": 0, "other": 0},
        "rows": [
            {"symbol": "600000", "total_return": 0.2, "sharpe": 1.1,
             "max_drawdown": 0.1, "trades": 6},
            {"symbol": "000001", "total_return": -0.1, "sharpe": -0.2,
             "max_drawdown": 0.2, "trades": 4},
        ],
        "errors": [{"symbol": "600004", "error": "no bars"}],
        "data_provenance": {
            "source": "duckdb_daily", "adjust": "none",
            "pool_as_of": "2024-12-31", "pool_last_day": "2024-12-31",
            "coverage": {"requested": 3, "returned": 2, "valid": 2,
                         "valid_coverage_ratio": 2 / 3},
        },
        "coverage": {"requested": 3, "returned": 2, "valid": 2,
                     "valid_coverage_ratio": 2 / 3, "no_failures": False},
        "data_health": {"checked": 2, "passed": 2, "blocked": 0, "warned": 1,
                        "blocked_samples": [], "warning_samples": []},
        "pool_snapshot": [{"rank": 1, "symbol": "600000", "avg_turnover": 1e9,
                           "sessions": 20, "first_day": "2024-12-02",
                           "last_day": "2024-12-31"}],
    }


class SweepArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "sweeps"

    def tearDown(self):
        self.tmp.cleanup()

    def test_archive_roundtrip_and_never_overwrites(self):
        payload = _sweep()
        path = lab_context.archive_sweep(payload, self.root)
        self.assertTrue(path.is_file())
        loaded = lab_context.load_sweep_archive("run-001", self.root)
        self.assertEqual(loaded["run_id"], "run-001")
        self.assertEqual(loaded["archive_schema_version"], "v8.4.0")
        self.assertEqual(loaded["archive_path"], str(path))
        original = json.loads(path.read_text(encoding="utf-8"))
        again = lab_context.archive_sweep(_sweep(caption="不应覆盖"), self.root)
        self.assertEqual(again, path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)
        self.assertEqual(loaded["data_health"]["passed"], 2)

    def test_invalid_run_ids_are_rejected(self):
        for bad in ("", "../escape", "a/b", "a b", "x" * 65):
            with self.assertRaises(ValueError):
                lab_context.sweep_archive_path(bad, self.root)
        with self.assertRaises(ValueError):
            lab_context.archive_sweep({"rows": []}, self.root)

    def test_list_skips_corrupt_and_mismatched_files(self):
        lab_context.archive_sweep(_sweep("good-1"), self.root)
        lab_context.archive_sweep(_sweep("good-2"), self.root)
        (self.root / "broken.json").write_text("{not json", encoding="utf-8")
        (self.root / "mismatch.json").write_text(
            json.dumps(_sweep("other-id")), encoding="utf-8")
        items = lab_context.list_sweeps(limit=10, directory=self.root)
        self.assertEqual([item["run_id"] for item in items], ["good-2", "good-1"])
        self.assertEqual(lab_context.load_sweep_archive("mismatch", self.root), {})
        self.assertEqual(lab_context.load_sweep_archive("broken", self.root), {})
        self.assertEqual(len(lab_context.list_sweeps(limit=1, directory=self.root)), 1)

    def test_snapshot_preserves_provenance_and_health(self):
        snapshot = market_diagnosis.build_snapshot(_sweep())
        self.assertEqual(snapshot["data_provenance"]["pool_last_day"], "2024-12-31")
        self.assertEqual(snapshot["data_health"]["passed"], 2)
        self.assertAlmostEqual(snapshot["coverage"]["valid_coverage_ratio"], 2 / 3)
        self.assertEqual(snapshot["stats"]["valid"], 2)


class _FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class LiquidityDetailTest(unittest.TestCase):
    def test_detail_keeps_order_evidence_and_dedupes(self):
        rows = [
            ("600000.SH", 9.0e8, 20, "2024-05-06", "2024-06-03"),
            ("600000.SH", 8.0e8, 20, "2024-05-06", "2024-06-03"),
            ("000001.SZ", 7.0e8, 18, "2024-05-08", "2024-06-03"),
        ]
        con = Mock()
        con.execute.return_value = _FakeResult(rows)
        with patch("workbench.core.market_dump.latest_trade_date", return_value="2024-06-03"):
            detail = factor_engine.liquidity_pool_detail(3, as_of="2024-06-03", con=con)
        con.close.assert_not_called()
        self.assertEqual([item["symbol"] for item in detail], ["600000", "000001"])
        self.assertEqual([item["rank"] for item in detail], [1, 2])
        self.assertEqual(detail[0]["sessions"], 20)
        self.assertEqual(detail[0]["last_day"], "2024-06-03")
        self.assertEqual(con.execute.call_args.args[1], ["2024-06-03", 3])
        with patch.object(factor_engine, "liquidity_pool_detail", return_value=detail):
            self.assertEqual(factor_engine.liquidity_pool(3, as_of="2024-06-03", con=con),
                             ["600000", "000001"])


class SweepTraceSourceTest(unittest.TestCase):
    def test_app_and_diagnosis_expose_archives_and_provenance(self):
        app = (ROOT / "app.py").read_text(encoding="utf-8")
        for text in ("research.sweep", "data_provenance", "data_health",
                     "pool_snapshot", "lab_sweep_archive_select"):
            self.assertIn(text, app)
        core = ROOT / "workbench" / "core"
        repository = (core / "data_repository.py").read_text(encoding="utf-8")
        engine = (core / "research_engine.py").read_text(encoding="utf-8")
        service = (core / "research_service.py").read_text(encoding="utf-8")
        self.assertIn("factor_engine.liquidity_pool_detail(", repository)
        self.assertIn("preflight.check_bars(bars, as_of=window.effective_end)", engine)
        self.assertIn("lab_context.archive_sweep(result)", service)
        page = (ROOT / "workbench" / "ui" / "market_diagnosis_page.py").read_text(encoding="utf-8")
        for text in ("list_sweeps", "load_sweep_archive", "数据口径",
                     "这份批次未记录数据版本与组池快照"):
            self.assertIn(text, page)


class SweepTracePanelTest(unittest.TestCase):
    def test_panel_renders_provenance_health_and_frozen_pool(self):
        from streamlit.testing.v1 import AppTest

        batch = _sweep("run-panel")
        batch["coverage"] = dict(batch["coverage"], errors=1, missing=1,
                                 short=0, other=0, data_gate_blocked=0)
        app = AppTest.from_string(
            "from app import _market_sweep_panel\n_market_sweep_panel()"
        )
        app.session_state["lab_sweep"] = batch
        app.session_state["lab_sweep_origin"] = "archive"
        app.session_state["lab_sweep_pool"] = ["600000"]
        app.run(timeout=180)
        self.assertFalse(app.exception)
        texts = [item.value for item in app.markdown]
        self.assertTrue(any("数据口径与批次溯源" in text for text in texts))
        self.assertTrue(any("冻结组池" in text for text in texts))
        captions = [item.value for item in app.caption]
        self.assertTrue(any("来源 本地 DuckDB 日线（不复权）" in text for text in captions))
        self.assertTrue(any("按 run_id 归档回看" in text for text in captions))
        self.assertTrue(any("未完成 1 只（无区间日线 1 只、日线不足 0 只" in item.value
                            for item in app.warning))
        labels = [item.label for item in app.metric]
        for label in ("体检通过", "有警告", "被阻断", "未及体检"):
            self.assertIn(label, labels)


if __name__ == "__main__":
    unittest.main()
