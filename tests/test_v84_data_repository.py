# -*- coding: utf-8 -*-
"""V8.4 DataRepository：显式来源、PIT 时点、content vs observed 版本边界。

覆盖：
- 无 source 一律 SOURCE_REQUIRED，不做隐式跨源回退；
- CSV 保留 V8.3 PIT/data_ref 语义（顶层键不变），cutoff 之后的 bar 永不出现；
- DuckDB 只有 observed 文件 stat 版本，空窗口返回空帧而不是伪造行；
- market_session 同一只读事务服务海选池与 bars，sweep_pool 原样复用
  factor_engine.liquidity_pool_detail 的字段与筛序；
- 公司行为只有 ex-date：pit_mode=ex_date_only，不可当严格 PIT；
- 缺失 DuckDB 库报 SOURCE_UNAVAILABLE，不回退 CSV；
- market_snapshot_hash 只对静止整文件给 SHA-256（content_file）。
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from workbench.core import market_dump
from workbench.core.data_repository import (
    BAR_COLUMNS,
    RAW_BATCH_COLUMNS,
    DataRepository,
    RepositoryError,
    SOURCE_CSV,
    SOURCE_DUCKDB,
)


def _csv_payload(days) -> pd.DataFrame:
    rows = []
    for index, day in enumerate(days):
        close = round(10.0 + index * 0.05, 2)
        rows.append({
            "date": pd.Timestamp(day).strftime("%Y-%m-%d"),
            "open": close - 0.03,
            "high": close + 0.08,
            "low": close - 0.08,
            "close": close,
            "volume": 1_000_000.0,
            "amount": 10_000_000.0,
            "pct_chg": 0.5,
        })
    return pd.DataFrame(rows)


class CsvRepositoryTest(unittest.TestCase):
    """隔离到临时 CACHE_DIR，不触碰生产 data/cache。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from workbench.core import data as data_module

        self.data_module = data_module
        self.qm = data_module.qm
        self.cache_dir = Path(self.tmp.name) / "cache"
        self.cache_dir.mkdir()
        self._saved_cache = self.qm.CACHE_DIR
        self.qm.CACHE_DIR = self.cache_dir
        self.addCleanup(self._restore_cache)
        self.days = pd.bdate_range("2024-01-02", periods=80)
        self.write_cache()
        self.repo = DataRepository()

    def _restore_cache(self):
        self.qm.CACHE_DIR = self._saved_cache

    def write_cache(self, symbol: str = "600000", adjust: str = "none", days=None):
        frame = _csv_payload(days if days is not None else self.days)
        csv_path, meta_path = self.qm._cache_paths(symbol, adjust)
        frame.to_csv(csv_path, index=False)
        cached = self.qm._read_cache(csv_path)
        sha1 = hashlib.sha1(cached.to_csv(index=False).encode("utf-8")).hexdigest()
        meta = {
            "symbol": symbol,
            "adjust": adjust,
            "name": "测试标的",
            "rows": int(len(cached)),
            "first": cached["date"].min().strftime("%Y-%m-%d"),
            "last": cached["date"].max().strftime("%Y-%m-%d"),
            "sha1": sha1,
            "updated_at": "2024-07-01T00:00:00",
            "volume_unit": "shares",
            "volume_unit_factor": 1.0,
            "amount_unit": "CNY",
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return csv_path, meta

    def test_bars_requires_explicit_source(self):
        result = self.repo.bars("600000", "2024-01-02", "2024-12-31", source=None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "SOURCE_REQUIRED")
        self.assertIsNone(result["provenance"])
        unknown = self.repo.bars("600000", "2024-01-02", "2024-12-31", source="sqlite")
        self.assertEqual(unknown["error"]["code"], "UNSUPPORTED_SOURCE")

    def test_csv_bars_pit_window_and_content_version(self):
        result = self.repo.bars(
            "600000", "2024-01-02", "2024-12-31", source=SOURCE_CSV, cutoff="2024-02-01"
        )
        self.assertTrue(result["ok"], result.get("error"))
        frame = result["bars"]
        self.assertEqual(list(frame.columns), BAR_COLUMNS)
        self.assertTrue(len(frame) > 0)
        self.assertLessEqual(frame["date"].max().strftime("%Y-%m-%d"), "2024-02-01")
        self.assertEqual(result["window"]["effective_end"], "2024-02-01")
        version = result["provenance"]["version"]
        self.assertEqual(version["kind"], "content")
        self.assertTrue(version["reliable"])
        self.assertEqual(len(version["value"]), 40)
        self.assertIn(result["coverage"]["status"], {"short", "ok", "gaps"})
        self.assertTrue((frame["volume"] == 1_000_000.0).all())

    def test_csv_pit_empty_and_missing_cache_are_domain_errors(self):
        empty = self.repo.bars(
            "600000", "2023-01-02", "2023-12-29", source=SOURCE_CSV, cutoff="2023-06-30"
        )
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["error"]["code"], "PIT_EMPTY")
        missing = self.repo.bars(
            "000000", "2024-01-02", "2024-02-01", source=SOURCE_CSV, cutoff="2024-02-01"
        )
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["error"]["code"], "CSV_CACHE_MISSING")

    def test_invalid_adjust_and_window_are_explicit(self):
        bad_adjust = self.repo.bars(
            "600000", "2024-01-02", "2024-02-01", source=SOURCE_CSV, adjust="qfq_as_of"
        )
        self.assertEqual(bad_adjust["error"]["code"], "INVALID_ADJUST")
        reversed_window = self.repo.bars(
            "600000", "2024-03-01", "2024-02-01", source=SOURCE_CSV
        )
        self.assertEqual(reversed_window["error"]["code"], "INVALID_WINDOW")
        non_iso = self.repo.bars("600000", "2024/01/02", "2024-02-01", source=SOURCE_CSV)
        self.assertEqual(non_iso["error"]["code"], "INVALID_WINDOW")

    def test_pit_snapshot_keeps_v83_keys_and_ref_checksum(self):
        result = self.repo.pit_snapshot(
            "600000", "2024-01-02", "2024-12-31", cutoff="2024-03-01"
        )
        self.assertTrue(result["ok"], result.get("error"))
        for key in ("ok", "data_ref", "symbol", "adjust", "adjust_note", "audit",
                    "head", "tail", "fetch", "fetched_at", "source", "csv_path"):
            self.assertIn(key, result)
        self.assertIn("provenance", result)
        parts = result["data_ref"].split("/")
        self.assertEqual(len(parts), 5)
        self.assertEqual(parts[3], "2024-03-01")
        self.assertIn("frame_sha1_10", result["audit"])
        self.assertTrue(result["audit"]["pit_ok"])

        prepared = self.repo.prepare_pit_ref(result["data_ref"])
        self.assertTrue(prepared["ok"], prepared.get("error"))
        self.assertEqual(len(prepared["bars"]), result["rows"])
        self.assertEqual(prepared["provenance"]["version"]["kind"], "content")

        prefix = result["data_ref"].rsplit("/", 1)[0]
        tampered = self.repo.prepare_pit_ref(prefix + "/0000000000")
        self.assertFalse(tampered["ok"])
        self.assertEqual(tampered["error"]["code"], "REF_CHECKSUM_MISMATCH")
        self.assertEqual(len(tampered["bars"]), 0)

    def test_csv_metadata_and_quality(self):
        metadata = self.repo.metadata("600000", source=SOURCE_CSV)
        self.assertTrue(metadata["ok"], metadata.get("error"))
        self.assertTrue(metadata["available"])
        self.assertEqual(metadata["span"]["rows"], 80)
        self.assertEqual(metadata["provenance"]["version"]["kind"], "content")

        quality = self.repo.quality(
            "600000", "2024-01-02", "2024-12-31", source=SOURCE_CSV, cutoff="2024-03-01"
        )
        self.assertTrue(quality["ok"], quality.get("error"))
        self.assertIn(quality["status"], {"ok", "warn", "fail"})
        names = {check["name"] for check in quality["checks"]}
        self.assertIn("pit_ok", names)
        self.assertTrue(quality["audit"]["pit_ok"])


class DuckdbRepositoryTest(unittest.TestCase):
    """临时 DuckDB：20 个会话、两只股票、一只 ETF、一条除权事件。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "market.duckdb"
        self.days = list(pd.bdate_range("2024-06-03", periods=20))
        self.cutoff = "2024-06-28"
        stamps = [int(pd.Timestamp(day).value // 1_000_000) for day in self.days]
        self.stamps = stamps
        con = duckdb.connect(str(self.db_path))
        try:
            market_dump.ensure_schema(con)
            rows = []
            for index, day in enumerate(self.days):
                day_text = pd.Timestamp(day).strftime("%Y-%m-%d")
                for thscode, base, turnover in (
                    ("600000.SH", 10.0, 100.0),
                    ("000001.SZ", 5.0, 200.0),
                    ("510300.SH", 3.0, 100_000.0),
                ):
                    rows.append([
                        thscode, day_text, stamps[index],
                        base, base + 0.2, base - 0.2, base + 0.1,
                        1_000_000.0, turnover, "CNY", "1d", "none",
                        pd.Timestamp("2024-06-29 00:00:00"),
                    ])
            con.executemany(
                "INSERT INTO daily_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
            con.execute(
                "INSERT INTO adj_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ["600000.SH", stamps[5], "2024-06-10", 0.1, 0.0, 0.0, 0.0,
                 "CNY", 10.0, 0.5, "unit test event"],
            )
            con.execute(
                "INSERT INTO ticker_meta VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ["600000.SH", "600000", "测试标的", "工业", pd.Timestamp("2024-06-29 00:00:00"),
                 "unit-test", "shares", 1.0],
            )
            con.execute("CHECKPOINT")
        finally:
            con.close()
        self.repo = DataRepository(db_path=self.db_path)

    def test_duckdb_bars_observed_version_and_empty_window(self):
        result = self.repo.bars(
            "600000", "2024-06-01", "2024-06-30", source=SOURCE_DUCKDB, cutoff=self.cutoff
        )
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(list(result["bars"].columns), BAR_COLUMNS)
        self.assertEqual(len(result["bars"]), 20)
        version = result["provenance"]["version"]
        self.assertEqual(version["kind"], "observed")
        self.assertFalse(version["reliable"])
        self.assertTrue(result["provenance"]["generation"]["session_id"])
        self.assertEqual(result["coverage"]["status"], "short")

        empty = self.repo.bars(
            "600000", "2019-01-01", "2019-12-31", source=SOURCE_DUCKDB, cutoff="2019-12-31"
        )
        self.assertTrue(empty["ok"], empty.get("error"))
        self.assertEqual(len(empty["bars"]), 0)
        self.assertEqual(empty["coverage"]["status"], "empty")

    def test_batch_bars_is_raw_only(self):
        result = self.repo.batch_bars(
            ["600000", "000001"], "2024-06-01", "2024-06-30", cutoff=self.cutoff
        )
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(list(result["bars"].columns), RAW_BATCH_COLUMNS)
        self.assertEqual(result["coverage"]["requested"], 2)
        self.assertEqual(result["coverage"]["counts"]["ready"], [])
        blocked = self.repo.batch_bars(
            ["600000"], "2024-06-01", "2024-06-30", cutoff=self.cutoff, adjust="qfq"
        )
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["error"]["code"], "UNSUPPORTED_BATCH_ADJUST")

    def test_market_session_sweep_pool_and_shared_generation(self):
        with self.repo.market_session(cutoff=self.cutoff) as session:
            observed = session.observed()
            self.assertTrue(observed["pinned_transaction"])
            self.assertEqual(observed["observation_kind"], "file_stat")
            self.assertFalse(observed["reliable"])

            pool = session.sweep_pool(5, cutoff=self.cutoff)
            self.assertIsInstance(pool, list)
            self.assertEqual([item["symbol"] for item in pool], ["000001", "600000"])
            first = pool[0]
            self.assertEqual(
                list(first.keys()),
                ["rank", "symbol", "avg_turnover", "sessions", "first_day", "last_day"],
            )
            self.assertEqual(first["rank"], 1)
            self.assertAlmostEqual(first["avg_turnover"], 200.0)
            self.assertEqual(first["sessions"], 20)
            self.assertEqual(first["first_day"], "2024-06-03")
            self.assertEqual(first["last_day"], "2024-06-28")

            bars = session.bars("600000", "2024-06-01", "2024-06-30", cutoff=self.cutoff)
            self.assertTrue(bars["ok"], bars.get("error"))
            self.assertEqual(len(bars["bars"]), 20)
            self.assertEqual(
                bars["provenance"]["generation"]["session_id"], observed["session_id"]
            )
            self.assertEqual(
                session.sweep_pool_codes(5, cutoff=self.cutoff), ["000001", "600000"]
            )

        with self.repo.market_session(cutoff=self.cutoff) as other:
            self.assertNotEqual(other.observed()["session_id"], observed["session_id"])

    def test_company_actions_ex_date_only(self):
        with self.repo.market_session(cutoff=self.cutoff) as session:
            result = session.company_actions("600000", cutoff=self.cutoff)
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["pit_mode"], "ex_date_only")
        self.assertFalse(result["publication_time_available"])
        self.assertFalse(result["usable_for_strict_pit"])
        self.assertEqual(len(result["events"]), 1)
        self.assertEqual(result["events"][0]["ex_date"], "2024-06-10")
        self.assertEqual(result["events"][0]["factor"], 0.5)

        before = self.repo.company_actions("600000", cutoff="2024-06-09")
        self.assertTrue(before["ok"], before.get("error"))
        self.assertEqual(before["events"], [])

    def test_metadata_and_quality(self):
        metadata = self.repo.metadata("600000", source=SOURCE_DUCKDB)
        self.assertTrue(metadata["ok"], metadata.get("error"))
        self.assertEqual(metadata["span"]["rows"], 20)
        self.assertEqual(metadata["span"]["first"], "2024-06-03")
        self.assertEqual(metadata["company_actions"]["events"], 1)
        self.assertEqual(metadata["name"], "测试标的")

        quality = self.repo.quality(
            "600000", "2024-06-01", "2024-06-30", source=SOURCE_DUCKDB, cutoff=self.cutoff
        )
        self.assertTrue(quality["ok"], quality.get("error"))
        self.assertIn(quality["status"], {"ok", "warn", "fail"})
        names = {check["name"] for check in quality["checks"]}
        self.assertIn("duplicate_dates", names)
        self.assertIn("pit_ok", names)

    def test_market_snapshot_hash_is_full_file_content(self):
        result = self.repo.market_snapshot_hash()
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["kind"], "content_file")
        self.assertEqual(result["method"], "full_file_sha256")
        self.assertTrue(result["value"].startswith("sha256:"))
        self.assertEqual(result["bytes"], self.db_path.stat().st_size)


class MissingSourceTest(unittest.TestCase):
    def test_missing_duckdb_never_falls_back_to_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = DataRepository(db_path=Path(tmp) / "absent.duckdb")
            result = repo.bars(
                "600000", "2024-06-01", "2024-06-30", source=SOURCE_DUCKDB, cutoff="2024-06-28"
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["code"], "SOURCE_UNAVAILABLE")
            self.assertIsNone(result["provenance"])
            status = repo.source_status(SOURCE_DUCKDB)
            self.assertFalse(status["status"]["available"])
            capabilities = repo.capabilities()
            self.assertTrue(capabilities["ok"])
            self.assertIn("versions", capabilities)
            with self.assertRaises(RepositoryError):
                repo.market_session(cutoff="2024-06-28")
            snapshot = repo.market_snapshot_hash()
            self.assertFalse(snapshot["ok"])
            self.assertEqual(snapshot["error"]["code"], "SOURCE_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
