"""Synthetic counterexamples for date and price-return boundaries (not market data)."""
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import duckdb
import pandas as pd

from workbench.core import bar_reader, factor_engine, historical_pool, market_dump, market_radar, radar_review


class RadarIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(":memory:")
        self.addCleanup(self.con.close)
        market_dump.ensure_schema(self.con)

    def bar(self, code, day, close, volume=100_000):
        millis = int(pd.Timestamp(day).timestamp() * 1000)
        self.con.execute(
            "INSERT INTO daily_bars(thscode,trade_date,date_ms,open,high,low,close,volume,turnover,adjusted) "
            "VALUES(?,?,?,?,?,?,?,?,?,'none')",
            [code, day, millis, close, close, close, close, volume, 2e8],
        )

    def test_historical_radar_unaffected_by_future_extreme_and_new_listing(self):
        days = list(pd.bdate_range(end="2024-03-04", periods=75).date)
        for i, day in enumerate(days):
            self.bar("600000.SH", day, 9.2 if i == 74 else (10.0 + (i % 3) / 50))
        params = {"top_n": 10, "min_turnover": 1e8}
        with patch.object(market_radar, "_name", side_effect=AssertionError("current name")), \
             patch.object(market_radar, "_join_ticker_meta", side_effect=AssertionError("current metadata")), \
             patch.object(market_radar, "_concept_strength", side_effect=AssertionError("current concepts")):
            a = market_radar.scan_market("2024-03-04", params, con=self.con)
            early_pool = historical_pool.reconstruct("2024-03-04", "2024-03-04", as_of="2024-03-04", limit=10, con=self.con)
            self.bar("600000.SH", date(2024, 3, 5), 9999)
            for i in range(25):
                self.bar("600002.SH", date(2024, 3, 5) + timedelta(days=i), 6666)
            b = market_radar.scan_market("2024-03-04", params, con=self.con)
            late_pool = historical_pool.reconstruct("2024-03-04", "2024-04-30", as_of="2024-03-04", limit=10, con=self.con)
        self.assertTrue(a["ok"], a)
        self.assertEqual([(m["symbol"], m["price"], m["date"]) for m in a["matches"]], [("600000", 9.2, "2024-03-04")])
        for key in ("matches", "skipped", "triggered", "candidates", "db", "db_symbols", "data_ref"):
            self.assertEqual(a[key], b[key], key)
        pd.testing.assert_frame_equal(early_pool.members, late_pool.members)
        pd.testing.assert_frame_equal(early_pool.days, late_pool.days)
        self.assertNotIn("600002.SH", late_pool.members.to_string(index=False))

    def test_duplicate_stock_day_cannot_inflate_liquidity_or_reach_radar_math(self):
        days = list(pd.bdate_range(end="2024-03-04", periods=100).date)
        for day in days:
            for code in ("600000.SH", "600001.SH", "600002.SH"):
                self.bar(code, day, 10)
        def duplicate(code, day):
            self.con.execute(
                "INSERT INTO daily_bars(thscode,trade_date,date_ms,open,high,low,close,volume,turnover,adjusted) "
                "VALUES(?,?,?,?,?,?,?,?,?,'none')",
                [code, day, int(pd.Timestamp(day).timestamp() * 1000) + 1000, 10, 11, 9, 10, 999, 9e9],
            )
        duplicate("600001.SH", days[-2])
        duplicate("600002.SH", days[-40])
        self.bar("510300.SH", date(2024, 3, 5), 2)
        raw = market_dump.scan_universe("2024-03-05", prefilter=False, con=self.con)
        self.assertEqual(raw["scan_date"], "2024-03-04")
        self.assertEqual({r["thscode"] for r in raw["candidates"]}, {"600000.SH", "600002.SH"})
        ranks = factor_engine.liquidity_pool_detail(10, as_of="2024-03-05", con=self.con)
        self.assertEqual({r["symbol"] for r in ranks}, {"600000", "600002"})
        out = market_radar.scan_market("2024-03-05", {"top_n": 10}, con=self.con)
        self.assertTrue(out["ok"], out)
        # Force the two SQL candidates into the exact stage independent of prefilter values.
        _, skipped, errors = market_radar._exact_candidates(
            raw["candidates"], raw["scan_date"], {}, con=self.con,
        )
        self.assertFalse(errors, errors)
        self.assertIn("重复证券交易日", next(x["reason"] for x in skipped if x["symbol"] == "600002"))

    def test_date_clip_and_ex_date_calibration_do_not_use_future_event(self):
        for d, close in [("2024-02-08", 10.0), ("2024-02-09", 5.0), ("2024-02-20", 6.0)]:
            self.bar("600000.SH", d, close)
        def event(day, factor):
            self.con.execute("INSERT INTO adj_events(thscode,ex_date_ms,ex_date,factor) VALUES (?,?,?,?)",
                             ["600000.SH", int(pd.Timestamp(day).timestamp() * 1000), day, factor])
        event("2024-02-09", 0.5)
        args = ("600000", "2024-02-08", "2024-02-20")
        raw = bar_reader.market_bars(*args, as_of="2024-2-9", con=self.con)
        self.assertEqual(raw.close.tolist(), [10.0, 5.0])
        frozen = bar_reader.market_bars(*args, as_of="2024-2-9", adjust="qfq_as_of", con=self.con)
        self.assertEqual(frozen.close.tolist(), [5.0, 5.0])
        event("2024-02-20", 0.25)
        self.con.execute("UPDATE adj_events SET factor=0.1 WHERE ex_date=DATE '2024-02-20'")
        check = bar_reader.market_bars(*args, as_of="2024-02-09", adjust="qfq_as_of", con=self.con)
        pd.testing.assert_frame_equal(frozen, check)
        self.assertEqual(frozen.volume.tolist(), raw.volume.tolist())
        with self.assertRaises(ValueError):
            bar_reader.market_bars(*args, as_of="2024-02-30", con=self.con)

    def test_market_benchmark_does_not_use_security_without_both_endpoints(self):
        for code, day, price in [("600000.SH", "2024-01-19", 100), ("600000.SH", "2024-01-22", 101),
                                 ("600000.SH", "2024-01-23", 100), ("600001.SH", "2024-01-19", 5),
                                 ("600001.SH", "2024-01-23", 50), ("510300.SH", "2024-01-22", 2),
                                 ("510300.SH", "2024-01-23", 200)]:
            self.bar(code, day, price)
        with patch.object(market_dump, "connect", return_value=self.con):
            db = radar_review.DuckDBMarketData()
        pairs = [("2024-01-22", "2024-01-23"), ("2024-01-19", "2024-01-23")]
        result = db.market_return_intervals(pairs)
        self.assertAlmostEqual(result[pairs[0]], 100 / 101 - 1)
        self.assertAlmostEqual(result[pairs[1]], 4.5)
        self.assertAlmostEqual(db.market_returns("2024-01-23", "2024-01-23")["2024-01-23"], 100 / 101 - 1)
