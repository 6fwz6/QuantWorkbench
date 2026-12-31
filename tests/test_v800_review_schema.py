# -*- coding: utf-8 -*-
"""V8.0.0 radar review schema 2 tests: strategy groups and legacy inference."""
from __future__ import annotations

import unittest

from workbench.core import radar_review


BARS = [
    {"date": "2026-01-06", "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2},
    {"date": "2026-01-07", "open": 10.3, "high": 10.4, "low": 9.9, "close": 10.0},
    {"date": "2026-01-08", "open": 10.0, "high": 10.6, "low": 9.7, "close": 10.5},
    {"date": "2026-01-09", "open": 10.5, "high": 10.8, "low": 10.2, "close": 10.4},
    {"date": "2026-01-12", "open": 10.4, "high": 10.5, "low": 9.6, "close": 9.9},
    {"date": "2026-01-13", "open": 9.9, "high": 10.1, "low": 9.5, "close": 10.0},
    {"date": "2026-01-14", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1},
    {"date": "2026-01-15", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2},
    {"date": "2026-01-16", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3},
    {"date": "2026-01-19", "open": 10.3, "high": 10.5, "low": 10.2, "close": 10.4},
    {"date": "2026-01-20", "open": 10.4, "high": 10.6, "low": 10.3, "close": 10.5},
]
BENCH = {row["date"]: 0.001 for row in BARS}
ENV = {"scan_date": "2026-01-05", "market_temperature": 55.0, "temperature_bucket": "震荡(30-70)", "macro_risk": "中"}


def fake_prices(symbol, start, end):
    return [row for row in BARS if start <= row["date"] <= end]


def fake_bench(start, end):
    return dict(BENCH)


class ReviewSchemaV2Tests(unittest.TestCase):
    def test_legacy_batch_is_inferred_not_faked(self):
        batch = radar_review.build_batch(
            {
                "scan_date": "2026-01-05",
                "params": {"bb_window": 20, "bb_k": 2.0},
                "matches": [{"symbol": "600000", "name": "浦发银行", "price": 10.0, "reason": "布林下轨"}],
            },
            "watchlist",
            environment=ENV,
        )
        self.assertEqual(batch["strategy"], radar_review.radar_strategy.STRATEGY_BOLLINGER)
        self.assertTrue(batch["strategy_inferred"])
        self.assertIn("推断", batch["strategy_label"])
        self.assertEqual(batch["items"][0]["strategy"], batch["strategy"])
        self.assertEqual(batch["items"][0]["robustness"]["grade"], "")
        self.assertEqual(radar_review.radar_strategy.robustness_text(batch["items"][0]["robustness"]), "—")

    def test_new_batch_keeps_robustness_and_momentum(self):
        batch = radar_review.build_batch(
            {
                "scan_date": "2026-01-06",
                "strategy": radar_review.radar_strategy.STRATEGY_MOMENTUM,
                "params": {"strategy": "momentum_breakout", "breakout_window": 20, "adx_threshold": 25.0},
                "matches": [{
                    "symbol": "600519",
                    "name": "贵州茅台",
                    "price": 1500.0,
                    "reason": "突破前 20 日最高",
                    "strategy": "momentum_breakout",
                    "strategy_label": "动量突破策略",
                    "robustness": {"label": "A · 稳健（9/9）", "grade": "A", "score": 100, "hits": 9, "total": 9, "ratio": 1.0},
                    "adx": 31.2,
                    "breakout_high": 1490.0,
                    "volume_ratio": 1.8,
                }],
            },
            "watchlist",
            environment=ENV,
        )
        self.assertFalse(batch["strategy_inferred"])
        item = batch["items"][0]
        self.assertEqual(item["strategy_label"], "动量突破策略")
        self.assertEqual(item["robustness"]["grade"], "A")
        self.assertAlmostEqual(item["adx"], 31.2)

    def test_review_groups_strategies_and_series_carries_strategy(self):
        history = {"batches": [
            radar_review.build_batch(
                {"scan_date": "2026-01-05", "params": {"bb_window": 20}, "matches": [{"symbol": "600000", "name": "浦发银行", "price": 10.0}]},
                "watchlist", environment=ENV,
            ),
            radar_review.build_batch(
                {"scan_date": "2026-01-06", "strategy": "momentum_breakout", "params": {"strategy": "momentum_breakout"}, "matches": [{
                    "symbol": "600519", "name": "贵州茅台", "price": 1500.0, "strategy": "momentum_breakout",
                    "strategy_label": "动量突破策略", "robustness": {"label": "A · 稳健（9/9）", "grade": "A", "score": 100, "hits": 9, "total": 9},
                }]},
                "watchlist", environment=ENV,
            ),
        ]}
        review = radar_review.build_review(history, as_of="2026-01-20", price_loader=fake_prices, benchmark_loader=fake_bench)
        self.assertEqual(review["schema_version"], 2)
        groups = {row["strategy"]: row for row in review["strategies"]}
        self.assertIn("bollinger_rsi", groups)
        self.assertIn("momentum_breakout", groups)
        self.assertTrue(groups["bollinger_rsi"]["inferred"])
        self.assertFalse(groups["momentum_breakout"]["inferred"])
        self.assertEqual(groups["momentum_breakout"]["triggered"], 1)
        momentum = [row for row in review["batches"] if row["strategy"] == "momentum_breakout"][0]
        self.assertEqual(momentum["items"][0]["robustness"]["grade"], "A")
        series = radar_review.review_series(review)
        self.assertTrue(all("strategy" in row and "strategy_label" in row for row in series))


if __name__ == "__main__":
    unittest.main()
