# -*- coding: utf-8 -*-
"""V8.3.0 realtime board: trading-calendar integration tests."""
from __future__ import annotations

import unittest
from datetime import date, datetime

from workbench.core import realtime_board as rb
from workbench.core import trading_calendar as cal


class RealtimeCalendarTests(unittest.TestCase):
    def setUp(self):
        cal.reset_cache()

    def test_state_exposes_calendar_source_and_coverage(self):
        state = rb.market_state(datetime(2024, 1, 2, 10, 0))
        self.assertIn(state["calendar_source"],
                      (cal.SOURCE_EXCHANGE, cal.SOURCE_DUCKDB, cal.SOURCE_WEEKDAY))
        self.assertIsInstance(state["calendar_confirmed"], bool)
        self.assertTrue(str(state["calendar_note"] or "").strip())

    def test_holiday_is_closed_and_points_to_previous_session(self):
        if cal.is_trading_day(date(2024, 1, 1)):
            self.skipTest("calendar source cannot identify the 2024-01-01 holiday")
        state = rb.market_state(datetime(2024, 1, 1, 10, 0))
        self.assertEqual(state["code"], "holiday")
        self.assertEqual(state["label"], "节假日休市")
        self.assertFalse(state["is_trading"])
        self.assertTrue(state["calendar_confirmed"])
        self.assertEqual(rb.expected_quote_date(datetime(2024, 1, 1, 10, 0)), "2023-12-29")
        self.assertFalse(rb.market_state(datetime(2024, 1, 1, 16, 0))["is_trading"])

    def test_weekend_points_to_friday(self):
        self.assertEqual(rb.expected_quote_date(datetime(2024, 1, 6, 10, 0)), "2024-01-05")

    def test_future_weekday_is_estimated_and_flagged(self):
        if cal.source() == cal.SOURCE_EXCHANGE:
            self.skipTest("exchange calendar covers future sessions")
        state = rb.market_state(datetime(2035, 6, 4, 10, 0))
        self.assertTrue(state["is_trading"])
        self.assertFalse(state["calendar_confirmed"])
        self.assertIn("估算", state["calendar_note"])


if __name__ == "__main__":
    unittest.main()
