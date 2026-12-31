"""ETF historical evidence has an observation time, not only a label."""
import unittest
from datetime import datetime
from unittest.mock import patch
from workbench.core import etf_intel


class EtfEvidenceTests(unittest.TestCase):
    def test_both_historical_paths_reject_late_or_unknown_cache(self):
        now = datetime(2024, 4, 17, 11, 1)
        for stamp, available in [("2024-04-10T12:00:00+00:00", True),
                                 ("2024-04-10T18:00:00+00:00", False),
                                 ("2024-04-17T11:00:00", False), (None, False)]:
            cache = {"symbol": "510300", "as_of": "2024-04-10", "fetched_at": stamp, "valuation": {"ok": True, "as_of": "2024-04-10", "pe": 999}}
            with self.subTest(stamp=stamp), patch.multiple(etf_intel, _read_cache=lambda *a: cache,
                    _quote_from_local=lambda *a: {"ok": True, "price": 10,
                         "quote_time": "2024-04-10 15:00:00", "source": "本地 data/cache none 日线（交易日截断）"},
                     long_term=lambda *a: {}):
                for f in (etf_intel.local_context, etf_intel.build):
                    result = f("510300", "2024-04-10", now=now)
                    self.assertEqual(result["valuation"].get("pe"), 999 if available else None)
                    self.assertEqual(result["quote"]["price"], 10)
                    self.assertEqual(etf_intel.historical_context(result, "2024-04-10")["valuation"].get("pe"),
                                     999 if available else None)

    def test_unproven_direct_snapshot_does_not_reach_renderer(self):
        fake = {"symbol": "510300", "as_of": "2024-04-10", "fetched_at": "2024-04-17T11:00:00",
                "quote": {"ok": True, "price": 999}, "valuation": {"ok": True, "pe": 999}}
        bounded = etf_intel.historical_context(fake, "2024-04-10")
        self.assertFalse(bounded["ok"])
        self.assertNotIn("999", repr(bounded))
        from workbench.core import ai_prompt_builder
        text = ai_prompt_builder.build_prompt({"as_of": "2024-04-10", "symbol": "510300",
                                               "etf": {**fake, "is_etf": True}})
        self.assertNotIn("999", text)

    def test_child_dates_bound_both_producers_and_direct_renderer(self):
        from workbench.core import ai_prompt_builder
        day, next_day = "2024-04-10", "2024-04-11"
        cache = {"symbol": "510300.SH", "as_of": day, "fetched_at": day + "T18:00:00+08:00", "is_etf": True,
                 "valuation": {"ok": True, "as_of": day, "pe_1": 9876.54},
                 "nav": {"ok": True, "nav_date": day, "unit_nav": 2.0},
                 "fund_flow": {"ok": True, "shares_date": day, "previous_date": "2024-04-09",
                               "shares": 105, "previous_shares": 100, "net_subscribe_amount": 99999},
                 "announcements": {"items": [{"date": day, "title": "known"},
                                                {"date": next_day, "title": "future"}]}}
        for valuation_date, nav_date in [(day, day), (next_day, next_day)]:
            snapshot = {**cache, "valuation": {**cache["valuation"], "as_of": valuation_date},
                        "nav": {**cache["nav"], "nav_date": nav_date}}
            with patch.multiple(etf_intel, _read_cache=lambda *a: snapshot,
                                _quote_from_local=lambda *a: {}, long_term=lambda *a: {}):
                for f in (etf_intel.local_context, etf_intel.build):
                    out = f("510300", day, now=datetime(2024, 4, 17))
                    self.assertEqual(out["valuation"]["ok"], valuation_date == day)
                    self.assertEqual(out["fund_flow"]["net_subscribe_amount"], 10 if nav_date == day else None)
                    self.assertEqual([x["title"] for x in out["announcements"]["items"]], ["known"])
            text = ai_prompt_builder.build_prompt({"symbol": "510300", "as_of": day, "etf": snapshot})
            self.assertEqual("9876.54" in text, valuation_date == day)

    def test_local_flag_cannot_override_quote_or_window_boundary(self):
        from workbench.core import ai_prompt_builder
        from workbench.core import data
        import pandas as pd
        day = "2024-04-10"
        future = {"symbol": "510300", "as_of": day, "fetched_at": "2024-04-17T11:00:00", "historical_local": True, "is_etf": True,
                  "quote": {"ok": True, "price": 6543.21, "quote_time": "2024-04-11T15:00:00",
                            "source": "本地 data/cache none 日线（交易日截断）"},
                  "long_term": {"available": True, "as_of": day, "adjust": "none",
                                "year1": {"available": True, "start": "2024-02-01", "end": "2024-04-11",
                                          "low": 8765.43}}}
        out = etf_intel.historical_context(future, day)
        self.assertFalse(out["quote"]["ok"])
        self.assertFalse(out["long_term"]["available"])
        text = ai_prompt_builder.build_prompt({"symbol": "510300", "as_of": day, "etf": future})
        self.assertNotIn("6543.2100", text)
        self.assertNotIn("8765.4300", text)
        spoof = {**future, "quote": {**future["quote"], "quote_time": day + "T15:00:00"},
                 "long_term": {**future["long_term"], "year1": {**future["long_term"]["year1"], "end": day}},
                 "evidence_fetched_at": day + "T16:00:00+08:00"}
        text = ai_prompt_builder.build_prompt({"symbol": "510300", "as_of": day, "etf": spoof})
        self.assertNotIn("6543.2100", text)
        self.assertNotIn("8765.4300", text)
        frame = pd.DataFrame({"date": pd.date_range(end=day, periods=40).strftime("%Y-%m-%d"),
                              "close": [17.3456] * 40, "high": [18.0] * 40, "low": [16.0] * 40})
        with patch.object(data, "load_bars", return_value=frame) as load, patch.object(etf_intel, "_read_cache", return_value=None):
            local = etf_intel.local_context("510300", day, now=datetime(2024, 4, 17))
        self.assertEqual(local["quote"]["price"], 17.3456)
        self.assertTrue(local["long_term"]["available"])
        self.assertEqual(local["long_term"]["adjust"], "none")
        self.assertIn("17.3456", ai_prompt_builder.build_prompt({"symbol": "510300", "as_of": day, "etf": local}))
        self.assertEqual(len(load.call_args_list), 2)
        for call in load.call_args_list:
            self.assertEqual(call.kwargs["adjust"], "none")
            self.assertEqual(call.kwargs["end"], day)
            self.assertEqual(call.kwargs["as_of"], day)

    def test_wrong_or_missing_symbol_cannot_relabel_cached_valuation(self):
        from workbench.core import ai_prompt_builder
        day = "2024-04-10"
        for identity, accepted in [("510300.SH", True), ("159001.SZ", False), (None, False)]:
            cache = {"symbol": identity, "as_of": day, "is_etf": True, "fetched_at": day + "T18:00:00+08:00",
                     "valuation": {"ok": True, "as_of": day, "pe_1": 9876.54}}
            with self.subTest(identity=identity), patch.multiple(etf_intel, _read_cache=lambda *a: cache,
                            _quote_from_local=lambda *a: {}, long_term=lambda *a: {}):
                for f in (etf_intel.build, etf_intel.local_context):
                    out = f("510300", day, now=datetime(2024, 4, 17))
                    self.assertEqual(out["valuation"].get("pe_1"), 9876.54 if accepted else None)
                prompt = ai_prompt_builder.build_prompt({"symbol": "510300", "as_of": day, "etf": cache})
                self.assertEqual("9876.54" in prompt, accepted)
