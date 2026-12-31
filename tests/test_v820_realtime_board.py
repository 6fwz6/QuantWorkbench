# -*- coding: utf-8 -*-
"""V8.2.0: realtime board parsers, fallback, breadth and minute data."""
import json
import unittest
from datetime import datetime, timezone
from unittest import mock

from workbench.core import realtime_board as rb


def _sina_line(fields):
    return ('var hq_str_sh600519="%s";' % ",".join(str(item) for item in fields)).encode("gbk")


def _tencent_line(fields):
    return ('v_sh600519="%s";' % "~".join(str(item) for item in fields)).encode("gbk")


def _quote(**overrides):
    base = {
        "key": "600519", "symbol": "600519", "query": "sh600519", "secid": "1.600519",
        "kind": "stock", "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
        "change": 20.0, "change_pct": 1.1173, "open": 1800.0, "high": 1820.0,
        "low": 1795.0, "amplitude_pct": 1.3966, "volume": 1234500.0,
        "amount": 2233445500.0, "date": "2026-12-03", "time": "10:30:00",
        "source": "sina", "source_label": "新浪行情快照", "stale": False,
        "age_seconds": 2.0, "alert": "",
    }
    base.update(overrides)
    return base


class MarketStateTest(unittest.TestCase):
    def test_sessions(self):
        cases = (
            (datetime(2026, 12, 3, 8, 50), "pre_open", False),
            (datetime(2026, 12, 3, 9, 20), "auction", False),
            (datetime(2026, 12, 3, 9, 27), "waiting", False),
            (datetime(2026, 12, 3, 10, 0), "trading", True),
            (datetime(2026, 12, 3, 12, 0), "lunch", False),
            (datetime(2026, 12, 3, 14, 0), "trading", True),
            (datetime(2026, 12, 3, 15, 30), "closed", False),
            (datetime(2026, 12, 5, 10, 0), "weekend", False),
        )
        for moment, code, trading in cases:
            state = rb.market_state(moment)
            self.assertEqual(state["code"], code, moment)
            self.assertEqual(state["is_trading"], trading, moment)
            self.assertTrue(state["label"])
        self.assertTrue(rb.is_trading_session(datetime(2026, 12, 3, 10, 0)))
        self.assertFalse(rb.is_trading_session(datetime(2026, 12, 3, 16, 0)))

    def test_timezone_aware_input_is_compared_in_beijing_time(self):
        moment = datetime(2026, 12, 3, 5, 0, tzinfo=timezone.utc)
        state = rb.market_state(moment)
        self.assertEqual((state["is_trading"], state["session"]), (True, "afternoon"))
        self.assertEqual(state["as_of"], "2026-12-03T13:00:00")

    def test_expected_quote_date_around_weekend(self):
        # Saturday and Sunday both point at the previous Friday close.
        self.assertEqual(rb.expected_quote_date(datetime(2026, 12, 5, 10, 0)), "2026-12-04")
        self.assertEqual(rb.expected_quote_date(datetime(2026, 12, 6, 10, 0)), "2026-12-04")
        # Monday pre-open still expects Friday until the first auction tick.
        self.assertEqual(rb.expected_quote_date(datetime(2026, 12, 7, 8, 50)), "2026-12-04")
        # During and after a weekday session the quote should carry today.
        self.assertEqual(rb.expected_quote_date(datetime(2026, 12, 3, 10, 0)), "2026-12-03")
        self.assertEqual(rb.expected_quote_date(datetime(2026, 12, 3, 16, 0)), "2026-12-03")

    def test_code_helpers(self):
        self.assertEqual(rb.code6("sh600519"), "600519")
        self.assertEqual(rb.code6("600519.SH"), "600519")
        self.assertEqual(rb.code6("000001"), "000001")
        self.assertEqual(rb.stock_query("600519"), "sh600519")
        self.assertEqual(rb.stock_query("000001"), "sz000001")
        self.assertEqual(rb.stock_query("830799"), "bj830799")
        self.assertEqual(rb.stock_secid("600519"), "1.600519")
        self.assertEqual(rb.stock_secid("000001"), "0.000001")
        self.assertEqual(rb.code6("bad"), "")


class ParserTest(unittest.TestCase):
    def test_sina_snapshot(self):
        fields = ["贵州茅台", "1800", "1790", "1810", "1820", "1795"]
        fields += ["0"] * 26
        fields[8] = "12345"
        fields[9] = "22334455"
        fields[30] = "2026-12-03"
        fields[31] = "10:30:00"
        rows = rb._parse_sina(_sina_line(fields))
        self.assertIn("sh600519", rows)
        item = rows["sh600519"]
        self.assertEqual(item["name"], "贵州茅台")
        self.assertEqual(item["price"], 1810.0)
        self.assertEqual(item["volume"], 12345.0)
        self.assertEqual(item["date"], "2026-12-03")

    def test_tencent_snapshot(self):
        fields = ["0"] * 88
        fields[1] = "贵州茅台"
        fields[3] = "1810.00"
        fields[4] = "1790.00"
        fields[5] = "1800.00"
        fields[6] = "12345"
        fields[30] = "20261203103000"
        fields[33] = "1820.00"
        fields[34] = "1795.00"
        fields[37] = "223344.55"
        rows = rb._parse_tencent(_tencent_line(fields))
        item = rows["sh600519"]
        self.assertEqual(item["name"], "贵州茅台")
        self.assertEqual(item["price"], 1810.0)
        self.assertEqual(item["volume"], 1234500.0)
        self.assertEqual(item["amount"], 2233445500.0)
        self.assertEqual(item["date"], "2026-12-03")
        self.assertEqual(item["time"], "10:30:00")

    def test_eastmoney_snapshot(self):
        payload = {"data": {"diff": [{
            "f12": "600519", "f13": 1, "f14": "贵州茅台", "f2": 1810.0,
            "f18": 1790.0, "f17": 1800.0, "f15": 1820.0, "f16": 1795.0,
            "f5": 12345, "f6": 2233445500.0, "f124": 1796361000,
        }]}}
        targets = [{"key": "600519", "secid": "1.600519", "kind": "stock", "name": ""}]
        rows = rb._parse_eastmoney(payload, targets)
        item = rows["600519"]
        self.assertEqual(item["name"], "贵州茅台")
        self.assertEqual(item["price"], 1810.0)
        self.assertEqual(item["volume"], 1234500.0)
        self.assertEqual((item["date"], item["time"]), ("2026-12-04", "13:10:00"))

    def test_eastmoney_does_not_use_shanghai_index_as_shenzhen_stock(self):
        payload = {"data": {"diff": [{"f12": "000001", "f13": 1, "f2": 3300.0}]}}
        targets = rb._build_targets(["000001"], include_indices=True)
        rows = rb._parse_eastmoney(payload, targets)
        self.assertEqual(set(rows), {"idx_sh000001"})
        payload["data"]["diff"][0].pop("f13")
        self.assertEqual(rb._parse_eastmoney(payload, targets), {})
        self.assertIn("000001", rb._parse_eastmoney(payload, rb._build_targets(["000001"], include_indices=False)))


class DashboardTest(unittest.TestCase):
    def test_fallback_and_warning(self):
        raw = {"600519": {
            "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
            "open": 1800.0, "high": 1820.0, "low": 1795.0,
            "volume": 100.0, "amount": 200.0, "date": "2026-12-03",
            "time": "10:30:00", "source": "tencent", "source_label": "腾讯行情快照",
        }}
        calls = []

        def fake_call(provider, targets, timeout):
            calls.append(provider)
            if provider == "sina":
                return {}, {"provider": "sina", "provider_label": "新浪", "ok": False, "error": "boom", "latency_ms": 1.0, "bytes": 0, "rows": 0, "requested": 1}
            return raw, {"provider": "tencent", "provider_label": "腾讯", "ok": True, "error": "", "latency_ms": 2.0, "bytes": 10, "rows": 1, "requested": 1}

        with mock.patch.object(rb, "_call_provider", side_effect=fake_call):
            payload = rb.fetch_dashboard(["600519"], provider="auto", include_indices=False, now=datetime(2026, 12, 3, 10, 30, 5))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["provider"], "tencent")
        self.assertEqual(calls, ["sina", "tencent"])
        self.assertTrue(any("切换" in str(item) for item in payload["warnings"]))
        self.assertEqual(payload["received"], 1)
        self.assertFalse(payload["stocks"][0]["stale"])
        self.assertEqual(payload["latency_ms"], 2.0)  # selected source only
        self.assertEqual(payload["request_ms"], 3.0)  # including failed Sina attempt

    def test_partial_provider_is_upgraded_to_full_coverage(self):
        base = {
            "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
            "open": 1800.0, "high": 1820.0, "low": 1795.0,
            "volume": 100.0, "amount": 200.0, "date": "2026-12-03",
            "time": "10:30:00", "source": "sina", "source_label": "新浪",
        }
        second = dict(base, name="平安银行", price=12.0, prev_close=11.8)
        calls = []

        def fake_call(provider, targets, timeout):
            calls.append(provider)
            meta = {"provider": provider, "provider_label": provider, "ok": True, "error": "", "latency_ms": 1.0, "bytes": 1, "rows": 0, "requested": 2}
            if provider == "sina":
                return {"600519": base}, meta
            return {"600519": base, "000001": second}, meta

        with mock.patch.object(rb, "_call_provider", side_effect=fake_call):
            payload = rb.fetch_dashboard(["600519", "000001"], provider="auto", include_indices=False, now=datetime(2026, 12, 3, 10, 30, 5))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["provider"], "tencent")
        self.assertEqual(payload["received"], 2)
        self.assertEqual(calls, ["sina", "tencent"])
        self.assertTrue(any("覆盖不足" in str(item) for item in payload["warnings"]))
        self.assertEqual(payload["attempts"][0]["matched"], 1)

    def test_provider_rows_keyed_by_query_are_matched(self):
        raw = {"sh600519": {
            "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
            "open": 1800.0, "high": 1820.0, "low": 1795.0,
            "volume": 100.0, "amount": 200.0, "date": "2026-12-03",
            "time": "10:30:00", "source": "sina", "source_label": "新浪",
        }}
        meta = {"provider": "sina", "provider_label": "新浪", "ok": True, "error": "", "latency_ms": 1.0, "bytes": 1, "rows": 1, "requested": 1}
        with mock.patch.object(rb, "_call_provider", return_value=(raw, meta)):
            payload = rb.fetch_dashboard(["600519"], provider="sina", include_indices=False, now=datetime(2026, 12, 3, 10, 30, 5))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["received"], 1)
        self.assertEqual(payload["stocks"][0]["name"], "贵州茅台")
        self.assertEqual(payload["stocks"][0]["price"], 1810.0)

    def test_preopen_previous_close_is_not_stale(self):
        raw = {"sh600519": {
            "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
            "open": 0.0, "high": 0.0, "low": 0.0,
            "volume": 0.0, "amount": 0.0, "date": "2026-12-04",
            "time": "15:00:00", "source": "sina", "source_label": "新浪",
        }}
        meta = {"provider": "sina", "provider_label": "新浪", "ok": True, "error": "", "latency_ms": 1.0, "bytes": 1, "rows": 1, "requested": 1}
        with mock.patch.object(rb, "_call_provider", return_value=(raw, meta)):
            payload = rb.fetch_dashboard(["600519"], provider="sina", include_indices=False, now=datetime(2026, 12, 7, 8, 50))
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["stocks"][0]["stale"])
        self.assertEqual(payload["stocks"][0]["stale_reason"], "")

    def test_stale_date_is_marked(self):
        raw = {"600519": {
            "name": "贵州茅台", "price": 1810.0, "prev_close": 1790.0,
            "open": 1800.0, "high": 1820.0, "low": 1795.0,
            "volume": 100.0, "amount": 200.0, "date": "2026-12-02",
            "time": "15:00:00", "source": "sina", "source_label": "新浪",
        }}
        with mock.patch.object(rb, "_call_provider", return_value=(raw, {"provider": "sina", "provider_label": "新浪", "ok": True, "error": "", "latency_ms": 1.0, "bytes": 1, "rows": 1, "requested": 1})):
            payload = rb.fetch_dashboard(["600519"], provider="sina", include_indices=False, now=datetime(2026, 12, 3, 10, 30, 5))
        self.assertTrue(payload["stocks"][0]["stale"])
        self.assertEqual(payload["stale_count"], 1)

    def test_timestamp_pair_unknown_invalid_future_and_missing(self):
        raw = {
            "600519": _quote(date="2026-12-03", time="10:29"),
            "000001": _quote(date="2026-12-02", time="15:00:00"),
            "000002": _quote(date="2026-12-03", time="not a clock"),
            "000003": _quote(date="2026-12-03", time=""),
            "000004": _quote(date="2026-12-03", time="15:00:00"),
        }
        meta = {"provider": "sina", "ok": True, "latency_ms": 0}
        with mock.patch.object(rb, "_call_provider", return_value=(raw, meta)):
            report = rb.fetch_dashboard([*raw, "000005"], provider="sina", include_indices=False,
                                        now=datetime(2026, 12, 3, 10, 30))
        self.assertEqual((report["latest_date"], report["latest_time"]), ("2026-12-03", "10:29:00"))
        self.assertEqual((report["stale_count"], report["time_unknown_count"]), (1, 3))
        self.assertEqual(report["missing"], ["000005"])
        self.assertEqual(report["missing_targets"][0]["symbol"], "000005")
        self.assertEqual(report["request_ms"], 0)
        quotes = {item["symbol"]: item for item in report["stocks"]}
        for code in ("000002", "000003", "000004"):
            self.assertFalse(quotes[code]["stale"])
            self.assertIsNone(quotes[code]["age_seconds"])
            self.assertTrue(quotes[code]["quote_time_issue"])

    def test_recheck_cache_across_lunch_and_the_next_day_without_mutating(self):
        quote = _quote(time="11:29:59")
        payload = {"stocks": [quote], "indices": [], "stale_count": 0}
        for moment, stale in ((datetime(2026, 12, 3, 12), 0), (datetime(2026, 12, 3, 13), 0),
                              (datetime(2026, 12, 3, 13, 3, 1), 1), (datetime(2026, 12, 4, 9, 30), 1)):
            with self.subTest(moment=moment):
                report = rb.dashboard_as_of(payload, now=moment)
                self.assertEqual(report["stale_count"], stale)
                self.assertEqual(report["latest_time"], "11:29:59")
        self.assertFalse(quote["stale"])
        self.assertEqual(payload["stale_count"], 0)

    def test_single_source_failure_retains_requested_targets_and_request_timing(self):
        with mock.patch.object(rb, "_http_get", return_value=(b"not JSON", 12.5)):
            report = rb.fetch_dashboard(["600519"], provider="eastmoney", include_indices=False)
        self.assertFalse(report["ok"])
        self.assertIn("东方财富", report["error"])
        self.assertNotIn("三个", report["error"])
        self.assertEqual(report["missing"], ["600519"])
        self.assertEqual(report["request_ms"], 12.5)
        self.assertEqual(report["latency_ms"], 0.0)
        self.assertEqual(report["attempts"][0]["bytes"], 8)

    def test_breadth_does_not_coerce_zero_change_or_absent_amount(self):
        quotes = [_quote(symbol="a", change_pct=0, amount=None),
                  _quote(symbol="b", change_pct=None, amount=None),
                  _quote(symbol="c", change_pct=-1, amount=None)]
        report = rb.breadth(quotes)
        self.assertEqual(report["strongest"]["symbol"], "a")
        self.assertEqual(report["weakest"]["symbol"], "c")
        self.assertEqual(report["with_change"], 2)
        self.assertIsNone(report["amount_total"])

    def test_breadth(self):
        quotes = [
            _quote(change_pct=3.0, amount=100.0, alert=""),
            _quote(symbol="000001", change_pct=-1.0, amount=200.0, alert=""),
            _quote(symbol="000002", change_pct=0.0, amount=300.0, alert="异动"),
        ]
        b = rb.breadth(quotes)
        self.assertEqual(b["total"], 3)
        self.assertEqual((b["up"], b["down"], b["flat"]), (1, 1, 1))
        self.assertAlmostEqual(b["avg_pct"], 2.0 / 3.0, places=4)
        self.assertEqual(b["alerts"], 1)
        self.assertEqual(b["amount_total"], 600.0)
        self.assertEqual(b["strongest"]["symbol"], "600519")


class MinuteTest(unittest.TestCase):
    def test_minute_parse_and_trim(self):
        body = {
            "data": {"sh600519": {
                "qt": {"sh600519": ["1", "贵州茅台", "600519", "1810.00", "1790.00"]},
                "data": {"date": "20261203", "data": [
                    "0930 1800.00 100 180000.00",
                    "0931 1805.00 150 270750.00",
                    "1500 1810.00 400 724000.00",
                    "1501 1810.00 450 814500.00",
                ]},
            }}
        }
        with mock.patch.object(rb, "_http_get", return_value=(json.dumps(body).encode("utf-8"), 12.5)):
            payload = rb.fetch_minute("600519", now=datetime(2026, 12, 3, 15, 5))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["query"], "sh600519")
        self.assertEqual(payload["pre_close"], 1790.0)
        self.assertEqual(len(payload["points"]), 3)
        self.assertEqual(payload["points"][0]["time"], "09:30")
        self.assertEqual(payload["points"][1]["volume"], 50.0)
        self.assertEqual(payload["latest"]["price"], 1810.0)

    def test_minute_error_is_data(self):
        with mock.patch.object(rb, "_http_get", side_effect=TimeoutError("timed out")):
            payload = rb.fetch_minute("600519")
        self.assertFalse(payload["ok"])
        self.assertIn("TimeoutError", payload["error"])


class FormatTest(unittest.TestCase):
    def test_table_and_formats(self):
        rows = rb.table_rows([_quote()])
        self.assertEqual(rows[0]["名称"], "贵州茅台")
        self.assertEqual(rows[0]["过期"], "")
        self.assertEqual(rb.format_amount(2233445500.0), "22.33 亿")
        self.assertEqual(rb.format_volume(1234500.0), "1.23 万手")
        self.assertEqual(rb.format_pct(1.234), "+1.23%")
        self.assertEqual(rb.format_pct(None), "—")


if __name__ == "__main__":
    unittest.main()
