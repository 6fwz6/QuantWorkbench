# -*- coding: utf-8 -*-
"""V8.2.0: realtime page structure and a mocked render."""
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from workbench.ui import realtime_page as page

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
PAGE = ROOT / "workbench" / "ui" / "realtime_page.py"
SOURCE = PAGE.read_text(encoding="utf-8")


def _payload():
    return {
        "ok": True,
        "schema": "v8.2.0",
        "error": "",
        "market": {"code": "closed", "label": "已收盘", "is_trading": False, "next_event": "下一交易日 09:15 集合竞价"},
        "provider": "sina",
        "provider_label": "新浪行情快照",
        "source_label": "新浪行情快照",
        "latency_ms": 88.0,
        "requested": 3,
        "received": 3,
        "stale_count": 0,
        "latest_date": "2026-12-03",
        "latest_time": "15:00:00",
        "indices": [
            {"key": "idx_sh000001", "symbol": "000001", "kind": "index", "name": "上证指数",
             "price": 3300.0, "prev_close": 3280.0, "change_pct": 0.61, "date": "2026-12-03",
             "time": "15:00:00", "stale": False},
        ],
        "stocks": [
            {"key": "600519", "symbol": "600519", "kind": "stock", "name": "贵州茅台",
             "price": 1810.0, "prev_close": 1790.0, "change": 20.0, "change_pct": 1.12,
             "open": 1800.0, "high": 1820.0, "low": 1795.0, "amount": 2233445500.0,
             "volume": 1234500.0, "date": "2026-12-03", "time": "15:00:00", "stale": False,
             "alert": ""},
            {"key": "000001", "symbol": "000001", "kind": "stock", "name": "平安银行",
             "price": 11.2, "prev_close": 11.5, "change": -0.3, "change_pct": -2.61,
             "open": 11.4, "high": 11.45, "low": 11.1, "amount": 500000000.0,
             "volume": 4500000.0, "date": "2026-12-03", "time": "15:00:00", "stale": False,
             "alert": "大跌"},
        ],
        "breadth": {"total": 2, "up": 1, "down": 1, "flat": 0, "up_ratio": 0.5,
                    "avg_pct": -0.745, "median_pct": -0.745, "alerts": 1,
                    "amount_total": 2733445500.0,
                    "strongest": {"name": "贵州茅台", "symbol": "600519", "change_pct": 1.12},
                    "weakest": {"name": "平安银行", "symbol": "000001", "change_pct": -2.61}},
        "attempts": [{"provider": "sina", "provider_label": "新浪行情快照", "ok": True,
                      "latency_ms": 88.0, "bytes": 100, "rows": 3, "error": ""}],
        "warnings": [],
        "missing": [],
    }


class RealtimePageSourceTest(unittest.TestCase):
    def test_page_is_read_only_and_has_no_llm(self):
        self.assertIn('PAGE_TITLE = "实时看盘 · 公开行情快照"', SOURCE)
        self.assertIn("不会自动调用大模型", SOURCE)
        self.assertIn("不接券商、不写账本、不下单", SOURCE)
        for forbidden in ("llm_gateway", "chat_json", "ai_prompt_builder"):
            self.assertNotIn(forbidden, SOURCE)

    def test_page_has_controllers_and_fallbacks(self):
        for token in (
            'key="rt_provider"', 'key="rt_interval"', 'key="rt_auto"', 'key="rt_indices"',
            'key="rt_refresh"', 'key="rt_csv"', 'key="rt_minute_load"',
            "st.fragment(", "rb.fetch_dashboard(", "rb.fetch_minute(",
            "行情源尝试记录", "不是交易所 Level-1",
            "rt_dashboard_good", "refresh_error", "本次刷新失败",
            "视图", "rt_view",
        ):
            self.assertIn(token, SOURCE)


class RealtimePageRefreshTest(unittest.TestCase):
    def test_quote_requests_pause_over_lunch_and_weekend_and_resume_immediately(self):
        session = {"rt_interval": 30}
        start = datetime(2026, 12, 4, 11, 29, 50)  # Friday
        with mock.patch.object(page.st, "session_state", session), mock.patch.object(
            page.rb, "fetch_dashboard", return_value=_payload()
        ) as fetch, mock.patch.object(page.time, "monotonic", return_value=100):
            for moment, calls in (
                (start, 1), (datetime(2026, 12, 4, 11, 30), 1),
                (datetime(2026, 12, 4, 12, 59, 59), 1), (datetime(2026, 12, 4, 13), 2),
                (datetime(2026, 12, 4, 15), 2), (datetime(2026, 12, 5, 10), 2),
                (datetime(2026, 12, 7, 9, 15), 2), (datetime(2026, 12, 7, 9, 30), 3),
            ):
                with self.subTest(moment=moment):
                    payload = page._ensure_dashboard(["600519"], "auto", True, force=False, auto=True, now=moment)
                    self.assertTrue(payload["stocks"])
                    self.assertEqual(fetch.call_count, calls)

    def test_cache_is_scoped_to_request_and_reports_latest_failed_request(self):
        session = {"rt_interval": 5}
        morning = datetime(2026, 12, 3, 15, 10)
        next_day = datetime(2026, 12, 4, 10)
        good = _payload()
        failed = {"ok": False, "requested": 3, "received": 0, "error": "TimeoutError", "request_ms": 430.0,
                  "attempts": [{"provider": "sina", "ok": False, "latency_ms": 430.0}]}
        with mock.patch.object(page.st, "session_state", session), mock.patch.object(
            page.rb, "fetch_dashboard", side_effect=[good, failed, failed, failed]
        ) as fetch:
            page._ensure_dashboard(["600519"], "auto", True, force=False, now=morning)
            # A plain rerun in manual mode reuses the snapshot, even the next day.
            paused = page._ensure_dashboard(["600519"], "auto", True, force=False, now=next_day)
            self.assertFalse(paused.get("refresh_error"))
            other = page._ensure_dashboard(["600519"], "sina", True, force=False, now=next_day)
            self.assertFalse(other["ok"])
            fallback = page._ensure_dashboard(["600519"], "auto", True, force=True, now=next_day)
            self.assertEqual(fallback["refresh_error"], "TimeoutError")
            self.assertEqual((fallback["received"], fallback["attempt_received"]), (3, 0))
            self.assertEqual((fallback["latency_ms"], fallback["request_ms"]), (88.0, 430.0))
            self.assertEqual(fallback["attempts"], failed["attempts"])
            self.assertEqual(fallback["stale_count"], 3)
            self.assertEqual(fallback["latest_date"], "2026-12-03")
            self.assertEqual(fallback["refresh_at"], "2026-12-04T10:00:00")
            changed = page._ensure_dashboard(["000001"], "auto", True, force=False, now=next_day)
            self.assertFalse(changed["ok"])
            self.assertEqual(fetch.call_count, 4)

    def test_distinct_status_filters_and_flat_sorting(self):
        report = {"stocks": [
            {"symbol": "600519", "change_pct": 0.0},
            {"symbol": "000001", "change_pct": -1.0, "stale": True},
            {"symbol": "000002", "quote_time_issue": "来源未提供完整行情时间"},
        ], "missing_targets": [{"symbol": "000003", "kind": "stock"}]}
        for flt, codes in (("全部", ["600519", "000001", "000002", "000003"]),
                           ("仅过期", ["000001"]), ("时间未知", ["000002"]), ("仅缺失", ["000003"])):
            self.assertEqual([row["代码"] for row in page._stock_rows(report, flt, "涨跌幅")], codes)
        missing = page._stock_rows(report, "仅缺失", "代码")[0]
        self.assertEqual((missing["现价"], missing["过期"], missing["数据状态"]), ("—", "", "缺失"))
        self.assertIn(("000003", "000003"), page._minute_options(report))

    def test_minute_cache_reuses_payload_and_separates_failed_request_timing(self):
        good = {"ok": True, "points": [{"time": "09:31", "price": 1800}], "latency_ms": 80, "request_ms": 80}
        fail = {"ok": False, "error": "TimeoutError", "request_ms": 900}
        with mock.patch.object(page.st, "session_state", {}), mock.patch.object(
            page.rb, "fetch_minute", side_effect=[good, fail, fail]
        ) as fetch:
            self.assertEqual(page._fetch_minute("600519", force=False), good)
            self.assertEqual(page._fetch_minute("600519", force=False), good)
            fallback = page._fetch_minute("600519", force=True)
            self.assertEqual(fallback["points"], good["points"])
            self.assertEqual((fallback["latency_ms"], fallback["request_ms"]), (80, 900))
            self.assertEqual(fallback["refresh_error"], "TimeoutError")
            self.assertEqual(page._fetch_minute("600519", force=False), fallback)
            self.assertFalse(page._fetch_minute("000001", force=False)["ok"])
            self.assertEqual(fetch.call_count, 3)

    def test_timer_cadence_changes_without_blanking_or_requesting_during_lunch(self):
        class Boundary(Exception):
            pass

        session = {"rt_interval": 5}
        minute = datetime(2026, 12, 3, 11, 29)
        stamps = [minute]
        timer = {}

        def register(*, run_every):
            timer["interval"] = run_every
            def wrap(callback):
                timer["tick"] = callback
                return callback
            return wrap

        with mock.patch.object(page, "st") as ui, mock.patch.object(
            page.rb, "market_now", side_effect=lambda now=None: now or stamps[0]
        ), mock.patch.object(page.rb, "fetch_dashboard", return_value=_payload()) as fetch:
            ui.session_state = session
            ui.container.return_value = mock.MagicMock()
            controls = [mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()]
            controls[0].selectbox.return_value = "auto"
            controls[1].selectbox.return_value = 5
            controls[2].checkbox.return_value = True
            controls[3].checkbox.return_value = True
            buttons = [mock.Mock(), mock.Mock()]
            for column in buttons:
                column.button.return_value = False
            ui.columns.side_effect = lambda spec: controls if isinstance(spec, list) and len(spec) == 4 else buttons if isinstance(spec, list) else [mock.Mock() for _ in range(spec)]
            ui.radio.return_value = "自选看板"
            ui.fragment.side_effect = register
            ui.rerun.side_effect = Boundary
            with mock.patch.object(page, "_render_board") as board:
                page.render()
                self.assertEqual((timer["interval"], fetch.call_count), (5, 1))
                stamps[0] = datetime(2026, 12, 3, 11, 30)
                with self.assertRaises(Boundary):
                    timer["tick"]()
                page.render()
                self.assertEqual((timer["interval"], fetch.call_count), (page.IDLE_CHECK_SECONDS, 1))
                self.assertTrue(board.call_args.args[0]["stocks"])
                stamps[0] = datetime(2026, 12, 3, 13)
                with self.assertRaises(Boundary):
                    timer["tick"]()
                page.render()
                self.assertEqual((timer["interval"], fetch.call_count), (5, 2))


class RealtimePageRenderTest(unittest.TestCase):
    def test_page_renders_with_mocked_quotes(self):
        with mock.patch("workbench.ui.realtime_page.rb.fetch_dashboard", return_value=_payload()):
            at = AppTest.from_file(str(APP), default_timeout=180)
            at.run()
            at.session_state["pending_nav"] = "实时看盘"
            at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("实时看盘 · 公开行情快照" in str(item.value) for item in at.subheader))
        labels = [str(item.label) for item in at.metric]
        for label in ("市场状态", "行情源", "自选上涨", "上证指数", "平均涨跌幅"):
            self.assertIn(label, labels)
        frames = [item.value for item in at.dataframe if hasattr(item.value, "columns")]
        self.assertTrue(frames)
        board = frames[0]
        self.assertIn("代码", list(board.columns))
        self.assertIn("贵州茅台", [str(value) for value in board["名称"]])
        self.assertTrue(any("实时看盘" in str(item.value) for item in at.caption))

    def test_fragment_renders_during_trading_hours(self):
        trading = {
            "code": "trading", "label": "交易中", "is_trading": True,
            "session": "morning", "next_event": "11:30 午间休市",
        }
        with mock.patch("workbench.ui.realtime_page.rb.fetch_dashboard", return_value=_payload()), mock.patch(
            "workbench.ui.realtime_page.rb.market_state", return_value=trading
        ):
            at = AppTest.from_file(str(APP), default_timeout=180)
            at.run()
            at.session_state["pending_nav"] = "实时看盘"
            at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        labels = [str(item.label) for item in at.metric]
        for label in ("市场状态", "行情源", "自选上涨", "平均涨跌幅"):
            self.assertIn(label, labels)
        self.assertTrue(any("交易中" in str(item.value) for item in at.metric))

    def test_failed_refresh_keeps_last_good_board(self):
        good = _payload()
        failed = {
            "ok": False, "error": "TimeoutError: timed out", "stocks": [], "indices": [],
            "received": 0, "attempts": [],
            "warnings": [],
        }
        signature = (("600519",), "auto", True)
        with mock.patch("workbench.ui.realtime_page.data.UI_WATCHLIST", ["600519"]), mock.patch(
            "workbench.ui.realtime_page.rb.fetch_dashboard", return_value=failed
        ):
            at = AppTest.from_file(str(APP), default_timeout=180)
            at.run()
            at.session_state["pending_nav"] = "实时看盘"
            at.session_state["rt_dashboard_good"] = good
            at.session_state["rt_dashboard_good_sig"] = signature
            at.session_state["rt_dashboard_good_at"] = datetime.now().timestamp()
            at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("本次刷新失败" in str(item.value) for item in at.warning))
        self.assertTrue(any("贵州茅台" in str(item.value) for item in at.caption) or any(
            "贵州茅台" in list(item.value.get("名称", [])) for item in at.dataframe if hasattr(item.value, "get")
        ))

    def test_minute_view_renders_with_chart_payload(self):
        minute = {
            "ok": True, "query": "sh600519", "name": "贵州茅台", "date": "2026-12-03",
            "pre_close": 1790.0,
            "points": [
                {"time": "09:30", "price": 1800.0, "volume": 100.0, "amount": 180000.0},
                {"time": "09:31", "price": 1810.0, "volume": 150.0, "amount": 271500.0},
            ],
            "latest": {"time": "09:31", "price": 1810.0, "volume": 150.0, "amount": 271500.0},
            "latency_ms": 50.0, "source_label": "腾讯公开分时（1 分钟）", "warnings": [],
            "error": "",
        }
        with mock.patch("workbench.ui.realtime_page.rb.fetch_dashboard", return_value=_payload()), mock.patch(
            "workbench.ui.realtime_page.rb.fetch_minute", return_value=minute
        ):
            at = AppTest.from_file(str(APP), default_timeout=180)
            at.run()
            at.session_state["pending_nav"] = "实时看盘"
            at.session_state["rt_view"] = "分时走势"
            at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("分时图只展示" in str(item.value) for item in at.caption))
        self.assertTrue(any("最新" in str(item.value) for item in at.caption))

    def test_page_shows_error_without_fake_prices(self):
        broken = _payload()
        broken.update({"ok": False, "error": "三个公开行情源均不可用", "stocks": [], "indices": [],
                       "received": 0, "warnings": ["三个公开行情源均不可用；页面只显示错误，不会伪造价格。"]})
        with mock.patch("workbench.ui.realtime_page.rb.fetch_dashboard", return_value=broken):
            at = AppTest.from_file(str(APP), default_timeout=180)
            at.run()
            at.session_state["pending_nav"] = "实时看盘"
            at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("行情没有取到" in str(item.value) for item in at.error))


if __name__ == "__main__":
    unittest.main()
