# -*- coding: utf-8 -*-
"""V8.1.0: consolidated navigation, page sections and one-click maintenance."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
SOURCE = APP.read_text(encoding="utf-8")


def _body(start_marker: str, end_marker: str) -> str:
    start = SOURCE.index(start_marker)
    return SOURCE[start:SOURCE.index(end_marker, start)]


class NavigationStructureTest(unittest.TestCase):
    def test_top_level_has_nine_pages(self) -> None:
        self.assertIn(
            'pages = ["AI 诊股", "数据", "持仓", "策略实验室", "雷达", "大盘", "宏观", "股指期货", "风控"]',
            SOURCE,
        )
        for old in ('"全市场诊断", "数据"', '"组合", "预警"', '"复盘", "板块"'):
            self.assertNotIn(old, SOURCE)

    def test_legacy_entries_become_aliases(self) -> None:
        for line in (
            '"全市场诊断": ("AI 诊股", "全市场诊断")',
            '"组合": ("持仓", "组合配置")',
            '"预警": ("持仓", "预警规则")',
            '"复盘": ("雷达", "历史复盘")',
            '"实时看盘": ("大盘", "实时看盘")',
            '"板块": ("大盘", "板块轮动")',
        ):
            self.assertIn(line, SOURCE)
        self.assertIn("def _apply_page_alias(", SOURCE)
        self.assertIn("initial_page = _apply_page_alias(", SOURCE)
        self.assertIn('if st.session_state.get("nav") in PAGE_ALIASES:', SOURCE)

    def test_realtime_board_lives_inside_market_page(self) -> None:
        self.assertIn('MARKET_SECTIONS = ("市场温度", "实时看盘", "板块轮动")', SOURCE)
        self.assertIn("realtime_page_ui.render(embedded=True)", SOURCE)
        self.assertNotIn('elif page == "实时看盘"', SOURCE)

    def test_section_switch_runs_only_the_selected_branch(self) -> None:
        body = _body("def _section_switch(", "def main()")
        self.assertIn("st.segmented_control(", body)
        self.assertIn("st.radio(", body)
        for key in (
            '"ai_desk_section"',
            '"portfolio_section"',
            '"radar_section"',
            '"market_section"',
        ):
            self.assertIn(key, SOURCE)

    def test_reconciliation_left_the_backtest_tabs(self) -> None:
        lab = _body("def page_backtest()", "def _plateau_panel()")
        self.assertNotIn("tab_recon", lab)
        self.assertNotIn('"成交对账",', lab)
        portfolio = _body("def page_portfolio()", "def _risk_params_snapshot(")
        self.assertIn("_reconcile_panel()", portfolio)
        self.assertIn("成交对账 · 券商流水与模拟台账", portfolio)

    def test_one_click_covers_three_stages(self) -> None:
        body = _body("def _bulk_update_panel()", "def _classify_backfill_failure(")
        self.assertIn("一键更新：自选股 + DuckDB + 十年缓存", body)
        self.assertIn("sync_duckdb=True", body)
        self.assertIn("backfill_history.backfill_all", body)
        self.assertIn("_one_click_backfill_progress", body)
        self.assertEqual(body.count("_backfill_history_panel()"), 1)

    def test_page_headers_stay_discoverable(self) -> None:
        for header in (
            'st.header("🤖 AI 诊股 · 独立诊断台")',
            'st.header("持仓 · 交易流水与资产管理")',
            'st.header("雷达 · 海选与历史复盘")',
            'st.header("大盘 · 市场温度与板块轮动")',
        ):
            self.assertIn(header, SOURCE)
        page = (ROOT / "workbench" / "ui" / "realtime_page.py").read_text(encoding="utf-8")
        self.assertIn("st.header(PAGE_TITLE)", page)


class NavigationRenderTest(unittest.TestCase):
    def _app(self) -> AppTest:
        at = AppTest.from_file(str(APP), default_timeout=180)
        at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        return at

    def test_sidebar_has_nine_entries(self) -> None:
        at = self._app()
        self.assertEqual(
            [str(item) for item in at.sidebar.radio[0].options],
            ["AI 诊股", "数据", "持仓", "策略实验室", "雷达", "大盘", "宏观", "股指期货", "风控"],
        )

    def test_ai_market_section_mounts_the_diagnosis_tabs(self) -> None:
        at = self._app()
        at.session_state["lab_sweep"] = {
            "strategy": "momentum_breakout",
            "caption": "动量突破 (窗口20)",
            "generated_at": "2026-12-01 10:00:00",
            "limit": 2,
            "spec": {"window": 20},
            "window": {"start": "2024-01-01", "end": "2026-11-27"},
            "errors": [],
            "funnel": {},
            "rows": [
                {"symbol": "600000", "total_return": 0.50, "sharpe": 1.20, "max_drawdown": 0.20, "trades": 10},
                {"symbol": "600001", "total_return": -0.20, "sharpe": 0.10, "max_drawdown": 0.50, "trades": 4},
            ],
        }
        at.session_state["ai_desk_section"] = "全市场诊断"
        at.session_state["pending_nav"] = "AI 诊股"
        at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("全市场诊断" in str(item.value) for item in at.header))
        self.assertEqual(
            [str(item.label) for item in at.tabs],
            ["市场概览", "候选清单", "行动与导出", "AI 证据报告"],
        )

    def test_portfolio_sections_and_radar_review_mount(self) -> None:
        at = self._app()
        at.session_state["pending_nav"] = "持仓"
        for section, marker in (
            ("组合配置", "组合配置 · HRP 权重与压力测试"),
            ("预警规则", "预警规则 · 本地规则引擎"),
            ("成交对账", "成交对账 · 券商流水与模拟台账"),
        ):
            at.session_state["portfolio_section"] = section
            at.run()
            self.assertEqual([str(item.value) for item in at.exception], [], section)
            self.assertTrue(
                any(marker in str(item.value) for item in at.subheader),
                "%s 未渲染 %s" % (section, marker),
            )
        at.session_state["pending_nav"] = "雷达"
        at.session_state["radar_section"] = "历史复盘"
        at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("历史雷达多维归因" in str(item.value) for item in at.subheader))

    def test_legacy_bookmark_initializes_without_locking_navigation(self) -> None:
        at = AppTest.from_file(str(APP), default_timeout=180)
        at.query_params["page"] = "组合"
        at.run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.sidebar.radio(key="nav").value, "持仓")
        self.assertTrue(any("HRP 权重与压力测试" in str(item.value) for item in at.subheader))
        at.sidebar.radio(key="nav").set_value("数据").run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.sidebar.radio(key="nav").value, "数据")
        at.sidebar.radio(key="nav").set_value("持仓").run()
        self.assertEqual(list(at.exception), [])
        self.assertTrue(any("HRP 权重与压力测试" in str(item.value) for item in at.subheader))

    def test_legacy_alias_opens_the_right_section(self) -> None:
        at = self._app()
        at.session_state["pending_nav"] = "复盘"
        at.run()
        self.assertEqual([str(item.value) for item in at.exception], [])
        self.assertTrue(any("雷达 · 海选与历史复盘" in str(item.value) for item in at.header))
        self.assertTrue(any("历史雷达多维归因" in str(item.value) for item in at.subheader))


if __name__ == "__main__":
    unittest.main()
