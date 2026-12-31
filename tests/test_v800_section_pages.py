# -*- coding: utf-8 -*-
"""V8.0.0: AI report panels are mounted once per intended page."""
from __future__ import annotations

import unittest
from pathlib import Path

from workbench.core import section_ai


ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


class SectionPageMountTests(unittest.TestCase):
    def test_each_section_panel_mounted_exactly_once(self):
        expected = {
            section_ai.SECTION_MACRO: "macro_ai",
            section_ai.SECTION_MARKET: "market_ai",
            section_ai.SECTION_SECTORS: "sectors_ai",
            section_ai.SECTION_REVIEW: "review_ai",
        }
        self.assertEqual(APP.count("section_ai_panel.render("), 4)
        for section, prefix in expected.items():
            marker = "section_ai.SECTION_%s" % section.upper()
            self.assertEqual(APP.count(marker), 1, section)
            self.assertIn('prefix="%s"' % prefix, APP)

    def test_titles_are_explicit(self):
        for title in ("宏观环境 · AI 证据报告", "大盘温度 · AI 证据报告", "板块轮动 · AI 证据报告", "雷达复盘 · AI 证据报告"):
            self.assertIn(title, APP)

    def test_review_shows_strategy_and_robustness(self):
        self.assertIn("策略维度", APP)
        self.assertIn("旧批次推断", APP)
        self.assertIn('"稳健性"', APP)
        self.assertIn("radar_strategy.robustness_text", APP)

    def test_panel_keeps_no_auto_call_boundary(self):
        panel = (ROOT / "workbench" / "ui" / "section_ai_panel.py").read_text(encoding="utf-8")
        self.assertIn("只有点击生成按钮才会发出一次请求", panel)
        self.assertIn("不发送持仓账本", panel)
        self.assertIn("不接券商", panel)
        self.assertIn("不产生买卖指令", panel)


if __name__ == "__main__":
    unittest.main()
