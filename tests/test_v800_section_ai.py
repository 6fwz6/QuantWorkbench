# -*- coding: utf-8 -*-
"""V8.0.0 cross-page AI evidence reports: core + panel tests (no network)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from workbench.core import section_ai
from workbench.ui import section_ai_panel


MACRO = {
    "view": {
        "macro_day": "2026-12-01",
        "stale_days": 1,
        "risk": "中性",
        "summary": ["外盘平稳", "人民币窄幅震荡"],
        "source": "本地缓存",
        "events": ["美联储议息临近"],
        "futures": "IF 基差 +0.8%",
        "warnings": ["部分商品数据缺失"],
    },
    "items": {"vix": {"label": "VIX", "last": 18.2, "chg_pct": -1.5}},
}
MARKET = {
    "trade_date": "2026-12-01",
    "source_label": "DuckDB 宽度",
    "temperature": {"score": 62.5, "label": "中性偏热"},
    "up": 2800,
    "down": 1900,
    "flat": 100,
    "limit_up": 40,
    "limit_down": 5,
    "total": 4800,
    "median_pct": 0.42,
    "gt3": 500,
    "lt3": 200,
    "up_ratio": 0.58,
    "ma20_above_ratio": 0.55,
    "series": [{"temperature": {"score": 50.0}}, {"temperature": {"score": 62.5}}],
}
SECTORS = {
    "as_of": "2026-12-01 15:00",
    "source_label": "公开行情",
    "sectors": [
        {"name": "半导体", "pct": 3.2, "leader": "示例科技", "leader_pct": 9.9, "flow": 1.2e8, "up_count": 40, "down_count": 2},
        {"name": "银行", "pct": -0.8, "leader": "示例银行", "leader_pct": 1.2, "flow": -3.0e7, "up_count": 5, "down_count": 30},
    ],
    "official": [{"name": "CPO", "pct": 2.1}],
}
REVIEW = {
    "summary": {"batches": 2, "items_total": 8, "items_with_entry": 7, "overall_win_rate_excess": 0.57, "avg_excess": 0.012, "best_horizon_label": "T+3"},
    "overall": {"horizons": {"1": {"samples": 7, "win_rate_excess": 0.5, "avg_excess": 0.003}, "3": {"samples": 6, "win_rate_excess": 0.57, "avg_excess": 0.012}}},
    "strategies": [{"strategy_label": "动量突破策略", "batches": 1, "triggered": 4, "t3_samples": 3, "t3_win_rate": 0.66, "t3_excess": 0.02, "inferred": False}],
    "environment": {"temperature": [{"bucket": "震荡(30-70)", "items_total": 8, "t3_excess": 0.012}], "macro_risk": []},
    "batches": [{"scan_date": "2026-12-01", "strategy_label": "动量突破策略", "triggered": 4, "stats": {"t3_excess": 0.02}}],
    "diagnosis": "样本不大，只作分组描述。",
}


class EvidenceTests(unittest.TestCase):
    def test_all_sections_have_ordered_evidence(self):
        for section, payload, size in (
            (section_ai.SECTION_MACRO, MACRO, 6),
            (section_ai.SECTION_MARKET, MARKET, 6),
            (section_ai.SECTION_SECTORS, SECTORS, 6),
            (section_ai.SECTION_REVIEW, REVIEW, 7),
        ):
            evidence = section_ai.build_evidence(section, payload)
            self.assertEqual(len(evidence), size)
            self.assertEqual([row["id"] for row in evidence], ["E%d" % i for i in range(1, size + 1)])
            self.assertTrue(all(row["value"] for row in evidence))

    def test_market_evidence_keeps_trend_and_gap(self):
        text = " ".join(row["value"] for row in section_ai.build_evidence(section_ai.SECTION_MARKET, MARKET))
        self.assertIn("62.5", text)
        self.assertIn("上涨 2800", text)
        self.assertIn("近 2 个交易日", text)

    def test_fingerprint_is_stable_and_sensitive(self):
        first = section_ai.fingerprint(section_ai.SECTION_MARKET, MARKET)
        self.assertEqual(first, section_ai.fingerprint(section_ai.SECTION_MARKET, dict(MARKET)))
        changed = dict(MARKET)
        changed["temperature"] = {"score": 61.0, "label": "中性偏热"}
        self.assertNotEqual(first, section_ai.fingerprint(section_ai.SECTION_MARKET, changed))

    def test_review_evidence_uses_percentage_points(self):
        text = " ".join(row["value"] for row in section_ai.build_evidence(section_ai.SECTION_REVIEW, REVIEW))
        self.assertIn("+57.00%", text)
        self.assertIn("+1.20%", text)

    def test_prompt_contains_schema_and_limits(self):
        prompt = section_ai.build_prompt(section_ai.SECTION_MACRO, MACRO)
        self.assertIn("E1", prompt)
        self.assertIn("只输出一个 JSON", prompt)
        self.assertIn("不提供目标价", prompt)
        stats = section_ai.prompt_stats(prompt, section_ai.build_evidence(section_ai.SECTION_MACRO, MACRO))
        self.assertGreater(stats["estimated_tokens"], 100)
        self.assertEqual(stats["evidence_count"], 6)

    def test_validate_coerces_bad_verdict_and_flags_unknown_evidence(self):
        checked = section_ai.validate_report(
            {
                "summary": "测试结论",
                "verdict": "必须上涨",
                "confidence": "极高",
                "key_points": [{"text": "宽度偏强", "evidence": ["E1", "E99"]}],
                "evidence": ["E1"],
            },
            section_ai.SECTION_MARKET,
            evidence_ids=["E1", "E2"],
        )
        self.assertEqual(checked["clean"]["verdict"], "数据不足")
        self.assertEqual(checked["clean"]["confidence"], "中")
        self.assertTrue(any("E99" in warning for warning in checked["warnings"]))

    def test_audit_scores_citation_coverage(self):
        report = {
            "summary": "宽度中性偏强",
            "verdict": "均衡",
            "confidence": "中",
            "key_points": [
                {"text": "上涨家数占优", "evidence": ["E3"]},
                {"text": "温度 62.5", "evidence": ["E2"]},
            ],
            "evidence": ["E2", "E3"],
        }
        evidence = section_ai.build_evidence(section_ai.SECTION_MARKET, MARKET)
        audit = section_ai.audit_report(report, evidence)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["coverage"], 1.0)
        self.assertGreaterEqual(audit["score"], 80)

    def test_report_round_trip(self):
        evidence = section_ai.build_evidence(section_ai.SECTION_SECTORS, SECTORS)
        report = {"summary": "半导体领先", "verdict": "主线清晰", "confidence": "中", "key_points": [{"text": "半导体涨幅居前", "evidence": ["E2"]}], "evidence": ["E2"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = section_ai.save_report(section_ai.SECTION_SECTORS, report, evidence=evidence, prompt="p", meta={"model": "test"}, root=Path(tmp))
            self.assertTrue(path.exists())
            recent = section_ai.load_recent_reports(section_ai.SECTION_SECTORS, root=Path(tmp))
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["report"]["verdict"], "主线清晰")


def _panel_app():
    import streamlit as st
    from workbench.core import section_ai as core
    from workbench.ui import section_ai_panel as panel
    st.session_state.clear()
    payload = {
        "trade_date": "2026-12-01",
        "source_label": "DuckDB 宽度",
        "temperature": {"score": 62.5, "label": "中性偏热"},
        "up": 2800,
        "down": 1900,
        "flat": 100,
        "limit_up": 40,
        "limit_down": 5,
        "total": 4800,
        "median_pct": 0.42,
        "gt3": 500,
        "lt3": 200,
        "up_ratio": 0.58,
        "ma20_above_ratio": 0.55,
    }
    panel.render(core.SECTION_MARKET, payload, prefix="t", title="测试 · AI 报告")


class PanelTests(unittest.TestCase):
    def test_panel_renders_without_calling_model(self):
        from streamlit.testing.v1 import AppTest
        from workbench.core import llm_gateway, local_secrets

        original = llm_gateway.chat_json
        original_get = local_secrets.get_llm_config
        original_status = local_secrets.llm_status
        called = {"value": False}

        def fake_chat(*args, **kwargs):
            called["value"] = True
            raise AssertionError("panel must not call the model before a click")

        llm_gateway.chat_json = fake_chat
        local_secrets.get_llm_config = lambda: {}
        local_secrets.llm_status = lambda: {"configured": False}
        try:
            at = AppTest.from_function(_panel_app, default_timeout=30)
            at.run()
        finally:
            llm_gateway.chat_json = original
            local_secrets.get_llm_config = original_get
            local_secrets.llm_status = original_status
        self.assertFalse(called["value"])
        self.assertEqual(list(at.exception), [])
        labels = [str(item.label) for item in at.button]
        self.assertIn("生成 AI 研读报告（一次请求）", labels)
        generate = [item for item in at.button if str(item.label) == "生成 AI 研读报告（一次请求）"][0]
        self.assertTrue(generate.disabled)
        self.assertIn("导出 Prompt Markdown", Path(section_ai_panel.__file__).read_text(encoding="utf-8"))
        marks = "\n".join(str(item.value) for item in at.markdown)
        self.assertIn("测试 · AI 报告", marks)
        self.assertIn("1 · 证据包", marks)
        self.assertIn("2 · 发送前检查", marks)
        self.assertIn("3 · 生成并审计", marks)
        self.assertTrue(any("还没有生成报告" in str(item.value) for item in at.caption))


if __name__ == "__main__":
    unittest.main()
