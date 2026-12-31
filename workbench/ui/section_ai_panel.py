"""Shared AI reading-report panel for macro, market, sectors and radar review.

One panel instance per section.  It reuses the local LLM configuration, shows a
preflight (prompt size, secret leak, budget) and only calls the model inside the
explicit "generate" button branch.  No automatic call, no position ledger sent.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

from workbench.core import llm_gateway, local_secrets, section_ai

PANEL_TITLE = "AI 研读报告（可选，点击才调用）"
PANEL_CAPTION = (
    "把本页已经算好的指标压缩成证据包，再由模型写一份可核对的中文研读摘要。"
    "没有 Key 也能看证据包和 Prompt；只有点击生成按钮才会发出一次请求，不会自动调用模型。"
    "不发送持仓账本、不接券商、不产生买卖指令。"
)


def _init_state(prefix: str, cfg: Dict[str, Any]) -> None:
    presets = {item["id"] for item in llm_gateway.provider_presets()}
    provider = str(cfg.get("provider") or "")
    defaults = {
        "preset": provider if provider in presets else "custom",
        "provider": provider,
        "base_url": str(cfg.get("base_url") or ""),
        "model": str(cfg.get("model") or ""),
        "api_key": "",
        "temperature": float(cfg.get("temperature") or 0.2),
        "max_tokens": int(cfg.get("max_tokens") or 3000),
        "price_in": float(cfg.get("price_input_per_m") or 0.0),
        "price_out": float(cfg.get("price_output_per_m") or 0.0),
        "budget": float(cfg.get("budget_cny") or 0.0),
    }
    for suffix, value in defaults.items():
        key = "%s_%s" % (prefix, suffix)
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_preset(prefix: str) -> None:
    choice = str(st.session_state.get("%s_preset" % prefix) or "custom")
    if choice == "custom":
        return
    preset = llm_gateway.provider_preset(choice)
    if not preset:
        return
    st.session_state["%s_provider" % prefix] = preset.get("id") or choice
    st.session_state["%s_base_url" % prefix] = preset.get("base_url") or ""
    st.session_state["%s_model" % prefix] = preset.get("model") or ""


def _status_line(status: Dict[str, Any]) -> str:
    if not status.get("configured"):
        return "模型：未配置。本地证据包、Prompt 和下载仍可用；配置后才能生成报告。"
    return "模型：%s ｜ %s ｜ %s ｜ %s" % (
        status.get("provider") or "—",
        status.get("model") or "—",
        status.get("base_url") or "—",
        "已保存 Key" if status.get("has_key") else "无 Key",
    )


def _render_config(prefix: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = local_secrets.get_llm_config()
    status = local_secrets.llm_status()
    if st.session_state.pop("%s_clear_flag" % prefix, False):
        for suffix in ("preset", "provider", "base_url", "model", "api_key", "temperature",
                       "max_tokens", "price_in", "price_out", "budget"):
            st.session_state.pop("%s_%s" % (prefix, suffix), None)
    if st.session_state.pop("%s_reset_key" % prefix, False):
        st.session_state["%s_api_key" % prefix] = ""
    _init_state(prefix, cfg)

    presets = llm_gateway.provider_presets()
    options = ["custom"] + [item["id"] for item in presets]
    labels = {"custom": "自定义 / 保持当前地址"}
    labels.update({item["id"]: item["label"] for item in presets})
    st.selectbox(
        "提供方预设（只改地址与模型名）",
        options=options,
        format_func=lambda key: labels.get(key, key),
        key="%s_preset" % prefix,
        on_change=_apply_preset,
        args=(prefix,),
    )
    st.caption("预设不会写 Key；保存后生效。Key 只保存在本地配置文件，不会进入 Prompt 或报告。")
    with st.form("%s_llm_form" % prefix, clear_on_submit=False):
        st.text_input("接口地址 base_url", key="%s_base_url" % prefix)
        st.text_input("模型名 model", key="%s_model" % prefix)
        api_key = st.text_input(
            "API Key（留空则保留已保存的 Key）",
            key="%s_api_key" % prefix,
            type="password",
            placeholder="已保存，留空保持不变" if status.get("has_key") else "sk-...",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            st.number_input("temperature", min_value=0.0, max_value=2.0, step=0.1, key="%s_temperature" % prefix)
            st.number_input("输入单价 / 百万 tokens", min_value=0.0, step=0.1, key="%s_price_in" % prefix)
        with col_b:
            st.number_input("max_tokens", min_value=128, max_value=8192, step=128, key="%s_max_tokens" % prefix)
            st.number_input("输出单价 / 百万 tokens", min_value=0.0, step=0.1, key="%s_price_out" % prefix)
        st.number_input("单次预算上限（与单价同币种；0 = 不设限）", min_value=0.0, step=1.0, key="%s_budget" % prefix)
        submitted = st.form_submit_button("保存配置")

    if submitted:
        base_url = str(st.session_state.get("%s_base_url" % prefix) or "").strip()
        model = str(st.session_state.get("%s_model" % prefix) or "").strip()
        try:
            local_secrets.save_llm_config(
                provider=str(st.session_state.get("%s_provider" % prefix) or "openai-compatible"),
                base_url=base_url,
                model=model,
                api_key=(str(api_key or "").strip() or None),
                temperature=float(st.session_state.get("%s_temperature" % prefix) or 0.2),
                max_tokens=int(st.session_state.get("%s_max_tokens" % prefix) or 3000),
                price_input_per_m=float(st.session_state.get("%s_price_in" % prefix) or 0.0),
                price_output_per_m=float(st.session_state.get("%s_price_out" % prefix) or 0.0),
                budget_cny=float(st.session_state.get("%s_budget" % prefix) or 0.0),
            )
        except ValueError as exc:
            st.error("保存失败：%s" % exc)
        else:
            st.session_state["%s_reset_key" % prefix] = True
            st.session_state["%s_flash" % prefix] = "模型配置已保存；Key 只在本地配置文件中。"
            st.rerun()

    raw_base = str(st.session_state.get("%s_base_url" % prefix) or "").strip()
    if not raw_base:
        st.caption("实际请求地址：尚未填写（先填接口地址与模型名，保存后再测试）")
    else:
        try:
            preview = llm_gateway.normalize_endpoint(raw_base)
        except Exception:  # noqa: BLE001 - preview only
            st.caption("实际请求地址：地址格式无效，请检查是否以 http:// 或 https:// 开头")
        else:
            st.caption("实际请求地址：%s" % preview)

    col_test, col_clear = st.columns(2)
    with col_test:
        can_test = bool(status.get("configured"))
        if st.button("测试连接（只发一句 OK）", key="%s_test" % prefix, disabled=not can_test):
            try:
                result = llm_gateway.test_connection(config=cfg)
            except Exception as exc:  # noqa: BLE001 - classified below
                st.session_state["%s_test_result" % prefix] = llm_gateway.classify_error(exc)
            else:
                st.session_state["%s_test_result" % prefix] = {
                    "ok": True,
                    "title": "连接成功",
                    "message": "模型回复：%s" % (result.get("reply") or ""),
                    "hint": "地址、Key 和模型名都能走通；测试不等于报告质量。",
                }
            st.rerun()
        if not can_test:
            st.caption("先保存接口地址、模型名和 Key，才能测试连接。")
    with col_clear:
        if st.button("清除本地 LLM 配置", key="%s_clear" % prefix):
            local_secrets.clear_llm_config()
            st.session_state["%s_clear_flag" % prefix] = True
            st.session_state.pop("%s_test_result" % prefix, None)
            st.session_state.pop("%s_error" % prefix, None)
            st.session_state["%s_flash" % prefix] = "已清除本地 LLM 配置；证据包与 Prompt 仍可用。"
            st.rerun()

    test = st.session_state.pop("%s_test_result" % prefix, None)
    if isinstance(test, dict):
        if test.get("ok"):
            st.success("%s：%s" % (test.get("title") or "成功", test.get("message") or ""))
        else:
            st.error("%s：%s" % (test.get("title") or "失败", test.get("message") or ""))
        if test.get("hint"):
            st.caption(test["hint"])
    return cfg, status


def _signature(fingerprint: str, prompt: str) -> str:
    return hashlib.md5((fingerprint + prompt).encode("utf-8")).hexdigest()


def _render_report(entry: Dict[str, Any], current_fp: str, prefix: str) -> None:
    clean = entry.get("clean") if isinstance(entry.get("clean"), dict) else {}
    audit = entry.get("audit") if isinstance(entry.get("audit"), dict) else {}
    if entry.get("fingerprint") and entry.get("fingerprint") != current_fp:
        st.warning("这份报告基于另一份证据快照；审计按报告自己的证据计算，不要与当前数字混读。")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("证据审计分", "%.0f" % float(audit.get("score") or 0.0))
    col_b.metric("引用覆盖率", "%.0f%%" % (float(audit.get("coverage") or 0.0) * 100.0))
    col_c.metric("带引用要点", int((audit.get("counts") or {}).get("covered") or 0))
    col_d.metric("未知证据", int((audit.get("counts") or {}).get("unknown_evidence") or 0))
    for warning in audit.get("warnings") or []:
        st.warning(warning)
    for error in entry.get("errors") or []:
        st.error(error)
    if entry.get("warnings"):
        with st.expander("校验警告", expanded=False):
            for warning in entry["warnings"]:
                st.caption("- %s" % warning)
    if clean.get("summary"):
        st.markdown("**结论**：%s" % clean["summary"])
    st.caption("判断：%s ｜ 置信度：%s" % (clean.get("verdict") or "—", clean.get("confidence") or "—"))
    points = clean.get("key_points") or []
    if points:
        st.dataframe(pd.DataFrame([{
            "序号": index,
            "要点": point.get("text") if isinstance(point, dict) else str(point),
            "证据": "、".join(point.get("evidence") or []) if isinstance(point, dict) else "",
        } for index, point in enumerate(points, start=1)]), width="stretch", hide_index=True)
    if clean.get("risks"):
        st.markdown("**风险与反例**")
        for line in clean["risks"]:
            st.caption("- %s" % line)
    if clean.get("next_checks"):
        st.markdown("**下一步核对**")
        for line in clean["next_checks"]:
            st.caption("- %s" % line)

    meta = dict(entry.get("meta") or {})
    meta["audit"] = audit
    md = section_ai.report_markdown(entry.get("section"), clean, entry.get("evidence") or [], meta=meta, audit=audit)
    payload = {
        "schema_version": section_ai.SCHEMA_VERSION,
        "section": entry.get("section"),
        "fingerprint": entry.get("fingerprint"),
        "created_at": entry.get("created_at"),
        "report": clean,
        "audit": audit,
        "meta": meta,
        "prompt_chars": len(entry.get("prompt") or ""),
    }
    col_json, col_md = st.columns(2)
    with col_json:
        st.download_button(
            "下载报告 JSON",
            data=json.dumps(payload, ensure_ascii=False, indent=2),
            file_name="section_ai_report.json",
            mime="application/json",
            key="%s_report_json" % prefix,
        )
    with col_md:
        st.download_button(
            "下载报告 Markdown",
            data=md.encode("utf-8"),
            file_name="section_ai_report.md",
            mime="text/markdown",
            key="%s_report_md" % prefix,
        )
    saved = st.session_state.get("%s_saved" % prefix) if isinstance(st.session_state.get("%s_saved" % prefix), dict) else {}
    if saved.get("signature") == entry.get("signature") and saved.get("path"):
        st.caption("已保存：%s" % saved["path"])
    else:
        if st.button("保存这次报告到本地", key="%s_save" % prefix):
            try:
                path = section_ai.save_report(
                    entry.get("section"), clean,
                    evidence=entry.get("evidence") or [],
                    prompt=entry.get("prompt") or "",
                    meta=meta,
                )
            except Exception as exc:  # noqa: BLE001 - report the concrete failure
                st.error("保存失败：%s: %s" % (type(exc).__name__, exc))
            else:
                st.session_state["%s_saved" % prefix] = {"signature": entry.get("signature"), "path": str(path)}
                st.rerun()


def _render_history(section: str, prefix: str) -> None:
    recent = section_ai.load_recent_reports(section, limit=5)
    with st.expander("历史研读报告（本地 JSON，只读）", expanded=False):
        if not recent:
            st.caption("还没有保存过这个模块的报告。")
            return
        labels = [
            "%s ｜ %s ｜ %s" % (
                item.get("created_at") or "—",
                (item.get("report") or {}).get("verdict") or "—",
                item.get("fingerprint") or "无指纹",
            )
            for item in recent
        ]
        choice = st.selectbox("选择一份历史报告", options=list(range(len(recent))), format_func=lambda index: labels[index],
                              key="%s_history" % prefix)
        item = recent[choice]
        report = item.get("report") if isinstance(item.get("report"), dict) else {}
        if report.get("summary"):
            st.markdown("**当时的结论**：%s" % report["summary"])
        st.caption("判断：%s ｜ 置信度：%s ｜ 证据 %s 条" % (
            report.get("verdict") or "—", report.get("confidence") or "—", len(item.get("evidence") or [])))
        if report.get("key_points"):
            st.dataframe(pd.DataFrame([{
                "要点": point.get("text") if isinstance(point, dict) else str(point),
                "证据": "、".join(point.get("evidence") or []) if isinstance(point, dict) else "",
            } for point in report["key_points"]]), width="stretch", hide_index=True)


def render(section: str, payload: Dict[str, Any], *, prefix: str, title: Optional[str] = None) -> None:
    """Render the shared AI panel for one page section."""
    name = section_ai.normalize_section(section)
    label = section_ai.section_label(name)
    flash = st.session_state.pop("%s_flash" % prefix, None)
    if flash:
        st.success(flash)
    st.markdown("### %s" % (title or ("🤖 " + PANEL_TITLE + " · " + label)))
    st.caption(PANEL_CAPTION)

    status = local_secrets.llm_status()
    st.caption(_status_line(status))
    with st.expander("模型连接与调用设置", expanded=not status.get("configured")):
        cfg, status = _render_config(prefix)

    evidence = section_ai.build_evidence(name, payload)
    prompt = section_ai.build_prompt(name, payload)
    stats = section_ai.prompt_stats(prompt, evidence)
    fp = section_ai.fingerprint(name, payload)
    estimate = llm_gateway.estimate_cost(
        len(prompt),
        max_output_tokens=int(cfg.get("max_tokens") or 3000),
        price_input_per_m=float(cfg.get("price_input_per_m") or 0.0),
        price_output_per_m=float(cfg.get("price_output_per_m") or 0.0),
    )
    budget = llm_gateway.budget_check(float(estimate.get("total_cost") or 0.0), float(cfg.get("budget_cny") or 0.0))
    secret = str(cfg.get("api_key") or "")
    leaked = bool(secret and secret in prompt)
    too_long = len(prompt) > llm_gateway.MAX_INPUT_CHARS

    with st.container(border=True):
        st.markdown("**1 · 证据包**")
        st.caption("证据只来自本页已计算的指标；敏感字段（持仓、成本价、账户）不进入证据包。")
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("证据条", stats["evidence_count"])
        col_b.metric("字符", stats["chars"])
        col_c.metric("估算 tokens", stats["estimated_tokens"])
        col_d.metric("最坏成本", ("%.4f" % float(estimate.get("total_cost") or 0.0)) if estimate.get("priced") else "—",
                     help="按输入 + max_tokens 估算；未填单价时不显示金额。")
        st.caption("证据指纹：%s ｜ 预估输入 %s tokens ｜ 最坏输出 %s tokens" % (
            fp, estimate.get("prompt_tokens"), estimate.get("max_output_tokens")))
        with st.expander("查看证据包与 Prompt", expanded=False):
            for item in evidence:
                st.caption("**[%s] %s**：%s" % (item["id"], item["label"], item["value"]))
            st.code(prompt, language="markdown")
        st.download_button(
            "导出 Prompt Markdown（不需要 Key）",
            data=prompt.encode("utf-8"),
            file_name="section_ai_prompt.md",
            mime="text/markdown",
            key="%s_prompt_download" % prefix,
        )

    with st.container(border=True):
        st.markdown("**2 · 发送前检查**")
        col_1, col_2, col_3 = st.columns(3)
        col_1.metric("体积", "通过" if not too_long else "过长")
        col_2.metric("密钥泄露", "未发现" if not leaked else "发现")
        col_3.metric("预算", "允许" if budget.get("allowed") else "超预算")
        st.caption("Prompt 上限 %s 字符；当前 %s 字符。%s" % (
            llm_gateway.MAX_INPUT_CHARS, len(prompt), budget.get("note") or ""))
        if too_long:
            st.error("Prompt 超过网关上限，请先缩小证据范围，不会发送。")
        if leaked:
            st.error("Prompt 中检测到 API Key，已禁止发送。")
        if not budget.get("allowed"):
            st.error("预估成本超出预算上限；请调整预算或单价后再生成。")

    with st.container(border=True):
        st.markdown("**3 · 生成并审计**")
        st.caption("点击后只发起一次请求；失败会按网络/鉴权/限流/格式分类提示，不自动重试。")
        can_generate = bool(status.get("configured")) and not too_long and not leaked and bool(budget.get("allowed"))
        if not status.get("configured"):
            st.caption("未配置模型；可以导出 Prompt，但生成按钮保持禁用。")
        if st.button("生成 AI 研读报告（一次请求）", key="%s_generate" % prefix, disabled=not can_generate):
            with st.spinner("模型正在整理证据，最多等待 90 秒…"):
                try:
                    data, meta = llm_gateway.chat_json(
                        prompt,
                        config=cfg,
                        max_tokens=int(cfg.get("max_tokens") or 3000),
                    )
                except Exception as exc:  # noqa: BLE001 - classified for the user
                    st.session_state["%s_error" % prefix] = llm_gateway.classify_error(exc)
                else:
                    checked = section_ai.validate_report(data, name, evidence_ids=[item["id"] for item in evidence])
                    audit = section_ai.audit_report(checked.get("clean") or {}, evidence)
                    actual = llm_gateway.usage_cost(
                        meta.get("usage") or {},
                        price_input_per_m=float(cfg.get("price_input_per_m") or 0.0),
                        price_output_per_m=float(cfg.get("price_output_per_m") or 0.0),
                    )
                    meta = dict(meta or {})
                    meta.update({
                        "section": name,
                        "fingerprint": fp,
                        "estimated_cost": estimate.get("total_cost"),
                        "actual_cost": actual.get("total_cost") if actual.get("priced") else None,
                        "budget": budget,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    })
                    st.session_state["%s_report" % prefix] = {
                        "section": name,
                        "clean": checked.get("clean") or {},
                        "raw": data,
                        "errors": checked.get("errors") or [],
                        "warnings": checked.get("warnings") or [],
                        "audit": audit,
                        "evidence": evidence,
                        "prompt": prompt,
                        "meta": meta,
                        "signature": _signature(fp, prompt),
                        "fingerprint": fp,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    }
                    st.session_state.pop("%s_error" % prefix, None)
                    st.session_state.pop("%s_saved" % prefix, None)
            st.rerun()

        error = st.session_state.pop("%s_error" % prefix, None)
        if isinstance(error, dict):
            st.error("%s：%s" % (error.get("title") or "生成失败", error.get("message") or ""))
            if error.get("hint"):
                st.caption(error["hint"])

        entry = st.session_state.get("%s_report" % prefix)
        if isinstance(entry, dict):
            _render_report(entry, fp, prefix)
        else:
            st.caption("还没有生成报告。先生成或先导出 Prompt 都可以；本地证据不受影响。")

    _render_history(name, prefix)
    st.caption("边界：报告只整理本地证据，不是收益预测，也不是买卖建议；不接券商、不自动下单，实盘开关保持关闭。")
