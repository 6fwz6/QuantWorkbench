# -*- coding: utf-8 -*-
"""V7.8.1: whole-market diagnosis page with a four-zone information architecture.

The page is deliberately split into tabs rather than one long stack:
1. market overview -- breadth, distribution and data quality first;
2. candidate list -- one table and the controls that only affect that table;
3. actions and exports -- watchlist, AI hand-off and deterministic Markdown;
4. AI evidence report -- model settings, prompt preflight, one explicit call,
   report audit and local history.

The model settings are a collapsed setting, not the headline.  No model call
happens on page load.  No position ledger is sent.  No order-routing path exists
here.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from workbench.core import (
    data,
    bar_reader,
    lab_context,
    llm_gateway,
    local_secrets,
    market_diagnosis,
    stock_names,
)

PAGE_CAPTION = (
    "先看全市场宽度，再筛候选，最后决定要不要让模型读压缩证据包。"
    "筛选与导出不需要 Key；只有点击生成按钮才会发出一次请求，不会自动调用模型。"
    "本页不发送持仓账本、不接券商、不自动下单；实盘开关保持关闭。"
)


def _pct(value: Any, digits: int = 2, signed: bool = True) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    sign = "+" if signed and number > 0 else ""
    return ("%s%." + str(digits) + "f%%") % (sign, number * 100.0)


def _num(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return ("%." + str(digits) + "f") % number


def _money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number >= 1e8:
        return "%.2f 亿" % (number / 1e8)
    if number >= 1e4:
        return "%.0f 万" % (number / 1e4)
    return "%.0f" % number


def _payload_options(session_payload: Any, origin: Any, disk_payload: Any) -> Dict[str, Dict[str, Any]]:
    options = {}
    if market_diagnosis.is_sweep_payload(session_payload):
        options["会话内从磁盘恢复" if origin == "disk" else "当前会话中的海选"] = session_payload
    if market_diagnosis.is_sweep_payload(disk_payload):
        options["磁盘最新海选"] = disk_payload
    return options


def _load_payload() -> tuple[Dict[str, Any], str]:
    try:
        saved = lab_context.load_sweep()
    except (OSError, ValueError):
        saved = {}
    choices = _payload_options(st.session_state.get("lab_sweep"), st.session_state.get("lab_sweep_origin"), saved)
    seen = {
        str(batch.get("run_id") or "")
        for batch in choices.values()
        if isinstance(batch, dict) and str(batch.get("run_id") or "")
    }
    try:
        archived = lab_context.list_sweeps(limit=10)
    except (OSError, ValueError):
        archived = []
    for item in archived:
        run_id = str(item.get("run_id") or "")
        if not run_id or run_id in seen:
            continue
        generated = str(item.get("generated_at") or item.get("archived_at") or "未记录生成时间")
        label = "本地归档 · %s · %s" % (generated[:19], run_id[:10])
        if label in choices:
            label += " · %s" % run_id[-6:]
        choices[label] = {"__archive_run_id__": run_id}
        seen.add(run_id)
    handoff = st.session_state.get("research_handoff") or {}
    handoff_run = str(handoff.get("run_id") or "")
    if handoff_run and st.session_state.get("_mdiag_handoff_applied") != handoff_run:
        target_key = None
        for key, batch in choices.items():
            batch_run = str(
                (batch or {}).get("run_id") or (batch or {}).get("__archive_run_id__") or ""
            )
            if batch_run == handoff_run:
                target_key = key
                break
        if target_key:
            st.session_state["mdiag_source"] = target_key
            st.session_state["_mdiag_handoff_applied"] = handoff_run
            st.session_state["mdiag_handoff_note"] = (
                "已从策略实验室带入批次 %s；只切换查看对象，不重跑海选，也不改门槛。"
                % handoff_run[:12]
            )
        else:
            st.session_state["_mdiag_handoff_missing"] = handoff_run
            st.session_state["mdiag_handoff_note"] = (
                "策略实验室带入的批次 %s 不在会话或最近归档里；仍可手动选择其它批次。"
                % handoff_run[:12]
            )
    if not choices:
        return {}, ""
    if st.session_state.get("mdiag_source") not in choices:
        st.session_state["mdiag_source"] = next(iter(choices))
    def label(key: str) -> str:
        batch = choices[key]
        if batch.get("__archive_run_id__"):
            return key
        generated = str(batch.get("generated_at") or "未记录生成时间")
        run_id = str(batch.get("run_id") or "")[:10]
        return " ｜ ".join(part for part in (key, generated, run_id) if part)

    selected = st.radio("诊断哪个海选批次？", list(choices), key="mdiag_source", format_func=label)
    handoff_note = st.session_state.pop("mdiag_handoff_note", None)
    if handoff_note:
        st.info(handoff_note)
    st.caption(
        "磁盘最新：reports/validation/sweep_latest.json；本地归档：reports/validation/sweeps/"
        "（最多 10 份，按 run_id 不覆盖）。切换来源不会重跑海选。"
    )
    batch = choices[selected]
    if batch.get("__archive_run_id__"):
        try:
            batch = lab_context.load_sweep_archive(str(batch["__archive_run_id__"]))
        except (OSError, ValueError) as exc:
            st.error("归档批次读取失败：%s" % exc)
            return {}, ""
        if not market_diagnosis.is_sweep_payload(batch):
            st.error("归档文件内容不是有效海选批次，已停止诊断。")
            return {}, ""
    return batch, selected


def _go_to_sweep(key: str) -> None:
    if st.button("去策略实验室 · 全市场海选", key=key):
        st.session_state["pending_nav"] = "全市场海选回测"
        st.rerun()


def _apply_threshold_preset() -> None:
    name = st.session_state.get("mdiag_preset", "balanced")
    try:
        thresholds = market_diagnosis.preset_thresholds(name)
    except ValueError:
        return
    st.session_state["mdiag_min_sharpe"] = float(thresholds["min_sharpe"])
    st.session_state["mdiag_min_return"] = float(thresholds["min_return"]) * 100.0
    st.session_state["mdiag_max_dd"] = float(thresholds["max_drawdown"]) * 100.0
    st.session_state["mdiag_min_trades"] = int(thresholds["min_trades"])


def _init_threshold_state() -> None:
    balanced = market_diagnosis.preset_thresholds("balanced")
    defaults = {
        "mdiag_preset": "balanced",
        "mdiag_min_sharpe": float(balanced["min_sharpe"]),
        "mdiag_min_return": float(balanced["min_return"]) * 100.0,
        "mdiag_max_dd": float(balanced["max_drawdown"]) * 100.0,
        "mdiag_min_trades": int(balanced["min_trades"]),
        "mdiag_top_n": 30,
        "mdiag_include_watch": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_provider_preset() -> None:
    choice = str(st.session_state.get("mdiag_provider_preset") or "custom")
    if choice == "custom":
        return
    preset = llm_gateway.provider_preset(choice)
    if not preset:
        return
    st.session_state["mdiag_provider"] = preset["id"]
    st.session_state["mdiag_base_url"] = preset["base_url"]
    st.session_state["mdiag_model"] = preset["model"]


def _init_llm_state(cfg: Dict[str, Any]) -> None:
    presets = {item["id"] for item in llm_gateway.provider_presets()}
    current = str(cfg.get("provider") or "openai-compatible")
    if "mdiag_provider_preset" not in st.session_state:
        st.session_state["mdiag_provider_preset"] = current if current in presets else "custom"
    defaults = {
        "mdiag_provider": current,
        "mdiag_base_url": str(cfg.get("base_url") or ""),
        "mdiag_model": str(cfg.get("model") or ""),
        "mdiag_api_key": "",
        "mdiag_temperature": float(cfg.get("temperature") or 0.2),
        "mdiag_max_tokens": int(cfg.get("max_tokens") or 3000),
        "mdiag_price_in": float(cfg.get("price_input_per_m") or 0.0),
        "mdiag_price_out": float(cfg.get("price_output_per_m") or 0.0),
        "mdiag_budget": float(cfg.get("budget_cny") or 0.0),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _fetch_liquidity(symbols: List[str], cutoff: date) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    start = cutoff - timedelta(days=150)
    end = cutoff.isoformat()
    progress = st.progress(0.0, text="读取本地 DuckDB 日线…")
    try:
        for index, symbol in enumerate(symbols, start=1):
            try:
                bars = bar_reader.market_bars(symbol, start.isoformat(), end, adjust="none", as_of=end)
                out[symbol] = market_diagnosis.turnover_liquidity(bars.to_dict("records"), cutoff)
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the rest
                out[symbol] = market_diagnosis.turnover_liquidity([], cutoff)
                out[symbol]["note"] = "读取失败：%s" % type(exc).__name__
            progress.progress(index / len(symbols), text="读取 %d/%d" % (index, len(symbols)))
    finally:
        progress.empty()
    return out


def rounded(value: Any, digits: int, scale: int = 1) -> float | None:
    try:
        number = float(value) * scale
    except (TypeError, ValueError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def _missing_evidence(row: Dict[str, Any], names: Dict[str, str], has_liquidity: bool) -> str:
    symbol = str(row.get("symbol") or "")
    items: List[str] = []
    if not names.get(symbol):
        items.append("名称未补全")
    if not has_liquidity or not row.get("liquidity_label"):
        items.append("流动性未读取")
    elif row.get("adv_amount") is None:
        items.append("成交额不可用")
    trades = row.get("trades")
    if trades is None or int(trades) < 5:
        items.append("交易样本 <5 笔")
    if row.get("status") != "candidate":
        items.append("硬门槛未通过")
    if not row.get("valid"):
        items.append("关键指标缺失")
    items.append("样本外验证")
    return "、".join(dict.fromkeys(items))


def _out_of_sample_status(row: Dict[str, Any], wfa_symbols: set[str]) -> str:
    if str(row.get("symbol") or "") in wfa_symbols:
        return "实验室有 WFA；未绑定本批次"
    return "未验证（本批次为区间内回测）"


def _candidate_frame(
    rows: List[Dict[str, Any]], names: Dict[str, str], *, wfa_symbols: set[str] | None = None,
) -> pd.DataFrame:
    # Only show the liquidity column after the user deliberately fetches it.
    # An all-"未补充" column is noise, not information.
    has_liquidity = any(row.get("liquidity_label") for row in rows)
    known_wfa = set(wfa_symbols or ())
    records = []
    for rank, row in enumerate(rows, start=1):
        flags = row.get("flags") or []
        record = {
            "排名": rank,
            "代码": row.get("symbol") or "—",
            "名称": names.get(str(row.get("symbol") or ""), "") or "—",
            "收益%": rounded(row.get("total_return"), 2, 100),
            "夏普": rounded(row.get("sharpe"), 2),
            "回撤%": rounded(row.get("max_drawdown"), 2, 100),
            "笔数": row.get("trades"),
            "排序分": rounded(row.get("screen_score"), 1),
            "状态": market_diagnosis.STATUS_LABELS.get(str(row.get("status") or ""), "—"),
            "入围原因": "；".join(str(item) for item in (row.get("reasons") or [])) or "未记录",
            "尚缺证据": _missing_evidence(row, names, has_liquidity),
            "样本外状态": _out_of_sample_status(row, known_wfa),
        }
        if has_liquidity:
            record.update({
                "流动性": row.get("liquidity_label") or "未补充",
                "日均成交额（元）": rounded(row.get("adv_amount"), 2),
                "成交额样本 / 日线": ("%s / %s" % (row.get("liquidity_samples"), row.get("liquidity_bars"))
                                     if row.get("liquidity_samples") is not None else "—"),
                "计算截止日": row.get("liquidity_cutoff") or "—",
                "最后日线": row.get("liquidity_last_bar") or "—",
                "最后成交额样本": row.get("liquidity_last_amount") or "—",
                "流动性来源": row.get("liquidity_source") or "—",
                "流动性备注": row.get("liquidity_note") or ("样本不足 20 个" if row.get("liquidity_insufficient") else ""),
            })
        record["标签"] = "、".join(
            market_diagnosis.FLAG_LABELS.get(str(flag), str(flag)) for flag in flags
        ) or "无"
        records.append(record)
    return pd.DataFrame(records)


def _scatter(snapshot: Dict[str, Any], thresholds: Dict[str, float]) -> go.Figure:
    rows = [row for row in (snapshot.get("rows") or []) if row.get("valid")]
    colors = {"candidate": "#f2c14e", "watch": "#7aa6c2", "reject": "#8d8d8d"}
    fig = go.Figure()
    for status in ("reject", "watch", "candidate"):
        subset = [row for row in rows if row.get("status") == status]
        if not subset:
            continue
        fig.add_trace(go.Scatter(
            x=[float(row.get("max_drawdown") or 0.0) * 100.0 for row in subset],
            y=[float(row.get("total_return") or 0.0) * 100.0 for row in subset],
            mode="markers",
            name=market_diagnosis.STATUS_LABELS.get(status, status),
            text=[str(row.get("symbol") or "") for row in subset],
            hovertemplate="%{text}<br>回撤 %{x:.1f}%<br>收益 %{y:.1f}%<extra></extra>",
            marker={"size": 7 if status != "candidate" else 10, "color": colors[status], "opacity": 0.78},
        ))
    fig.add_hline(y=float(thresholds.get("min_return") or 0.0) * 100.0, line_dash="dot", line_color="#c56b6b")
    fig.add_vline(x=float(thresholds.get("max_drawdown") or 1.0) * 100.0, line_dash="dot", line_color="#c56b6b")
    fig.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="最大回撤 %",
        yaxis_title="区间收益 %",
        legend={"orientation": "h", "y": 1.02},
    )
    return fig


def _render_config() -> tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = local_secrets.get_llm_config()
    status = local_secrets.llm_status()
    if st.session_state.pop("mdiag_clear_llm_flag", False):
        for key in ("mdiag_provider_preset", "mdiag_provider", "mdiag_base_url", "mdiag_model",
                    "mdiag_api_key", "mdiag_temperature", "mdiag_max_tokens", "mdiag_price_in",
                    "mdiag_price_out", "mdiag_budget"):
            st.session_state.pop(key, None)
    if st.session_state.pop("mdiag_reset_key", False):
        st.session_state["mdiag_api_key"] = ""
    _init_llm_state(cfg)
    presets = llm_gateway.provider_presets()
    options = ["custom"] + [item["id"] for item in presets]
    labels = {"custom": "自定义 / 保持当前地址"}
    labels.update({item["id"]: item["label"] for item in presets})
    st.selectbox(
        "提供方预设（只填地址与模型，不填 Key）",
        options=options,
        format_func=lambda key: labels.get(key, key),
        key="mdiag_provider_preset",
        on_change=_apply_provider_preset,
    )
    st.caption("选预设只改地址和模型名；保存后才会生效。任何情况下都不会把 Key 写进报告或 Prompt。")
    with st.form("mdiag_llm_form", clear_on_submit=False):
        base_url = st.text_input("接口地址 base_url", key="mdiag_base_url")
        model = st.text_input("模型名 model", key="mdiag_model")
        api_key = st.text_input(
            "API Key（留空则保留已保存的 Key）",
            key="mdiag_api_key",
            type="password",
            placeholder="已保存，留空保持不变" if status.get("has_key") else "sk-...",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            temperature = st.number_input("temperature", min_value=0.0, max_value=2.0, step=0.1, key="mdiag_temperature")
            price_in = st.number_input("输入单价 / 百万 tokens", min_value=0.0, step=0.1, key="mdiag_price_in")
        with col_b:
            max_tokens = st.number_input("max_tokens", min_value=128, max_value=8192, step=128, key="mdiag_max_tokens")
            price_out = st.number_input("输出单价 / 百万 tokens", min_value=0.0, step=0.1, key="mdiag_price_out")
        budget = st.number_input("单次预算上限（与单价同币种；0 = 不设限）", min_value=0.0, step=1.0, key="mdiag_budget")
        submitted = st.form_submit_button("保存配置")
    if submitted:
        try:
            local_secrets.save_llm_config(
                provider=str(st.session_state.get("mdiag_provider") or "openai-compatible"),
                base_url=base_url,
                model=model,
                api_key=(api_key.strip() or None),
                temperature=temperature,
                max_tokens=max_tokens,
                price_input_per_m=price_in,
                price_output_per_m=price_out,
                budget_cny=budget,
            )
        except ValueError as exc:
            st.error("保存失败：%s" % exc)
        else:
            st.session_state["mdiag_reset_key"] = True
            st.session_state["mdiag_config_flash"] = "配置已保存；Key 只在本地配置文件中。"
            st.rerun()

    raw_base = str(st.session_state.get("mdiag_base_url") or "").strip()
    if not raw_base:
        st.caption("实际请求地址：尚未填写（先填接口地址与模型名，保存后再测试）")
    else:
        try:
            preview = llm_gateway.normalize_endpoint(raw_base)
            st.caption("实际请求地址：%s" % preview)
        except Exception:  # noqa: BLE001 - preview is informative only
            st.caption("实际请求地址：地址格式无效，请检查是否以 http:// 或 https:// 开头")

    col_test, col_clear = st.columns([1, 1])
    with col_test:
        can_test = bool(status.get("configured"))
        if st.button("测试连接（只发一句 OK）", key="mdiag_test_llm", disabled=not can_test):
            try:
                result = llm_gateway.test_connection(config=cfg)
            except Exception as exc:  # noqa: BLE001 - classified below
                st.session_state["mdiag_test_result"] = llm_gateway.classify_error(exc)
            else:
                st.session_state["mdiag_test_result"] = {
                    "ok": True, "title": "连接成功", "message": "模型回复：%s" % (result.get("reply") or ""),
                    "hint": "地址、Key 和模型名都能走通；测试不等于诊断质量。", "retryable": False,
                }
            st.rerun()
        if not can_test:
            st.caption("先保存接口地址、模型名和 Key，才能测试连接。")
    with col_clear:
        if st.button("清除本地 LLM 配置", key="mdiag_clear_llm"):
            local_secrets.clear_llm_config()
            st.session_state["mdiag_clear_llm_flag"] = True
            st.session_state.pop("mdiag_test_result", None)
            st.session_state.pop("mdiag_error", None)
            st.session_state["mdiag_config_flash"] = "已清除本地 LLM 配置；本地筛选与 Prompt 仍可用。"
            st.rerun()

    test = st.session_state.pop("mdiag_test_result", None)
    if isinstance(test, dict):
        if test.get("ok"):
            st.success("%s：%s" % (test.get("title") or "成功", test.get("message") or ""))
        else:
            st.error("%s：%s" % (test.get("title") or "失败", test.get("message") or ""))
        if test.get("hint"):
            st.caption(test["hint"])
    return cfg, status


def _show_report_match(entry: Dict[str, Any], fingerprint: str, signature: str) -> None:
    saved_fp = entry.get("fingerprint")
    saved_sig = entry.get("prompt_signature") or entry.get("signature")
    if not saved_fp or not saved_sig:
        st.caption("报告缺少可核对的快照或调用签名；只按当时的记录阅读。")
    elif not fingerprint:
        st.caption("没有可比较的当前快照；这里只显示报告原始记录。")
    elif saved_fp != fingerprint:
        st.warning("报告不属于当前筛选快照。以下为报告生成时的证据，请勿与当前候选混读。")
    elif saved_sig != signature:
        st.warning("快照一致，但 Prompt 或模型调用参数已变化；以下是上一次调用的报告。")
    else:
        st.caption("报告与当前快照、Prompt 和模型调用参数一致。")


def _render_report(entry: Dict[str, Any], names: Dict[str, str], current_fp: str, signature: str) -> None:
    checked = entry.get("checked") or {}
    _show_report_match(entry, current_fp, signature)
    snap = entry.get("snapshot") if isinstance(entry.get("snapshot"), dict) else {}
    if not snap.get("evidence_ids"):
        st.warning("这份会话报告缺少原始证据映射，不能用当前快照重新审计。请保留旧记录，或检查后重新生成。")
        return
    st.caption("报告生成：%s ｜ 海选生成：%s ｜ 批次：%s ｜ 模型：%s" % (
        entry.get("created_at") or "未记录", snap.get("generated_at") or "未记录",
        snap.get("run_id") or "未记录", (entry.get("meta") or {}).get("model") or "未记录",
    ))
    audit = market_diagnosis.audit_report(checked, snap)
    if not checked.get("ok"):
        st.warning("报告未通过结构或代码校验；以下仅供排查，不作为已验证结论。")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("证据审计分", "%.0f" % float(audit.get("score") or 0.0))
    col_b.metric("引用覆盖率", "%.0f%%" % (float(audit.get("coverage") or 0.0) * 100.0))
    col_c.metric("结论冲突", int((audit.get("counts") or {}).get("conflicts") or 0))
    col_d.metric("候选数", int((audit.get("counts") or {}).get("candidates") or 0))
    if audit.get("warnings"):
        for warning in audit["warnings"]:
            st.warning(warning)
    if checked.get("errors"):
        for error in checked["errors"]:
            st.error(error)
    if checked.get("warnings"):
        with st.expander("校验警告", expanded=False):
            for warning in checked["warnings"]:
                st.caption("- %s" % warning)
    clean = checked.get("clean") or {}
    if clean.get("summary"):
        st.markdown("**总判断**：%s" % clean["summary"])
    if clean.get("market_view"):
        st.markdown("**市场观点**：%s" % clean["market_view"])
    items = clean.get("candidates") or []
    if items:
        rows = []
        for item in items:
            symbol = str(item.get("symbol") or "")
            local = next((row for row in (snap.get("rows") or []) if str(row.get("symbol")) == symbol), {})
            rows.append({
                "代码": symbol,
                "名称": names.get(symbol) or "—",
                "结论": item.get("verdict") or "—",
                "本地状态": market_diagnosis.STATUS_LABELS.get(str(local.get("status") or ""), "—"),
                "收益%": rounded(local.get("total_return"), 2, 100),
                "夏普": rounded(local.get("sharpe"), 2),
                "理由": "；".join(item.get("reasons") or []),
                "风险": "；".join(item.get("risks") or []),
                "证据": "、".join(item.get("evidence") or []),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if clean.get("data_gaps"):
        st.markdown("**数据缺口**：")
        for line in clean["data_gaps"]:
            st.caption("- %s" % line)
    if clean.get("next_checks"):
        st.markdown("**下一步核查**：")
        for line in clean["next_checks"]:
            st.caption("- %s" % line)

    meta = dict(entry.get("meta") or {})
    meta.update(audit=audit, created_at=entry.get("created_at"),
                fingerprint=entry.get("fingerprint"), signature=entry.get("signature"))
    md = market_diagnosis.report_markdown(checked, snap, meta=meta, names=names)
    json_payload = {
        "schema_version": market_diagnosis.SCHEMA_VERSION,
        "fingerprint": entry.get("fingerprint"),
        "prompt_signature": entry.get("signature"),
        "created_at": entry.get("created_at"),
        "report": checked,
        "snapshot": market_diagnosis.report_snapshot(snap),
        "meta": meta,
        "prompt": entry.get("prompt"),
        "raw_response": entry.get("raw"),
    }
    col_json, col_md = st.columns(2)
    with col_json:
        st.download_button(
            "下载报告 JSON", data=json.dumps(json_payload, ensure_ascii=False, indent=2),
            file_name="market_diagnosis_report.json", mime="application/json", key="mdiag_report_json",
        )
    with col_md:
        st.download_button(
            "下载报告 Markdown", data=md.encode("utf-8"),
            file_name="market_diagnosis_report.md", mime="text/markdown", key="mdiag_report_md",
        )
    saved = st.session_state.get("mdiag_saved") if isinstance(st.session_state.get("mdiag_saved"), dict) else {}
    if saved.get("signature") == entry.get("signature") and saved.get("path"):
        st.caption("已保存：%s" % saved["path"])
    else:
        if st.button("保存这次报告到本地", key="mdiag_save"):
            try:
                path = market_diagnosis.save_report(
                    checked, snap, prompt=entry.get("prompt") or "",
                    raw_response=json.dumps(entry.get("raw") or {}, ensure_ascii=False),
                    meta=meta, signature=entry.get("signature") or "",
                    created_at=entry.get("created_at") or "", snapshot_fingerprint=entry.get("fingerprint") or "",
                )
            except Exception as exc:  # noqa: BLE001 - show the concrete failure
                st.error("保存失败：%s: %s" % (type(exc).__name__, exc))
            else:
                st.session_state["mdiag_saved"] = {"signature": entry.get("signature"), "path": str(path)}
                st.rerun()


def _render_history(fingerprint: str, signature: str, names: Dict[str, str]) -> None:
    recent = market_diagnosis.load_recent_reports(5)
    with st.expander("历史报告（本地 JSON，只读预览）", expanded=False):
        if not recent:
            st.caption("还没有保存过报告。")
            return
        labels = []
        for item in recent:
            labels.append("%s ｜ %s ｜ %s" % (
                item.get("created_at") or "—",
                (item.get("snapshot") or {}).get("caption") or "—",
                (item.get("fingerprint") or "无指纹"),
            ))
        choice = st.selectbox("选择一份报告", options=list(range(len(recent))), format_func=lambda index: labels[index])
        item = recent[choice]
        _show_report_match(item, fingerprint, signature)
        historical = item.get("snapshot") or {}
        st.caption("报告生成：%s ｜ 保存：%s ｜ 海选批次：%s ｜ 模型：%s" % (
            item.get("created_at") or "未记录", item.get("saved_at") or "未记录",
            historical.get("run_id") or "未记录", (item.get("meta") or {}).get("model") or "未记录",
        ))
        if not historical.get("evidence_ids"):
            st.caption("旧报告未保存证据映射，只预览原文，不重新审计。")
        report = item.get("report") or {}
        clean = report.get("clean") if isinstance(report, dict) else {}
        clean = clean if isinstance(clean, dict) else {}
        if clean.get("summary"):
            st.markdown("**当时的判断**：%s" % clean["summary"])
        stats = (item.get("snapshot") or {}).get("stats") or {}
        st.caption("当时有效样本 %s，正收益占比 %s，严格候选 %s。" % (
            stats.get("valid", "—"), _pct(stats.get("positive_ratio"), signed=False), stats.get("candidate", "—"),
        ))
        if clean.get("candidates"):
            st.dataframe(pd.DataFrame([{
                "代码": str(row.get("symbol") or ""),
                "名称": names.get(str(row.get("symbol") or "")) or "—",
                "结论": row.get("verdict") or "—",
                "证据": "、".join(row.get("evidence") or []),
            } for row in clean["candidates"]]), width="stretch", hide_index=True)
        st.caption("文件：%s" % (item.get("path") or "—"))



# ---------------------------------------------------------------------------
# V7.8.1 information architecture
#
# The page used to be one long vertical stack.  The stack made every feature
# look equally important and forced a reader to scroll through model settings
# before seeing the market picture.  The four tabs below restore one visible
# path: understand the market, inspect candidates, choose an action, then ask a
# model for a report.  Controls live next to the object they change; the model
# connection is settings, not the headline.
# ---------------------------------------------------------------------------

TAB_LABELS = ("市场概览", "候选清单", "行动与导出", "AI 证据报告")
WORKFLOW_HINT = (
    "使用顺序：① 市场概览看宽度 → ② 候选清单核对证据 → "
    "③ 行动与导出选择去向 → ④ AI 证据报告生成并审计。"
)


def _threshold_line(thresholds: Dict[str, Any]) -> str:
    """One-line summary of the active deterministic screen."""
    return "夏普 ≥ %s ｜ 收益 ≥ %s ｜ 回撤 ≤ %s ｜ 笔数 ≥ %s" % (
        _num(thresholds.get("min_sharpe")),
        _pct(thresholds.get("min_return")),
        _pct(thresholds.get("max_drawdown"), signed=False),
        int(float(thresholds.get("min_trades") or 0)),
    )


def _model_status_line(status: Dict[str, Any]) -> str:
    """Human-readable connection state without ever touching the API key."""
    if not status.get("configured"):
        return "模型：未配置（本地筛选、Prompt 与导出仍可用）"
    model = str(status.get("model") or "未记录模型")
    base_url = str(status.get("base_url") or "")
    host = ""
    if base_url:
        try:
            from urllib.parse import urlsplit

            host = urlsplit(base_url).netloc
        except Exception:  # noqa: BLE001 - display only
            host = ""
    return "模型：已配置 ｜ %s%s" % (model, (" ｜ " + host) if host else "")


def _render_data_quality(payload: Dict[str, Any], stats: Dict[str, Any]) -> None:
    """Keep failure samples and funnel counts out of the headline metrics."""
    with st.expander("数据质量、覆盖与失败样本", expanded=False):
        st.caption(
            "返回覆盖 = 返回行数 / 实际请求数；有效覆盖 = 有效样本 / 实际请求数。流动性池上限不是分母。"
            "失败单独保留；零成交或缺指标不计入有效宽度。"
        )
        quality = st.columns(5)
        quality[0].metric("返回覆盖", _pct(stats.get("coverage_ratio"), signed=False))
        quality[1].metric("有效覆盖", _pct(stats.get("valid_coverage_ratio"), signed=False))
        quality[2].metric("零成交", int(stats.get("zero_trade") or 0))
        quality[3].metric("指标缺失", int(stats.get("missing_metrics") or 0))
        quality[4].metric("失败样本", int(stats.get("errors") or 0))
        if stats.get("requested_source") == "estimated":
            st.caption("旧批次未保存实际请求数，覆盖率分母按返回与失败条数推算，无法确认有没有未记录的跳过。")
        if stats.get("coverage_anomaly"):
            st.warning("实际请求数小于返回与失败条数之和，批次计数不一致。请核对原海选。")
        funnel = stats.get("funnel") or {}
        if isinstance(funnel, dict) and funnel:
            st.dataframe(
                pd.DataFrame([
                    {"环节": str(key), "数量": value}
                    for key, value in funnel.items()
                ]),
                width="stretch",
                hide_index=True,
            )
        errors = payload.get("errors") if isinstance(payload.get("errors"), list) else []
        if errors:
            st.markdown("**失败样本（最多 20 条）**")
            st.dataframe(
                pd.DataFrame([
                    {"代码": str(item.get("symbol") or "—"), "原因": str(item.get("error") or "")[:180]}
                    for item in errors[:20] if isinstance(item, dict)
                ]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("本次海选没有记录失败样本。")


def _render_overview(
    payload: Dict[str, Any],
    snapshot: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> None:
    """Tab 1: the market picture before any stock-level action."""
    stats = snapshot.get("stats") or {}
    cols = st.columns(5)
    cols[0].metric(
        "有效样本", "%s / %s" % (stats.get("valid") or 0, stats.get("total") or 0),
        help="有成交且回测指标完整的标的数；分母是返回行数，不是请求数。",
    )
    cols[1].metric(
        "正收益占比", _pct(stats.get("positive_ratio"), signed=False),
        help="有效样本中区间收益大于 0 的比例；它描述这份海选的宽度，不是胜率。",
    )
    cols[2].metric(
        "收益中位数", _pct(stats.get("median_return")),
        help="有效样本的区间收益中位数；少数大赢家不会把它单独拉高。",
    )
    cols[3].metric(
        "夏普中位数", _num(stats.get("median_sharpe")),
        help="有效样本的夏普中位数；未做年化换算之外的处理。",
    )
    cols[4].metric(
        "严格候选", int(stats.get("candidate") or 0),
        help="同时通过当前夏普、收益、回撤和笔数门槛的标的数。",
    )
    st.caption(
        "实际请求 %s%s ｜ 流动性池上限 %s ｜ 返回覆盖 %s ｜ 有效覆盖 %s ｜ 失败 %s ｜ 稳健池 %s"
        % (
            stats.get("requested", "—"),
            "（估算）" if stats.get("requested_source") == "estimated" else "",
            stats.get("pool_limit") if stats.get("pool_limit") is not None else "—",
            _pct(stats.get("coverage_ratio"), signed=False),
            _pct(stats.get("valid_coverage_ratio"), signed=False),
            stats.get("errors") or 0,
            stats.get("robust") or 0,
        )
    )

    diagnosis = market_diagnosis.diagnose(snapshot)
    st.markdown("#### 市场宽度")
    st.markdown("**%s**" % diagnosis.get("headline", ""))
    left, right = st.columns(2)
    with left:
        st.markdown("**可核对事实**")
        for line in diagnosis.get("facts") or []:
            st.caption("- %s" % line)
    with right:
        st.markdown("**必须保留的边界**")
        for line in diagnosis.get("caveats") or []:
            st.caption("- %s" % line)

    st.markdown("#### 风险—收益分布")
    st.plotly_chart(
        _scatter(snapshot, thresholds),
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption("金圈为严格候选，蓝点为观察，灰点为落选；虚线是当前门槛。排序分只用于同一屏内排序，不是收益预测。")

    with st.expander("三档门槛的敏感度", expanded=False):
        sensitivity = market_diagnosis.sensitivity(payload)
        st.dataframe(
            pd.DataFrame([
                {
                    "预设": item.get("label"),
                    "最低夏普": item.get("min_sharpe"),
                    "最低收益%": round(float(item.get("min_return") or 0.0) * 100.0, 1),
                    "最大回撤%": round(float(item.get("max_drawdown") or 0.0) * 100.0, 1),
                    "最少笔数": item.get("min_trades"),
                    "候选": item.get("candidate"),
                    "观察": item.get("watch"),
                    "落选": item.get("reject"),
                    "正收益占比": round(float(item.get("positive_ratio") or 0.0) * 100.0, 1),
                }
                for item in sensitivity
            ]),
            width="stretch",
            hide_index=True,
        )
        st.caption("同一份海选在不同门槛下的敏感度；门槛一变，候选数量会明显移动，这不是策略收益变化。")

    _render_data_quality(payload, stats)


def _render_candidates(snapshot: Dict[str, Any], batch_key: str) -> tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Tab 2: one table and the controls that only affect that table."""
    st.markdown("#### 候选明细")
    st.caption(
        "排序分是同一份海选内的透明百分位排序：夏普 45%、收益 30%、低回撤 15%、样本量 10%。"
        "它只用于看表顺序，不是未来收益预测。"
    )
    col_count, col_watch = st.columns([1, 2])
    with col_count:
        st.selectbox("展示条数", options=[10, 20, 30, 50, 80], key="mdiag_top_n")
    with col_watch:
        st.checkbox("候选表同时包含「观察」区", key="mdiag_include_watch")

    top_rows = market_diagnosis.screen(
        snapshot,
        top_n=int(st.session_state["mdiag_top_n"]),
        include_watch=bool(st.session_state["mdiag_include_watch"]),
    )
    symbols = [str(row.get("symbol") or "") for row in top_rows]
    cache = stock_names.load_cache()
    names = {symbol: str(cache.get(symbol) or "") for symbol in symbols}

    missing = [symbol for symbol in symbols if not names.get(symbol)]
    if missing:
        if st.button("补全名称（联网一次，之后走本地缓存）", key="mdiag_fetch_names"):
            try:
                fetched = stock_names.resolve_names(missing, allow_network=True)
            except Exception as exc:  # noqa: BLE001 - naming must not blank the page
                st.warning("名称补全失败：%s" % type(exc).__name__)
                fetched = {}
            for symbol, name in (fetched or {}).items():
                names[str(symbol)] = str(name or "")
            if fetched:
                st.session_state["mdiag_flash"] = "已补全 %d 个名称。" % len(fetched)
                st.rerun()

    wfa = st.session_state.get("lab_wfa") or {}
    wfa_symbols = {str(wfa.get("symbol") or "")} if wfa.get("symbol") else set()
    frame = _candidate_frame(top_rows, names, wfa_symbols=wfa_symbols)
    if frame.empty:
        st.info("当前没有可展示的候选。若有有效样本，先勾选「观察」区或对比其他预设；没有有效样本时回「市场概览」看失败原因。")
        return top_rows, frame

    st.dataframe(frame, width="stretch", hide_index=True)
    cutoff = market_diagnosis.liquidity_cutoff(snapshot)
    if cutoff is None:
        st.info("这份海选未记录可确认的回测截止日，不能补历史流动性。请重跑海选；这里不会拿今日成交额代替。")
    else:
        st.caption(
            "候选日均成交额截至 %s；取本地 DuckDB 不复权日线，向前 150 个自然日内最近 20 根，"
            "只平均实际记录的正成交额（元），不按收盘价估算、不用 0 补缺。停牌或缺档时最后日线可能更早。"
            "使用读取时的本地库，不是海选当时冻结的数据；若数据库后来补档或修订，数值可能变化。它不是组池排名，不改排序，也不发送给模型。" % cutoff.isoformat()
        )
        available = sum(row.get("adv_amount") is not None for row in top_rows)
        attempted = sum(bool(row.get("liquidity_label")) for row in top_rows)
        if attempted:
            st.caption("当前表 %d 只：已读取 %d 只，成交额可用 %d 只；样本少于 20 日时仅作参考。"
                       % (len(top_rows), attempted, available))
        if st.button("读取当前表的流动性（仅本地）", key="mdiag_fetch_liquidity"):
            with st.spinner("读取本地日线并计算日均成交额…"):
                metrics = _fetch_liquidity(list(dict.fromkeys(symbol for symbol in symbols if symbol)), cutoff)
            cache = st.session_state.get("mdiag_liquidity") or {}
            prior = (cache.get("metrics") or {}) if cache.get("batch") == batch_key else {}
            st.session_state["mdiag_liquidity"] = {"batch": batch_key, "metrics": {**prior, **metrics}}
            available = sum(item.get("adv_amount") is not None for item in metrics.values())
            st.session_state["mdiag_flash"] = "读取 %d 只；成交额可用 %d 只，不可得 %d 只。" % (
                len(metrics), available, len(metrics) - available)
            st.rerun()
    st.download_button(
        "导出候选 CSV",
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="market_diagnosis_candidates.csv",
        mime="text/csv",
        key="mdiag_csv",
    )
    st.caption("选好候选后，到「行动与导出」批量加入自选，或带一只去 AI 诊股。")
    return top_rows, frame


def _render_actions(
    snapshot: Dict[str, Any],
    frame: pd.DataFrame,
    names: Dict[str, str],
    source: str,
    fingerprint: str,
    thresholds: Dict[str, Any],
    stats: Dict[str, Any],
) -> None:
    """Tab 3: every mutating or hand-off action in one place."""
    st.markdown("#### 把候选变成下一步动作")
    st.caption(
        "这里只有三件事：批量整理自选、把一只候选带进 AI 诊股、导出确定性诊断。"
        "这些操作不改策略状态，不上传持仓账本，也不产生买卖指令。"
    )
    if frame.empty:
        st.info("没有可操作的候选；仍可导出本地摘要。下一步回到「候选清单」查看观察项，或换一份海选。")
    else:
        symbols = [str(symbol) for symbol in frame["代码"].tolist()]
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("**批量加入自选**")
                st.caption("只写 config/watchlist.txt；已在自选中的代码不会重复写入。")
                picked = st.multiselect(
                    "选择要加入自选的代码",
                    options=symbols,
                    placeholder="选择代码（可多选）",
                    key="mdiag_watch_pick",
                )
                if st.button("加入自选（只写本地文件）", key="mdiag_watch_add"):
                    existing = {str(item) for item in (data.WATCHLIST or [])}
                    todo = [symbol for symbol in picked if symbol not in existing]
                    added = 0
                    for symbol in todo:
                        try:
                            if data.add_to_watchlist(symbol):
                                added += 1
                        except Exception:  # noqa: BLE001 - continue with the rest
                            continue
                    st.session_state["mdiag_flash"] = "已加入自选 %d 只；已在自选中的代码不会重复写入。" % added
                    st.rerun()
        with right:
            with st.container(border=True):
                st.markdown("**带入 AI 诊股（单只）**")
                st.caption("只带这只候选在海选中的证据，不带持仓账本，也不等于买入建议。")
                pick = st.selectbox("选择一只候选", options=symbols, key="mdiag_ai_pick")
                row = next(
                    (item for item in (snapshot.get("rows") or []) if str(item.get("symbol")) == str(pick)),
                    {},
                )
                st.caption(
                    "状态 %s ｜ 排序分 %s ｜ 收益 %s ｜ 夏普 %s ｜ 回撤 %s ｜ 笔数 %s"
                    % (
                        market_diagnosis.STATUS_LABELS.get(str(row.get("status") or ""), "—"),
                        _num(row.get("screen_score"), 1),
                        _pct(row.get("total_return")),
                        _num(row.get("sharpe")),
                        _pct(row.get("max_drawdown"), signed=False),
                        int(row.get("trades") or 0),
                    )
                )
                if st.button("带入 AI 诊股（只带候选证据，不带持仓）", key="mdiag_open_ai"):
                    st.session_state["ai_target_symbol"] = str(pick)
                    st.session_state["ai_market_context"] = {
                        "symbol": str(pick),
                        "fingerprint": fingerprint,
                        "source": source,
                        "run_id": snapshot.get("run_id") or "",
                        "batch_source": source,
                        "reasons": row.get("reasons") or [],
                        "strategy": snapshot.get("caption") or snapshot.get("strategy"),
                        "generated_at": snapshot.get("generated_at"),
                        "thresholds": thresholds,
                        "status": row.get("status"),
                        "screen_score": row.get("screen_score"),
                        "total_return": row.get("total_return"),
                        "sharpe": row.get("sharpe"),
                        "max_drawdown": row.get("max_drawdown"),
                        "trades": row.get("trades"),
                        "flags": row.get("flags") or [],
                        "positive_ratio": stats.get("positive_ratio"),
                        "candidate_count": stats.get("candidate"),
                        "valid": stats.get("valid"),
                    }
                    st.session_state["pending_nav"] = "AI 诊股"
                    st.rerun()

        st.markdown("**下一步：样本外验证（WFA）**")
        st.caption(
            "把候选代码带进策略实验室的 WFA 面板；只带代码、批次 ID 和来源，"
            "不自动运行、不改门槛，也不代表这只标的已经通过样本外检验。"
        )
        validate_pick = st.selectbox("选择要验证的候选", options=symbols, key="mdiag_validate_pick")
        if st.button("去策略实验室 · WFA", key="mdiag_open_wfa"):
            st.session_state["lab_handoff"] = {
                "kind": "wfa",
                "symbol": str(validate_pick),
                "run_id": snapshot.get("run_id") or "",
                "source": source,
                "fingerprint": fingerprint,
                "strategy": snapshot.get("caption") or snapshot.get("strategy"),
                "generated_at": snapshot.get("generated_at"),
                "reasons": next(
                    (item.get("reasons") or [] for item in (snapshot.get("rows") or [])
                     if str(item.get("symbol")) == str(validate_pick)),
                    [],
                ),
            }
            st.session_state["lab_pending_view"] = "WFA 穿越验证"
            st.session_state["pending_nav"] = "策略实验室"
            st.rerun()

    st.markdown("#### 确定性导出")
    st.caption("这份 Markdown 由本地规则生成，不需要 Key，也不调用模型；适合留档或交给同事复核。")
    md = market_diagnosis.diagnosis_markdown(
        snapshot, names=names, meta={"source": source, "fingerprint": fingerprint}
    )
    st.download_button(
        "导出确定性诊断 Markdown（不需要 Key）",
        data=md.encode("utf-8"),
        file_name="market_diagnosis_deterministic.md",
        mime="text/markdown",
        key="mdiag_md_download",
    )


def _render_ai(
    snapshot: Dict[str, Any],
    source: str,
    fingerprint: str,
    thresholds: Dict[str, Any],
    stats: Dict[str, Any],
    names: Dict[str, str],
) -> None:
    """Tab 4: settings, prompt, one explicit call, report and history."""
    st.markdown("#### AI 证据报告")
    st.caption(
        "顺序是：组装压缩证据包 → 检查隐私、体积和预算 → 你点一次生成 → 本地校验并审计。"
        "没有 Key 也能完成前三步中的本地筛选和 Prompt 导出；只有点击生成按钮才会发出一次请求，不会自动调用模型。"
    )

    status_hint = local_secrets.llm_status()
    model_line = _model_status_line(status_hint)
    st.caption(model_line + "。模型配置属于设置项：未配置时展开方便填写，配置后默认折叠。")
    with st.expander("模型连接与调用设置", expanded=not status_hint.get("configured")):
        cfg, status = _render_config()

    for key, value in (("mdiag_prompt_candidates", 30), ("mdiag_prompt_losers", 10)):
        if key not in st.session_state:
            st.session_state[key] = value

    with st.container(border=True):
        st.markdown("**1 · 组装证据包**")
        st.caption(
            "证据包包含策略与模拟成本设置、市场宽度、候选代码及回测指标。不包含本地补读流动性、持仓账本、持仓成本价或账户信息。"
            "候选和落选条数可调，越大越完整，也越贵。"
        )
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.number_input("Prompt 最多候选数", min_value=5, max_value=50, step=5, key="mdiag_prompt_candidates")
        with col_p2:
            st.number_input("Prompt 最多落选样本", min_value=0, max_value=30, step=5, key="mdiag_prompt_losers")
        prompt = market_diagnosis.build_llm_prompt(
            snapshot,
            max_candidates=int(st.session_state.get("mdiag_prompt_candidates") or 30),
            max_losers=int(st.session_state["mdiag_prompt_losers"]),
        )
        preflight = market_diagnosis.preflight_prompt(
            prompt, snapshot=snapshot, secret=str(cfg.get("api_key") or "")
        )
        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("Prompt 字符", "{:,}".format(int(preflight["counts"]["chars"])))
        col_s2.metric("估算 tokens", "{:,}".format(int(preflight["counts"]["estimated_tokens"])))
        col_s3.metric("提到的代码", int(preflight["counts"]["codes"]))
        st.download_button(
            "导出 Prompt Markdown",
            data=prompt.encode("utf-8"),
            file_name="market_diagnosis_prompt.md",
            mime="text/markdown",
            key="mdiag_prompt_download",
        )
        with st.expander("预览 Prompt（模型实际读到的内容）", expanded=False):
            st.code(prompt, language="markdown")

    cost = llm_gateway.estimate_cost(
        len(prompt),
        max_output_tokens=int(cfg.get("max_tokens") or 3000),
        price_input_per_m=float(cfg.get("price_input_per_m") or 0.0),
        price_output_per_m=float(cfg.get("price_output_per_m") or 0.0),
    )
    budget = llm_gateway.budget_check(cost["total_cost"], float(cfg.get("budget_cny") or 0.0))

    with st.container(border=True):
        st.markdown("**2 · 发送前检查**")
        st.caption("体积、代码引用和敏感词在本地检查；成本按你填写的单价估算，不内置厂商报价。")
        if preflight.get("errors"):
            for error in preflight["errors"]:
                st.error(error)
        if preflight.get("warnings"):
            with st.expander("预检警告（不阻断发送，但值得先看）", expanded=False):
                for warning in preflight["warnings"]:
                    st.caption("- %s" % warning)
        col_c1, col_c2, col_c3 = st.columns(3)
        col_c1.metric("最坏输入 tokens", "{:,}".format(int(cost["prompt_tokens"])))
        if cost.get("priced"):
            col_c2.metric("最坏总成本", "%.4f" % float(cost["total_cost"]), help="按最坏输出 tokens 估算；实际用量以返回 usage 为准。")
        else:
            col_c2.metric("最坏总成本", "—", help="填写输入/输出单价后才能估算；未填时不阻止调用。")
        col_c3.metric("预算状态", "不限" if not budget.get("budget") else ("通过" if budget.get("allowed") else "超预算"))
        st.caption(
            "预检 %s ｜ 预算 %s。%s"
            % ("通过" if preflight.get("ok") else "未通过", "允许" if budget.get("allowed") else "拦截", budget.get("note", ""))
        )

    error = st.session_state.pop("mdiag_error", None)
    if isinstance(error, dict):
        st.error("%s：%s" % (error.get("title") or "调用失败", error.get("message") or ""))
        if error.get("hint"):
            st.info(error["hint"])
        if error.get("retryable"):
            st.caption("这类错误可以稍后只重试一次；页面不会自动循环重试。")

    signature = market_diagnosis.report_signature(fingerprint, prompt, cfg)
    can_generate = bool(stats.get("valid") and status.get("configured") and preflight.get("ok") and budget.get("allowed"))
    with st.container(border=True):
        st.markdown("**3 · 生成并审计**")
        if not stats.get("valid"):
            st.info("没有有效海选样本，暂不发送模型。先排查本地数据质量或重跑海选。")
        elif not status.get("configured"):
            st.info("未配置 Key：本地筛选、候选导出和 Prompt 导出仍可用，生成按钮保持禁用。")
        elif not preflight.get("ok"):
            st.warning("发送前检查未通过：先处理上面的错误，生成按钮暂时禁用。")
        elif not budget.get("allowed"):
            st.warning("本次估算成本超过你设置的预算；调整 Prompt 条数、单价或预算后再生成。")
        st.caption("同一次调用的签名：%s。签名用于核对快照、Prompt 和模型调用参数。" % signature)
        st.caption("点击后只发起一次请求；失败会按网络/鉴权/限流/格式分类提示，不自动重试。")
        if st.button("生成 AI 证据报告", key="mdiag_generate", type="primary", disabled=not can_generate):
            with st.spinner("调用模型一次，等待结构化 JSON…"):
                try:
                    raw, meta = llm_gateway.chat_json(
                        prompt, config=cfg, max_tokens=int(cfg.get("max_tokens") or 3000)
                    )
                except Exception as exc:  # noqa: BLE001 - classify and show once
                    st.session_state["mdiag_error"] = llm_gateway.classify_error(exc)
                    st.rerun()
                checked = market_diagnosis.validate_llm_report(raw, snapshot)
                actual = llm_gateway.usage_cost(
                    (meta or {}).get("usage"),
                    price_input_per_m=float(cfg.get("price_input_per_m") or 0.0),
                    price_output_per_m=float(cfg.get("price_output_per_m") or 0.0),
                )
                st.session_state["mdiag_report"] = {
                    "checked": checked,
                    "raw": raw,
                    "meta": {
                        "source": source,
                        "model": (meta or {}).get("model") or cfg.get("model"),
                        "request_options": {key: cfg.get(key) for key in ("provider", "model", "temperature", "max_tokens")},
                        "prompt_limits": {"candidates": int(st.session_state["mdiag_prompt_candidates"]),
                                          "losers": int(st.session_state["mdiag_prompt_losers"])},
                        "endpoint_host": (meta or {}).get("endpoint_host"),
                        "elapsed_ms": (meta or {}).get("elapsed_ms"),
                        "usage": (meta or {}).get("usage"),
                        "estimated_cost": cost,
                        "actual_cost": actual,
                        "budget": budget,
                        "thresholds": thresholds,
                        "strategy": snapshot.get("caption") or snapshot.get("strategy"),
                    },
                    "prompt": prompt,
                    "signature": signature,
                    "fingerprint": fingerprint,
                    "snapshot": market_diagnosis.report_snapshot(snapshot),
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
                st.session_state.pop("mdiag_saved", None)
                st.rerun()

    entry = st.session_state.get("mdiag_report")
    if isinstance(entry, dict):
        st.markdown("#### 报告与证据审计")
        _render_report(entry, names, fingerprint, signature)
    else:
        st.info("还没有生成报告。报告只保存在本页会话与本地 reports/market_diagnosis/，不上传。")

    _render_history(fingerprint, signature, names)


def render() -> None:
    """Render the V7.8.1 page with one visible path and four stable zones."""
    st.header("🔎 全市场诊断 · 候选筛选与证据")
    st.caption(WORKFLOW_HINT)
    st.caption(PAGE_CAPTION)
    flash = st.session_state.pop("mdiag_flash", None)
    if flash:
        st.success(str(flash))
    config_flash = st.session_state.pop("mdiag_config_flash", None)
    if config_flash:
        st.success(str(config_flash))

    payload, source = _load_payload()
    if not payload:
        overview, candidates, actions, ai = st.tabs(list(TAB_LABELS))
        with overview:
            st.info("没有可用的会话或磁盘海选。先去策略实验室运行「全市场海选」，再回来诊断。")
            _go_to_sweep("mdiag_goto_lab")
        with candidates:
            st.info("先在「市场概览」完成海选，再看候选。")
        with actions:
            st.info("选定海选后，即使没有严格候选，也可导出本地摘要。")
        with ai:
            st.info("没有当前快照，不能生成报告；可以查看本地历史。")
            _render_history("", "", {})
        return

    _init_threshold_state()
    presets = market_diagnosis.preset_options()
    preset_ids = [item["key"] for item in presets]
    preset_map = {item["key"]: item for item in presets}
    if st.session_state.get("mdiag_preset") not in preset_map:
        st.session_state["mdiag_preset"] = "balanced"

    with st.container(border=True):
        st.markdown("**筛选口径**")
        st.caption("先用预设定一个起点；需要微调时再展开，不把一排数字堆在页面上。")
        st.radio(
            "筛选预设",
            options=preset_ids,
            format_func=lambda key: "%s · %s" % (preset_map[key]["label"], preset_map[key]["note"]),
            horizontal=True,
            key="mdiag_preset",
            on_change=_apply_threshold_preset,
        )
        with st.expander("手动微调门槛", expanded=False):
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.number_input("最低夏普", min_value=-2.0, max_value=5.0, step=0.1, key="mdiag_min_sharpe")
            with col_b:
                st.number_input("最低收益 %", min_value=-100.0, max_value=500.0, step=1.0, key="mdiag_min_return")
            with col_c:
                st.number_input("最大回撤 %", min_value=1.0, max_value=100.0, step=1.0, key="mdiag_max_dd")
            with col_d:
                st.number_input("最少笔数", min_value=0, max_value=500, step=1, key="mdiag_min_trades")

    thresholds = {
        "min_sharpe": float(st.session_state["mdiag_min_sharpe"]),
        "min_return": float(st.session_state["mdiag_min_return"]) / 100.0,
        "max_drawdown": float(st.session_state["mdiag_max_dd"]) / 100.0,
        "min_trades": float(st.session_state["mdiag_min_trades"]),
    }
    st.caption("当前门槛：" + _threshold_line(thresholds))
    snapshot = market_diagnosis.build_snapshot(payload, thresholds=thresholds)
    stats = snapshot.get("stats") or {}

    batch_key = market_diagnosis.fingerprint(snapshot, include_screen=False)
    cache = st.session_state.get("mdiag_liquidity")
    if isinstance(cache, dict) and cache.get("batch") == batch_key:
        market_diagnosis.attach_liquidity(snapshot, cache.get("metrics"))
    fingerprint = market_diagnosis.fingerprint(snapshot)
    st.caption(
        "批次来源：%s ｜ 回测行情：%s ｜ 策略：%s ｜ 生成时间：%s"
        % (
            source,
            "本地 DuckDB 日线（不复权）" if snapshot.get("data_source") == "duckdb_daily"
            else (snapshot.get("data_source") or "旧批次未记录"),
            snapshot.get("caption") or snapshot.get("strategy") or "—",
            snapshot.get("generated_at") or "未记录",
        )
    )
    window_meta = snapshot.get("window") or {}
    cutoff = market_diagnosis.liquidity_cutoff(snapshot)
    st.caption("请求窗口：%s 至 %s ｜ 决策日：%s ｜ 有效截止：%s" % (
        window_meta.get("start") or "未记录", window_meta.get("end") or "未记录",
        window_meta.get("as_of") or "未记录", cutoff.isoformat() if cutoff else "未记录",
    ))
    provenance = payload.get("data_provenance") or {}
    coverage = payload.get("coverage") or provenance.get("coverage") or {}
    health = payload.get("data_health") or {}
    if provenance:
        database = provenance.get("database") or {}
        db_name = str(database.get("path") or "").replace("\\", "/").split("/")[-1]
        size_mb = float(database.get("size_bytes") or 0) / (1024.0 * 1024.0)
        size_label = ("%.0f MB" % size_mb) if size_mb < 1024.0 else ("%.2f GB" % (size_mb / 1024.0))
        db_label = ("%s（%s，%s）" % (db_name, size_label, database.get("mtime") or "—")
                    if db_name else "未记录")
        st.caption(
            "数据口径：来源 %s ｜ 复权 %s ｜ 数据库 %s ｜ 组池截止 %s ｜ 组池最新日 %s ｜ "
            "请求/返回/有效 %s/%s/%s ｜ 有效覆盖 %s。"
            % (
                {"duckdb_daily": "本地 DuckDB 日线（不复权）"}.get(str(provenance.get("source") or ""), provenance.get("source") or "未记录"),
                {"none": "不复权"}.get(str(provenance.get("adjust") or ""), provenance.get("adjust") or "未记录"),
                db_label,
                provenance.get("pool_as_of") or "未记录",
                provenance.get("pool_last_day") or "未记录",
                coverage.get("requested", payload.get("requested", "—")),
                coverage.get("returned", len(payload.get("rows") or [])),
                coverage.get("valid", "—"),
                _pct(coverage.get("valid_coverage_ratio"), 2, signed=False),
            )
        )
    else:
        st.caption("这份批次未记录数据版本与组池快照（旧版本生成）；不能据此宣称可精确复现。")
    with st.expander("批次与快照参数", expanded=False):
        st.caption("批次 ID：%s ｜ 快照指纹：%s" % (snapshot.get("run_id") or "旧批次未记录", fingerprint))
        st.json({
            "策略参数": snapshot.get("spec") or "未记录",
            "回测成本": snapshot.get("costs") or "未记录",
            "数据口径": snapshot.get("data_provenance") or "未记录",
            "覆盖率": snapshot.get("coverage") or "未记录",
            "数据体检": snapshot.get("data_health") or "未记录",
        })
    fresh = market_diagnosis.data_freshness(payload)
    if not fresh.get("available"):
        st.caption("旧批次没有可解析的生成时间；不据此判断回测行情时点。")
    elif fresh.get("stale"):
        st.warning("生成时间提示：%s" % fresh["note"])
    else:
        st.caption("距生成 %s；不代表回测覆盖到今天。" % fresh["age_text"])
    if not stats.get("valid"):
        st.warning("这批没有有效回测样本。先看「市场概览」的失败原因，再回海选检查数据或调整窗口。")
        _go_to_sweep("mdiag_retry_unusable")
    elif not stats.get("candidate"):
        st.info("当前门槛下无严格候选。可在「候选清单」查看观察项，或在「行动与导出」保留本地摘要。")

    top_rows: List[Dict[str, Any]] = []
    names: Dict[str, str] = {}
    frame = pd.DataFrame()
    tab_overview, tab_candidates, tab_actions, tab_ai = st.tabs(list(TAB_LABELS))
    with tab_overview:
        _render_overview(payload, snapshot, thresholds)
    with tab_candidates:
        top_rows, frame = _render_candidates(snapshot, batch_key)
        symbols = [str(row.get("symbol") or "") for row in top_rows]
        cache = stock_names.load_cache()
        names = {symbol: str(cache.get(symbol) or "") for symbol in symbols}
    with tab_actions:
        _render_actions(snapshot, frame, names, source, fingerprint, thresholds, stats)
    with tab_ai:
        _render_ai(snapshot, source, fingerprint, thresholds, stats, names)

    st.divider()
    with st.expander("口径、边界与常见问题", expanded=False):
        st.markdown(
            "**候选是什么**：候选只表示它通过了当前这份海选快照的硬门槛与本地排序，"
            "不表示未来收益，也不是买入信号。门槛变化会直接改变候选数量。\n\n"
            "**排序分是什么**：同一次海选内的透明百分位排序，权重固定为夏普 45%、收益 30%、"
            "低回撤 15%、样本量 10%；没有拟合，也没有预测能力。\n\n"
            "**数据边界**：单窗口、同池候选，没有样本外/PBO 验证；数据来自已保存或本次会话的海选，"
            "不是实时行情。失败样本单独保留，不用 0 填充。\n\n"
            "**模型边界**：模型只读压缩后的候选证据包，不读持仓账本；输出会经过代码/证据编号校验，"
            "仍可能出错，必须人工复核。调用只在点击按钮时发生一次，不自动重试。"
        )
    st.caption("本页不构成投资建议，不产生买卖指令，也不接入券商、不自动下单。")
