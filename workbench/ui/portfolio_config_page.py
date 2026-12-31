"""Streamlit page for the shared-sample portfolio research workflow."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import re
from typing import Any

import pandas as pd
import streamlit as st

from workbench.core import hrp, stress
from workbench.core import portfolio_research_data as research


_ALLOCATION = "port_lab_allocation_v2"
_STRESS = "port_stress_analysis_v2"
_LATEST_DATE = "port_lab_default_latest_date"
_METHOD_NAMES = {"hrp": "HRP", "inverse_vol": "波动倒数", "equal": "等权"}
_BENCHMARK_NAMES = {
    "000300": "沪深300指数", "000905": "中证500指数", "000852": "中证1000指数",
    "510300": "沪深300ETF", "510500": "中证500ETF", "159915": "创业板ETF", "588000": "科创50ETF",
}


@dataclass(frozen=True)
class _AllocationRun:
    inputs: tuple[tuple[str, ...], str, str, float, str]
    sample: research.ResearchSample
    result: dict[str, Any]


@dataclass(frozen=True)
class _StressRun:
    inputs: tuple[str, str, float]
    result: dict[str, Any]
    ran_at: str


def render(
    *, latest_date: date | Callable[[], date], save_evidence: Callable[..., None],
    watchlist: Sequence[str] | None = None, get_bars: research.GetBars | None = None,
) -> None:
    """Render the research page without performing any trading actions."""
    if watchlist is None:
        from workbench.core import data
        watchlist = data.WATCHLIST or []

    st.subheader("组合配置 · HRP 权重与压力测试")
    st.caption("先用 HRP 比较不同权重，再用同一份历史样本测试损失情景。仅供研究，不下单、不接券商。")
    tab_hrp, tab_stress = st.tabs(["HRP 权重", "压力测试"])
    with tab_hrp:
        allocation = _optimizer_panel(watchlist, latest_date, save_evidence, get_bars)
    with tab_stress:
        _stress_panel(allocation, save_evidence)


def _clear_allocation() -> None:
    st.session_state.pop(_ALLOCATION, None)
    st.session_state.pop(_STRESS, None)


def _show_sample(sample: research.ResearchSample, *, details: bool = True) -> None:
    start, end = sample.requested_period
    actual = " → ".join(sample.actual_period or ()) or "无"
    symbols = "、".join(sample.symbols) or "无"
    st.caption(f"请求区间：{start} → {end}；实际收益区间：{actual}，共 {len(sample.returns)} 条共同日收益。"
               f" 样本编号：{sample.sample_id}。")
    st.caption(f"行情来源：{sample.source}；纳入标的：{symbols}。")
    if sample.benchmark_symbol:
        bench = research.benchmark_stats(sample)
        if bench.get("available"):
            st.caption(
                f"指数/ETF 基准：{sample.benchmark_label}（{sample.benchmark_symbol}）｜"
                f"同区间累计 {float(bench['cumulative']):.2%}｜对齐 {bench['observations']} 个收益日。"
            )
        else:
            st.caption(
                f"指数/ETF 基准：{sample.benchmark_symbol} 未纳入对比（{sample.benchmark_error}）。"
            )
    if details and sample.excluded:
        omitted = "；".join(f"{symbol}：{reason}" for symbol, reason in sample.excluded.items())
        st.warning("未纳入：" + omitted + "。")
    if details:
        st.caption(f"按所有纳入标的的行情日期并集计算相邻日收益，不补价；共同样本剔除 {sample.unaligned_dates} 条不完整收益。")


def _optimizer_panel(
    watchlist: Sequence[str], latest_date: date | Callable[[], date],
    save_evidence: Callable[..., None], get_bars: research.GetBars | None,
) -> _AllocationRun | None:
    picks = [str(item).strip() for item in watchlist if str(item).strip()]
    default_symbols = ", ".join(picks[:3]) or "600519, 600036, 510050"
    raw = st.text_input(
        "标的代码（逗号分隔，2–8 只）", default_symbols, key="port_lab_input",
        help="默认取自选前三只；缺失行情会单独列出，不会改写输入。标的顺序决定压力测试的代理基准；指数/ETF 基准只用于同区间对比。",
    )
    symbols = tuple(dict.fromkeys(item for item in re.split(r"[,，\s]+", raw) if item))
    if len(symbols) < 2:
        _clear_allocation()
        st.info("至少输入 2 只标的。")
        return None
    if len(symbols) > 8:
        _clear_allocation()
        st.warning("最多输入 8 只不同标的，请删去多余代码后再计算。")
        return None

    if _LATEST_DATE not in st.session_state:
        st.session_state[_LATEST_DATE] = latest_date() if callable(latest_date) else latest_date
    latest = st.session_state[_LATEST_DATE]
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("开始日期", value=latest - timedelta(days=365 * 3), key="port_lab_start")
    end = c2.date_input("结束日期", value=latest, key="port_lab_end")
    max_weight = c3.slider(
        "单标的上限", 0.20, 1.00, 0.40, 0.05, key="port_lab_cap",
        help="仅对 HRP 生效。若上限乘以可用标的数小于 100%，按等权比例上调这个上限。",
    )
    benchmark_raw = st.text_input(
        "指数/ETF 基准代码（可选）", "", key="port_lab_benchmark",
        placeholder="000300 / 510300 / 510500",
        help="只读取同一区间的本地日线做对比，不改变 HRP 权重或压力模型；留空则不比较。",
    )
    benchmark_symbol = benchmark_raw.strip()
    benchmark_label = _BENCHMARK_NAMES.get(benchmark_symbol, benchmark_symbol)
    inputs = (symbols, start.isoformat(), end.isoformat(), float(max_weight), benchmark_symbol)
    allocation = st.session_state.get(_ALLOCATION)
    if allocation is not None and allocation.inputs != inputs:
        _clear_allocation()
        allocation = None
        st.warning("HRP 参数已变更，旧权重与压力结果已失效，请重新计算。")
    if start >= end:
        _clear_allocation()
        st.error("开始日期须早于结束日期。")
        return None

    if st.button("计算 HRP 权重", type="primary", key="port_lab_run"):
        _clear_allocation()
        with st.spinner("读取本地日线并计算 HRP 权重…"):
            sample = research.load_sample(
                symbols, start, end, get_bars=get_bars,
                benchmark=benchmark_symbol or None, benchmark_label=benchmark_label,
            )
            try:
                result = research.compare(sample, max_weight=max_weight)
            except ValueError as exc:
                _show_sample(sample)
                st.error(f"无法优化：{exc}")
                return None
        allocation = _AllocationRun(inputs, sample, result)
        st.session_state[_ALLOCATION] = allocation

    if allocation is None:
        st.caption("填好参数后点击“计算 HRP 权重”，再到“压力测试”复用这次样本。")
        return None

    _render_allocation(allocation, save_evidence)
    return allocation


def _render_allocation(run: _AllocationRun, save_evidence: Callable[..., None]) -> None:
    sample, result = run.sample, run.result
    _show_sample(sample)
    requested_cap = float(result["max_weight"])
    applied_cap = research.effective_cap(requested_cap, len(sample.symbols))
    if applied_cap != requested_cap:
        st.warning(f"{len(sample.symbols)} 只可用标的 × {requested_cap:.2%} 不足 100%；"
                   f"HRP 实际采用 {applied_cap:.2%} 上限，等权和波动倒数不受该上限约束。")
    else:
        st.caption(f"HRP 单标的上限：{applied_cap:.2%}；等权和波动倒数不受该上限约束。")

    actual_end = sample.actual_period[1]
    st.markdown("**权重对比**")
    weights = hrp.weights_frame(result)
    st.dataframe(weights.style.format("{:.2%}"), width="stretch")
    st.bar_chart(weights)
    st.download_button(
        "⬇️ 下载权重 CSV", weights.to_csv().encode("utf-8-sig"),
        file_name=f"hrp_weights_{actual_end}.csv", mime="text/csv", key="port_lab_download_weights",
    )
    st.markdown("**组合指标**")
    metrics = hrp.metrics_frame(result)
    for col in ("年化波动", "年化收益", "最大回撤"):
        metrics[col] = [f"{float(value):.2%}" for value in metrics[col]]
    for col in ("夏普", "有效下注数"):
        metrics[col] = [f"{float(value):.2f}" for value in metrics[col]]
    st.dataframe(metrics, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ 下载组合指标 CSV", metrics.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"hrp_metrics_{actual_end}.csv", mime="text/csv", key="port_lab_download_metrics",
    )
    st.caption("HRP 用相关性距离做单链接聚类，再按簇方差分配；协方差向对角收缩 10%。"
               "有效下注数 = 1 / Σ wᵢwⱼρᵢⱼ；1 代表只有一笔风险。")

    benchmark = research.benchmark_stats(sample)
    st.markdown("**与指数/ETF 基准对比**")
    if benchmark.get("available"):
        bench_cum = float(benchmark["cumulative"])
        compare_rows = []
        for item in result["methods"]:
            cumulative, observations = research.portfolio_cumulative(sample, item["weights"])
            compare_rows.append({
                "方法": _METHOD_NAMES.get(item["method"], item["method"]),
                "同区间累计收益": cumulative,
                "相对基准": cumulative - bench_cum,
                "样本日": observations,
            })
        compare_rows.append({
            "方法": "基准 %s" % sample.benchmark_label,
            "同区间累计收益": bench_cum,
            "相对基准": 0.0,
            "样本日": int(benchmark["observations"]),
        })
        compare = pd.DataFrame(compare_rows)
        for column in ("同区间累计收益", "相对基准"):
            compare[column] = [f"{float(value):+.2%}" for value in compare[column]]
        st.dataframe(compare, hide_index=True, width="stretch")
        st.caption(
            "组合与基准使用同一组共同收益日；累计收益只做同区间比较，不年化，也不改变压力测试的代理基准。基准来源：%s。"
            % (benchmark.get("source") or sample.source)
        )
    else:
        st.info(
            "未纳入指数/ETF 基准：%s。可填 000300、510300 等有本地日线的代码后重算；压力测试仍使用首个纳入标的作为代理基准。"
            % (benchmark.get("reason") or "未提供")
        )
    model = next(item for item in result["methods"] if item["method"] == "hrp")
    save_evidence(
        "hrp", {**sample.provenance(), "weights": model["weights"],
                "benchmark_cumulative": benchmark.get("cumulative"),
                "benchmark_available": bool(benchmark.get("available")),
                "effective_bets": model["effective_bets"], "volatility": model["vol"],
                "annual_return": model["annual_return"], "max_drawdown": model["max_drawdown"],
                "sharpe": model["sharpe"], "n_assets": result["n_assets"],
                "max_weight": requested_cap, "effective_max_weight": applied_cap,
                "lowest_vol": result["lowest_vol"], "best_sharpe": result["best_sharpe"]},
        as_of=actual_end, note="组合 HRP 权重与指标", key="port_lab_save_evidence",
    )


def _stress_panel(allocation: _AllocationRun | None, save_evidence: Callable[..., None]) -> None:
    if allocation is None:
        st.info("先在“HRP 权重”里计算当前参数的权重，再运行压力测试。")
        return
    sample = allocation.sample
    _show_sample(sample, details=False)
    st.caption(f"代理基准：{sample.proxy_symbol}（首个纳入标的，不是市场指数）；"
               "冲击幅度和 β 都以该标的为参照。")
    method = st.selectbox("使用哪套权重", list(_METHOD_NAMES), format_func=_METHOD_NAMES.__getitem__,
                          key="port_stress_method")
    value = st.number_input("组合市值（元）", 10000.0, 1e10, 1000000.0, 10000.0, key="port_stress_value")
    inputs = (sample.sample_id, method, float(value))
    analysis = st.session_state.get(_STRESS)
    if analysis is not None and analysis.inputs != inputs:
        st.session_state.pop(_STRESS, None)
        analysis = None
        st.warning("权重方法、市值或 HRP 样本已变更，旧压力结果已失效，请重新运行。")
    if st.button("运行压力测试", type="primary", key="port_stress_run"):
        st.session_state.pop(_STRESS, None)
        weights = next(item["weights"] for item in allocation.result["methods"] if item["method"] == method)
        try:
            result = research.run_stress(sample, weights, portfolio_value=float(value))
        except ValueError as exc:
            st.error(f"无法运行压力测试：{exc}")
            return
        analysis = _StressRun(inputs, result, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        st.session_state[_STRESS] = analysis
    if analysis is None:
        st.caption("点击“运行压力测试”生成情景表。")
        return

    _render_stress(sample, analysis, save_evidence)


def _render_stress(
    sample: research.ResearchSample, analysis: _StressRun, save_evidence: Callable[..., None],
) -> None:
    _, method, value = analysis.inputs
    result = analysis.result
    method_label = _METHOD_NAMES[method]
    st.caption(f"本结果：{method_label} 权重 · 组合市值 {value:,.0f} 元 · 运行于 {analysis.ran_at}。")
    missing_adv = result["missing_adv"]
    if result["liquidity"] is None:
        st.warning("未生成流动性情景：下列持仓无法估算 20 日 ADV：" + "、".join(missing_adv) + "。")
    elif missing_adv:
        st.warning("流动性情景仅统计有 ADV 的持仓；下列持仓未计入，不代表其流动性成本为零："
                   + "、".join(missing_adv) + "。")
    if sample.adv_period and result["liquidity"] is not None:
        st.caption("ADV 区间：" + " → ".join(sample.adv_period)
                   + "；取共同样本最后 20 条的日期，以成交额优先，缺失时用收盘价 × 成交量估算。")

    frame = stress.to_frame(result)
    frame["损失(占组合)"] = [f"{float(value):.2%}" for value in frame["损失(占组合)"]]
    frame["损失金额"] = [f"{float(value):.0f} 元" for value in frame["损失金额"]]
    st.dataframe(frame, width="stretch", hide_index=True)
    actual_end = sample.actual_period[1]
    st.download_button(
        "⬇️ 下载压力情景 CSV", frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"stress_scenarios_{actual_end}.csv", mime="text/csv", key="port_stress_download",
    )
    rows = result["rows"]
    st.bar_chart(pd.DataFrame({"情景": [row["scenario"] for row in rows],
                               "损失%": [row["loss_pct"] * 100 for row in rows]}).set_index("情景"))
    worst = result["worst"]
    if worst and worst["loss_pct"] < 0:
        st.error(f"最差情景：{worst['scenario']}，亏 {abs(worst['loss_amount']):,.0f} 元（{abs(worst['loss_pct']):.2%}）。")
    elif worst:
        st.info(f"最差情景：{worst['scenario']}；未出现负收益。")
    st.caption("相关性情景将两两相关性设为 0.80，估计 99% 日 VaR；"
               "流动性按 20% ADV 强制变现并计平方根冲击；历史回放取组合收益最低的 5 个样本日。")
    var, liq, hist = (result.get(key) or {} for key in ("var", "liquidity", "historical"))
    save_evidence(
        "stress", {**sample.provenance(), "weight_method": method, "weights": result["weights"],
                   "portfolio_value": value, "worst": worst, "var99_pct": var.get("loss_pct"),
                   "normal_var_pct": var.get("normal_var_pct"), "liquidity_cost": liq.get("total_cost"),
                   "liquidity_worst_days": liq.get("worst_days"), "liquidity_missing_positions": missing_adv,
                   "historical_worst": hist.get("worst_day"), "scenario_count": len(rows), "ran_at": analysis.ran_at},
        as_of=actual_end, note=f"组合压力测试（{method_label} 权重，代理基准 {sample.proxy_symbol}）",
        key="port_stress_save_evidence",
    )
