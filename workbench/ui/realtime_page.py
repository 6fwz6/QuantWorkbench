# -*- coding: utf-8 -*-
"""V8.2.0: read-only realtime board.

The page is a display layer over three public snapshot endpoints.  It never
talks to a broker, never writes a ledger, never creates an order and never
calls an LLM.  The only network calls are the explicit quote/minute requests
shown in the controller.  Auto-refresh is enabled only during the two A-share
trading sessions and pauses at lunch, after close and on weekends.
"""
from __future__ import annotations

import csv
import io
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from workbench.core import data, realtime_board as rb

PAGE_TITLE = "实时看盘 · 公开行情快照"
PAGE_CAPTION = (
    "公开行情快照用于观察盘面，不是交易所 Level-1，也没有逐笔成交。"
    "行情可能延迟数秒至更久；来源行情时间与本轮请求耗时是两个不同的指标。"
    "实时看盘页面只做只读展示，不接券商、不写账本、不下单，也不会自动调用大模型。"
)
VIEWS = ("自选看板", "分时走势")
FILTERS = ("全部", "仅上涨", "仅下跌", "仅异动", "仅过期", "仅缺失", "时间未知")
SORTS = ("代码", "涨跌幅", "成交额", "异动")
INTERVALS = (3, 5, 10, 30)
PROVIDER_KEYS = list(rb.PROVIDERS)
IDLE_CHECK_SECONDS = 15
MAX_CACHED_REQUESTS = 12


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "rt_provider": rb.PROVIDER_AUTO,
        "rt_interval": 5,
        "rt_auto": True,
        "rt_indices": True,
        "rt_extra": "",
        "rt_filter": "全部",
        "rt_sort": "涨跌幅",
        "rt_view": "自选看板",
        "rt_minute_pick": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _parse_extra(text: str) -> Tuple[List[str], List[str]]:
    codes: List[str] = []
    invalid: List[str] = []
    for token in re.split(r"[,，;；\s]+", str(text or "")):
        token = token.strip()
        if not token:
            continue
        code = rb.code6(token)
        if code and rb.stock_query(code):
            if code not in codes:
                codes.append(code)
        else:
            invalid.append(token)
    return codes, invalid


def _watchlist(extra: str, include_indices: bool = True) -> Tuple[List[str], List[str], int]:
    codes = list(dict.fromkeys(rb.code6(code) for code in data.UI_WATCHLIST if rb.stock_query(code)))
    extras, invalid = _parse_extra(extra)
    for code in extras:
        if code not in codes:
            codes.append(code)
    limit = rb.MAX_SYMBOLS - (len(rb.INDEX_SPECS) if include_indices else 0)
    dropped = max(0, len(codes) - limit)
    return codes[:limit], invalid, dropped


def _signature(codes: List[str], provider: str, include_indices: bool) -> Tuple[Any, ...]:
    return (tuple(codes), str(provider), bool(include_indices))


def _display_dashboard(entry: Dict[str, Any], now: datetime, state: Dict[str, Any], wall_time: float) -> Dict[str, Any]:
    attempt = entry["attempt"]
    good = entry.get("good")
    showing_cache = not attempt.get("ok") and bool(good)
    payload = rb.dashboard_as_of(good if showing_cache else attempt, now, state=state)
    payload.update({
        "refresh_at": entry["at"],
        "request_ms": attempt.get("request_ms", attempt.get("latency_ms")),
        "attempt_received": attempt.get("received", 0),
        "attempts": attempt.get("attempts") or [],
    })
    if showing_cache:
        payload.update({
            "refresh_error": attempt.get("error") or "刷新失败",
            "cached_age_seconds": max(0.0, wall_time - entry["good_at"]),
            "failed_attempts": payload["attempts"],
        })
    return payload


def _ensure_dashboard(codes: List[str], provider: str, include_indices: bool, *, force: bool,
                      auto: bool = False, now: datetime | None = None, state: Dict[str, Any] | None = None) -> Dict[str, Any]:
    moment = rb.market_now(now)
    state = state if state is not None else rb.market_state(moment)
    signature = _signature(codes, provider, include_indices)
    entries = dict(st.session_state.get("rt_dashboard_entries") or {})
    entry = entries.get(signature)
    session = (moment.date(), state.get("session"))
    interval = int(st.session_state.get("rt_interval") or 5)
    auto_due = auto and state.get("is_trading") and (
        entry is None or entry["session"] != session or time.monotonic() - entry["request_started"] >= interval
    )
    if entry is not None and not (force or auto_due):
        return _display_dashboard(entry, moment, state, time.time())

    started = time.monotonic()
    attempt = rb.fetch_dashboard(codes, provider=provider, include_indices=include_indices, now=moment)
    wall_time = time.time()
    if attempt.get("ok"):
        good, good_at = attempt, wall_time
    elif entry is not None:
        good, good_at = entry.get("good"), entry.get("good_at")
    elif st.session_state.get("rt_dashboard_good_sig") == signature:
        # Sessions opened before the change may still carry this cache layout.
        good = st.session_state.get("rt_dashboard_good")
        good_at = st.session_state.get("rt_dashboard_good_at") or wall_time
        if not (isinstance(good, dict) and good.get("ok")):
            good = None
    else:
        good, good_at = None, None
    entry = {
        "attempt": attempt, "at": moment.isoformat(timespec="seconds"), "session": session,
        "request_started": started, "good": good, "good_at": good_at,
    }
    entries.pop(signature, None)
    entries[signature] = entry
    st.session_state["rt_dashboard_entries"] = dict(list(entries.items())[-MAX_CACHED_REQUESTS:])
    return _display_dashboard(entry, moment, state, wall_time)


def _price(value: Any) -> str:
    number = rb._safe_float(value)
    return "—" if number is None else "%.2f" % number


def _pct(value: Any) -> str:
    return rb.format_pct(value)


def _pct_ratio(value: Any) -> str:
    number = rb._safe_float(value)
    if number is None:
        return "—"
    return "%+.1f%%" % (number * 100.0)


def _signed_price(value: Any) -> str:
    number = rb._safe_float(value)
    return "—" if number is None else "%+.2f" % number


def _time_text(payload: Dict[str, Any]) -> str:
    day, clock = payload.get("latest_date"), payload.get("latest_time")
    return f"{day} {clock}" if day and clock else "—"


def _ms(value: Any) -> str:
    number = rb._safe_float(value)
    return "—" if number is None else f"{number:.0f} ms"


def _render_status(payload: Dict[str, Any], market: Dict[str, Any]) -> None:
    cols = st.columns(4)
    calendar_note = str(market.get("calendar_note") or "交易日历来源未知")
    cols[0].metric("市场状态", str(market.get("label") or "—"),
                   help="按北京时间、交易日历与常规时段推算。" + calendar_note)
    cols[1].metric("行情源", str(payload.get("provider_label") or "—"), help="当前所展示快照的实际来源。自动模式选覆盖标的最多的单一源，不跨源拼接。")
    cols[2].metric("最近行情时间", _time_text(payload), help="已展示标的中最新一条可核验的来源时间（北京时间），不是本轮请求时间；不代表全部标的已更新。")
    cols[3].metric("最近请求耗时", _ms(payload.get("request_ms")), help="累加最近一轮尝试（含失败）的 HTTP 等待，不是行情延迟；未发生新请求时沿用上轮。")
    received = int(payload.get("received") or 0)
    stale = int(payload.get("stale_count") or 0)
    missing = len(payload.get("missing") or [])
    unknown = int(payload.get("time_unknown_count") or 0)
    caption = (
        f"下一节点（按交易日历）：{market.get('next_event') or '—'}｜"
        f"最近请求开始（北京时间）：{payload.get('refresh_at', '—').replace('T', ' ')}｜"
        f"请求 {payload.get('requested') or 0} 个，收到 {payload.get('attempt_received', received)} 个｜"
        f"交易日历 {market.get('calendar_source') or '—'}"
        f"（{'覆盖内' if market.get('calendar_confirmed') else '含估算'}）"
    )
    if payload.get("refresh_error"):
        caption += f"｜当前展示上次成功的 {received} 个标的"
    caption += f"｜展示过期 {stale}、时间未知 {unknown}、缺失 {missing}"
    st.caption(caption)
    if payload.get("refresh_error"):
        age = payload.get("cached_age_seconds")
        age_text = f"（约 {age:.0f} 秒前取得）" if isinstance(age, (int, float)) else ""
        st.warning(f"本次刷新失败：{payload['refresh_error']}。仍显示上次成功快照{age_text}，不是本次返回的价格。")
    if market.get("is_trading") and received and stale >= received:
        st.info("交易日历判断为交易中，但展示的行情全部过期。可能是临时休市、行情源延迟或时间戳异常；未来日期超出本地日历覆盖时也可能误判，不代表已开市。")


def _quote_status(item: Dict[str, Any]) -> str:
    stale = item.get("stale_reason") or ("已过期" if item.get("stale") else "")
    issue = item.get("quote_time_issue") or ""
    return "；".join(filter(None, (stale, issue))) or "未标记过期"


def _render_indices(payload: Dict[str, Any]) -> None:
    indices = {str(item.get("key")): item for item in (payload.get("indices") or [])}
    if not indices:
        include = (payload.get("settings") or {}).get("include_indices")
        if include is False:
            st.caption("本轮按设置没有请求指数；需要时在上方勾选「包含 5 个指数」再刷新。")
        else:
            st.caption("当前快照没有指数行情；可以点「刷新快照」或换一个行情源。")
        return
    cols = st.columns(len(rb.INDEX_SPECS))
    for col, spec in zip(cols, rb.INDEX_SPECS):
        item = indices.get(spec["key"])
        if not item:
            col.metric(spec["name"], "—", help="本次没有取到该指数。")
            continue
        help_text = "昨收 %s｜行情 %s %s｜%s" % (
            _price(item.get("prev_close")),
            item.get("date") or "—",
            item.get("time") or "—",
            _quote_status(item),
        )
        col.metric(
            spec["name"],
            _price(item.get("price")),
            _pct(item.get("change_pct")),
            delta_color="inverse",
            help=help_text,
        )


def _render_breadth(payload: Dict[str, Any]) -> None:
    b = payload.get("breadth") or {}
    cols = st.columns(5)
    cols[0].metric("自选上涨", "%s / %s" % (b.get("up", 0), b.get("with_change", b.get("total", 0))), help="分母仅统计有涨跌幅的自选股，包含平盘，不含指数；以当前展示快照为准。")
    cols[1].metric("自选下跌", str(b.get("down", 0)), help="涨跌幅小于 0 的标的数量。")
    cols[2].metric("平均涨跌幅", _pct(b.get("avg_pct")), help="仅对有涨跌幅的展示行情做等权平均。")
    cols[3].metric("异动标的", str(b.get("alerts", 0)), help="涨跌幅绝对值 ≥5%、振幅 ≥8% 或达到极端波动阈值，只是提示，不是买卖信号。")
    cols[4].metric("自选成交额", rb.format_amount(b.get("amount_total")), help="只合计当前展示快照中有成交额的自选股；无值显示 —。")
    if b.get("median_pct") is not None:
        st.caption("涨跌中位数 %s；中位数比平均值更不容易被单只极端行情带偏。" % _pct(b.get("median_pct")))
    strongest = b.get("strongest") or {}
    weakest = b.get("weakest") or {}
    if strongest or weakest:
        st.caption(
            "最强 %s %s（%s）｜最弱 %s %s（%s）"
            % (
                strongest.get("name") or "—", strongest.get("symbol") or "",
                _pct(strongest.get("change_pct")),
                weakest.get("name") or "—", weakest.get("symbol") or "",
                _pct(weakest.get("change_pct")),
            )
        )


def _stock_rows(payload: Dict[str, Any], flt: str, sort_key: str) -> List[Dict[str, Any]]:
    stocks = [dict(item) for item in (payload.get("stocks") or [])]
    missing = [dict(item, missing_quote=True) for item in (payload.get("missing_targets") or []) if item.get("kind") == "stock"]
    if flt == "仅缺失":
        stocks = missing
    elif flt == "仅上涨":
        stocks = [item for item in stocks if (rb._safe_float(item.get("change_pct")) or 0.0) > 0]
    elif flt == "仅下跌":
        stocks = [item for item in stocks if (rb._safe_float(item.get("change_pct")) or 0.0) < 0]
    elif flt == "仅异动":
        stocks = [item for item in stocks if item.get("alert")]
    elif flt == "仅过期":
        stocks = [item for item in stocks if item.get("stale")]
    elif flt == "时间未知":
        stocks = [item for item in stocks if item.get("quote_time_issue")]
    elif flt == "全部":
        stocks.extend(missing)
    if sort_key in ("涨跌幅", "成交额"):
        field = "change_pct" if sort_key == "涨跌幅" else "amount"
        def sort_number(item: Dict[str, Any]) -> float:
            value = rb._safe_float(item.get(field))
            return value if value is not None else float("-inf")
        stocks.sort(key=sort_number, reverse=True)
    elif sort_key == "异动":
        stocks.sort(key=lambda item: (bool(item.get("alert")), abs(rb._safe_float(item.get("change_pct")) or 0.0), not item.get("missing_quote")), reverse=True)
    else:
        stocks.sort(key=lambda item: str(item.get("symbol") or ""))
    rows: List[Dict[str, Any]] = []
    for item in stocks:
        rows.append({
            "代码": item.get("symbol") or "",
            "名称": item.get("name") or "",
            "现价": _price(item.get("price")),
            "涨跌幅": _pct(item.get("change_pct")),
            "涨跌额": _signed_price(item.get("change")),
            "今开": _price(item.get("open")),
            "最高": _price(item.get("high")),
            "最低": _price(item.get("low")),
            "成交额": rb.format_amount(item.get("amount")),
            "成交量": rb.format_volume(item.get("volume")),
            "行情日期": item.get("date") or "",
            "行情时间": item.get("time") or "",
            "来源": item.get("source_label") or "",
            "异动": item.get("alert") or "",
            "过期": item.get("stale_reason") or ("是" if item.get("stale") else ""),
            "数据状态": "缺失" if item.get("missing_quote") else _quote_status(item),
            "快照": "上次成功" if payload.get("refresh_error") and not item.get("missing_quote") else "最近请求" if not item.get("missing_quote") else "—",
        })
    return rows


def _csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()) if rows else ["代码"])
    writer.writeheader()
    for row in rows:
        writer.writerow({key: ("" if value is None else value) for key, value in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def _render_board(payload: Dict[str, Any]) -> None:
    controls = st.columns(2)
    flt = controls[0].selectbox("筛选", FILTERS, key="rt_filter")
    sort_key = controls[1].selectbox("排序", SORTS, key="rt_sort")
    rows = _stock_rows(payload, flt, sort_key)
    if not payload.get("stocks") and not any(item.get("kind") == "stock" for item in payload.get("missing_targets") or []):
        st.info("没有可展示的自选股票。可在「数据」页维护自选，或输入临时观察代码。")
    elif not rows:
        st.info("当前筛选下没有标的，换一个筛选条件即可。")
    else:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=min(620, 38 + 34 * len(rows)))
        st.download_button(
            "导出当前看板 CSV",
            data=_csv_bytes(rows),
            file_name="realtime_board_%s.csv" % rb.market_now().strftime("%Y%m%d_%H%M"),
            mime="text/csv",
            key="rt_csv",
        )
    st.caption(
        f"共 {len(rows)} 行；缺失表示没取得价格，时间未知表示有价格但来源时间无法核验。"
        f"过期表示行情日期较早，或在当前连续交易时段超过 {rb.STALE_SECONDS:.0f} 秒未更新。"
    )


def _minute_options(payload: Dict[str, Any]) -> List[Tuple[str, str]]:
    options: List[Tuple[str, str]] = []
    candidates = [*(payload.get("indices") or []), *(payload.get("stocks") or []), *(payload.get("missing_targets") or [])]
    for item in candidates:
        key = str(item.get("key") or "")
        name = item.get("name") or ""
        if key in rb._INDEX_BY_KEY:
            options.append((key, f"{name}（指数）"))
        elif item.get("symbol"):
            code = str(item["symbol"])
            options.append((code, f"{code} {name}".strip()))
    return options


def _fetch_minute(pick: str, *, force: bool) -> Dict[str, Any]:
    signature = str(pick or "")
    cached = st.session_state.get("rt_minute")
    cached_sig = st.session_state.get("rt_minute_sig")
    if force or not isinstance(cached, dict) or cached_sig != signature:
        payload = rb.fetch_minute(signature)
        if not payload.get("ok") and cached_sig == signature and isinstance(cached, dict) and cached.get("ok"):
            payload = {**cached, "refresh_error": payload.get("error") or "接口返回空数据",
                       "request_ms": payload.get("request_ms", payload.get("latency_ms"))}
        st.session_state["rt_minute"] = payload
        st.session_state["rt_minute_sig"] = signature
        return payload
    return cached


def _render_minute(payload: Dict[str, Any]) -> None:
    options = _minute_options(payload)
    if not options:
        st.info("暂无可选分时标的。请加入自选、输入临时代码或开启指数。")
        return
    values = [item[0] for item in options]
    labels = {item[0]: item[1] for item in options}
    if st.session_state.get("rt_minute_pick") not in values:
        st.session_state["rt_minute_pick"] = values[0]
    pick = st.selectbox("分时标的", values, format_func=lambda value: labels.get(value, value), key="rt_minute_pick")
    force = st.button("加载 / 刷新分时", key="rt_minute_load")
    minute = _fetch_minute(pick, force=bool(force))
    if not minute.get("ok"):
        st.warning("分时没有加载成功：%s" % (minute.get("error") or "接口返回空数据"))
        st.caption(f"最近分时请求耗时 {_ms(minute.get('request_ms', minute.get('latency_ms')))}；分时失败不会影响上层快照看板。")
        return
    if minute.get("refresh_error"):
        st.warning(f"分时刷新失败：{minute['refresh_error']}。仍显示该标的上次成功的分时图。")
    points = minute.get("points") or []
    x = [str(point.get("time")) for point in points]
    price = [float(point.get("price")) for point in points]
    volume = [rb._safe_float(point.get("volume")) for point in points]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.74, 0.26])
    fig.add_trace(go.Scatter(x=x, y=price, mode="lines", name="价格", line={"color": "#c0392b", "width": 1.8}), row=1, col=1)
    pre_close = rb._safe_float(minute.get("pre_close"))
    if pre_close:
        fig.add_hline(y=pre_close, line_dash="dash", line_color="#7f8c8d", line_width=1, row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=volume, name="分钟量", marker_color="#95a5a6"), row=2, col=1)
    fig.update_layout(
        height=440,
        margin={"l": 8, "r": 8, "t": 24, "b": 8},
        showlegend=False,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(title_text="价格", row=1, col=1)
    fig.update_yaxes(title_text="量", row=2, col=1, showgrid=False)
    fig.update_xaxes(nticks=8, row=2, col=1)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    latest = points[-1] if points else {}
    latest_price = rb._safe_float(latest.get("price"))
    pre_close = rb._safe_float(minute.get("pre_close"))
    change_text = "—"
    if latest_price is not None and pre_close:
        change_text = "%s（%s）" % (_signed_price(latest_price - pre_close), _pct((latest_price - pre_close) / pre_close * 100.0))
    st.caption(
        "%s｜%s｜数据日 %s｜最新分钟 %s（北京时间）｜%s 点｜昨收 %s｜最新 %s %s｜最近分时请求耗时 %s"
        % (
            minute.get("source_label") or "腾讯公开分时（1 分钟）",
            minute.get("name") or pick,
            minute.get("date") or "—",
            latest.get("time") or "—",
            len(points),
            _price(minute.get("pre_close")),
            _price(latest_price),
            change_text,
            _ms(minute.get("request_ms", minute.get("latency_ms"))),
        )
    )
    today = rb.market_now().date().isoformat()
    if minute.get("date") and minute.get("date") != today:
        st.info(f"当前是 {today}，这张图是 {minute['date']} 的分时，不是今日走势。")
    for warning in minute.get("warnings") or []:
        st.caption("提示：%s" % warning)
    st.caption("分时图只展示当日价格与分钟成交量，用于观察节奏，不构成交易建议，也不进入回测。")


def _render_attempts(payload: Dict[str, Any]) -> None:
    attempts = payload.get("attempts") or []
    if not attempts:
        return
    with st.expander("行情源尝试记录", expanded=not payload.get("ok") or bool(payload.get("refresh_error"))):
        rows = []
        for item in attempts:
            matched, requested = item.get("matched", item.get("rows", 0)), item.get("requested", payload.get("requested", 0))
            result = "失败" if not item.get("ok") else "部分覆盖" if matched < requested else "完整覆盖"
            rows.append({
                "行情源": item.get("provider_label") or item.get("provider") or "",
                "结果": result,
                "请求耗时(ms)": item.get("latency_ms"),
                "匹配/请求": f"{matched}/{requested}",
                "字节": item.get("bytes"),
                "错误": item.get("error") or "",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("此处为最近一轮请求记录。自动模式按新浪 → 腾讯 → 东财尝试，优先展示覆盖更多标的的单一源，覆盖相同时保留前序源。")


def _render_faq() -> None:
    with st.expander("口径、边界与常见问题"):
        st.markdown(
            "- **是不是 Level-1？** 不是。这里用的是公开网页快照，只有成交价、涨跌、成交额/量和时间，没有逐笔委托、盘口十档或交易所授权行情。\n"
            "- **为什么收盘后行情时间还在动？** 部分源在收盘后仍会刷新指数或最后成交时间；以页面显示的行情时间为准，不以本机时间为准。\n"
            "- **何时自动刷新？** 仅交易日按北京时间 09:30–11:30、13:00–15:00 请求行情，午休、周末、节假日和收盘后暂停并在下个时段恢复。交易日历优先用本地日线；超出覆盖的未来日期按工作日估算并在状态卡标注“含估算”，节假日可能误判。分时图单独手动刷新。\n"
            "- **会不会下单？** 不会。本页没有券商连接、没有委托接口、没有账本写入；CSV 只是当前看板的导出。\n"
            "- **会不会调用大模型？** 不会。这个页面没有模型配置，也不会自动请求任何 LLM。"
        )


def render(*, embedded: bool = False) -> None:
    if embedded:
        st.subheader(PAGE_TITLE)
    else:
        st.header(PAGE_TITLE)
    st.caption(PAGE_CAPTION)
    _init_state()
    now = rb.market_now()
    state = rb.market_state(now)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.4, 1.0, 1.4, 1.0])
        provider = c1.selectbox(
            "行情源",
            PROVIDER_KEYS,
            format_func=lambda value: rb.PROVIDER_LABELS.get(value, value),
            key="rt_provider",
            help="自动模式按新浪 → 腾讯 → 东财尝试，采用覆盖最广的单一源；指定来源时不回退到其他源。",
        )
        interval = c2.selectbox(
            "刷新间隔",
            INTERVALS,
            format_func=lambda value: "%d 秒" % value,
            key="rt_interval",
            help="只在交易日自动刷新；午休、收盘、周末和节假日暂停。节假日以本地交易日历为准，覆盖外按工作日估算。",
        )
        auto = c3.checkbox("交易时段自动刷新", key="rt_auto", help="关闭后只保留手动刷新，适合长时间开着的页面。")
        include_indices = c4.checkbox("包含 5 个指数", key="rt_indices")
        st.text_input(
            "临时观察代码（逗号分隔，不改自选）",
            key="rt_extra",
            placeholder="例如 600519, 000001, 510300",
            help="这里只影响本页的临时看板，不会写入 config/watchlist.txt；自选管理仍在「数据」页。",
        )
        b1, b2 = st.columns([1.0, 4.0])
        refresh = b1.button("刷新快照", key="rt_refresh", type="primary", help="包括非交易时段；分时图有独立刷新按钮。")
        if b2.button("清空本页缓存", key="rt_clear", help="清除本会话快照及分时缓存，并重新加载当前视图。"):
            for key in (
                "rt_dashboard_entries", "rt_dashboard", "rt_dashboard_sig", "rt_dashboard_at",
                "rt_dashboard_good", "rt_dashboard_good_sig", "rt_dashboard_good_at",
                "rt_minute", "rt_minute_sig",
            ):
                st.session_state.pop(key, None)
            st.rerun()
    codes, invalid, dropped = _watchlist(st.session_state.get("rt_extra") or "", bool(include_indices))
    if invalid:
        st.warning("这些代码无法识别，已忽略：%s" % "、".join(invalid[:8]))
    if dropped:
        st.warning("看板最多请求 %d 个标的（含指数），已忽略末尾 %d 只自选股。" % (rb.MAX_SYMBOLS, dropped))
    if not codes and not include_indices:
        st.info("没有可请求的标的。请加入自选、输入临时代码或开启指数。")
        return

    # View and request controls stay outside the fragment so they trigger a full rerun.
    view = st.radio("视图", VIEWS, horizontal=True, key="rt_view")

    def _body(payload: Dict[str, Any], current_state: Dict[str, Any]) -> None:
        if view == "分时走势":
            st.caption("分时不会自动刷新；切换标的后加载，也可单独刷新分时。")
        elif not auto:
            st.caption("自动刷新已关闭，可手动刷新快照。")
        elif current_state.get("is_trading"):
            st.caption(f"当前处于交易时段，每 {interval} 秒检查并刷新快照；午休、收盘和节假日暂停。")
        else:
            st.caption("当前不在自动刷新时段（%s）；页面保持打开，将在下个交易时段恢复。需要立即更新可点“刷新快照”。" % (current_state.get("label") or "非交易时段"))
        if not payload.get("ok"):
            st.error("行情没有取到：%s" % (payload.get("error") or "来源未返回可用行情"))
        for warning in payload.get("warnings") or []:
            st.warning(warning)
        _render_status(payload, current_state)
        _render_indices(payload)
        st.divider()
        _render_breadth(payload)
        st.divider()
        if view == "分时走势":
            _render_minute(payload)
        else:
            _render_board(payload)
        _render_attempts(payload)

    if auto and view == "自选看板":
        was_trading = bool(state.get("is_trading"))

        @st.fragment(run_every=int(interval) if was_trading else IDLE_CHECK_SECONDS)
        def _live() -> None:
            nonlocal refresh
            moment = rb.market_now()
            current_state = rb.market_state(moment)
            if bool(current_state.get("is_trading")) != was_trading:
                # Re-register the timer at the new cadence; retain the session cache.
                st.rerun()
            force, refresh = bool(refresh), False
            payload = _ensure_dashboard(codes, provider, bool(include_indices), force=force,
                                        auto=True, now=moment, state=current_state)
            _body(payload, current_state)

        _live()
    else:
        payload = _ensure_dashboard(codes, provider, bool(include_indices), force=bool(refresh), now=now, state=state)
        _body(payload, state)
    _render_faq()
    st.caption("边界：公开行情快照只用于研究展示，不构成交易建议；不接券商、不写账本、不下单、不自动调用大模型。")
