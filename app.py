# -*- coding: utf-8 -*-
"""Local research workbench: data / backtest / risk / reports.

Run:  streamlit run app.py
Safety: local cache only by default; no live broker, no QMT, no real order path.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from workbench.core.fetchers import hithink_fetcher
from workbench.core import (
    add_symbol,
    allocation,
    backfill_history,
    fetchers,
    local_secrets,
    ai_prompt_builder,
    asset_router,
    etf_intel,
    backtest,
    capital_flow,
    concept_board,
    cache_guard,
    correlation,
    basis_view,
    bar_reader,
    data,
    duckdb_feed,
    experiments,
    capacity,
    alerts,
    reconcile,
    plateau,
    preflight,
    prompt_evidence,
    research_clock,
    regime_attribution,
    fees,
    financial_deep,
    futures_monitor,
    labels,
    macro_context,
    macro_fetcher,
    macro_scraper,
    market_dashboard,
    page_cache,
    portfolio,
    quotes,
    portfolio_risk,
    risk_auto,
    stop_rules,
    market_data,
    market_dump,
    market_history,
    market_intel,
    market_radar,
    stock_names,
    hithink_api,
    holographic,
    hsgt,
    kline_chart,
    lab_context,
    lab_suite,
    param_scan,
    radar,
    radar_review,
    radar_strategy,
    risk,
    section_ai,
    sector_classifier,
    sector_monitor,
    sell_radar,
    signal_backtest,
    runtime_flags,
    tags,
    trade_chart,
    update_data,
)

from workbench.ui import market_diagnosis_page as market_diagnosis_page_ui
from workbench.ui import portfolio_config_page
from workbench.ui import realtime_page as realtime_page_ui
from workbench.ui import section_ai_panel

st.set_page_config(
    page_title="Quant Research Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_SYMBOL = "600519"
APP_VERSION = "V8.4 · Community Edition"


_WARN_DEBOUNCE_SECONDS = 300.0


def _debounced_warning(key: str, text: str, *, cooldown: float = _WARN_DEBOUNCE_SECONDS) -> bool:
    """Show a st.warning at most once per cooldown window for the same key.

    Full detail still goes to the server log; the UI only needs one nudge per
    module per five minutes so a degraded source cannot flood the page.
    """
    now = time.time()
    state = st.session_state.setdefault("_warning_debounce", {})
    last = float(state.get(key) or 0.0)
    if now - last < cooldown:
        return False
    state[key] = now
    st.warning(text)
    return True


def _latest_trade_date_or_today() -> date:
    """Dynamic default: newest last bar across local none caches."""
    try:
        return data.get_latest_trade_date()
    except Exception as exc:  # noqa: BLE001 - empty cache must not crash the UI
        st.warning("无法从本地 none 缓存确定最新交易日，暂用今天：%s" % exc)
        return date.today()


LONG_HISTORY_START = date(2016, 10, 1)


def _default_date_range() -> tuple:
    """V5.1: default to the ten-year research window, not a 3-year slice."""
    latest = _latest_trade_date_or_today()
    return LONG_HISTORY_START, latest


_CROSS_DATE_WARNING_MARKERS = (
    "与决策日 as_of",
    "与决策日",
    "早于决策日",
    "as_of 不一致",
    "日期不一致",
    "快照交易日（",
)


def _resolved_decision_date(symbol: str, requested: date) -> tuple:
    """V6.6.3: silently roll as_of back to the newest local daily bar.

    Returns (effective_date, note).  The requested widget value is never
    rewritten; the page shows one plain-language note when it falls back.
    """
    try:
        resolved = data.effective_as_of(symbol, str(requested))
    except Exception as exc:  # noqa: BLE001 - keep the selected date, show the reason
        return requested, "无法确认本地最新交易日（%s: %s），仍按 %s 诊断。" % (
            type(exc).__name__, exc, requested,
        )
    effective = resolved.get("effective") or requested
    if isinstance(effective, str):
        try:
            effective = date.fromisoformat(effective[:10])
        except ValueError:
            effective = requested
    if effective != requested:
        return effective, (
            "当前行情未更新至 %s，已自动回退至最近交易日 %s 进行诊断。"
            % (requested, effective)
        )
    return effective, ""


def _visible_context_warnings(warnings: List[Any]) -> List[str]:
    """Hide cross-date background notices from the UI.

    The Prompt keeps them in【数据口径与已知限制】; the page shows one unified
    time-alignment note instead of a stack of yellow boxes.
    """
    kept: List[str] = []
    for item in warnings or []:
        text = str(item or "").strip()
        if not text:
            continue
        if any(marker in text for marker in _CROSS_DATE_WARNING_MARKERS):
            continue
        kept.append(text)
    return kept


def _tag_map_safe() -> Dict[str, str]:
    try:
        return tags.tag_map()
    except Exception as exc:  # noqa: BLE001 - tags are cosmetic, never block research
        st.warning("自定义标签读取失败，已按“未分类”展示：%s" % exc)
        return {}


def _symbol_label(symbol: str) -> Optional[str]:
    """Return "[板块] 代码 - 名称" from local metadata; never networks."""
    try:
        text = labels.display_label(symbol)
    except Exception:  # noqa: BLE001 - labels must never block a page
        return None
    return text or None


def _has_local_cache(symbol: str) -> bool:
    """True when at least one local daily view exists for the symbol."""
    try:
        return any(data.cache_exists(symbol, adjust) for adjust in ("none", "qfq"))
    except Exception:  # noqa: BLE001
        return False


def _ensure_ai_symbol_cache(symbol: str) -> Dict[str, Any]:
    """V6.10.4: silently make sure both none/qfq views exist before diagnosis.

    A-share symbols are filled from the local DuckDB warehouse first; ETFs fall
    back to the normal external pool.  Fake codes return ok=False instead of
    raising, so the AI page can show a red "未找到行情" message and stay alive.
    """
    code = str(symbol or "").strip()
    if not code:
        return {"ok": False, "filled": False, "error": "代码为空"}

    def _both() -> bool:
        try:
            return bool(data.cache_exists(code, "none")) and bool(data.cache_exists(code, "qfq"))
        except Exception:  # noqa: BLE001 - a broken cache must look missing, not crash
            return False

    if _both():
        return {"ok": True, "filled": False, "source": "cache"}
    try:
        result = add_symbol.add_symbol(code, force=True, temporary=False)
    except Exception as exc:  # noqa: BLE001 - surface the real failure
        return {
            "ok": False,
            "filled": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
        }
    if _both():
        return {
            "ok": True,
            "filled": True,
            "source": str((result or {}).get("source_label") or (result or {}).get("source") or "本地/外部"),
            "message": str((result or {}).get("message") or ""),
        }
    return {
        "ok": False,
        "filled": False,
        "error": str((result or {}).get("message") or "未找到行情（none/qfq 双视图未生成）"),
    }


def _open_ai_from_table(key: str, symbols: List[str]) -> None:
    """ButtonColumn callback: remember the clicked row, then jump to AI page."""
    click = st.session_state.get(key)
    if click is None:
        return
    row = getattr(click, "row", None)
    if row is None and isinstance(click, dict):
        row = click.get("row")
    try:
        index = int(row)
    except (TypeError, ValueError):
        return
    if not (0 <= index < len(symbols)):
        return
    st.session_state["ai_target_symbol"] = str(symbols[index])
    st.session_state["pending_nav"] = "AI 诊股"
    st.rerun()


def _radar_sector_name(symbol: str, sector_row: Dict[str, Any]) -> str:
    """Return a real sector; treat the stored 未分类 placeholder as missing."""
    row = sector_row or {}
    for key in ("display_sector", "market_sector"):
        value = str(row.get(key) or "").strip()
        if value and value != labels.UNCLASSIFIED:
            return value
    return labels.sector_name(symbol) or sector_classifier.FALLBACK_STOCK_SECTOR


def _radar_label_map(
    matches: List[Dict[str, Any]],
    sector_map: Dict[str, Dict[str, Any]],
) -> Dict[str, str]:
    """V6.10.5: build candidate labels from the same sector rows as the table.

    The previous format_func read sector fields from the match record, which
    never carries them, so every candidate collapsed to [未分类].
    """
    result: Dict[str, str] = {}
    for item in matches or []:
        symbol = str(item.get("symbol") or "")
        if not symbol:
            continue
        result[symbol] = labels.display_label(
            symbol, item.get("name"), _radar_sector_name(symbol, sector_map.get(symbol) or {})
        )
    return result


def _open_ai_from_radar(symbol: str, flash_label: str = "") -> None:
    """V6.10.5: one-click radar -> AI page, auto-generating after cache fill."""
    code = str(symbol or "").strip()[:6]
    if not code:
        return
    st.session_state["ai_target_symbol"] = code
    st.session_state["ai_auto_generate"] = code
    st.session_state["ai_handoff_flash"] = (
        "✅ 已从雷达带入 %s，缓存就绪后将自动生成诊断 Prompt。"
        % (flash_label or code)
    )
    st.session_state["pending_nav"] = "AI 诊股"
    st.rerun()


def _apply_pending_symbol(key: str) -> None:
    """Apply a cross-page symbol hand-off before the widget is instantiated.

    Streamlit forbids assigning a widget key after the widget exists.  The
    sector/radar page therefore stores a pending code; the risk page consumes it
    here, before its selectbox is created.  V5.3.1 makes the watchlist write
    unconditional and reports failures: a hand-off that only writes a CSV used
    to look successful while the symbol never entered config/watchlist.txt.
    """
    if key != "risk_symbol":
        return
    code = st.session_state.pop("risk_pending_code", None)
    temporary = bool(st.session_state.pop("risk_pending_temporary", False))
    if not code:
        return
    label = _symbol_label(str(code))
    if label:
        watchlist_error = None
        try:
            data.add_to_watchlist(str(code))
        except Exception as exc:  # noqa: BLE001 - keep hand-off, surface the failure
            watchlist_error = str(exc)
        st.session_state[key] = label
        # A cross-page hand-off is a new target; drop the old snapshot and prompt
        # so the page cannot show one stock's result under another stock's name.
        st.session_state.pop("risk_result", None)
        st.session_state.pop("risk_error", None)
        _clear_ai_prompt_state()
        origin = st.session_state.pop("risk_pending_origin", None) or (
            "雷达" if temporary else "板块页")
        if watchlist_error:
            st.session_state["risk_flash"] = (
                "已从%s带入 %s，但加入自选失败：%s" % (origin, label, watchlist_error)
            )
        else:
            st.session_state["risk_flash"] = "已从%s带入 %s。" % (origin, label)
    else:
        st.session_state["risk_flash"] = (
            "%s 没有本地缓存，未能带入风控页；请先在“数据”页拉取。" % code
        )


def _symbol_selector(key: str, label: str = "标的") -> Optional[str]:
    pending = st.session_state.get("risk_pending_code") if key == "risk_symbol" else None
    universe = data.list_universe()
    if pending and not any(str(x.get("symbol")) == str(pending) for x in universe):
        # A radar hand-off may be a temporary cache outside the watchlist; show
        # it in this render so the selectbox can select it before GC.
        universe = list(universe) + [
            {"symbol": str(pending), "name": data.symbol_name(str(pending)) or ""}
        ]
    if not universe:
        st.error("本地 data/cache 没有可用标的；请先显式刷新，或放入缓存。")
        return None
    _apply_pending_symbol(key)
    universe = tags.ordered_universe(universe)
    options = [labels.display_label(x["symbol"], x["name"]) for x in universe]
    codes = [x["symbol"] for x in universe]
    default = codes.index(DEFAULT_SYMBOL) if DEFAULT_SYMBOL in codes else 0
    # A cached symbol can disappear (manual cleanup). Drop stale widget state
    # instead of letting Streamlit raise "value not in options".
    if key in st.session_state and st.session_state[key] not in options:
        st.session_state.pop(key, None)
    picked = st.selectbox(label, options, index=default, key=key)
    return codes[options.index(picked)]


def _portfolio_valuation_or_none(
    as_of: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load the ledger and value it, returning None instead of breaking a page."""
    try:
        ledger = portfolio.load()
        day = str(as_of) if as_of else str(_latest_trade_date_or_today())
        return ledger, portfolio.mark_to_market(ledger, as_of=day)
    except Exception:  # noqa: BLE001 - a broken ledger must not crash unrelated pages
        return None



def _portfolio_quote_bundle(
    ledger: Dict[str, Any],
    as_of: str,
    latest_trade_date: Optional[str] = None,
    refresh_realtime: bool = False,
) -> Dict[str, Any]:
    """Resolve every open position to a quote: realtime -> DuckDB -> CSV.

    A realtime Sina snapshot is only fetched for an explicit refresh and only
    during the A-share session; ordinary page opens stay on the fast local
    path (JSON snapshot -> DuckDB -> CSV).
    """
    symbols = [
        str(row.get("symbol"))
        for row in ledger.get("positions") or []
        if row.get("symbol")
    ]
    fetched: Dict[str, Any] = {}
    if refresh_realtime and symbols:
        fetched = quotes.fetch_realtime_quotes(symbols) or {}
    # An explicit refresh may return an intraday snapshot whose date is later
    # than the locally cached trading day.  That is the whole point of the
    # button: value the book at the freshest quote, not at yesterday's close.
    # Ordinary page opens never take this branch, so PIT views stay untouched.
    effective_as_of = str(as_of)[:10]
    if fetched:
        freshest = max(
            [str(as_of)[:10]]
            + [str(q.get("date") or "")[:10] for q in fetched.values() if q.get("date")]
        )
        effective_as_of = freshest
    effective_latest = max(
        [str(latest_trade_date or "")[:10], effective_as_of]
    )
    bundle = quotes.resolve_quotes(
        symbols,
        effective_as_of,
        latest_trade_date=effective_latest,
    )
    bundle["requested_as_of"] = str(as_of)[:10]
    bundle["realtime"] = {
        "requested": bool(refresh_realtime),
        "count": len(fetched),
        "dates": sorted(
            {
                str(q.get("date") or "")[:10]
                for q in fetched.values()
                if q.get("date")
            }
        ),
    }
    return bundle


def _portfolio_valuation_with_quotes(
    ledger: Dict[str, Any],
    as_of: str,
    latest_trade_date: Optional[str] = None,
    refresh_realtime: bool = False,
) -> Dict[str, Any]:
    """Mark the ledger to market through the V6.4 quote resolver."""
    bundle = _portfolio_quote_bundle(
        ledger, as_of, latest_trade_date, refresh_realtime=refresh_realtime
    )
    quote_map = dict(bundle.get("quotes") or {})

    def loader(symbol: str, day: str) -> Dict[str, Any]:
        quote = quote_map.get(str(symbol))
        if not quote:
            raise portfolio.PortfolioError("%s 无可用行情（实时/DuckDB/CSV 均失败）" % symbol)
        return {
            "date": quote.get("date"),
            "close": quote.get("close"),
            "prev_close": quote.get("prev_close"),
            "source": quote.get("source"),
            "source_label": quote.get("source_label"),
            "lag_days": quote.get("lag_days"),
        }

    effective_as_of = str(bundle.get("as_of") or as_of)[:10]
    valuation = portfolio.mark_to_market(
        ledger,
        as_of=effective_as_of,
        price_loader=loader,
        latest_trade_date=bundle.get("latest_trade_date") or latest_trade_date,
    )
    valuation["quote_bundle"] = {
        "as_of": bundle.get("as_of"),
        "requested_as_of": bundle.get("requested_as_of") or str(as_of)[:10],
        "latest_trade_date": bundle.get("latest_trade_date"),
        "stale": bool(bundle.get("stale")),
        "stale_message": bundle.get("stale_message") or "",
        "errors": list(bundle.get("errors") or []),
        "realtime": dict(bundle.get("realtime") or {}),
    }
    return valuation


def _portfolio_ledger_fingerprint(ledger: Dict[str, Any]) -> str:
    """Content fingerprint so a same-second save cannot reuse a stale snapshot."""
    material = {
        "total_capital": round(float(ledger.get("total_capital") or 0.0), 6),
        "cash_adjustment": round(float(ledger.get("cash_adjustment") or 0.0), 6),
        "trades": [
            [
                str(t.get("trade_id") or ""),
                str(t.get("date") or ""),
                str(t.get("symbol") or ""),
                str(t.get("side") or ""),
                round(float(t.get("price") or 0.0), 6),
                int(t.get("shares") or 0),
                round(float(t.get("fee") or 0.0), 6),
            ]
            for t in ledger.get("trades") or []
        ],
        "positions": [
            [
                str(p.get("symbol") or ""),
                int(p.get("shares") or 0),
                str(p.get("buy_date") or ""),
            ]
            for p in ledger.get("positions") or []
        ],
    }
    raw = json.dumps(material, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _portfolio_snapshot_payload(
    ledger: Dict[str, Any], valuation: Dict[str, Any]
) -> Dict[str, Any]:
    payload = dict(valuation)
    payload["ledger_updated_at"] = ledger.get("updated_at")
    payload["ledger_fingerprint"] = _portfolio_ledger_fingerprint(ledger)
    payload["generated_at"] = valuation.get("updated_at")
    return payload


def _write_portfolio_snapshot(
    ledger: Dict[str, Any], valuation: Dict[str, Any]
) -> None:
    if not valuation.get("as_of") or valuation["as_of"] != valuation.get("latest_trade_date"):
        return  # historical-price scenarios must not become the live cache
    try:
        page_cache.write_cache(
            "portfolio_snapshot",
            _portfolio_snapshot_payload(ledger, valuation),
            generated_at=str(valuation.get("updated_at") or ""),
            trade_date=str(valuation.get("latest_trade_date") or valuation.get("as_of") or ""),
        )
    except Exception:  # noqa: BLE001 - cache is a convenience, never fatal
        pass


def _cached_portfolio_valuation(
    ledger: Dict[str, Any], latest_trade_date: str
) -> Optional[Dict[str, Any]]:
    """Fast path: reuse the JSON snapshot only when it matches this ledger."""
    payload = page_cache.read_cache("portfolio_snapshot")
    if not payload:
        return None
    if str(payload.get("ledger_updated_at") or "") != str(ledger.get("updated_at") or ""):
        return None
    if str(payload.get("ledger_fingerprint") or "") != _portfolio_ledger_fingerprint(ledger):
        return None
    cached_day = page_cache.cache_trade_date(payload)
    if (str(cached_day or "") != str(latest_trade_date)
            or str(payload.get("as_of") or "") != str(latest_trade_date)):
        return None
    positions = payload.get("positions")
    if not isinstance(positions, list):
        return None
    for required in ("cash", "market_value", "total_assets", "closed"):
        if required not in payload:
            return None
    snapshot = dict(payload)
    for key in ("cache_schema", "cache_generated_at", "cache_trade_date"):
        snapshot.pop(key, None)
    snapshot.setdefault("price_errors", [])
    snapshot.setdefault("positions", positions)
    return snapshot


def _portfolio_held_symbols() -> Dict[str, Dict[str, Any]]:
    """symbol -> ledger row, for cross-page reconciliation. Never raises."""
    try:
        ledger = portfolio.load()
        return {
            str(row.get("symbol")): row
            for row in ledger.get("positions") or []
            if row.get("symbol")
        }
    except Exception:  # noqa: BLE001
        return {}


def _portfolio_breach_banner() -> Dict[str, Any]:
    """Show a blocking banner for any position below its stop."""
    loaded = _portfolio_valuation_or_none()
    if not loaded:
        return {"count": 0, "symbols": [], "blocked": False, "message": ""}
    _, valuation = loaded
    breach = portfolio.breach_summary(valuation)
    if breach.get("blocked"):
        st.error(
            "⛔ 组合止损击穿：%s。风控与雷达新增买入已阻断，请先在“持仓”页处理。"
            % breach["message"]
        )
    return breach


def _latest_close_price(symbol: str, as_of: Optional[str] = None):
    """Last none close at/ before as_of, for prefilling manual trade forms."""
    day = str(as_of or _latest_trade_date_or_today())
    try:
        bars = bar_reader.csv_bars(
            symbol, start="1990-01-01", end=day, as_of=day, adjust="none"
        )
        if bars is None or len(bars) == 0:
            return None, None
        row = bars.iloc[-1]
        return float(row["close"]), pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001 - a missing cache must not crash the page
        return None, None


def _save_trade(
    symbol: str,
    side: str,
    trade_date: str,
    price: float,
    shares: int,
    *,
    fee: float = 0.0,
    auto_fee: bool = False,
    note: str = "",
    forced: bool = False,
    block_reason: str = "",
    initial_stop: Optional[float] = None,
    stop_price: Optional[float] = None,
) -> Dict[str, Any]:
    """Append one local trade and persist the ledger. Never places an order."""
    ledger = portfolio.load()
    if auto_fee:
        fee = fees.trade_fee(float(price) * int(shares), str(side))
    trade = portfolio.add_trade(
        ledger,
        symbol=symbol,
        name=data.symbol_name(symbol),
        side=side,
        date=str(trade_date),
        price=float(price),
        shares=int(shares),
        fee=float(fee or 0.0),
        note=note,
        forced=bool(forced),
        block_reason=str(block_reason or ""),
        initial_stop=initial_stop,
        stop_price=stop_price,
    )
    portfolio.save(ledger)
    try:
        page_cache.delete_cache("portfolio_snapshot")
    except Exception:  # noqa: BLE001
        pass
    try:
        portfolio.record_equity(ledger, as_of=str(trade_date))
        portfolio.save(ledger)
    except Exception:  # noqa: BLE001 - equity history is secondary
        pass
    return trade


@st.dialog("买入建仓（仅本地流水）")
def _buy_dialog(symbol: str, default_price: float, default_date: str) -> None:
    st.caption(
        "记录一笔本地买入流水：不校验资金是否充足、不产生订单、不接券商。"
        "止损价留空则使用 0（未设），可稍后在持仓页用 ATR 一键更新。"
    )
    try:
        start_date = datetime.strptime(str(default_date), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        start_date = date.today()
    with st.form("buy_dialog_form_%s" % symbol):
        c1, c2 = st.columns(2)
        trade_date = c1.date_input("买入日期", value=start_date, key="buy_dlg_date_%s" % symbol)
        price = c2.number_input(
            "买入价",
            min_value=0.0,
            value=float(default_price or 0.0),
            step=0.001,
            format="%.4f",
            key="buy_dlg_price_%s" % symbol,
        )
        c3, c4 = st.columns(2)
        shares = c3.number_input("股数", min_value=0, step=100, value=0, key="buy_dlg_qty_%s" % symbol)
        auto_fee = c4.checkbox(
            "自动计算税费",
            value=True,
            key="buy_dlg_auto_fee_%s" % symbol,
            help=fees.fee_model_label(),
        )
        fee = st.number_input(
            "手续费（元，自动计费时忽略）",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="buy_dlg_fee_%s" % symbol,
            disabled=bool(auto_fee),
        )
        st.caption("当前成本模型：%s" % fees.fee_model_label())
        stop = st.number_input(
            "初始止损价（0=未设）",
            min_value=0.0,
            value=0.0,
            step=0.001,
            format="%.4f",
            key="buy_dlg_stop_%s" % symbol,
        )
        note = st.text_input("备注（可选）", key="buy_dlg_note_%s" % symbol)
        submitted = st.form_submit_button("确认记录买入", type="primary")
    if submitted:
        try:
            if not (len(str(symbol)) == 6 and str(symbol).isdigit()):
                raise ValueError("代码必须是 6 位数字。")
            if float(price) <= 0 or int(shares) <= 0:
                raise ValueError("买入价与股数必须大于 0。")
            _save_trade(
                str(symbol),
                "buy",
                str(trade_date),
                float(price),
                int(shares),
                fee=float(fee),
                auto_fee=bool(auto_fee),
                note=str(note or ""),
                initial_stop=float(stop) or None,
                stop_price=float(stop) or None,
            )
            st.session_state["portfolio_flash"] = {
                "level": "success",
                "message": "已记录买入 %s %d 股 @ %.4f（本地流水，未下单）。"
                % (symbol, int(shares), float(price)),
            }
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error("记录买入失败：%s" % exc)


def _open_buy_dialog(symbol: str, as_of: Optional[str] = None) -> None:
    price, bar_date = _latest_close_price(str(symbol), as_of)
    day = str(as_of or bar_date or _latest_trade_date_or_today())
    if price is None:
        st.warning("%s 没有本地 none 行情，无法自动带入最新价；请先在数据页拉取。" % symbol)
        return
    _buy_dialog(str(symbol), float(price), str(bar_date or day))


@st.dialog("卖出平仓（仅本地流水）")
def _sell_dialog(
    symbol: str,
    name: str,
    default_price: float,
    default_date: str,
    max_shares: int,
    note: str = "",
) -> None:
    st.caption(
        "记录一笔本地卖出流水：默认按卖出雷达的最新价和全部持仓预填，可改成部分平仓。"
        " 不产生订单、不接券商；提交前请自己核对价格与股数。"
    )
    try:
        start_date = datetime.strptime(str(default_date), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        start_date = date.today()
    with st.form("sell_dialog_form_%s" % symbol):
        c1, c2 = st.columns(2)
        trade_date = c1.date_input(
            "卖出日期", value=start_date, key="sell_dlg_date_%s" % symbol
        )
        price = c2.number_input(
            "卖出价",
            min_value=0.0,
            value=float(default_price or 0.0),
            step=0.001,
            format="%.4f",
            key="sell_dlg_price_%s" % symbol,
        )
        c3, c4 = st.columns(2)
        shares = c3.number_input(
            "卖出股数（可部分）",
            min_value=0,
            max_value=int(max_shares),
            step=100,
            value=int(max_shares),
            key="sell_dlg_qty_%s" % symbol,
        )
        auto_fee = c4.checkbox(
            "自动计算税费",
            value=True,
            key="sell_dlg_auto_fee_%s" % symbol,
            help=fees.fee_model_label(),
        )
        fee = st.number_input(
            "手续费（元，自动计费时忽略）",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="sell_dlg_fee_%s" % symbol,
            disabled=bool(auto_fee),
        )
        st.caption("当前成本模型：%s" % fees.fee_model_label())
        note_in = st.text_input("备注（可选）", value=str(note or ""), key="sell_dlg_note_%s" % symbol)
        submitted = st.form_submit_button("确认记录卖出", type="primary")
    if submitted:
        try:
            if float(price) <= 0 or int(shares) <= 0:
                raise ValueError("卖出价与股数必须大于 0。")
            _save_trade(
                str(symbol),
                "sell",
                str(trade_date),
                float(price),
                int(shares),
                fee=float(fee),
                auto_fee=bool(auto_fee),
                note=str(note_in or ""),
            )
            st.session_state["portfolio_flash"] = {
                "level": "success",
                "message": "已记录卖出 %s %s %d 股 @ %.4f（本地流水，未下单）。"
                % (symbol, name, int(shares), float(price)),
            }
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error("记录卖出失败：%s" % exc)


def _open_sell_dialog(item: Dict[str, Any], result: Dict[str, Any]) -> None:
    symbol = str(item.get("symbol") or "")
    price = item.get("price")
    shares = item.get("shares")
    day = str(item.get("date") or result.get("scan_date") or "")
    if price is None or not shares:
        st.warning("%s 缺少最新价或持仓股数，无法预填卖出表单。" % symbol)
        return
    note = "卖出雷达：%s；%s" % (item.get("action") or "", item.get("reason") or "")
    _sell_dialog(
        symbol,
        str(item.get("name") or symbol),
        float(price),
        day or date.today().isoformat(),
        int(shares),
        note,
    )


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return "%.2f%%" % (float(value) * 100.0)
    except (TypeError, ValueError):
        return "-"


def _fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        return ("%%.%df" % digits) % float(value)
    except (TypeError, ValueError):
        return "-"


METRIC_HELP = {
    "annual_return": "年化收益：把总收益折算成每年，方便和存款/理财比较。",
    "sharpe": "性价比。>1 代表收益不错，<0 代表还不如存银行。",
    "max_drawdown": "最痛时刻。如果你最高点买入，最多会亏多少。",
    "trades": "一共成交了多少笔（买+卖都算）。",
    "win_rate": "十次交易里赚了几次。注意：高胜率不代表一定赚钱，要看盈亏比。",
    "total_return": "整个回测区间的总收益，不含未平仓浮盈浮亏以外的现金。",
    "profit_loss_ratio": "平均每次赚的钱，是亏损的几倍。长线策略通常盈亏比高、胜率低。",
    "avg_holding_days": "平均每笔持仓多少个交易日。",
    "turnover": "换手率：成交金额相对初始资金的比例，越高摩擦成本越大。",
    "coverage": "信号覆盖率：有信号的日子占全部交易日的比例。",
}


def _metric_cards(metrics: Dict[str, Any]) -> None:
    cols = st.columns(6)
    cols[0].metric("年化收益", _fmt_pct(metrics.get("annual_return")),
                   help=METRIC_HELP["annual_return"])
    cols[1].metric("夏普", _fmt_num(metrics.get("sharpe")),
                   help=METRIC_HELP["sharpe"])
    cols[2].metric("最大回撤", _fmt_pct(metrics.get("max_drawdown")),
                   help=METRIC_HELP["max_drawdown"])
    cols[3].metric("交易次数", _fmt_num(metrics.get("trades"), 0),
                   help=METRIC_HELP["trades"])
    cols[4].metric("胜率", _fmt_pct(metrics.get("win_rate")),
                   help=METRIC_HELP["win_rate"])
    cols[5].metric("总收益", _fmt_pct(metrics.get("total_return")),
                   help=METRIC_HELP["total_return"])
    st.caption(
        "指标速读：夏普=性价比；最大回撤=最痛时刻；胜率=十次赚几次（高胜率≠一定赚钱）；"
        "盈亏比=赚的是亏的几倍。把鼠标放在 ⓘ 上可看完整解释。"
    )


def _equity_frame(points: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for p in points or []:
        if p.get("equity") is None:
            continue
        rows.append(
            {"date": pd.to_datetime(p.get("date")), "equity": float(p["equity"])}
        )
    return pd.DataFrame(rows)


def _run_equity_chart(
    result: Dict[str, Any], buy_hold: Optional[Dict[str, Any]] = None
) -> go.Figure:
    fig = go.Figure()
    eq = _equity_frame(result.get("equity_curve") or [])
    if len(eq):
        fig.add_trace(
            go.Scatter(
                x=eq["date"],
                y=eq["equity"],
                mode="lines",
                name="策略权益",
                line={"color": "#2563eb", "width": 2.2},
            )
        )
    if buy_hold:
        bheq = _equity_frame(buy_hold.get("equity_curve") or [])
        if len(bheq):
            fig.add_trace(
                go.Scatter(
                    x=bheq["date"],
                    y=bheq["equity"],
                    mode="lines",
                    name="买入持有",
                    line={"color": "#9ca3af", "width": 1.6, "dash": "dot"},
                )
            )
    fig.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08},
        xaxis_title="日期",
        yaxis_title="权益（元）",
    )
    return fig


def _price_chart(
    symbol: str,
    start: date,
    end: date,
    as_of: date,
    fills: List[Dict[str, Any]],
) -> go.Figure:
    bars = bar_reader.csv_bars(
        symbol, str(start), str(end), as_of=str(as_of)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bars["date"],
            y=bars["close"],
            mode="lines",
            name="收盘价",
            line={"color": "#111827", "width": 1.4},
        )
    )
    for side, color, marker in (
        ("buy", "#16a34a", "triangle-up"),
        ("sell", "#dc2626", "triangle-down"),
    ):
        subset = [f for f in fills if f.get("side") == side]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[pd.to_datetime(f["date"]) for f in subset],
                y=[float(f["fill_price"]) for f in subset],
                mode="markers",
                name="买入" if side == "buy" else "卖出",
                marker={"color": color, "size": 10, "symbol": marker},
                text=[
                    "%s %s股 @%.3f"
                    % (f["date"], f.get("qty"), float(f.get("fill_price", 0)))
                    for f in subset
                ],
                hoverinfo="text",
            )
        )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08},
        xaxis_title="日期",
        yaxis_title="价格",
    )
    return fig


def _bulk_update_panel() -> None:
    """Top of the data page: one-click incremental update of every cache view."""
    flash = st.session_state.pop("bulk_update_flash", None)
    st.subheader("一键更新：自选股、DuckDB 与十年缓存")
    st.caption(
        "一次点击按顺序完成三段：① 自选股 qfq/none 缓存增量；② 全市场 DuckDB 底座；"
        "③ 老缓存十年历史补全。每段只追加缺失交易日，绝不覆盖已有历史；"
        "任一段失败只记录原因并继续后面的段落，不阻断其他标的。"
    )
    c1, _ = st.columns([1.0, 1.55])
    clicked = c1.button(
        "一键更新：自选股 + DuckDB + 十年缓存",
        key="bulk_update_all_btn",
        type="primary",
        help="扫描 data/cache 自选股缓存，同步全市场 DuckDB，并补全老缓存的十年历史；周末/节假日自动回退到上一交易日。",
    )
    market_clicked = False
    if clicked:
        try:
            previous_latest = data.get_latest_trade_date()
        except Exception:
            previous_latest = None
        bar = st.progress(0.0, text="正在确定目标交易日…")
        status = st.empty()

        def _cb(done: int, total: int, symbol: str, adjust: str, stage: str) -> None:
            frac = (float(done) / float(total)) if total else 0.0
            if symbol == "-":
                text = stage
            else:
                text = "正在更新 %s（%s，%d/%d）· %s" % (
                    labels.display_label(symbol), adjust, int(done), int(total), stage,
                )
            bar.progress(min(max(frac, 0.0), 1.0), text=text)
            status.caption(text)

        try:
            result = update_data.update_all(progress_callback=_cb, sync_duckdb=True)
        except Exception as exc:  # noqa: BLE001 - show the failure instead of a traceback
            bar.empty()
            status.empty()
            st.session_state["bulk_update_flash"] = {
                "level": "error",
                "text": "一键更新失败：%s: %s" % (type(exc).__name__, exc),
            }
            st.rerun()
        bar.progress(0.90, text="自选股与 DuckDB 更新完成，正在留存大盘/板块快照…")
        status.caption(
            "正在抓取全市场快照与行业排名（并发失败会自动串行重试，通常 5–60 秒）…"
        )
        summary = result.get("summary") or {}
        target = str(result.get("target_date") or "-")
        effective = str(result.get("latest_available") or target)
        delayed = bool(result.get("delayed"))
        session_note = str(result.get("session_note") or "")
        level = "success" if summary.get("all_aligned") and not delayed else "warning"
        if summary.get("all_aligned") and not delayed:
            text = "所有股票数据已更新至 %s（更新 %d 个视图，新增 %d 根 bar）。" % (
                effective, int(summary.get("updated_views") or 0),
                int(summary.get("added_rows") or 0),
            )
        else:
            text = "%s 目标交易日 %s；当前最新可用 %s。" % (
                str(summary.get("brief") or "更新未完全对齐"), target, effective,
            )
        error_classes = summary.get("error_classes") or {}
        rate_limited = int(error_classes.get("rate_limited") or 0)
        delisted = int(error_classes.get("delisted_or_no_data") or 0)
        other = int(error_classes.get("other") or 0)
        if rate_limited or delisted or other:
            text += " 分类：成功 %d 只、接口限流 %d 只、退市或无数据 %d 只、其他失败 %d 只。" % (
                int(summary.get("success") or 0),
                rate_limited,
                delisted,
                other,
            )
        if summary.get("resumed_views") or summary.get("skipped_resume_views"):
            text += " 断点续传：跳过已成功视图 %d 个。" % int(
                summary.get("skipped_resume_views") or 0
            )
        if delayed:
            text += " ⚠️ 数据源尚未生成今日数据，当前最新可用为 %s。" % effective
        elif session_note:
            text += " " + session_note
        data.invalidate_latest_trade_date()
        try:
            effective_date = date.fromisoformat(effective)
            old_auto_start = LONG_HISTORY_START if previous_latest else None
            new_start = LONG_HISTORY_START
            stale_days = {previous_latest, target}
            # Widgets are created later on this page; setting state before they
            # exist makes the next rerun open on the newly completed session.
            for key in (
                "data_end", "data_as_of", "bt_end", "bt_as_of", "risk_as_of",
                "pf_as_of",
            ):
                if (
                    key not in st.session_state
                    or st.session_state.get(key) in stale_days
                    or previous_latest is None
                ):
                    st.session_state[key] = effective_date
            if (
                "data_start" not in st.session_state
                or st.session_state.get("data_start") == old_auto_start
            ):
                st.session_state["data_start"] = new_start
            if st.session_state.get("bt_start") == old_auto_start:
                st.session_state["bt_start"] = new_start
        except ValueError:
            pass
        try:
            ledger = portfolio.load()
            if ledger.get("positions"):
                portfolio.record_equity(ledger, as_of=effective)
                portfolio.save(ledger)
                text += " 已记录持仓净值（%s）。" % effective
        except Exception as exc:  # noqa: BLE001 - equity history is secondary
            text += " 持仓净值未记录：%s。" % exc
        paths = result.get("report_paths") or {}
        if paths.get("markdown"):
            text += " 报告：%s" % paths["markdown"]
        try:
            history = market_history.record_today()
        except Exception as exc:  # noqa: BLE001 - a snapshot failure must not lose the update result
            history = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        if history.get("ok"):
            text += " 大盘/板块快照已留存：%s。" % history["path"]
        else:
            text += " 大盘/板块快照未留存（已记日志）：%s。" % history.get(
                "error", "未知原因"
            )
            if level == "success":
                level = "warning"
        bar.progress(0.92, text="正在补全十年历史缓存…")
        status.caption("正在遍历 data/cache 老缓存，从 DuckDB 补齐 2016-10-31 至今…")

        def _one_click_backfill_progress(code: str, done: int, total: int, state: str) -> None:
            frac = (float(done) / float(total)) if total else 0.0
            label = "成功" if state == "success" else "失败"
            bar.progress(
                min(max(0.90 + 0.10 * frac, 0.0), 1.0),
                text="十年缓存 %s（%d/%d，上一只%s）" % (code, int(done), int(total), label),
            )
            status.caption("当前：%s；已完成 %d/%d。" % (code, int(done), int(total)))

        try:
            backfill = backfill_history.backfill_all(progress=_one_click_backfill_progress)
        except Exception as exc:  # noqa: BLE001 - the first two stages already succeeded
            text += " 十年缓存补全失败：%s: %s。" % (type(exc).__name__, exc)
            if level == "success":
                level = "warning"
        else:
            ok_count = int(backfill.get("success_count") or 0)
            failed_rows = backfill.get("failed") or []
            limited_count = sum(
                1 for row in failed_rows
                if _classify_backfill_failure(row.get("error")) == "limited"
            )
            system_count = len(failed_rows) - limited_count
            text += " 十年缓存：成功 %d 只，受限失败 %d 只，其他失败 %d 只。" % (
                ok_count, limited_count, system_count,
            )
            st.session_state["backfill_history_flash"] = {
                "level": "success" if not failed_rows else "warning",
                "text": "补全完成：成功 %d 只；受限失败 %d 只；其他失败 %d 只；耗时 %.2f 秒。" % (
                    ok_count, limited_count, system_count,
                    float(backfill.get("elapsed_seconds") or 0.0),
                ),
                "result": backfill,
            }
            if failed_rows and level == "success":
                level = "warning"
        st.session_state["bulk_update_flash"] = {"level": level, "text": text}
        st.rerun()
    if flash:
        level = str(flash.get("level") or "success")
        text = str(flash.get("text") or "")
        if level == "error":
            st.error(text)
        elif level == "warning":
            st.warning(text)
        else:
            st.success(text)
        st.caption("实盘开关保持关闭；本操作只更新本地 data/cache，不下单、不接券商。")

    with st.expander("高级：单独执行某一项", expanded=False):
        st.caption("日常只需要上面的主按钮；下面两个入口用于排障，或只补某一段。")
        market_clicked = st.button(
            "单独更新全市场 DuckDB 底座",
            key="market_duckdb_sync_btn",
            help="强制拉取官方全市场 10 日增量 dump；若官方仍滞后，自动用流动性前 1000 只日线补齐缺失交易日。",
        )
        _backfill_history_panel()
    if market_clicked:
        st.subheader("全市场 DuckDB 底座增量同步")
        st.caption(
            "先下载官方全市场 10 日增量 dump 并合并；如果官方仍未生成最新交易日，"
            "自动改用流动性前 1000 只 A 股的日线补齐，绝不把旧日期当成最新。"
        )
        bar = st.progress(0.0, text="正在检查全市场底座日期…")
        status = st.empty()

        def _mkt_cb(stage: str, done: int, total: int) -> None:
            frac = (float(done) / float(total)) if total else 0.0
            bar.progress(min(max(frac, 0.0), 1.0), text="%s（%d/%d）" % (stage, done, total))
            status.caption("%s（%d/%d）" % (stage, done, total))

        try:
            result = market_dump.sync_incremental(progress=_mkt_cb)
        except Exception as exc:  # noqa: BLE001 - show the failure instead of a traceback
            bar.empty()
            status.empty()
            st.error("全市场底座同步失败：%s: %s" % (type(exc).__name__, exc))
        else:
            bar.progress(1.0, text="全市场底座同步完成")
            status.empty()
            before = result.get("before") or "—"
            after = result.get("after") or "—"
            expected = result.get("expected") or "—"
            dump_error = str(result.get("dump_error") or "")
            fallback = result.get("fallback") or {}
            if result.get("already_latest"):
                st.info(
                    "本地 A 股底座已是预期最新交易日 %s（%s → %s），无需重复下载。"
                    % (expected, before, after)
                )
            elif result.get("ok"):
                text = "全市场底座已更新：%s → %s（预期 %s）。" % (before, after, expected)
                if fallback.get("rows"):
                    text += " 官方 dump 不足，已用流动性前 %d 只补齐 %d 行。" % (
                        int(fallback.get("symbols") or 0), int(fallback.get("rows") or 0),
                    )
                st.success(text)
            else:
                text = "全市场底座仍缺数据：%s → %s（预期 %s）。" % (before, after, expected)
                if dump_error:
                    text += " 官方 dump：%s。" % dump_error
                if fallback:
                    text += " 兜底：请求 %d 只，成功写入 %d 行，失败 %d 只。" % (
                        int(fallback.get("symbols") or 0), int(fallback.get("rows") or 0),
                        int(fallback.get("error_count") or 0),
                    )
                st.warning(text)
            st.caption(
                "本次只写 data/market.duckdb，不写 PIT CSV、不生成订单、不接券商；"
                "雷达下一次扫描会直接读取这个底座。"
            )
    st.divider()


def _v84_update_panel() -> None:
    from workbench.ui import research_tasks

    with st.expander("后台增量更新（仅自选股日线缓存）", expanded=True):
        st.caption("预演只读本地数据、不联网。应用只更新已有的自选股 CSV，不改 DuckDB、持仓、市场留存与十年补全。"
                   "先抓取并校验，再按标的提交；个别视图失败时，已提交视图不会被算作失败重跑。")
        left, right = st.columns(2)
        if left.button("预演更新范围", key="v84_update_preview"):
            try:
                research_tasks.submit("v84_preview", "data.update-preview", {"mode": "watchlist"}, timeout_s=120)
                st.session_state.pop("v84_preview_receipt", None)
            except Exception as exc:
                st.error("无法提交预演：%s" % exc)
        allow = right.checkbox("允许联网并增量写入自选股缓存", key="v84_update_allow")
        if right.button("提交后台更新", key="v84_update_submit", disabled=not allow):
            try:
                research_tasks.submit("v84_apply", "data.update", {"mode": "watchlist", "allow_network": True},
                                      timeout_s=1800)
                st.session_state.pop("v84_apply_receipt", None)
            except Exception as exc:
                st.error("无法提交后台更新：%s" % exc)
        for key, handler in (("v84_preview", "data.update-preview"), ("v84_apply", "data.update")):
            with st.container():
                st.markdown("**%s**" % ("预演任务" if key == "v84_preview" else "联网更新任务"))
                delivery = research_tasks.panel(key, handler)
                if delivery is not None:
                    task_id, response = delivery
                    st.session_state[key + "_receipt"] = response.get("result") or {}
                    research_tasks.consume(key, task_id)
                receipt = st.session_state.get(key + "_receipt") or {}
                if not receipt:
                    continue
                counts = receipt.get("counts") or {}
                if key == "v84_preview":
                    st.caption("目标交易日：%s；缓存视图 %d，通过预检 %d，跳过 %d。未改写任何行情。" % (
                        receipt.get("target_date") or "未确认", counts.get("views", 0),
                        counts.get("ready", 0), counts.get("skipped", 0)))
                else:
                    status = receipt.get("status")
                    show = st.success if status == "committed" else st.warning
                    show("批次 %s · %s；目标 %s；已替换 %d 个视图。" % (
                        receipt.get("run_id") or "—", {"committed": "完成", "partial": "部分完成",
                        "failed": "失败", "cancelled": "已取消"}.get(status, status or "未确认"),
                        receipt.get("target_date") or "—", len(receipt.get("committed_views") or [])))
                    if receipt.get("fatal"):
                        st.warning(receipt["fatal"])
                    if receipt.get("journal"):
                        st.caption("批次记录：%s" % receipt["journal"])
                    issues = [view for view in receipt.get("views") or []
                              if view.get("status") in {"failed", "quarantined", "incomplete"}]
                    if issues:
                        st.caption("以下显示前 20 个未更新视图；批次记录保留各项结果。")
                        st.dataframe([{name: view.get(name) for name in ("label", "status", "reason")}
                                      for view in issues[:20]], hide_index=True)
                if counts:
                    st.json(counts, expanded=False)


def _classify_backfill_failure(error: Any) -> str:
    """Split data-source limitations from genuine code/system failures."""
    return backfill_history.classify_failure(error)


def _backfill_history_panel() -> None:
    """V5.1: one-click ten-year history backfill for every old CSV cache."""
    st.subheader("一键补全十年历史缓存")
    st.caption(
        "遍历 data/cache 下所有老的 qfq/none CSV：A 股股票优先从本地 "
        "market.duckdb 取 2016-10-31 至今，只补最新缺失 bar；ETF/LOF 走外部源。"
        "旧缓存行优先保留、按日期去重；单只失败只记录原因，不影响其他股票。"
        "全程只写本地缓存，不下单、不接券商。"
    )
    flash = st.session_state.pop("backfill_history_flash", None)
    if flash:
        level = str(flash.get("level") or "success")
        text = str(flash.get("text") or "")
        if level == "error":
            st.error(text)
        else:
            st.success(text)
        result = flash.get("result") or {}
        failed = result.get("failed") or []
        success = result.get("success") or []
        if failed:
            limited = [
                row for row in failed
                if _classify_backfill_failure(row.get("error")) == "limited"
            ]
            system = [
                row for row in failed
                if _classify_backfill_failure(row.get("error")) == "system"
            ]
            st.warning(
                "失败分类：受限失败 %d 只（数据源限制，非系统 Bug）；"
                "其他失败 %d 只（需排查）。未补全的股票保留原缓存，不写残缺数据。"
                % (len(limited), len(system))
            )
            with st.expander("失败 %d 只（按类别）" % len(failed), expanded=True):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "代码": row.get("symbol"),
                            "类别": (
                                "受限失败（数据源限制）"
                                if _classify_backfill_failure(row.get("error")) == "limited"
                                else "其他失败（需排查）"
                            ),
                            "原因": row.get("error"),
                        }
                        for row in failed
                    ]),
                    hide_index=True,
                    use_container_width=True,
                )
        if success:
            with st.expander("成功 %d 只（窗口与状态）" % len(success), expanded=False):
                rows = []
                for row in success:
                    window = row.get("window")
                    if isinstance(window, dict):
                        start_text = str(window.get("start") or "")
                        end_text = str(window.get("end") or "")
                    elif isinstance(window, (list, tuple)) and len(window) >= 2:
                        start_text, end_text = str(window[0]), str(window[1])
                    else:
                        start_text, end_text = "", ""
                    rows.append({
                        "代码": row.get("symbol"),
                        "名称": row.get("name"),
                        "状态": row.get("status"),
                        "起始": start_text,
                        "结束": end_text,
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("实盘开关保持关闭；补全结果只用于本地研究，不构成交易指令。")

    if st.button("一键补全十年历史缓存", type="primary", key="backfill_history_btn"):
        try:
            total_guess = len(backfill_history.cache_symbols())
        except Exception:
            total_guess = 0
        bar = st.progress(0.0, text="准备补全 %d 只老缓存…" % total_guess)
        current = st.empty()

        def _backfill_progress(code: str, done: int, total: int, state: str) -> None:
            frac = (float(done) / float(total)) if total else 0.0
            label = "成功" if state == "success" else "失败"
            bar.progress(
                min(max(frac, 0.0), 1.0),
                text="正在处理 %s（%d/%d，上一只%s）" % (code, int(done), int(total), label),
            )
            current.caption("当前：%s；已完成 %d/%d。" % (code, int(done), int(total)))

        try:
            result = backfill_history.backfill_all(progress=_backfill_progress)
        except Exception as exc:  # noqa: BLE001 - visible failure, never silent
            bar.empty()
            current.empty()
            st.error("一键补全失败：%s: %s" % (type(exc).__name__, exc))
            st.divider()
            return
        bar.empty()
        current.empty()
        ok_count = int(result.get("success_count") or 0)
        fail_count = int(result.get("failed_count") or 0)
        failed_rows = result.get("failed") or []
        limited_count = sum(
            1 for row in failed_rows
            if _classify_backfill_failure(row.get("error")) == "limited"
        )
        system_count = int(fail_count) - limited_count
        level = "success" if fail_count == 0 else "warning"
        if fail_count:
            text = (
                "补全完成：成功 %d 只；受限失败 %d 只（数据源限制，非系统 Bug）；"
                "其他失败 %d 只（需排查）；耗时 %.2f 秒。"
                % (ok_count, limited_count, system_count, float(result.get("elapsed_seconds") or 0.0))
            )
            text += " 失败明细见下方分类汇总；未补全的股票保留原缓存，不写入残缺数据。"
        else:
            text = "补全完成：成功 %d 只，失败 0 只，耗时 %.2f 秒。" % (
                ok_count, float(result.get("elapsed_seconds") or 0.0),
            )
        st.session_state["backfill_history_flash"] = {
            "level": level,
            "text": text,
            "result": result,
        }
        st.rerun()
    st.divider()


def _hithink_status_badge() -> None:
    """Top-of-page green badge when a local official API key is configured."""
    try:
        status = local_secrets.hithink_status()
    except Exception:  # noqa: BLE001 - a broken secrets file must not break the page
        return
    if status.get("configured"):
        st.success("✅ 官方 API 已激活")
        saved_at = str(status.get("saved_at") or "")
        if saved_at:
            st.caption("官方 API Key 保存于本机（不回显），保存时间：%s。" % saved_at)


def _hithink_api_panel() -> None:
    """V2.4: local password field for the official Tonghuashun API key."""
    if st.session_state.pop("hithink_reset_input", False):
        st.session_state["hithink_api_key_input"] = ""
    flash = st.session_state.pop("hithink_flash", None)
    try:
        status = local_secrets.hithink_status()
    except Exception as exc:  # noqa: BLE001 - surface a corrupt secrets file
        st.error("无法读取本机官方 API 配置：%s" % exc)
        return
    configured = bool(status.get("configured"))
    with st.expander("⚙️ 配置官方数据源 API", expanded=bool(flash) or not configured):
        st.caption(
            "同花顺官方 API 是最高优先级（Priority 1）。Key 只写入本机 "
            "config/local_secrets.json，不写入代码、日志、缓存或绿色包；界面不回显。"
            "未配置或验证失败时自动跳过，现有腾讯 → 新浪 → Baostock 容灾链不受影响。"
        )
        if configured:
            st.caption(
                "当前状态：已保存（不回显）。保存时间：%s。"
                % (str(status.get("saved_at") or "未知"))
            )
        else:
            st.info("尚未配置官方 API Key；当前拉取会从腾讯源开始。")
        if isinstance(flash, dict):
            level = str(flash.get("level") or "success")
            text = str(flash.get("text") or "")
            if level == "error":
                st.error(text)
            elif level == "warning":
                st.warning(text)
            else:
                st.success(text)

        raw = st.text_input(
            "请输入同花顺金融数据 API Key",
            type="password",
            key="hithink_api_key_input",
            placeholder="粘贴 Key 后点击下方“保存并测试连接”",
            help="密码模式输入；只保存在本机，不进入源码、日志、缓存或分发包。",
        )
        c1, c2 = st.columns([1, 1])
        save_clicked = c1.button(
            "保存并测试连接", key="hithink_save_btn", type="primary"
        )
        clear_clicked = c2.button(
            "清除本机 Key", key="hithink_clear_btn", disabled=not configured
        )

        if save_clicked:
            key = str(raw or "").strip()
            if not key:
                st.warning("请先粘贴同花顺金融数据 API Key。")
            else:
                try:
                    with st.spinner("正在调用同花顺官方接口验证 Key（dry-run，不下单）…"):
                        result = hithink_fetcher.test_connection(api_key=key, record=True)
                except Exception as exc:  # noqa: BLE001 - connection boundary
                    result = {"ok": False, "error": str(exc)}
                if not result.get("ok"):
                    st.error("连接失败：%s" % (result.get("error") or "未知错误"))
                    st.caption("验证未通过，Key 未保存；如果此前已有 Key，旧 Key 保持不变。")
                else:
                    try:
                        local_secrets.save_hithink_api_key(key)
                    except Exception as exc:  # noqa: BLE001 - filesystem boundary
                        st.error("连接成功，但 Key 保存失败：%s" % exc)
                    else:
                        st.session_state["hithink_flash"] = {
                            "level": "success",
                            "text": (
                                "✅ 官方 API 已激活：%s 最近 %s..%s，%d 行，request_id=%s。"
                                "Key 仅保存在本机，未写入代码、缓存或报告。"
                                % (
                                    result.get("symbol") or "600519",
                                    result.get("first") or "",
                                    result.get("last") or "",
                                    int(result.get("rows") or 0),
                                    result.get("request_id") or "无",
                                )
                            ),
                        }
                        st.session_state["hithink_reset_input"] = True
                        st.rerun()

        if clear_clicked:
            try:
                local_secrets.clear_hithink_api_key()
                fetchers.health_reset("daily", "hithink")
            except Exception as exc:  # noqa: BLE001 - filesystem boundary
                st.error("清除本机 Key 失败：%s" % exc)
            else:
                st.session_state["hithink_flash"] = {
                    "level": "warning",
                    "text": "已清除本机官方 API Key；后续拉取会自动跳过官方源并回退到腾讯 → 新浪 → Baostock → AkShare。",
                }
                st.session_state["hithink_reset_input"] = True
                st.rerun()

        st.caption(
            "官方接口请求头：X-api-key；日线统一为 date/open/high/low/close/volume(手)/amount(元)。"
            "本页只做连接验证，不调用回测执行器、不产生订单。"
        )


def _data_source_health_panel() -> None:
    """V2.4: show the failover pool, official API state, latency and current hit."""
    with st.expander("数据源健康面板（多源容灾 · V2.4）", expanded=False):
        try:
            cfg = fetchers.load_config()
            snap = fetchers.health_snapshot()
        except Exception as exc:  # noqa: BLE001 - a broken config must be visible
            st.error("无法读取数据源配置或健康状态：%s" % exc)
            return
        states = snap.get("sources") if isinstance(snap.get("sources"), dict) else {}
        rows = []
        for kind, kind_label in (("daily", "日线"), ("amount", "成交额"), ("industry", "行业")):
            for item in cfg.get(kind) or []:
                name = str(item.get("name") or "")
                rec = (states.get(kind) or {}).get(name) or {}
                status = str(rec.get("status") or "未请求")
                rows.append({
                    "用途": kind_label,
                    "数据源": name,
                    "启用": "是" if item.get("enabled", True) else "否",
                    "最近状态": {"ok": "成功", "failed": "失败", "skipped": "跳过"}.get(status, status),
                    "耗时(ms)": int(rec.get("elapsed_ms") or 0),
                    "最近标的": rec.get("symbol", ""),
                    "成功/失败": "%s/%s" % (int(rec.get("success_count") or 0), int(rec.get("failure_count") or 0)),
                    "最近错误": str(rec.get("error") or "")[:120],
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        last = snap.get("last_success") if isinstance(snap.get("last_success"), dict) else {}
        try:
            official_on = local_secrets.has_hithink_api_key()
        except Exception:  # noqa: BLE001 - status is diagnostic only
            official_on = False
        st.caption(
            "当前命中：日线 %s；成交额 %s；行业 %s。优先级见 config/data_sources.yaml，"
            "超时按配置（官方API 8 秒，其他源 5 秒）。官方 API：%s。"
            % (last.get("daily") or "尚未请求", last.get("amount") or "尚未请求",
               last.get("industry") or "尚未请求",
               "已激活（无 Key 时自动跳过）" if official_on else "未配置（自动跳过）")
        )
        try:
            from workbench.core.fetchers.config import logging_paths
            error_dir, _health = logging_paths()
            logs = sorted(error_dir.glob("*.log")) if error_dir.is_dir() else []
        except Exception:  # noqa: BLE001 - diagnostics must not break the page
            logs = []
        if logs:
            latest = logs[-1]
            tail = "\n".join(latest.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
            st.caption("最近失败日志：%s（只显示末尾 8 行）" % latest)
            st.code(tail or "（空）", language="text")
        else:
            st.caption("暂无数据源失败日志。")


def _temp_cache_panel() -> None:
    """V5.3: inspect and purge 7-day temporary radar caches."""
    with st.expander("临时雷达缓存（7 天自动清理 · V5.3）", expanded=False):
        flash = st.session_state.pop("temp_cache_flash", None)
        if flash:
            st.success(flash)
        rows = []
        total_bytes = 0
        try:
            for meta_path in sorted(data.CACHE_DIR.glob("*_d1_*_meta.json")):
                try:
                    payload = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(payload, dict) or not payload.get("temporary_radar"):
                    continue
                csv_path = meta_path.with_name(
                    meta_path.name.replace("_meta.json", ".csv")
                )
                size = 0
                for p in (meta_path, csv_path):
                    if p.exists():
                        size += p.stat().st_size
                total_bytes += size
                rows.append(
                    {
                        "代码": payload.get("symbol") or meta_path.name[:6],
                        "最近交易日": payload.get("last_bar") or payload.get("last_date") or "-",
                        "写入时间": payload.get("saved_at") or payload.get("updated_at") or "-",
                        "大小(KB)": round(size / 1024.0, 1),
                    }
                )
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            st.error("扫描临时缓存失败：%s: %s" % (type(exc).__name__, exc))
            return
        c1, c2 = st.columns(2)
        c1.metric("临时雷达缓存", "%d 项" % len(rows))
        c2.metric("占用", "%.1f KB" % (total_bytes / 1024.0))
        st.caption(
            "雷达“加入自选/带入风控”会写入自选列表；只有未完成交接的缓存标记"
            " temporary_radar，超过 7 天由本面板或后台清理；自选股与 initial_cache 永不删除。"
        )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if st.button("立即清理过期临时缓存", key="temp_cache_cleanup_btn"):
            try:
                report = cache_guard.cleanup_temp_cache()
            except Exception as exc:  # noqa: BLE001 - visible failure only
                st.error("清理失败：%s: %s" % (type(exc).__name__, exc))
                return
            st.session_state["temp_cache_flash"] = (
                "清理完成：扫描 %d 项，删除 %d 项，保留 %d 项，释放 %.1f KB。"
                % (
                    int(report.get("scanned") or 0),
                    int(report.get("deleted") or 0),
                    int(report.get("kept") or 0),
                    float(report.get("bytes_freed") or 0) / 1024.0,
                )
            )
            st.rerun()


def _database_maintenance_panel() -> None:
    """V5.1: CHECKPOINT / VACUUM / ANALYZE with lock-friendly feedback."""
    with st.expander("数据库维护（DuckDB 瘦身 · V5.1）", expanded=False):
        flash = st.session_state.pop("db_maintenance_flash", None)
        if flash:
            level = str(flash.get("level") or "success")
            text = str(flash.get("text") or "")
            if level == "error":
                st.error(text)
            elif level == "warning":
                st.warning(text)
            else:
                st.success(text)
        try:
            stats = market_dump.db_stats()
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            st.error("无法读取数据库统计：%s: %s" % (type(exc).__name__, exc))
            return
        db_mb = float(stats.get("size_mb") or 0.0)
        wal_mb = float(stats.get("wal_bytes") or 0) / 1024.0 / 1024.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("数据库大小", "%.1f MB" % db_mb)
        c2.metric("日线行数", "{:,}".format(int(stats.get("rows") or 0)))
        c3.metric("股票数", "{:,}".format(int(stats.get("symbols") or 0)))
        c4.metric("WAL", "%.2f MB" % wal_mb)
        st.caption(
            "数据范围：%s → %s。每日增量入库后会自动 CHECKPOINT；"
            "DuckDB 的 VACUUM 不回收文件块，深度瘦身会先 VACUUM + ANALYZE，"
            "再紧凑重建文件。会短暂锁表，若正被其他页面读取会返回友好提示，不会崩溃。"
            % (stats.get("first_date") or "-", stats.get("last_date") or "-")
        )
        try:
            dump_mb = market_dump.dump_dir_bytes() / 1024.0 / 1024.0
        except Exception:  # noqa: BLE001 - diagnostics only
            dump_mb = 0.0
        try:
            free_gb = market_dump.free_bytes() / 1024.0 ** 3
            st.caption("磁盘剩余：%.1f GB（每次下载前会自动检查余量，不够会直接拒绝而不是写满盘）。"
                       % free_gb)
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
        if dump_mb > 0.05:
            st.caption(
                "下载缓存：%.1f MB（合并入库后会自动删除；失败残留可手动清理，不会影响已入库数据）。"
                % dump_mb
            )
            if st.button("🧹 清理下载缓存", key="market_dump_clean_btn"):
                try:
                    from workbench.core import market_dump as _md
                    cleaned = _md.cleanup_downloaded_dumps(
                        keep={_md.KINDS["adjustment-factors"]["filename"]},
                    )
                except Exception as exc:  # noqa: BLE001 - never crash the page
                    st.error("清理失败：%s: %s" % (type(exc).__name__, exc))
                else:
                    st.success(
                        "已清理 %d 个文件，释放 %.1f MB。"
                        % (int(cleaned.get("files") or 0), float(cleaned.get("bytes") or 0) / 1024.0 / 1024.0)
                    )
        b1, b2 = st.columns(2)
        if b1.button("执行 CHECKPOINT（清理 WAL）", key="db_checkpoint_btn"):
            try:
                r = market_dump.checkpoint()
            except market_dump.DatabaseBusyError:
                st.warning("当前数据库正被占用，请稍后再试")
                return
            except Exception as exc:  # noqa: BLE001 - visible failure only
                st.error("CHECKPOINT 失败：%s: %s" % (type(exc).__name__, exc))
                return
            before_mb = float(r.get("wal_bytes_before") or 0) / 1024.0 / 1024.0
            after_mb = float(r.get("wal_bytes_after") or 0) / 1024.0 / 1024.0
            st.session_state["db_maintenance_flash"] = {
                "level": "success",
                "text": "CHECKPOINT 完成：WAL %.2f MB → %.2f MB。" % (before_mb, after_mb),
            }
            st.rerun()
        if b2.button("数据库深度瘦身（VACUUM + ANALYZE + 紧凑重建）", type="primary", key="db_vacuum_btn"):
            with st.spinner("正在执行 VACUUM + ANALYZE 并紧凑重建数据库（会短暂锁表）…"):
                try:
                    r = market_dump.deep_shrink_database()
                except market_dump.DatabaseBusyError:
                    st.warning("当前数据库正被占用，请稍后再试")
                    return
                except Exception as exc:  # noqa: BLE001 - visible failure only
                    st.error("数据库瘦身失败：%s: %s" % (type(exc).__name__, exc))
                    return
            before_mb = float(r.get("before_bytes") or 0) / 1024.0 / 1024.0
            after_mb = float(r.get("after_bytes") or 0) / 1024.0 / 1024.0
            saved_mb = float(r.get("saved_bytes") or 0) / 1024.0 / 1024.0
            st.session_state["db_maintenance_flash"] = {
                "level": "success",
                "text": "深度瘦身完成：%.1f MB → %.1f MB，释放 %.1f MB，耗时 %d ms。%s"
                        % (before_mb, after_mb, saved_mb, int(r.get("elapsed_ms") or 0),
                           "（已紧凑重建）" if r.get("compacted") else "（无需重建）"),
            }
            st.rerun()
        st.caption("维护操作只影响本地 data/market.duckdb，不下单、不接券商。")


def _add_symbol_panel() -> None:
    """Top of the data page: fetch one symbol through the V2.3 multi-source pool."""
    flash = st.session_state.pop("add_symbol_flash", None)
    if flash:
        level = flash.get("level", "success")
        text = str(flash.get("text") or "")
        if level == "warning":
            st.warning(text)
        elif level == "error":
            st.error(text)
        else:
            st.success(text)
    st.subheader("添加新股票")
    st.caption(
        "输入 6 位代码即可。后台按 config/data_sources.yaml 的优先级依次尝试"
        "%s；成交额按搜狐 → AkShare → 东财兜底。"
        "全部失败只报错，拒绝写入残缺数据，不用合成数据兜底。"
        % ("官方API → 腾讯 → 新浪 → Baostock → AkShare"
           if local_secrets.has_hithink_api_key()
           else "腾讯 → 新浪 → Baostock → AkShare")
    )
    c1, c2, c3 = st.columns([3, 1, 1])
    raw = c1.text_input(
        "股票代码", placeholder="输入代码，如 600519", key="add_symbol_code",
        help="支持 600519 / sh600519 / 600519.SH；成功后会加入自选列表和所有页面的下拉框。",
    )
    force = c2.checkbox(
        "强制刷新", key="add_symbol_force", value=False,
        help="勾选后忽略已有缓存，重新走多源拉取；失败会回滚，不破坏旧数据。",
    )
    clicked = c3.button("拉取并加入列表", key="add_symbol_btn", type="primary")
    if clicked:
        if not str(raw or "").strip():
            st.warning("请先输入 6 位股票代码，例如 600519。")
        else:
            try:
                with st.spinner("正在按优先级尝试多数据源，并做 PIT/sha/成交额审计…"):
                    out = add_symbol.add_symbol(raw, force=bool(force))
                symbol = out["symbol"]
                raw_name = out.get("name") or data.symbol_name(symbol, "qfq") or ""
                # Never force a bare code over ticker_meta: a local DuckDB
                # materialisation can return name == symbol, which used to render
                # "[金融行业] 000776 - 000776".
                name = raw_name if raw_name and raw_name != symbol else None
                label = labels.display_label(symbol, name)
                # V5.3.1: caching a symbol is not the same as joining the
                # watchlist.  The data page used to stop after writing the
                # CSV/meta pair, so the symbol appeared as an "extra" cache but
                # was never persisted to config/watchlist.txt.  Always write
                # the explicit watchlist here and surface any write failure.
                try:
                    data.add_to_watchlist(symbol)
                except Exception as exc:  # noqa: BLE001 - cache succeeded, tell the user
                    st.session_state["add_symbol_flash"] = {
                        "level": "error",
                        "text": "数据已写入缓存，但加入自选失败：%s" % exc,
                    }
                    st.rerun()
                st.session_state["data_symbol"] = label
                quality = str(out.get("quality") or "")
                sector_name = str(out.get("sector_name") or sector_classifier.UNCLASSIFIED)
                text = str(out.get("message") or "").strip()
                if not text:
                    text = "✅ 数据拉取成功（数据源：%s），已自动归类至：【%s】" % (
                        out.get("source_label") or out.get("source") or "未知", sector_name)
                text += " %s" % label
                if "已自动归类" not in text:
                    text += "，已自动归类至：【%s】" % sector_name
                if out.get("status") != "exists" and out.get("qfq") and out.get("none"):
                    text += "：qfq %d 行、none %d 行，均通过 PIT/sha/成交额审计。" % (
                        int(out["qfq"]["rows"]), int(out["none"]["rows"]))
                if sector_name == sector_classifier.UNCLASSIFIED:
                    text += " 分类接口全部失败或未匹配标准行业；数据已保存，可稍后运行 scripts/classify_all.py 重试。"
                if quality and quality != "可直接用":
                    text += " 注意：%s（历史不足 1 年或缺少成交额），只建议查看。" % quality
                text += " 已加入自选列表。"
                failed = out.get("failed_sources") or []
                is_warning = bool(failed) or bool(quality and quality != "可直接用") or sector_name == sector_classifier.UNCLASSIFIED
                st.session_state["add_symbol_flash"] = {
                    "level": "warning" if is_warning else "success",
                    "text": text,
                }
                st.rerun()
            except add_symbol.AddSymbolError as exc:
                st.error("拉取失败：%s" % exc)
                attempts = (exc.result or {}).get("attempts") or []
                if attempts:
                    lines = []
                    for item in attempts:
                        lines.append(
                            "[%s] %s %s | %sms | %s" % (
                                item.get("kind", ""), item.get("source", ""),
                                "OK" if item.get("ok") else ("SKIP" if item.get("skipped") else "FAIL"),
                                item.get("elapsed_ms", ""), item.get("error") or item.get("note") or "",
                            )
                        )
                    with st.expander("完整错误日志（全部数据源尝试记录）", expanded=True):
                        st.code("\n".join(lines), language="text")
                st.caption("未写入任何残缺数据；旧缓存保持不变。")
            except Exception as exc:  # noqa: BLE001 - unexpected errors should stay visible
                st.error("拉取失败：%s" % exc)
                st.caption("未写入任何残缺数据；旧缓存保持不变。")
    st.divider()


@st.dialog("确认删除自选股")
def _confirm_remove_symbol(symbol: str, name: str) -> None:
    """Remove one symbol from the watchlist; never touches historical cache."""
    st.warning("确定把 %s %s 从自选列表移除？" % (symbol, name))
    st.caption(
        "只会从 config/tags.yaml、config/watchlist.txt 与隐藏列表移除，"
        "data/cache 下的历史 qfq/none 文件保留，不删除；重新拉取即可恢复。"
    )
    c1, c2 = st.columns(2)
    if c1.button("确认删除", type="primary", key="confirm_remove_%s" % symbol, use_container_width=True):
        removed_data = False
        removed_tags = False
        try:
            removed_data = data.remove_from_watchlist(symbol)
            removed_tags = tags.remove_symbol(symbol)
        except Exception as exc:  # noqa: BLE001
            st.error("删除失败：%s" % exc)
            return
        st.session_state.pop("data_symbol", None)
        st.session_state["data_remove_flash"] = {
            "level": "success" if (removed_data or removed_tags) else "warning",
            "message": "已从自选移除 %s %s（下拉框/雷达已同步，缓存保留）。" % (symbol, name),
        }
        st.rerun()
    if c2.button("取消", key="cancel_remove_%s" % symbol, use_container_width=True):
        st.rerun()


def _sector_snapshot_monitor_alert() -> None:
    """V6.11.4: warn only when the rolling mapped-sector miss rate is too high."""
    try:
        result = sector_monitor.status()
    except Exception:  # noqa: BLE001 - monitoring must never block a page
        return
    line = sector_monitor.summary_line(result)
    if line:
        st.warning(line)


def page_data() -> None:
    st.header("数据 · Point-in-Time 快照与审计")
    _sector_snapshot_monitor_alert()
    remove_flash = st.session_state.pop("data_remove_flash", None)
    if remove_flash:
        if remove_flash.get("level") == "warning":
            st.warning(remove_flash.get("message"))
        else:
            st.success(remove_flash.get("message"))
    _hithink_status_badge()
    _hithink_api_panel()
    _v84_update_panel()
    from sqlite3 import Error as TaskStorageError
    from workbench.core.task_manager import TaskManagerError
    from workbench.ui import research_tasks

    st.caption("以下是旧版兼容入口，不享有后台增量批次的回滚与恢复回执。不要与后台更新并行运行。")
    try:
        update_running = research_tasks.is_active("v84_apply")
    except (OSError, TaskStorageError, TaskManagerError) as exc:
        st.warning("无法确认后台更新状态，暂不执行旧版缓存维护：%s" % exc)
    else:
        if update_running:
            st.info("后台日线更新尚未结束，暂不执行旧版缓存维护。")
        else:
            _bulk_update_panel()
    _add_symbol_panel()
    _data_source_health_panel()
    _database_maintenance_panel()
    _temp_cache_panel()
    st.caption(
        "默认只读本地 data/cache，不触发网络请求；一键更新 / 一键补全等入口才会联网，失败即报错、不用合成数据兜底。"
    )
    symbol = _symbol_selector("data_symbol", label="快速切换（关注列表）")
    cached = data.list_symbols()
    known = [s for s in data.UI_WATCHLIST if s in cached]
    extra = [s for s in cached if s not in data.UI_WATCHLIST]
    missing = [s for s in data.UI_WATCHLIST if s not in cached]
    if missing:
        st.caption("关注列表中尚未缓存：%s；它们不会出现在下拉框中。" % "、".join(missing))
    extra_text = (
        "、".join(
            "%s %s" % (s, data.symbol_name(s, "qfq") or data.symbol_name(s, "none") or "")
            for s in extra
        ).strip()
        if extra else "无"
    )
    st.caption(
        "关注列表 %d 只，已缓存 %d 只；手动新增：%s。"
        % (len(data.UI_WATCHLIST), len(known), extra_text)
    )
    universe_rows = data.list_universe()
    if universe_rows:
        st.subheader("自选股板块归属")
        st.caption("删除只移出自选列表与标签，不删除历史缓存；删除后各页下拉框同步。")
        b1, b2 = st.columns([1, 3])
        refresh_sectors = b1.button(
            "🔄 刷新全量板块分类", key="refresh_all_sectors_btn",
            help="强制重查同花顺行业→本地配置→新浪→兜底，并静默写回 config/symbol_sector.json。",
        )
        b2.caption("分类缓存会静默写回 config/symbol_sector.json；ETF 按名称/代码规则归类，不联网。")
        if refresh_sectors:
            with st.spinner("正在按四级降级重查全部自选股板块…"):
                try:
                    refreshed = sector_classifier.get_sector_info_many(
                        [str(item["symbol"]) for item in universe_rows],
                        names={str(item["symbol"]): str(item.get("name") or "") for item in universe_rows},
                        refresh=True, allow_network=True, include_concepts=True, write=True,
                    )
                    st.session_state["sector_refresh_flash"] = (
                        "✅ 板块分类已刷新：%d 只；无空白分类。" % len(refreshed)
                    )
                except Exception as exc:  # noqa: BLE001 - keep the page usable
                    st.session_state["sector_refresh_flash"] = "⚠️ 刷新失败：%s" % exc
            st.rerun()
        sector_flash = st.session_state.pop("sector_refresh_flash", None)
        if sector_flash:
            (st.success if str(sector_flash).startswith("✅") else st.warning)(sector_flash)
        try:
            sector_info = {
                str(row.get("symbol")): row
                for row in sector_classifier.get_sector_info_many(
                    [str(item["symbol"]) for item in universe_rows],
                    names={str(item["symbol"]): str(item.get("name") or "") for item in universe_rows},
                    allow_network=True, include_concepts=False, write=True,
                )
            }
        except Exception:
            sector_info = {}
        data_widths = [0.75, 1.2, 1.05, 0.8, 1.45, 1.0, 0.75, 0.55]
        head = st.columns(data_widths)
        for col, title in zip(
            head, ["代码", "名称", "所属板块", "类型", "概念", "最新交易日", "缓存行数", "操作"]
        ):
            col.markdown("**%s**" % title)
        for item in universe_rows:
            sym = str(item["symbol"])
            name = item.get("name") or sym
            entry = sector_info.get(sym) or sector_classifier.symbol_entry(sym)
            cells = st.columns(data_widths)
            cells[0].write(sym)
            cells[1].write(name)
            cells[2].write(entry.get("display_sector") or entry.get("market_sector") or sector_classifier.FALLBACK_STOCK_SECTOR)
            cells[3].write(entry.get("asset_type") or "stock")
            cells[4].write(entry.get("concept") or "—")
            cells[5].write(item.get("last") or "—")
            cells[6].write(item.get("rows"))
            if cells[7].button("🗑️", key="del_watch_%s" % sym, help="从自选列表删除 %s（二次确认）" % sym):
                _confirm_remove_symbol(sym, name)
        st.caption(
            "“所属板块”绝不留空：个股按 同花顺行业 → 本地缓存 → 新浪 49 行业 → 综合行业 降级；"
            "ETF 按名称/代码归入 宽基/行业/跨境/避险/金融/其他ETF。配置见 config/symbol_sector.json。"
        )
    if not symbol:
        return
    # Initialize before the widgets: bulk update writes these keys, and mixing a
    # widget default with a session-state value makes Streamlit warn every run.
    default_start, latest_day = _default_date_range()
    if "data_start" not in st.session_state:
        st.session_state["data_start"] = default_start
    if "data_end" not in st.session_state:
        st.session_state["data_end"] = latest_day
    if "data_as_of" not in st.session_state:
        st.session_state["data_as_of"] = st.session_state["data_end"]
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("开始日期", key="data_start")
    end = c2.date_input("结束日期", key="data_end")
    as_of = c3.date_input("决策日 as_of", key="data_as_of")
    adjust = data.preferred_adjust(symbol)
    try:
        snap = bar_reader.pit_snapshot(
            symbol, str(start), str(end), as_of=str(as_of), adjust=adjust
        )
    except Exception as exc:
        st.error("数据快照失败：%s" % exc)
        return
    audit = snap["audit"]
    span_days = (
        pd.Timestamp(audit["last_bar"]) - pd.Timestamp(audit["first_bar"])
    ).days if audit.get("first_bar") and audit.get("last_bar") else 0
    if audit["rows_returned"] < 200 or span_days < 365:
        st.warning(
            "该标的历史不足 1 年（%s 行，%s 天）：只能用于查看，不建议接入回测或风控。"
            % (audit["rows_returned"], span_days)
        )
    m = st.columns(4)
    m[0].metric(
        "PIT 严格",
        "PASS" if audit.get("pit_strict") else "FAIL",
        help="防作弊标记。False 说明该数据含有未来信息（如 qfq），不能用于严谨回测。",
    )
    m[1].metric("返回行数", audit["rows_returned"])
    m[2].metric(
        "覆盖率", "%.2f%%" % (float(audit["window_coverage"]) * 100.0),
        help="as_of 前有数据的交易日占请求窗口内交易日总数的比例。",
    )
    m[3].metric("最大缺口(日历日)", audit["max_calendar_gap_days"],
                 help="相邻两根 bar 之间最长的日历天数，通常来自长假。")
    m2 = st.columns(3)
    m2[0].metric("零成交日", audit["zero_volume_days"],
                 help="成交量为 0 的交易日；有量无额的旧缓存单独看成交额列。")
    m2[1].metric(
        "复权方式",
        (
            "QFQ*"
            if snap.get("qfq_equivalent")
            else str(audit.get("adjust") or snap.get("adjust") or "-").upper()
        ),
        help="QFQ = 前复权，价格连续但复权因子含未来分红信息；* = 腾讯无 qfqday，"
             "原始 K 线按 qfq-equivalent 处理。回测请使用 none。",
    )
    m2[2].metric(
        "成交额",
        "可用" if audit.get("amount_available") else "缺失",
        help="成交额来自 Sohu hisHq 实际成交额；qfq 缓存均已核对，旧 none 缓存可能缺失。",
    )
    st.caption(
        "PIT 严格是防作弊标记：数据页默认展示 qfq，复权因子含未来分红信息，所以这里通常是 FAIL；"
        "回测页读取 none 缓存，那里才是严格 PIT。"
    )
    st.markdown("**data_ref**")
    st.code(snap["data_ref"], language="text")
    st.caption(
        "覆盖率 = as_of 前数据 / 请求窗口内缓存行数；as_of 前的数据时间占比。"
        " data_ref 的结束日已收敛到 min(as_of, end)，避免回测越过决策日。"
        " 数据页优先展示 qfq（前复权，价格连续）；回测页仍使用 none（未复权，严格 PIT）。"
        " PIT 指标只校验 bar 日期不越界；qfq 复权因子含未来分红信息，不能据此认为 qfq 可直接回测。"
    )
    left, right = st.columns([1.1, 1.0])
    with left:
        st.subheader("审计结果")
        rows = [
            ["价格源", snap.get("source")],
            ["名称", snap.get("name")],
            ["复权方式", snap.get("adjust")],
            ["qfq_equivalent", snap.get("qfq_equivalent")],
            ["复权说明", snap.get("adjust_note")],
            ["成交额状态", snap.get("amount_status")],
            ["成交额源", snap.get("amount_source") or "-"],
            ["成交额覆盖率", audit.get("amount_coverage")],
            ["零成交额日", audit.get("zero_amount_days")],
            ["as_of", audit.get("as_of")],
            ["请求窗口", " → ".join(audit.get("requested_window", []))],
            ["ref 窗口", " → ".join(audit.get("ref_window", []))],
            ["首根 / 末根", "%s / %s" % (audit.get("first_bar"), audit.get("last_bar"))],
            ["前视行数", audit.get("lookahead_rows")],
            ["PIT 通过（日期）", audit.get("pit_ok")],
            ["PIT 严格（可用于回测）", audit.get("pit_strict")],
            ["复权前视风险", audit.get("adjustment_lookahead")],
            ["frame_sha1_10", audit.get("frame_sha1_10")],
            ["缓存行数", audit.get("cache_rows")],
        ]
        st.dataframe(
            pd.DataFrame([(k, str(v)) for k, v in rows], columns=["字段", "值"]),
            hide_index=True,
            width="stretch",
        )
        if audit.get("pit_ok") and audit.get("lookahead_rows") == 0:
            if audit.get("pit_strict"):
                st.success("PIT 审计通过：返回的每根 bar 都在 as_of 当日或之前，且可用于回测。")
            else:
                st.warning(
                    "bar 日期 PIT 通过，但 qfq 复权因子含未来分红信息，严格 PIT 不通过；"
                    "该序列只用于展示，回测请使用 none 缓存。"
                )
        else:
            st.error("PIT 审计不通过：请停止，不要继续回测。")
    with right:
        st.subheader("数据尾部")
        tail = pd.DataFrame(snap.get("tail", []))
        st.dataframe(tail, hide_index=True, width="stretch")
    try:
        bars = bar_reader.csv_bars(
            symbol, str(start), str(end), as_of=str(as_of), adjust=adjust
        )
        st.download_button(
            "下载快照 CSV",
            data=bars.to_csv(index=False).encode("utf-8-sig"),
            file_name="%s_pit.csv" % symbol,
            mime="text/csv",
        )
    except Exception as exc:
        st.error("读取行情失败：%s" % exc)
    _kline_panel(symbol, str(as_of))


def _kline_panel(symbol: str, as_of: str) -> None:
    """V6.6 D: local OHLC chart, DuckDB first then CSV, strictly as_of."""
    st.divider()
    st.subheader("📈 行情 K 线图")
    st.caption(
        "优先读取本地 DuckDB 不复权日线，未命中时回退 CSV PIT 缓存；"
        "所有 bar 严格截断到决策日 as_of，不展示未来数据。MA20/MA60 为简单移动平均。"
    )
    try:
        payload = kline_chart.build_kline_figure_payload(
            symbol, as_of, limit=260, adjust="none", windows=(20, 60)
        )
    except Exception as exc:  # noqa: BLE001 - chart must not break the data page
        st.error("K 线读取失败：%s" % exc)
        return
    if not payload.get("ok"):
        st.warning("K 线暂不可用：%s" % (payload.get("reason") or "无本地缓存/数据不足"))
        return
    source_label = "DuckDB" if payload.get("source") == "duckdb" else "CSV PIT 缓存"
    st.caption(
        "数据源：%s ｜ 区间：%s → %s ｜ 共 %s 根 ｜ as_of：%s"
        % (
            source_label,
            payload.get("first") or "-",
            payload.get("last") or "-",
            payload.get("count") or 0,
            payload.get("as_of") or as_of,
        )
    )
    if payload.get("reason"):
        st.info(str(payload.get("reason")))
    dates = list(payload.get("dates") or [])
    candles = list(payload.get("candles") or [])
    if not dates or not candles:
        st.warning("K 线暂不可用：本地没有合法 OHLC bar。")
        return
    ma = payload.get("ma") or {}
    volume = list(payload.get("volume") or [])
    colors = [
        "#ef4444" if float(c.get("close") or 0.0) >= float(c.get("open") or 0.0) else "#16a34a"
        for c in candles
    ]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.74, 0.26],
    )
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=[c.get("open") for c in candles],
            high=[c.get("high") for c in candles],
            low=[c.get("low") for c in candles],
            close=[c.get("close") for c in candles],
            name="OHLC",
            increasing_line_color="#ef4444",
            decreasing_line_color="#16a34a",
            increasing_fillcolor="#ef4444",
            decreasing_fillcolor="#16a34a",
        ),
        row=1, col=1,
    )
    for label, color in (("ma20", "#f59e0b"), ("ma60", "#3b82f6")):
        series = list(ma.get(label) or [])
        if series and any(v is not None for v in series):
            fig.add_trace(
                go.Scatter(
                    x=dates, y=series, mode="lines", name=label.upper(),
                    line=dict(color=color, width=1.4),
                    hovertemplate="%{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>",
                ),
                row=1, col=1,
            )
    fig.add_trace(
        go.Bar(
            x=dates, y=volume, name="成交量（股）", marker_color=colors,
            hovertemplate="%{x}<br>%{y:,.0f} 股<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.update_layout(
        height=620,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        dragmode="zoom",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        bargap=0.15,
    )
    fig.update_xaxes(
        rangeslider_visible=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="#94a3b8",
        row=1, col=1,
    )
    fig.update_xaxes(rangeslider_visible=False, row=2, col=1)
    fig.update_yaxes(title_text="价格（元）", row=1, col=1)
    fig.update_yaxes(title_text="成交量（股）", row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    st.caption("拖动图表框选可缩放，双击恢复；悬停显示十字光标与当日 OHLC/成交量。")


PARAM_COLORSCALE = [
    [0.00, "#b91c1c"],
    [0.25, "#f87171"],
    [0.50, "#fef3c7"],
    [0.75, "#86efac"],
    [1.00, "#15803d"],
]


def _param_heatmap(
    rows: List[Dict[str, Any]],
    field: str,
    title: str,
    percent: bool,
    *,
    x_title: str = "标准差倍数",
    y_title: str = "布林带窗口（日）",
    x_tick: str = "%.2f",
) -> go.Figure:
    """Heatmap with exact value labels; red = low, green = high within this scan."""
    periods = sorted({int(r["bb_window"]) for r in rows})
    ks = sorted({float(r["bb_k"]) for r in rows})
    dense = len(periods) * len(ks) > 30
    lookup = {(int(r["bb_window"]), float(r["bb_k"])): r for r in rows}
    z: List[List[Optional[float]]] = []
    text: List[List[str]] = []
    weak_z: List[List[Optional[float]]] = []
    weak_text: List[List[str]] = []
    values: List[float] = []
    for p in periods:
        zrow: List[Optional[float]] = []
        trow: List[str] = []
        wrow: List[Optional[float]] = []
        wtext: List[str] = []
        for k in ks:
            row = lookup.get((p, k), {})
            value = row.get(field)
            weak = row.get("statistical_power") is False
            if value is None:
                zrow.append(None)
                trow.append("—")
                wrow.append(None)
                wtext.append("")
            else:
                value = round(float(value), 4 if percent else 2)
                zrow.append(value)
                values.append(value)
                label = ("%+.2f%%" % (value * 100.0)) if percent else ("%.2f" % value)
                trow.append(label)
                if weak:
                    wrow.append(1.0)
                    wtext.append("统计力不足")
                else:
                    wrow.append(None)
                    wtext.append("")
        z.append(zrow)
        text.append(trow)
        weak_z.append(wrow)
        weak_text.append(wtext)
    fig = go.Figure()
    if not values:
        fig.add_annotation(text="没有可用的扫描结果", showarrow=False)
        fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        return fig
    lo, hi = min(values), max(values)
    if hi <= lo:
        pad = max(abs(hi) * 0.1, 0.001)
        lo, hi = lo - pad, hi + pad
    hover_prefix = "%s %%{y} · %s %%{x:.2f}<br>" % (y_title, x_title)
    fig.add_trace(
        go.Heatmap(
            z=z,
            x=ks,
            y=periods,
            colorscale=PARAM_COLORSCALE,
            zmin=lo,
            zmax=hi,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 8 if dense else 11},
            hoverongaps=False,
            colorbar={"title": title, "tickformat": ".1%" if percent else ".2f"},
            hovertemplate=(
                hover_prefix
                + title
                + " %{text}<extra></extra>"
            ),
        )
    )
    if any(cell is not None for row in weak_z for cell in row):
        fig.add_trace(
            go.Heatmap(
                z=weak_z,
                x=ks,
                y=periods,
                colorscale=[[0.0, "#6b7280"], [1.0, "#6b7280"]],
                zmin=0.0,
                zmax=1.0,
                text=weak_text,
                texttemplate="%{text}",
                textfont={"size": 7 if dense else 9, "color": "#f9fafb"},
                showscale=False,
                hoverongaps=False,
                hovertemplate=(
                    "窗口 %{y} 日 · 倍数 %{x:.2f}<br>"
                    "交易次数 < 5 笔，统计力不足<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        title={"text": title, "x": 0.02},
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=ks,
        ticktext=[x_tick % k for k in ks],
    )
    fig.update_yaxes(
        tickmode="array",
        tickvals=periods,
        ticktext=[str(p) for p in periods],
        autorange="reversed",
    )
    return fig


def _scan_signature(
    symbol: str,
    start: date,
    end: date,
    as_of: date,
    spec: Dict[str, Any],
    cost_bps: float,
    t_plus_1: bool,
    limit_filter: bool,
    initial_cash: float,
    position_pct: float,
) -> str:
    return json.dumps(
        {
            "symbol": symbol,
            "start": str(start),
            "end": str(end),
            "as_of": str(as_of),
            "spec": spec,
            "cost_bps": float(cost_bps),
            "t_plus_1": bool(t_plus_1),
            "limit_filter": bool(limit_filter),
            "initial_cash": float(initial_cash),
            "position_pct": float(position_pct),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _walk_forward_panel(
    scan: Optional[Dict[str, Any]],
    *,
    empty_reason: str = "",
) -> None:
    """V6.10.3: explicit 7:3 sample-out panel under the 400-cell heatmap.

    Reuses scan["walk_forward"] (already computed by the scan engine); this
    panel never re-runs a backtest and never writes a run/cache file.
    """
    st.markdown("#### 📊 7:3 样本外验证（防过拟合）")
    st.caption(
        "直接复用本次扫描后台已算好的全周期夏普 Top3：前 70% bars 为样本内，"
        "后 30% bars 为样本外；样本外只在内存独立建仓，不参与参数挑选。"
    )
    if not isinstance(scan, dict) or not scan:
        st.warning(
            "统计力不足：%s；本次没有可展示的样本外夏普。请先完成参数扫描。"
            % (empty_reason or "参数扫描尚未完成")
        )
        return
    walk = scan.get("walk_forward") or {}
    items = [x for x in (walk.get("items") or []) if isinstance(x, dict)]
    if not items:
        note = str(walk.get("note") or "").strip()
        st.warning(
            "统计力不足：本次扫描没有同时满足“夏普可计算且交易次数 ≥ %d 笔”的参数组，"
            "未生成样本外验证。%s"
            % (param_scan.MIN_POWER_TRADES, note)
        )
        return

    labels = _scan_axis_labels(scan)
    table: List[Dict[str, Any]] = []
    severe: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        risk = param_scan.walk_forward_risk(item)
        row = {
            "排名": idx,
            labels["y"]: item.get("bb_window"),
            labels["x"]: "%.2f" % float(item.get("bb_k") or 0.0),
            "全周期夏普": _fmt_num(item.get("full_sharpe"), 3),
            "样本内夏普": _fmt_num(risk.get("in_sample_sharpe"), 3),
            "样本外夏普": _fmt_num(risk.get("out_sample_sharpe"), 3),
            "样本外−样本内": _fmt_num(risk.get("decay"), 3),
            "样本内笔数": risk.get("in_sample_trades"),
            "样本外笔数": risk.get("out_sample_trades"),
            "状态": risk.get("label"),
            "说明": risk.get("reason"),
        }
        table.append(row)
        if risk.get("severe"):
            severe.append({"idx": idx, "item": item, "risk": risk})
        elif risk.get("low_power"):
            weak.append({"idx": idx, "item": item, "risk": risk})

    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")

    for entry in severe:
        item = entry["item"]
        risk = entry["risk"]
        st.error(
            "⚠️ 存在严重的过拟合风险：Top%d 窗口 %s / %.2fσ，"
            "样本内夏普 %s，样本外夏普 %s，样本外−样本内 %s（下滑 %s）；%s。"
            % (
                entry["idx"], item.get("bb_window"), float(item.get("bb_k") or 0.0),
                _fmt_num(risk.get("in_sample_sharpe"), 3),
                _fmt_num(risk.get("out_sample_sharpe"), 3),
                _fmt_num(risk.get("decay"), 3),
                _fmt_num(risk.get("drop"), 3),
                risk.get("reason"),
            )
        )
    if weak:
        st.warning(
            "统计力不足：Top3 中有 %d 组的样本内或样本外交易少于 %d 笔（或夏普不可计算），"
            "这些组的样本外结论不能作为可交易证据。"
            % (len(weak), param_scan.MIN_POWER_TRADES)
        )
    if not severe and not weak:
        st.success("样本外验证通过：Top3 的样本外夏普均未转负，且样本内夏普下滑均未超过 0.5。")

    st.caption(
        "样本外−样本内 = 样本外夏普 − 样本内夏普（负值代表变差）。"
        "判定口径：样本外夏普 < 0，或样本内−样本外下滑 > 0.5（即样本外−样本内 < -0.5），"
        "标红为“存在严重的过拟合风险”。"
    )
    note = str(walk.get("note") or "").strip()
    if note:
        st.caption(note)


def _scan_strategy(spec: Dict[str, Any]) -> str:
    if str((spec or {}).get("type") or "") == "momentum_breakout":
        return param_scan.STRATEGY_MOMENTUM
    return param_scan.STRATEGY_BOLLINGER


def _scan_grid_size(strategy: str) -> int:
    if strategy == param_scan.STRATEGY_MOMENTUM:
        return len(param_scan.build_momentum_grid())
    return len(param_scan.build_grid())


def _scan_axis_labels(scan: Optional[Dict[str, Any]]) -> Dict[str, str]:
    labels = ((scan or {}).get("grid") or {}).get("labels") or {}
    x_label = str(labels.get("x") or "布林带标准差倍数")
    y_label = str(labels.get("y") or "布林带窗口")
    return {"x": x_label, "y": y_label, "x_tick": "%.0f" if "ADX" in x_label else "%.2f"}


def _fundamental_text(score: Any) -> str:
    try:
        if score is None:
            return "—"
        return "%.1f" % float(score)
    except (TypeError, ValueError):
        return "—"


def _fundamental_score_map(codes: Sequence[str]) -> Dict[str, Optional[float]]:
    """Cache-only fundamental score for the radar table (weekly refreshed).

    Deliberately read-only: the 1000-symbol market radar must never trigger a
    live financial-data fetch, so this only reads factor_engine local cache.
    """
    try:
        from workbench.core import factor_engine
        scores = factor_engine.scores_for(codes)
    except Exception:  # noqa: BLE001 - a missing cache must not block the radar
        return {}
    return {str(code): (info or {}).get("score") for code, info in scores.items()}


def _param_scan_panel(
    symbol: str,
    start: date,
    end: date,
    as_of: date,
    spec: Dict[str, Any],
    cost_bps: float,
    t_plus_1: bool,
    limit_filter: bool,
    initial_cash: float,
    position_pct: float,
    auto_run: bool = False,
) -> None:
    """Run and render the strategy robustness parameter scan."""
    strategy = _scan_strategy(spec)
    signature = _scan_signature(
        symbol, start, end, as_of, spec, cost_bps, t_plus_1,
        limit_filter, initial_cash, position_pct,
    )
    rsi_window = int(spec.get("rsi_window", 14))
    rsi_entry = float(spec.get("rsi_entry", 30.0))
    rsi_exit = float(spec.get("rsi_exit", 50.0))
    if strategy == param_scan.STRATEGY_MOMENTUM:
        st.caption(
            "动量突破：突破窗口 %s × ADX 阈值 %s，共 %d 组；"
            "固定 MA%d/MA%d、ADX 窗口 %d、ATR×%.1f 移动止损。"
            % (
                "/".join(str(x) for x in param_scan.MOMENTUM_PERIODS),
                "/".join("%.0f" % x for x in param_scan.ADX_THRESHOLDS),
                _scan_grid_size(strategy),
                int(spec.get("fast_ma", 20)), int(spec.get("slow_ma", 60)),
                int(spec.get("adx_window", 14)), float(spec.get("atr_stop_mult", 2.0)),
            )
        )
    else:
        st.caption(
            "固定 RSI(%d) 入场 %.1f / 出场 %.1f，扫描布林带窗口 %s × 标准差倍数 %s，共 %d 组。"
            % (
                rsi_window, rsi_entry, rsi_exit,
                "/".join(str(x) for x in param_scan.PERIODS),
                "/".join("%.2f" % x for x in param_scan.MULTIPLIERS),
                _scan_grid_size(strategy),
            )
        )
    st.caption(
        "每一组都复用同一次 PIT 快照、同一个 data_ref sha1 校验、同一套 T+1/一字板/成本/整手约束；"
        "不刷新数据、不写缓存、不把每一组都存成回测 run。"
    )
    existing_scan = st.session_state.get("bt_param_scan")
    needs_auto = bool(auto_run) and (
        not isinstance(existing_scan, dict)
        or existing_scan.get("signature") != signature
    )
    clicked = st.button(
        "参数稳健性扫描",
        key="bt_param_scan_run",
        help="强制跑 %d 组参数，检查策略是否只在某个特定参数下有效。" % _scan_grid_size(strategy),
    )
    if needs_auto or clicked:
        try:
            snap = bar_reader.pit_snapshot(symbol, str(start), str(end), as_of=str(as_of))
            audit = snap["audit"]
            if not audit.get("pit_ok") or not audit.get("pit_strict"):
                st.error("PIT 审计不通过（或不是严格 PIT），拒绝参数扫描。")
                return
            total_cells = _scan_grid_size(strategy)
            progress_bar = st.progress(0.0, text="已完成 0/%d 组回测" % total_cells)

            def _scan_progress(done: int, total: int) -> None:
                frac = (float(done) / float(total)) if total else 0.0
                progress_bar.progress(
                    min(max(frac, 0.0), 1.0),
                    text="已完成 %d/%d 组回测" % (int(done), int(total)),
                )

            try:
                scan = param_scan.run_scan(
                    snap["data_ref"],
                    rsi_window=rsi_window,
                    rsi_entry=rsi_entry,
                    rsi_exit=rsi_exit,
                    cost_bps=float(cost_bps),
                    t_plus_1=bool(t_plus_1),
                    limit_filter=bool(limit_filter),
                    initial_cash=float(initial_cash),
                    position_pct=float(position_pct),
                    strategy=strategy,
                    adx_window=int(spec.get("adx_window", 14)),
                    fast_ma=int(spec.get("fast_ma", 20)),
                    slow_ma=int(spec.get("slow_ma", 60)),
                    progress=_scan_progress,
                )
            except Exception:
                progress_bar.empty()
                raise
            progress_bar.empty()
            scan["symbol"] = symbol
            scan["name"] = snap.get("name") or symbol
            scan["signature"] = signature
            scan["snapshot_audit"] = {
                "as_of": audit.get("as_of"),
                "pit_ok": audit.get("pit_ok"),
                "pit_strict": audit.get("pit_strict"),
                "first_bar": audit.get("first_bar"),
                "last_bar": audit.get("last_bar"),
                "rows": audit.get("rows_returned"),
                "frame_sha1_10": audit.get("frame_sha1_10"),
            }
            scan["robustness"] = param_scan.robustness_stats(scan)
            path = param_scan.save_scan(scan)
            scan["path"] = str(path)
            st.session_state["bt_param_scan"] = scan
            st.success("扫描完成：%d 组；scan_id=%s" % (len(scan["rows"]), scan["scan_id"]))
        except Exception as exc:
            st.error("参数扫描失败：%s" % exc)
            return

    scan = st.session_state.get("bt_param_scan")
    if not scan:
        st.info("点上面的按钮运行 %d 组参数；结果会显示年化收益与夏普热力图，并给出稳健性结论。" % _scan_grid_size(strategy))
        _walk_forward_panel(None, empty_reason="参数扫描尚未运行")
        return
    if scan.get("signature") != signature:
        st.info("当前回测参数或日期已改变，上次扫描结果已隐藏；请重新扫描。")
        _walk_forward_panel(None, empty_reason="参数或日期已改变，上次扫描结果已失效")
        return

    summary = scan.get("summary") or {}
    rows = scan.get("rows") or []
    labels = _scan_axis_labels(scan)
    sm = st.columns([1, 1, 1, 1.6])
    sm[0].metric(
        "正收益组合", "%s / %s" % (summary.get("positive_cells", "-"), summary.get("cells", "-")),
        help="本次扫描中，年化收益为正的组数；只看这一个数不够，还要看中位数和分布。",
    )
    sm[1].metric(
        "年化中位数", _fmt_pct(summary.get("median_annual")),
        help="本次扫描年化收益的中位数，比“最佳格”更能代表一般情况。",
    )
    sm[2].metric(
        "夏普中位数", _fmt_num(summary.get("median_sharpe")),
        help="本次扫描夏普的中位数；接近 0 或为负表示大多数参数都不划算。",
    )
    sm[3].metric(
        "年化区间",
        "%s ~ %s" % (_fmt_pct(summary.get("min_annual")), _fmt_pct(summary.get("max_annual"))),
        help="最小到最大的年化收益；区间很宽说明结果对参数很敏感。",
    )

    level = str(summary.get("level") or "-")
    text = str(summary.get("verdict") or "没有结论。")
    if level == "稳健":
        st.success("参数稳健性结论：%s" % text)
    elif level == "谨慎":
        st.warning("参数稳健性结论：%s" % text)
    elif level == "脆弱":
        st.error("参数稳健性结论：%s" % text)
    else:
        st.info("参数稳健性结论：%s" % text)
    robust = scan.get("robustness")
    if not isinstance(robust, dict) or not robust:
        robust = param_scan.robustness_stats(scan)
    if robust:
        st.markdown(
            "#### 参数稳健性统计  ·  结构：%s  ·  是否存在孤岛：%s"
            % (robust.get("structure") or "-", "是" if robust.get("island") else "否")
        )
        rc = st.columns([1, 1, 1, 1.4])
        rc[0].metric("正收益占比", "%.1f%%" % (float(robust.get("positive_ratio") or 0.0) * 100.0))
        rc[1].metric("中位数夏普", _fmt_num(robust.get("median_sharpe"), 3))
        rc[2].metric("中位数最大回撤", _fmt_pct(robust.get("median_max_drawdown")))
        rc[3].metric(
            "最佳格 vs 相邻中位",
            "%s / %s" % (
                _fmt_num((robust.get("best_cell") or {}).get("sharpe"), 3),
                _fmt_num(robust.get("best_neighbour_median_sharpe"), 3),
            ),
            help="最佳格夏普与它周围 8 个参数格中位夏普的对比；差距过大是孤岛信号。",
        )
        if not robust.get("usable"):
            st.error(str(robust.get("verdict") or "参数稳健性不足，策略不可用。"))
        elif robust.get("island"):
            st.warning(str(robust.get("verdict") or "疑似孤岛。"))
        else:
            st.success(str(robust.get("verdict") or "参数结构可用。"))
    for note in summary.get("notes") or []:
        st.caption("· " + str(note))
    st.caption(
        (
            "颜色按本次 %d 组相对高低着色：最低红、最高绿；请以格内数值与上方结论为准。"
            % len(rows)
        )
        + "扫描只代表这一个标的、这一段行情，不等于样本外有效。"
    )

    annual_fig = _param_heatmap(
        rows, "annual_return", "年化收益", percent=True,
        x_title=labels["x"], y_title=labels["y"], x_tick=labels["x_tick"],
    )
    sharpe_fig = _param_heatmap(
        rows, "sharpe", "夏普比率", percent=False,
        x_title=labels["x"], y_title=labels["y"], x_tick=labels["x_tick"],
    )
    if len(rows) > 30:
        # 10x10 网格在双栏里每格不足 50px，数字会重叠；宽扫描改为整行展示。
        st.plotly_chart(annual_fig, width="stretch", key="bt_param_heat_annual")
        st.plotly_chart(sharpe_fig, width="stretch", key="bt_param_heat_sharpe")
    else:
        h1, h2 = st.columns(2)
        with h1:
            st.plotly_chart(annual_fig, width="stretch", key="bt_param_heat_annual")
        with h2:
            st.plotly_chart(sharpe_fig, width="stretch", key="bt_param_heat_sharpe")

    weak_rows = [r for r in rows if r.get("statistical_power") is False]
    if weak_rows:
        st.caption(
            "灰色格 = 全周期交易次数 < 5 笔（统计力不足），不参与 Top3 样本外验证，也不能单独作为参数选择依据。"
        )

    _walk_forward_panel(scan)

    if len(rows) >= 400:
        st.info(
            "本次 20×20 极密扫描，请寻找连片发绿的【参数平原】，"
            "切勿迷恋单一红/绿点。"
        )

    with st.expander("查看 %d 组明细 / 下载 CSV" % len(rows), expanded=False):
        display = []
        for r in rows:
            display.append(
                {
                    labels["y"]: int(r["bb_window"]),
                    labels["x"]: "%.2f" % float(r["bb_k"]),
                    "年化": _fmt_pct(r.get("annual_return")),
                    "总收益": _fmt_pct(r.get("total_return")),
                    "夏普": _fmt_num(r.get("sharpe")),
                    "最大回撤": _fmt_pct(r.get("max_drawdown")),
                    "交易": int(r.get("trades") or 0),
                    "回合": int(r.get("round_trips") or 0),
                    "胜率": _fmt_pct(r.get("win_rate")),
                    "在场": _fmt_pct(r.get("exposure")),
                }
            )
        st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
        st.download_button(
            "下载扫描 CSV",
            data=param_scan.scan_csv(scan).encode("utf-8-sig"),
            file_name="param_scan_%s.csv" % scan.get("scan_id", "scan"),
            mime="text/csv",
            key="bt_param_scan_csv",
        )
        st.caption("data_ref：%s" % scan.get("data_ref", "-"))
        st.caption("扫描快照：%s" % json.dumps(scan.get("snapshot_audit") or {}, ensure_ascii=False))
        st.caption("扫描 JSON：%s" % scan.get("path", "-"))


def _evidence_save(kind: str, payload: Dict[str, Any], *, symbol: str = "", as_of: str = "",
                   note: str = "", key: str) -> None:
    """V7.6.0: one explicit button writes a research/execution record for the prompt."""
    if not st.button("📎 保存为 Prompt 证据", key=key,
                     help="写入 data/prompt_evidence.json；之后在 AI 诊股页可勾选引用，不改变任何交易状态。"):
        return
    try:
        record = prompt_evidence.save(kind, payload, symbol=symbol, as_of=as_of, note=note)
    except Exception as exc:  # noqa: BLE001 - saving must never crash the panel
        st.error("保存证据失败：%s: %s" % (type(exc).__name__, exc))
        return
    st.success("已保存：%s（%s）" % (record.get("label") or kind, record.get("saved_at") or ""))
    st.caption("在“AI 诊股”页勾选“把以上已保存证据写入 Prompt”，重新生成后生效。")


def page_alerts() -> None:
    st.subheader("预警规则 · 本地规则引擎")
    st.caption(
        "规则只存在本机 data/alerts.json，手动点“立即评估”才运行；不推送、不下单、不起后台线程。"
        "冷却时间用来避免同一条件在每次刷新时重复提醒。",
    )
    flash = st.session_state.pop("alert_flash", None)
    if flash:
        st.success("评估完成：%d 条规则命中。" % int(flash.get("count") or 0))
        for line in flash.get("lines") or []:
            st.write("- " + str(line))
    state = alerts.load()
    rules = state.get("rules") or []
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**新增规则**")
        with st.form("alert_add_form", clear_on_submit=True):
            symbol = st.text_input("标的代码", "600519", key="alert_symbol")
            kind = st.selectbox(
                "条件", list(alerts.RULE_KINDS), key="alert_kind",
                format_func=lambda key: alerts.RULE_KINDS[key],
            )
            threshold = st.number_input("阈值", 0.01, 10000.0, 10.0, 0.01, key="alert_threshold")
            cooldown_hours = st.number_input("冷却（小时）", 0.0, 720.0, 24.0, 1.0, key="alert_cooldown")
            note = st.text_input("备注（可空）", "", key="alert_note")
            submitted = st.form_submit_button("添加规则", type="primary")
        if submitted:
            try:
                rule = alerts.new_rule(
                    symbol, kind, float(threshold),
                    cooldown_minutes=int(float(cooldown_hours) * 60), note=note,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                alerts.add_rule(state, rule)
                alerts.save(state)
                st.success("已添加：%s %s" % (rule["symbol"], alerts.describe(rule)))
                st.rerun()
    with right:
        st.markdown("**规则管理**")
        if not rules:
            st.caption("还没有规则。先在左侧加一条。")
        else:
            rule_map = {rule.get("id"): rule for rule in rules}
            chosen = st.selectbox(
                "选择规则", list(rule_map), key="alert_pick",
                format_func=lambda rid: "%s · %s · %s" % (
                    rule_map[rid].get("symbol"), alerts.describe(rule_map[rid]),
                    "启用" if rule_map[rid].get("enabled", True) else "停用"),
            )
            picked = rule_map[chosen]
            c1, c2 = st.columns(2)
            if c1.button("停用" if picked.get("enabled", True) else "启用", key="alert_toggle"):
                alerts.toggle_rule(state, chosen, not picked.get("enabled", True))
                alerts.save(state)
                st.rerun()
            if c2.button("删除", key="alert_delete"):
                alerts.remove_rule(state, chosen)
                alerts.save(state)
                st.rerun()
        symbols = sorted({str(rule.get("symbol")) for rule in rules if rule.get("enabled", True)})
        if st.button("立即评估全部规则", type="primary", key="alert_run"):
            end = str(_default_date_range()[1])
            start = str(datetime.fromisoformat(end) - timedelta(days=200))[:10]
            bars_by_symbol = {}
            for symbol in symbols:
                try:
                    bars = bar_reader.market_bars(symbol, start, end, as_of=end)
                except Exception:  # noqa: BLE001
                    bars = None
                if bars is not None and len(bars):
                    bars_by_symbol[symbol] = bars
            if not bars_by_symbol:
                st.error("没有可用行情，无法评估。")
            else:
                outcome = alerts.evaluate_and_record(bars_by_symbol)
                events = outcome["events"]
                st.session_state["alert_flash"] = {
                    "count": len(events),
                    "lines": [event["message"] for event in events[:8]],
                }
                st.rerun()
    st.markdown("**当前规则**")
    st.dataframe(alerts.rules_frame(state), use_container_width=True, hide_index=True)
    st.markdown("**触发历史**")
    history = alerts.history_frame(state)
    if history.empty:
        st.caption("还没有触发记录。")
    else:
        st.dataframe(history.head(50), use_container_width=True, hide_index=True)
    st.caption(
        "口径：涨幅/跌幅用最近一根日线的 pct_chg；量比 = 当日成交量 / 前 20 日均量；"
        "回撤 = （60 日最高收盘 − 最新收盘）/ 60 日最高收盘。全部基于本地 none 复权日线。",
    )
    _history_records = history.head(5).to_dict("records") if not history.empty else []
    _evidence_save(
        "alerts",
        {
            "total": len(rules),
            "enabled": len(symbols),
            "symbols": symbols,
            "history_count": int(len(history)),
            "recent_events": _history_records,
        },
        note="本地预警规则与触发历史", key="alerts_save_evidence",
    )


def page_portfolio_lab() -> None:
    portfolio_config_page.render(
        latest_date=lambda: _default_date_range()[1], save_evidence=_evidence_save,
    )


LAB_VIEWS = (
    "单标的深度研究", "全市场海选回测", "WFA 穿越验证", "实验对比",
    "容量与冲击", "状态归因", "参数平台",
)


LAB_INPUT_KEYS = (
    "bt_symbol", "bt_start", "bt_end", "bt_as_of", "bt_initial_cash", "bt_signal_source", "bt_strategy",
    "bt_bbw", "bt_bbk", "bt_rsiw", "bt_rsie", "bt_rsix", "bt_use_trend_filter", "bt_use_volume_confirm",
    "bt_use_managed_exit", "bt_managed_atr_mult", "bt_managed_time_days", "bt_managed_partial",
    "bt_use_fee_model", "bt_cost_bps", "bt_position_pct", "bt_tplus1", "bt_limit_filter",
    "bt_trailing_stop", "bt_trailing_tp", "lab_sweep_limit", "lab_sweep_batch", "lab_wfa_symbol",
    "lab_wfa_mode", "lab_wfa_pool_pick", "lab_wfa_train", "lab_wfa_test", "lab_wfa_holdout",
    "lab_wfa_gap", "lab_wfa_grid", "lab_wfa_workers", "lab_wfa_budget", "lab_wfa_overfit", "lab_wfa_overfit_cells",
    "lab_wfa_cost_sensitivity", "lab_history_start", "lab_history_end",
) + tuple(
    f"{prefix}_{field}" for prefix in ("lab_sweep", "lab_wfa")
    for field in ("strategy", "start", "end", "as_of", "bbw", "bbk", "rsiw", "rsie", "rsix",
                  "bo", "adxw", "adxt", "fast", "slow")
)


def page_backtest() -> None:
    st.header("策略实验室 · 样本外验证与鲁棒性")
    st.caption("先用单标的回测验证想法；想看普适性就做海选，想检验样本外表现就做 WFA。右侧四项用来复核已有实验。")
    _handoff = st.session_state.pop("lab_handoff", None)
    _pending_view = st.session_state.pop("lab_pending_view", None)
    if _pending_view in LAB_VIEWS:
        st.session_state["lab_view"] = _pending_view
    if isinstance(_handoff, dict) and _handoff.get("kind") == "wfa":
        _handoff_symbol = str(_handoff.get("symbol") or "").strip()
        if _handoff_symbol:
            st.session_state["lab_wfa_symbol"] = _handoff_symbol
            st.session_state.setdefault("_lab_input_values", {})["lab_wfa_symbol"] = _handoff_symbol
        st.session_state["lab_wfa_handoff"] = dict(_handoff)
    _lab_verdict_bar()
    if "lab_view" not in st.session_state:
        st.session_state["lab_view"] = st.session_state.get("_lab_last_view", LAB_VIEWS[0])
    tabs = st.tabs(list(LAB_VIEWS), key="lab_view", on_change="rerun")
    panels = (
        _backtest_deep_body, _market_sweep_panel, _wfa_panel, _experiment_compare_panel,
        _capacity_panel, _regime_attribution_panel, _plateau_panel,
    )
    for label, tab, panel in zip(LAB_VIEWS, tabs, panels):
        if tab.open:
            st.session_state["_lab_last_view"] = label
            inputs = st.session_state.setdefault("_lab_input_values", {})
            # Restore only editable inputs, not button state or results.
            for key in LAB_INPUT_KEYS:
                if key in inputs and key not in st.session_state:
                    st.session_state[key] = inputs[key]
            with tab:
                panel()
            for key in LAB_INPUT_KEYS:
                if key in st.session_state:
                    inputs[key] = st.session_state[key]
    _system_selfcheck_panel()


def _plateau_panel() -> None:
    """V7.5.0: rank parameter cells by the quality of their neighbourhood."""
    st.caption(
        "单点夏普最高的格子常常是噪声。这里把每个格子与四周一格比较："
        "平台分 = 自身 40% + 邻域均值 60%；自身明显高于四周的“孤立尖峰”不推荐。",
    )
    scan_dir = Path("reports") / "param_scans"
    files = sorted(scan_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:30]
    if not files:
        st.info("还没有参数扫描记录。先在“全市场海选”或深度研究里跑一次参数扫描。")
        return
    labels = {}
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        labels[path] = "%s · %s · %s" % (
            payload.get("created_at") or path.stem,
            payload.get("symbol") or "—",
            payload.get("strategy") or payload.get("protocol") or "扫描",
        )
    if not labels:
        st.error("扫描文件都无法读取。")
        return
    chosen = st.selectbox(
        "选择扫描记录", list(labels), format_func=lambda path: labels[path], key="plateau_scan")
    try:
        payload = json.loads(Path(chosen).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.error("读取失败：%s" % exc)
        return
    rows = payload.get("rows") or []
    if not rows:
        st.warning("这份扫描没有网格结果。")
        return
    dims = [key for key in ("bb_window", "bb_k") if key in rows[0]]
    if len(dims) < 2:
        st.warning("扫描网格不是二维，暂不支持平台分析。")
        return
    min_trades = st.number_input("最少成交笔数", 0, 10000, 10, 1, key="plateau_min_trades")
    result = plateau.analyse(rows, dims=dims, metric="sharpe", min_trades=int(min_trades))
    recommended = result.get("recommended")
    if not recommended:
        st.warning("过滤后没有可用格子；把最少成交笔数调低。")
        return
    params_text = " · ".join("%s=%g" % (key, value) for key, value in recommended["params"].items())
    c1, c2, c3 = st.columns(3)
    c1.metric("推荐参数", params_text)
    c2.metric("平台分", "%.3f" % recommended["plateau_score"])
    c3.metric("自身 / 邻域", "%.3f / %s" % (
        recommended["metric"],
        "—" if recommended["neighbour_mean"] is None else "%.3f" % recommended["neighbour_mean"]))
    for line in plateau.summary_lines(result):
        st.write("- " + line)
    frame = plateau.to_frame(result)
    st.dataframe(frame.head(30), use_container_width=True, hide_index=True)
    try:
        pivot = frame.pivot_table(
            index=dims[0], columns=dims[1], values="平台分", aggfunc="mean").sort_index()
        st.plotly_chart(
            go.Figure(data=go.Heatmap(
                z=pivot.values, x=pivot.columns, y=pivot.index,
                colorscale="RdYlGn", colorbar={"title": "平台分"},
            )).update_layout(
                height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                xaxis_title=dims[1], yaxis_title=dims[0],
            ),
            width="stretch",
        )
    except Exception as exc:  # noqa: BLE001 - chart is optional
        st.caption("热力图绘制失败：%s" % exc)
    st.caption(
        "平台分只看全周期夏普网格，不含样本外；它的作用是排除“只有一格好”的脆弱参数，"
        "最终仍要过 WFA 和 7:3 两道样本外检查。",
    )
    _plateau_scan = Path(str(chosen)).name
    _evidence_save(
        "plateau",
        {
            "params": recommended.get("params") or {},
            "plateau_score": recommended.get("plateau_score"),
            "metric": recommended.get("metric"),
            "neighbour_mean": recommended.get("neighbour_mean"),
            "neighbours": recommended.get("neighbours"),
            "spikes": recommended.get("spikes"),
            "dims": dims,
            "min_trades": int(min_trades),
            "metric_name": "sharpe",
            "scan": _plateau_scan,
        },
        as_of="", note="参数平台推荐（%s）" % _plateau_scan, key="plateau_save_evidence",
    )


def _reconcile_panel() -> None:
    st.caption(
        "把券商导出的成交明细与本系统“持仓”页的模拟台账逐笔对齐："
        "看滑点、费用差和只在一边出现的成交。CSV 只在本地内存里解析，不上传。",
    )
    try:
        ledger = portfolio.load()
        trades = portfolio.trade_frame(ledger)
    except Exception as exc:  # noqa: BLE001
        st.error("读取模拟台账失败：%s" % exc)
        return
    simulated = reconcile.normalise_simulated(trades.to_dict("records")) if len(trades) else []
    st.caption("模拟台账：%d 笔成交。" % len(simulated))
    upload = st.file_uploader("券商成交 CSV（支持中文或英文表头）", type=["csv"], key="recon_upload")
    broker = []
    if upload is not None:
        for codec in ("utf-8-sig", "gbk"):
            try:
                upload.seek(0)
                frame = pd.read_csv(upload, encoding=codec)
                broker = reconcile.normalise_broker(frame)
                break
            except UnicodeDecodeError:
                continue
            except ValueError as exc:
                st.error(str(exc))
                return
    if not broker:
        st.info("上传一份券商成交 CSV 后开始对账。")
        st.caption("必要列：成交日期、证券代码、买卖标志、成交价格、成交数量；手续费可选。")
        return
    result = reconcile.reconcile(broker, simulated)
    stats = result["stats"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("匹配", "%d / %d" % (stats["matched_count"], stats["broker_count"]))
    c2.metric("加权不利滑点", "%s bp" % (
        "—" if stats["weighted_adverse_bps"] is None else "%.2f" % stats["weighted_adverse_bps"]))
    c3.metric("滑点金额", "%.0f 元" % stats["total_slippage_amount"])
    c4.metric("费用差", "%.2f 元" % stats["fee_diff"])
    for line in reconcile.summary_lines(result):
        st.write("- " + line)
    frame = reconcile.to_frame(result)
    if not frame.empty:
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button(
            "下载对账明细 CSV",
            data=frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="reconcile_fills.csv",
            mime="text/csv",
            key="recon_download",
        )
    if result["unmatched_broker"]:
        with st.expander("只在券商流水里出现（%d 笔）" % len(result["unmatched_broker"])):
            st.dataframe(pd.DataFrame(result["unmatched_broker"]), use_container_width=True, hide_index=True)
    if result["unmatched_simulated"]:
        with st.expander("只在模拟台账里出现（%d 笔）" % len(result["unmatched_simulated"])):
            st.dataframe(pd.DataFrame(result["unmatched_simulated"]), use_container_width=True, hide_index=True)
    st.caption(
        "不利滑点 = 券商成交价相对模拟价的偏差，买入为正表示买贵、卖出为正表示卖便宜；"
        "按成交金额加权。只做复盘，不据此改策略参数。",
    )
    _evidence_save(
        "reconcile",
        {
            "stats": stats,
            "broker_count": len(broker),
            "unmatched_broker": len(result.get("unmatched_broker") or []),
            "unmatched_simulated": len(result.get("unmatched_simulated") or []),
            "source": "券商成交 CSV + 模拟台账",
        },
        note="成交对账", key="recon_save_evidence",
    )


def _capacity_panel() -> None:
    """V7.5.0: how large a book before our own orders eat the edge."""
    st.caption(
        "平方根冲击模型：参与率 = 下单额 / 20 日平均成交额；冲击(bps) = 系数 × √参与率 × 10000。"
        "这是规划工具，不是收益承诺；毛收益由你填写，不是回测结论。"
    )
    symbol = _symbol_selector("cap_symbol")
    if not symbol:
        return
    c1, c2, c3 = st.columns(3)
    aum_wan = c1.number_input("本金（万元）", 10.0, 500000.0, 1000.0, 100.0, key="cap_aum_wan")
    gross_pct = c2.number_input("毛年化收益（%）", -50.0, 200.0, 20.0, 1.0, key="cap_gross_pct",
                                help="策略扣冲击前的年化收益；不知道就填保守值。")
    round_trips = c3.number_input("每年往返次数", 1.0, 250.0, 20.0, 1.0, key="cap_round_trips")
    c4, c5, c6 = st.columns(3)
    position_pct = c4.slider("单次仓位占本金", 0.05, 1.0, 1.0, 0.05, key="cap_position")
    window = c5.number_input("ADV 窗口（交易日）", 5, 120, 20, 5, key="cap_window")
    coeff = c6.number_input("冲击系数", 0.02, 0.30, 0.10, 0.01, key="cap_coeff",
                            help="平方根模型系数，0.10 偏保守；越大估算越悲观。")
    start, end = _default_date_range()
    try:
        bars = bar_reader.market_bars(symbol, str(start), str(end), as_of=str(end))
    except Exception as exc:  # noqa: BLE001 - the panel must not crash the page
        st.error("读取行情失败：%s" % exc)
        return
    if bars is None or len(bars) < max(20, int(window)):
        st.warning("本地行情不足（%s 根），无法估算流动性。" % (0 if bars is None else len(bars)))
        return
    gross = float(gross_pct) / 100.0
    result = capacity.capacity(
        bars, gross_return=gross, round_trips_per_year=float(round_trips),
        position_pct=float(position_pct), window=int(window), coeff=float(coeff),
    )
    current = capacity.estimate(
        bars, aum=float(aum_wan) * 1e4, position_pct=float(position_pct),
        round_trips_per_year=float(round_trips), gross_return=gross,
        window=int(window), coeff=float(coeff),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("20 日平均成交额", capacity.format_money(current["adv_amount"]))
    m2.metric("当前参与率", "%.3f%%" % (current["participation"] * 100),
              help="下单额 / ADV；超过 10% 时冲击估算不再可靠。")
    m3.metric("单边冲击", "%.1f bps" % current["impact_bps"])
    m4.metric("扣冲击后年化", "%.2f%%" % (current["net_return"] * 100),
              delta="%.2f%%" % ((current["net_return"] - gross) * 100))
    if current["too_large"]:
        st.error("当前本金的下单额已超过 ADV 的 10%，冲击模型失效；请降低本金或拆单。")
    st.metric("容量上限（净收益 ≥ %.1f%%）" % (result["min_net_return"] * 100),
              capacity.format_money(result["capacity_aum"]))
    st.caption(result["capacity_reason"] +
               "；口径：每年 %d 次往返、每次 %.0f%% 仓位、冲击系数 %.2f。"
               % (int(round_trips), position_pct * 100, coeff))
    table = capacity.to_frame(result)
    table["参与率"] = ["%.3f%%" % (v * 100) for v in table["参与率"]]
    table["年化拖累"] = ["%.2f%%" % (v * 100) for v in table["年化拖累"]]
    table["净收益"] = ["%.2f%%" % (v * 100) for v in table["净收益"]]
    table["冲击(bps)"] = ["%.1f" % v for v in table["冲击(bps)"]]
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ 导出容量表 CSV",
        data=capacity.to_frame(result).to_csv(index=False).encode("utf-8-sig"),
        file_name="capacity_%s.csv" % symbol, mime="text/csv", key="cap_csv",
    )
    st.caption(
        "读法：参与率越低，冲击估算越可信；当净收益降到你的最低要求以下，就说明这个本金规模已经不适合这只票。"
        "真实冲击还受盘口深度、拆单节奏和波动影响，本表只给量级判断。",
    )
    _evidence_save(
        "capacity",
        {
            "symbol": symbol,
            "adv_amount": current.get("adv_amount"),
            "participation": current.get("participation"),
            "impact_bps": current.get("impact_bps"),
            "annual_drag": current.get("annual_drag"),
            "net_return": current.get("net_return"),
            "gross_return": gross,
            "capacity_aum": result.get("capacity_aum"),
            "min_net_return": result.get("min_net_return"),
            "round_trips": result.get("round_trips_per_year"),
            "position_pct": result.get("position_pct"),
            "coeff": result.get("coeff"),
            "too_large": current.get("too_large"),
            "aum": current.get("aum"),
        },
        symbol=symbol, as_of=str(end), note="容量与冲击", key="cap_save_evidence",
    )


def _regime_attribution_panel() -> None:
    """V7.5.0: split a saved run's daily returns by the symbol's own trend state."""
    st.caption(
        "用本股自身的 MA200 与 200 日斜率划分牛 / 震荡 / 熊（标签前移一根，避免未来函数），"
        "再把已保存回测的每日净值收益按状态归类。预热期状态未知，单列出来，不硬塞进震荡。"
    )
    runs = experiments.scan_runs()
    if not runs:
        st.info("还没有已保存的回测记录；先在“单标的深度研究”里跑一次并保存。")
        return
    labels = {}
    for item in runs:
        row = experiments.normalise(item)
        labels[str(row.get("run_id"))] = "%s | %s %s | 夏普 %s" % (
            str(row.get("created_at") or "")[:16].replace("T", " "),
            row.get("symbol") or "-", row.get("name") or "",
            "-" if row.get("sharpe") is None else "%.2f" % row["sharpe"],
        )
    options = [str(item.get("run_id")) for item in runs]
    picked = st.selectbox("选择回测记录", options,
                          format_func=lambda key: labels.get(key, key),
                          key="regime_run")
    item = next((x for x in runs if str(x.get("run_id")) == picked), None)
    if item is None:
        return
    try:
        import json as _json
        payload = _json.loads(Path(str(item.get("_path"))).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.error("读取回测文件失败：%s" % exc)
        return
    equity_curve = payload.get("equity_curve") or []
    if len(equity_curve) < 10:
        st.warning("这份记录没有足够长的净值曲线，无法按状态归因。")
        return
    symbol = str(payload.get("manifest", {}).get("symbol") or item.get("symbol") or "")
    period = payload.get("manifest", {}).get("period") or {}
    first = str(period.get("first") or "")
    last = str(period.get("last") or "")
    try:
        bars = bar_reader.market_bars(symbol, first, last, as_of=last)
    except Exception as exc:  # noqa: BLE001
        st.error("读取 %s 行情失败：%s" % (symbol, exc))
        return
    result = regime_attribution.attribute(equity_curve, bars)
    if not result.get("rows"):
        st.warning(result.get("reason") or "没有可归因的数据。")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("已知状态天数", "%d 天" % result["known_days"])
    m2.metric("预热期（未知）", "%d 天" % result["unknown_days"])
    best = max(result["rows"], key=lambda row: row["excess"])
    worst = min(result["rows"], key=lambda row: row["excess"])
    m3.metric("超额最好 / 最差", "%s %+.2f%% / %s %+.2f%%" % (
        best["label"], best["excess"] * 100, worst["label"], worst["excess"] * 100))
    frame = regime_attribution.to_frame(result)
    for col in ("占比", "策略累计", "基准累计", "超额", "策略年化", "日胜率"):
        frame[col] = ["-" if v is None or v != v else "%.2f%%" % (float(v) * 100) for v in frame[col]]
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ 下载状态归因 CSV",
        frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="regime_%s_%s.csv" % (symbol or "run", last or "latest"),
        mime="text/csv",
        key="regime_download_csv",
        help="当前回测 %s；状态由本股 MA200 与 200 日斜率判定。" % (picked or "—"),
    )
    for line in regime_attribution.summary_lines(result):
        st.caption("· " + line)
    if any(not row.get("enough") for row in result["rows"]):
        st.warning("有状态的天数少于 5 天，那个状态的结论不可靠，只作观察。")
    st.caption(
        "口径：日收益按净值曲线计算；基准是同一只股票的日涨跌；状态由均线与斜率判定。"
        "归因只说明“在什么行情里赚/亏”，不证明策略能预测行情。",
    )
    _evidence_save(
        "regime",
        {
            "symbol": symbol,
            "run_id": picked,
            "known_days": result.get("known_days"),
            "unknown_days": result.get("unknown_days"),
            "best_label": best.get("label"),
            "best_excess": best.get("excess"),
            "worst_label": worst.get("label"),
            "worst_excess": worst.get("excess"),
            "period": [first, last],
        },
        symbol=symbol, as_of=last, note="状态归因（%s）" % Path(str(item.get("_path"))).name,
        key="regime_save_evidence",
    )


def _experiment_compare_panel() -> None:
    """V7.5.0: compare saved runs without pretending the calibers are equal."""
    st.caption(
        "从 reports/workbench_runs 读取已保存的回测，按同一口径并排比较。"
        "数据指纹、成本、区间或本金不同时会明确告警，收益差不能全归因于策略。"
    )
    runs = experiments.scan_runs()
    if not runs:
        st.info("还没有已保存的回测记录；先在“单标的深度研究”里跑一次并保存。")
        return
    labels: Dict[str, str] = {}
    for item in runs:
        row = experiments.normalise(item)
        labels[str(row.get("run_id"))] = "%s | %s %s | %s | 夏普 %s" % (
            str(row.get("created_at") or "")[:16].replace("T", " "),
            row.get("symbol") or "-", row.get("name") or "",
            row.get("strategy") or "-",
            "-" if row.get("sharpe") is None else "%.2f" % row["sharpe"],
        )
    options = [str(item.get("run_id")) for item in runs]
    picked = st.multiselect(
        "选择要对比的记录（默认最近 5 条）",
        options, default=options[:5], format_func=lambda key: labels.get(key, key),
        key="lab_compare_runs",
    )
    if not picked:
        st.caption("至少选择一条记录。")
        return
    base_key = st.selectbox(
        "基线（其它记录与它比较）", picked,
        format_func=lambda key: labels.get(key, key), key="lab_compare_base",
    )
    chosen = [item for item in runs if str(item.get("run_id")) in picked]
    chosen.sort(key=lambda item: picked.index(str(item.get("run_id"))))
    base_index = picked.index(base_key)
    result = experiments.compare(chosen, baseline_index=base_index)

    frame = experiments.display_frame(chosen)
    for col in ("年化收益", "累计收益", "最大回撤", "胜率"):
        if col in frame.columns:
            frame[col] = ["-" if v is None or v != v else "%.2f%%" % (float(v) * 100) for v in frame[col]]
    if "夏普" in frame.columns:
        frame["夏普"] = ["-" if v is None or v != v else "%.2f" % float(v) for v in frame["夏普"]]
    if "成本bps" in frame.columns:
        frame["成本bps"] = ["-" if v is None or v != v else "%.1f" % float(v) for v in frame["成本bps"]]
    st.dataframe(frame, use_container_width=True, hide_index=True)

    if result["comparable"]:
        st.success("选中记录口径一致（标的 / 策略 / 区间 / 成本 / 数据指纹 / 本金相同），差异可以归因于参数。")
    else:
        st.warning("口径不一致，指标差不能全归因于策略：")
        for line in result["warnings"]:
            st.caption("· " + line)

    st.markdown("**相对基线的差值**")
    delta_rows = []
    for entry in result["deltas"]:
        def _fmt(value, digits=2, pct=False):
            if value is None:
                return "-"
            return ("%+." + str(digits) + "f%%") % (value * 100) if pct else ("%+." + str(digits) + "f")   % value
        delta_rows.append({
            "记录": labels.get(str(entry.get("run_id")), str(entry.get("run_id"))),
            "同口径": "是" if entry.get("same_caliber") else "否",
            "夏普": _fmt(entry.get("sharpe")),
            "Δ夏普": _fmt(entry.get("sharpe_delta")),
            "年化收益": _fmt(entry.get("annual_return"), pct=True),
            "Δ年化": _fmt(entry.get("annual_return_delta"), pct=True),
            "最大回撤": _fmt(entry.get("max_drawdown"), pct=True),
            "Δ回撤": _fmt(entry.get("max_drawdown_delta"), pct=True),
            "胜率": _fmt(entry.get("win_rate"), pct=True),
            "Δ胜率": _fmt(entry.get("win_rate_delta"), pct=True),
            "笔数": "-" if entry.get("trades") is None else int(entry["trades"]),
        })
    if delta_rows:
        st.dataframe(pd.DataFrame(delta_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("只选了一条记录，没有可比较的差值。")

    with st.expander("参数差异（相对基线）", expanded=False):
        shown = False
        for entry in result["deltas"]:
            diff = result["config_diff"].get(str(entry.get("run_id"))) or {}
            if not diff:
                st.caption("%s：参数与基线完全相同。" % labels.get(str(entry.get("run_id")), "-"))
                continue
            shown = True
            st.markdown("**%s**" % labels.get(str(entry.get("run_id")), "-"))
            rows = [{"参数": key, "基线": value.get("baseline"), "本条": value.get("other")}
                    for key, value in diff.items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if not shown and not result["deltas"]:
            st.caption("没有可比较的参数差异。")

    export = experiments.to_frame(chosen).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ 导出对比表 CSV", data=export,
        file_name="experiment_compare.csv", mime="text/csv",
        key="lab_compare_csv",
    )
    _deltas = result.get("deltas") or []
    _best_delta = max(
        (entry for entry in _deltas if entry.get("sharpe_delta") is not None),
        key=lambda entry: float(entry["sharpe_delta"]), default=None,
    )
    _evidence_save(
        "experiments",
        {
            "count": len(chosen),
            "baseline": labels.get(base_key, base_key),
            "comparable": result.get("comparable"),
            "warnings": list(result.get("warnings") or []),
            "deltas": [{
                "run_id": entry.get("run_id"),
                "label": labels.get(str(entry.get("run_id")), str(entry.get("run_id"))),
                "same_caliber": entry.get("same_caliber"),
                "sharpe_delta": entry.get("sharpe_delta"),
                "annual_return_delta": entry.get("annual_return_delta"),
                "max_drawdown_delta": entry.get("max_drawdown_delta"),
            } for entry in _deltas],
            "best_delta": None if _best_delta is None else _best_delta.get("sharpe_delta"),
            "best_label": None if _best_delta is None else labels.get(
                str(_best_delta.get("run_id")), str(_best_delta.get("run_id"))),
        },
        note="实验对比（%d 条记录，基线 %s）" % (len(chosen), base_key),
        key="lab_compare_save_evidence",
    )


def _backtest_deep_body() -> None:
    st.caption(
        "信号在收盘后产生；下一交易日开盘价用于模拟撮合，按昨收与开盘判断涨跌停并执行配置的 T+1 和费用。日线不能证明竞价有足量成交，全天成交量仅作事后诊断。"
    )
    st.caption("数据：单票不复权日线快照；用同一份数据做体检和回测，不读取实时行情。")
    symbol = _symbol_selector("bt_symbol")
    if not symbol:
        return
    _stale_cache_warning(symbol)
    c1, c2, c3 = st.columns(3)
    default_start, latest_day = _default_date_range()
    if "bt_start" not in st.session_state:
        st.session_state["bt_start"] = default_start
    if "bt_end" not in st.session_state:
        st.session_state["bt_end"] = latest_day
    if "bt_as_of" not in st.session_state:
        st.session_state["bt_as_of"] = st.session_state["bt_end"]
    start = c1.date_input("开始日期", key="bt_start")
    end = c2.date_input("结束日期", key="bt_end")
    as_of = c3.date_input("决策日 as_of", key="bt_as_of")
    if (end - start).days > 365 * 5:
        st.warning(
            "⚠️ 长周期回测涵盖极端牛熊转换，请重点关注【分段收益】，"
            "谨防策略在特定行情下失效。"
        )
    initial_cash = st.number_input(
        "本金（元）", 10000.0, 100000000.0, 1000000.0, 10000.0,
        key="bt_initial_cash",
        help="只影响资金规模，不改变信号。默认 100 万。",
    )
    st.caption("先选股票、日期、本金就能跑；其它参数都在下面的“高级设置”里，默认值即可。")
    signal_source = st.selectbox(
        "信号来源",
        ["策略内置信号", "外部信号 CSV（实验性）"],
        index=0,
        key="bt_signal_source",
    )
    signal_cfg: Dict[str, Any] = {}
    spec: Dict[str, Any] = {}
    strategy_label = "布林带 + RSI 均值回归"
    ext_kind = ""
    ext_mode = ""
    ext_meta: Dict[str, Any] = {}
    if signal_source.startswith("外部"):
        csvs = signal_backtest.list_signal_csvs()
        if not csvs:
            st.error("reports/workbench_runs 下没有 *_signals.csv；请按 SIGNAL_BACKTEST_GUIDE.md 准备外部信号 CSV。")
            return
        labels = [x["label"] for x in csvs]
        pick = st.selectbox("外部信号 CSV 文件", labels, index=0, key="bt_signal_csv")
        chosen = csvs[labels.index(pick)]
        if chosen.get("error"):
            st.error("信号文件不可读：%s" % chosen["error"])
            return
        ext_meta = chosen["meta"]
        ext_kind = str(ext_meta.get("signal_kind") or "probability")
        if ext_meta.get("b_verdict"):
            st.caption(
                "B 基线：verdict=%s，OOS RankIC=%s；该文件是实验性预测信号，排序不是买卖指令。"
                % (ext_meta.get("b_verdict") or "-", _fmt_num(ext_meta.get("b_rank_ic"), 4))
            )
        else:
            st.caption(
                "外部信号：列=%s，类型=%s，区间=%s..%s，%d 行；本页只验证链路，不作收益结论。"
                % (ext_meta.get("signal_column") or "-", ext_kind, ext_meta.get("first_date"),
                   ext_meta.get("last_date"), int(ext_meta.get("rows") or 0))
            )
        if ext_kind == "discrete":
            ext_mode = st.radio(
                "信号组合方式",
                ["单标的（signal 直接触发）", "多标的（signal>0 前 N）"],
                horizontal=True,
                key="bt_signal_mode",
            )
        else:
            ext_mode = st.radio(
                "信号组合方式",
                ["单标的阈值", "多标的前 N"],
                horizontal=True,
                key="bt_signal_mode",
            )
        signal_cfg = {
            "csv_path": chosen["path"],
            "threshold": 0.0,
            "top_n": 1,
            "strategy_max_dd": 0.10,
            "max_total_loss_pct": 0.10,
            "symbols": ext_meta["symbols"],
        }
        if ext_kind == "discrete":
            signal_cfg["mode"] = "signal" if ext_mode.startswith("单标的") else "top_n"
        else:
            signal_cfg["mode"] = "threshold" if ext_mode == "单标的阈值" else "top_n"
        strategy_label = "外部信号 CSV（实验性）"
    else:
        strategy_label = st.selectbox(
            "策略",
            ["布林带 + RSI 均值回归", "动量突破策略", "买入持有"],
            index=0,
            key="bt_strategy",
        )
        if strategy_label.startswith("布林带"):
            spec = {"type": "bollinger_rsi"}
        elif strategy_label.startswith("动量"):
            spec = {
                "type": "momentum_breakout",
                "breakout_window": 20,
                "adx_window": 14,
                "adx_threshold": 25.0,
                "fast_ma": 20,
                "slow_ma": 60,
                "exit_mode": "managed",
                "atr_stop_mult": 2.0,
            }
        else:
            spec = {"type": "buy_and_hold"}

    trailing_stop_pct = 0.0
    trailing_tp_pct = 0.0
    with st.expander("高级设置（默认即可，不懂就别改）", expanded=False):
        if signal_source.startswith("外部"):
            if ext_kind == "discrete" and ext_mode.startswith("单标的"):
                st.caption("signal>0 买入或持有，signal<0 或 0 退出；只在后续开盘按规则模拟撮合。")
            elif ext_mode.endswith("前 N") or "前 N" in ext_mode:
                top_n = st.number_input(
                    "持仓前 N 名", 1, 10, 3, 1, key="bt_signal_topn",
                    help="按评分排序取前 N；rank 列存在时优先按 rank 升序。",
                )
                if int(top_n) >= len(ext_meta["symbols"]):
                    st.info(
                        "当前 CSV 只有 %d 只标的，前 N 已覆盖整个截面；组合会一直持有，"
                        "不会产生排名换仓（链路仍可跑）。" % len(ext_meta["symbols"])
                    )
                signal_cfg["top_n"] = int(top_n)
            else:
                if ext_kind == "probability":
                    threshold = st.number_input(
                        "prob_up 入场阈值", 0.01, 0.99, 0.55, 0.01,
                        key="bt_signal_threshold",
                        help="概率高于阈值才持仓；这是排序阈值，不是买卖指令。",
                    )
                else:
                    threshold = st.number_input(
                        "signal 入场阈值", -10.0, 10.0, 0.0, 0.1,
                        key="bt_signal_threshold",
                        help="评分高于阈值才持仓；这是排序阈值，不是买卖指令。",
                    )
                signal_cfg["threshold"] = float(threshold)
            q1, q2 = st.columns(2)
            signal_cfg["strategy_max_dd"] = float(q1.number_input(
                "策略历史最大回撤（第三闸输入）", 0.0, 1.0, 0.10, 0.01,
                key="bt_signal_maxdd",
                help="策略历史最大回撤。默认 10%，没有认证值就用它做保守假设。",
            ))
            signal_cfg["max_total_loss_pct"] = float(q2.number_input(
                "可容忍总亏损（第三闸）", 0.01, 0.50, 0.10, 0.01,
                key="bt_signal_maxtotal",
                help="第三闸：历史最大回撤 × 第一二闸建议买入金额占比不能超过这个数。",
            ))
            st.caption(
                "逐笔执行 20% 单笔仓位与 ATR(14)×2 的 1% 止损闸；第三闸用输入的历史回撤 × 第一二闸建议买入金额占比，缺失则 fail closed。"
            )
        elif strategy_label.startswith("布林带"):
            p1, p2, p3, p4, p5 = st.columns(5)
            bb_window = p1.number_input("布林带窗口", 5, 120, 20, key="bt_bbw")
            bb_k = p2.number_input("标准差倍数", 0.5, 4.0, 2.0, 0.1, key="bt_bbk")
            rsi_window = p3.number_input("RSI 窗口", 5, 60, 14, key="bt_rsiw")
            rsi_entry = p4.number_input("RSI 入场", 5, 50, 30, key="bt_rsie")
            rsi_exit = p5.number_input("RSI 出场", 50, 95, 50, key="bt_rsix")
            spec.update({
                "bb_window": int(bb_window),
                "bb_k": float(bb_k),
                "rsi_window": int(rsi_window),
                "rsi_entry": float(rsi_entry),
                "rsi_exit": float(rsi_exit),
            })
            st.markdown("**趋势过滤与量能确认（V6.11，可关闭做新旧对比）**")
            f1, f2 = st.columns(2)
            use_trend_filter = f1.checkbox(
                "趋势过滤（收盘 > MA200 或 MA200 斜率向上）",
                value=True, key="bt_use_trend_filter",
                help="关闭后回到旧逻辑：只要跌破布林下轨且 RSI<30 就允许买入。",
            )
            use_volume_confirm = f2.checkbox(
                "成交量确认（买入量 > 20 日均量 80%）",
                value=True, key="bt_use_volume_confirm",
                help="关闭后不再检查量能。",
            )
            st.markdown("**分批移动止损出场（V6.11，替代旧 RSI>50 全卖）**")
            use_managed_exit = st.checkbox(
                "启用新出场逻辑（RSI>60/中轨卖一半 + ATR 移动止损 + 时间止损）",
                value=True, key="bt_use_managed_exit",
                help="关闭后回到经典全卖：中轨或 RSI>50 一次清仓。新旧逻辑可在同一 PIT 快照上对比。",
            )
            e1, e2, e3 = st.columns(3)
            managed_atr_mult = e1.number_input(
                "ATR 移动止损倍数", 0.5, 5.0, 2.0, 0.1,
                key="bt_managed_atr_mult", disabled=not use_managed_exit,
                help="最高价回撤 ATR×该倍数清仓。",
            )
            managed_time_stop_days = e2.number_input(
                "时间止损（交易日）", 5, 120, 20, 1,
                key="bt_managed_time_days", disabled=not use_managed_exit,
            )
            managed_partial_fraction = e3.number_input(
                "分批止盈比例", 0.1, 0.9, 0.5, 0.1,
                key="bt_managed_partial", disabled=not use_managed_exit,
            )
            spec.update({
                "use_trend_filter": bool(use_trend_filter),
                "use_volume_confirm": bool(use_volume_confirm),
                "exit_mode": "managed" if use_managed_exit else "classic",
                "atr_stop_mult": float(managed_atr_mult),
                "time_stop_days": int(managed_time_stop_days),
                "time_stop_atr": 1.0,
                "partial_fraction": float(managed_partial_fraction),
            })
            st.caption(
                "新逻辑默认开启：趋势过滤 + 量能确认入场；RSI>60 或触及布林中轨先卖一半，"
                "剩余仓位按 ATR×%.1f 移动止损、跌破 MA200 或持仓超过 %d 天且浮盈不足 ATR×1.0 清仓。"
                % (float(managed_atr_mult), int(managed_time_stop_days))
            )
        st.markdown("**成交与成本（默认值就是研究口径）**")
        use_fee_model = st.checkbox(
            "使用真实 A 股税费模型（推荐）",
            value=True,
            key="bt_use_fee_model",
            help="佣金、印花税、过户费直接计入成交现金流；关闭后回退到旧版单边 bps 全包口径。",
        )
        active_fee_model = fees.default_fee_model() if use_fee_model else None
        if use_fee_model:
            st.caption(
                "当前成本模型：%s。单次回测与买入持有对照均按此模型计费；T+1 与一字板过滤不变。"
                % fees.fee_model_label()
            )
        else:
            st.caption("当前成本模型：旧版单边 bps 全包（不含印花税/过户费/最低佣金）。")
        c4, c5, c6, c7 = st.columns(4)
        cost_bps = c4.number_input(
            "单边成本 (bps)", 0.0, 100.0, 10.0, 1.0, key="bt_cost_bps",
            help="旧版口径：双边各 10bps = 单边 10bps；折进成交价，不另扣。"
                 "启用真实税费模型时此输入不参与成交。",
            disabled=bool(use_fee_model),
        )
        position_pct = c5.number_input(
            "投入比例", 0.05, 1.0, 1.0, 0.05, key="bt_position_pct",
            help="用多少现金。80% 空仓会稀释夏普；默认满仓，便于和买入持有对比。",
        )
        t_plus_1 = c6.checkbox(
            "强制 T+1", value=True, key="bt_tplus1",
            help="今天买的份额下一交易日才能卖；默认开启，不要关闭。",
        )
        limit_filter = c7.checkbox(
            "一字板过滤", value=True, key="bt_limit_filter",
            help="开盘一字涨停不买、一字跌停不卖；默认开启。",
        )
        # Managed exit mode does not use the legacy percentage trailing stop.
        # Keep these defined so the run call below stays valid when the block is skipped.
        trailing_stop_pct = 0.0
        trailing_tp_pct = 0.0
        if not signal_source.startswith("外部") and spec.get("exit_mode") != "managed":
            st.markdown("**移动止损 / 移动止盈（可选，旧版百分比口径）**")
            t1, t2, t3 = st.columns([1, 1, 2])
            trailing_stop_pct = float(t1.number_input(
                "移动止损（%）", 0.0, 50.0, 0.0, 0.5, key="bt_trailing_stop",
                help="从买入后最高价回撤该比例触发；收盘确认、下一根开盘卖出。"
                     "0 表示关闭。默认关闭。",
            ))
            trailing_tp_pct = float(t2.number_input(
                "移动止盈（%）", 0.0, 100.0, 0.0, 1.0, key="bt_trailing_tp",
                help="峰值浮盈达到该比例后，移动止损才激活；0 表示买入后立即激活。",
            ))
            if trailing_stop_pct > 0 and trailing_tp_pct > 0:
                t3.caption(
                    "当前口径：先等浮盈达到 +%.1f%%，之后从峰值回撤 %.1f%% 才卖。"
                    "若样本内没有交易达到该浮盈，移动止损不会触发。"
                    % (trailing_tp_pct, trailing_stop_pct)
                )
            elif trailing_stop_pct > 0:
                t3.caption(
                    "当前口径：买入后立即跟踪峰值，收盘从峰值回撤 %.1f%% 即触发，"
                    "下一根开盘卖出。" % trailing_stop_pct
                )
            else:
                t3.caption("移动止损关闭；填 5.0 表示从买入后最高价回撤 5% 触发。")
    st.caption(
        "当前设置：%s · %s · %s 至 %s · 数据最多使用到 %s。"
        % (symbol, strategy_label, start, end, min(end, as_of))
    )
    st.session_state["lab_spec"] = dict(spec)
    st.session_state["lab_caption"] = str(strategy_label)
    st.session_state["lab_ctx"] = {
        "symbol": str(symbol),
        "start": str(start),
        "end": str(end),
        "as_of": str(as_of),
        "cost_bps": float(cost_bps),
        "t_plus_1": bool(t_plus_1),
        "limit_filter": bool(limit_filter),
        "initial_cash": float(initial_cash),
        "position_pct": float(position_pct),
        "signal_source": str(signal_source),
    }
    request = (dict(st.session_state["lab_ctx"]), dict(spec), dict(signal_cfg),
               bool(use_fee_model), trailing_stop_pct, trailing_tp_pct)
    if st.button("运行回测", type="primary", key="bt_run"):
        if start > min(end, as_of):
            st.error("开始日期晚于有效结束日；请修改结束日期或决策日。")
            return
        try:
            bh = None
            trailing_baseline = None
            replay_bars = None
            if signal_source.startswith("外部"):
                if signal_cfg.get("mode") in ("threshold", "signal"):
                    result, snap = signal_backtest.run_single_signal(
                        symbol, str(start), str(end), str(as_of), signal_cfg["csv_path"],
                        threshold=float(signal_cfg.get("threshold") or 0.0),
                        cost_bps=float(cost_bps),
                        t_plus_1=bool(t_plus_1),
                        limit_filter=bool(limit_filter),
                        initial_cash=float(initial_cash),
                        position_pct=float(position_pct),
                        strategy_max_dd=float(signal_cfg["strategy_max_dd"]),
                        max_total_loss_pct=float(signal_cfg["max_total_loss_pct"]),
                    )
                else:
                    symbols = sorted(
                        set(signal_cfg.get("symbols") or []) & set(data.list_symbols())
                    )
                    if not symbols:
                        raise RuntimeError("信号文件中的标的都不在本地缓存里")
                    result, snap = signal_backtest.run_portfolio_signal(
                        symbols, str(start), str(end), str(as_of), signal_cfg["csv_path"],
                        mode="top_n", top_n=int(signal_cfg["top_n"]),
                        cost_bps=float(cost_bps),
                        t_plus_1=bool(t_plus_1),
                        limit_filter=bool(limit_filter),
                        initial_cash=float(initial_cash),
                        position_pct=float(position_pct),
                        strategy_max_dd=float(signal_cfg["strategy_max_dd"]),
                        max_total_loss_pct=float(signal_cfg["max_total_loss_pct"]),
                    )
                st.warning("外部信号运行只验证链路；排序或阈值不是买卖指令，禁止把它解读为收益结论或实盘建议。")
                st.caption(_lab_snapshot_caption(snap))
                for item in (result.get("data_gate") or {}).get("warnings") or []:
                    st.warning("数据体检提示：" + str(item))
            else:
                from workbench.core import research_engine as re_engine, research_service

                try:
                    inputs = research_service.ResearchService().prepare_csv(
                        symbol, re_engine.ResearchWindow(str(start), str(end), str(as_of)))
                except re_engine.ResearchError as exc:
                    st.error(str(exc))
                    return
                snap, prepared, gate_bars, gate = inputs.snapshot, inputs.prepared, inputs.bars, inputs.gate
                st.caption("未复权价格收益模拟，不计现金分红和权益变化，也不等于真实历史交易账单。")
                st.caption(_lab_snapshot_caption(snap))
                if not gate["ok"]:
                    st.error("数据体检不通过，已阻止本次回测：")
                    for issue in gate["blocking"]:
                        st.write("- " + issue)
                    return
                for issue in gate["warnings"]:
                    st.warning("数据体检提示：" + issue)
                options = re_engine.BacktestOptions(
                    cost_bps=float(cost_bps), t_plus_1=bool(t_plus_1), limit_filter=bool(limit_filter),
                    initial_cash=float(initial_cash), position_pct=float(position_pct),
                    trailing_stop_pct=trailing_stop_pct / 100.0,
                    trailing_take_profit_pct=trailing_tp_pct / 100.0, fee_model=active_fee_model,
                )
                result = re_engine.backtest_prepared(inputs, spec, options)
                replay_bars = gate_bars
                if trailing_stop_pct > 0:
                    try:
                        trailing_baseline = backtest.run_backtest(
                            snap["data_ref"],
                            spec,
                            cost_bps=float(cost_bps),
                            t_plus_1=bool(t_plus_1),
                            limit_filter=bool(limit_filter),
                            initial_cash=float(initial_cash),
                            position_pct=float(position_pct),
                            trailing_stop_pct=0.0,
                            trailing_take_profit_pct=0.0,
                            fee_model=active_fee_model,
                        )
                    except Exception as exc:
                        trailing_baseline = None
                        st.warning("移动止损基线对照失败：%s" % exc)
                try:
                    bh = backtest.run_backtest(
                        snap["data_ref"],
                        {"type": "buy_and_hold"},
                        cost_bps=float(cost_bps),
                        t_plus_1=bool(t_plus_1),
                        limit_filter=bool(limit_filter),
                        initial_cash=float(initial_cash),
                        position_pct=float(position_pct),
                        fee_model=active_fee_model,
                    )
                except Exception as exc:
                    bh = None
                    st.warning("买入持有对照失败：%s" % exc)
            extras = {}
            if trailing_baseline:
                extras["trailing_baseline"] = trailing_baseline
                extras["trailing_params"] = {
                    "stop_pct": trailing_stop_pct / 100.0,
                    "take_profit_pct": trailing_tp_pct / 100.0,
                }
            payload = backtest.save_run(
                result, snap, label=strategy_label, extras=extras or None, bars=replay_bars
            )
            st.session_state["bt_payload"] = payload
            st.session_state["bt_result_request"] = request
            st.session_state["bt_bh"] = bh
            st.session_state["bt_snap"] = snap
            st.session_state["bt_trailing_baseline"] = trailing_baseline
            st.success("回测完成，已保存 run_id=%s" % payload["manifest"]["run_id"])
        except preflight.DataGateError as exc:
            st.error("数据体检不通过，已阻止本次回测：%s" % exc)
        except Exception as exc:
            st.error("回测失败：%s" % exc)

    payload = st.session_state.get("bt_payload")
    if not payload:
        st.info("设置参数后点击“运行回测”。本页不会下单，也不会连接券商。")
        st.warning("参数稳健性扫描是回测的强制步骤；运行回测后会自动渲染参数热力图，不能跳过。")
        return
    manifest = payload["manifest"]
    result = payload["result"]
    bh = st.session_state.get("bt_bh")
    st.divider()
    current = st.session_state.get("bt_result_request") == request
    st.subheader("本次运行" if current else "上一次回测")
    if not current:
        st.warning("下方不是按当前设置生成的结果；重新运行后才会更新。")
        st.caption("%s · %s · %s" % (manifest.get("symbol"), manifest.get("period"), manifest.get("run_id")))
        _metric_cards(result.get("metrics", {}))
        return
    st.caption(
        "%s · %s · run_id=%s"
        % (manifest.get("symbol"), manifest.get("period"), manifest.get("run_id"))
    )
    _render_research_archive(manifest)
    _metric_cards(result.get("metrics", {}))
    _run_params = manifest.get("parameters") or {}
    if _run_params.get("model_label"):
        st.caption(
            "成本口径：%s（模拟费率已计入现金流；不按历史日期或证券类别自动切换；cost_mode=%s）。"
            % (_run_params.get("model_label"), _run_params.get("cost_mode") or "fee_model")
        )
    else:
        st.caption(
            "成本口径：旧版单边 %.1f bps 全包（%s）。"
            % (
                float(_run_params.get("cost_bps") or 0.0),
                "不含印花税/过户费/最低佣金",
            )
        )
    trailing_base = st.session_state.get("bt_trailing_baseline")
    if trailing_base:
        cur_m = result.get("metrics", {}) or {}
        base_m = trailing_base.get("metrics", {}) or {}

        def _trail_delta(key: str, pct: bool = True) -> str:
            a, b = cur_m.get(key), base_m.get(key)
            if a is None or b is None:
                return "-"
            diff = float(a) - float(b)
            return ("%+.2f pct" % (diff * 100.0)) if pct else ("%+.3f" % diff)

        st.subheader("移动止损对比")
        st.caption(
            "同一 data_ref、同一成本、同一撮合口径；当前带移动止损，基线关闭移动止损。"
        )
        cmp_df = pd.DataFrame([
            {"指标": "总收益", "带移动止损": _fmt_pct(cur_m.get("total_return")),
             "关闭（基线）": _fmt_pct(base_m.get("total_return")),
             "差值": _trail_delta("total_return")},
            {"指标": "年化收益", "带移动止损": _fmt_pct(cur_m.get("annual_return")),
             "关闭（基线）": _fmt_pct(base_m.get("annual_return")),
             "差值": _trail_delta("annual_return")},
            {"指标": "夏普", "带移动止损": _fmt_num(cur_m.get("sharpe")),
             "关闭（基线）": _fmt_num(base_m.get("sharpe")),
             "差值": _trail_delta("sharpe", pct=False)},
            {"指标": "最大回撤", "带移动止损": _fmt_pct(cur_m.get("max_drawdown")),
             "关闭（基线）": _fmt_pct(base_m.get("max_drawdown")),
             "差值": _trail_delta("max_drawdown")},
            {"指标": "交易次数", "带移动止损": _fmt_num(cur_m.get("trades"), 0),
             "关闭（基线）": _fmt_num(base_m.get("trades"), 0),
             "差值": _trail_delta("trades", pct=False)},
            {"指标": "胜率", "带移动止损": _fmt_pct(cur_m.get("win_rate")),
             "关闭（基线）": _fmt_pct(base_m.get("win_rate")),
             "差值": _trail_delta("win_rate")},
            {"指标": "移动止损出场", "带移动止损": _fmt_num(cur_m.get("trailing_stop_exits"), 0),
             "关闭（基线）": _fmt_num(base_m.get("trailing_stop_exits"), 0),
             "差值": _trail_delta("trailing_stop_exits", pct=False)},
        ])
        st.dataframe(cmp_df, hide_index=True, width="stretch")
        trail = result.get("trailing_stop") or {}
        st.caption(
            "触发 %s 次、成交 %s 次；移动止损参数 stop=%s / take_profit=%s。"
            "回撤下降通常以收益和胜率为代价，不能只看回撤。"
            % (
                trail.get("trigger_count", 0),
                trail.get("filled_exits", 0),
                trail.get("stop_pct", 0),
                trail.get("take_profit_pct", 0),
            )
        )
        events = trail.get("events") or []
        if events:
            with st.expander("移动止损出场明细", expanded=False):
                st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")

    sig = result.get("signal") or {}
    if sig:
        sm = st.columns(4)
        sm[0].metric(
            "盈亏比", _fmt_num(result.get("metrics", {}).get("profit_loss_ratio")),
            help=METRIC_HELP["profit_loss_ratio"],
        )
        sm[1].metric(
            "平均持仓(交易日)", _fmt_num(result.get("metrics", {}).get("avg_holding_days"), 1),
            help=METRIC_HELP["avg_holding_days"],
        )
        sm[2].metric(
            "换手率(初始资金)", _fmt_num(result.get("metrics", {}).get("turnover"), 2),
            help=METRIC_HELP["turnover"],
        )
        sm[3].metric(
            "信号覆盖率", _fmt_pct(sig.get("coverage")),
            help=METRIC_HELP["coverage"],
        )
        st.caption(
            "外部信号：%s · kind=%s · mode=%s · CSV sha256=%s · B verdict=%s · RankIC=%s"
            % (
                sig.get("csv_path", "-"),
                sig.get("signal_kind") or "-",
                sig.get("mode", "-"),
                str(sig.get("csv_sha256", "-"))[:16],
                sig.get("b_verdict") or "-",
                _fmt_num(sig.get("b_rank_ic"), 4),
            )
        )
        st.warning(sig.get("warning") or "本运行只验证链路，不构成实盘建议。")
    risk = result.get("risk_preflight") or {}
    if risk:
        rm = st.columns(4)
        rm[0].metric("风控通过", risk.get("passed", "-"))
        rm[1].metric("风控拦截", risk.get("blocked", "-"))
        rm[2].metric("策略历史最大回撤", _fmt_pct(risk.get("strategy_max_dd")))
        rm[3].metric("计划投入比例", _fmt_pct(risk.get("invested_pct")))
        with st.expander("风控预检事件（最多 500 条）"):
            st.json(risk.get("events", []))
    if bh:
        bm = bh.get("metrics", {})
        st.caption(
            "同窗口/同成本买入持有：总收益 %s，最大回撤 %s，交易 %s 笔。"
            % (
                _fmt_pct(bm.get("total_return")),
                _fmt_pct(bm.get("max_drawdown")),
                _fmt_num(bm.get("trades"), 0),
            )
        )
    st.plotly_chart(
        _run_equity_chart(result, bh), width="stretch"
    )

    st.divider()
    st.subheader("参数稳健性扫描（强制防过拟合）")
    st.caption(
        "强制步骤：回测完成后立即复用同一 PIT 快照跑 20×20=400 组参数，"
        "检查结果是连片发绿的参数平原，还是只有单点有效的孤岛。"
    )
    if signal_source.startswith("外部") or not (
        strategy_label.startswith("布林带") or strategy_label.startswith("动量")
    ):
        st.warning(
            "当前信号来源没有可扫描的策略参数；本次无法完成强制稳健性扫描，"
            "不得把单次回测指标当作稳健证据。"
        )
    else:
        _param_scan_panel(
            symbol, start, end, as_of, spec,
            cost_bps=float(cost_bps),
            t_plus_1=bool(t_plus_1),
            limit_filter=bool(limit_filter),
            initial_cash=float(initial_cash),
            position_pct=float(position_pct),
            auto_run=True,
        )
    st.subheader("价格与成交点")
    if result.get("symbol") == "PORTFOLIO":
        st.info("组合运行不画单标的价格图；成交点见下方交易明细。")
    else:
        try:
            chart_symbol = str(result.get("symbol") or symbol)
            st.plotly_chart(
                _price_chart(
                    chart_symbol,
                    start,
                    end,
                    as_of,
                    result.get("fills", []),
                ),
                width="stretch",
            )
        except Exception as exc:
            st.warning("价格图失败：%s" % exc)
    st.subheader("交易明细")
    fills = result.get("fills", [])
    if fills:
        fdf = pd.DataFrame(fills)
        st.dataframe(fdf, hide_index=True, width="stretch")
    else:
        st.info("本区间没有成交。")
    with st.expander("拒单汇总 / 约束"):
        st.json(result.get("rejected_summary", {}))
        st.json(result.get("constraints", {}))
    st.subheader("导出与复现")
    st.code(manifest.get("data_ref", ""), language="text")
    st.json(manifest.get("parameters", {}))
    html = backtest.build_html_report(payload)
    st.download_button(
        "下载 HTML 报告",
        data=html.encode("utf-8"),
        file_name="%s.html" % manifest.get("run_id"),
        mime="text/html",
    )
    st.caption("报告包含 data_ref、frame_sha、参数快照和成交明细；实盘开关始终关闭。")
    _lab_regime_block()
    _lab_sensitivity_block()
    _lab_multi_asset_block()
    _lab_wfa_state = st.session_state.get("lab_wfa") or {}
    if str(_lab_wfa_state.get("symbol") or "") != str(symbol):
        _lab_wfa_state = {}
    _lab_pin_controls(
        _lab_pin_payload(
            symbol,
            as_of,
            caption=str(st.session_state.get("lab_caption") or "策略"),
            wfa=_lab_wfa_state,
            regime=st.session_state.get("lab_regime") or {},
            sensitivity=st.session_state.get("lab_sensitivity") or {},
        ),
        where="单标的深度研究",
        key="lab_pin_deep",
    )

def _radar_params() -> Dict[str, Any]:
    """Read the current backtest-page parameters, with safe defaults."""
    ss = st.session_state

    def _num(key: str, default: float) -> float:
        try:
            return float(ss.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    return {
        "signal_source": str(ss.get("bt_signal_source", "策略内置信号")),
        "strategy": str(ss.get("bt_strategy", "布林带 + RSI 均值回归")),
        "bb_window": int(_num("bt_bbw", 20)),
        "bb_k": _num("bt_bbk", 2.0),
        "rsi_window": int(_num("bt_rsiw", 14)),
        "rsi_entry": _num("bt_rsie", 30.0),
        "rsi_exit": _num("bt_rsix", 50.0),
    }


RADAR_STRATEGY_CHOICES = [
    ("布林带 + RSI 均值回归", radar_strategy.STRATEGY_BOLLINGER),
    ("动量突破策略", radar_strategy.STRATEGY_MOMENTUM),
    ("双策略对比", radar_strategy.COMPARE_MODE),
]


def _radar_param_defaults() -> Dict[str, Any]:
    """Page-local radar defaults: Bollinger inherits the backtest page, momentum is fixed."""
    base = _radar_params()
    momentum = radar_strategy.DEFAULT_MOMENTUM
    try:
        bbw = int(base.get("bb_window") or 20)
    except (TypeError, ValueError):
        bbw = 20
    try:
        bbk = float(base.get("bb_k") or 2.0)
    except (TypeError, ValueError):
        bbk = 2.0
    try:
        rsiw = int(base.get("rsi_window") or 14)
    except (TypeError, ValueError):
        rsiw = 14
    try:
        rsie = float(base.get("rsi_entry") or 30.0)
    except (TypeError, ValueError):
        rsie = 30.0
    try:
        rsix = float(base.get("rsi_exit") or 50.0)
    except (TypeError, ValueError):
        rsix = 50.0
    return {
        "radar_bbw": max(5, min(240, bbw)),
        "radar_bbk": max(0.5, min(5.0, bbk)),
        "radar_rsiw": max(2, min(60, rsiw)),
        "radar_rsie": max(5.0, min(50.0, rsie)),
        "radar_rsix": max(30.0, min(90.0, rsix)),
        "radar_bo": int(momentum["breakout_window"]),
        "radar_adxw": int(momentum["adx_window"]),
        "radar_adxt": float(momentum["adx_threshold"]),
        "radar_fast": int(momentum["fast_ma"]),
        "radar_slow": int(momentum["slow_ma"]),
    }


def _init_radar_param_state() -> None:
    """Seed page-local widget keys once; never overwrite a user's current choice."""
    for key, value in _radar_param_defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_radar_params() -> None:
    """Restore the page-local radar parameter defaults (callback runs before rerender)."""
    for key, value in _radar_param_defaults().items():
        st.session_state[key] = value


def _radar_page_param(key: str, default: float) -> float:
    try:
        return float(st.session_state.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _radar_page_params(strategy: str) -> Dict[str, Any]:
    """Read the current page-local controls; validation stays in radar.normalize_params."""
    return {
        "strategy": strategy,
        "bb_window": int(_radar_page_param("radar_bbw", 20)),
        "bb_k": _radar_page_param("radar_bbk", 2.0),
        "rsi_window": int(_radar_page_param("radar_rsiw", 14)),
        "rsi_entry": _radar_page_param("radar_rsie", 30.0),
        "rsi_exit": _radar_page_param("radar_rsix", 50.0),
        "breakout_window": int(_radar_page_param("radar_bo", 20)),
        "adx_window": int(_radar_page_param("radar_adxw", 14)),
        "adx_threshold": _radar_page_param("radar_adxt", 25.0),
        "fast_ma": int(_radar_page_param("radar_fast", 20)),
        "slow_ma": int(_radar_page_param("radar_slow", 60)),
    }


def _render_radar_param_controls() -> None:
    """Page-local parameter controls; both tabs stay visible so compare mode is explicit."""
    with st.expander("策略参数（本页独立调整，不影响回测页）", expanded=False):
        st.caption(
            "布林带参数只影响布林腿，动量参数只影响动量腿；双策略对比会分别使用两套参数。"
            "改动后需要重新扫描，参数不会写回回测页。"
        )
        st.button(
            "恢复默认参数",
            key="radar_params_reset",
            on_click=_reset_radar_params,
            use_container_width=True,
        )
        bb_tab, momentum_tab = st.tabs(["布林带参数", "动量突破参数"])
        with bb_tab:
            c1, c2 = st.columns(2)
            c1.number_input("布林窗口（日）", min_value=5, max_value=240, step=1, key="radar_bbw")
            c2.number_input("标准差倍数（σ）", min_value=0.5, max_value=5.0, step=0.1, format="%.1f", key="radar_bbk")
            c3, c4 = st.columns(2)
            c3.number_input("RSI 窗口（日）", min_value=2, max_value=60, step=1, key="radar_rsiw")
            c4.number_input("RSI 入场阈值", min_value=5.0, max_value=50.0, step=1.0, format="%.1f", key="radar_rsie")
            st.number_input("RSI 出场阈值（仅提示，雷达只取买入边）", min_value=30.0, max_value=90.0, step=1.0, format="%.1f", key="radar_rsix")
        with momentum_tab:
            c1, c2 = st.columns(2)
            c1.number_input("突破窗口（日）", min_value=5, max_value=120, step=1, key="radar_bo")
            c2.number_input("ADX 窗口（日）", min_value=2, max_value=30, step=1, key="radar_adxw")
            c3, c4 = st.columns(2)
            c3.number_input("ADX 阈值", min_value=0.0, max_value=100.0, step=1.0, format="%.1f", key="radar_adxt")
            c4.number_input("快均线（日）", min_value=2, max_value=120, step=1, key="radar_fast")
            st.number_input("慢均线（日，必须大于快均线）", min_value=2, max_value=250, step=1, key="radar_slow")


def _radar_rule_metrics(clean: Dict[str, Any], other: Optional[Dict[str, Any]] = None) -> None:
    """Render the active rule in plain language; compare mode shows both legs."""
    if other is not None:
        st.caption("布林带腿")
        _radar_rule_metrics(clean)
        st.caption("动量突破腿")
        _radar_rule_metrics(other)
        return
    if clean.get("strategy") == radar_strategy.STRATEGY_MOMENTUM:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("突破窗口", "%d 日" % int(clean["breakout_window"]))
        m2.metric("ADX 门槛", "ADX(%d) > %.1f" % (int(clean["adx_window"]), float(clean["adx_threshold"])))
        m3.metric("入场", "收盘 > 前高 且 ADX 达标")
        m4.metric("均线过滤", "MA%d > MA%d" % (int(clean["fast_ma"]), int(clean["slow_ma"])))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("布林带", "BB(%d, ±%.1fσ)" % (int(clean["bb_window"]), float(clean["bb_k"])))
    m2.metric("RSI", "RSI(%d)" % int(clean["rsi_window"]))
    m3.metric("入场", "收盘 < 下轨 且 RSI < %.1f" % float(clean["rsi_entry"]))
    m4.metric("出场", "中轨 或 RSI > %.1f" % float(clean["rsi_exit"]))


def _official_key_ready() -> bool:
    try:
        return bool(local_secrets.has_hithink_api_key())
    except Exception:
        return False


def _wan_money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if abs(number) >= 1e8:
        return "%.2f亿" % (number / 1e8)
    if abs(number) >= 1e4:
        return "%.1f万" % (number / 1e4)
    return "%.0f元" % number


def _dragon_badge(entry: Optional[Dict[str, Any]]) -> str:
    if not isinstance(entry, dict) or not entry.get("on_board"):
        return "—"
    parts: List[str] = []
    org = entry.get("org_net_value")
    hot = entry.get("hot_money_net_value")
    if org is not None:
        parts.append(
            "机构净%s:%s" % ("买" if float(org) >= 0 else "卖", _wan_money(abs(float(org))))
        )
    if hot is not None:
        parts.append(
            "游资净%s:%s" % ("买" if float(hot) >= 0 else "卖", _wan_money(abs(float(hot))))
        )
    if not parts:
        net = entry.get("net_value")
        parts.append("龙虎榜:%s" % _wan_money(net)) if net is not None else parts.append("龙虎榜上榜")
    return "[%s]" % " / ".join(parts)


def _dragon_for_codes(codes: List[str], as_of: Any) -> Dict[str, Dict[str, Any]]:
    wanted = [str(code) for code in codes if str(code)]
    if not wanted:
        return {}
    if not _official_key_ready():
        return {}
    day = str(as_of or date.today().isoformat())
    cache_key = "v5_dragon_cache_%s" % day
    cache = st.session_state.get(cache_key)
    if not isinstance(cache, dict):
        cache = {}
    missing = [code for code in wanted if code not in cache]
    if missing:
        try:
            with st.spinner("读取近 3 日龙虎榜…"):
                got = hithink_api.recent_dragon_tiger_for(missing, 3, as_of=day)
            if isinstance(got, dict):
                for code in missing:
                    cache[code] = dict(got.get(code) or {})
            else:
                for code in missing:
                    cache[code] = {}
            st.session_state[cache_key] = cache
        except Exception as exc:  # noqa: BLE001 - intelligence is optional
            st.session_state["v5_dragon_error"] = str(exc)
            return {code: dict(cache.get(code) or {}) for code in wanted}
    return {code: dict(cache.get(code) or {}) for code in wanted}


def _anomaly_for_codes(codes: List[str], as_of: Any) -> Dict[str, Dict[str, Any]]:
    wanted = [str(code) for code in codes if str(code)]
    if not wanted:
        return {}
    if not _official_key_ready():
        return {}
    day = str(as_of or date.today().isoformat())
    cache_key = "v5_anomaly_cache_%s" % day
    cache = st.session_state.get(cache_key)
    if not isinstance(cache, dict):
        cache = {}
    missing = [code for code in wanted if code not in cache]
    if missing:
        try:
            got = hithink_api.anomaly_analysis(missing)
            if isinstance(got, dict):
                for code in missing:
                    cache[code] = dict(got.get(code) or {})
            else:
                for code in missing:
                    cache[code] = {}
            st.session_state[cache_key] = cache
        except Exception as exc:  # noqa: BLE001 - optional official detail
            st.session_state["v5_anomaly_error"] = str(exc)
            return {code: dict(cache.get(code) or {}) for code in wanted}
    return {code: dict(cache.get(code) or {}) for code in wanted}


def _market_intel_cached(as_of: Any, refresh: bool = False) -> Dict[str, Any]:
    """Official sentiment: disk cache on page open, network only on explicit refresh."""
    day = str(as_of or date.today().isoformat())
    cache_key = "v5_market_intel_%s" % day
    if refresh:
        st.session_state.pop(cache_key, None)
    cached = st.session_state.get(cache_key)
    if isinstance(cached, dict) and cached:
        return cached
    stored = page_cache.read_cache("official_market")
    if (
        isinstance(stored, dict)
        and stored
        and str(stored.get("as_of") or "")[:10] == day
    ):
        st.session_state[cache_key] = stored
        return stored
    if not refresh:
        return {
            "as_of": day,
            "sentiment": {},
            "stats": {},
            "hot": [],
            "skyrocket": [],
            "dragon": {},
            "pools": {},
            "errors": [],
            "cache_missing": True,
        }
    try:
        with st.spinner("读取同花顺官方涨停/连板/人气数据…"):
            intel = market_intel.collect_market_intel(day, include_pools=True)
    except Exception as exc:  # noqa: BLE001 - never crash the page on an API
        intel = {"as_of": day, "sentiment": {}, "stats": {}, "hot": [], "skyrocket": [],
                 "dragon": {}, "pools": {}, "errors": [{"section": "market_intel", "error": str(exc)}]}
    sentiment = intel.get("sentiment") or {}
    pools = intel.get("pools") or {}
    if sentiment.get("available") or pools.get("limit_up"):
        try:
            page_cache.write_cache(
                "official_market",
                intel,
                generated_at=str(intel.get("fetched_at") or ""),
                trade_date=day,
            )
            intel = page_cache.read_cache("official_market") or intel
        except Exception:  # noqa: BLE001 - cache is an optimisation only
            pass
    st.session_state[cache_key] = intel
    return intel


def _official_market_panel(as_of: Any) -> None:
    st.subheader("官方情绪 · 涨停 / 连板 / 人气")
    if not _official_key_ready():
        st.info(
            "未配置同花顺官方 API Key；本面板不显示官方涨停池与连板梯队。"
            " 可在“数据”页的“配置官方数据源 API”中填写后重试。"
        )
        return
    c1, c2 = st.columns([1, 5])
    refresh = c1.button("刷新官方情绪", key="market_official_refresh")
    c2.caption("同花顺官方数据；只读展示，不参与回测/风控，不产生订单。失败只在本页报错。")
    intel = _market_intel_cached(as_of, refresh=refresh)
    if intel.get("cache_missing"):
        st.info("官方情绪尚未缓存；点击“刷新官方情绪”抓取一次。失败只在本面板报暂缺，不阻断大盘温度与宽度。")
        return
    if intel.get("cache_generated_at"):
        st.caption(
            "官方情绪读取本地缓存（生成于 %s）；点击“刷新官方情绪”重新抓取。"
            % intel.get("cache_generated_at")
        )
    sentiment = intel.get("sentiment") or {}
    stats = intel.get("stats") or {}
    if not sentiment.get("available"):
        st.warning("官方情绪数据暂不可用；盘中或接口限流时会出现。")
    m1, m2, m3, m4, m5 = st.columns(5)
    seal = sentiment.get("seal_rate")
    m1.metric("封板率", ("%.1f%%" % (float(seal) * 100.0)) if seal is not None else "—")
    m2.metric("最高连板", ("%d 板" % int(sentiment.get("max_board") or 0)) if sentiment.get("max_board") else "—")
    m3.metric("涨停家数", sentiment.get("limit_up_count", "—"))
    m4.metric("炸板家数", sentiment.get("break_count", "—"))
    m5.metric("情绪标签", sentiment.get("label") or "数据缺失")
    st.caption("判定口径：%s" % (sentiment.get("reason") or "官方统计缺失"))

    ladder = sentiment.get("ladder") or []
    if ladder:
        fig = go.Figure(
            go.Bar(
                x=["%s板" % row.get("board") for row in ladder],
                y=[int(row.get("count") or 0) for row in ladder],
                marker_color=["#f97316" if str(row.get("board")) == "5+" else "#dc2626" for row in ladder],
                text=[int(row.get("count") or 0) for row in ladder],
                textposition="outside",
            )
        )
        fig.update_layout(
            height=260,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            title="连板梯队（家数）",
            yaxis_title="家数",
        )
        st.plotly_chart(fig, width="stretch")

    pools = intel.get("pools") or {}
    tab_up, tab_break, tab_hot, tab_sky = st.tabs(["涨停池", "炸板池", "人气榜 Top10", "飙升榜 Top10"])
    with tab_up:
        rows = list(pools.get("limit_up") or [])
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "代码": row.get("ticker"),
                            "名称": row.get("name"),
                            "涨幅%": row.get("price_change_ratio_pct"),
                            "连板": row.get("continue_day_text") or row.get("continue_day_cnt"),
                            "封板时间": row.get("limit_up_time"),
                            "开板次数": row.get("open_times"),
                            "涨停原因": row.get("limit_up_reason"),
                        }
                        for row in rows[:30]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("当日涨停池为空或接口未返回。")
    with tab_break:
        rows = list(pools.get("limit_break") or [])
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "代码": row.get("ticker"),
                            "名称": row.get("name"),
                            "涨幅%": row.get("price_change_ratio_pct"),
                            "开板次数": row.get("open_times"),
                            "首次封板": row.get("first_seal_time"),
                            "最后封板": row.get("last_seal_time"),
                            "换手率%": row.get("turnover_ratio_pct"),
                        }
                        for row in rows[:30]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("当日炸板池为空或接口未返回。")
    with tab_hot:
        rows = list(intel.get("hot") or [])
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"排名": row.get("rank"), "代码": row.get("ticker"), "名称": row.get("name"),
                         "热度": row.get("heat"), "排名变化": row.get("rank_change")}
                        for row in rows[:10]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("人气榜为空或接口未返回。")
    with tab_sky:
        rows = list(intel.get("skyrocket") or [])
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"排名": row.get("rank"), "代码": row.get("ticker"), "名称": row.get("name"),
                         "热度": row.get("heat"), "排名变化": row.get("rank_change")}
                        for row in rows[:10]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("飙升榜为空或接口未返回。")
    errors = intel.get("errors") or []
    if errors:
        with st.expander("官方接口降级明细（%d 项）" % len(errors)):
            st.dataframe(pd.DataFrame(errors), hide_index=True, use_container_width=True)
    st.caption("数据交易日：%s；官方统计可能盘中更新，收盘后再做最终判断。" % (intel.get("trade_date") or intel.get("as_of") or "—"))


def _market_radar_panel(params: Dict[str, Any], breach: Dict[str, Any]) -> None:
    strategy = str(params.get("strategy") or radar_strategy.STRATEGY_BOLLINGER)
    strategy_name = radar_strategy.strategy_label(strategy)
    st.subheader("全市场 · 流动性前 1000 只（DuckDB）")
    st.caption(
        "本地 DuckDB 保存全市场近 10 年日线；先用 SQL 取近 20 日均成交额 > 1 亿的流动性前 1000 只，"
        "再计算%s。信号仍以扫描日收盘确认，下一交易日开盘才可能成交。" % strategy_name
    )
    try:
        date_status = market_dump.trade_date_status()
    except Exception as exc:  # noqa: BLE001 - date guard must never block the scan button
        date_status = {"latest": None, "expected": None, "stale": True,
                       "message": "⚠️ 无法确认本地全市场底座日期：%s" % exc}
    if date_status.get("stale"):
        st.warning(date_status.get("message") or "⚠️ 本地全市场底座不是最新交易日，请先执行数据更新！")
    st.caption(
        "当前 DuckDB 最新 A 股交易日：%s ｜ 预期已完成交易日：%s。扫描日以下方结果中的“扫描日”为准。"
        % (date_status.get("latest") or "—", date_status.get("expected") or "—")
    )
    if st.button("扫描全市场（流动性前 1000）", key="market_radar_scan", type="primary"):
        if not date_status.get("expected"):
            st.error("无法确认已完成交易日；未执行日线扫描。")
            return
        with st.spinner("DuckDB 全市场技术扫描 + 概念/强势股增强…"):
            result = market_radar.scan_market_safe(
                params=params, name_resolver=stock_names.resolve_names,
                as_of=date_status.get("expected"), include_current_context=True,
            )
        if not result.get("ok"):
            st.error("全市场扫描失败：%s" % (result.get("error") or "未知错误"))
            st.session_state["market_radar_result"] = None
        else:
            saved = market_radar.save_scan(result)
            st.session_state["market_radar_result"] = saved.get("payload") or result
            st.session_state["market_radar_path"] = saved.get("path")
            radar_review.record_scan_safe(saved.get("payload") or result, "market")
    result = st.session_state.get("market_radar_result")
    if not result:
        st.info("点击上方按钮开始扫描；不会刷新行情、不会写 PIT 缓存、不会下单。")
        return
    if result.get("params") != market_radar.normalize_market_params(params):
        st.warning("本页参数已变化；下面是上一次全市场扫描的旧参数结果，请重新扫描。")
    _macro_radar_warning()
    timings = result.get("timings") or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("扫描范围", "%s 只" % format(int(result.get("universe") or 0), ","))
    m2.metric("候选", result.get("candidates", 0))
    m3.metric("触发入场", result.get("triggered", 0))
    m4.metric("技术扫描", "%d ms" % int(timings.get("technical_ms") or 0))
    st.caption(
        "扫描日 %s；DuckDB %s 行 / %s 只；SQL 预筛 %d ms、技术指标 %d ms、概念增强 %d ms、总耗时 %d ms。"
        % (
            result.get("scan_date"),
            format(int((result.get("db") or {}).get("rows") or 0), ","),
            format(int(result.get("db_symbols") or 0), ","),
            int(timings.get("prefilter_ms") or 0),
            int(timings.get("technical_ms") or 0),
            int(timings.get("enrich_ms") or 0),
            int(timings.get("total_ms") or 0),
        )
    )
    if int(timings.get("technical_ms") or 0) > 3000:
        st.warning("技术扫描超过 3 秒目标；请检查 DuckDB 是否需要 CHECKPOINT/VACUUM。")
    matches = list(result.get("matches") or [])
    if not matches:
        st.info("扫描日没有全市场股票满足“%s”的入场条件。" % strategy_name)
    else:
        held_map = _portfolio_held_symbols()
        codes = [str(x.get("symbol")) for x in matches]
        dragon = _dragon_for_codes(codes, result.get("scan_date"))
        anomaly = _anomaly_for_codes(codes, result.get("scan_date"))
        try:
            sector_map = {
                str(row.get("symbol")): row
                for row in sector_classifier.get_sector_info_many(
                    codes,
                    names={str(x.get("symbol")): str(x.get("name") or "") for x in matches},
                    allow_network=True, include_concepts=False, write=True,
                )
            }
        except Exception:
            sector_map = {}
        fundamental = _fundamental_score_map(codes)
        rows = []
        for item in matches:
            sym = str(item.get("symbol"))
            concepts = "、".join(
                "%s(涨停%d/强势%d)" % (c.get("name"), int(c.get("limit_up_count") or 0), int(c.get("strong_count") or 0))
                if c.get("strong_count") is not None else str(c.get("name"))
                for c in (item.get("concept_items") or [])
            ) or "、".join(item.get("concepts") or []) or "其他/无热门概念"
            sector_row = sector_map.get(sym) or {}
            sector_name = (
                sector_row.get("display_sector") or sector_row.get("market_sector")
                or sector_classifier.FALLBACK_STOCK_SECTOR
            )
            anomaly_row = anomaly.get(sym) or {}
            row = {
                "标的": labels.display_label(sym, item.get("name"), sector_name),
                "股票代码": sym,
                "股票名称": item.get("name"),
                "所属板块": sector_name,
                "所属概念": concepts,
                "策略": item.get("strategy_label") or strategy_name,
                "稳健性": radar_strategy.robustness_text(item.get("robustness")),
                "持仓对账": "已持仓/不可重复开仓" if sym in held_map else "未持仓",
                "当前价格": "%.3f" % float(item.get("price") or 0.0),
                "基本面得分": _fundamental_text(fundamental.get(sym)),
                "龙虎榜（近3日）": _dragon_badge(dragon.get(sym)),
                "官方异动": anomaly_row.get("tag_name") or "—",
                "异动原因": anomaly_row.get("analysis_content") or "—",
                "触发原因": item.get("reason"),
            }
            if strategy == radar_strategy.STRATEGY_MOMENTUM:
                row["ADX14"] = "%.2f" % float(item.get("adx") or 0.0)
                row["突破前高"] = "%.3f" % float(item.get("breakout_high") or 0.0)
            else:
                row["RSI14"] = "%.2f" % float(item.get("rsi") or 0.0)
            rows.append(row)
        radar_label_map = _radar_label_map(matches, sector_map)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if st.session_state.get("v5_dragon_error"):
            st.caption("龙虎榜接口降级：%s" % st.session_state.get("v5_dragon_error"))
        if st.session_state.get("v5_anomaly_error"):
            st.caption("官方异动接口降级：%s" % st.session_state.get("v5_anomaly_error"))
        candidates = [str(item.get("symbol")) for item in matches if str(item.get("symbol")) not in held_map]
        match_meta = {str(item.get("symbol")): item for item in matches}

        def _candidate_label(code: str) -> str:
            cached_label = radar_label_map.get(str(code))
            if cached_label:
                return cached_label
            meta = match_meta.get(str(code)) or {}
            sector_row = sector_map.get(str(code)) or {}
            return labels.display_label(
                str(code),
                meta.get("name"),
                sector_row.get("display_sector") or sector_row.get("market_sector")
                or meta.get("sector") or meta.get("sector_name"),
            )
        if candidates and breach.get("blocked"):
            st.error(
                "组合存在止损击穿（%s），全市场候选已阻断，不能带入风控新增买入。"
                "请先到“持仓”页处理存量持仓。" % "、".join(breach.get("symbols") or [])
            )
        elif candidates:
            pick = st.selectbox(
                "选择全市场未持仓候选",
                candidates,
                format_func=_candidate_label,
                key="market_radar_pick",
            )
            c1, c2, c3, c4 = st.columns(4)
            if c1.button("加入自选", key="market_radar_watchlist", use_container_width=True):
                _radar_watchlist_add(pick)
            if c2.button("一键带入风控", key="market_radar_to_risk", use_container_width=True):
                _jump_to_risk(pick, temporary=True, origin="雷达")
            if c3.button("一键注入资金分配器", key="market_radar_to_alloc", use_container_width=True):
                st.session_state["risk_alloc_codes"] = [pick]
                st.session_state["risk_flash"] = "已把全市场候选 %s 注入风控页资金分配器。" % labels.display_label(pick)
                st.session_state["pending_nav"] = "风控"
                st.rerun()
            if c4.button("🤖 一键 AI 诊股", key="market_radar_to_ai", use_container_width=True):
                _open_ai_from_radar(pick, _candidate_label(pick))
        st.download_button(
            "下载全市场扫描 CSV",
            data=market_radar.scan_csv(result).encode("utf-8-sig"),
            file_name="market_radar_%s.csv" % str(result.get("scan_date")).replace("-", ""),
            mime="text/csv",
            key="market_radar_csv",
        )
    concepts = list(result.get("concept_strength") or [])
    if concepts:
        st.markdown("**概念强度 Top 10**（按所属概念内涨停/强势家数统计）")
        st.dataframe(
            pd.DataFrame(
                [
                    {"概念": c.get("name"), "涨停家数": c.get("limit_up_count"), "强势家数": c.get("strong_count")}
                    for c in concepts[:10]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    errors = list(result.get("errors") or [])
    warnings = list(result.get("warnings") or [])
    if errors or warnings:
        with st.expander("全市场扫描降级明细（errors=%d / warnings=%d）" % (len(errors), len(warnings))):
            for warning in warnings:
                st.warning(str(warning))
            if errors:
                st.dataframe(pd.DataFrame(errors), hide_index=True, use_container_width=True)
    st.caption("全市场扫描只做候选筛选，不是买卖指令；实盘开关始终关闭，所有执行仍为 dry-run。")


def _market_radar_compare_panel(
    params_b: Dict[str, Any], params_m: Dict[str, Any], breach: Dict[str, Any]
) -> None:
    """Full-market side-by-side scan; one DuckDB snapshot, two deterministic rules."""
    st.subheader("全市场 · 双策略对比（DuckDB）")
    st.caption(
        "同一次 DuckDB 快照、同一批流动性前 1000 只标的，分别计算布林带与动量突破，"
        "再标出重叠候选与单侧候选。两腿都不自动下单，信号仍以扫描日收盘确认。"
    )
    try:
        date_status = market_dump.trade_date_status()
    except Exception as exc:  # noqa: BLE001 - date guard must never block the scan button
        date_status = {"latest": None, "expected": None, "stale": True,
                       "message": "⚠️ 无法确认本地全市场底座日期：%s" % exc}
    if date_status.get("stale"):
        st.warning(date_status.get("message") or "⚠️ 本地全市场底座不是最新交易日，请先执行数据更新！")
    st.caption(
        "当前 DuckDB 最新 A 股交易日：%s ｜ 预期已完成交易日：%s。"
        % (date_status.get("latest") or "—", date_status.get("expected") or "—")
    )
    if st.button("扫描全市场并对比两套策略", key="market_radar_compare_scan", type="primary"):
        if not date_status.get("expected"):
            st.error("无法确认已完成交易日；未执行日线扫描。")
            return
        with st.spinner("DuckDB 全市场双策略扫描 + 概念增强…"):
            result = market_radar.scan_market_compare(
                params=params_b, name_resolver=stock_names.resolve_names,
                as_of=date_status.get("expected"), include_current_context=True,
            )
        if not result.get("ok") and not result.get("partial"):
            st.error("全市场双策略扫描失败：%s" % (result.get("error") or "两套策略都没有返回结果"))
            st.session_state["market_radar_compare"] = None
        else:
            saved = market_radar.save_scan(result)
            st.session_state["market_radar_compare"] = saved.get("payload") or result
            st.session_state["market_radar_compare_path"] = saved.get("path")
    result = st.session_state.get("market_radar_compare")
    if not result:
        st.info("点击上方按钮开始双策略扫描；不会刷新行情、不会写 PIT 缓存、不会下单。")
        return
    if result.get("partial"):
        st.warning("有一条策略腿失败，下面是成功腿与对比结果；失败原因见页面底部降级明细。")
    compare = result.get("compare_result") or {}
    summary = compare.get("summary") or result.get("triggered") or {}
    _macro_radar_warning()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("布林候选", summary.get("bollinger", 0))
    m2.metric("动量候选", summary.get("momentum", 0))
    m3.metric("重叠", summary.get("overlap", 0))
    m4.metric("仅布林", summary.get("bollinger_only", 0))
    m5.metric("仅动量", summary.get("momentum_only", 0))
    scan_dates = compare.get("scan_dates") or {}
    st.caption(
        "扫描日 %s ｜ 布林腿 %s ｜ 动量腿 %s ｜ 总耗时 %d ms。"
        % (
            result.get("scan_date") or "—",
            scan_dates.get("bollinger") or "—",
            scan_dates.get("momentum") or "—",
            int(result.get("elapsed_ms") or 0),
        )
    )
    rows = []
    for item in compare.get("rows") or []:
        sym = str(item.get("symbol"))
        rows.append(
            {
                "标的": labels.display_label(sym, item.get("name")),
                "股票代码": sym,
                "股票名称": item.get("name"),
                "重叠": "✅ 双策略" if item.get("overlap") else "单策略",
                "布林稳健性": radar_strategy.robustness_text(item.get("bollinger_robustness")),
                "动量稳健性": radar_strategy.robustness_text(item.get("momentum_robustness")),
                "布林原因": item.get("bollinger_reason") or "—",
                "动量原因": item.get("momentum_reason") or "—",
            }
        )
    if not rows:
        st.info("扫描日两套策略都没有触发入场条件。")
    else:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        symbols = [str(item.get("symbol")) for item in compare.get("rows") or []]
        name_map = {str(item.get("symbol")): item.get("name") for item in compare.get("rows") or []}
        pick = st.selectbox(
            "选择对比候选",
            symbols,
            format_func=lambda s: labels.display_label(s, name_map.get(s)),
            key="market_radar_compare_pick",
        )
        c1, c2 = st.columns(2)
        if c1.button("加入自选", key="market_radar_compare_watchlist", use_container_width=True):
            _radar_watchlist_add(pick)
        if c2.button("🤖 一键 AI 诊股", key="market_radar_compare_ai", use_container_width=True):
            _open_ai_from_radar(pick, labels.display_label(pick, name_map.get(pick)))
        st.download_button(
            "下载双策略对比 CSV",
            data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="market_radar_compare_%s.csv" % str(result.get("scan_date")).replace("-", ""),
            mime="text/csv",
            key="market_radar_compare_csv",
        )
        if breach.get("blocked"):
            st.error(
                "组合存在止损击穿（%s），对比候选只做研究展示，不能带入风控新增买入。"
                % "、".join(breach.get("symbols") or [])
            )
    concepts = list(result.get("concept_strength") or [])
    if concepts:
        st.markdown("**概念强度 Top 10**（按所属概念内涨停/强势家数统计）")
        st.dataframe(
            pd.DataFrame(
                [
                    {"概念": c.get("name"), "涨停家数": c.get("limit_up_count"), "强势家数": c.get("strong_count")}
                    for c in concepts[:10]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    errors = list(result.get("errors") or [])
    warnings = list(result.get("warnings") or [])
    if errors or warnings:
        with st.expander("双策略扫描降级明细（errors=%d / warnings=%d）" % (len(errors), len(warnings))):
            for warning in warnings:
                st.warning(str(warning))
            if errors:
                st.dataframe(pd.DataFrame(errors), hide_index=True, use_container_width=True)
    st.caption(
        "稳健性只表示参数邻域内信号是否仍然成立，不是收益预测；"
        "全市场对比只做候选筛选，不是买卖指令，实盘开关始终关闭。"
    )


def _sell_global_risk_panel() -> None:
    """Page-level macro risk, using macro_context as the only risk source."""
    st.subheader("全局宏观风控（独立展示）")
    risk: Dict[str, Any] = {}
    risk_error = ""
    try:
        risk = sell_radar.global_risk() or {}
    except Exception as exc:  # noqa: BLE001 - advisory panel must not block
        risk_error = str(exc)
    view = _macro_risk_view()

    c1, c2, c3 = st.columns(3)
    temp = _macro_num(risk.get("temperature"))
    if temp is None:
        c1.metric("大盘温度", "暂缺")
    else:
        c1.metric(
            "大盘温度",
            "%.1f" % temp,
            help="本地大盘温度快照；缺失时只显示暂缺，不猜值。",
        )
    pos = risk.get("suggested_position")
    c2.metric("建议总仓位", ("%d 成" % int(pos)) if pos else "—")
    basis_alert = bool(
        view
        and any(
            "期指" in str(event.get("title") or "")
            for event in (view.get("events") or [])
            if isinstance(event, dict)
        )
    )
    if view is None:
        c3.metric("期指贴水", "暂缺")
    else:
        c3.metric("期指贴水", "超阈值" if basis_alert else "未见极端")

    if risk_error:
        st.warning("大盘温度/建议仓位读取失败：%s。个股卖出信号不受影响。" % risk_error)
    heat_warning = str(risk.get("heat_warning") or "").strip()
    if heat_warning:
        st.warning(heat_warning)

    if view is None:
        st.warning(
            "宏观风险快照暂缺：未读取到 data/cache/macro_context.json，"
            "无法判断期指与外盘风险，本面板不显示绿色通过。"
        )
    else:
        level = str(view.get("risk") or "低")
        summary = str(view.get("summary") or "").strip()
        if level == "高":
            st.error("宏观风险等级：高。%s" % summary)
        elif level == "中":
            st.warning("宏观风险等级：中。%s" % summary)
        elif not heat_warning:
            st.success(
                "宏观风险等级：低，未触发全局宏观风控阈值。%s"
                % str(view.get("external_text") or "")
            )
        else:
            st.info("宏观风险等级：低；大盘温度提示见上。")

    st.caption(
        "口径：风险等级、期指贴水与外盘涨跌统一来自 data/cache/macro_context.json（与「宏观外脑」同源）；"
        "大盘温度与建议仓位来自本地大盘快照。该面板只给出整体仓位提示，不写进任何个股信号，也不产生订单。"
        "温度日期：%s。"
        % (risk.get("temperature_date") or "暂缺")
    )


def _sell_radar_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in result.get("matches") or []:
        rows.append({
            "代码": item.get("symbol"),
            "名称": item.get("name"),
            "类型": item.get("type"),
            "最新价": "%.3f" % float(item.get("price") or 0.0),
            "持仓成本": (
                "—" if item.get("cost") is None else "%.4f" % float(item["cost"])
            ),
            "浮盈亏": (
                "—" if item.get("pnl") is None
                else "%.2f 元（%.2f%%）" % (
                    float(item["pnl"]), float(item.get("pnl_pct") or 0.0) * 100.0
                )
            ),
            "建议动作": item.get("action"),
            "触发原因": item.get("reason"),
            "级别": {
                "red": "🔴 高", "yellow": "🟡 中", "orange": "🟠 低"
            }.get(str(item.get("severity")), "—"),
            "操作": "🤖 去诊断",
        })
    return rows


def _render_sell_radar(params: Dict[str, Any]) -> None:
    st.subheader("卖出扫描 · 持仓止盈止损 / 自选趋势破位")
    st.caption(
        "持仓股：优先检查账本 ATR×2 止损价，其次检查浮盈状态下的布林中轨/RSI 出场。"
        " 自选股：无成本，只看收盘有效跌破 MA60（至少低 0.5%）且成交量大于前 5 日均量 1.5 倍。"
        " 本页只读本地 PIT 缓存与本地账本，不联网、不下单。"
    )
    clicked = st.button("扫描卖出风险", type="primary", key="sell_radar_scan")
    if clicked:
        try:
            with st.spinner("读取本地 none 缓存与持仓账本，计算卖出风险…"):
                result = sell_radar.scan_sell(params=params)
                saved = sell_radar.save_scan(result)
            st.session_state["sell_radar_result"] = saved["payload"]
            st.session_state["sell_radar_path"] = saved["path"]
        except Exception as exc:  # noqa: BLE001
            st.error("卖出扫描失败：%s" % exc)
            return

    result = st.session_state.get("sell_radar_result")
    if not result:
        st.caption("点击按钮后，系统会扫描当前持仓与全部自选股；未触发的标的不出现在结果表。")
        return
    try:
        if result.get("params") != sell_radar.normalize_params(params):
            st.warning("回测页参数已变化；下面是上一次卖出扫描的旧参数结果，请重新扫描。")
    except Exception:
        pass

    a, b, c, d = st.columns(4)
    a.metric("持仓股", int(result.get("holdings_total") or 0))
    b.metric("自选股", int(result.get("watch_total") or 0))
    c.metric("触发风险", int(result.get("triggered") or 0))
    d.metric("扫描日", result.get("scan_date") or "-")
    st.caption(
        "本次卖出雷达扫描日：%s（本地 none 缓存最新交易日；滞后标的单独列出）。"
        % (result.get("scan_date") or "-")
    )

    matches = result.get("matches") or []
    if matches:
        sell_rows = _sell_radar_rows(result)
        sell_symbols = [str(x.get("symbol")) for x in matches]
        st.dataframe(
            pd.DataFrame(sell_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "操作": st.column_config.ButtonColumn(
                    "操作",
                    type="tertiary",
                    on_click=_open_ai_from_table,
                    args=("sell_radar_ai_btn", sell_symbols),
                    key="sell_radar_ai_btn",
                )
            },
        )
        for item in matches[:10]:
            severity = str(item.get("severity") or "")
            text = "%s %s · %s：%s" % (
                item.get("action") or "风险",
                item.get("symbol") or "",
                item.get("name") or "",
                item.get("reason") or "",
            )
            if severity == "red":
                st.error(text)
            elif severity == "yellow":
                st.warning(text)
            else:
                st.info(text)
        pick = st.selectbox(
            "选择触发标的",
            [str(x.get("symbol")) for x in matches],
            format_func=lambda s: next(
                (
                    "%s %s · %s" % (s, x.get("name"), x.get("action"))
                    for x in matches if str(x.get("symbol")) == s
                ),
                s,
            ),
            key="sell_radar_pick",
        )
        item = next(x for x in matches if str(x.get("symbol")) == pick)
        c1, c2, c3 = st.columns(3)
        if c1.button("生成卖出诊断 Prompt", key="sell_prompt_generate", use_container_width=True):
            try:
                text = sell_radar.build_sell_prompt(item, scan=result)
                path = sell_radar.export_prompt(item, text)
                st.session_state["sell_prompt_payload"] = {
                    "symbol": pick,
                    "text": text,
                    "path": str(path),
                }
            except Exception as exc:  # noqa: BLE001
                st.error("生成卖出诊断 Prompt 失败：%s" % exc)
        if str(item.get("type")) == sell_radar.HOLD_TYPE:
            if c2.button("记入平仓流水", key="sell_to_close", use_container_width=True):
                _open_sell_dialog(item, result)
        else:
            if c2.button("移出自选", key="sell_watch_remove", use_container_width=True):
                try:
                    data.remove_from_watchlist(pick)
                    st.session_state["radar_flash"] = {
                        "level": "success",
                        "text": "已把 %s 移出自选（历史缓存保留）。" % pick,
                    }
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error("移出自选失败：%s" % exc)
        if c3.button("回到买入扫描", key="sell_back_buy", use_container_width=True):
            st.session_state["radar_mode"] = "🔘 买入扫描（超卖）"
            st.rerun()

        payload = st.session_state.get("sell_prompt_payload") or {}
        if payload.get("symbol") == pick and payload.get("text"):
            st.caption("Prompt 已保存到：%s" % payload.get("path"))
            _ai_copy_button(str(payload["text"]))
            st.download_button(
                "⬇️ 导出卖出 Prompt Markdown",
                data=str(payload["text"]).encode("utf-8"),
                file_name=Path(str(payload.get("path") or "sell_prompt.md")).name,
                mime="text/markdown",
                key="sell_prompt_download",
            )
            with st.expander("卖出诊断 Prompt 预览", expanded=False):
                st.code(str(payload["text"]), language="markdown")

        st.download_button(
            "下载卖出扫描 CSV",
            data=sell_radar.scan_csv(result).encode("utf-8-sig"),
            file_name="sell_radar_%s.csv" % str(result.get("scan_date")).replace("-", ""),
            mime="text/csv",
            key="sell_radar_csv",
        )
    else:
        st.info("扫描日没有触发持仓止损/止盈或自选 MA60 趋势破位的标的。")

    laggards = result.get("laggards") or []
    if laggards:
        st.warning(
            "以下标的数据滞后，已跳过：%s"
            % "、".join(
                "%s %s（最新至 %s）" % (
                    str(x.get("symbol") or "-"), str(x.get("name") or ""),
                    str(x.get("last_bar") or "-")[5:],
                )
                for x in laggards
            )
        )
    with st.expander("卖出扫描范围与数据版本", expanded=False):
        st.json({
            "scan_date": result.get("scan_date"),
            "scan_date_coverage": result.get("scan_date_coverage"),
            "latest_cache_day": result.get("latest_cache_day"),
            "symbols_total": result.get("symbols_total"),
            "evaluated": result.get("evaluated"),
            "triggered": result.get("triggered"),
            "params": result.get("params"),
            "path": st.session_state.get("sell_radar_path"),
        })
        if result.get("skipped"):
            st.dataframe(pd.DataFrame(result["skipped"]), hide_index=True, width="stretch")
        if result.get("errors"):
            st.error("有标的卖出扫描失败（不会用合成数据补）：")
            st.dataframe(pd.DataFrame(result["errors"]), hide_index=True, width="stretch")
    st.caption("卖出雷达只做风险预警，不是实盘指令；实盘开关始终关闭，所有执行仍为 dry-run。")


def _render_watchlist_compare(result: Dict[str, Any]) -> None:
    """Watchlist compare view: overlap and one-sided candidates stay on one page."""
    compare = result.get("compare") or {}
    summary = compare.get("summary") or result.get("triggered") or {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("布林候选", summary.get("bollinger", 0))
    m2.metric("动量候选", summary.get("momentum", 0))
    m3.metric("重叠", summary.get("overlap", 0))
    m4.metric("仅布林", summary.get("bollinger_only", 0))
    m5.metric("仅动量", summary.get("momentum_only", 0))
    scan_dates = compare.get("scan_dates") or {}
    st.caption(
        "扫描日 布林 %s ｜ 动量 %s。重叠表示两套规则在同一交易日都触发，"
        "不代表收益更高；稳健性只是参数邻域敏感性。"
        % (scan_dates.get("bollinger") or "—", scan_dates.get("momentum") or "—")
    )
    rows = []
    for item in compare.get("rows") or []:
        sym = str(item.get("symbol"))
        rows.append(
            {
                "标的": labels.display_label(sym, item.get("name")),
                "股票代码": sym,
                "股票名称": item.get("name"),
                "重叠": "✅ 双策略" if item.get("overlap") else "单策略",
                "布林稳健性": radar_strategy.robustness_text(item.get("bollinger_robustness")),
                "动量稳健性": radar_strategy.robustness_text(item.get("momentum_robustness")),
                "布林原因": item.get("bollinger_reason") or "—",
                "动量原因": item.get("momentum_reason") or "—",
            }
        )
    if not rows:
        st.info("本次对比没有股票触发任何一套策略。")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    name_map = {str(item.get("symbol")): item.get("name") for item in compare.get("rows") or []}
    symbols = [str(item.get("symbol")) for item in compare.get("rows") or []]
    pick = st.selectbox(
        "选择对比候选",
        symbols,
        format_func=lambda s: labels.display_label(s, name_map.get(s)),
        key="radar_compare_pick",
    )
    c1, c2 = st.columns(2)
    if c1.button("加入自选", key="radar_compare_watchlist", use_container_width=True):
        _radar_watchlist_add(pick)
    if c2.button("🤖 一键 AI 诊股", key="radar_compare_ai", use_container_width=True):
        _open_ai_from_radar(pick, labels.display_label(pick, name_map.get(pick)))
    st.download_button(
        "下载双策略对比 CSV",
        data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
        file_name="radar_compare_%s.csv" % str(result.get("scan_date") or "").replace("-", ""),
        mime="text/csv",
        key="radar_compare_csv",
    )
    for leg_label, leg in (("布林带", result.get("bollinger")), ("动量突破", result.get("momentum"))):
        leg = leg or {}
        if not leg.get("ok"):
            st.warning("%s腿扫描失败：%s" % (leg_label, leg.get("error") or "未知错误"))
        elif leg.get("errors"):
            with st.expander("%s腿降级明细（%d 项）" % (leg_label, len(leg["errors"]))):
                st.dataframe(pd.DataFrame(leg["errors"]), hide_index=True, width="stretch")
    st.caption(
        "对比只展示同一交易日两套规则的触发情况，不是买卖指令；"
        "稳健性不是收益预测，实盘开关始终关闭。"
    )


def _page_radar_body() -> None:
    # Header and the page-level section switch are rendered by page_radar().
    radar_flash = st.session_state.pop("radar_flash", None)
    if radar_flash:
        if str(radar_flash.get("level")) == "error":
            st.error(str(radar_flash.get("text") or ""))
        else:
            st.success(str(radar_flash.get("text") or ""))
    st.info(
        "自选股范围只读本地 none（未复权、严格 PIT）日线缓存；全市场范围读本地 DuckDB 全市场日线。"
        " 两种范围都不联网刷新、不下单；信号在收盘后确认，下一交易日开盘才可能成交。"
    )
    _sell_global_risk_panel()
    mode = st.radio(
        "雷达模式",
        ["🔘 买入扫描（超卖）", "🔘 卖出扫描（风险）"],
        horizontal=True,
        key="radar_mode",
        help="买入扫描沿用原布林带下轨 + RSI 逻辑；卖出扫描按持仓/自选差异化判定，只做风险预警。",
    )
    breach = _portfolio_breach_banner()
    if str(mode).startswith("🔘 卖出"):
        try:
            sell_clean = radar.normalize_params(_radar_params())
        except Exception as exc:
            st.error("卖出雷达参数不合法：%s" % exc)
            return
        _render_sell_radar(sell_clean)
        st.caption("卖出雷达只做风险预警，不执行交易；实盘开关始终关闭。")
        return

    strategy_choice = st.radio(
        "买入策略",
        [label for label, _ in RADAR_STRATEGY_CHOICES],
        horizontal=True,
        key="radar_strategy_mode",
        help="布林带做超卖均值回归，动量突破做强势延续；双策略对比会在同一批标的上分别计算并标出重叠候选。",
    )
    strategy = next(value for label, value in RADAR_STRATEGY_CHOICES if label == strategy_choice)
    compare_mode = strategy == radar_strategy.COMPARE_MODE
    _init_radar_param_state()
    _render_radar_param_controls()
    try:
        if compare_mode:
            clean_b = radar.normalize_params(
                _radar_page_params(radar_strategy.STRATEGY_BOLLINGER),
                strategy=radar_strategy.STRATEGY_BOLLINGER,
            )
            clean_m = radar.normalize_params(
                _radar_page_params(radar_strategy.STRATEGY_MOMENTUM),
                strategy=radar_strategy.STRATEGY_MOMENTUM,
            )
            clean = clean_b
        else:
            clean = radar.normalize_params(_radar_page_params(strategy), strategy=strategy)
    except Exception as exc:
        st.error("当前雷达参数不合法：%s" % exc)
        return
    st.caption(
        "参数来源：本页独立设置（默认继承回测页的布林参数，动量参数使用策略默认值）；"
        "本页改动不会写回回测页。雷达只使用策略内置信号，外部信号 CSV 不参与扫描。"
    )
    if compare_mode:
        _radar_rule_metrics(clean_b, clean_m)
    else:
        _radar_rule_metrics(clean)
    st.caption("扫描不会写缓存、不会启动回测、不会调用模拟执行器；稳健性只是参数邻域敏感性，不是收益预测。")

    with st.expander("基本面因子缓存（自选 + 流动性前 300 · 周更）", expanded=False):
        from workbench.core import factor_engine

        st.caption(
            "V6.13.0：只对自选股与流动性前 300 只抓取 PE(TTM)/ROE/营收同比，"
            "落盘 data/factor_cache.sqlite；单只 7 天内不重复抓取。"
            "全市场雷达只读这份缓存，绝不对 1000 只实时拉财务数据。"
        )
        if st.button("更新基本面缓存", key="factor_refresh_btn", use_container_width=True):
            pool = factor_engine.build_universe(
                data.WATCHLIST, factor_engine.liquidity_pool(300)
            )
            with st.spinner("正在抓取 %d 只的基本面快照…" % len(pool)):
                report = factor_engine.refresh(pool)
            st.success(
                "已更新 %d 只（%d 只命中周缓存，%d 只无报表数据）"
                % (
                    len(report.get("updated") or []),
                    len(report.get("cached") or []),
                    len(report.get("missing") or []),
                )
            )
            for warning in report.get("warnings") or []:
                st.caption("· " + str(warning))


    scope = st.radio(
        "扫描范围",
        ["自选股（本地 PIT 缓存）", "全市场流动性前 1000 只（DuckDB）"],
        horizontal=True,
        key="radar_scope",
        help="自选股沿用逐只 PIT 缓存校验；全市场使用本地 DuckDB 全市场日线，不改变 PIT 审计与回测口径。",
    )
    if scope.startswith("全市场"):
        if compare_mode:
            _market_radar_compare_panel(clean_b, clean_m, breach)
        else:
            _market_radar_panel(clean, breach)
        return

    if compare_mode:
        if st.button("扫描自选股并对比两套策略", type="primary", key="radar_scan_compare"):
            try:
                with st.spinner("读取本地 none 缓存，分别计算布林带与动量突破…"):
                    result = radar.scan_all_compare(params=clean_b)
                    mapping = _tag_map_safe()
                    for leg in (result.get("bollinger"), result.get("momentum")):
                        for match in (leg or {}).get("matches") or []:
                            match["tag"] = mapping.get(
                                str(match.get("symbol")), tags.DEFAULT_TAG
                            )
                st.session_state["radar_compare"] = result
            except Exception as exc:
                st.error("对比扫描失败：%s" % exc)
                return
        compare_result = st.session_state.get("radar_compare")
        if not compare_result:
            st.caption(
                "点击按钮后，系统会分别用两套策略扫描同一批自选股，"
                "并标出重叠候选、仅布林候选与仅动量候选。"
            )
            return
        _render_watchlist_compare(compare_result)
        return

    clicked = st.button("扫描全部自选股", type="primary", key="radar_scan")
    if clicked:
        try:
            with st.spinner(
                "读取本地 none 缓存，计算 %s…"
                % radar_strategy.strategy_label(clean["strategy"])
            ):
                result = radar.scan_all(params=clean)
                mapping = _tag_map_safe()
                for match in result.get("matches") or []:
                    match["tag"] = mapping.get(
                        str(match.get("symbol")), tags.DEFAULT_TAG
                    )
                saved = radar.save_scan(result)
            st.session_state["radar_result"] = saved["payload"]
            st.session_state["radar_path"] = saved["path"]
            radar_review.record_scan_safe(saved.get("payload") or result, "watchlist")
        except Exception as exc:
            st.error("扫描失败：%s" % exc)
            return

    result = st.session_state.get("radar_result")
    if not result:
        st.caption(
            "点击按钮后，系统会读取本地全部自选股的最后一根日线；"
            "只展示收盘已触发入场条件的股票，未触发的不会出现在表里。"
        )
        return

    if result.get("params") != clean:
        st.warning("本页参数已变化；下面是上一次扫描的旧参数结果，请重新点击扫描。")
    _macro_radar_warning()

    a, b, c, d = st.columns(4)
    a.metric("自选股", result.get("symbols_total", 0))
    b.metric("完成计算", result.get("evaluated", 0))
    c.metric("触发入场", result.get("triggered", 0))
    d.metric("扫描日", result.get("scan_date", "-"))
    st.caption(
        "本次雷达扫描日：%s（本地 none 缓存最新交易日；数据滞后的标的会单独列出）。"
        % result.get("scan_date", "-")
    )
    today = date.today().strftime("%Y-%m-%d")
    if result.get("scan_date") != today:
        st.warning(
            "本地 none 缓存最新交易日是 %s；今天 %s。本页不联网刷新，"
            "结果只代表该交易日收盘，不是实时行情。扫描覆盖 %d/%d 只。"
            % (
                result.get("scan_date"),
                today,
                int(result.get("scan_date_coverage") or 0),
                int(result.get("symbols_total") or 0),
            )
        )
    if result.get("matches"):
        held_map = _portfolio_held_symbols()
        radar_codes = [str(x.get("symbol")) for x in result["matches"]]
        radar_dragon = _dragon_for_codes(radar_codes, result.get("scan_date"))
        radar_anomaly = _anomaly_for_codes(radar_codes, result.get("scan_date"))
        try:
            radar_sector_map = {
                str(row.get("symbol")): row
                for row in sector_classifier.get_sector_info_many(
                    radar_codes,
                    names={str(x.get("symbol")): str(x.get("name") or "") for x in result["matches"]},
                    allow_network=True, include_concepts=False, write=True,
                )
            }
        except Exception:
            radar_sector_map = {}
        fundamental = _fundamental_score_map(radar_codes)
        rows = []
        for x in result["matches"]:
            sym = str(x.get("symbol"))
            held = sym in held_map
            anomaly_row = radar_anomaly.get(sym) or {}
            radar_sector = radar_sector_map.get(sym) or {}
            radar_sector_name = _radar_sector_name(sym, radar_sector)
            rows.append(
                {
                    "标的": labels.display_label(sym, x.get("name"), radar_sector_name),
                    "股票代码": sym,
                    "股票名称": x.get("name"),
                    "所属板块": radar_sector_name,
                    "标签": x.get("tag") or tags.DEFAULT_TAG,
                    "策略": x.get("strategy_label") or radar_strategy.strategy_label(clean["strategy"]),
                    "稳健性": radar_strategy.robustness_text(x.get("robustness")),
                    "持仓对账": "已持仓/不可重复开仓" if held else "未持仓",
                    "当前价格": "%.3f" % float(x.get("price") or 0.0),
                    "基本面得分": _fundamental_text(fundamental.get(sym)),
                    "龙虎榜(近3日)": _dragon_badge(radar_dragon.get(sym)),
                    "官方异动": anomaly_row.get("tag_name") or "—",
                    "异动原因": anomaly_row.get("analysis_content") or "—",
                    "触发原因": x.get("reason"),
                    "操作": "🤖 去诊断",
                }
            )
        radar_symbols = [str(x.get("symbol")) for x in result["matches"]]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "操作": st.column_config.ButtonColumn(
                    "操作",
                    type="tertiary",
                    on_click=_open_ai_from_table,
                    args=("buy_radar_ai_btn", radar_symbols),
                    key="buy_radar_ai_btn",
                )
            },
        )
        st.caption(
            "“当前价格”是 %s 的收盘价；触发原因与稳健性也基于该收盘。"
            " 稳健性只表示参数邻域内信号是否仍然成立，不是收益预测。"
            " 已持仓标的不允许重复开仓；下一交易日开盘才可能成交，本页不产生订单。"
            % result.get("scan_date")
        )
        candidates = [
            str(x.get("symbol"))
            for x in result["matches"]
            if str(x.get("symbol")) not in held_map
        ]
        if candidates and breach.get("blocked"):
            st.error(
                "组合存在止损击穿（%s），雷达候选已阻断，不能带入风控新增买入。"
                "请先到“持仓”页处理存量持仓。" % "、".join(breach.get("symbols") or [])
            )
        elif candidates:
            pick = st.selectbox(
                "选择未持仓信号",
                candidates,
                format_func=lambda s: labels.display_label(s),
                key="radar_to_risk_pick",
            )
            c1, c2, c3, c4, c5 = st.columns(5)
            if c1.button("加入自选", key="radar_watchlist_btn", use_container_width=True):
                _radar_watchlist_add(pick)
            if c2.button("一键注入风控", key="radar_to_risk_btn", use_container_width=True):
                _jump_to_risk(pick, temporary=False, origin="雷达")
            if c3.button("一键注入资金分配器", key="radar_to_alloc_btn", use_container_width=True):
                st.session_state["risk_alloc_codes"] = [pick]
                st.session_state["risk_flash"] = "已把 %s 注入风控页资金分配器，可继续添加标的。" % labels.display_label(pick)
                st.session_state["pending_nav"] = "风控"
                st.rerun()
            if c4.button("🟢 买入建仓", key="radar_buy_btn", use_container_width=True):
                _open_buy_dialog(pick, str(result.get("scan_date") or date.today().isoformat()))
            if c5.button("🤖 一键 AI 诊股", key="radar_to_ai_btn", use_container_width=True):
                _open_ai_from_radar(pick, labels.display_label(pick, sector=labels.sector_name(pick)))
        else:
            st.info("本次全部触发标的都已在持仓台账中，按“不可重复开仓”处理。")
        sectors_text = "、".join(
            "%s %s → %s" % (
                x.get("symbol"), x.get("name"),
                sector_classifier.sector_for_symbol(x.get("symbol")),
            )
            for x in result["matches"]
        )
        st.info("本次触发标的所属板块：%s" % sectors_text)
        st.download_button(
            "下载扫描结果 CSV",
            data=radar.scan_csv(result).encode("utf-8-sig"),
            file_name="radar_%s.csv" % str(result.get("scan_date")).replace("-", ""),
            mime="text/csv",
            key="radar_csv",
        )
    else:
        st.info(
            "扫描日没有股票满足“%s”的入场条件。"
            % radar_strategy.strategy_label(clean["strategy"])
        )

    laggards = result.get("laggards") or []
    if laggards:
        detail = "、".join(
            "%s %s（最新至 %s）"
            % (
                str(x.get("symbol") or "-"),
                str(x.get("name") or ""),
                str(x.get("last_bar") or "-")[5:],
            )
            for x in laggards
        )
        st.warning("以下股票数据滞后，已跳过：%s" % detail)

    with st.expander("扫描范围与数据版本", expanded=False):
        st.caption(
            "共 %d 只本地标的，%d 只完成指标计算，%d 只触发入场；"
            " skipped=%d，errors=%d。"
            % (
                int(result.get("symbols_total") or 0),
                int(result.get("evaluated") or 0),
                int(result.get("triggered") or 0),
                len(result.get("skipped") or []),
                len(result.get("errors") or []),
            )
        )
        st.json(
            {
                "scan_date": result.get("scan_date"),
                "scan_date_coverage": result.get("scan_date_coverage"),
                "latest_cache_day": result.get("latest_cache_day"),
                "params": result.get("params"),
            }
        )
        refs = result.get("data_refs") or {}
        if refs:
            ref_rows = [
                {
                    "代码": sym,
                    "名称": info.get("name"),
                    "末根": info.get("last_bar"),
                    "行数": info.get("rows"),
                    "data_ref": info.get("data_ref"),
                }
                for sym, info in sorted(refs.items())
            ]
            st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")
        if result.get("skipped"):
            st.dataframe(pd.DataFrame(result["skipped"]), hide_index=True, width="stretch")
        if result.get("errors"):
            st.error("有标的扫描失败（不会用合成数据补）：")
            st.dataframe(pd.DataFrame(result["errors"]), hide_index=True, width="stretch")
        path = st.session_state.get("radar_path")
        if path:
            st.caption("扫描快照：%s" % path)
    st.caption("雷达只做候选筛选，不是买卖指令，不构成收益承诺；实盘开关始终关闭。")

BINDING_LABELS = {
    "1% ATR stop cap": "1% 止损上限",
    "20% position cap": "20% 仓位上限",
    "both caps equal": "两个上限相同",
    "20% position cap (ATR unavailable)": "20% 仓位（ATR 缺失）",
}


def page_radar() -> None:
    """V8.1.0: strategy scan and its historical review share one radar page."""
    st.header("雷达 · 海选与历史复盘")
    section = _section_switch("radar_section", RADAR_SECTIONS, "策略海选")
    if section == "历史复盘":
        page_review()
        return
    _page_radar_body()


def _binding_label(value: Any) -> str:
    text = str(value or "-")
    return BINDING_LABELS.get(text, text)


def _auto_run_manifest(auto_result: Dict[str, Any], capital: float) -> Optional[Dict[str, Any]]:
    """Turn the silent risk analysis into a run manifest for prompt section 3.

    V6.8.2: the top silent max_dd and section 3 must describe the exact same
    run.  The synthetic manifest therefore reuses the engine metrics instead of
    loading an unrelated persisted run with another capital / fee model.
    """
    if not isinstance(auto_result, dict) or not auto_result.get("ok"):
        return None
    metrics = auto_result.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return None
    data_ref = str(auto_result.get("data_ref") or "")
    if not data_ref:
        return None
    fee_model = auto_result.get("fee_model")
    label = str(auto_result.get("fee_model_label") or "")
    parameters = {
        "strategy_spec": auto_result.get("strategy") or {},
        "t_plus_1": True,
        "limit_filter": True,
        "initial_cash": float(capital),
        "position_pct": 1.0,
        "cost_bps": None,
        "fee_model": fee_model,
        "fee_model_label": label,
        "model_label": label,
        "cost_mode": "fee_model" if fee_model else "cost_bps",
    }
    return {
        "run_id": auto_result.get("run_id"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "engine": "dsh-quant BacktestEngine (daily, signal close -> next open)",
        "symbol": auto_result.get("symbol") or "",
        "period": {
            "first": auto_result.get("first_date"),
            "last": auto_result.get("last_date"),
            "bars": int(auto_result.get("bars") or 0),
        },
        "data_ref": data_ref,
        "data_sha": data_ref.rsplit("/", 1)[-1],
        "parameters": parameters,
        "metrics": dict(metrics),
        "drawdown_attribution": auto_result.get("drawdown_attribution") or {},
        "auto_generated": True,
    }


def _auto_strategy_analysis(symbol: str, as_of: Any, capital: float) -> Dict[str, Any]:
    """V5.3: silently backtest the default strategy in-process for the risk page.

    Cached per (symbol, as_of, capital) in session_state; read-only local cache,
    no run is persisted, and failures come back as ok=False with a reason.
    """
    cache = st.session_state.setdefault("risk_auto_cache", {})
    key = "%s|%s|%d" % (symbol, as_of, int(float(capital or 0.0)))
    if key not in cache:
        try:
            cache[key] = risk_auto.analyze_symbol(
                symbol,
                str(as_of),
                capital=float(capital or 0.0),
                fee_model=fees.default_fee_model(),
            )
        except Exception as exc:  # noqa: BLE001 - a broken cache must not white-screen
            cache[key] = {
                "ok": False,
                "reason": "无法计算历史回撤（%s: %s）" % (type(exc).__name__, exc),
                "max_dd": None,
                "trades": 0,
                "top_losses": [],
            }
    return cache[key]


def _stale_cache_warning(symbol: str) -> Optional[Dict[str, Any]]:
    """Yellow warning when the local CSV lags DuckDB's latest session."""
    if not symbol:
        return None
    try:
        if not market_dump.db_ready():
            return None
        duck_last = market_dump.latest_trade_date()
        status = cache_guard.stale_status(symbol, duck_last)
    except Exception:  # noqa: BLE001 - stale hint is advisory, never blocks
        return None
    if status.get("stale"):
        st.warning(
            "%s（本地缓存 %s，DuckDB 最新交易日 %s，滞后 %s 天）"
            % (
                cache_guard.STALE_MESSAGE,
                status.get("cache_last") or "-",
                status.get("duck_last") or "-",
                status.get("lag_days") if status.get("lag_days") is not None else "-",
            )
        )
    return status


def _render_correlation_pair(pair: Dict[str, Any]) -> None:
    line = "**%s × %s**：r = %.3f — %s" % (
        pair["name_a"],
        pair["name_b"],
        float(pair["r"]),
        pair["conclusion"],
    )
    if pair["level"] == "high":
        st.error(line)
    elif pair["level"] == "medium":
        st.warning(line)
    else:
        st.success(line)


def _render_correlation(result: Dict[str, Any], skip_high_pairs: bool = False) -> None:
    symbols = result["symbols"]
    names = result.get("names") or {}
    pairs = result.get("pairs") or []
    st.markdown("#### 检测结果")
    m1, m2, m3 = st.columns(3)
    m1.metric("参与标的", "%d 只" % len(symbols),
              help="自动读取当前全部持仓；每两只之间计算一次 Pearson 相关系数。")
    m2.metric("重叠交易日", "%d 天" % int(result.get("overlap_days") or 0),
              help="所有标的都有日收益率的共同日期数量；不足 30 天不计算。")
    m3.metric("回看窗口", "%d 天" % int(result.get("window_days") or 0),
              help="最多回看 120 个共同交易日；共同历史更短时按实际重叠期计算。")
    st.caption(
        "共同重叠期：%s ~ %s；as_of：%s；只读 none 缓存。"
        % (result.get("period_start"), result.get("period_end"), result.get("as_of"))
    )
    if int(result.get("raw_overlap_days") or 0) > int(result.get("overlap_days") or 0):
        st.caption(
            "原始交集 %d 天，本次取最近 %d 天。"
            % (int(result["raw_overlap_days"]), int(result["overlap_days"]))
        )

    if len(symbols) == 2:
        pair = pairs[0]
        st.metric(
            "皮尔逊相关系数",
            "%.3f" % float(pair["r"]),
            help="1 = 完全同涨同跌，0 = 没有线性关系，负值 = 反向波动。",
        )
        if not (skip_high_pairs and pair.get("level") == "high"):
            _render_correlation_pair(pair)
    else:
        labels = symbols
        matrix_df = pd.DataFrame(result["matrix"], index=labels, columns=labels)
        st.caption(
            "代码对照：" + "；".join("%s %s" % (s, names.get(s, s)) for s in symbols)
        )
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**相关系数矩阵**")
            st.dataframe(matrix_df.round(3), width="stretch")
            st.caption("对角线为 1；r 越接近 1，重合度越高。")
        with right:
            text = [
                ["%.2f" % float(result["matrix"][i][j]) for j in range(len(symbols))]
                for i in range(len(symbols))
            ]
            fig = go.Figure(
                go.Heatmap(
                    z=result["matrix"],
                    x=labels,
                    y=labels,
                    zmin=-1,
                    zmax=1,
                    colorscale=[
                        [0.0, "#16a34a"],
                        [0.5, "#fde68a"],
                        [1.0, "#dc2626"],
                    ],
                    text=text,
                    texttemplate="%{text}",
                    hovertemplate="%{x} × %{y}<br>r = %{z:.3f}<extra></extra>",
                    colorbar={"title": "r", "thickness": 12},
                )
            )
            fig.update_layout(
                height=390,
                margin={"l": 10, "r": 10, "t": 30, "b": 10},
                yaxis={
                    "type": "category",
                    "categoryorder": "array",
                    "categoryarray": labels,
                    "autorange": "reversed",
                },
                xaxis={
                    "type": "category",
                    "categoryorder": "array",
                    "categoryarray": labels,
                    "tickangle": 0,
                },
            )
            st.markdown("**热力图（红=高，绿=低）**")
            st.plotly_chart(fig, width="stretch")
        st.markdown("**两两结论**")
        for pair in pairs:
            if skip_high_pairs and pair.get("level") == "high":
                continue
            _render_correlation_pair(pair)

    overall = result.get("overall") or {}
    if len(symbols) > 2:
        if overall.get("level") == "high":
            st.error("防撞车结论：" + str(overall.get("conclusion")))
        elif overall.get("level") == "medium":
            st.warning("防撞车结论：" + str(overall.get("conclusion")))
        else:
            st.success("防撞车结论：" + str(overall.get("conclusion")))

    with st.expander("数据版本与计算口径"):
        payload = {
            "symbols": symbols,
            "names": names,
            "as_of": result.get("as_of"),
            "period": [result.get("period_start"), result.get("period_end")],
            "overlap_days": int(result.get("overlap_days") or 0),
            "raw_overlap_days": int(result.get("raw_overlap_days") or 0),
            "window_days": int(result.get("window_days") or 0),
            "method": result.get("method"),
            "cache": result.get("cache"),
            "thresholds": {"high": "> 0.8", "medium": "0.5 – 0.8", "low": "< 0.5"},
            "data_refs": result.get("data_refs"),
        }
        st.json(payload)
        ref_rows = []
        for symbol in symbols:
            info = (result.get("data_refs") or {}).get(symbol, {})
            ref_rows.append(
                {
                    "标的": symbol,
                    "名称": info.get("name") or names.get(symbol, symbol),
                    "data_ref": info.get("data_ref"),
                    "行数": info.get("rows"),
                    "PIT 严格": "PASS" if info.get("pit_strict") else "FAIL",
                }
            )
        st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")
    st.caption(
        "相关性只描述历史共同波动，会随市场状态变化；相关不等于因果，"
        "本页不产生订单、不调用模拟执行器，也不构成投资建议。"
    )


def _portfolio_correlation_panel(as_of: date, symbols: List[str]) -> None:
    """Auto-detect the full pairwise correlation matrix of current holdings."""
    with st.expander("持仓重合度检测（自动检测全部持仓）", expanded=True):
        st.caption(
            "自动读取当前全部持仓，计算两两之间过去 120 个共同交易日日收益率的 "
            "Pearson 相关系数；只读本地 none（未复权、严格 PIT）缓存，"
            "不联网、不改引擎、不下单。"
        )
        codes = sorted({str(s) for s in symbols if s})
        if len(codes) < 2:
            st.info("当前持仓不足 2 只，无法做重合度检测；至少需要 2 只已持仓标的。")
            return
        missing = [s for s in codes if not data.cache_exists(s, "none")]
        for symbol in missing:
            st.warning(
                "%s 缺少本地 none 缓存，暂不参与相关性检测；请先到数据页补齐。"
                % labels.display_label(symbol)
            )
        codes = [s for s in codes if s not in set(missing)]
        if len(codes) < 2:
            st.info("可参与检测的持仓不足 2 只，无法计算相关系数。")
            return
        signature = (tuple(codes), str(as_of), int(correlation.WINDOW_DAYS))
        if st.session_state.get("pf_corr_sig") != signature:
            with st.spinner("自动计算当前持仓两两相关系数..."):
                try:
                    result = correlation.compute_correlation_all(
                        codes, as_of=str(as_of), window_days=correlation.WINDOW_DAYS
                    )
                except correlation.InsufficientOverlap as exc:
                    st.session_state.pop("pf_corr_result", None)
                    st.session_state.pop("pf_corr_sig", None)
                    st.warning("数据不足，无法计算持仓重合度：%s" % exc)
                    return
                except Exception as exc:  # noqa: BLE001 - never break the portfolio page
                    st.session_state.pop("pf_corr_result", None)
                    st.session_state.pop("pf_corr_sig", None)
                    st.error("持仓重合度检测失败：%s" % exc)
                    return
                st.session_state["pf_corr_result"] = result
                st.session_state["pf_corr_sig"] = signature
        result = st.session_state.get("pf_corr_result")
        if not result:
            return
        high_pairs = [
            pair for pair in (result.get("pairs") or [])
            if pair.get("level") == "high"
        ]
        for pair in sorted(high_pairs, key=lambda p: -float(p.get("r") or 0.0)):
            st.error(
                "⚠️ %s 与 %s 高度重合（系数 %.3f），建议优化持仓结构。"
                % (
                    labels.display_label(pair.get("a"), pair.get("name_a")),
                    labels.display_label(pair.get("b"), pair.get("name_b")),
                    float(pair.get("r") or 0.0),
                )
            )
        if not high_pairs:
            st.success("未发现相关系数 > 0.8 的高度重合持仓。")
        _render_correlation(result, skip_high_pairs=True)


_COPY_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body { margin:0; padding:0; background:transparent;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  button { background:#ff4b4b; color:#fff; border:0; border-radius:8px;
           padding:9px 16px; font-size:14px; font-weight:600; cursor:pointer; }
  button:hover { background:#e63e3e; }
  #msg { margin-left:10px; font-size:13px; color:#5f6368; }
</style></head><body>
<button id="copy">📋 一键复制</button><span id="msg">复制后去网页版 DeepSeek 粘贴发送</span>
<script>
const TEXT = __PAYLOAD__;
const btn = document.getElementById("copy");
const msg = document.getElementById("msg");
function done(ok) {
  if (ok) {
    msg.textContent = "已复制，请去网页版 DeepSeek 粘贴发送";
    msg.style.color = "#0a7d32";
  } else {
    msg.textContent = "复制失败，请用下方代码块右上角的复制图标";
    msg.style.color = "#b42318";
  }
}
btn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(TEXT);
    done(true);
    return;
  } catch (err) {
    /* fall through to the legacy path */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = TEXT;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    done(ok);
  } catch (err2) {
    done(false);
  }
});
</script></body></html>"""


def _ai_copy_button(text: str) -> None:
    """Small clipboard button; the iframe never talks to a model API."""
    payload = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    components.html(_COPY_HTML.replace("__PAYLOAD__", payload), height=64, scrolling=False)


_AI_PROMPT_STATE_KEYS = (
    "ai_prompt_text",
    "ai_prompt_context",
    "ai_prompt_path",
    "ai_prompt_filename",
    "ai_prompt_symbol",
    "ai_prompt_as_of",
    "ai_prompt_generated_at",
    "ai_prompt_error",
    "ai_prompt_risk_signature",
)


def _clear_ai_prompt_state() -> None:
    """Drop every cached prompt field so a stale stock can never be displayed."""
    for key in _AI_PROMPT_STATE_KEYS:
        st.session_state.pop(key, None)


def _ai_missing_items(context: Dict[str, Any]) -> List[str]:
    """Human-readable missing inputs; the prompt itself still says “缺失”."""
    missing: List[str] = []
    if not (context or {}).get("backtest"):
        missing.append("回测记录")
    if not (context or {}).get("scan"):
        missing.append("参数扫描")
    if not (context or {}).get("market"):
        missing.append("当日大盘快照")
    indicators = (context or {}).get("indicators") or {}
    if not indicators.get("complete"):
        missing.append("决策日指标")
    sector = (context or {}).get("sector") or {}
    if sector.get("industry_missing"):
        missing.append("行业归属")
    return missing


def _with_prompt_header(text: str, header: List[str]) -> str:
    """V6.7.1: put the disclaimer first, then the target/risk header.

    ``build_prompt`` already emits the disclaimer, so strip that copy before
    prepending the final one. Keeping this in one helper prevents the two
    report-page prompt paths from drifting apart.
    """
    body = text or ""
    disclaimer = ai_prompt_builder.DISCLAIMER_BLOCK
    if body.startswith(disclaimer):
        body = body[len(disclaimer):].lstrip("\n")
    return disclaimer + "\n\n" + "\n".join(header) + "\n\n" + body

_AI_WORKBENCH_STATE_KEYS = (
    "ai_workbench_text",
    "ai_workbench_context",
    "ai_workbench_path",
    "ai_workbench_filename",
    "ai_workbench_symbol",
    "ai_workbench_as_of",
    "ai_workbench_mode",
    "ai_workbench_auto_error",
    "ai_workbench_intel_error",
    "ai_workbench_holographic_error",
    "ai_workbench_etf_error",
    "ai_workbench_error",
)


def _clear_ai_workbench_state() -> None:
    for key in _AI_WORKBENCH_STATE_KEYS:
        st.session_state.pop(key, None)


def _payload_has_unknown_thscode(payload: Any) -> bool:
    """True when an official stock endpoint rejected the symbol as unknown."""
    texts: List[str] = []

    def walk(value: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                texts.append(str(key))
                walk(item, depth + 1)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                walk(item, depth + 1)
        elif value is not None:
            texts.append(str(value))

    walk(payload)
    blob = " ".join(texts).lower()
    return (
        "unknown thscode" in blob
        or "code=1002" in blob
        or '"code": 1002' in blob
        or "target not found" in blob
    )


def _generate_ai_diagnosis_prompt(
    symbol: str,
    as_of: str,
    capital: float,
    *,
    diagnosis_mode: str = "scan",
    market_context: Optional[Dict[str, Any]] = None,
    position: Optional[Dict[str, Any]] = None,
    stop_mult: float = 2.0,
    holographic_network: bool = False,
    include_evidence: bool = True,
) -> Dict[str, Any]:
    """Build one AI prompt for either a research scan or a held position.

    V6.6.2: every failure is surfaced in the returned payload.  A missing
    history/backtest no longer aborts the prompt; it injects an explicit
    "cannot compute real max_dd" note and keeps the local indicators usable.
    """
    mode = "position" if (position is not None or diagnosis_mode == "position") else "scan"
    historical = research_clock.research_clock(as_of).historical
    auto_error = ""
    auto_dd = None
    auto_run = ""
    try:
        auto_result = _auto_strategy_analysis(symbol, as_of, float(capital))
    except Exception as exc:  # noqa: BLE001 - report the real error in the prompt
        auto_result = {
            "ok": False,
            "reason": "自动回测异常（%s: %s）" % (type(exc).__name__, exc),
        }
    if auto_result.get("ok"):
        auto_dd = float(auto_result["max_dd"])
        auto_run = "自动回测 %s~%s（%s 笔）" % (
            auto_result.get("first_date") or "-",
            auto_result.get("last_date") or "-",
            int(auto_result.get("trades") or 0),
        )
    else:
        auto_error = str(
            auto_result.get("reason")
            or "无法计算历史回撤（数据不足/无交易），已 fail closed"
        )
    auto_run_payload = _auto_run_manifest(auto_result, float(capital)) if auto_result.get("ok") else None
    dd_note = ""
    if not auto_error:
        dd_note = ""
    else:
        dd_note = (
            "该股历史数据不足，无法计算真实 max_dd，仅基于现有数据诊断"
            "（%s）" % auto_error
        )

    # V6.8.1: the robustness sweep is no longer optional.  It runs silently in
    # a child process with a hard 15s ceiling; a timeout degrades the prompt
    # instead of blocking the page or inventing statistics.
    auto_scan = None
    scan_timeout = False
    scan_error = ""
    scan_elapsed = None
    if auto_result.get("ok"):
        auto_data_ref = str(auto_result.get("data_ref") or "")
        if auto_data_ref:
            # V6.8.1: sweep the exact same PIT data_ref as the single backtest.
            # Timeouts are reported. Never change the requested scan window.
            timed_scan = param_scan.run_scan_with_timeout(
                auto_data_ref,
                timeout_seconds=15.0,
                rsi_window=14,
                rsi_entry=30.0,
                rsi_exit=50.0,
                cost_bps=10.0,
                t_plus_1=True,
                limit_filter=True,
                initial_cash=float(capital),
                position_pct=1.0,
            )
            scan_elapsed = timed_scan.get("elapsed_seconds")
            if timed_scan.get("ok") and isinstance(timed_scan.get("scan"), dict):
                auto_scan = timed_scan["scan"]
                auto_scan["symbol"] = symbol
                auto_scan["name"] = data.symbol_name(symbol, "qfq")
                auto_scan["auto_generated"] = True
                auto_scan["backtest_data_ref"] = auto_data_ref
                auto_scan["robustness"] = param_scan.robustness_stats(auto_scan)
            else:
                scan_timeout = bool(timed_scan.get("timed_out"))
                scan_error = str(
                    timed_scan.get("error")
                    or (param_scan.SCAN_TIMEOUT_MESSAGE if scan_timeout else "参数扫描失败")
                )
        else:
            scan_error = "自动回测缺少 data_ref，无法执行参数扫描"
    else:
        scan_error = "自动回测未通过，无法执行参数扫描"

    etf_route = asset_router.resolve(symbol, data.symbol_name(symbol, "qfq"))
    etf_active = bool(etf_route.get("is_etf"))
    etf_forced = False
    intel = None
    intel_error = None
    if not etf_active:
        try:
            official_ready = bool(_official_key_ready())
        except Exception as exc:  # noqa: BLE001 - show the real failure, never hide it
            official_ready = False
            intel_error = "官方 API 状态检查失败：%s: %s" % (type(exc).__name__, exc)
        if official_ready:
            try:
                intel = market_intel.collect_ai_intel(
                    symbol,
                    as_of,
                    radar_result=None if historical else (
                        st.session_state.get("market_radar_result")
                        or st.session_state.get("radar_result")
                    ),
                    concept_loader=None if historical else market_radar.concept_strength_for_day,
                )
            except Exception as exc:  # noqa: BLE001 - local-only prompt is still usable
                intel_error = "%s: %s" % (type(exc).__name__, exc)
            if _payload_has_unknown_thscode(intel):
                # V6.7.2 fallback: the stock endpoint rejected the thscode as
                # unknown, so the symbol behaves like a fund; switch routes and
                # never show the stock API error as "data missing".
                etf_active = True
                etf_forced = True
                etf_route = {
                    **etf_route,
                    "is_etf": True,
                    "asset_type": "etf",
                    "reason": "个股接口返回 Unknown thscode，自动切换为 ETF 模式",
                    "source": "fallback",
                }
                intel = None
                intel_error = None

    qty = int(position.get("shares") or 0) if position else 0
    holographic_bundle = None
    holographic_error = ""
    etf_bundle = None
    etf_error = ""
    if etf_active:
        try:
            etf_bundle = etf_intel.build(
                symbol,
                as_of,
                name=data.symbol_name(symbol, "qfq"),
                network=bool(holographic_network),
                force_etf=etf_forced,
            )
        except Exception as exc:  # noqa: BLE001 - ETF prompt remains usable
            etf_error = "%s: %s" % (type(exc).__name__, exc)
            etf_bundle = {
                "ok": False,
                "is_etf": True,
                "asset_type": "etf",
                "symbol": symbol,
                "as_of": as_of,
                "warnings": ["ETF 专属数据读取失败（%s）；第 6/7 节按暂缺呈现。" % etf_error],
            }
        if not etf_bundle.get("ok"):
            etf_error = etf_error or str(
                (etf_bundle.get("errors") or ["ETF 专属数据暂缺"])[0]
            )
    else:
        try:
            holographic_bundle = holographic.build(
                symbol,
                as_of,
                name=data.symbol_name(symbol, "qfq"),
                network=bool(holographic_network),
            )
        except Exception as exc:  # noqa: BLE001 - prompt remains usable without V6.7 data
            holographic_error = "%s: %s" % (type(exc).__name__, exc)
            holographic_bundle = {
                "ok": False,
                "symbol": symbol,
                "as_of": as_of,
                "warning": "全息坐标/筹码/事件数据读取失败（%s）；Prompt 第 7 节按暂缺呈现。" % holographic_error,
            }
    financial_bundle = None
    financial_error = ""
    if etf_active:
        financial_bundle = {
            "ok": False,
            "applicable": False,
            "financial_sector": False,
            "not_applicable": "ETF/基金不适用个股深度财务质量指标",
            "warnings": ["ETF 无个股三表，深度财务质量指标不适用。"],
        }
    else:
        try:
            financial_bundle = financial_deep.analyze(
                symbol,
                as_of,
                # The current sector dictionary is not a historical classification.
                sector="" if historical else (labels.sector_name(symbol) or ""),
                allow_network=bool(holographic_network),
            )
            if not financial_bundle.get("ok"):
                financial_error = str(
                    (financial_bundle.get("errors") or [{}])[0].get("error")
                    or financial_bundle.get("status")
                    or "深度财务数据暂缺"
                )
        except Exception as exc:  # noqa: BLE001 - never block the prompt
            financial_error = "%s: %s" % (type(exc).__name__, exc)
            financial_bundle = {
                "ok": False,
                "applicable": True,
                "financial_sector": False,
                "not_applicable": "",
                "metrics": {"status": "暂缺", "reasons": ["深度财务分析异常（%s）" % financial_error]},
                "forecast": {"ok": False, "status": "暂缺", "reason": "预期数据暂缺"},
                "target_price": {"ok": False, "status": "暂缺", "reason": "预期数据暂缺"},
                "audit": {"ok": False, "status": "暂缺", "reason": "外部审计暂缺"},
                "periods": [],
                "latest": {},
                "warnings": ["深度财务分析异常（%s）；Prompt 第 7 节按暂缺呈现。" % financial_error],
            }
    capital_bundle = None
    capital_error = ""
    if not etf_active:
        try:
            capital_bundle = capital_flow.build(
                symbol, as_of, network=bool(holographic_network),
            )
        except Exception as exc:  # noqa: BLE001 - capital flow is optional context
            capital_error = "%s: %s" % (type(exc).__name__, exc)
            capital_bundle = {
                "schema_version": "capital.flow.v1",
                "ok": False,
                "symbol": symbol,
                "as_of": as_of,
                "margin": {},
                "lhb": {},
                "errors": [{
                    "section": "capital_flow",
                    "category": "技术性失败",
                    "reason": "资金面数据读取失败（%s）" % capital_error,
                }],
                "missing": [{
                    "section": "capital_flow",
                    "category": "技术性失败",
                    "reason": "资金面数据读取失败（%s）" % capital_error,
                }],
                "summary_lines": [],
            }
    hsgt_bundle = None
    if not etf_active and not historical:
        try:
            hsgt_bundle = hsgt.prompt_payload(hsgt.load_snapshot())
            if isinstance(capital_bundle, dict):
                capital_bundle["hsgt"] = hsgt_bundle
        except Exception as exc:  # noqa: BLE001 - optional macro context
            hsgt_bundle = {
                "available": False,
                "reason": "沪深港通快照读取失败（%s: %s）" % (type(exc).__name__, exc),
            }
    context = ai_prompt_builder.collect_context(
        symbol,
        as_of=as_of,
        capital=float(capital),
        qty=qty,
        strategy_dd=auto_dd,
        auto_dd=auto_dd,
        auto_run=auto_run,
        total_loss=0.10,
        stop_mult=float(stop_mult),
        position=position,
        diagnosis_mode=mode,
        dd_note=dd_note,
        run=auto_run_payload if auto_run_payload is not None else ({} if dd_note else None),
        scan=auto_scan,
        scan_timeout=scan_timeout,
        scan_error=scan_error,
        intel=intel,
        holographic=holographic_bundle,
        etf=etf_bundle,
        capital_flow=capital_bundle,
        financial_deep=financial_bundle,
    )
    # V6.13.2: silent dual-strategy backtest (momentum breakout + RSI mean reversion)
    # is injected into Section 3 of the prompt.  ai_prompt_builder auto-refills the
    # PIT data_ref from the local none cache when the silent max_dd run failed;
    # failures degrade to "data missing" instead of inventing numbers.
    context["dual_strategy"] = ai_prompt_builder.dual_strategy_backtest(
        symbol,
        as_of=as_of,
        data_ref=str((auto_result or {}).get("data_ref") or ""),
        initial_cash=float(capital),
    )
    if not context["dual_strategy"].get("available"):
        context["warnings"] = list(context.get("warnings") or []) + [
            "双策略静默回测未完整生成；【双策略成绩单对比】按“数据缺失”呈现，不得编造。"
        ]
    # V7.4.0: robustness evidence. A user pin from the lab wins; without it the
    # suite runs here (cached per decision day) so the Prompt carries a verdict
    # instead of an empty section. Set lab_auto_suite=False to skip the run.
    try:
        context["lab_suite_pin"] = lab_suite.load_pin(symbol, as_of) or {}
        if historical and not research_clock.research_clock(as_of).available(
            context["lab_suite_pin"].get("imported_at") or context["lab_suite_pin"].get("saved_at")
        ):
            context["lab_suite_pin"] = {}
        elif not historical and not context["lab_suite_pin"]:
            context["lab_suite_pin"] = lab_suite.latest_pin(symbol) or {}
    except Exception:  # noqa: BLE001 - a broken pin is simply a miss
        context["lab_suite_pin"] = {}
    if context["lab_suite_pin"]:
        pin_record = context["lab_suite_pin"] or {}
        st.success(_lab_pin_detail(pin_record))
        if str(pin_record.get("as_of") or "")[:10] != str(as_of or "")[:10]:
            st.warning(
                "这份快照的 as_of 与本次决策日不一致，Prompt 会按“过期证据”降级，不得用来给新决策背书。"
            )
    elif bool(st.session_state.get("lab_auto_suite", True)):
        with st.spinner("正在跑双策略 WFA 鲁棒性套件（首次 10~60 秒，同一天重复点击走缓存）…"):
            try:
                context["lab_suite"] = lab_suite.run_suite(
                    symbol,
                    as_of=as_of,
                    initial_cash=float(capital),
                )
            except Exception as exc:  # noqa: BLE001 - never block the prompt
                context["lab_suite"] = {
                    "status": "insufficient",
                    "strategies": [],
                    "warnings": ["鲁棒性套件运行失败（%s: %s）" % (type(exc).__name__, exc)],
                }
    else:
        context["lab_suite"] = {"status": "insufficient", "strategies": [],
                                "warnings": ["已关闭自动套件，且没有手动导入快照"]}
    suite_info = context.get("lab_suite") or {}
    if suite_info and not context["lab_suite_pin"]:
        stamp = str(suite_info.get("data_stamp") or "")
        if stamp:
            parts = stamp.split("|")
            st.caption(
                "套件数据：%s 起 %s 根 · 指纹 %s · %s"
                % (parts[0], parts[1] if len(parts) > 1 else "?",
                   parts[2][:8] if len(parts) > 2 else "?",
                   "缓存命中（数据未变）" if suite_info.get("cached") else "本次重算（数据已刷新）"))
        else:
            st.caption("套件数据：旧缓存，没有数据指纹；下次运行会自动重算并标记。")
    if not context["lab_suite_pin"] and str(suite_info.get("status")) != "ok":
        context["warnings"] = list(context.get("warnings") or []) + [
            "鲁棒性套件未通过或未运行（%s）：%s；未检验不等于通过。" % (
                str(suite_info.get("status") or "unknown"),
                "；".join(str(x) for x in (suite_info.get("warnings") or [])) or "无细节",
            )
        ]
    if hsgt_bundle is not None:
        context["hsgt"] = hsgt_bundle
        if not hsgt_bundle.get("available"):
            context["warnings"] = list(context.get("warnings") or []) + [
                "沪深港通快照暂缺（%s）；第 6.2.1 节按“暂缺”呈现，不影响技术面与三闸。"
                % str(hsgt_bundle.get("reason") or "未刷新")
            ]
    if financial_error:
        context["warnings"] = list(context.get("warnings") or []) + [
            "深度财务质量读取失败（%s）；Prompt 第 7 节按“暂缺”呈现，不影响技术面与三闸。"
            % financial_error
        ]
    if capital_error:
        context["warnings"] = list(context.get("warnings") or []) + [
            "资金面数据读取失败（%s）；第 6.2 节按“暂缺”呈现，不影响其他维度。" % capital_error
        ]
    if dd_note:
        context["warnings"] = list(context.get("warnings") or []) + [dd_note]
    try:
        sector_monitor.record(symbol, context.get("sector") or {})
    except Exception:  # noqa: BLE001 - a monitor write must not block the prompt
        pass
    try:
        # Current rule state and alert logs are not historical snapshots.
        context["alerts"] = {"rules": [], "history": []} if historical else alerts.load()
    except Exception as exc:  # noqa: BLE001 - alerts must not block the prompt
        context["alerts"] = {"rules": [], "history": [], "error": "%s: %s" % (type(exc).__name__, exc)}
    try:
        context["prompt_evidence"] = (
            prompt_evidence.load_for(symbol, as_of=as_of)
            if include_evidence
            else {"symbol": symbol, "as_of": str(as_of)[:10], "count": 0, "records": []}
        )
    except Exception as exc:  # noqa: BLE001 - evidence must not block the prompt
        context["prompt_evidence"] = {
            "symbol": symbol, "as_of": str(as_of)[:10], "count": 0, "records": [],
            "error": "%s: %s" % (type(exc).__name__, exc),
        }
    if isinstance(market_context, dict) and str(market_context.get("symbol") or "") == str(symbol):
        _clock = research_clock.research_clock(as_of)
        if not historical or (
            _clock.has_day(market_context.get("as_of"), exact=True)
            and _clock.available(market_context.get("generated_at") or market_context.get("saved_at"))
        ):
            context["market_diagnosis"] = dict(market_context)
    text = ai_prompt_builder.build_prompt(context)
    gate3 = context.get("gate3") or {}
    decision = context.get("risk") or {}
    verdict = str(decision.get("verdict") or "UNKNOWN").upper()
    account = context.get("account") or {}
    header = []
    if mode == "position" and isinstance(position, dict):
        held = context.get("position") or {}
        header.extend([
            f"**【当前诊断持仓：{symbol} {context.get('name') or data.symbol_name(symbol, 'qfq') or symbol}】**",
            f"> 诊断模式：持仓体检 ｜ 决策日 as_of：{as_of} ｜ 生成时间：{datetime.now().isoformat(timespec='seconds')}",
            "> 账户总资产 %s 元 ｜ 持仓成本 %s 元 ｜ 持股 %s 股 ｜ 浮动盈亏 %s（%s）"
            % (
                format(float(capital), ",.2f"),
                format(float(position.get("buy_price") or 0.0), ",.4f"),
                int(position.get("shares") or 0),
                "{:+,.2f} 元".format(float(position.get("pnl") or 0.0)),
                _fmt_pct(position.get("pnl_pct")),
            ),
            f"> 总资产仓位占比 {_fmt_pct(held.get('weight'))} ｜ ATR×2 动态止损 {format(float(held.get('atr_stop_price') or 0.0), ',.4f') if held.get('atr_stop_price') is not None else '缺失'} ｜ 距动态止损空间 {_fmt_pct(held.get('distance_to_atr_stop_pct') / 100.0 if held.get('distance_to_atr_stop_pct') is not None else None)}",
        ])
    else:
        header.extend([
            f"**【当前诊断标的：{symbol} {context.get('name') or data.symbol_name(symbol, 'qfq') or symbol}】**",
            f"> 诊断模式：单票研究 ｜ 决策日 as_of：{as_of} ｜ 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        ])
    if auto_error:
        header.append("> ⚠️ %s" % dd_note)
        header.append(
            "> 自动回测未通过：%s；回测指标按缺失处理，不拿旧 run 冒充真实 max_dd。"
            % auto_error
        )
    elif mode == "position":
        header.append(
            f"> 静默风控：账户总资产 {format(float(capital), ',.2f')} 元 ｜ 自动回测 max_dd {_fmt_pct(auto_dd)}（{auto_run}） ｜ 当前持仓 {int(account.get('qty') or 0)} 股 ｜ 持仓市值占比 {_fmt_pct(gate3.get('exposure'))} ｜ 三闸结论 {'PASS' if gate3.get('passed') else 'BLOCK'}"
        )
    else:
        header.append(
            f"> 静默风控：总资金 {format(float(capital), ',.2f')} 元 ｜ 自动回测 max_dd {_fmt_pct(auto_dd)}（{auto_run}） ｜ 计划股数 {int(account.get('qty') or 0)} ｜ 三闸结论 {verdict}"
        )
    if auto_scan:
        robust_header = auto_scan.get("robustness") or {}
        header.append(
            f"> 参数扫描：400 组已自动完成（{scan_elapsed if scan_elapsed is not None else '-'}s）｜ 正收益 {robust_header.get('positive_cells', '-')}/{robust_header.get('cells', '-')}（{_fmt_pct(robust_header.get('positive_ratio'))}）｜ 中位夏普 {_fmt_num(robust_header.get('median_sharpe'), 3)} ｜ 结构 {robust_header.get('structure') or '-'} ｜ 孤岛：{'是' if robust_header.get('island') else '否'}"
        )
    elif scan_timeout or scan_error:
        header.append(
            "> ⚠️ 参数扫描未完成：%s；仅基于单次回测，Prompt 不包含稳健性统计。"
            % (scan_error or param_scan.SCAN_TIMEOUT_MESSAGE)
        )
    if etf_active:
        _etf = etf_bundle if isinstance(etf_bundle, dict) else {}
        _val = _etf.get("valuation") or {}
        _quote = _etf.get("quote") or {}
        _premium = _etf.get("premium_discount") or {}
        _index = _etf.get("tracking_index") or {}
        header.append(
            f"> 资产类型：ETF (交易型开放式指数基金) ｜ 跟踪指数 {_index.get('code') or (etf_route or {}).get('index_code') or '暂缺'} {_index.get('name') or _index.get('short') or ''} ｜ 指数 PE {_fmt_num(_val.get('pe_1'), 2) if _val.get('ok') else '暂缺'} ｜ 折溢价 {_fmt_pct((_premium.get('premium_pct') or 0.0) / 100.0) if _quote.get('ok') else '暂缺'}"
        )
    header.append(
        "> 第三闸：%sexposure %s ｜ 预期亏损 %s ｜ 容忍 %s ｜ %s"
        % (
            "当前持仓市值 / 账户总资产口径；" if mode == "position" else "",
            _fmt_pct(gate3.get("exposure")),
            _fmt_pct(gate3.get("projected")),
            _fmt_pct(gate3.get("tolerance")),
            "PASS" if gate3.get("passed") else "BLOCK",
        )
    )
    if intel:
        header.append(
            "> 官方六维情报：已注入；数据日 %s。API Key 不写入 Prompt。"
            % (intel.get("as_of") or as_of)
        )
    elif intel_error:
        header.append("> ⚠️ 官方六维情报获取失败：%s；本 Prompt 仅含本地数据。" % intel_error)
    header.append("> 本页只生成研究 Prompt，不执行回测引擎下单、不接券商、不产生实盘委托。")
    # V6.7.1: the disclaimer must be the literal first line of the exported
    # prompt, ahead of the target/header block.
    text = _with_prompt_header(text, header)
    path = ai_prompt_builder.export_prompt(context, text=text)
    return {
        "text": text,
        "context": context,
        "path": str(path),
        "filename": Path(path).name,
        "symbol": symbol,
        "as_of": as_of,
        "mode": mode,
        "auto_error": auto_error,
        "dd_note": dd_note,
        "intel_error": intel_error,
        "holographic_error": holographic_error,
        "etf_error": etf_error,
        "financial_error": financial_error,
        "prompt_evidence": context.get("prompt_evidence") or {},
        "is_etf": bool(etf_active),
    }


def _ai_data_gate_panel(symbol: str, as_of: str) -> None:
    """V7.6.0: show the pre-backtest data gate before generating the prompt."""
    cache_key = "ai_gate::%s::%s" % (symbol, str(as_of)[:10])
    gate = st.session_state.get(cache_key)
    if not isinstance(gate, dict):
        try:
            end = str(as_of)[:10]
            start = (datetime.fromisoformat(end) - timedelta(days=500)).date().isoformat()
            bars = bar_reader.market_bars(symbol, start, end, as_of=end)
            gate = preflight.check_bars(bars, as_of=end)
        except Exception as exc:  # noqa: BLE001 - gate is advisory on this page
            st.warning("数据体检未完成（不影响生成）：%s: %s" % (type(exc).__name__, exc))
            return
        st.session_state[cache_key] = gate
    if gate.get("ok"):
        st.success("数据体检通过：%d 根日线；生成 Prompt 前已检查重复日、异常价、缺口与时效。" % int(gate.get("rows") or 0))
    else:
        st.error("数据体检不通过：%s（仍可生成，但结论必须打折；建议先修数据）" % "；".join(gate.get("blocking") or []))
    warnings = gate.get("warnings") or []
    if warnings:
        st.caption("体检提醒（%d 条）：%s" % (len(warnings), "；".join(warnings[:2])))
    with st.expander("查看数据体检明细", expanded=False):
        st.write(gate.get("summary") or "—")
        for line in gate.get("blocking") or []:
            st.write("- 阻断：" + str(line))
        for line in warnings:
            st.write("- 提醒：" + str(line))
        if st.button("重新体检", key="ai_gate_refresh"):
            st.session_state.pop(cache_key, None)
            st.rerun()
    _evidence_save(
        "preflight",
        {
            "ok": bool(gate.get("ok")),
            "symbol": symbol,
            "rows": gate.get("rows"),
            "blocking": list(gate.get("blocking") or []),
            "warnings": list(warnings),
            "summary": gate.get("summary"),
            "checked_at": str(as_of)[:10],
        },
        symbol=symbol, as_of=str(as_of)[:10], note="生成 Prompt 前的数据体检",
        key="ai_preflight_save_evidence",
    )


def _prompt_evidence_panel(symbol: str, as_of: str) -> None:
    """V7.6.0: show saved cross-tool evidence and control prompt injection."""
    try:
        bundle = prompt_evidence.load_for(symbol, as_of=as_of)
    except Exception as exc:  # noqa: BLE001 - evidence must not block the page
        st.warning("读取已保存证据失败（不影响生成）：%s: %s" % (type(exc).__name__, exc))
        return
    records = bundle.get("records") or []
    stale = [item for item in records if item.get("stale") or item.get("as_of_mismatch")]
    header = "📎 已保存的研究/执行证据（%d 条）" % len(records)
    with st.expander(header, expanded=False):
        st.caption(
            "这些是你在组合、预警、策略实验室、数据页手动保存的结论。勾选后会把它们写入 Prompt 的"
            "【已保存的研究与执行证据】一节；它们不改变信号、撮合或账本。"
        )
        if not records:
            st.caption("当前标的还没有保存证据。去“组合”“策略实验室”“预警”等页面点“保存为 Prompt 证据”。")
        else:
            rows = []
            for record in records:
                flags = []
                if record.get("stale"):
                    age = record.get("age_days")
                    flags.append("过期%s" % ("" if age is None else " %.0f 天" % float(age)))
                if record.get("as_of_mismatch"):
                    flags.append("另一决策日 %s" % str(record.get("as_of") or "—"))
                rows.append({
                    "类型": record.get("label") or prompt_evidence.label_for(record.get("kind") or ""),
                    "范围": record.get("symbol") or "组合/账户",
                    "保存时间": record.get("saved_at") or "—",
                    "时效": "；".join(flags) or "有效",
                    "关键结论": prompt_evidence.summary_line(record),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if stale:
                st.warning("有 %d 条证据已过期或保存于另一决策日；Prompt 会标注，不能当作当前状态。" % len(stale))
        st.download_button(
            "⬇️ 导出证据包 JSON",
            json.dumps(bundle, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
            file_name="prompt_evidence_%s_%s.json" % (symbol or "all", str(as_of or "latest")[:10]),
            mime="application/json",
            key="ai_export_evidence_bundle",
            help="只导出本标的与组合级证据；含时效标记、保存时间和原始 payload，便于留档或复盘。",
        )
    st.checkbox(
        "把以上已保存证据写入 Prompt",
        value=True,
        key="ai_include_evidence",
        help="关闭后 Prompt 不引用任何已保存证据；重新生成后生效。",
    )


def _page_ai_advisor_body() -> None:
    """V6.6.2: one AI desk with research / held-position modes."""
    # Header and the page-level section switch are rendered by page_ai_advisor().
    st.caption(
        "支持“单票研究”与“持仓体检”。后台静默读取本地 PIT 数据、自动回测真实 max_dd、"
        "三闸预检与参数稳健性结论，生成可复制的诊断 Prompt。全程本地字符串拼接，"
        "不调用模型 API、不下单；实盘开关保持关闭。"
    )
    # V6.10.4: radar hand-off.  Consume the key immediately and pre-fill the
    # manual input before the widget is created, so a later manual entry cannot
    # inherit a stale code from another page.
    market_handoff = st.session_state.pop("ai_market_context", None)
    handoff = st.session_state.pop("ai_target_symbol", None)
    if handoff:
        handoff_symbol = str(handoff).strip()[:6]
        st.session_state["ai_diagnosis_mode"] = "🔘 单票研究"
        st.session_state["ai_symbol_manual"] = handoff_symbol
        _clear_ai_workbench_state()
        if (
            isinstance(market_handoff, dict)
            and str(market_handoff.get("symbol") or "") == handoff_symbol
        ):
            st.session_state["ai_market_context_active"] = dict(market_handoff)
            st.session_state["ai_handoff_flash"] = (
                "✅ 已从全市场诊断带入 %s（海选快照，不是买入信号），正在准备诊断。"
                % handoff_symbol
            )
        else:
            st.session_state.pop("ai_market_context_active", None)
            st.session_state["ai_handoff_flash"] = (
                "✅ 已从雷达带入 %s，正在准备诊断。" % handoff_symbol
            )
        st.session_state["ai_auto_generate"] = handoff_symbol

    flash = st.session_state.pop("ai_workbench_flash", None)
    if flash:
        st.success(str(flash))
    handoff_flash = st.session_state.pop("ai_handoff_flash", None)
    if handoff_flash:
        st.success(str(handoff_flash))

    mode_label = st.radio(
        "诊断模式",
        ["🔘 单票研究", "🔘 持仓体检"],
        horizontal=True,
        key="ai_diagnosis_mode",
        help="单票研究判断是否值得买入；持仓体检只读取当前账本持仓，给出持有/减仓/止损建议。",
    )
    mode = "position" if "持仓" in str(mode_label) else "scan"

    symbol = ""
    position_row: Optional[Dict[str, Any]] = None
    ledger: Optional[Dict[str, Any]] = None
    if mode == "scan":
        c1, c2 = st.columns([3, 2])
        with c1:
            picked = _symbol_selector("ai_symbol", "从当前自选股选择")
        with c2:
            manual = st.text_input(
                "或输入 6 位代码（优先级更高）",
                key="ai_symbol_manual",
                max_chars=6,
                placeholder="如 600519",
                help="输入 6 位数字后，本页优先使用该代码；代码可以不在自选股中，但必须有本地缓存。",
            )
        manual = str(manual or "").strip()
        if manual and (len(manual) != 6 or not manual.isdigit()):
            st.warning("请输入 6 位数字代码；当前仍使用下拉框选择的标的。")
            manual = ""
        symbol = manual or picked
        if not symbol:
            st.info("本地没有可用标的；请先到“数据”页加入自选股。")
            return
        if manual:
            st.caption("当前标的（手动输入）：%s %s" % (
                manual, data.symbol_name(manual, "none") or "名称缺失"
            ))
        cache_state = _ensure_ai_symbol_cache(symbol)
        if not cache_state.get("ok"):
            st.error(
                "未找到行情：%s。%s 请检查代码，或先在“数据”页确认数据源可用。"
                % (symbol, cache_state.get("error") or "本地/外部均未返回日线。")
            )
            return
        if cache_state.get("filled"):
            st.success(
                "✅ 已从本地/外部极速补齐标的缓存（none + qfq 双视图，SHA 已写入元数据）。"
            )
    else:
        try:
            ledger = portfolio.load()
        except Exception as exc:  # noqa: BLE001 - empty/broken ledger must be explicit
            st.error("读取持仓账本失败：%s: %s" % (type(exc).__name__, exc))
            return
        positions = [
            p for p in (ledger.get("positions") or [])
            if str(p.get("symbol") or "").strip() and int(p.get("shares") or 0) > 0
        ]
        if not positions:
            st.info("当前无持仓，请先去录入交易流水。")
            return
        option_map: Dict[str, Dict[str, Any]] = {}
        for pos in positions:
            label = labels.display_label(
                pos.get("symbol"), name=pos.get("name") or None
            )
            option_map[label] = pos
        picked_label = st.selectbox(
            "持仓标的（只读当前账本）",
            list(option_map.keys()),
            key="ai_position_symbol",
        )
        selected = option_map.get(str(picked_label)) or positions[0]
        symbol = str(selected.get("symbol") or "")
        if not symbol:
            st.error("持仓记录缺少股票代码，无法生成诊断。")
            return

    c3, c4 = st.columns([1, 1])
    requested_as_of = c3.date_input(
        "决策日 as_of",
        value=_default_date_range()[1],
        key="ai_workbench_date",
        help="所有本地行情、指标、回测与参数稳健性均严格截断到该日，不使用未来数据。",
    )
    as_of, date_note = _resolved_decision_date(symbol, requested_as_of)
    if date_note:
        st.info(date_note)
    market_context_for_prompt: Optional[Dict[str, Any]] = None
    active_market = st.session_state.get("ai_market_context_active")
    if (
        isinstance(active_market, dict)
        and mode == "scan"
        and str(active_market.get("symbol") or "") == str(symbol)
    ):
        market_context_for_prompt = dict(active_market)
        context_source = str(active_market.get("source") or "")
        context_is_wfa = context_source.startswith("策略实验室")
        context_label = "策略实验室 WFA 摘要" if context_is_wfa else "全市场诊断快照"
        context_id = (
            active_market.get("run_id") or active_market.get("fingerprint") or "未记录"
        )
        md1, md2, md3 = st.columns([4, 1, 1])
        md1.caption(
            "🧭 已带入%s：%s ｜ 生成时间 %s ｜ 批次/指纹 %s。"
            "只作研究线索，最终判断仍以本次 as_of 的 PIT 数据和三闸为准。"
            % (
                context_label,
                symbol,
                active_market.get("generated_at") or "未记录",
                context_id,
            )
        )
        if md2.button("回到全市场诊断", key="ai_market_back"):
            if not context_is_wfa and active_market.get("run_id"):
                st.session_state["research_handoff"] = {
                    "origin": "ai_back",
                    "run_id": str(active_market.get("run_id") or ""),
                    "generated_at": active_market.get("generated_at"),
                    "strategy": active_market.get("strategy"),
                    "source": context_source or "AI 诊股",
                }
            st.session_state["pending_nav"] = "全市场诊断"
            st.rerun()
        if md3.button("清除快照", key="ai_market_clear"):
            st.session_state.pop("ai_market_context_active", None)
            st.rerun()
    if mode == "scan":
        capital = c4.number_input(
            "总资金（元）",
            min_value=10000.0,
            max_value=100000000.0,
            value=200000.0,
            step=10000.0,
            key="ai_workbench_capital",
            help="用于三闸与自动回测；不会修改主账本。",
        )
    else:
        capital = 0.0
        c4.caption(
            "总资金自动取当前账户总资产；持仓数量、成本、浮盈亏只读本地账本，"
            "不会因为生成 Prompt 而修改台账。"
        )

    if mode == "position":
        try:
            valuation = portfolio.mark_to_market(ledger or {}, as_of=str(as_of))
        except Exception as exc:  # noqa: BLE001 - show the real valuation failure
            st.error("持仓估值失败：%s: %s" % (type(exc).__name__, exc))
            return
        row = next(
            (r for r in (valuation.get("positions") or []) if str(r.get("symbol")) == symbol),
            None,
        )
        if row is None:
            detail = "；".join(str(x) for x in (valuation.get("errors") or []))
            st.error(
                "持仓估值失败：%s 没有可用本地行情%s"
                % (symbol, ("（%s）" % detail) if detail else "")
            )
            return
        position_row = dict(row)
        try:
            price_info = data.price_atr(symbol, as_of=str(as_of))
            atr = price_info.get("atr14")
        except Exception as exc:  # noqa: BLE001 - ATR gap is shown, not hidden
            price_info = {}
            atr = None
            st.warning(
                "ATR(14) 读取失败，动态止损空间将显示“缺失”：%s: %s"
                % (type(exc).__name__, exc)
            )
        close = float(position_row.get("price") or price_info.get("price") or 0.0)
        atr_value = float(atr) if atr is not None else None
        stop_mult = 2.0
        atr_stop = (
            close - atr_value * stop_mult
            if atr_value is not None and atr_value > 0 else None
        )
        distance_atr_stop = (
            (close - atr_stop) / close * 100.0
            if (atr_stop is not None and close) else None
        )
        position_row.update({
            "atr": atr_value,
            "atr_stop_mult": stop_mult,
            "atr_stop_price": atr_stop,
            "distance_to_atr_stop_pct": distance_atr_stop,
            "total_assets": valuation.get("total_assets"),
            "weight": position_row.get("weight"),
        })
        try:
            peak_map = stop_rules.load_peak_highs([position_row], as_of=str(as_of))
            peak = (peak_map.get(symbol) or {}).get("peak_price")
            position_row["stop_advice"] = stop_rules.evaluate_position(
                position_row,
                as_of=str(as_of),
                trail_pct=0.08,
                max_holding_days=20,
                peak_price=peak,
            )
        except Exception as exc:  # noqa: BLE001 - advisory only, show the failure
            st.warning("移动止损建议计算失败：%s: %s" % (type(exc).__name__, exc))
        capital = float(valuation.get("total_assets") or 0.0)
        if capital <= 0:
            st.error("账户总资产为 0（现金与持仓市值均缺失），无法计算仓位占比与风控。")
            return
        m1, m2, m3, m4, m5 = st.columns(5)
        buy_price = float(position_row.get("buy_price") or 0.0)
        pnl = float(position_row.get("pnl") or 0.0)
        pnl_pct = position_row.get("pnl_pct")
        m1.metric(
            "持仓成本",
            "%.4f" % buy_price,
            delta="%d 股" % int(position_row.get("shares") or 0),
            delta_color="off",
        )
        m2.metric(
            "浮动盈亏",
            "{:+,.2f} 元".format(pnl),
            delta=_fmt_pct(pnl_pct),
            delta_color="normal" if pnl >= 0 else "inverse",
        )
        m3.metric(
            "总资产仓位占比",
            _fmt_pct(position_row.get("weight")),
            delta="总资产 %s" % format(capital, ",.2f"),
            delta_color="off",
            help="持仓市值 ÷ 当前账户总资产。",
        )
        m4.metric(
            "ATR×2 动态止损",
            ("%.4f" % atr_stop) if atr_stop is not None else "缺失",
            delta=("距止损 %s" % _fmt_pct(distance_atr_stop / 100.0))
            if distance_atr_stop is not None else "ATR 数据不足",
            delta_color="off",
            help="ATR×2 动态止损 = 现价 − 2 × ATR(14)；只用于本 Prompt 的风险空间展示。",
        )
        m5.metric(
            "距 ATR×2 止损空间",
            _fmt_pct(distance_atr_stop / 100.0) if distance_atr_stop is not None else "缺失",
            delta="现价 %s" % format(close, ",.4f"),
            delta_color="off",
        )
        st.caption(
            "持仓体检口径：账户总资产 %s 元 ｜ 持仓成本额 %s 元 ｜ 当前市值 %s 元 ｜ "
            "账本数据日 %s。"
            % (
                format(capital, ",.2f"),
                format(float(position_row.get("cost") or 0.0), ",.2f"),
                format(float(position_row.get("market_value") or 0.0), ",.2f"),
                position_row.get("price_date") or "缺失",
            )
        )

    st.checkbox(
        "允许 AI 诊断时自动跑鲁棒性套件（无手动导入快照时；同一天走缓存）",
        value=True,
        key="lab_auto_suite",
        help="关掉后，只有你在【策略实验室】点“导入本次结果到 Prompt”才会带入 WFA 证据。",
    )
    _ai_data_gate_panel(symbol, str(as_of))
    _prompt_evidence_panel(symbol, str(as_of))
    generate_clicked = st.button(
        "🔄 生成诊断", type="primary", use_container_width=True, key="ai_workbench_generate"
    )
    auto_target = str(st.session_state.get("ai_auto_generate") or "")
    auto_generate = bool(auto_target and auto_target == str(symbol))
    if auto_generate:
        st.session_state.pop("ai_auto_generate", None)
    if generate_clicked or auto_generate:
        _clear_ai_workbench_state()
        try:
            with st.spinner("正在静默回测并生成 Prompt…"):
                payload = _generate_ai_diagnosis_prompt(
                    symbol,
                    str(as_of),
                    float(capital),
                    diagnosis_mode=mode,
                    position=position_row,
                    market_context=market_context_for_prompt,
                    stop_mult=2.0,
                    holographic_network=True,
                    include_evidence=bool(st.session_state.get("ai_include_evidence", True)),
                )
            st.session_state["ai_workbench_text"] = payload["text"]
            st.session_state["ai_workbench_context"] = payload["context"]
            st.session_state["ai_workbench_path"] = payload["path"]
            st.session_state["ai_workbench_filename"] = payload["filename"]
            st.session_state["ai_workbench_symbol"] = payload["symbol"]
            st.session_state["ai_workbench_as_of"] = payload["as_of"]
            st.session_state["ai_workbench_mode"] = payload["mode"]
            st.session_state["ai_workbench_auto_error"] = payload.get("auto_error") or ""
            st.session_state["ai_workbench_intel_error"] = payload.get("intel_error") or ""
            st.session_state["ai_workbench_holographic_error"] = (
                payload.get("holographic_error") or ""
            )
            st.session_state["ai_workbench_etf_error"] = payload.get("etf_error") or ""
        except Exception as exc:  # noqa: BLE001 - show real failure, never fake a prompt
            st.session_state["ai_workbench_error"] = "%s: %s" % (type(exc).__name__, exc)
        st.rerun()

    bound_symbol = st.session_state.get("ai_workbench_symbol")
    bound_as_of = st.session_state.get("ai_workbench_as_of")
    bound_mode = st.session_state.get("ai_workbench_mode")
    if bound_symbol and (
        bound_symbol != symbol or bound_as_of != str(as_of) or bound_mode != mode
    ):
        _clear_ai_workbench_state()
        st.info("标的、决策日或诊断模式已变化，旧 Prompt 已清空；请重新点击“🔄 生成诊断”。")
    error = st.session_state.get("ai_workbench_error")
    if error:
        st.error("生成失败：%s" % error)
        return
    text = str(st.session_state.get("ai_workbench_text") or "")
    if not text:
        st.info("点击“🔄 生成诊断”后，本页才会读取本地数据；缺失项会明确写“缺失”，不会编造。")
        return

    auto_error = str(st.session_state.get("ai_workbench_auto_error") or "")
    if auto_error:
        st.error(
            "⚠️ 该股历史数据不足，无法计算真实 max_dd，仅基于现有数据诊断：%s"
            % auto_error
        )
    intel_error = str(st.session_state.get("ai_workbench_intel_error") or "")
    if intel_error:
        st.warning("官方六维情报获取失败（Prompt 已标注缺失）：%s" % intel_error)

    context = st.session_state.get("ai_workbench_context") or {}
    holographic_error = str(
        st.session_state.get("ai_workbench_holographic_error") or ""
    )
    if holographic_error:
        st.warning(
            "全息坐标/筹码/事件数据获取失败（Prompt 第 7 节已标注暂缺）：%s"
            % holographic_error
        )
    etf_error = str(st.session_state.get("ai_workbench_etf_error") or "")
    if etf_error:
        st.warning(
            "ETF 专属数据部分缺失（Prompt 第 6/7 节已标注“暂缺”或“不适用”）：%s"
            % etf_error
        )
    etf = context.get("etf") or {}
    if context.get("is_etf") and isinstance(etf, dict) and etf:
        etf_bits = []
        tracking = etf.get("tracking_index") or {}
        valuation = etf.get("valuation") or {}
        quote = etf.get("quote") or {}
        premium = etf.get("premium_discount") or {}
        flow = etf.get("fund_flow") or {}
        if tracking.get("code"):
            etf_bits.append("跟踪指数 %s" % tracking.get("code"))
        if valuation.get("ok") and valuation.get("pe_1") is not None:
            etf_bits.append("指数 PE %s" % _fmt_num(valuation.get("pe_1"), 2))
        if quote.get("ok"):
            etf_bits.append("现价 %s" % _fmt_num(quote.get("price"), 4))
            etf_bits.append("折溢价 %s%%" % _fmt_num(premium.get("premium_pct"), 2))
        if flow.get("ok") and flow.get("change_shares") is not None:
            etf_bits.append(
                "份额变化 %s 份" % format(int(flow.get("change_shares")), ",")
            )
        if etf_bits:
            st.caption("ETF 口径｜" + "｜".join(etf_bits))
    holo = context.get("holographic") or {}
    if isinstance(holo, dict) and holo:
        holo_bits = []
        long_term = holo.get("long_term") or {}
        for label, key in (("近1年", "year1"), ("近3年", "year3")):
            item = long_term.get(key) if isinstance(long_term, dict) else None
            if isinstance(item, dict) and item.get("available") and item.get("percentile") is not None:
                holo_bits.append("%s分位 %s%%" % (label, _fmt_num(item.get("percentile"), 2)))
        holder = (holo.get("chips") or {}).get("shareholder") or {}
        if isinstance(holder, dict) and holder.get("available"):
            holder_num = holder.get("holder_num")
            holder_text = (
                "股东户数 %s" % format(int(holder_num), ",")
                if holder_num is not None
                else "股东户数暂缺"
            )
            change = holder.get("change_pct_points")
            if change is not None:
                holder_text += "（环比 %s%%）" % _fmt_num(change, 2)
            holo_bits.append(holder_text)
        industry = holo.get("industry") or {}
        if isinstance(industry, dict) and industry.get("available") and industry.get("excess_pct") is not None:
            holo_bits.append("近20日行业超额 %s%%" % _fmt_num(industry.get("excess_pct"), 2))
        if holo_bits:
            st.caption("全息坐标｜" + "｜".join(holo_bits))
    account = context.get("account") or {}
    gate3 = context.get("gate3") or {}
    decision = context.get("risk") or {}
    price = context.get("price") or {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("现价", "%.4f" % float(price.get("close") or 0.0), delta="数据日 %s" % (price.get("date") or "-"), delta_color="off")
    m2.metric("ATR14", "%.4f" % float(price.get("atr14") or 0.0))
    if mode == "position":
        m3.metric("持仓市值占比", _fmt_pct(gate3.get("exposure")))
        m4.metric("回测真实 max_dd", _fmt_pct(gate3.get("max_dd")) if not auto_error else "缺失")
        m5.metric(
            "三闸结论",
            "PASS" if gate3.get("passed") else "BLOCK",
            delta="当前持仓市值口径",
            delta_color="normal" if gate3.get("passed") else "inverse",
        )
    else:
        m3.metric("自动最大可买", "%d 股" % int(account.get("max_qty") or 0))
        m4.metric("回测真实 max_dd", _fmt_pct(gate3.get("max_dd")) if not auto_error else "缺失")
        m5.metric("三闸结论", str(decision.get("verdict") or "UNKNOWN").upper(), delta="第三闸 %s" % ("PASS" if gate3.get("passed") else "BLOCK"), delta_color="normal" if gate3.get("passed") else "inverse")
    if not gate3.get("passed"):
        st.error(
            ("持仓体检 BLOCK：缺少可用的回撤或仓位证据；不能判定其是否超出容忍亏损。"
             if gate3.get("max_dd") is None or gate3.get("exposure") is None
             else "持仓体检 BLOCK：当前持仓的 max_dd × 仓位占比超过容忍亏损。")
            + "该 Prompt 只用于研究，不构成加仓建议。"
            if mode == "position"
            else "三闸预检 BLOCK：该 Prompt 只用于研究，不应据此建仓。"
        )

    missing = _ai_missing_items(context)
    if missing:
        st.warning("数据缺失：%s。Prompt 会标注缺失，不会用合成数据补齐。" % "、".join(missing))
    visible_warnings = _visible_context_warnings(context.get("warnings"))
    if visible_warnings:
        for warning in visible_warnings:
            st.warning(str(warning))

    _ai_copy_button(text)
    st.download_button(
        "⬇️ 导出 Markdown",
        data=text,
        file_name=st.session_state.get("ai_workbench_filename")
        or ("ai_prompt_%s_%s.md" % (symbol, str(as_of).replace("-", ""))),
        mime="text/markdown",
        on_click="ignore",
        key="ai_workbench_download",
    )
    path = st.session_state.get("ai_workbench_path") or ""
    if path:
        st.caption("已保存到本地：%s" % path)
    _prompt_chars = len(text)
    _prompt_lines = text.count("\n") + 1
    _m1, _m2, _m3 = st.columns(3)
    _m1.metric("Prompt 字数", "{:,}".format(_prompt_chars))
    _m2.metric("Prompt 行数", "{:,}".format(_prompt_lines))
    _m3.metric("估算 tokens", "{:,}".format(int(_prompt_chars / 1.6)))
    with st.expander("Prompt 预览（可全选复制）", expanded=True):
        st.code(text, language="markdown")
    _parts = [part for part in re.split(r"(?m)^(?=## )", text) if part.strip()]
    _count = sum(1 for part in _parts if part.startswith("## "))
    if _count >= 3:
        with st.expander("按章节折叠浏览（%d 节，长文更快定位）" % _count, expanded=False):
            st.caption("只用于快速定位；复制请用上方代码框，或导出 Markdown。每节最多展示 6000 字符。")
            for _part in _parts:
                if not _part.startswith("## "):
                    continue
                _title = _part.splitlines()[0].lstrip("# ").strip()
                _body = _part[len(_part.splitlines()[0]):].strip()
                with st.expander(_title[:80], expanded=False):
                    _tail = len(_body) - 6000
                    st.text(_body[:6000] + ("\n…（本节其余 %d 字符请在代码框查看）" % _tail if _tail > 0 else ""))
    # V6.10.4: show the same PIT K-line used by the diagnosis, so a code typed
    # directly into this page has immediate visual confirmation of its cache.
    _kline_panel(symbol, str(as_of))
    st.caption("本页不写主账本、不调用模拟执行器、不接券商；实盘开关始终关闭。")

def _portfolio_risk_panel(valuation: Dict[str, Any]) -> None:
    """V6-B2: portfolio-level hard-risk monitoring (read-only)."""
    rows = list(valuation.get("positions") or [])
    if not rows:
        st.info("组合硬风控：当前没有持仓，行业集中度 / 总仓位 / 单日亏损熔断均为 0。")
        return
    try:
        result = portfolio_risk.evaluate_portfolio(
            rows,
            total_assets=valuation.get("total_assets"),
            total_capital=valuation.get("total_capital"),
            today_pnl=valuation.get("today_pnl"),
            as_of=valuation.get("as_of"),
        )
    except Exception as exc:  # noqa: BLE001 - advisory panel must never block the page
        st.warning("组合硬风控暂不可用：%s: %s" % (type(exc).__name__, exc))
        return
    metrics = result.get("metrics") or {}
    alerts = list(result.get("alerts") or [])
    reds = [a for a in alerts if a.get("level") == "red"]
    warns = [a for a in alerts if a.get("level") == "warn"]
    st.markdown("#### 组合硬风控（只读）")
    if reds:
        st.error("⛔ 组合硬风控 BLOCK：%d 项红灯，请先降仓或分散行业。" % len(reds))
    elif warns:
        st.warning("组合硬风控 WARNING：%d 项提示。" % len(warns))
    else:
        st.success("组合硬风控 PASS：行业集中度、总仓位、单日亏损均在阈值内。")
    c1, c2, c3 = st.columns(3)
    sector_pct = metrics.get("industry_concentration")
    sector_limit = metrics.get("sector_limit") or portfolio_risk.SECTOR_LIMIT
    top_sector = metrics.get("top_sector") or "无"
    c1.metric(
        "行业集中度",
        ("%.2f%%" % (float(sector_pct) * 100.0)) if sector_pct is not None else "—",
        delta="上限 %.0f%% · %s" % (float(sector_limit) * 100.0, top_sector),
        delta_color="inverse" if sector_pct is not None and float(sector_pct) > float(sector_limit) else "off",
        help="单一板块持仓市值 ÷ 持仓总市值；>40% 标红。",
    )
    position_pct = metrics.get("position_pct")
    position_limit = metrics.get("position_limit") or portfolio_risk.POSITION_LIMIT
    c2.metric(
        "总仓位",
        ("%.2f%%" % (float(position_pct) * 100.0)) if position_pct is not None else "—",
        delta="上限 %.0f%%" % (float(position_limit) * 100.0),
        delta_color="inverse" if position_pct is not None and float(position_pct) > float(position_limit) else "off",
        help="持仓总市值 ÷ 账户总资金；>80% 标红。",
    )
    loss_pct = metrics.get("daily_loss_pct")
    loss_limit = metrics.get("daily_loss_limit") or portfolio_risk.DAILY_LOSS_LIMIT
    c3.metric(
        "单日亏损",
        ("%.2f%%" % (float(loss_pct) * 100.0)) if loss_pct is not None else "—",
        delta="熔断线 %.1f%%" % (float(loss_limit) * 100.0),
        delta_color="inverse" if loss_pct is not None and float(loss_pct) > float(loss_limit) else "off",
        help="当日亏损 ÷ 账户总资金；>2% 强制红灯警告。",
    )
    for alert in reds:
        st.error(str(alert.get("message") or alert.get("code")))
    for alert in warns:
        st.warning(str(alert.get("message") or alert.get("code")))
    with st.expander("组合风控明细（只读）", expanded=bool(reds)):
        st.caption(
            "阈值：行业集中度 >%.0f%%、总仓位 >%.0f%%、单日亏损 >%.0f%% 触发红灯。"
            "本面板仅本地计算，不产生订单、不改台账。"
            % (
                float(sector_limit) * 100.0,
                float(position_limit) * 100.0,
                float(loss_limit) * 100.0,
            )
        )
        sector_rows = result.get("sectors") or []
        if sector_rows:
            st.dataframe(
                pd.DataFrame([
                    {
                        "板块": item.get("sector"),
                        "市值": item.get("market_value"),
                        "占持仓": (
                            "%.2f%%" % (float(item.get("pct")) * 100.0)
                            if item.get("pct") is not None else "—"
                        ),
                        "只数": item.get("count"),
                        "代码": "、".join(item.get("symbols") or []),
                    }
                    for item in sector_rows
                ]),
                hide_index=True,
                use_container_width=True,
            )


def _portfolio_positions_block(rows: List[Dict[str, Any]], as_of: str) -> None:
    """Render the holdings table with its risk badges (cosmetic styling isolated)."""
    if not rows:
        st.info("当前无持仓。可在下方录入第一笔买入，或从“雷达/板块/风控”页带入标的。")
        return
    pf_codes = [str(row.get("symbol")) for row in rows]
    pf_dragon = _dragon_for_codes(pf_codes, as_of)
    table = []
    for row in rows:
        if row.get("violation"):
            status = "⚠️ 违规建仓"
        elif row.get("breached"):
            status = "🔴 BREACHED"
        elif row.get("stop_near"):
            status = "🟡 接近止损"
        else:
            status = "🟢 NORMAL"
        table.append(
            {
                "状态": status,
                "代码": row["symbol"],
                "名称": row["name"],
                "买入日": row["buy_date"],
                "买入价": round(float(row["buy_price"]), 4),
                "股数": int(row["shares"]),
                "成本额": round(float(row["cost"]), 2),
                "最新价": round(float(row["price"]), 4) if row.get("price") is not None else None,
                "行情源": row.get("quote_label") or row.get("quote_source") or "本地CSV",
                "数据日": row.get("price_date") or "",
                "市值": round(float(row["market_value"]), 2) if row.get("market_value") is not None else None,
                "浮动盈亏": round(float(row["pnl"]), 2) if row.get("pnl") is not None else None,
                "浮动盈亏%": round(float(row["pnl_pct"]) * 100.0, 2) if row.get("pnl_pct") is not None else None,
                "今日盈亏": round(float(row["day_pnl"]), 2) if row.get("day_pnl") is not None else None,
                "止损价": round(float(row["stop_price"]), 4) if row.get("stop_price") is not None else None,
                "距止损%": round(float(row["distance_to_stop_pct"]), 2) if row.get("distance_to_stop_pct") is not None else None,
                "违规原因": "；".join(
                    str(x.get("reason"))
                    if isinstance(x, dict)
                    else str(x)
                    for x in (row.get("violation_reasons") or [])
                ),
                "龙虎榜(近3日)": _dragon_badge(pf_dragon.get(str(row["symbol"]))),
                "数据滞后": "是" if row.get("stale") else "否",
            }
        )
    frame = pd.DataFrame(table)

    def _row_style(r):
        status = str(r.get("状态") or "")
        if status.startswith("⚠️"):
            css = "background-color:#fee2e2;color:#7f1d1d;font-weight:600"
        elif status.startswith("🔴"):
            css = "background-color:#fecaca;color:#991b1b;font-weight:600"
        elif status.startswith("🟡"):
            css = "background-color:#fef3c7;color:#78350f;font-weight:600"
        else:
            css = ""
        cells = [css for _ in r]
        try:
            lag_idx = list(r.index).index("数据滞后")
            if str(r.iloc[lag_idx]) == "是":
                cells[lag_idx] = "background-color:#fef3c7;color:#78350f;font-weight:600"
        except (ValueError, IndexError):
            pass
        return cells

    try:
        styled = frame.style.apply(_row_style, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)
    except Exception:  # noqa: BLE001 - styling is cosmetic only
        st.dataframe(frame, use_container_width=True, hide_index=True)
    if frame["违规原因"].astype(str).str.len().sum() > 0:
        st.caption("⚠️ 违规建仓 = 三闸 BLOCK 时仍强制记录；原因已写入流水，仅用于复盘。")
    institution_sells = []
    for row in rows:
        entry = pf_dragon.get(str(row.get("symbol"))) or {}
        org = entry.get("org_net_value")
        try:
            if entry.get("on_board") and org is not None and float(org) <= -5e7:
                institution_sells.append(
                    "%s %s（机构净卖 %s，%s）"
                    % (row.get("symbol"), row.get("name"), _wan_money(abs(float(org))), entry.get("last_date") or "近3日")
                )
        except (TypeError, ValueError):
            continue
    if institution_sells:
        st.error("⛔ 机构大额净卖出警告：" + "；".join(institution_sells) + "。请复核持仓逻辑。")
    elif _official_key_ready():
        st.caption("龙虎榜（近 3 日）：机构/游资净买卖额来自同花顺官方；未上榜显示“—”。")


def _portfolio_pie_panel(valuation: Dict[str, Any]) -> None:
    """Pie of each holding market value vs cash; never blocks the page."""
    try:
        rows = list(valuation.get("positions") or [])
        labels: List[str] = []
        values: List[float] = []
        for row in rows:
            mv = row.get("market_value")
            labels.append("%s %s" % (row.get("symbol"), row.get("name") or ""))
            values.append(max(0.0, float(mv)) if mv is not None else 0.0)
        cash = valuation.get("derived_cash")
        cash_value = max(0.0, float(cash)) if cash is not None else 0.0
        labels.append("可用现金")
        values.append(cash_value)
        total = sum(values)
        if total <= 0:
            st.info("资产饼图：当前没有可展示的市值或现金。")
            return
        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                textinfo="percent",
                hovertemplate="%{label}<br>%{value:,.2f} 元<br>%{percent}<extra></extra>",
                sort=False,
            )
        )
        fig.update_layout(
            height=360,
            margin=dict(l=8, r=8, t=32, b=8),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0.0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.markdown("#### 资产结构")
        st.plotly_chart(fig, use_container_width=True, key="pf_asset_pie")
    except Exception as exc:  # noqa: BLE001 - chart must not blank the page
        st.warning("资产饼图暂不可用：%s: %s" % (type(exc).__name__, exc))


def _portfolio_trade_chart_panel(
    rows: List[Dict[str, Any]], trades: List[Dict[str, Any]], as_of: str
) -> None:
    """Full-width K-line with B/S markers for the selected holding."""
    if not rows:
        return
    st.markdown("#### 持仓 K 线与买卖点")
    try:
        by_symbol = {str(row.get("symbol")): row for row in rows}
        symbols = list(by_symbol.keys())
        def _label(code: str) -> str:
            row = by_symbol.get(code) or {}
            try:
                return labels.display_label(code, row.get("name"))
            except Exception:  # noqa: BLE001 - label fallback only
                return "%s %s" % (code, row.get("name") or "")

        selected = st.selectbox(
            "选择要查看买卖点的持仓",
            options=symbols,
            format_func=_label,
            key="pf_chart_symbol",
            help="默认展示第一笔买入日前 20 个交易日至最新交易日；B=买入，S=卖出。",
        )
        row = by_symbol.get(selected) or {}
        payload = trade_chart.load_payload(
            selected,
            as_of,
            trades,
            cost_price=row.get("buy_price"),
            name=row.get("name"),
        )
        if not payload.get("ok"):
            st.warning("K 线暂不可用：%s" % (payload.get("reason") or "无本地日 K"))
            return
        fig = trade_chart.build_figure(payload)
        if fig is None:
            st.warning("K 线暂不可用：绘图数据为空。")
            return
        st.plotly_chart(fig, use_container_width=True, key="pf_trade_chart")
        st.caption(
            "数据源：本地 %s 日线 ｜ 区间：%s → %s ｜ B %d 笔 / S %d 笔 ｜ "
            "紫色虚线为当前移动平均持仓成本；悬停 B/S 点查看成交价、股数与当时盈亏比。"
            % (
                payload.get("adjust") or "qfq",
                payload.get("display_start") or "—",
                payload.get("as_of") or as_of,
                payload.get("buy_count") or 0,
                payload.get("sell_count") or 0,
            )
        )
        if payload.get("reason"):
            st.caption("提示：%s" % payload["reason"])
    except Exception as exc:  # noqa: BLE001 - one bad symbol must not blank the page
        st.warning("持仓 K 线暂不可用：%s: %s" % (type(exc).__name__, exc))


def page_market_diagnosis() -> None:
    """V7.8.1: delegate the four-tab whole-market diagnosis page to its UI module."""
    market_diagnosis_page_ui.render()



def page_ai_advisor() -> None:
    """V8.1.0: one AI desk with a single section switch for stock vs market."""
    st.header("🤖 AI 诊股 · 独立诊断台")
    section = _section_switch("ai_desk_section", AI_DESK_SECTIONS, "个股与持仓诊断")
    if section == "全市场诊断":
        page_market_diagnosis()
        return
    _page_ai_advisor_body()


def _page_portfolio_holdings_body() -> None:
    """My positions: a local ledger, marked to the as_of-truncated close."""
    # Header and the page-level section switch are rendered by page_portfolio().
    st.caption(
        "本地交易流水（买入/卖出）是唯一事实源：持仓数量、移动平均成本、已实现与未实现盈亏全部由流水推导。"
        "只读本地 PIT 缓存估值，不联网、不下单，不产生实盘委托。"
    )

    flash = st.session_state.pop("portfolio_flash", None)
    if flash:
        level = flash.get("level", "success")
        if level == "error":
            st.error(flash.get("message", ""))
        elif level == "warning":
            st.warning(flash.get("message", ""))
        else:
            st.success(flash.get("message", ""))

    try:
        ledger = portfolio.load()
    except Exception as exc:  # noqa: BLE001
        st.error("持仓台账读取失败：%s" % exc)
        ledger = portfolio.empty_ledger()

    latest = _latest_trade_date_or_today()
    if "pf_as_of" not in st.session_state:
        st.session_state["pf_as_of"] = latest
    as_of = st.date_input(
        "估值参考日 as_of",
        key="pf_as_of",
        help="选旧日期是用历史价格假算当前持仓，不是重放当时的账本。",
    )
    current_valuation = str(as_of) == str(latest)
    if not current_valuation:
        st.warning("历史价格情景：持仓与现金仍来自当前账本，不能解释为当时仓位、资产净值或风控证据。")

    c_refresh, c_refresh_note = st.columns([1, 3])
    if c_refresh.button(
        "🔄 刷新持仓行情",
        key="pf_refresh_quotes",
        disabled=not current_valuation,
        use_container_width=True,
        help="清空内存快照后按 实时 -> DuckDB -> CSV 重新取价，并立即重算总资产与可用资金。",
    ):
        try:
            quotes.clear_memory()
            refreshed = _portfolio_valuation_with_quotes(
                ledger, str(as_of), str(latest), refresh_realtime=True
            )
            _write_portfolio_snapshot(ledger, refreshed)
            bundle = refreshed.get("quote_bundle") or {}
            stale_n = len(refreshed.get("stale_symbols") or [])
            ok_n = len(refreshed.get("positions") or [])
            quote_day = str(bundle.get("as_of") or latest)[:10]
            realtime_n = int((bundle.get("realtime") or {}).get("count") or 0)
            if realtime_n:
                source_note = "实时快照 %d 只，行情日 %s。" % (realtime_n, quote_day)
            else:
                source_note = "未取到实时快照（非交易时段或接口失败），已回退本地行情（行情日 %s）。" % quote_day
            if stale_n:
                source_note += "其中 %d 只仍滞后。" % stale_n
            else:
                source_note += "全部持仓已对齐 %s。" % quote_day
            st.session_state["portfolio_flash"] = {
                "level": "warning" if stale_n else "success",
                "message": "持仓行情已刷新：%d 只；总资产 %.2f 元，可用资金 %.2f 元。%s"
                % (
                    ok_n,
                    float(refreshed.get("total_assets") or 0.0),
                    float(refreshed.get("derived_cash") or 0.0),
                    source_note,
                ),
            }
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error("刷新持仓行情失败：%s" % exc)
    c_refresh_note.caption(
        "行情优先级：交易时段内存实时快照 → 本地 DuckDB 最新收盘 → 本地 CSV 缓存。"
        "刷新会立即重算：可用资金 = 总资金 + 累计卖出（扣费） − 累计买入（含费） + 手动微调；"
        "总资产 = 可用资金 + Σ(最新价 × 持仓数量)。"
    )

    cache_payload = page_cache.read_cache("portfolio_snapshot")
    cache_info = page_cache.cache_summary(cache_payload, str(latest))
    try:
        used_cache = False
        valuation = _cached_portfolio_valuation(ledger, str(latest)) if current_valuation else None
        if valuation is not None:
            used_cache = True
        else:
            valuation = _portfolio_valuation_with_quotes(ledger, str(as_of), str(latest))
            _write_portfolio_snapshot(ledger, valuation)
    except Exception as exc:  # noqa: BLE001
        st.error("持仓估值失败：%s" % exc)
        valuation = None
    if valuation:
        if used_cache and cache_info.get("generated_at"):
            st.caption(
                "⚡ 已读取本地持仓缓存（生成于 %s，交易日 %s）；点“刷新持仓行情”可强制重算。"
                % (cache_info.get("generated_at"), cache_info.get("trade_date") or "—")
            )
        if valuation.get("stale"):
            st.warning(
                "⚠️ 当前价格非最新，盈亏计算可能失真，请点击刷新。"
                "（滞后：%s；最新交易日 %s）"
                % ("、".join(valuation.get("stale_symbols") or []), latest)
            )
        elif cache_info.get("stale"):
            st.warning("⚠️ 本地缓存交易日早于最新交易日，数据可能滞后，请点击刷新。")

    initial_capital = float(ledger.get("total_capital") or 0.0)
    if "pf_total_capital_input" not in st.session_state:
        st.session_state["pf_total_capital_input"] = initial_capital
    c_cap, c_cap_btn = st.columns([3, 1])
    capital_in = c_cap.number_input(
        "账户总资金（元）",
        min_value=0.0,
        step=1000.0,
        format="%.2f",
        key="pf_total_capital_input",
        help="账户层面的本金。可用资金由流水自动推导，不再手填："
             "可用 = 总资金 + 累计卖出（扣费） - 累计买入（含费） + 手动微调。",
    )
    if c_cap_btn.button("保存总资金", key="pf_save_capital", use_container_width=True):
        try:
            portfolio.set_total_capital(ledger, float(capital_in))
            portfolio.save(ledger)
            st.session_state["portfolio_flash"] = {
                "level": "success",
                "message": "账户总资金已保存：%.2f 元；可用资金将随流水自动计算。"
                % float(capital_in),
            }
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error("总资金保存失败：%s" % exc)
    with st.expander("手动微调可用资金（备用入口）", expanded=False):
        st.caption(
            "只用于补录漏记流水后的对账差额：微调是绝对调整额，会永久叠加在自动推导结果上。"
            "正常情况请补录买卖流水，而不是改这里。"
        )
        if "pf_cash_adjust_input" not in st.session_state:
            st.session_state["pf_cash_adjust_input"] = float(
                ledger.get("cash_adjustment") or 0.0
            )
        c_adj, c_adj_btn = st.columns([3, 1])
        adjust_in = c_adj.number_input(
            "现金微调（元）",
            step=100.0,
            format="%.2f",
            key="pf_cash_adjust_input",
            help="正数增加可用资金，负数减少；0 表示不调整。",
        )
        if c_adj_btn.button("保存微调", key="pf_save_cash_adjust", use_container_width=True):
            try:
                portfolio.set_cash_adjustment(ledger, float(adjust_in))
                portfolio.save(ledger)
                st.session_state["portfolio_flash"] = {
                    "level": "success",
                    "message": "期初现金微调已保存：%+.2f 元（绝对值，不是增量）。" % float(adjust_in),
                }
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error("微调保存失败：%s" % exc)
    with st.expander("资金流水审计（对账用）", expanded=False):
        try:
            audit = portfolio.cash_flow_audit(ledger)
        except Exception as exc:  # noqa: BLE001 - audit must never break the page
            st.warning("资金流水审计暂不可用：%s" % exc)
        else:
            st.caption(
                "按交易日期升序重放流水；先卖后买的补录顺序不会再把可用资金算成假负数。"
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("期初可用", "{:,.2f}".format(float(audit["opening"])))
            a2.metric("累计买入（含费）", "{:,.2f}".format(float(audit["outflow"])))
            a3.metric("累计卖出（扣费）", "{:,.2f}".format(float(audit["inflow"])))
            a4.metric(
                "流水最低运行余额",
                "{:,.2f}".format(float(audit["min_running_cash"])),
                help="按日期升序逐笔重放后的最低现金余额；负数代表历史上确实透支过。",
            )
            st.caption(
                "有效流水 %d 笔 ｜ 期末可用 %s 元 ｜ 期初微调 %+.2f 元。"
                % (
                    int(audit["trades"]),
                    "{:,.2f}".format(float(audit["derived_cash"])),
                    float(audit["cash_adjustment"]),
                )
            )
    st.caption(
        "当前成本模型：%s。持仓流水按此模型自动计费（可在买入/卖出表单关闭自动计费后手填）。"
        % fees.fee_model_label()
    )

    if valuation:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("总资产（元）", "{:,.2f}".format(valuation["total_assets"]))
        m2.metric("持仓市值（元）", "{:,.2f}".format(valuation["market_value"]))
        m3.metric(
            "可用现金（元，自动）",
            "{:,.2f}".format(valuation["derived_cash"]),
            help="账户总资金 + 累计卖出（扣费） - 累计买入（含费） + 手动微调。",
        )
        pnl = valuation["pnl"]
        m4.metric(
            "未实现盈亏",
            "{:+,.2f} 元".format(pnl),
            delta=("%+.2f%%" % (valuation["pnl_pct"] * 100.0)) if valuation.get("pnl_pct") is not None else None,
        )
        m5, m6, m7, m8 = st.columns(4)
        position_pct = valuation.get("position_pct")
        m5.metric(
            "总仓位占比",
            ("%.2f%%" % (float(position_pct) * 100.0)) if position_pct is not None else "—",
            help="持仓市值 ÷ 总资产。现金为 0 时为 100%。",
        )
        today_pnl = valuation.get("today_pnl")
        covered = valuation.get("today_pnl_covered", True)
        m6.metric(
            "今日盈亏估算",
            ("{:+,.2f} 元".format(today_pnl) if today_pnl is not None else "—"),
            delta=("%+.2f%%" % (valuation["today_pnl_pct"] * 100.0))
            if valuation.get("today_pnl_pct") is not None
            else None,
            help="按最新收盘价相对上一根日线收盘价估算；仅覆盖有行情的持仓。" if covered else "部分持仓缺前收，今日盈亏只覆盖有数据的标的。",
        )
        m7.metric(
            "已实现盈亏",
            "{:+,.2f} 元".format(float(valuation.get("realized_pnl") or 0.0)),
            help="历史平仓流水累计；不冲减当前持仓成本。",
        )
        m8.metric("当前持仓", "%d 只" % len(valuation.get("positions") or []))
        st.caption(
            "账户总资金 %s 元 ｜ 现金微调 %+.2f 元 ｜ 可用资金 %s 元 ｜ 总资产 = 可用 + 持仓市值。"
            % (
                "{:,.2f}".format(float(valuation.get("total_capital") or 0.0)),
                float(valuation.get("cash_adjustment") or 0.0),
                "{:,.2f}".format(float(valuation.get("derived_cash") or 0.0)),
            )
        )
        if current_valuation:
            _portfolio_risk_panel(valuation)
        if not covered:
            st.caption("⚠️ 部分持仓缺少前一日收盘价，今日盈亏只按有数据的持仓估算。")
        if valuation.get("price_errors"):
            st.warning(
                "以下持仓缺少可用收盘价，未计入市值：" + "；".join(
                    "%s %s" % (e.get("symbol"), e.get("error")) for e in valuation["price_errors"]
                )
            )
        breach = portfolio.breach_summary(valuation) if current_valuation else {}
        if breach.get("blocked"):
            st.error(
                "⛔ 止损击穿：%s。已阻断新增买入；请先决定减仓/清仓或上调止损。"
                % breach["message"]
            )
        elif breach.get("count"):
            st.warning(breach["message"])

        rows = valuation.get("positions") or []
        if rows:
            col_pie, col_table = st.columns([1.0, 2.4])
            with col_pie:
                _portfolio_pie_panel(valuation)
            with col_table:
                _portfolio_positions_block(rows, as_of)
            _portfolio_trade_chart_panel(rows, list(ledger.get("trades") or []), as_of)
        else:
            st.info("当前无持仓。可在下方录入第一笔买入，或从“雷达/板块/风控”页带入标的。")

        st.divider()
        _portfolio_correlation_panel(as_of, [str(r.get("symbol")) for r in rows])
        st.divider()
        col_stop, col_equity = st.columns(2)
        with col_stop:
            st.subheader("ATR(14) 动态止损")
            st.caption("新止损 = as_of 收盘 − 倍数 × ATR(14)；只更新本地台账，不下单。")
            stop_mult = st.number_input(
                "ATR 止损倍数",
                min_value=0.5,
                max_value=6.0,
                value=2.0,
                step=0.5,
                key="pf_stop_mult",
            )
            if st.button("一键更新全部持仓止损", key="pf_update_atr", disabled=not rows):
                results = portfolio.update_atr_stops(ledger, as_of=str(as_of), stop_mult=float(stop_mult))
                portfolio.save(ledger)
                ok = [r for r in results if r.get("ok")]
                bad = [r for r in results if not r.get("ok")]
                st.session_state["pf_atr_results"] = results
                st.session_state["portfolio_flash"] = {
                    "level": "success" if not bad else "warning",
                    "message": "ATR 止损更新：成功 %d 只，失败 %d 只。" % (len(ok), len(bad)),
                }
                st.rerun()
            atr_results = st.session_state.get("pf_atr_results") or []
            if atr_results:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "代码": r.get("symbol"),
                                "状态": "成功" if r.get("ok") else "失败",
                                "旧止损": r.get("old_stop"),
                                "新止损": r.get("new_stop"),
                                "ATR14": r.get("atr14"),
                                "距止损%": r.get("distance_pct"),
                                "错误": r.get("error") or "",
                            }
                            for r in atr_results
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        with col_equity:
            st.subheader("实盘权益曲线")
            st.caption("每次一键更新数据成功后自动记录当日总资产；也可手动记录。")
            if st.button("记录今日总资产", key="pf_record_equity", disabled=not rows):
                try:
                    portfolio.record_equity(ledger, as_of=str(as_of))
                    portfolio.save(ledger)
                    st.session_state["portfolio_flash"] = {
                        "level": "success",
                        "message": "已记录 %s 总资产 %.2f 元。" % (as_of, valuation["total_assets"]),
                    }
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error("净值记录失败：%s" % exc)
            equity = portfolio.equity_frame(ledger)
            if len(equity):
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=equity["date"], y=equity["total_assets"], mode="lines", name="总资产"))
                fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="元")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("还没有净值记录。")

        st.divider()
        with st.expander("移动止损 / 时间止损（只读建议）", expanded=False):
            st.caption(
                "移动止损：现价相对买入后最高价回撤达到阈值时提示减仓/清仓；"
                "时间止损：持仓超过设定天数仍未走出预期时提示复核。"
                "两者只生成本地建议，不写台账、不产生订单。"
            )
            trail_col, time_col = st.columns(2)
            trail_pct_pct = trail_col.number_input(
                "移动止损回撤阈值（%）",
                min_value=0.0,
                max_value=30.0,
                value=8.0,
                step=0.5,
                key="pf_trail_pct_pct",
                help="0 表示关闭移动止损；默认 8%。",
            )
            max_holding_days = time_col.number_input(
                "时间止损（自然日）",
                min_value=1,
                max_value=240,
                value=20,
                step=1,
                key="pf_max_holding_days",
                help="按自然日近似交易日，节假日/停牌会有偏差。",
            )
            if not rows:
                st.info("当前没有持仓，无止损建议。")
            else:
                try:
                    peaks = stop_rules.load_peak_highs(rows, as_of=str(as_of))
                    bundle = stop_rules.suggestions_for_valuation(
                        valuation,
                        as_of=str(as_of),
                        peaks=peaks,
                        trail_pct=float(trail_pct_pct) / 100.0,
                        max_holding_days=int(max_holding_days),
                    )
                    counts = bundle.get("counts") or {}
                    suggestions = bundle.get("suggestions") or []
                    reds = int(counts.get("red") or 0)
                    watches = int(counts.get("watch") or 0)
                    unknowns = int(counts.get("unknown") or 0)
                    if reds:
                        st.error("⛔ 止损建议触发：%d 只持仓已触发移动/时间止损，请优先复核。" % reds)
                    elif watches:
                        st.warning("⚠️ 接近触发：%d 只持仓接近移动止损，请关注。" % watches)
                    else:
                        st.success("✅ 当前没有触发移动止损或时间止损。")
                    if unknowns:
                        st.caption("有 %d 只持仓因缺少买入日/有效价格无法计算，已标为“无法判断”。" % unknowns)
                    table = []
                    for item in suggestions:
                        rules = item.get("rules") or {}
                        trailing = rules.get("trailing") or {}
                        time_rule = rules.get("time") or {}
                        held = item.get("holding_days")
                        limit_days = time_rule.get("max_holding_days")
                        time_text = (
                            "已触发 %s 日" % held
                            if time_rule.get("triggered")
                            else ("%s/%s 日" % (held, limit_days) if held is not None else "缺失")
                        )
                        table.append({
                            "代码": item.get("symbol"),
                            "名称": item.get("name") or data.symbol_name(str(item.get("symbol") or "")),
                            "持仓天": held,
                            "峰值": trailing.get("peak_price"),
                            "移动止损价": trailing.get("stop_price"),
                            "时间止损": time_text,
                            "建议": item.get("action") or item.get("suggested_action"),
                            "原因": item.get("reason") or "",
                        })
                    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
                    st.caption(
                        "口径：峰值取本地 PIT 日线的最高价（as_of 截断，不联网）；"
                        "移动止损价 = 峰值 × (1 − 回撤阈值)。时间止损按自然日近似交易日。"
                    )
                except Exception as exc:  # noqa: BLE001
                    st.warning("止损建议计算失败：%s" % exc)

        st.divider()
        st.subheader("交易流水 · 买入 / 卖出")
        st.caption(
            "每次买/卖都写一条流水；持仓数量、移动平均成本、已实现盈亏由流水自动重建。"
            "卖出可部分平仓，写错可删除流水回滚。"
        )
        all_symbols = data.list_symbols()
        tab_buy, tab_sell = st.tabs(["🟢 买入建仓", "🔴 卖出平仓（可部分）"])
        with tab_buy:
            if not all_symbols:
                st.info("本地没有可用标的。")
            else:
                buy_symbol = st.selectbox(
                    "买入标的",
                    all_symbols,
                    format_func=lambda s: labels.display_label(s)
                    + ("（已持仓）" if s in {r["symbol"] for r in rows} else ""),
                    key="pf_buy_symbol",
                )
                default_price, default_date = _latest_close_price(buy_symbol, str(as_of))
                with st.form("pf_buy_form"):
                    b1, b2, b3 = st.columns(3)
                    buy_date_in = b1.date_input(
                        "买入日期",
                        value=datetime.strptime(default_date, "%Y-%m-%d").date() if default_date else as_of,
                        key="pf_buy_date_%s" % buy_symbol,
                    )
                    buy_price_in = b2.number_input(
                        "买入价",
                        min_value=0.0,
                        value=float(default_price or 0.0),
                        step=0.001,
                        format="%.4f",
                        key="pf_buy_price_%s" % buy_symbol,
                    )
                    buy_shares_in = b3.number_input(
                        "股数", min_value=0, step=100, value=100, key="pf_buy_shares_%s" % buy_symbol
                    )
                    b4, b5, b6, b7 = st.columns(4)
                    buy_fee_in = b4.number_input(
                        "手续费（自动计费时忽略）",
                        min_value=0.0,
                        step=1.0,
                        format="%.2f",
                        key="pf_buy_fee_%s" % buy_symbol,
                    )
                    buy_auto_fee = b5.checkbox(
                        "自动计费",
                        value=True,
                        key="pf_buy_auto_fee_%s" % buy_symbol,
                        help=fees.fee_model_label(),
                    )
                    init_stop_in = b6.number_input(
                        "初始止损价（0=未设）",
                        min_value=0.0,
                        step=0.001,
                        format="%.4f",
                        key="pf_buy_stop_%s" % buy_symbol,
                    )
                    buy_note_in = b7.text_input("备注（可选）", key="pf_buy_note_%s" % buy_symbol)
                    st.caption(
                        "买入成本模型：%s；自动计费按成交额计算，关闭后按右侧手填金额入账。"
                        % fees.fee_model_label()
                    )
                    if st.form_submit_button("确认记录买入（仅本地流水）", type="primary"):
                        try:
                            if float(buy_price_in) <= 0 or int(buy_shares_in) <= 0:
                                raise ValueError("买入价与股数必须大于 0。")
                            stop_val = float(init_stop_in) or None
                            _save_trade(
                                buy_symbol,
                                "buy",
                                str(buy_date_in),
                                float(buy_price_in),
                                int(buy_shares_in),
                                fee=float(buy_fee_in),
                                auto_fee=bool(buy_auto_fee),
                                note=str(buy_note_in or ""),
                                initial_stop=stop_val,
                                stop_price=stop_val,
                            )
                            st.session_state["portfolio_flash"] = {
                                "level": "success",
                                "message": "已记录买入 %s %d 股 @ %.4f。"
                                % (buy_symbol, int(buy_shares_in), float(buy_price_in)),
                            }
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error("买入记录失败：%s" % exc)
        with tab_sell:
            sellable = [r for r in rows if int(r.get("shares") or 0) > 0]
            if not sellable:
                st.info("当前没有可卖持仓。")
            else:
                sell_map = {r["symbol"]: r for r in sellable}
                sell_symbol = st.selectbox(
                    "卖出标的",
                    list(sell_map.keys()),
                    format_func=lambda s: "%s（持仓 %d 股）"
                    % (labels.display_label(s), int(sell_map[s]["shares"])),
                    key="pf_sell_symbol",
                )
                sell_row = sell_map[sell_symbol]
                sell_price_default, _ = _latest_close_price(sell_symbol, str(as_of))
                with st.form("pf_sell_form"):
                    s1, s2, s3 = st.columns(3)
                    sell_date_in = s1.date_input("卖出日期", value=as_of, key="pf_sell_date_%s" % sell_symbol)
                    sell_price_in = s2.number_input(
                        "卖出价",
                        min_value=0.0,
                        value=float(sell_price_default or sell_row.get("price") or 0.0),
                        step=0.001,
                        format="%.4f",
                        key="pf_sell_price_%s" % sell_symbol,
                    )
                    sell_shares_in = s3.number_input(
                        "卖出股数（可部分）",
                        min_value=0,
                        max_value=int(sell_row["shares"]),
                        step=100,
                        value=int(sell_row["shares"]),
                        key="pf_sell_shares_%s" % sell_symbol,
                    )
                    s4, s5, s6 = st.columns(3)
                    sell_fee_in = s4.number_input(
                        "手续费（自动计费时忽略）",
                        min_value=0.0,
                        step=1.0,
                        format="%.2f",
                        key="pf_sell_fee_%s" % sell_symbol,
                    )
                    sell_auto_fee = s5.checkbox(
                        "自动计费",
                        value=True,
                        key="pf_sell_auto_fee_%s" % sell_symbol,
                        help=fees.fee_model_label(),
                    )
                    sell_note_in = s6.text_input("备注（可选）", key="pf_sell_note_%s" % sell_symbol)
                    st.caption(
                        "卖出成本模型：%s；印花税仅卖出收取，自动计费会一并扣除。"
                        % fees.fee_model_label()
                    )
                    if st.form_submit_button("确认记录卖出（仅本地流水）", type="primary"):
                        try:
                            if float(sell_price_in) <= 0 or int(sell_shares_in) <= 0:
                                raise ValueError("卖出价与股数必须大于 0。")
                            _save_trade(
                                sell_symbol,
                                "sell",
                                str(sell_date_in),
                                float(sell_price_in),
                                int(sell_shares_in),
                                fee=float(sell_fee_in),
                                auto_fee=bool(sell_auto_fee),
                                note=str(sell_note_in or ""),
                            )
                            left = int(sell_row["shares"]) - int(sell_shares_in)
                            st.session_state["portfolio_flash"] = {
                                "level": "success",
                                "message": "已记录卖出 %s %d 股 @ %.4f；剩余 %d 股。"
                                % (sell_symbol, int(sell_shares_in), float(sell_price_in), left),
                            }
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error("卖出记录失败：%s" % exc)

        trades = portfolio.trade_frame(ledger)
        if len(trades):
            with st.expander("📜 流水记录（%d 笔，可删除纠错）" % len(trades), expanded=False):
                show = trades.copy()
                for col in ("price", "amount", "fee"):
                    if col in show.columns:
                        show[col] = pd.to_numeric(show[col], errors="coerce").round(4)
                st.dataframe(show.drop(columns=["trade_id"]), use_container_width=True, hide_index=True)
                trade_ids = [str(t) for t in trades["trade_id"].tolist()]
                trade_labels = {
                    str(t): "%s %s %s %s 股 @ %s"
                    % (t.get("date"), t.get("side"), t.get("name"), t.get("shares"), t.get("price"))
                    for t in trades.to_dict("records")
                }
                del_trade = st.selectbox(
                    "选择要删除的流水（会按剩余流水重算持仓）",
                    trade_ids,
                    format_func=lambda t: trade_labels.get(t, t),
                    key="pf_delete_trade_pick",
                )
                confirm_del = st.checkbox("我确认删除这条流水并重算持仓", key="pf_delete_trade_ack")
                if st.button("删除所选流水", key="pf_delete_trade_btn", disabled=not confirm_del):
                    try:
                        portfolio.remove_trade(ledger, del_trade)
                        portfolio.save(ledger)
                        st.session_state["portfolio_flash"] = {
                            "level": "warning",
                            "message": "已删除流水 %s，并重算持仓。" % del_trade,
                        }
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error("流水删除失败：%s" % exc)

        closed = valuation.get("closed") or []
        with st.expander("📁 历史平仓（%d 只，含已实现收益率）" % len(closed), expanded=False):
            if not closed:
                st.info("还没有全部清仓的标的。")
            else:
                cf = portfolio.closed_frame(ledger)
                total_realized = float(valuation.get("realized_pnl") or 0.0)
                st.metric("累计已实现盈亏（元）", "{:+,.2f}".format(total_realized))
                show_closed = cf.copy()
                for col in ("avg_cost", "avg_sell", "realized_pnl"):
                    if col in show_closed.columns:
                        show_closed[col] = pd.to_numeric(show_closed[col], errors="coerce").round(4)
                if "return_pct" in show_closed.columns:
                    show_closed["return_pct"] = (
                        pd.to_numeric(show_closed["return_pct"], errors="coerce") * 100.0
                    ).round(2)
                    show_closed = show_closed.rename(columns={"return_pct": "平仓收益率%"})
                st.dataframe(show_closed, use_container_width=True, hide_index=True)
                st.caption("平仓收益率 = 已实现盈亏 ÷ 该轮买入成本；只统计已全部清仓的标的。")

        st.divider()
        st.subheader("导出持仓")
        csv_text = portfolio.export_csv(valuation)
        st.download_button(
            "⬇️ 导出持仓 CSV",
            data=csv_text.encode("utf-8"),
            file_name="portfolio_%s.csv" % str(as_of).replace("-", ""),
            mime="text/csv",
            on_click="ignore",
            key="pf_export_csv",
        )
        st.caption("持仓诊断已统一迁到左侧“AI 诊股 → 持仓体检”，本页不再重复生成 Prompt。")

def page_portfolio() -> None:
    """V8.1.0: holdings, portfolio lab, alerts and broker reconciliation in one page."""
    st.header("持仓 · 交易流水与资产管理")
    section = _section_switch("portfolio_section", PORTFOLIO_SECTIONS, "持仓与流水")
    if section == "组合配置":
        page_portfolio_lab()
        return
    if section == "预警规则":
        page_alerts()
        return
    if section == "成交对账":
        st.subheader("成交对账 · 券商流水与模拟台账")
        _reconcile_panel()
        return
    _page_portfolio_holdings_body()


def _risk_params_snapshot(
    symbol: str,
    as_of: date,
    capital: float,
    qty_input: int,
    strategy_dd: float,
    total_loss: float,
    stop_mult: float,
) -> Dict[str, Any]:
    """Exact form values used for one preflight, in a stable, comparable form.

    V6.2: exposure is derived by risk.py from gates 1-2, so it is intentionally
    not a user input and not part of this snapshot.
    """
    return {
        "symbol": str(symbol),
        "as_of": str(as_of),
        "capital": round(float(capital), 6),
        "qty_input": int(qty_input),
        "strategy_dd": round(float(strategy_dd), 6),
        "total_loss": round(float(total_loss), 6),
        "stop_mult": round(float(stop_mult), 6),
    }


def _risk_params_signature(params: Dict[str, Any]) -> str:
    """Stable signature so stale results/prompts cannot masquerade as current."""
    return json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _risk_placeholder() -> None:
    """Grey placeholder shown until the user explicitly runs the preflight."""
    st.markdown(
        "<div style='background:#f1f3f5;border:1px solid #e5e7eb;"
        "color:#6b7280;padding:18px 20px;border-radius:10px;"
        "font-size:15px;text-align:center'>"
        "请设置参数并点击“🚀 执行风控预检”</div>",
        unsafe_allow_html=True,
    )


def _risk_macro_circuit_warning() -> None:
    """Hard macro circuit breaker shown on the risk page.

    Fires when local macro risk is high or the latest market temperature is
    above 85. Missing data never fabricates a warning.
    """
    reasons: List[str] = []
    try:
        macro = macro_fetcher.get_macro_summary()
        if str(macro.get("risk_level") or "") == "高":
            reasons.append(
                "宏观风险等级为高（%s）" % (macro.get("summary") or "本地宏观流水线")
            )
    except Exception:  # noqa: BLE001 - advisory only
        pass
    try:
        history = market_history.load_history(limit=1)
        if history:
            temp = history[-1].get("temperature") or {}
            score = temp.get("score") if isinstance(temp, dict) else None
            if score is not None and float(score) > 85.0:
                reasons.append(
                    "大盘温度 %.1f > 85（%s）"
                    % (float(score), temp.get("label") or "过热")
                )
    except Exception:  # noqa: BLE001
        pass
    if reasons:
        st.error(
            "🚨 宏观熔断：%s。建议暂停开新仓，或强制降仓。" % "；".join(reasons)
        )


def _risk_result_panel(result: Dict[str, Any]) -> None:
    """Render one persisted risk result.  Pure display; never recalculates."""
    decision = result["decision"]
    price = float(result["price"])
    atr = float(result["atr"] or 0.0)
    capital = float(result["capital"])
    qty = int(result["qty"])
    max_qty = int(result["max_qty"])
    cap_detail = result.get("cap_detail") or {}
    pa = result.get("price_info") or {}

    st.caption(
        "本次预检：%s %s ｜ 决策日 %s ｜ 执行时间 %s。"
        "修改表单后结果不会自动更新，需再次点击执行。"
        % (
            result.get("symbol"),
            result.get("name") or "",
            result.get("as_of"),
            result.get("generated_at") or "-",
        )
    )
    params = result.get("params") or {}
    if params:
        st.caption(
            "本次预检参数快照：总资金 %s 元 ｜ 计划股数 %s ｜ 策略历史最大回撤 %s ｜ "
            "可容忍总亏损 %s ｜ ATR 止损倍数 %s。"
            "第三闸 exposure 由第一二闸建议买入金额自动计算，无手填比例。"
            % (
                format(float(params["capital"]), ",.2f"),
                "自动取最大"
                if int(params["qty_input"]) == 0
                else format(int(params["qty_input"]), ","),
                _fmt_pct(params["strategy_dd"]),
                _fmt_pct(params["total_loss"]),
                "%.1f" % float(params["stop_mult"]),
            )
        )
    auto_dd = result.get("auto_dd")
    strategy_dd = result.get("strategy_dd")
    dd_period = ""
    if result.get("auto_peak_date") and result.get("auto_trough_date"):
        dd_period = "回撤区间：%s → %s%s。" % (
            result.get("auto_peak_date"),
            result.get("auto_trough_date"),
            (
                "，%s 恢复" % result.get("auto_recovery_date")
                if result.get("auto_recovery_date")
                else "，样本内未恢复"
            ),
        )
    if auto_dd is not None and strategy_dd is not None:
        if abs(float(auto_dd) - float(strategy_dd)) > 1e-9:
            st.warning(
                "第三闸口径：回测真实 max_dd = %.2f%%（%s）；当前手动设定 = %.2f%%。"
                "本次判定按手动设定计算，Prompt 会同时展示两者。"
                % (
                    float(auto_dd) * 100.0,
                    result.get("auto_run") or "最近同标的回测",
                    float(strategy_dd) * 100.0,
                )
            )
        else:
            st.caption(
                "第三闸口径：回测真实 max_dd = %.2f%%（%s），与当前设定一致。"
                % (float(auto_dd) * 100.0, result.get("auto_run") or "自动回测")
            )
    else:
        st.error(
            result.get("auto_reason")
            or "无法计算历史回撤（数据不足/无交易）；第三闸 fail closed，本次不放行仓位。"
        )
    if dd_period:
        st.caption(dd_period)
    losses = result.get("auto_top_losses") or []
    if losses:
        with st.expander("自动回测 · 亏损 Top%d 归因" % len(losses), expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "买入日": row.get("entry_date"),
                            "卖出日": row.get("exit_date"),
                            "股数": row.get("qty"),
                            "亏损额": round(float(row.get("pnl") or 0.0), 2),
                            "亏损比例": "%.2f%%" % (float(row.get("return_pct") or 0.0) * 100.0),
                            "触发原因": row.get("reason"),
                        }
                        for row in losses
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "自动回测数据版本：%s" % (result.get("auto_data_ref") or "-")
            )
    st.caption(
        "暴露（exposure）定义：第一二闸建议买入名义金额 ÷ 账户总资金。"
        "第三闸 = 策略历史真实最大回撤 × 该 exposure，不再假设满仓，也不再手填投入比例。"
    )
    q1, q2, q3 = st.columns(3)
    q1.metric(
        "现价（自动）",
        "%.3f" % price,
        help="决策日 as_of 当天或之前最后一根日线的收盘价。",
    )
    q2.metric(
        "ATR14（自动）",
        "%.4f" % atr if atr > 0 else "缺失",
        help="14 日平均真实波幅；缺失时 1% 止损闸 fail closed。",
    )
    q3.metric(
        "数据日",
        str(pa.get("date") or "-"),
        help="实际使用的最后一根 bar，不会越过 as_of。",
    )
    atr_pct = result.get("atr_percentile")
    dynamic = decision.get("dynamic_risk") or {}
    if atr_pct is not None:
        if dynamic.get("scaled"):
            st.warning(
                "🟠 波动率自适应：ATR 近一年分位 %.1f%% ≥ 90%%，单笔风险预算由 %.2f%% 自动减半至 %.2f%%。"
                % (
                    float(atr_pct) * 100.0,
                    float(dynamic.get("base_risk_pct") or 0.0) * 100.0,
                    float(dynamic.get("effective_risk_pct") or 0.0) * 100.0,
                )
            )
        else:
            st.caption(
                "ATR 近一年分位 %.1f%%（样本 %s）；未触发 90%% 分位的风险预算减半。"
                % (float(atr_pct) * 100.0, result.get("atr_percentile_samples") or "-")
            )
    else:
        st.caption(
            "ATR 近一年分位不可用（样本 %s，少于 200 个 ATR 观测），"
            "本次不启用波动率自适应的风险预算减半。"
            % (result.get("atr_percentile_samples") or 0)
        )

    if decision.get("verdict") == "PASS":
        st.success("风控预检 PASS")
    else:
        st.error("风控预检 BLOCK")
    if decision.get("is_affordable") is False:
        st.warning(ai_prompt_builder.INSUFFICIENT_CAPITAL_MESSAGE)
        min_lot_notional = decision.get("min_lot_notional")
        if min_lot_notional:
            st.caption("一手所需资金约 %.2f 元。" % float(min_lot_notional))
    m = st.columns(4)
    m[0].metric(
        "最多可买",
        "%s 股" % format(int(decision["max_allowed_qty"]), ","),
        help="由 20% 单笔仓位与 ATR×倍数 的 1% 风险预算取小。",
    )
    m[1].metric(
        "最紧约束",
        _binding_label(decision.get("binding")),
        help="当前真正卡住仓位的闸门（中文简称，原始值见下方说明）。",
    )
    m[2].metric(
        "计划名义",
        "%.2f 元" % (price * qty),
        help="计划股数 × 现价，不含手续费。",
    )
    m[3].metric(
        "占资金",
        "%.2f%%" % (price * qty / capital * 100.0),
        help="计划名义 / 总资金；第一闸要求不超过 20%。",
    )
    st.caption(
        "%s 元资金，参考价 %.3f，ATR14 %.4f → 最多 %s 股（%s）。"
        % (
            format(int(capital), ","),
            price,
            atr,
            format(max_qty, ","),
            _binding_label(cap_detail.get("binding")),
        )
    )
    rows = []
    for chk in decision.get("checks", []):
        rows.append(
            {
                "闸门": chk.get("gate"),
                "上限": chk.get("limit"),
                "当前值": chk.get("value"),
                "通过": "PASS" if chk.get("passed") else "BLOCK",
                "说明": chk.get("detail"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    gate3 = next(
        (
            chk for chk in decision.get("checks", [])
            if chk.get("gate") == "dd_x_exposure_le_10pct"
        ),
        None,
    )
    if gate3:
        g_exposure = gate3.get("exposure")
        g_notional = gate3.get("suggested_notional")
        g_qty = gate3.get("suggested_qty")
        g_projected = gate3.get("projected_loss_pct")
        if g_exposure is None and capital > 0 and g_notional is not None:
            g_exposure = float(g_notional) / float(capital)
        st.info(
            "第三闸自动推导：第一二闸建议买入 %s 股 / %s 元 → exposure %s；"
            "历史真实 max_dd %s × exposure = 预期亏损 %s；容忍度 %s → %s。"
            % (
                format(int(g_qty), ",") if g_qty is not None else "缺失",
                "%.2f" % float(g_notional) if g_notional is not None else "缺失",
                _fmt_pct(g_exposure) if g_exposure is not None else "缺失",
                _fmt_pct(strategy_dd) if strategy_dd is not None else "缺失",
                _fmt_pct(g_projected) if g_projected is not None else "缺失",
                _fmt_pct(gate3.get("limit")),
                "PASS" if gate3.get("passed") else "BLOCK",
            )
        )
    if decision.get("suggestions"):
        st.warning("\n".join("- " + s for s in decision["suggestions"]))
    with st.expander("输入快照"):
        st.json(decision.get("inputs", {}))
    st.caption(
        "本页只做预检，不产生订单、不调用模拟执行器；实盘开关始终关闭。"
        "第三闸用第一二闸建议买入金额占比 × 历史真实回撤，缺失则 fail closed。"
    )


def _risk_radar_import() -> None:
    """Import a radar candidate into the risk form without typing a code."""
    result = st.session_state.get("radar_result") or {}
    matches = result.get("matches") or []
    if not matches:
        return
    held = _portfolio_held_symbols()
    candidates = [str(x.get("symbol")) for x in matches if str(x.get("symbol")) not in held]
    meta_by_symbol = {str(x.get("symbol")): x for x in matches}

    def _import_label(code: str) -> str:
        meta = meta_by_symbol.get(str(code)) or {}
        return labels.display_label(
            str(code),
            meta.get("name"),
            meta.get("sector") or meta.get("sector_name"),
        )

    with st.expander("从雷达候选导入（无需手输代码）", expanded=False):
        st.caption(
            "雷达扫描日 %s；已持仓标的不会出现在候选里。导入只切换风控标的，不产生订单。"
            % result.get("scan_date", "-")
        )
        if not candidates:
            st.info("本次雷达触发标的中没有未持仓候选。")
            return
        pick = st.selectbox(
            "选择候选",
            candidates,
            format_func=_import_label,
            key="risk_import_pick",
        )
        if st.button("带入风控预检", key="risk_import_btn"):
            st.session_state["risk_pending_code"] = pick
            st.session_state["risk_pending_temporary"] = False
            st.session_state["risk_pending_origin"] = "雷达"
            st.session_state["risk_flash"] = "已从雷达带入 %s，请核对参数后执行预检。" % _import_label(pick)
            st.rerun()


def _risk_record_panel(result: Dict[str, Any]) -> None:
    """Record the preflight plan as a local trade; BLOCK can be forced."""
    if not result:
        return
    decision = result.get("decision") or {}
    verdict = str(decision.get("verdict") or "UNKNOWN")
    with st.expander("记录买入到交易流水（仅本地账本）", expanded=False):
        st.caption(
            "把计划股数、买入价和 ATR 止损价写成一笔本地买入流水；"
            "不调用模拟执行器、不生成订单、不接券商。三闸 BLOCK 时需勾选确认才能强制记录，"
            "该笔会在持仓页标记 ⚠️ 违规建仓 并保留触发原因。"
        )
        loaded = _portfolio_valuation_or_none(as_of=str(result.get("as_of")))
        if loaded:
            _, valuation = loaded
            breach = portfolio.breach_summary(valuation)
            if breach.get("blocked"):
                st.error("组合已有止损击穿，先处理存量持仓，禁止新增买入。")
                return
        symbol = str(result.get("symbol"))
        held = _portfolio_held_symbols()
        if symbol in held:
            st.info("%s 已在持仓中；确认后会作为加仓流水并入移动平均成本。" % symbol)
        qty = int(result.get("qty") or 0)
        price = float(result.get("price") or 0.0)
        atr = float(result.get("atr") or 0.0)
        stop_mult = float(result.get("stop_mult") or 2.0)
        stop = round(price - stop_mult * atr, 4) if atr > 0 else None
        st.write(
            "计划：%s %d 股 @ %.4f，名义 %.2f 元；ATR 止损价 %s。"
            % (
                symbol,
                qty,
                price,
                qty * price,
                ("%.4f" % stop) if stop is not None else "缺失（ATR 不可用）",
            )
        )
        if qty <= 0 or price <= 0:
            st.warning("计划股数或价格无效，不能记录。")
            return

        reasons = [
            "%s：%s" % (chk.get("gate"), chk.get("detail"))
            for chk in decision.get("checks") or []
            if not chk.get("passed")
        ]
        forced = False
        block_reason = ""
        if verdict != "PASS":
            st.warning(
                "本次三闸结论为 %s，未通过：%s。系统仍允许你强制记录，但这笔买入"
                "会被标记为违规建仓，仅用于复盘。"
                % (verdict, "；".join(reasons) or "未提供原因")
            )
            forced = st.checkbox(
                "我已知晓违规，仍然强制记录买入",
                key="risk_force_record_ack",
                value=False,
            )
            block_reason = "三闸 %s｜%s｜预检 %s" % (
                verdict,
                "；".join(reasons) or "未提供原因",
                result.get("generated_at") or "-",
            )
            disabled = not forced
            label = "⚠️ 强制记录买入（标记违规建仓）"
        else:
            disabled = False
            label = "确认记录买入（不产生订单）"

        if st.button(label, key="risk_record_buy", type="primary" if verdict == "PASS" else "secondary", disabled=disabled):
            try:
                _save_trade(
                    symbol,
                    "buy",
                    str(result.get("as_of")),
                    price,
                    qty,
                    auto_fee=True,
                    note=(
                        "风控预检通过记录 %s" % (result.get("generated_at") or "")
                        if verdict == "PASS"
                        else "风控 %s 下强制记录 %s"
                        % (verdict, result.get("generated_at") or "")
                    ),
                    forced=forced,
                    block_reason=block_reason,
                    initial_stop=stop,
                    stop_price=stop,
                )
                st.session_state["portfolio_flash"] = {
                    "level": "warning" if forced else "success",
                    "message": (
                        "⚠️ 已强制记录违规买入 %s %d 股 @ %.4f；请到持仓页查看原因。"
                        if forced
                        else "已记录买入 %s %d 股 @ %.4f 到交易流水。"
                    )
                    % (symbol, qty, price),
                }
                st.session_state["risk_flash"] = (
                    "已强制记录（违规建仓），可在“持仓”页查看。" if forced
                    else "已记录到交易流水，可在“持仓”页查看。"
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error("记录失败：%s" % exc)


def _risk_allocation_panel(as_of: date) -> None:
    """Volatility-inverse allocation with a mandatory correlation check."""
    symbols = [s for s in data.list_symbols() if data.cache_exists(s, "none")]
    with st.expander("风险平价资产配置（2–5 只，波动大配资少）", expanded=False):
        st.caption(
            "按近 60 日 ATR 波动率倒数分配；分配前强制读取 120 日共同收益的 Pearson 相关性，"
            "r > 0.8 的标的自动降权 30% 并给出原因。只做本地资金规划，不产生订单。"
        )
        if len(symbols) < allocation.MIN_SYMBOLS:
            st.info("本地 none 缓存少于 2 只，无法做组合分配。")
            return

        radar_result = st.session_state.get("radar_result") or {}
        radar_codes = [
            str(x.get("symbol"))
            for x in radar_result.get("matches") or []
            if str(x.get("symbol")) in symbols
        ]
        if radar_codes:
            if st.button("导入雷达候选（最多 5 只）", key="risk_alloc_import"):
                st.session_state["risk_alloc_codes"] = radar_codes[: allocation.MAX_SYMBOLS]
                st.rerun()

        selected = st.multiselect(
            "选择 2–5 只标的",
            options=symbols,
            default=[],
            format_func=lambda s: labels.display_label(s),
            max_selections=allocation.MAX_SYMBOLS,
            key="risk_alloc_codes",
        )
        capital = st.number_input(
            "配置总资金（元）",
            min_value=10000.0,
            max_value=100000000.0,
            value=float(st.session_state.get("risk_capital", 200000.0)),
            step=10000.0,
            key="risk_alloc_capital",
        )
        run = st.button("开始风险平价分配", key="risk_alloc_run", type="primary")
        sig = (tuple(selected), str(as_of), round(float(capital), 2))
        if run:
            if len(selected) < allocation.MIN_SYMBOLS:
                st.warning("请至少选择 2 只标的。")
            else:
                with st.spinner("读取 ATR 与相关性矩阵..."):
                    try:
                        result = allocation.allocate(
                            selected, as_of=str(as_of), total_capital=float(capital)
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.session_state.pop("risk_alloc_result", None)
                        st.session_state.pop("risk_alloc_sig", None)
                        st.error("分配失败（不使用合成数据）：%s" % exc)
                    else:
                        st.session_state["risk_alloc_result"] = result
                        st.session_state["risk_alloc_sig"] = sig
        result = st.session_state.get("risk_alloc_result")
        if not result:
            return
        if st.session_state.get("risk_alloc_sig") != sig:
            st.info("选择、决策日或资金已变化，请重新点击“开始风险平价分配”。")
            return
        m1, m2, m3 = st.columns(3)
        m1.metric("已分配", "{:,.2f} 元".format(result["invested"]))
        m2.metric("剩余现金", "{:,.2f} 元".format(result["cash_left"]))
        m3.metric("共同交易日", int((result.get("correlation") or {}).get("overlap_days") or 0))
        alloc_rows = [
            {
                "代码": r["symbol"],
                "名称": r["name"],
                "价格": r["price"],
                "ATR%": round(float(r["atr_pct"]) * 100.0, 2),
                "基础权重%": round(float(r["base_weight"]) * 100.0, 2),
                "最终权重%": round(float(r["weight"]) * 100.0, 2),
                "股数": int(r["shares"]),
                "金额": round(float(r["amount"]), 2),
            }
            for r in result.get("allocations") or []
        ]
        st.dataframe(pd.DataFrame(alloc_rows), hide_index=True, use_container_width=True)
        corr = result.get("correlation") or {}
        matrix = corr.get("matrix") or {}
        if matrix:
            frame = pd.DataFrame(matrix).reindex(index=list(matrix.keys()), columns=list(matrix.keys()))
            st.caption("120 日 Pearson 相关系数矩阵（只读本地 none 缓存）")
            st.dataframe(frame.round(4), use_container_width=True)
        if result.get("penalised_pairs"):
            st.warning(
                "⚠️ 相关性降权："
                + "；".join(
                    "%s 与 %s 高度重合（r=%.4f），已自动降权（双方权重 ×%.1f）"
                    % (
                        p.get("name_a") or labels.display_label(p.get("a", "")),
                        p.get("name_b") or labels.display_label(p.get("b", "")),
                        float(p.get("r") or 0.0),
                        float(p.get("factor_a") or allocation.OVERLAP_PENALTY),
                    )
                    for p in result["penalised_pairs"]
                )
            )
        for reason in result.get("reasons") or []:
            st.caption("· " + str(reason))
        if result.get("allocations"):
            pick = st.selectbox(
                "把分配结果带入风控（逐只执行，不批量下单）",
                [r["symbol"] for r in result["allocations"]],
                format_func=lambda s: labels.display_label(s),
                key="risk_alloc_to_risk_pick",
            )
            if st.button("带入风控预检", key="risk_alloc_to_risk_btn"):
                st.session_state["risk_pending_code"] = pick
                st.session_state["risk_pending_temporary"] = False
                st.session_state["risk_pending_origin"] = "组合分配"
                st.session_state["risk_flash"] = "已带入组合分配中的 %s，请核对股数与资金。" % labels.display_label(pick)
                st.rerun()
        st.caption(
            "组合分配只输出目标股数与金额；整手向下取整，剩余留现金。"
            " 本页不写缓存、不调用模拟执行器、不接券商。"
        )


def page_risk() -> None:
    _apply_pending_symbol("risk_symbol")
    flash = st.session_state.pop("risk_flash", None)
    st.header("风控 · 三闸预检与最大可买")
    if flash:
        st.success(flash)
    st.info(
        "这是你的保命线：限制单笔不超过 20%、单笔亏损不超过总资金 1%、总回撤不超预算。"
    )
    st.caption(
        "现价与 ATR14 自动读本地日线缓存，不需要手填；缺失时 fail closed，不会猜一个值。"
    )
    _portfolio_breach_banner()
    _risk_macro_circuit_warning()
    _risk_radar_import()

    # Plain widgets, not st.form: every edit is a normal rerun whose widget
    # return value is the value shown on screen.  Defaults are seeded once into
    # session_state and the widgets are created WITHOUT a static value= argument,
    # so a navigation/rerun can never silently reset the inputs to old defaults.
    # Streamlit may garbage-collect widget keys when a page stops rendering.
    # Keep a plain (non-widget) preferences snapshot so navigating away and
    # back restores the user's last edit instead of the factory default.
    prefs = st.session_state.setdefault("risk_prefs", {})

    if "risk_as_of" not in st.session_state:
        saved_day = prefs.get("as_of")
        try:
            st.session_state["risk_as_of"] = (
                date.fromisoformat(str(saved_day)) if saved_day
                else _default_date_range()[1]
            )
        except ValueError:
            st.session_state["risk_as_of"] = _default_date_range()[1]

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        symbol = _symbol_selector("risk_symbol")
    as_of = c2.date_input("决策日 as_of", key="risk_as_of")

    if "risk_capital" not in st.session_state:
        st.session_state["risk_capital"] = float(
            prefs.get("capital", 200000.0)
        )
    capital = c3.number_input(
        "总资金（元）", min_value=10000.0, max_value=100000000.0,
        step=10000.0, key="risk_capital",
        help="只影响仓位上限，不改变价格或 ATR。",
    )
    if symbol:
        _stale_cache_warning(symbol)

    auto_result: Dict[str, Any] = {}
    if symbol:
        auto_result = _auto_strategy_analysis(symbol, as_of, capital)
        auto_ok = bool(auto_result.get("ok"))
        auto_dd = float(auto_result["max_dd"]) if auto_ok else None
        if auto_ok:
            auto_run = "自动回测 %s~%s（%s 笔）" % (
                auto_result.get("first_date") or "-",
                auto_result.get("last_date") or "-",
                int(auto_result.get("trades") or 0),
            )
        else:
            auto_run = ""
    else:
        auto_ok = False
        auto_dd = None
        auto_run = ""

    qty_key = "risk_qty_%s" % (symbol or "none")
    dd_key = "risk_strategy_dd_%s" % (symbol or "none")
    total_loss_key = "risk_total_loss_%s" % (symbol or "none")
    stop_mult_key = "risk_stop_mult_%s" % (symbol or "none")

    # Seed each symbol's keys exactly once.  Do not pass value= below: the
    # session_state value is the single source of truth after the first render.
    qty_prefs = prefs.get("qty") if isinstance(prefs.get("qty"), dict) else {}
    dd_prefs = (
        prefs.get("strategy_dd")
        if isinstance(prefs.get("strategy_dd"), dict) else {}
    )
    loss_prefs = (
        prefs.get("total_loss")
        if isinstance(prefs.get("total_loss"), dict) else {}
    )
    stop_prefs = (
        prefs.get("stop_mult")
        if isinstance(prefs.get("stop_mult"), dict) else {}
    )
    st.session_state.setdefault(qty_key, int(qty_prefs.get(symbol, 0)))
    st.session_state.setdefault(
        dd_key, float(dd_prefs.get(symbol, auto_dd if auto_ok else 0.10))
    )
    st.session_state.setdefault(
        total_loss_key, float(loss_prefs.get(symbol, 0.10))
    )
    st.session_state.setdefault(
        stop_mult_key, float(stop_prefs.get(symbol, 2.0))
    )

    with st.expander("高级设置（默认即可，不懂就别改）", expanded=False):
        qty_in = st.number_input(
            "计划买入股数（0 = 自动取最大可买）", min_value=0, max_value=10000000,
            step=100, key=qty_key,
            help="默认 0：自动取 20% 仓位与 1% ATR 风险预算的较小值。",
        )
        d1, d2, d3 = st.columns(3)
        strategy_dd = d1.number_input(
            "策略历史最大回撤", min_value=0.0, max_value=1.0, step=0.001,
            format="%.3f", key=dd_key,
            help="默认取风控页自动静默回测得到的真实 max_dd；自动回测不可用时第三闸 fail closed。",
        )
        total_loss = d2.number_input(
            "可容忍总亏损", min_value=0.0, max_value=1.0, step=0.01,
            format="%.2f", key=total_loss_key,
            help="第三闸容忍度，默认 10%；超过就 BLOCK，不进入模拟执行。"
            "它不等同于单笔 1% 风险预算。",
        )
        stop_mult = d3.number_input(
            "ATR 止损倍数", min_value=0.5, max_value=6.0, step=0.5,
            format="%.1f", key=stop_mult_key,
            help="默认 2 倍 ATR；单笔最大亏损按这个距离反推。",
        )
    # Persist the exact values from this render.  These survive page switches
    # even when Streamlit removes the widget keys themselves.
    prefs["as_of"] = str(as_of)
    prefs["capital"] = float(capital)
    for pref_name, value in (
        ("qty", int(qty_in)),
        ("strategy_dd", float(strategy_dd)),
        ("total_loss", float(total_loss)),
        ("stop_mult", float(stop_mult)),
    ):
        bucket = prefs.get(pref_name)
        if not isinstance(bucket, dict):
            bucket = {}
        bucket[symbol or "none"] = value
        prefs[pref_name] = bucket

    if auto_ok:
        if abs(float(strategy_dd) - float(auto_dd)) > 1e-9:
            st.warning(
                "回测真实 max_dd：%.2f%%（%s）；当前手动设定：%.2f%%。"
                "风控按手动值计算，Prompt 会同时展示两者。"
                % (auto_dd * 100.0, auto_run, float(strategy_dd) * 100.0)
            )
        else:
            st.caption(
                "第三闸自动口径：用默认策略在本地 PIT 缓存上静默回测得到真实 max_dd = %.2f%%（%s），无需先手动跑回测。"
                % (auto_dd * 100.0, auto_run)
            )
    elif symbol:
        st.error(
            "%s。第三闸将 fail closed（无法计算真实回撤时不放行仓位）；"
            "下方“策略历史最大回撤”数值仅用于展示，不替代真实回撤。"
            % (auto_result.get("reason") or "无法计算历史回撤（数据不足/无交易）")
        )
    submitted = st.button("🚀 执行风控预检", type="primary")

    if not symbol:
        return

    # Capture every widget value exactly as returned by this form run.  The
    # signature is what the result panel and the AI prompt use to prove they
    # describe the same parameter set; no default or cached prior value leaks in.
    params = _risk_params_snapshot(
        symbol, as_of, capital, qty_in, strategy_dd,
        total_loss, stop_mult,
    )
    params_sig = _risk_params_signature(params)

    if submitted:
        # A new explicit run invalidates the old snapshot before any read.
        # An AI prompt is bound to the previous target/decision-day/params, so
        # clear it too and tell the user where to regenerate it.
        if any(key in st.session_state for key in _AI_PROMPT_STATE_KEYS):
            st.session_state["ai_prompt_cleared_on_risk"] = True
        _clear_ai_prompt_state()
        st.session_state.pop("risk_result", None)
        st.session_state.pop("risk_error", None)
        try:
            pa = data.price_atr(symbol, as_of=str(as_of))
            price = float(pa["price"])
            atr = float(pa["atr14"] or 0.0)
            ap = data.atr_percentile(symbol, as_of=str(as_of))
            atr_percentile = ap.get("atr_percentile")
            base_risk_pct = float(risk.DEFAULT_MAX_TRADE_LOSS_PCT)
            effective_risk_pct = (
                base_risk_pct * 0.5
                if atr_percentile is not None and float(atr_percentile) >= 0.90
                else base_risk_pct
            )
            # Pass the two hard caps explicitly.  They are fixed policy values,
            # but must still travel through the call boundary, not hide in
            # risk.py defaults that a future UI change could forget to update.
            max_qty, cap_detail = risk.max_buy_qty(
                float(capital), price, atr if atr > 0 else None,
                stop_atr_mult=float(stop_mult),
                max_position_pct=risk.DEFAULT_MAX_POSITION_PCT,
                max_trade_loss_pct=effective_risk_pct,
            )
            qty = int(qty_in) if int(qty_in) > 0 else int(max_qty)
            if auto_ok:
                effective_dd = float(strategy_dd)
                if abs(effective_dd - float(auto_dd)) > 1e-9:
                    dd_source = "manual_override"
                else:
                    dd_source = "auto_default_strategy"
            else:
                # V5.3 fail closed: never substitute an assumed 10% drawdown
                # when the in-process backtest could not produce a real one.
                effective_dd = None
                dd_source = "auto_unavailable_fail_closed"
            account = {
                "equity": float(capital),
                "strategy_max_dd": effective_dd,
                "auto_strategy_max_dd": auto_dd,
                "strategy_dd_source": dd_source,
                "max_total_loss_pct": float(total_loss),
            }
            order = {
                "symbol": symbol,
                "side": "buy",
                "qty": int(qty),
                "price": price,
                "atr14": atr if atr > 0 else None,
                "stop_atr_mult": float(stop_mult),
                "lot": 100,
                "atr_percentile": atr_percentile,
                "atr_percentile_samples": ap.get("samples"),
            }
            limits = {
                "max_position_pct": risk.DEFAULT_MAX_POSITION_PCT,
                "max_trade_loss_pct": risk.DEFAULT_MAX_TRADE_LOSS_PCT,
                "max_total_loss_pct": float(total_loss),
                "stop_atr_mult": float(stop_mult),
                "lot": 100,
            }
            decision = risk.evaluate_risk(order, account, limits=limits)
            st.session_state["risk_result"] = {
                "symbol": symbol,
                "name": data.symbol_name(symbol, "qfq") or symbol,
                "as_of": str(as_of),
                "capital": float(capital),
                "qty_input": int(qty_in),
                "qty": int(qty),
                "price": price,
                "atr": atr,
                "atr_percentile": atr_percentile,
                "atr_percentile_samples": ap.get("samples"),
                "base_risk_pct": base_risk_pct,
                "effective_risk_pct": effective_risk_pct,
                "max_qty": int(max_qty),
                "cap_detail": cap_detail,
                "decision": decision,
                "price_info": pa,
                "strategy_dd": float(strategy_dd),
                "total_loss": float(total_loss),
                "stop_mult": float(stop_mult),
                "auto_dd": auto_dd,
                "auto_run": auto_run,
                "auto_ok": bool(auto_ok),
                "auto_reason": auto_result.get("reason") or "",
                "auto_top_losses": auto_result.get("top_losses") or [],
                "auto_trades": int(auto_result.get("trades") or 0),
                "auto_data_ref": auto_result.get("data_ref") or "",
                "auto_peak_date": auto_result.get("peak_date"),
                "auto_trough_date": auto_result.get("trough_date"),
                "auto_recovery_date": auto_result.get("recovery_date"),
                "auto_metrics": auto_result.get("metrics") or {},
                "params": params,
                "params_signature": params_sig,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }
        except Exception as exc:  # noqa: BLE001 - real error, no fake result
            st.session_state["risk_error"] = str(exc)

    error = st.session_state.get("risk_error")
    if error:
        st.error("风控预检失败：%s" % error)
    result = st.session_state.get("risk_result")
    if result:
        if (
            result.get("params_signature") is not None
            and result.get("params_signature") != params_sig
        ):
            st.warning(
                "检测到表单参数已修改，下面仍是上一次预检的旧快照；"
                "请点击“🚀 执行风控预检”重新计算。"
            )
        _risk_result_panel(result)
    else:
        _risk_placeholder()

    if st.session_state.pop("ai_prompt_cleared_on_risk", False):
        st.info(
            "预检标的、决策日或风控参数已变化，旧 Prompt 已清空；"
            "请到“AI 诊股”页重新生成。"
        )

    if result:
        _risk_record_panel(result)

    st.divider()
    _risk_allocation_panel(as_of)


# ---------------------------------------------------------------------------
# V1.9 live sector / market pages
# ---------------------------------------------------------------------------
def _pct_text(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return ("{:+.%df}%%" % digits).format(float(value))
    except (TypeError, ValueError):
        return "—"


def _yi_text(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return "{:,.2f}".format(float(value) / 1e8)
    except (TypeError, ValueError):
        return "—"


def _flow_text(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return "{:+.2f} 亿".format(float(value) / 1e8)
    except (TypeError, ValueError):
        return "—"


def _sector_card(rank: int, item: Dict[str, Any], max_abs: float) -> None:
    pct = float(item.get("pct") or 0.0)
    intensity = min(1.0, abs(pct) / max_abs) if max_abs else 0.0
    if pct >= 0:
        rgb = "220,38,38"
        border = "rgba(185,28,28,%.2f)" % (0.25 + 0.65 * intensity)
    else:
        rgb = "22,163,74"
        border = "rgba(21,128,61,%.2f)" % (0.25 + 0.65 * intensity)
    bg = "rgba(%s,%.2f)" % (rgb, 0.14 + 0.68 * intensity)
    fg = "#ffffff" if intensity > 0.55 else "#111827"
    sub = "#f3f4f6" if fg == "#ffffff" else "#4b5563"
    leader = html_lib.escape(str(item.get("leader") or "—"))
    leader_pct = _pct_text(item.get("leader_pct"))
    meta = (
        "覆盖 %d 只" % int(item["count"])
        if item.get("count")
        else html_lib.escape(str(item.get("code") or ""))
    )
    flow = item.get("fund_flow")
    flow_line = (
        "<div style='font-size:11px;color:%s;margin-top:3px'>主力 %s</div>"
        % (sub, _flow_text(flow))
        if flow is not None
        else ""
    )
    st.markdown(
        (
            "<div style='height:126px;padding:11px 13px;border-radius:10px;"
            "background:%s;border:1px solid %s;color:%s;margin-bottom:8px'>"
            "<div style='display:flex;justify-content:space-between;font-size:12px;color:%s'>"
            "<span>#%d</span><span>%s</span></div>"
            "<div style='font-size:17px;font-weight:700;margin-top:3px'>%s</div>"
            "<div style='font-size:25px;font-weight:800;line-height:1.15'>%s</div>"
            "<div style='font-size:12px;color:%s;margin-top:2px'>领涨 %s %s</div>%s"
            "</div>"
        )
        % (
            bg, border, fg, sub, rank, meta,
            html_lib.escape(str(item.get("name") or "")), _pct_text(pct),
            sub, leader, leader_pct, flow_line,
        ),
        unsafe_allow_html=True,
    )


def _radar_watchlist_add(code: str) -> None:
    """V5.3.1: persist a radar candidate into the explicit watchlist.

    The scan itself never writes the watchlist; this is an explicit user action.
    If the candidate only exists in DuckDB, fetch its audited local cache first
    through the same add-symbol path as the data page.  Every failure is shown
    in the red flash banner on the radar page -- never silently dropped.
    """
    try:
        symbol = add_symbol.normalize_symbol(str(code))
    except Exception as exc:  # noqa: BLE001
        st.session_state["radar_flash"] = {
            "level": "error",
            "text": "加入自选失败：代码 %s 无法识别（%s）。" % (code, exc),
        }
        st.rerun()
        return
    try:
        added = None
        if not _has_local_cache(symbol):
            with st.spinner("本地没有 %s 缓存，先拉取并审计日线..." % symbol):
                added = add_symbol.add_symbol(symbol)
        raw_name = (added or {}).get("name") or data.symbol_name(symbol, "qfq") or ""
        name = raw_name if raw_name and raw_name != symbol else None
        data.add_to_watchlist(symbol)
        st.session_state["radar_flash"] = {
            "level": "success",
            "text": "✅ 已加入自选：%s" % labels.display_label(symbol, name),
        }
    except Exception as exc:  # noqa: BLE001 - surface the concrete write/fetch error
        st.session_state["radar_flash"] = {
            "level": "error",
            "text": "加入自选失败：%s" % exc,
        }
    st.rerun()


def _jump_to_risk(code: str, temporary: bool = False, origin: str = "板块页") -> None:
    """Hand a constituent / radar candidate over to the risk page.

    If the stock has no local cache yet, fetch it first (explicit network I/O,
    the same audited add-symbol path as the data page).  When temporary is true
    the cache is a short-lived radar research copy and is eligible for the
    7-day temporary-cache cleanup; the symbol is still added to the explicit
    watchlist, and cleanup_temp_cache protects watchlist symbols.  The
    temporary flag never skips the watchlist write: V5.3.0 silently lost the
    add when a radar hand-off only cached the CSV.  On failure we stay on the
    current page and show the reason — no synthetic row.
    """
    try:
        symbol = add_symbol.normalize_symbol(str(code))
    except Exception as exc:
        st.error("代码 %s 无法识别：%s" % (code, exc))
        return
    # V5.3.1: ensure the audited local cache first.  The watchlist write is
    # performed by _apply_pending_symbol on the risk page, so a failed fetch
    # cannot leave a half-added symbol in config/watchlist.txt.  A hand-off that
    # only cached the CSV without writing the watchlist was the V5.3.0 bug.
    if not _has_local_cache(symbol):
        with st.spinner("本地没有 %s 缓存，先拉取日线..." % symbol):
            try:
                added = add_symbol.add_symbol(symbol, temporary=temporary)
            except Exception as exc:  # noqa: BLE001 - surface endpoint failure
                st.error("拉取 %s 失败，未跳转：%s" % (symbol, exc))
                return
        st.success(
            "%s 已加入本地缓存。"
            % labels.display_label(symbol)
        )
    st.session_state["risk_pending_code"] = symbol
    st.session_state["risk_pending_temporary"] = bool(temporary)
    st.session_state["risk_pending_origin"] = origin
    st.session_state["pending_nav"] = "风控"
    st.query_params["page"] = "风控"
    if temporary:
        try:
            report = cache_guard.cleanup_temp_cache()
            if int(report.get("deleted") or 0) > 0:
                st.session_state["risk_flash"] = (
                    "临时雷达缓存已清理 %d 项，释放 %.1f KB。"
                    % (int(report["deleted"]), float(report.get("bytes_freed") or 0) / 1024.0)
                )
        except Exception:  # noqa: BLE001 - cleanup must never block the hand-off
            pass
    st.rerun()


def page_sectors() -> None:
    st.subheader("板块轮动 · 行业强弱与领涨股")
    st.caption(
        "在线即时分析：直接读取公开行情接口并在内存中计算，不读本地 PIT 缓存、"
        "不写缓存、不调用回测/风控/执行器。"
    )
    c1, c2 = st.columns([1, 4])
    refresh = c1.button("刷新在线数据", key="sector_refresh", type="primary")
    c2.caption("接口失败只在下方报错，不影响大盘温度或其他页面。")
    if refresh:
        market_data.clear_cache()
        st.rerun()
    try:
        with st.spinner("正在拉取行业板块行情..."):
            payload = market_data.get_sector_data()
    except Exception as exc:  # noqa: BLE001 - endpoint failure must not crash the app
        st.error("板块数据加载失败：%s" % exc)
        st.info("可能是接口限流、盘前无行情或网络不可达；点击“刷新在线数据”重试。")
        return

    sectors = list(payload.get("sectors") or [])
    if not sectors:
        st.warning("接口返回空板块列表，未做任何合成兜底。")
        return
    st.caption(
        "数据源：%s · 快照时间：%s · 覆盖 %d 个行业"
        % (payload.get("source_label"), payload.get("as_of"), len(sectors))
    )
    if payload.get("warning"):
        st.warning(payload["warning"])
    if not payload.get("fund_flow_available"):
        st.caption(
            "资金流向：当前备用源不提供，表格显示为“—”；不估算、不填充假值。"
        )

    st.subheader("强势 / 弱势行业 Top 10（并列）")
    st.caption(
        "左侧为当日涨幅前 10（强势），右侧为跌幅前 10（弱势）。"
        "弱势行业可用于寻找超跌反弹或规避下跌趋势，不代表买卖建议。"
    )
    top = list(payload.get("top10") or sectors[:10])
    weak = sorted(
        sectors, key=lambda x: float(x.get("pct") or 0.0)
    )[:10]
    grid = st.columns(2)
    for col, label, items in (
        (grid[0], "🔴 强势行业 Top 10", top),
        (grid[1], "🟢 弱势行业 Top 10", weak),
    ):
        with col:
            st.markdown("**%s**" % label)
            if not items:
                st.info("没有可展示的行业。")
                continue
            local_abs = max(
                [abs(float(x.get("pct") or 0.0)) for x in items] or [1.0]
            ) or 1.0
            for start in range(0, len(items), 2):
                pair = st.columns(2)
                for offset, cell in enumerate(pair):
                    idx = start + offset
                    if idx >= len(items):
                        continue
                    with cell:
                        _sector_card(idx + 1, items[idx], local_abs)

    st.subheader("全部行业涨跌幅排名")
    table_rows = []
    for idx, item in enumerate(sectors, 1):
        table_rows.append(
            {
                "排名": idx,
                "行业": item.get("name"),
                "涨跌幅": _pct_text(item.get("pct")),
                "领涨股": item.get("leader") or "—",
                "领涨股涨幅": _pct_text(item.get("leader_pct")),
                "成交额(亿)": _yi_text(item.get("amount")),
                "主力净流入": _flow_text(item.get("fund_flow")),
                "上涨/下跌": (
                    "%s / %s" % (item.get("up_count"), item.get("down_count"))
                    if item.get("up_count") is not None and item.get("down_count") is not None
                    else "—"
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(table_rows),
        hide_index=True,
        width="stretch",
        height=min(650, 38 + 35 * len(table_rows)),
    )
    if payload.get("source") == "sina":
        st.caption(
            "行业表中的领涨股/涨幅来自新浪行业统计端点；成分股表来自实时行情快照。"
            "两端点快照时间可能有分钟级滞后，个股涨跌幅以成分股表为准。"
        )

    st.subheader("行业成分股（前 10 强势）")
    labels = ["%s · %s" % (x.get("name"), x.get("code")) for x in sectors]
    picked = st.selectbox("选择行业", labels, key="sector_detail_pick")
    selected = sectors[labels.index(picked)]
    local_symbols = list(data.list_symbols())
    self_codes = [
        code for code in sector_classifier.symbols_in_sector(selected.get("name"))
        if code in set(local_symbols)
    ]
    if self_codes:
        name_map = {x["symbol"]: x.get("name") or x["symbol"] for x in data.list_universe()}
        st.info(
            "你的自选股中属于【%s】：%s"
            % (
                selected.get("name"),
                "、".join("%s %s" % (code, name_map.get(code, "")) for code in self_codes),
            )
        )
    else:
        st.caption("自选股中没有登记在【%s】的标的。" % selected.get("name"))
    try:
        with st.spinner("正在读取 %s 的成分股..." % selected.get("name")):
            detail = market_data.get_sector_constituents(
                selected.get("code"), payload.get("source"), limit=10
            )
    except Exception as exc:  # noqa: BLE001
        st.error("成分股加载失败：%s" % exc)
        st.info("行业列表仍然可用；只影响当前行业的成分股明细。")
        return
    self_set = set(self_codes)
    held_map = _portfolio_held_symbols()
    detail_rows = []
    for idx, row in enumerate(detail.get("rows") or [], 1):
        code = str(row.get("code"))
        detail_rows.append(
            {
                "排名": idx,
                "代码": code,
                "名称": row.get("name"),
                "现价": _fmt_num(row.get("price"), 3),
                "涨跌幅": _pct_text(row.get("pct")),
                "成交额(亿)": _yi_text(row.get("amount")),
                "换手率%": (
                    "%.2f" % float(row["turnover"])
                    if row.get("turnover") is not None
                    else "—"
                ),
                "自选": "✓" if code in self_set else "",
                "持仓": "已持仓/不可重复开仓" if code in held_map else "",
            }
        )
    st.caption(
        "点击行尾“去风控”可直接把该股票带入风控页；本地无缓存时会先走一次"
        "公开日线拉取，失败则留在本页并报错。"
    )
    widths = [0.45, 0.95, 1.25, 0.8, 0.8, 0.9, 0.75, 0.38, 1.0, 0.85, 0.9, 0.9]
    header = st.columns(widths)
    for col, title in zip(
        header,
        ["排名", "代码", "名称", "现价", "涨跌幅", "成交额(亿)", "换手率%", "自选", "持仓", "风控", "买入", "分配"],
    ):
        col.markdown("**%s**" % title)
    sector_as_of = _latest_trade_date_or_today()
    for row in detail_rows:
        cells = st.columns(widths)
        cells[0].write(row["排名"])
        cells[1].write(row["代码"])
        cells[2].write(row["名称"])
        cells[3].write(row["现价"])
        cells[4].write(row["涨跌幅"])
        cells[5].write(row["成交额(亿)"])
        cells[6].write(row["换手率%"])
        cells[7].write(row["自选"])
        cells[8].write(row["持仓"])
        code = str(row["代码"])
        if row["持仓"]:
            cells[9].button(
                "已持仓",
                key="sector_held_%s_%s" % (code, row["排名"]),
                width="stretch",
                disabled=True,
                help="该标的已在持仓台账中，按不可重复开仓处理；可到持仓页加仓/减仓。",
            )
        elif cells[9].button(
            "去风控",
            key="sector_to_risk_%s_%s" % (code, row["排名"]),
            width="stretch",
            help="带入风控页并自动选中 %s" % code,
        ):
            _jump_to_risk(code)
        if cells[10].button(
            "买入建仓",
            key="sector_buy_%s_%s" % (code, row["排名"]),
            width="stretch",
            help="弹出买入对话框并自动带入本地最新价",
        ):
            _open_buy_dialog(code, sector_as_of)
        has_none = data.cache_exists(code, "none")
        if cells[11].button(
            "带入分配",
            key="sector_alloc_%s_%s" % (code, row["排名"]),
            width="stretch",
            disabled=not has_none,
            help="注入风控页资金分配器" if has_none else "本地无 none 缓存，先“去风控”拉取日线后再分配",
        ):
            st.session_state["risk_alloc_codes"] = [code]
            st.session_state["risk_flash"] = "已把 %s 注入资金分配器。" % code
            st.session_state["pending_nav"] = "风控"
            st.rerun()
    filtered = int(detail.get("filtered_out") or 0)
    filter_note = (
        "已剔除停牌/零成交 %d 只；" % filtered
        if filtered
        else "未发现停牌/零成交；"
    )
    st.caption(
        "成分股按当日涨跌幅降序，最多取前 10；%s只做展示，不构成买卖建议。"
        "行业分类来源：%s。本页不产生订单，live 开关保持关闭。"
        % (filter_note, detail.get("source_label"))
    )

    st.divider()
    st.subheader("官方概念板块 · 本地 DuckDB 成分股表现")
    st.caption(
        "概念目录与成分股来自同花顺官方 API；涨跌幅只用本地 DuckDB 已落盘的日线计算，"
        "不联网取价、不写 PIT 缓存、不产生订单。"
    )
    if not local_secrets.has_hithink_api_key():
        st.info(
            "未配置官方 API Key：概念目录与成分股接口不可用。"
            "请到“数据”页配置后重试；本节不降级、不合成概念。"
        )
    else:
        concept_loaded = st.checkbox(
            "加载官方概念目录（390 个概念，只读缓存 1 小时）",
            key="concept_catalog_toggle",
        )
        if concept_loaded:
            try:
                with st.spinner("正在读取官方概念目录..."):
                    catalog = hithink_api.concept_catalog()
            except Exception as exc:  # noqa: BLE001
                st.error("概念目录接口失败（API_FAILED）：%s" % exc)
                catalog = []
            if catalog:
                concept_labels = [
                    "%s · %s" % (item.get("name"), item.get("thscode"))
                    for item in catalog
                    if isinstance(item, dict) and item.get("thscode")
                ]
                concept_by_label = {
                    "%s · %s" % (item.get("name"), item.get("thscode")): item
                    for item in catalog
                    if isinstance(item, dict) and item.get("thscode")
                }
                picked_concept = st.selectbox(
                    "选择概念板块",
                    concept_labels,
                    key="concept_board_pick",
                )
                if st.button(
                    "查询该概念成分股表现",
                    key="concept_board_query",
                    type="primary",
                ):
                    selected_concept = concept_by_label[picked_concept]
                    as_of_text = _latest_trade_date_or_today().isoformat()
                    with st.spinner("正在用本地 DuckDB 计算成分股涨跌..."):
                        board = concept_board.board_performance(
                            selected_concept.get("thscode"), as_of=as_of_text
                        )
                    if not board.get("ok"):
                        status = board.get("status")
                        reason = board.get("reason") or ""
                        mapping = {
                            "API_FAILED": "API_FAILED：官方概念接口失败",
                            "NO_CONSTITUENTS": "NO_CONSTITUENTS：官方成分股为空",
                            "LOCAL_DATA_FAILED": "LOCAL_DATA_FAILED：本地 DuckDB 查询失败",
                            "NO_LOCAL_BARS": "NO_LOCAL_BARS：本地无可用日线",
                        }
                        st.warning("%s；%s" % (mapping.get(status, status), reason))
                        st.caption("该结果不构成板块涨跌结论；不得用其他日期或合成数据替代。")
                    else:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("本地计算日", board.get("scan_date"))
                        c2.metric("有价成分股", "%d / %d" % (
                            board.get("priced_count"), board.get("member_count")
                        ))
                        c3.metric("上涨 / 下跌 / 平盘", "%d / %d / %d" % (
                            board.get("up"), board.get("down"), board.get("flat")
                        ))
                        c4.metric("涨跌幅中位数", _pct_text(
                            float(board.get("median_pct") or 0.0) * 100.0
                        ))
                        rows = []
                        for idx, item in enumerate(board.get("top") or [], 1):
                            rows.append({
                                "排名": idx,
                                "代码": item.get("ticker"),
                                "名称": item.get("name"),
                                "收盘": _fmt_num(item.get("close"), 3),
                                "前收": _fmt_num(item.get("prev_close"), 3),
                                "涨跌幅": _pct_text(float(item.get("pct") or 0.0) * 100.0),
                            })
                        st.dataframe(
                            pd.DataFrame(rows),
                            hide_index=True,
                            width="stretch",
                        )
                        st.caption(
                            "成分股按本地计算日涨跌幅降序，最多 10 只；上一交易日 = %s。"
                            "该表只读本地历史，不代表实时行情。" % board.get("prev_date")
                        )
            else:
                st.caption("概念目录为空或接口失败，本节不做兜底。")

    st.divider()
    section_ai_panel.render(
        section_ai.SECTION_SECTORS,
        payload,
        prefix="sectors_ai",
        title="板块轮动 · AI 证据报告",
    )


def _temperature_card(temp: Dict[str, Any]) -> None:
    score = float(temp.get("score") or 0.0)
    tone = str(temp.get("tone") or "neutral")
    palette = {
        "cold": ("#dcfce7", "#166534", "#16a34a"),
        "neutral": ("#fef3c7", "#92400e", "#f59e0b"),
        "hot": ("#fee2e2", "#991b1b", "#dc2626"),
    }
    bg, fg, border = palette.get(tone, palette["neutral"])
    label = html_lib.escape(str(temp.get("label") or "震荡"))
    st.markdown(
        (
            "<div style='padding:18px 20px;border-radius:12px;background:%s;"
            "border:2px solid %s;color:%s;text-align:center'>"
            "<div style='font-size:12px;letter-spacing:1px'>市场温度计 · 0-100</div>"
            "<div style='font-size:64px;font-weight:900;line-height:1.05'>%.1f</div>"
            "<div style='font-size:26px;font-weight:800'>%s</div>"
            "<div style='font-size:11px;margin-top:5px;opacity:.85'>"
            "&lt;30 冰点 · 30-70 震荡 · &gt;70 过热</div>"
            "</div>"
        )
        % (bg, border, fg, score, label),
        unsafe_allow_html=True,
    )


def _macro_pct_text(value: Any) -> str:
    try:
        return "%+.2f%%" % (float(value) * 100.0)
    except (TypeError, ValueError):
        return "—"


def _macro_derivative_summary() -> tuple:
    """Read-only summary of the V6.1 futures/aluminium snapshot for the card.

    Returns (futures_text, cost_text, futures_block, commodity_block).  Any
    missing or malformed data degrades to an explicit "暂缺" label instead of
    raising or blocking the market page.
    """
    try:
        snapshot = macro_scraper.load_snapshot()
    except Exception:  # noqa: BLE001 - the card must never block the page
        snapshot = None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    futures = snapshot.get("futures_basis") or {}
    futures = futures if isinstance(futures, dict) else {}
    commodity = snapshot.get("commodity_aluminum") or {}
    commodity = commodity if isinstance(commodity, dict) else {}

    if futures.get("available"):
        parts = []
        for item in futures.get("items") or []:
            if not isinstance(item, dict):
                continue
            edge = str(item.get("edge") or "")
            change = item.get("abs_change_pct_points")
            try:
                # Display basis is futures - spot, so the day-over-day
                # change flips sign together with the level.
                change_text = "%+.2fpct" % -float(change)
            except (TypeError, ValueError):
                change_text = "—"
            parts.append(
                "%s %s%s（%s %s）"
                % (
                    item.get("variety") or "",
                    basis_view.state(item.get("basis_state")),
                    _macro_pct_text(basis_view.rate(item.get("basis_rate"))),
                    edge or "边际未知",
                    change_text,
                )
            )
        futures_text = "；".join(parts) if parts else "期货数据暂缺"
        institutions = futures.get("institutions") or []
        if institutions:
            first = institutions[0]
            futures_text += "；%s 前20席位净持仓 %s 手" % (
                first.get("variety") or "IF",
                first.get("net_position") if first.get("net_position") is not None else "—",
            )
    else:
        futures_text = "期货数据暂缺"

    if commodity.get("available"):
        inv = commodity.get("inventory")
        inv_change = commodity.get("inventory_change")
        inv_text = "库存 %s 吨" % ("%.0f" % float(inv)) if inv is not None else "库存缺失"
        if inv_change is not None:
            inv_text += "（%s %.0f 吨）" % (
                commodity.get("inventory_trend") or "变化",
                abs(float(inv_change)),
            )
        cost_text = "沪铝 AL0 %s 元/吨（近5日 %s），%s，%s；%s" % (
            "%.0f" % float(commodity.get("close")) if commodity.get("close") is not None else "—",
            _macro_pct_text(commodity.get("change_5d")),
            inv_text,
            commodity.get("trend") or "趋势未知",
            commodity.get("cost_signal") or "成本端影响未知",
        )
    else:
        cost_text = "沪铝数据暂缺"
    return futures_text, cost_text, futures, commodity


_MACRO_BRAIN_SOURCE = "data/cache/macro_context.json"


def _macro_brain_load() -> Optional[Dict[str, Any]]:
    """Load only the V6.4 macro-context cache, never the legacy alerts folder."""
    try:
        payload = macro_context.load_macro_context()
    except Exception:  # noqa: BLE001 - advisory card only
        return None
    if not isinstance(payload, dict):
        return None
    # macro_context.build_macro_context always stamps this marker.  A legacy
    # macro_scraper snapshot has no marker and is deliberately rejected here.
    if not isinstance(payload.get("macro_context"), dict):
        return None
    return payload


def _macro_num(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _macro_day_text(value: Any) -> str:
    text = str(value or "").strip()[:10]
    if not text:
        return ""
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return ""


def _macro_brain_latest_day(payload: Dict[str, Any]) -> str:
    days: List[str] = []
    items = payload.get("items")
    if isinstance(items, dict):
        for item in items.values():
            if isinstance(item, dict):
                day = _macro_day_text(item.get("data_date"))
                if day:
                    days.append(day)
    for key in ("futures_basis", "commodity_matrix", "commodity_aluminum", "domestic_macro", "global_macro"):
        block = payload.get(key)
        if not isinstance(block, dict):
            continue
        day = _macro_day_text(block.get("as_of"))
        if day:
            days.append(day)
        for item in block.get("items") or []:
            if isinstance(item, dict):
                day = _macro_day_text(item.get("as_of") or item.get("date"))
                if day:
                    days.append(day)
    return max(days) if days else ""


def _macro_brain_has_data(payload: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(payload, dict):
        return False
    try:
        if int(payload.get("ok_count") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    items = payload.get("items")
    if isinstance(items, dict) and any(
        isinstance(item, dict) and item.get("ok") for item in items.values()
    ):
        return True
    for key in ("futures_basis", "commodity_matrix", "commodity_aluminum", "domestic_macro", "global_macro"):
        block = payload.get(key)
        if isinstance(block, dict) and block.get("available"):
            return True
    return False


def _macro_external_risk_text(payload: Dict[str, Any]) -> str:
    """Render the external-market line from actual a50/nq100/spx/vix moves.

    The old UI emitted a hard-coded "外围市场剧烈波动" sentence even when every
    external index moved less than 1%.  This helper is the single formatter used
    by both the macro card and the radar warning.
    """
    items = payload.get("items")
    items = items if isinstance(items, dict) else {}
    keys = ("a50", "nq100", "spx", "vix")
    parts: List[str] = []
    changes: List[float] = []
    for key in keys:
        item = items.get(key)
        if not isinstance(item, dict) or not item.get("ok"):
            continue
        change = _macro_num(item.get("chg_pct"))
        if change is None:
            continue
        label = str(item.get("label") or key)
        parts.append("%s %s" % (label, _macro_pct_text(change)))
        changes.append(change)
    if not parts:
        return "外盘涨跌数据暂缺"
    if len(parts) == len(keys) and all(abs(value) < 0.01 for value in changes):
        return "外围市场整体平稳，波动较小（%s）" % "、".join(parts)
    return "外围市场：%s" % "、".join(parts)


def _macro_brain_stamp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text[:19].replace("T", " ")


def _macro_brain_view(payload: Dict[str, Any], latest_trade_date: str = "") -> Dict[str, Any]:
    """Derive card display fields from the single macro_context document.

    No legacy alerts JSON, no synthetic values and no network access.  Risk is a
    transparent local rule: index-futures discount / institutional net-short
    increase / NASDAQ-S&P futures drop / VIX spike.  Aluminium cost pressure is
    displayed but deliberately does not affect the local risk rating.
    """
    futures = payload.get("futures_basis")
    futures = futures if isinstance(futures, dict) else {}
    aluminum = payload.get("commodity_aluminum")
    aluminum = aluminum if isinstance(aluminum, dict) else {}
    matrix = payload.get("commodity_matrix")
    matrix = matrix if isinstance(matrix, dict) else {}

    score = 0
    events: List[Dict[str, Any]] = []
    futures_parts: List[str] = []
    futures_items = [item for item in (futures.get("items") or []) if isinstance(item, dict)]
    for item in futures_items:
        variety = str(item.get("variety") or item.get("symbol") or "IF")
        state = str(item.get("basis_state") or "未知")
        rate = _macro_num(item.get("basis_rate"))
        rate_pct = _macro_num(item.get("basis_rate_pct"))
        if rate is None and rate_pct is not None:
            rate = rate_pct / 100.0
        edge = str(item.get("edge") or "边际未知")
        change = _macro_num(item.get("abs_change_pct_points"))
        shown_points = basis_view.points(item.get("basis_points"))
        shown_rate = basis_view.rate(rate)
        detail = "%s %s 基差 %s 点（%s，%s），%s" % (
            variety,
            str(item.get("contract") or ""),
            "%.2f" % shown_points if shown_points is not None else "—",
            _macro_pct_text(shown_rate),
            basis_view.state(state),
            edge,
        )
        if change is not None:
            detail += "，5日变化 %+.2fpct" % -change
        futures_parts.append(detail)
        is_discount = "贴水" in state or (_macro_num(item.get("basis_points")) or 0.0) > 0
        if is_discount:
            # macro_context reports discount as a positive basis (spot - futures),
            # e.g. +0.75% = 贴水 0.75%.  Use magnitude, never the displayed sign.
            magnitude = abs(rate_pct) if rate_pct is not None else (abs(rate) * 100.0 if rate is not None else None)
            if magnitude is not None and magnitude >= 0.8:
                score += 2
                events.append({
                    "severity": "高",
                    "title": "期指贴水超阈值",
                    "detail": detail,
                })
            elif magnitude is not None and magnitude >= 0.5:
                score += 1
                events.append({
                    "severity": "中",
                    "title": "期指贴水",
                    "detail": detail,
                })
    for institution in (futures.get("institutions") or [])[:3]:
        if not isinstance(institution, dict):
            continue
        variety = institution.get("variety") or "IF"
        net_position = institution.get("net_position")
        net_change = _macro_num(institution.get("net_change"))
        futures_parts.append(
            "%s 前20席位净持仓 %s 手%s"
            % (
                variety,
                net_position if net_position is not None else "—",
                "（变化 %+.0f 手）" % net_change if net_change is not None else "",
            )
        )
        if net_change is not None:
            if net_change <= -3000:
                score += 2
                events.append({
                    "severity": "高",
                    "title": "前20席位净空单激增",
                    "detail": "%s 净持仓变化 %+.0f 手" % (variety, net_change),
                })
            elif net_change <= -1500:
                score += 1
                events.append({
                    "severity": "中",
                    "title": "前20席位净空单增加",
                    "detail": "%s 净持仓变化 %+.0f 手" % (variety, net_change),
                })
    futures_text = "；".join(futures_parts) if futures_parts else "期货数据暂缺"

    ext_parts: List[str] = []
    external_items = payload.get("items")
    external_items = external_items if isinstance(external_items, dict) else {}
    for key in ("a50", "nq100", "spx", "vix", "oil", "gold", "cnh", "dxy"):
        item = external_items.get(key)
        if not isinstance(item, dict) or not item.get("ok"):
            continue
        chg = _macro_num(item.get("chg_pct"))
        if chg is None:
            continue
        label = str(item.get("label") or key)
        ext_parts.append("%s %s" % (label, _macro_pct_text(chg)))
        if key in ("nq100", "spx"):
            if chg <= -0.03:
                score += 2
                events.append({
                    "severity": "高",
                    "title": "外盘大幅下跌",
                    "detail": "%s %s" % (label, _macro_pct_text(chg)),
                })
            elif chg <= -0.015:
                score += 1
                events.append({
                    "severity": "中",
                    "title": "外盘明显下跌",
                    "detail": "%s %s" % (label, _macro_pct_text(chg)),
                })
        elif key == "vix":
            if chg >= 0.20:
                score += 2
                events.append({
                    "severity": "高",
                    "title": "VIX 恐慌指数飙升",
                    "detail": "%s %s" % (label, _macro_pct_text(chg)),
                })
            elif chg >= 0.10:
                score += 1
                events.append({
                    "severity": "中",
                    "title": "VIX 恐慌指数上升",
                    "detail": "%s %s" % (label, _macro_pct_text(chg)),
                })
        if len(ext_parts) >= 5:
            break
    ext_line = " · ".join(ext_parts) if ext_parts else "外盘涨跌缺失"

    if aluminum.get("available"):
        close = _macro_num(aluminum.get("close"))
        change_5d = _macro_num(aluminum.get("change_5d"))
        inventory = _macro_num(aluminum.get("inventory"))
        inventory_change = _macro_num(aluminum.get("inventory_change"))
        inv_text = "库存 %s 吨" % ("%.0f" % inventory) if inventory is not None else "库存缺失"
        if inventory_change is not None:
            inv_text += "（%s %.0f 吨）" % (
                aluminum.get("inventory_trend") or "变化",
                abs(inventory_change),
            )
        cost_text = "沪铝 AL0 %s 元/吨（近5日 %s），%s，%s；%s" % (
            "%.0f" % close if close is not None else "—",
            _macro_pct_text(change_5d),
            inv_text,
            aluminum.get("trend") or "趋势未知",
            aluminum.get("cost_signal") or "成本端影响未知",
        )
    else:
        cost_text = "沪铝数据暂缺"

    risk = "高" if score >= 2 else ("中" if score >= 1 else "低")
    declared_risk = str(payload.get("risk_level") or "").strip()
    if declared_risk in ("高", "中", "低"):
        risk = declared_risk
    elif declared_risk:
        for token in ("高", "中", "低"):
            if declared_risk.startswith(token):
                risk = token
                break
    events.sort(key=lambda item: 0 if item.get("severity") == "高" else 1)
    if futures_items:
        discount_count = sum(
            1 for item in futures_items
            if "贴水" in str(item.get("basis_state") or "")
            or (_macro_num(item.get("basis_points")) or 0.0) > 0
        )
        summary_futures = ("期指贴水 %d 项" % discount_count) if discount_count else "期指升水/平水"
    else:
        summary_futures = "期货数据暂缺"
    summary_cost = str(aluminum.get("cost_signal") or "沪铝数据暂缺") if aluminum.get("available") else "沪铝数据暂缺"
    summary = "；".join(
        [summary_futures, "外盘 " + "、".join(ext_parts[:4]) if ext_parts else "外盘涨跌缺失", summary_cost]
    ) + "。风险等级：%s。" % risk

    macro_day = _macro_brain_latest_day(payload)
    latest = _macro_day_text(latest_trade_date) or _macro_day_text(payload.get("trade_date"))
    stale_days: Optional[int] = None
    if macro_day and latest:
        delta = (date.fromisoformat(latest) - date.fromisoformat(macro_day)).days
        if delta > 2:
            stale_days = delta
    report_time = _macro_brain_stamp(payload.get("generated_at") or payload.get("cache_generated_at"))

    warnings: List[str] = []
    carried_note = str(payload.get("carried_forward_note") or "").strip()
    if carried_note:
        warnings.append(carried_note)
    for field, label in (("cache_error", "页面缓存写入"), ("legacy_error", "legacy 快照写入")):
        text = str(payload.get(field) or "").strip()
        if text:
            warnings.append("%s失败：%s" % (label, text))
    tasks = payload.get("tasks")
    if isinstance(tasks, dict):
        for key, label in macro_context.TASKS:
            task = tasks.get(key)
            if isinstance(task, dict) and not task.get("ok") and not task.get("degraded"):
                warnings.append("%s抓取失败：%s" % (label, task.get("error") or "数据源未返回可用数据"))

    return {
        "macro_day": macro_day or "缺失",
        "report_time": report_time or "缺失",
        "latest_trade_date": latest or "缺失",
        "stale_days": stale_days,
        "risk": risk,
        "events": events,
        "summary": summary,
        "external_text": _macro_external_risk_text(payload),
        "external_line": ext_line,
        "futures_text": futures_text,
        "cost_text": cost_text,
        "warnings": warnings,
        "source": _MACRO_BRAIN_SOURCE,
    }


def _macro_risk_view() -> Optional[Dict[str, Any]]:
    """Return the one macro-context risk view shared by all risk widgets.

    Both the page-level global-risk panel and the radar warning used to read
    different sources (legacy alerts / futures monitor).  Keeping this helper as
    the only entry point guarantees the green/red boxes cannot contradict.
    """
    try:
        payload = _macro_brain_load()
        if not isinstance(payload, dict) or not _macro_brain_has_data(payload):
            return None
        return _macro_brain_view(payload)
    except Exception:  # noqa: BLE001 - advisory panel must never block
        return None


def _macro_risk_warning_text(view: Dict[str, Any]) -> str:
    """Build the radar red-box sentence from macro_context facts only."""
    external = str(view.get("external_text") or "外盘涨跌数据暂缺").strip()
    drivers: List[str] = []
    for event in view.get("events") or []:
        if not isinstance(event, dict):
            continue
        if str(event.get("severity") or "") != "高":
            continue
        title = str(event.get("title") or "").strip()
        if title:
            drivers.append(title)
    trigger = "、".join(drivers[:4]) or "本地规则综合评分达到高风险"
    return (
        "⚠️ 宏观风险预警：风险等级「高」。%s。触发项：%s。"
        "请注意系统性风险，建议轻仓或观望。" % (external, trigger)
    )


def _macro_brain_refresh() -> None:
    """Run the five-way concurrent fetch; failures never clear the last good cache."""
    try:
        with st.spinner("正在并发抓取 4 路宏观数据（外盘/期货/大宗/宏观）..."):
            payload = macro_context.build_macro_context(
                write_legacy=True,
                timeout_seconds=60.0,
                per_task_timeout_seconds=35.0,
            )
    except Exception as exc:  # noqa: BLE001 - keep old card and show the reason
        st.session_state["macro_brain_flash"] = {
            "level": "error",
            "text": "更新失败：%s: %s。已保留上次成功数据。" % (type(exc).__name__, exc),
        }
        return
    if not isinstance(payload, dict):
        st.session_state["macro_brain_flash"] = {
            "level": "error",
            "text": "更新失败：并发抓取没有返回有效快照。已保留上次成功数据。",
        }
        return
    tasks = payload.get("tasks")
    tasks = tasks if isinstance(tasks, dict) else {}
    ok = sum(1 for task in tasks.values() if isinstance(task, dict) and task.get("ok"))
    total = len(macro_context.TASKS)
    if ok <= 0:
        st.session_state["macro_brain_flash"] = {
            "level": "error",
            "text": "更新失败：4 路抓取均未成功。已保留上次成功数据。",
        }
        return
    st.session_state["macro_brain_force_payload"] = payload
    if _macro_brain_has_data(payload):
        st.session_state["macro_brain_last_good"] = payload
    st.session_state["macro_brain_flash"] = {
        "level": "success" if ok == total else "warning",
        "text": "宏观外脑更新完成：成功 %d/%d 路，报告生成时间 %s。"
        % (ok, total, _macro_brain_stamp(payload.get("generated_at") or "当前时间")),
    }


def _request_macro_brain_refresh() -> None:
    """Mark a refresh request; the next run rebuilds before rendering the card."""
    st.session_state["macro_brain_refresh_pending"] = True


def _macro_brain_panel(latest_trade_date: str = "") -> None:
    """Render the macro-context card with an explicit refresh entry.

    The card is intentionally sourced from data/cache/macro_context.json only.
    It never reads 宏观信息/数据/alerts/*.json and never blocks the page.
    """
    if st.session_state.pop("macro_brain_refresh_pending", False):
        # Build before drawing the card so st.spinner is cleared in the same run;
        # calling st.rerun() from inside the button handler used to leave a stale
        # "正在并发抓取..." placeholder below the card.
        _macro_brain_refresh()
    force_payload = st.session_state.pop("macro_brain_force_payload", None)
    payload = force_payload if isinstance(force_payload, dict) else _macro_brain_load()
    last_good = st.session_state.get("macro_brain_last_good")
    if _macro_brain_has_data(payload):
        st.session_state["macro_brain_last_good"] = payload
    elif isinstance(last_good, dict):
        payload = last_good

    view = _macro_brain_view(payload, latest_trade_date) if isinstance(payload, dict) else None
    risk = str(view.get("risk") or "低") if view else "低"
    if risk == "高":
        border, background, foreground = "#dc2626", "#fef2f2", "#7f1d1d"
    elif risk == "中":
        border, background, foreground = "#d97706", "#fffbeb", "#78350f"
    else:
        border, background, foreground = "#16a34a", "#f0fdf4", "#14532d"

    st.markdown(
        """<style>
        .st-key-macro_brain_card,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.macro-brain-anchor) {
            border: 2px solid %s !important;
            background: %s !important;
            border-radius: 10px !important;
        }
        .st-key-macro_brain_card [data-testid="stVerticalBlockBorderWrapper"] {
            border: none !important;
        }
        </style>"""
        % (border, background),
        unsafe_allow_html=True,
    )

    flash = st.session_state.pop("macro_brain_flash", None)
    with st.container(border=True, key="macro_brain_card"):
        st.markdown('<span class="macro-brain-anchor"></span>', unsafe_allow_html=True)
        head_left, head_right, head_button = st.columns([4.4, 3.0, 1.1], vertical_alignment="center")
        with head_left:
            st.markdown(
                '<div style="font-size:18px;font-weight:700;color:%s;">🌍 宏观外脑</div>'
                % foreground,
                unsafe_allow_html=True,
            )
            if view:
                st.markdown(
                    '<div style="font-size:13px;color:%s;opacity:.92;">风险等级：<b>%s</b>（本地规则推导）</div>'
                    % (foreground, html_lib.escape(risk)),
                    unsafe_allow_html=True,
                )
        with head_right:
            if view:
                stale_html = ""
                if view.get("stale_days") is not None:
                    stale_html = (
                        ' <span style="display:inline-block;margin-left:6px;padding:1px 7px;'
                        'border-radius:9px;background:#fef3c7;color:#92400e;font-size:12px;'
                        'font-weight:700;">⚠️ 宏观数据滞后 %d 天</span>'
                        % int(view["stale_days"])
                    )
                st.markdown(
                    '<div style="font-size:12px;color:%s;opacity:.9;line-height:1.6;">'
                    "宏观数据日 %s · 报告生成 %s%s</div>"
                    % (
                        foreground,
                        html_lib.escape(str(view["macro_day"])),
                        html_lib.escape(str(view["report_time"])),
                        stale_html,
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("尚未读取到 macro_context.json")
        with head_button:
            st.button(
                "🔄 刷新",
                key="macro_brain_refresh",
                on_click=_request_macro_brain_refresh,
                help="并发抓取外盘/期货/大宗/宏观，并原子覆写 data/cache/macro_context.json；失败保留旧数据。",
            )

        if flash:
            level = str(flash.get("level") or "success")
            text = str(flash.get("text") or "")
            if level == "error":
                st.error(text)
            elif level == "warning":
                st.warning(text)
            else:
                st.success(text)

        if not view:
            st.info(
                "🌍 宏观外脑 · 今日宏观数据暂缺。"
                "当前没有 data/cache/macro_context.json；点击右上角“🔄 刷新”开始抓取。"
                "仅影响本卡片，不阻断回测/雷达。"
            )
        else:
            event_html = []
            for item in list(view.get("events") or [])[:3]:
                severity = str(item.get("severity") or "低")
                badge = "#dc2626" if severity == "高" else ("#d97706" if severity == "中" else "#475569")
                event_html.append(
                    '<div style="margin:5px 0;line-height:1.5;">'
                    '<span style="display:inline-block;padding:0 6px;border-radius:4px;'
                    'background:%s;color:#fff;font-size:12px;">%s</span> '
                    '<b>%s</b> <span style="opacity:.85;">%s</span></div>'
                    % (
                        badge,
                        html_lib.escape(severity),
                        html_lib.escape(str(item.get("title") or "宏观事件")),
                        html_lib.escape(str(item.get("detail") or "")),
                    )
                )
            if not event_html:
                event_html.append(
                    '<div style="margin:5px 0;opacity:.8;">暂无触发的重大宏观事件（按外盘/基差/成本端本地规则推导）。</div>'
                )
            body = (
                '<div style="margin:8px 0;font-size:15px;line-height:1.65;color:%s;">%s</div>'
                '<div style="font-size:13px;color:%s;opacity:.92;margin-bottom:4px;">%s</div>'
                '<div style="margin:6px 0;font-size:13px;line-height:1.7;color:%s;">'
                "<b>股指基差：</b>%s</div>"
                '<div style="margin:6px 0;font-size:13px;line-height:1.7;color:%s;">'
                "<b>核心成本端（沪铝）：</b>%s</div>"
                '<div style="font-size:13px;line-height:1.7;color:%s;">%s</div>'
                '<div style="margin-top:8px;font-size:12px;color:%s;opacity:.8;">数据源：%s</div>'
                % (
                    foreground,
                    html_lib.escape(str(view.get("summary") or "")),
                    foreground,
                    html_lib.escape(str(view.get("external_line") or "外盘涨跌缺失")),
                    foreground,
                    html_lib.escape(str(view.get("futures_text") or "期货数据暂缺")),
                    foreground,
                    html_lib.escape(str(view.get("cost_text") or "沪铝数据暂缺")),
                    foreground,
                    "".join(event_html),
                    foreground,
                    html_lib.escape(str(view.get("source") or _MACRO_BRAIN_SOURCE)),
                )
            )
            st.markdown(body, unsafe_allow_html=True)
            warnings = list(view.get("warnings") or [])
            if warnings:
                with st.expander("宏观抓取提示（%d）" % len(warnings)):
                    for warning in warnings:
                        st.caption(str(warning))

        st.caption("🌍 地缘政治研判已交由 AI 大模型动态分析（见 Prompt）。")

def _macro_extras_panel(show_update_button: bool = True) -> None:
    """V6.2 C: domestic macro brief (read-only).

    Geopolitical analysis moved to the AI prompt in V6.12.1; this panel only
    renders the local domestic macro snapshot and never fabricates data.
    """
    try:
        snapshot = macro_scraper.load_snapshot()
    except Exception:  # noqa: BLE001 - advisory only
        snapshot = None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    domestic = snapshot.get("domestic_macro") or {}
    domestic = domestic if isinstance(domestic, dict) else {}

    flash = st.session_state.pop("macro_extras_flash", None)
    if flash:
        level = str(flash.get("level") or "success")
        text = str(flash.get("text") or "")
        if level == "error":
            st.error(text)
        elif level == "warning":
            st.warning(text)
        else:
            st.success(text)
    if show_update_button and st.button(
        "更新国内宏观（较慢，约 5–8 分钟）",
        key="macro_extras_update_btn",
        help="用 AkShare 抓取 CPI/PPI/M2/社融/LPR 与美国核心 CPI/非农/联邦基金利率。"
        "失败项只显示“暂缺”，不阻断主流程。",
    ):
        with st.spinner("正在抓取国内/全球宏观数据（较慢，失败会自动降级）..."):
            try:
                base = macro_scraper.load_snapshot() or {}
                updated = macro_scraper.attach_macro_extras(base)
                written = macro_scraper.write_snapshot(updated)
                domestic_new = updated.get("domestic_macro") or {}
                global_new = updated.get("global_macro") or {}
                ok_domestic = sum(
                    1 for x in (domestic_new.get("items") or [])
                    if isinstance(x, dict) and x.get("ok")
                )
                ok_global = sum(
                    1 for x in (global_new.get("items") or [])
                    if isinstance(x, dict) and x.get("ok")
                )
                if written:
                    level = "success" if (ok_domestic or ok_global) else "warning"
                    text = "宏观扩展更新完成：国内 %d 项、全球 %d 项。快照已落盘。" % (
                        ok_domestic,
                        ok_global,
                    )
                else:
                    level = "error"
                    text = "宏观扩展抓取完成但快照写入失败；本轮结果仅临时展示。"
            except Exception as exc:  # noqa: BLE001 - advisory panel must not crash
                level = "error"
                text = "宏观扩展更新失败：%s: %s" % (type(exc).__name__, exc)
        st.session_state["macro_extras_flash"] = {"level": level, "text": text}
        st.rerun()

    c1 = st.container()
    with c1:
        st.markdown("#### 国内宏观数据简报")
        items = [
            x for x in (domestic.get("items") or [])
            if isinstance(x, dict)
        ]
        rows = []
        for item in items:
            value = item.get("value")
            unit = str(item.get("unit") or "")
            if value is None or not item.get("ok", True):
                value_text = "暂缺"
            else:
                try:
                    value_text = ("%.2f" % float(value)).rstrip("0").rstrip(".")
                except (TypeError, ValueError):
                    value_text = str(value)
                if unit:
                    value_text += unit
            status = "上期（本月未发布）" if item.get("stale") else "最新"
            if not item.get("ok", True):
                status = "暂缺"
            rows.append({
                "指标": item.get("label") or item.get("key") or "-",
                "最新": value_text,
                "数据期": item.get("period") or "—",
                "状态": status,
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            stale = [x for x in items if x.get("stale")]
            if stale:
                st.caption(
                    "官方尚未发布最新一期，展示上期：%s。"
                    % "、".join(str(x.get("label") or x.get("key")) for x in stale)
                )
        else:
            st.info("国内宏观数据暂缺：等待一键更新宏观外盘或 AkShare 接口恢复。")
    st.caption(
        "国内宏观数据来自本地 宏观信息/auto_macro_snapshot.json；"
        "缺失只显示“暂缺”，不推断、不阻断主流程。"
    )


def _commodity_downstream_names(code: str, mapping: dict) -> list:
    names = []
    table = mapping.get("cost_sensitive") if isinstance(mapping, dict) else {}
    if isinstance(table, dict):
        for industry, values in table.items():
            raw = values if isinstance(values, (list, tuple)) else [values]
            if code in [str(x).upper() for x in raw]:
                names.append(str(industry))
    return names


def _commodity_matrix_panel() -> None:
    """V6.4.1: commodity board with source/degradation disclosure (read-only)."""
    matrix: Dict[str, Any] = {}
    items: List[Dict[str, Any]] = []
    try:
        context = macro_context.load_macro_context()
        if isinstance(context, dict) and isinstance(context.get("commodity_matrix"), dict):
            matrix = dict(context["commodity_matrix"])
            items = [x for x in (matrix.get("items") or []) if isinstance(x, dict)]
    except Exception:  # noqa: BLE001 - advisory only
        matrix, items = {}, []
    # Older page caches can contain an empty commodities section after a timeout.
    # Fall back to the last successful legacy snapshot instead of dropping the board.
    if not items:
        try:
            snapshot = macro_scraper.load_snapshot()
        except Exception:  # noqa: BLE001 - advisory only
            snapshot = None
        snapshot = snapshot if isinstance(snapshot, dict) else {}
        matrix = snapshot.get("commodity_matrix") or {}
        matrix = matrix if isinstance(matrix, dict) else {}
        items = [x for x in (matrix.get("items") or []) if isinstance(x, dict)]
    st.markdown("#### 大宗商品全景表")
    if not items:
        st.info("大宗商品数据暂缺：请到“宏观”页点击“🔄 刷新宏观数据”。")
        return
    source_label = str(matrix.get("source_label") or "AkShare 主力连续 / 期货库存")
    fallback = " → ".join(str(x) for x in (matrix.get("fallback_chain") or []) if x)
    caption = "数据日 %s · 来源：%s" % (matrix.get("as_of") or "缺失", source_label)
    if fallback:
        caption += " · 链路：%s" % fallback
    if matrix.get("degraded"):
        stamp = str(matrix.get("cache_generated_at") or "")[:16].replace("T", " ")
        if stamp:
            caption += " · ♻️ 沿用本地缓存（时间戳：%s）" % stamp
        else:
            caption += " · ♻️ 已降级"
    st.caption(caption + " · 只读展示，不参与回测/风控/撮合。")
    mapping = macro_scraper.load_commodity_sensitivity()
    warnings = []
    for start in range(0, len(items), 5):
        cols = st.columns(5)
        for col, item in zip(cols, items[start:start + 5]):
            name = str(item.get("name") or item.get("symbol") or "-")
            code = str(item.get("symbol") or "")
            close = item.get("close")
            change = item.get("change_5d")
            if not item.get("available") or close is None:
                with col:
                    st.markdown(
                        '<div style="border:1px solid #334155;border-radius:8px;padding:10px;'
                        'min-height:92px;opacity:.65;"><div style="font-size:13px;">%s %s</div>'
                        '<div style="font-size:20px;margin-top:6px;">暂缺</div></div>'
                        % (html_lib.escape(name), html_lib.escape(code)),
                        unsafe_allow_html=True,
                    )
                continue
            try:
                pct = float(change) if change is not None else 0.0
            except (TypeError, ValueError):
                pct = 0.0
            color = "#dc2626" if pct > 0 else ("#16a34a" if pct < 0 else "#475569")
            arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "—")
            with col:
                st.markdown(
                    '<div style="border:1px solid #334155;border-radius:8px;padding:10px;'
                    'min-height:92px;"><div style="font-size:13px;opacity:.9;">%s %s</div>'
                    '<div style="font-size:21px;font-weight:700;margin-top:4px;">%s</div>'
                    '<div style="font-size:14px;color:%s;font-weight:700;">%s %s</div></div>'
                    % (
                        html_lib.escape(name), html_lib.escape(code),
                        html_lib.escape("%.2f" % float(close)),
                        color, arrow, html_lib.escape(_macro_pct_text(change)),
                    ),
                    unsafe_allow_html=True,
                )
            if pct > 0.05:
                downstream = _commodity_downstream_names(code, mapping)
                if downstream:
                    warnings.append(
                        "%s近5日大涨 %s，关注%s成本压力。"
                        % (name, _macro_pct_text(change), "/".join(downstream))
                    )
    if warnings:
        st.warning("⚠️ 成本传导预警：" + " ".join(warnings))
    else:
        st.caption("当前无单品近 5 日涨幅超过 5%，未触发下游成本压制预警。")
    if matrix.get("reason") and not matrix.get("available"):
        st.caption("商品数据暂缺：%s" % matrix.get("reason"))


def _macro_auto_refresh_panel(show_update_button: bool = True) -> None:
    """V6-C: one-click fetch of overseas macro data into the local snapshot."""
    flash = st.session_state.pop("macro_auto_flash", None)
    try:
        snapshot = macro_scraper.load_snapshot()
    except Exception:  # noqa: BLE001 - the card must never block the page
        snapshot = None
    c1, c2 = st.columns([1, 3])
    clicked = c1.button(
        "🌍 一键更新宏观外盘",
        key="macro_auto_update_btn",
        help="用免费公开接口抓取 A50/纳指/标普/VIX/黄金/原油/离岸人民币/美元指数，"
        "并叠加 10 类大宗商品价格/库存与期货基差；"
        "期货基差与席位见独立的“股指期货”页；失败只在本卡片提示。",
    ) if show_update_button else False
    if flash:
        level = str(flash.get("level") or "success")
        text = str(flash.get("text") or "")
        if level == "error":
            st.error(text)
        elif level == "warning":
            st.warning(text)
        else:
            st.success(text)
    if snapshot:
        fetched = str(snapshot.get("fetched_at") or "-")
        c2.caption(
            "最近一次自动抓取：%s · 成功 %s / %s 项 · 快照：%s"
            % (
                fetched,
                int(snapshot.get("ok_count") or 0),
                int(snapshot.get("ok_count") or 0) + int(snapshot.get("fail_count") or 0),
                str(snapshot.get("snapshot_path") or macro_scraper.DEFAULT_SNAPSHOT_PATH),
            )
        )
    else:
        c2.caption("尚未抓取自动外盘数据；点击左侧按钮即可生成快照。")
    if clicked:
        with st.spinner("正在抓取外盘 + 商品矩阵 + 期货基差（失败会自动降级）..."):
            try:
                result = macro_scraper.update_snapshot(include_derivatives=True)
            except Exception as exc:  # noqa: BLE001 - surface, never crash the page
                result = {"ok_count": 0, "fail_count": 0, "errors": [
                    {"stage": "ui", "detail": "%s: %s" % (type(exc).__name__, exc)}
                ]}
        ok_count = int(result.get("ok_count") or 0)
        fail_count = int(result.get("fail_count") or 0)
        if ok_count and not fail_count:
            level = "success"
            text = "宏观外盘 + 商品矩阵/期货更新完成：成功 %d 项，快照已落盘。" % ok_count
        elif ok_count:
            level = "warning"
            text = "宏观外盘部分成功：成功 %d 项，失败 %d 项；失败项保留为空，不阻断本地主流程。" % (
                ok_count, fail_count,
            )
        else:
            level = "error"
            text = "宏观外盘抓取失败（成功 0 项，失败 %d 项）；本地主流程不受影响。" % fail_count
        st.session_state["macro_auto_flash"] = {"level": level, "text": text}
        st.rerun()
    if snapshot:
        items = snapshot.get("items") if isinstance(snapshot.get("items"), dict) else {}
        rows = []
        for key, item in items.items():
            if not isinstance(item, dict):
                continue
            rows.append({
                "指标": item.get("label") or key,
                "最新": item.get("last"),
                "涨跌幅": (
                    "%+.2f%%" % (float(item.get("chg_pct")) * 100.0)
                    if item.get("chg_pct") is not None else "—"
                ),
                "数据日": item.get("data_date") or "—",
                "数据源": item.get("source") or "—",
                "状态": "成功" if item.get("ok") else "失败",
            })
        with st.expander("自动宏观快照明细（只读）"):
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            _, _, _, commodity_block = _macro_derivative_summary()
            st.markdown("**沪铝价格 / 库存（成本端）**")
            if commodity_block.get("available"):
                st.dataframe(pd.DataFrame([{
                    "数据日": commodity_block.get("as_of"),
                    "AL0 收盘": commodity_block.get("close"),
                    "近5日": commodity_block.get("change_5d"),
                    "ATR14": commodity_block.get("atr14"),
                    "趋势": commodity_block.get("trend"),
                    "库存": commodity_block.get("inventory"),
                    "库存变化": commodity_block.get("inventory_change"),
                    "库存方向": commodity_block.get("inventory_trend"),
                    "成本信号": commodity_block.get("cost_signal"),
                }]), hide_index=True, use_container_width=True)
            else:
                st.caption("沪铝数据暂缺：%s" % (commodity_block.get("reason") or "本地无快照"))
            matrix = snapshot.get("commodity_matrix") or {}
            matrix_items = [
                x for x in (matrix.get("items") or []) if isinstance(x, dict)
            ] if isinstance(matrix, dict) else []
            st.markdown("**大宗商品全景（10 品种）**")
            if matrix_items:
                commodity_rows = []
                for item in matrix_items:
                    commodity_rows.append({
                        "品种": item.get("name") or item.get("symbol"),
                        "代码": item.get("symbol"),
                        "收盘": item.get("close") if item.get("available") else "暂缺",
                        "近5日": (
                            _macro_pct_text(item.get("change_5d"))
                            if item.get("available") else "暂缺"
                        ),
                        "趋势": item.get("trend") or "暂缺",
                        "库存": item.get("inventory") if item.get("inventory_ok") else "暂缺",
                        "库存方向": item.get("inventory_trend") or "暂缺",
                        "成本信号": item.get("cost_signal") or "暂缺",
                    })
                st.dataframe(
                    pd.DataFrame(commodity_rows), hide_index=True, use_container_width=True
                )
            else:
                st.caption("大宗商品矩阵暂缺：%s" % (matrix.get("reason") or "本地无快照"))
            errors = snapshot.get("errors") or []
            if errors:
                st.caption("抓取错误 %d 条" % len(errors))
                for err in errors[:10]:
                    if isinstance(err, dict):
                        st.caption("· %s" % (err.get("detail") or err.get("stage") or "未知错误"))
            st.caption("本快照仅用于宏观背景展示与 AI 上下文；不参与回测/风控，不产生订单。")


def _macro_radar_warning() -> None:
    """Show the red warning only when macro_context itself is high risk.

    Legacy macro_fetcher.get_macro_summary and alerts files are deliberately not
    read here: they can be older than the current trade date and used to produce
    a red box that contradicted the green card above it.
    """
    view = _macro_risk_view()
    if not view or str(view.get("risk") or "") != "高":
        return
    st.error(_macro_risk_warning_text(view))
    summary = str(view.get("summary") or "").strip()
    if summary:
        st.caption("宏观依据：%s（来源：data/cache/macro_context.json）" % summary)


def _macro_status_panel(payload: Optional[Dict[str, Any]], latest_trade_date: str) -> None:
    """V6.4 B: per-task success/failure panel, never a silent spinner."""
    info = page_cache.cache_summary(payload, latest_trade_date)
    if payload:
        st.caption(
            "宏观快照生成于 %s ｜ 交易日 %s ｜ 缓存文件 data/cache/macro_context.json"
            % (info.get("generated_at") or "—", info.get("trade_date") or "—")
        )
        if info.get("stale"):
            st.warning("⚠️ 宏观缓存交易日早于最新交易日，数据可能滞后，请点击“刷新宏观数据”。")
        note = str((payload or {}).get("carried_forward_note") or "").strip()
        if note:
            st.warning("♻️ " + note)
        cache_error = str((payload or {}).get("cache_error") or "").strip()
        if cache_error:
            st.warning("⚠️ 宏观页缓存写入失败，本页结果仅内存可见：%s" % cache_error)
        legacy_error = str((payload or {}).get("legacy_error") or "").strip()
        if legacy_error:
            st.warning("⚠️ 宏观 legacy 快照写入失败：%s" % legacy_error)
    lines = macro_context.task_lines(payload)
    if not lines:
        st.info("尚未生成并发宏观快照；点击“🔄 刷新宏观数据”开始抓取。")
        return
    tasks = (payload or {}).get("tasks") or {}
    rows = []
    for key, label in macro_context.TASKS:
        task = tasks.get(key) if isinstance(tasks, dict) else None
        if not isinstance(task, dict):
            continue
        source = str(task.get("source_label") or "")
        stamp = str(task.get("cache_generated_at") or "")[:16].replace("T", " ")
        if task.get("ok"):
            state = "✅ 成功"
            detail = "源：%s" % (source or "—")
        elif task.get("degraded") or source:
            state = "⚠️ 降级"
            detail = "源：%s%s" % (
                source or "本地缓存",
                ("，抓取于 %s" % stamp) if stamp else "",
            )
            if task.get("error"):
                detail += "，%s" % task.get("error")
        else:
            state = "❌ 失败"
            detail = str(task.get("error") or "数据源未返回可用数据")
        rows.append({
            "任务": label,
            "状态": state,
            "耗时(s)": task.get("elapsed_seconds"),
            "说明": detail,
        })
    st.markdown("**抓取状态**")
    st.markdown(" | ".join(lines))
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _macro_futures_summary_panel() -> None:
    """Compact IF/IH/IM basis view inside the macro page."""
    try:
        payload = futures_monitor.read_monitor() or {}
    except Exception:  # noqa: BLE001 - advisory only
        payload = {}
    items = [x for x in (payload.get("items") or []) if isinstance(x, dict)]
    st.markdown("#### 期货基差摘要")
    if not items:
        st.info("期货基差暂缺：点击“刷新宏观数据”或到“股指期货”页单独刷新。")
        return
    st.caption(
        "数据日 %s ｜ 前20席位净持仓来自官方期货接口；完整席位明细见“股指期货”页。"
        % (payload.get("as_of") or "缺失")
    )
    rows = []
    for item in items:
        # futures_monitor uses variety/status/basis_points/basis_rate/top20_*;
        # accept the legacy product/state/basis/basis_pct keys as a fallback so
        # this table never renders a wall of None after a schema change.
        basis = item.get("basis_points")
        if basis is None:
            basis = item.get("basis")
        rate_pct = item.get("basis_rate_pct")
        if rate_pct is not None:
            rate_pct = basis_view.rate_pct(rate_pct, percent=True)
        else:
            rate = _macro_num(item.get("basis_rate"))
            rate_pct = basis_view.rate_pct(rate) if rate is not None else None
        rows.append({
            "品种": item.get("variety") or item.get("product") or item.get("symbol"),
            "合约": item.get("contract"),
            "状态": basis_view.state(
                item.get("status") or item.get("state") or item.get("basis_state")
            ),
            basis_view.HEADER_POINTS: basis_view.points(basis),
            "基差率%（期货−现货）": round(rate_pct, 2) if rate_pct is not None else None,
            "前20净持仓": item.get("top20_net_position")
            if item.get("top20_net_position") is not None else item.get("net_position"),
            "净持仓变化": item.get("top20_net_position_change")
            if item.get("top20_net_position_change") is not None else item.get("net_position_change"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _hsgt_panel() -> None:
    """V6.10.4: Shanghai/Shenzhen-Hong Kong Stock Connect, cache-first."""
    st.subheader("沪深港通 · 北向 / 南向资金")
    st.caption(
        "优先读取本地 data/cache/hsgt_snapshot.json，不自动联网；点击刷新才抓取。"
        "成交额来自东方财富公开报表，分时来自 AkShare；所有失败均降级为“暂缺”，不阻断本页。"
    )
    snap = hsgt.load_snapshot()
    c1, c2 = st.columns([1, 4])
    refresh = c1.button("🔄 刷新沪深港通", key="hsgt_refresh_btn")
    c2.caption(
        "北向日频净买入与个股明细自 2024-08-16 起停止披露；本面板用成交额与全市场资金流向代理，"
        "不把代理数据伪称为北向个股数据。"
    )
    if refresh:
        with st.spinner("正在抓取沪深港通成交额、分时与资金代理（最长约 75 秒）..."):
            try:
                snap = hsgt.refresh_snapshot()
                st.session_state["hsgt_flash"] = "沪深港通快照已刷新：%s" % (
                    snap.get("trade_date") or "暂缺"
                )
            except Exception as exc:  # noqa: BLE001 - panel must never break the page
                st.session_state["hsgt_flash"] = "沪深港通刷新失败：%s: %s" % (
                    type(exc).__name__, exc,
                )
        st.rerun()
    flash = st.session_state.pop("hsgt_flash", None)
    if flash:
        (st.success if "失败" not in str(flash) else st.error)(str(flash))

    if not snap.get("trade_date"):
        st.info("沪深港通数据暂缺：本地没有快照，且页面不会自动联网。请点击上方刷新按钮。")
        for warning in (snap.get("warnings") or [])[:3]:
            st.warning(str(warning))
        return

    north = snap.get("north") or {}
    south = snap.get("south") or {}
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "北向今日成交额",
        ("%.2f 亿元" % float(north.get("deal_amt_yi")))
        if north.get("deal_amt_yi") is not None else "暂缺",
    )
    m2.metric(
        "南向今日成交额",
        ("%.2f 亿元" % float(south.get("deal_amt_yi")))
        if south.get("deal_amt_yi") is not None else "暂缺",
    )
    m3.metric("数据交易日", str(snap.get("trade_date")))
    if not snap.get("north_net_available"):
        st.warning(hsgt.STOPPED_NOTE)

    history = [x for x in (snap.get("history") or []) if isinstance(x, dict)]
    if history:
        fig = go.Figure()
        for key, label, color in (
            ("north_deal_yi", "北向成交额（亿元）", "#2563eb"),
            ("south_deal_yi", "南向成交额（亿元）", "#f59e0b"),
        ):
            pts = [x for x in history if x.get(key) is not None]
            if pts:
                fig.add_trace(go.Scatter(
                    x=[x.get("date") for x in pts],
                    y=[x.get(key) for x in pts],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=1.8),
                ))
        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=30, b=10),
            title="近 %d 个交易日成交额" % len(history),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True, key="hsgt_history_chart")
    else:
        st.info("沪深港通历史成交额暂缺。")

    minute = snap.get("minute") or {}
    south_series = list(minute.get("south") or [])
    if south_series:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=[str(x.get("time") or "") for x in south_series],
            y=[x.get("value") for x in south_series],
            mode="lines",
            name="南向资金分时",
            line=dict(color="#0ea5e9", width=1.8),
        ))
        fig2.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=30, b=10),
            title="南向资金分时（单位：%s）" % (minute.get("unit") or "万元"),
            hovermode="x unified",
        )
        st.plotly_chart(fig2, use_container_width=True, key="hsgt_minute_chart")
        if minute.get("note"):
            st.caption(str(minute.get("note")))
    else:
        st.info("南向分时暂缺；北向分时已停更（全为 0），不作为趋势证据。")

    top3 = [x for x in (snap.get("top3") or []) if isinstance(x, dict)]
    top3_source = str(snap.get("top3_source") or (top3[0].get("source") if top3 else "") or "")
    if top3_source == "ths_fund_flow":
        top3_title = "全市场资金净流入 Top3（同花顺公开资金流向代理，不是北向个股榜）"
        top3_column = "资金净流入（亿元）"
    else:
        top3_title = "主力大单净流入 Top3（东方财富代理，不是北向个股榜）"
        top3_column = "主力净流入（亿元）"
    st.markdown("**%s**" % top3_title)
    if top3:
        st.dataframe(
            pd.DataFrame([
                {
                    "代码": x.get("symbol"),
                    "名称": x.get("name"),
                    "现价": x.get("price"),
                    "涨跌幅%": x.get("change_pct"),
                    top3_column: x.get("net_inflow_yi"),
                }
                for x in top3[:3]
            ]),
            hide_index=True,
            width="stretch",
        )
        st.caption(hsgt.PROXY_NOTE)
    else:
        st.info("资金流向 Top3 暂缺（北向个股明细无可用公开接口，不伪造）。")
    st.caption(
        "数据口径：成交额 = 东方财富 RPT_MUTUAL_DEAL_HISTORY 的 DEAL_AMT / 100（亿元）；"
        "分时 = AkShare stock_hsgt_fund_min_em；Top3 = %s。"
        "本面板只读展示，不参与回测/风控/撮合，不产生订单。"
        % ("同花顺公开个股资金流向即时榜" if top3_source == "ths_fund_flow"
           else "东方财富主力大单净流入排行")
    )


def page_macro() -> None:
    """V6.4 B: independent macro page backed by one atomic JSON context."""
    st.header("宏观 · 外盘 / 期货 / 大宗")
    st.caption(
        "高低频分离：本页只做宏观背景展示，不参与回测/风控/撮合，不产生订单。"
        "打开页面优先读 data/cache/macro_context.json；刷新时 4 个子任务并发执行。"
    )
    latest = _latest_trade_date_or_today()
    payload = macro_context.load_macro_context()
    flash = st.session_state.pop("macro_page_flash", None)
    if flash:
        level = str(flash.get("level") or "success")
        text = str(flash.get("text") or "")
        if level == "error":
            st.error(text)
        elif level == "warning":
            st.warning(text)
        else:
            st.success(text)

    _debounced_warning(
        "macro_akshare_source",
        "⚠️ 宏观/新闻数据源：AkShare（免费源，时效可能受限）。官方同花顺接口不覆盖该类数据，系统按既定策略保留 AkShare。",
    )
    st.caption("宏观/新闻数据源：AkShare（免费源，时效可能受限）")
    _macro_brain_panel(str(latest))

    c1, c2 = st.columns([1, 3])
    clicked = c1.button("🔄 刷新宏观数据", key="macro_refresh_all", type="primary")
    c2.caption(
        "并发执行：外盘 | 期货基差 | 大宗商品 | 宏观。"
        "全部任务结束后一次性原子覆写 macro_context.json，失败项只标注、不阻断其他任务。"
        "点击“刷新宏观数据”可手动重跑；页面打开时优先读取本地缓存。"
    )
    if clicked:
        with st.spinner("正在并发抓取 4 路宏观数据（外盘/期货/大宗/宏观）..."):
            try:
                payload = macro_context.build_macro_context(
                    write_legacy=True, timeout_seconds=60.0, per_task_timeout_seconds=35.0
                )
                lines = macro_context.task_lines(payload)
                ok = sum(1 for t in (payload.get("tasks") or {}).values() if isinstance(t, dict) and t.get("ok"))
                total = len(macro_context.TASKS)
                st.session_state["macro_page_flash"] = {
                    "level": "success" if ok == total else ("warning" if ok else "error"),
                    "text": "宏观刷新完成：成功 %d/%d。%s" % (ok, total, " | ".join(lines)),
                }
            except Exception as exc:  # noqa: BLE001 - page must never crash
                st.session_state["macro_page_flash"] = {
                    "level": "error",
                    "text": "宏观刷新失败：%s: %s" % (type(exc).__name__, exc),
                }
        st.rerun()

    st.divider()
    _macro_status_panel(payload, str(latest))
    st.divider()
    _macro_auto_refresh_panel(show_update_button=False)
    st.divider()
    _hsgt_panel()
    st.divider()
    _commodity_matrix_panel()
    st.divider()
    _macro_futures_summary_panel()
    st.divider()
    _macro_extras_panel(show_update_button=False)
    st.divider()
    try:
        macro_view = _macro_brain_view(payload, str(latest))
    except Exception:  # noqa: BLE001 - AI panel must not break the macro page
        macro_view = {}
    macro_section_payload = dict(payload or {})
    macro_section_payload["view"] = macro_view
    section_ai_panel.render(
        section_ai.SECTION_MACRO,
        macro_section_payload,
        prefix="macro_ai",
        title="宏观环境 · AI 证据报告",
    )
    st.caption("本页不产生订单、不接券商/QMT；live 开关持续关闭，所有执行仍为 dry-run。")


def _page_market_body() -> None:
    """V6.4 C: A-share breadth only, with DuckDB fallback and fast JSON cache."""
    # Header and the page-level section switch are rendered by page_market().
    _sector_snapshot_monitor_alert()
    st.caption(
        "只保留 A 股情绪：温度计、涨跌家数、涨停池、连板梯队。顶部“宏观外脑”卡片只读展示宏观背景，"
        "完整宏观面板见“宏观”页。打开页面优先读 data/cache/market_dashboard.json；在线接口超时自动降级本地 DuckDB。"
    )
    latest = _latest_trade_date_or_today()
    _macro_brain_panel(str(latest))
    cached = market_dashboard.load_market_dashboard()
    info = page_cache.cache_summary(cached, str(latest))
    c1, c2 = st.columns([1, 4])
    refresh = c1.button("刷新全市场快照", key="market_refresh", type="primary")
    c2.caption("在线接口失败会自动降级本地 DuckDB，并明确标注“基于本地数据（时间戳）”；不合成数据。")
    payload = cached
    if refresh or not payload:
        with st.spinner("正在拉取全 A 股快照；超时将自动降级本地 DuckDB..."):
            try:
                payload = market_dashboard.build_market_dashboard(force_online=True)
            except Exception as exc:  # noqa: BLE001
                st.error("大盘数据加载失败：%s" % exc)
                st.info("在线接口与本地 DuckDB 均不可用；请检查网络或先更新 market.duckdb。")
                return
        info = page_cache.cache_summary(payload, str(latest))
    if not payload:
        st.error("大盘数据不可用：本地没有缓存，在线接口与 DuckDB 也未能返回结果。")
        return
    st.caption(
        "缓存生成于 %s ｜ 数据日 %s ｜ 来源 %s"
        % (
            info.get("generated_at") or payload.get("fetched_at") or "—",
            info.get("trade_date") or payload.get("trade_date") or "—",
            "本地 DuckDB" if payload.get("fallback") else "在线快照",
        )
    )
    if info.get("stale"):
        st.warning("⚠️ 缓存交易日早于最新交易日，数据可能滞后，请点击“刷新全市场快照”。")
    if payload.get("cache_error"):
        st.warning("⚠️ 大盘缓存写入失败，本页结果仅内存可见：%s" % payload.get("cache_error"))
    if payload.get("fallback"):
        st.info(
            "基于本地数据（%s）：%s"
            % (payload.get("trade_date") or "—", payload.get("fallback_note") or "在线接口不可用。")
        )

    temp = payload.get("temperature") or {}
    left, right = st.columns([1, 2])
    with left:
        _temperature_card(temp)
        st.progress(min(1.0, max(0.0, float(temp.get("score") or 0.0) / 100.0)))
    with right:
        st.subheader("核心宽度")
        m1, m2 = st.columns(2)
        m1.metric("上涨 / 下跌", "%s / %s" % (format(payload.get("up"), ","), format(payload.get("down"), ",")))
        m2.metric("涨停 / 跌停", "%s / %s" % (payload.get("limit_up"), payload.get("limit_down")))
        m3, m4 = st.columns(2)
        m3.metric("涨幅中位数", _pct_text(payload.get("median_pct")))
        m4.metric("全 A 交易家数", format(payload.get("total"), ","))
        st.caption(
            "数据源：%s · 快照时间：%s"
            % (payload.get("source_label"), payload.get("as_of"))
        )

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("涨幅 > +3%", format(payload.get("gt3"), ","))
    b2.metric("跌幅 < -3%", format(payload.get("lt3"), ","))
    b3.metric("平盘", format(payload.get("flat"), ","))
    b4.metric("上涨占比", _pct_text(float(payload.get("up_ratio") or 0.0) * 100.0))

    st.info("结构判断：%s" % payload.get("structure"))
    st.subheader("全市场涨跌幅分布")
    dist = payload.get("distribution") or {}
    centers = list(dist.get("centers") or [])
    counts = list(dist.get("counts") or [])
    if centers and counts:
        colors = ["#dc2626" if center >= 0 else "#16a34a" for center in centers]
        fig = go.Figure(
            go.Bar(
                x=centers,
                y=counts,
                marker_color=colors,
                customdata=list(dist.get("labels") or []),
                hovertemplate="涨幅 %{customdata}<br>家数 %{y}<extra></extra>",
            )
        )
        median = float(payload.get("median_pct") or 0.0)
        fig.add_vline(
            x=median,
            line_dash="dash",
            line_color="#111827",
            annotation_text="中位数 %+.2f%%" % median,
            annotation_position="top",
        )
        fig.update_layout(
            height=360,
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
            bargap=0.06,
            xaxis_title="当日涨跌幅（1% 分桶，两端截断）",
            yaxis_title="家数",
        )
        fig.update_xaxes(
            range=[-10.6, 10.6],
            tickmode="array",
            tickvals=list(range(-10, 11, 2)),
            ticktext=["%+d%%" % v for v in range(-10, 11, 2)],
        )
        st.plotly_chart(fig, width="stretch")
    st.caption(
        "红柱为上涨、绿柱为下跌；直方图两端分别把 <=-10% 和 >=+10% 并入边界桶。"
        "本页只描述当日横截面，不是买卖信号。"
    )

    st.subheader("近 30 个交易日温度")
    try:
        history = market_history.load_history(limit=30)
    except Exception as exc:  # noqa: BLE001
        history = []
        st.warning("本地市场历史读取失败：%s" % exc)
    if history:
        xs = [row["trade_date"] for row in history]
        ys = [
            float((row.get("temperature") or {}).get("score") or 0.0)
            for row in history
        ]
        colors = [
            "#dc2626" if value > 70 else ("#16a34a" if value < 30 else "#f59e0b")
            for value in ys
        ]
        hfig = go.Figure(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line={"color": "#334155", "width": 2},
                marker={"size": 8, "color": colors},
                hovertemplate="%{x}<br>温度 %{y:.1f}<extra></extra>",
            )
        )
        hfig.add_hline(y=30, line_dash="dot", line_color="#16a34a")
        hfig.add_hline(y=70, line_dash="dot", line_color="#dc2626")
        hfig.update_layout(
            height=300,
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
            yaxis={"range": [0, 100], "title": "温度"},
            xaxis={
                "type": "category",
                "title": "交易日",
                "tickangle": -45,
                "nticks": 10,
            },
        )
        st.plotly_chart(hfig, width="stretch")
        st.caption(
            "本地已留存 %d 个交易日；绿点 <30 冰点、黄点 30-70 震荡、红点 >70 过热。"
            "每日更新成功后自动落盘，历史越积越长，当前不补造历史数据。"
            % len(history)
        )
    else:
        st.info(
            "本地还没有每日市场留存。运行一次“数据 → 一键更新所有自选股数据”"
            "（收盘后或盘中接口可用时）会自动写入 reports/market_history/。"
        )

    st.divider()
    try:
        official_day = data.get_latest_trade_date()
    except Exception:
        official_day = date.today()
    _official_market_panel(official_day)

    st.divider()
    market_section_payload = dict(payload)
    market_section_payload["series"] = history
    section_ai_panel.render(
        section_ai.SECTION_MARKET,
        market_section_payload,
        prefix="market_ai",
        title="大盘温度 · AI 证据报告",
    )

    with st.expander("数据口径与限制"):
        st.write("样本：全 A 快照中成交量 > 0 且现价 > 0 的股票；停牌/无成交剔除。")
        st.write("涨跌停：%s。" % payload.get("limit_method"))
        st.write(
            "站上 20 日均线比例：%s"
            % (
                "%.1f%%" % (float(payload["ma20_above_ratio"]) * 100.0)
                if payload.get("ma20_above_ratio") is not None
                else "未计算。" + str(payload.get("ma20_note") or "")
            )
        )
        st.write(
            "温度计权重：55% 涨跌家数、25% 涨停/跌停平衡、20% 涨幅中位数；"
            "分数被截断在 0-100，只用于快速看情绪，不是概率。"
        )
        st.write(
            "官方情绪面板有 120 秒内存缓存；刷新按钮会绕过缓存。该面板失败时只在本面板报错、"
            "不写盘、不合成；全市场宽度另按下方规则降级本地 DuckDB。"
        )
    st.caption("本页不产生订单、不接券商/QMT；live 开关持续关闭，所有执行仍为 dry-run。")

def page_market() -> None:
    """V8.2.0: live board, market temperature and sector rotation in one page."""
    st.header("大盘 · 市场温度与板块轮动")
    section = _section_switch("market_section", MARKET_SECTIONS, "市场温度")
    if section == "实时看盘":
        realtime_page_ui.render(embedded=True)
        return
    if section == "板块轮动":
        page_sectors()
        return
    _page_market_body()


def page_futures() -> None:
    """V6.2 B: independent index-futures basis / institution page.

    The page only reads the official THS futures API through
    futures_monitor; it never touches the PIT cache, the backtest engine or
    any order path.  Every failure degrades to an explicit 暂缺 label.
    """
    st.header("股指期货 · 基差与机构持仓")
    st.caption(
        "数据源：同花顺官方期货接口（基差历史 + 前20席位持仓）。"
        "本页只读展示，不参与回测/风控/撮合，不产生订单。"
    )
    flash = st.session_state.pop("futures_monitor_flash", None)
    if flash:
        st.success(flash)
    c1, c2 = st.columns([1, 3])
    refresh = c1.button("🔄 刷新期货监控", type="primary", key="futures_refresh_btn")
    if refresh:
        try:
            payload = futures_monitor.build_futures_monitor()
            path = futures_monitor.write_monitor(payload)
            st.session_state["futures_monitor_flash"] = (
                "期货监控已更新%s；数据日 %s。"
                % ("，快照已写入 %s" % path if path else "", payload.get("as_of") or "缺失")
                if payload.get("ok") else payload.get("reason") or "期货数据暂缺"
            )
        except Exception as exc:  # noqa: BLE001 - page must never block
            st.session_state["futures_monitor_flash"] = "期货数据暂缺：%s" % exc
        st.rerun()
    payload = futures_monitor.read_monitor() or {}
    if not payload:
        c2.info("本地还没有期货快照。点击左侧按钮，用官方接口拉取一次（失败只报暂缺，不阻断其他页面）。")
        return
    items = [x for x in (payload.get("items") or []) if isinstance(x, dict)]
    as_of = str(payload.get("as_of") or "缺失")
    generated = str(payload.get("generated_at") or "缺失")
    c2.caption("数据日 %s ｜ 抓取时间 %s ｜ 官方接口" % (as_of, generated))
    if not payload.get("ok") or not items:
        reason = payload.get("reason") or "期货数据暂缺：官方接口未返回有效数据"
        st.warning(reason)
        return

    sentiment = payload.get("sentiment") or {}
    level = str(sentiment.get("level") or "low")
    label = str(sentiment.get("label") or "情绪未知")
    if level == "high":
        st.error("期货情绪：%s（高）" % label)
    elif level == "medium":
        st.warning("期货情绪：%s（中）" % label)
    else:
        st.success("期货情绪：%s（低）" % label)
        _sent_reasons = [str(x) for x in (sentiment.get("reasons") or []) if x]
        st.caption("· %s" % (_sent_reasons[0] if _sent_reasons else "贴水与持仓未形成极端信号"))

    st.subheader("主力合约看板")
    cols = st.columns(max(1, len(items)))
    for col, item in zip(cols, items):
        with col:
            basis = basis_view.points(item.get("basis_points"))
            rate = basis_view.rate(item.get("basis_rate"))
            basis_text = "%.1f 点" % float(basis) if basis is not None else "缺失"
            rate_text = "%.2f%%" % (float(rate) * 100.0) if rate is not None else "缺失"
            st.metric(
                "%s · %s" % (item.get("variety") or "-", item.get("contract") or "-"),
                "%s / %s" % (basis_text, rate_text),
                help="基差点数 / 基差率，均为期货−现货；负值=期货贴水（现货高于期货）。",
            )
            net = item.get("top20_net_position")
            net_chg = item.get("top20_net_position_change")
            st.metric(
                "前20席位净持仓",
                "%s 手" % _fmt_int_signed(net) if net is not None else "缺失",
                delta=(
                    "%s 手" % _fmt_int_signed(net_chg)
                    if net_chg is not None else None
                ),
                help="前20席位多头合计减空头合计；变化为相对上一交易日。",
            )
            st.caption(
                "%s ｜ %s"
                % (basis_view.state(item.get("status")) or "状态未知",
                   item.get("edge_text") or "边际未知")
            )

    st.subheader("近 10 个交易日基差走势")
    fig = go.Figure()
    for item in items:
        series = [x for x in (item.get("series") or []) if isinstance(x, dict)]
        if not series:
            continue
        fig.add_trace(
            go.Scatter(
                x=[str(x.get("date")) for x in series],
                y=[basis_view.chart_rate_pct(x.get("basis_rate")) for x in series],
                mode="lines+markers",
                name="%s 基差率" % (item.get("variety") or "-"),
                hovertemplate="%{x}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    if fig.data:
        fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
        fig.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis_title="基差率（%）",
            xaxis_title="交易日",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("负值=期货贴水；曲线向下=贴水走阔（期货相对现货更弱），向上=贴水收敛。")
    else:
        st.info("基差历史暂缺：官方接口没有返回可用序列。")

    st.subheader("前20席位明细（各品种前3）")
    rows = []
    for item in items:
        for inst in (item.get("top_institutions") or [])[:3]:
            if not isinstance(inst, dict):
                continue
            rows.append(
                {
                    "品种": item.get("variety"),
                    "合约": item.get("contract"),
                    "席位": inst.get("company_name"),
                    "净持仓（手）": inst.get("net_position"),
                    "净持仓变化（手）": inst.get("net_position_change"),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("席位明细暂缺：官方接口未返回前20席位数据。")

    with st.expander("数据口径与限制"):
        st.write("基差点数 = 现货指数 - 期货价格；正数代表期货贴水。")
        st.write("基差率 = 基差点数 / 现货指数；边际为最近两日基差率绝对值变化，阈值 5bp。")
        st.write("席位净持仓 = 前20席位多头合计 - 空头合计；净空单减少通常意味着对冲压力缓解。")
        st.write("官方接口超时/限流时只显示“暂缺”，不会伪造、外推或阻断主流程。")
        st.write("本页不读取 PIT 缓存，也不参与回测、风控三闸或撮合。")
    st.caption("本页不产生订单、不接券商/QMT；live 开关保持关闭，所有执行仍为 dry-run。")


def _fmt_int_signed(value: Any) -> str:
    try:
        return format(int(value), ",d")
    except (TypeError, ValueError):
        return "-"

def _global_data_lag_banner() -> None:
    """Warn about watchlist daily-cache lag on views that use that cache."""
    try:
        report = data.data_lag_report()
    except Exception:
        return
    lagging = list(report.get("lagging") or [])
    if not lagging:
        return
    shown = lagging[:12]
    items = "、".join(
        "%s %s（%s）" % (x.get("symbol", ""), x.get("name", ""), x.get("last", ""))
        for x in shown
    )
    more = " 等 %d 只" % len(lagging) if len(lagging) > len(shown) else ""
    source = report.get("latest_source")
    source_note = "（最新交易日由 %s 提供）" % source if source else ""
    st.error(
        "⚠️ **数据滞后**（本地自选日线）：%d/%d 只没有更新到缓存最新交易日 %s%s。"
        "以下标的仍是旧数据，**不要用旧数据做买卖决策**：%s%s。"
        "可到“数据”页点“一键更新：自选股 + DuckDB + 十年缓存”，完成后再使用这些历史日线。"
        % (
            report.get("lagging_count", len(lagging)),
            report.get("total", 0),
            report.get("latest", "?"),
            source_note,
            items,
            more,
        )
    )



# ---------------------------------------------------------------------------
# review helpers (percent / horizon cells / mini K-line)
# ---------------------------------------------------------------------------
def _review_pct(value: Any, digits: int = 2) -> str:
    try:
        if value is None:
            return "—"
        return "%+.*f%%" % (digits, float(value) * 100.0)
    except (TypeError, ValueError):
        return "—"


def _review_horizon_cell(item: Dict[str, Any], horizon: int) -> str:
    row = (item.get("horizons") or {}).get(str(horizon)) or {}
    if row.get("status") in ("complete", "partial") and row.get("return") is not None:
        return _review_pct(row.get("return"))
    if row.get("status") == "pending":
        return "待 %d 日" % horizon
    return "—"


def _review_mini_kline(item: Dict[str, Any], batch: Dict[str, Any], as_of: str) -> None:
    symbol = str(item.get("symbol") or "")
    scan_day = str(batch.get("scan_date") or "")[:10]
    as_of_day = str(as_of or scan_day)[:10]
    if not symbol or not scan_day:
        st.info("该标的缺少代码或扫描日，无法绘制 K 线。")
        return
    if scan_day > as_of_day:
        st.info(
            "扫描日 %s 晚于复盘截至日 %s，尚未有已完成的 T+1 行情，暂不绘制迷你 K 线（不补未来数据）。"
            % (scan_day, as_of_day)
        )
        return
    start = (pd.Timestamp(scan_day) - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    end_day = min(as_of_day, (pd.Timestamp(scan_day) + pd.Timedelta(days=70)).strftime("%Y-%m-%d"))
    cache_key = "review_kline_%s_%s_%s" % (symbol, scan_day, end_day)
    rows = st.session_state.get(cache_key)
    if rows is None:
        try:
            rows = radar_review.load_ohlc(symbol, start, end_day)
        except Exception as exc:  # noqa: BLE001 - chart is optional
            st.warning("本地 DuckDB 读取失败：%s" % exc)
            return
        st.session_state[cache_key] = rows
    if not rows:
        st.info("本地 DuckDB 没有 %s 在 %s 前后的日线，无法绘制。" % (symbol, scan_day))
        return
    frame = pd.DataFrame(rows)
    fig = go.Figure(
        go.Candlestick(
            x=frame["date"],
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name=symbol,
            increasing_line_color="#ef5350",
            decreasing_line_color="#26a69a",
        )
    )
    fig.add_vline(x=scan_day, line_dash="dash", line_color="#f59e0b", annotation_text="扫描日")
    if item.get("entry_date"):
        fig.add_vline(x=str(item.get("entry_date")), line_dash="dot", line_color="#2563eb", annotation_text="T+1 入场")
    fig.update_layout(
        height=320,
        margin={"l": 10, "r": 10, "t": 28, "b": 10},
        xaxis={"rangeslider": {"visible": False}, "title": "交易日"},
        yaxis={"title": "价格（元）"},
        showlegend=False,
    )
    # V6.13.0: the old key was review_kline_chart_<symbol>_<scan>_<end>, so two
    # batches flagging the same symbol on the same scan date (self-selected +
    # full-market, or a rescan) shared one key and Streamlit aborted the whole
    # page with StreamlitDuplicateElementKey.  uuid4 per render is unconditionally
    # unique and a chart owns no widget state, so nothing is lost by regenerating.
    st.plotly_chart(
        fig,
        width="stretch",
        key="review_kline_chart_%s_%s" % (cache_key, uuid.uuid4().hex),
    )
    st.caption("K 线来自本地 DuckDB 未复权日线；仅用于复盘观察，不参与信号与回测。")


def page_review() -> None:
    st.subheader("历史雷达多维归因")
    st.caption(
        "读取 reports/radar_history.json 的历史扫描批次，结合本地 DuckDB 日线计算 T+1/3/5/10 收益、"
        "超额、MAE/MFE 与环境归因。纯本地、只读，不联网、不刷新行情、不下单。"
    )

    header = st.columns([3, 1])
    with header[1]:
        if st.button("🔄 重新计算复盘", key="review_rebuild"):
            st.session_state.pop("review_payload", None)
            st.session_state.pop("review_payload_key", None)
    with header[0]:
        st.caption("口径：T+1 开盘入场，T+N 收盘统计；超额基准为全市场等权收盘（DuckDB）；未完成周期标“待 N 日”，绝不补零。")

    history = radar_review.load_history()
    with st.expander("历史批次维护（导入 V6.5 之前的扫描）", expanded=False):
        st.caption(
            "同一范围同一交易日只保留最后一次扫描；缺失的温度或宏观风险保持“未知”，不跨日复用。"
            "日常扫描会在雷达页自动写入，无需手动导入。"
        )
        if st.button("导入/刷新现有雷达扫描文件", key="review_import_scans"):
            with st.spinner("扫描 reports/radar_scans 与 reports/market_scans…"):
                try:
                    imported = radar_review.import_existing_scans()
                except Exception as exc:  # noqa: BLE001
                    st.error("导入失败：%s" % exc)
                else:
                    st.success(
                        "导入完成：新增 %d 个批次，跳过 %d 个（已存在或缺少 scan_date）；当前共 %d 个批次。"
                        % (imported.get("imported", 0), imported.get("skipped", 0), imported.get("batches", 0))
                    )
                    st.session_state.pop("review_payload", None)
                    st.session_state.pop("review_payload_key", None)
                    st.rerun()
        st.caption("历史文件：%s" % radar_review.HISTORY_PATH)

    if not history.get("batches"):
        st.info("还没有历史扫描批次。请先到“雷达”页扫描，或在上方“历史批次维护”里导入现有扫描文件。")
        return

    cache_key = "%s|%s" % (history.get("updated_at"), len(history.get("batches") or []))
    review = None
    if st.session_state.get("review_payload_key") == cache_key:
        review = st.session_state.get("review_payload")
    if review is None:
        with st.spinner("本地 DuckDB 计算前向收益与环境归因…"):
            try:
                review = radar_review.build_review(history)
            except Exception as exc:  # noqa: BLE001 - page must explain, not crash
                st.error("复盘计算失败：%s" % exc)
                return
        st.session_state["review_payload"] = review
        st.session_state["review_payload_key"] = cache_key

    summary = review.get("summary") or {}
    best = summary.get("best_horizon") or {}
    st.caption(
        "复盘截至 %s ｜ 历史文件更新于 %s ｜ 批次 %d ｜ 原始信号 %d → 去重事件 %d（重复 %d）｜ 基准：%s"
        % (
            review.get("as_of") or "—",
            review.get("history_updated_at") or "—",
            summary.get("batches") or 0,
            int((summary.get("signals") or {}).get("raw") or summary.get("items_total") or 0),
            int((summary.get("signals") or {}).get("unique_events") or summary.get("items_total") or 0),
            int((summary.get("signals") or {}).get("duplicates_removed") or 0),
            review.get("benchmark") or "—",
        )
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("历史批次", "%d" % int(summary.get("batches") or 0))
    m2.metric("触发信号", "%d" % int(summary.get("items_total") or 0))
    m3.metric("综合超额胜率", _review_pct(summary.get("overall_win_rate_excess"), 1))
    m4.metric("平均超额", _review_pct(summary.get("avg_excess"), 2))
    m5.metric("最佳持有周期", best.get("label") or "—", help="按平均超额排序，样本至少 5 个；样本不足时仅作描述。")

    outcomes = summary.get("outcomes") or {}
    if outcomes:
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("T+3 已到期", "%d" % int(outcomes.get("mature") or 0))
        o2.metric("T+3 待到期", "%d" % int(outcomes.get("pending") or 0), help="行情还没走完 T+3，不补零、不提前下结论。")
        o3.metric("无法入场", "%d" % int(outcomes.get("no_entry") or 0), help="没有 T+1 开盘入场价，收益与超额都留空。")
        o4.metric("缺基准", "%d" % int(outcomes.get("no_benchmark") or 0), help="个股有收益但当日全市场等权基准缺失，无法算超额。")
        st.caption(
            "结论分量按 T+3 单列，一只标的不重复计数；已到期才参与胜率，待到期/无法入场/缺基准都不补零。"
            "原始信号含重复扫描，去重事件是同一标的同一扫描日只计一次；上表胜率仍按各批次去重后事件统计。"
        )

    st.info("🤖 一句话诊断（本地规则拼接，不调用模型 API）：" + str(review.get("diagnosis") or "—"))

    strategies = review.get("strategies") or []
    if strategies:
        st.subheader("策略维度")
        strategy_rows = []
        for row in strategies:
            strategy_rows.append(
                {
                    "策略": row.get("strategy_label") or row.get("strategy") or "未标注",
                    "批次": row.get("batches"),
                    "触发信号": row.get("triggered"),
                    "有入场价": row.get("items_with_entry"),
                    "T+3 样本": row.get("t3_samples"),
                    "T+3 超额胜率": _review_pct(row.get("t3_win_rate"), 1),
                    "T+3 平均超额": _review_pct(row.get("t3_excess"), 2),
                    "口径": "旧批次推断" if row.get("inferred") else "扫描时记录",
                }
            )
        st.dataframe(pd.DataFrame(strategy_rows), hide_index=True, width="stretch")
        st.caption(
            "策略维度按批次记录或旧参数推断分组；旧批次没有保存稳健性，显示“—”而不回填。\n"
            "T+3 样本少于 5 个时只作描述，不比较优劣。"
        )

    series = radar_review.review_series(review)
    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("温度 × T+3 超额")
        points = [row for row in series if row.get("temperature") is not None and row.get("t3_excess") is not None]
        if points:
            fig = go.Figure(
                go.Scatter(
                    x=[float(row["temperature"]) for row in points],
                    y=[float(row["t3_excess"]) * 100.0 for row in points],
                    mode="markers",
                    marker={
                        "size": [max(9, min(30, 8 + int(row.get("triggered") or 0))) for row in points],
                        "color": [float(row["t3_excess"]) * 100.0 for row in points],
                        "colorscale": "RdYlGn",
                        "cmid": 0,
                        "showscale": True,
                        "colorbar": {"title": "T+3<br>超额%"},
                        "line": {"width": 1, "color": "#334155"},
                    },
                    text=[
                        "%s<br>范围 %s<br>温度 %.1f（%s）<br>T+3 超额 %s<br>触发 %d 只"
                        % (
                            row.get("scan_date"),
                            row.get("scope"),
                            float(row["temperature"]),
                            row.get("temperature_bucket"),
                            _review_pct(row.get("t3_excess")),
                            int(row.get("triggered") or 0),
                        )
                        for row in points
                    ],
                    hoverinfo="text",
                )
            )
            fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig.add_vline(x=30, line_dash="dot", line_color="#38bdf8")
            fig.add_vline(x=70, line_dash="dot", line_color="#f97316")
            fig.update_layout(
                height=360,
                margin={"l": 10, "r": 10, "t": 20, "b": 10},
                xaxis={"title": "扫描日市场温度（0-100）", "range": [0, 100]},
                yaxis={"title": "批次平均 T+3 超额（%）"},
            )
            st.plotly_chart(fig, width="stretch", key="review_scatter")
            st.caption("点大小=批次触发数量；灰线 0% 为跑平基准，蓝/橙虚线为 30/70 温度分界。")
        else:
            st.info("暂无可画点：批次温度或 T+3 前向行情尚未齐备（未完成不会补零）。")

    with c2:
        st.subheader("持有周期胜率衰减")
        horizon_rows = [review["overall"]["horizons"][str(n)] for n in radar_review.HORIZONS]
        usable = [row for row in horizon_rows if row.get("samples")]
        if usable:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[row["label"] for row in usable],
                    y=[(row.get("win_rate_excess") or 0.0) * 100.0 for row in usable],
                    mode="lines+markers",
                    name="超额胜率",
                    line={"color": "#2563eb", "width": 3},
                    hovertemplate="%{x}<br>超额胜率 %{y:.1f}%<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[row["label"] for row in usable],
                    y=[(row.get("win_rate_abs") or 0.0) * 100.0 for row in usable],
                    mode="lines+markers",
                    name="绝对收益胜率",
                    line={"color": "#94a3b8", "dash": "dot"},
                    hovertemplate="%{x}<br>绝对胜率 %{y:.1f}%<extra></extra>",
                )
            )
            fig.update_layout(
                height=360,
                margin={"l": 10, "r": 10, "t": 20, "b": 10},
                yaxis={"title": "胜率（%）", "range": [0, 100]},
                xaxis={"title": "持有周期"},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            )
            st.plotly_chart(fig, width="stretch", key="review_win_line")
            st.caption(
                "样本数："
                + " ｜ ".join("%s %d" % (row["label"], int(row.get("samples") or 0)) for row in horizon_rows)
            )
        else:
            st.info("暂无完整周期样本。")

    st.divider()
    st.subheader("环境归因")
    e1, e2 = st.columns(2)
    for column, title, rows in (
        (e1, "按市场温度", (review.get("environment") or {}).get("temperature") or []),
        (e2, "按宏观风险", (review.get("environment") or {}).get("macro_risk") or []),
    ):
        with column:
            st.markdown("**%s**" % title)
            table = []
            for row in rows:
                t3 = (row.get("horizons") or {}).get("3") or {}
                table.append(
                    {
                        "分组": row.get("bucket"),
                        "批次": row.get("batches"),
                        "信号数": row.get("items_total"),
                        "T+3 样本": t3.get("samples"),
                        "T+3 超额胜率": _review_pct(t3.get("win_rate_excess"), 1),
                        "T+3 平均超额": _review_pct(t3.get("avg_excess"), 2),
                    }
                )
            if table:
                st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
            else:
                st.caption("暂无分组数据。")

    st.divider()
    st.subheader("批次卡片与个股明细")
    st.caption("展开批次后，点击表格中的任意一行可查看该标的的迷你 K 线（扫描日与 T+1 入场线已标注）。")
    batches = sorted(review.get("batches") or [], key=lambda row: str(row.get("scan_date") or ""), reverse=True)
    for batch in batches:
        env = batch.get("environment") or {}
        stats = (batch.get("stats") or {}).get("horizons") or {}
        t3 = stats.get("3") or {}
        temp = env.get("market_temperature")
        temp_text = "—" if temp is None else "%.1f" % float(temp)
        title = "%s ｜ %s ｜ %s ｜ 触发 %d ｜ 温度 %s（%s）｜ 宏观 %s ｜ T+3 超额胜率 %s" % (
            batch.get("scan_date"),
            "自选股" if batch.get("scope") == "watchlist" else "全市场",
            batch.get("strategy_label") or "未标注",
            int(batch.get("triggered") or 0),
            temp_text,
            env.get("temperature_bucket") or "未知",
            env.get("macro_risk_bucket") or "未知",
            _review_pct(t3.get("win_rate_excess"), 1),
        )
        with st.expander(title, expanded=False):
            a, b, c, d = st.columns(4)
            a.metric("信号数", "%d" % int(batch.get("stats", {}).get("items_total") or 0))
            b.metric("T+3 平均超额", _review_pct(t3.get("avg_excess")))
            c.metric("T+3 平均 MAE", _review_pct(t3.get("avg_mae")))
            d.metric("T+3 平均 MFE", _review_pct(t3.get("avg_mfe")))
            st.caption(
                "批次 %s ｜ 策略 %s%s ｜ 扫描 ID %s ｜ 温度来源 %s ｜ 宏观风险来源 %s"
                % (
                    batch.get("batch_id"),
                    batch.get("strategy_label") or "未标注",
                    "（旧批次推断）" if batch.get("strategy_inferred") else "",
                    batch.get("scan_id") or "—",
                    env.get("temperature_source") or "—",
                    env.get("macro_risk_source") or "—",
                )
            )
            # V6.13.0: duplicated (symbol, date) rows repeat a mini-K and used to
            # collide on the chart key; dedupe defensively in the UI layer too.
            items = radar_review.dedupe_items(batch.get("items") or [])
            table = []
            for item in items:
                h3 = (item.get("horizons") or {}).get("3") or {}
                table.append(
                    {
                        "代码": item.get("symbol"),
                        "名称": item.get("name"),
                        "策略": item.get("strategy_label") or batch.get("strategy_label") or "未标注",
                        "稳健性": radar_strategy.robustness_text(item.get("robustness")),
                        "入场日": item.get("entry_date") or "—",
                        "入场价": item.get("entry_price"),
                        "T+1": _review_horizon_cell(item, 1),
                        "T+3": _review_horizon_cell(item, 3),
                        "T+5": _review_horizon_cell(item, 5),
                        "T+10": _review_horizon_cell(item, 10),
                        "T+3 超额": _review_pct(h3.get("excess")),
                        "T+3 MAE": _review_pct(h3.get("mae")),
                        "T+3 MFE": _review_pct(h3.get("mfe")),
                        "信号": " / ".join(item.get("signals") or []),
                        "共振": item.get("resonance_label") or "单信号",
                    }
                )
            if not table:
                st.info("该批次没有触发标的。")
                continue
            frame = pd.DataFrame(table)
            event = None
            try:
                event = st.dataframe(
                    frame,
                    hide_index=True,
                    width="stretch",
                    on_select="rerun",
                    selection_mode="single-row",
                    key="review_table_%s" % batch.get("batch_id"),
                )
            except TypeError:
                st.dataframe(frame, hide_index=True, width="stretch")
            selected = []
            try:
                selected = list(getattr(getattr(event, "selection", None), "rows", []) or [])
            except Exception:
                selected = []
            if selected:
                index = int(selected[0])
                if 0 <= index < len(items):
                    pick = items[index]
                    st.markdown("**%s %s · 迷你 K 线**" % (pick.get("symbol"), pick.get("name") or ""))
                    _review_mini_kline(pick, batch, str(review.get("as_of") or ""))
            else:
                st.caption("点击上方表格的一行，即可在下方展开该标的的迷你 K 线。")

    st.divider()
    section_ai_panel.render(
        section_ai.SECTION_REVIEW,
        review,
        prefix="review_ai",
        title="雷达复盘 · AI 证据报告",
    )
    st.caption("本页只读本地历史扫描与 DuckDB 日线；不联网、不刷新行情、不产生订单，live 开关保持关闭。")


def _lab_num(value: Any, digits: int = 2) -> str:
    try:
        if value is None:
            return "-"
        return ("%." + str(int(digits)) + "f") % float(value)
    except Exception:  # noqa: BLE001
        return "-"


_LAB_VERDICT_COLORS = {
    "green": ("#dcfce7", "#166534"),
    "yellow": ("#fef9c3", "#854d0e"),
    "red": ("#fee2e2", "#991b1b"),
    "grey": ("#f1f5f9", "#334155"),
}


def _lab_pick(result: Any, key: str, default: Any = None) -> Any:
    """Read a metric from whichever layer the backtest payload exposes it."""
    if not isinstance(result, dict):
        return default
    for src in (result.get("metrics"), result.get("report"), result, result.get("manifest")):
        if isinstance(src, dict) and src.get(key) is not None:
            return src.get(key)
    return default


def _lab_pool_symbols(codes: Sequence[str]) -> List[str]:
    """Map 6-digit pool codes onto the local symbol keys used by data.snapshot."""
    by_code: Dict[str, str] = {}
    for sym in data.list_symbols() or []:
        key = str(sym).split(".")[0]
        if key and key not in by_code:
            by_code[key] = str(sym)
    out: List[str] = []
    for code in codes or []:
        sym = by_code.get(str(code))
        if sym and sym not in out:
            out.append(sym)
    return out


def _lab_regime_labels(series: Any, dates: Sequence[Any]) -> List[Optional[str]]:
    """Forward-fill the t-1 regime label onto the equity curve dates."""
    if series is None or getattr(series, "empty", True):
        return []
    idx = pd.to_datetime(series["date"], errors="coerce")
    values = pd.Series(list(series["regime"]), index=idx)
    values = values[~values.index.isna()]
    values = values[~values.index.duplicated(keep="last")].sort_index()
    wanted = pd.to_datetime(pd.Index(list(dates)), errors="coerce")
    positions = values.index.searchsorted(wanted, side="right") - 1
    out: List[Optional[str]] = []
    for pos in positions:
        if pos < 0:
            out.append(None)
        else:
            out.append(str(values.iloc[int(pos)]))
    return out


def _lab_pin_payload(
    symbol: Any,
    as_of: Any,
    *,
    caption: str,
    wfa: Any = None,
    regime: Any = None,
    sensitivity: Any = None,
    elapsed_s: Any = None,
) -> Dict[str, Any]:
    """V7.4.0: shape one finished lab run into the suite payload the Prompt reads."""
    leg: Dict[str, Any] = {
        "key": "lab",
        "label": str(caption or "策略"),
        "ok": True,
        "error": "",
        "wfa": wfa if isinstance(wfa, dict) else {},
        "regime": regime if isinstance(regime, dict) else {},
        "sensitivity": sensitivity if isinstance(sensitivity, dict) else {},
        "report_hash": (str((wfa or {}).get("report_hash") or "") if isinstance(wfa, dict) else ""),
    }
    if not (leg["regime"] and leg["sensitivity"]):
        # The deep-research panel only knows the blocks the user actually
        # opened.  If the same day's suite cache exists, take the per-regime
        # and cost blocks from it instead of writing "未计算" in the Prompt.
        try:
            cached = lab_suite.cached_payload(str(symbol or ""), str(as_of or "")[:10])
        except Exception:  # noqa: BLE001 - optional evidence must not block pinning
            cached = {}
        stem = leg["label"].split("(")[0].strip()
        pool = [item for item in (cached.get("strategies") or []) if isinstance(item, dict)]
        matches = [item for item in pool if stem and stem in str(item.get("label") or "")]
        for other in (matches or pool):
            if not leg["regime"]:
                leg["regime"] = other.get("regime") or {}
            if not leg["sensitivity"]:
                leg["sensitivity"] = other.get("sensitivity") or {}
            if leg["regime"] and leg["sensitivity"]:
                break
    has_evidence = bool(leg["wfa"] or leg["regime"] or leg["sensitivity"])
    return {
        "schema_version": lab_suite.SCHEMA_VERSION,
        "symbol": str(symbol or ""),
        "as_of": str(as_of or "")[:10],
        "status": "ok" if has_evidence else "insufficient",
        "strategies": [leg] if has_evidence else [],
        "elapsed_s": elapsed_s,
        "signature": "",
        "config": {},
    }


def _lab_pin_detail(record: Dict[str, Any]) -> str:
    """V7.4.0: receipt for one imported evidence pin (stock / strategies / window)."""
    data = record if isinstance(record, dict) else {}
    symbol = str(data.get("symbol") or "")
    as_of = str(data.get("as_of") or "")[:10]
    config = dict(data.get("config") or {})
    legs = [item for item in (data.get("strategies") or []) if isinstance(item, dict)]
    from workbench.core import ticker_meta

    name = ""
    try:
        name = str((ticker_meta.lookup(symbol) or {}).get("name") or "").strip()
    except Exception:  # noqa: BLE001 - the display name is cosmetic
        name = ""
    if not name:
        try:
            name = str((stock_names.resolve_names([symbol], allow_network=False) or {}).get(symbol) or "")
        except Exception:  # noqa: BLE001
            name = ""
    labels: List[str] = []
    for item in legs:
        text = str(item.get("label") or item.get("key") or "").strip()
        if text and text not in labels:
            labels.append(text)
    starts: List[str] = []
    ends: List[str] = []
    for item in legs:
        wfa = item.get("wfa") if isinstance(item.get("wfa"), dict) else {}
        for row in (wfa.get("windows") or []):
            if not isinstance(row, dict):
                continue
            if row.get("train_start"):
                starts.append(str(row.get("train_start"))[:10])
            if row.get("test_end"):
                ends.append(str(row.get("test_end"))[:10])
        holdout = wfa.get("holdout") if isinstance(wfa.get("holdout"), dict) else {}
        if holdout.get("end"):
            ends.append(str(holdout.get("end"))[:10])
    if starts and ends:
        window = "%s ~ %s" % (min(starts), max(ends))
    elif config.get("lookback_days"):
        years = max(1, int(round(float(config.get("lookback_days")) / 365.0)))
        window = "近 %d 年（截至 %s）" % (years, as_of)
    else:
        window = "截至 %s" % as_of
    hashes = [str(item) for item in (data.get("report_hashes") or []) if str(item)]
    head = ("%s %s" % (symbol or "未知标的", name)).strip()
    lines = [
        "✅ 已导入到 Prompt：**%s**" % head,
        "",
        "- 回测策略：%s" % ("；".join(labels) or "未记录策略标签"),
        "- 回测区间：%s（决策日 as_of %s）" % (window, as_of),
        "- 导入时间：%s；报告指纹 %d 个" % (str(data.get("imported_at") or "未知"), len(hashes)),
    ]
    return "\n".join(lines)


def _lab_pin_controls(payload: Dict[str, Any], *, where: str, key: str) -> None:
    """V7.4.0: freeze this panel into the Prompt; a manual import wins over auto."""
    symbol = str(payload.get("symbol") or "")
    as_of = str(payload.get("as_of") or "")
    try:
        status = (lab_suite.pin_status(symbol, as_of) if symbol
                  else {"state": "missing", "label": "⬜ 尚未导入本次结果"})
    except Exception:  # noqa: BLE001 - a broken pin must not block the page
        status = {"state": "missing", "label": "⬜ 尚未导入本次结果"}
    st.caption("Prompt 证据：" + str(status.get("label") or ""))
    if st.button("📥 导入本次结果到 Prompt", key=key):
        try:
            record = lab_suite.pin_result(payload, notes="从【%s】导入" % where)
        except Exception as exc:  # noqa: BLE001
            st.error("导入失败：%s" % str(exc)[:200])
        else:
            st.success(_lab_pin_detail(record))
            st.caption("AI 诊断会引用这份手动导入的结果；改参数后请重新导入。")


def _system_selfcheck_panel() -> None:
    """Read-only health snapshot: local data, evidence files and caches."""
    with st.expander("系统自检（本地数据 / 证据 / 缓存）", expanded=False):
        rows: List[Dict[str, str]] = []
        try:
            rows.append({"项目": "本地标的池", "状态": "%d 只" % len(data.list_symbols() or [])})
        except Exception as exc:  # noqa: BLE001 - a broken pool must not kill the page
            rows.append({"项目": "本地标的池", "状态": "读取失败：%s" % str(exc)[:80]})
        roots = {
            "手动导入证据": Path("reports/validation/prompt_import"),
            "鲁棒性套件缓存": Path("data/cache/lab_suite"),
            "回测结果目录": Path("reports/validation"),
            "DuckDB 数据文件": Path("data/market.duckdb"),
        }
        for label, path in roots.items():
            try:
                if path.is_dir():
                    count = len(list(path.glob("*.json")))
                    rows.append({"项目": label, "状态": "%d 个文件" % count})
                elif path.is_file():
                    rows.append({"项目": label, "状态": "%.1f MB" % (path.stat().st_size / 1048576.0)})
                else:
                    rows.append({"项目": label, "状态": "不存在（首次运行会创建）"})
            except Exception as exc:  # noqa: BLE001
                rows.append({"项目": label, "状态": "检查失败：%s" % str(exc)[:60]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("只读自检：不联网、不写账本、不运行回测；用于确认缓存与证据文件是否齐全。")


def _lab_verdict_bar() -> None:
    """Top-of-page red/yellow/green verdict, fed by the last lab runs."""
    from workbench.core import verdict as lab_verdict

    wfa = st.session_state.get("lab_wfa") or {}
    sens = st.session_state.get("lab_sensitivity") or {}
    multi = st.session_state.get("lab_multi_asset") or {}
    if not wfa:
        st.info(
            "⬜ 数据不足，未判决｜先在【WFA 穿越验证】里跑一次样本外验证；"
            "判决器只认样本外证据，不认样本内热力图。"
        )
        return
    result = lab_verdict.verdict_from_wfa(
        wfa,
        sensitivity_ok=(sens.get("ok") if sens else None),
        sensitivity_decay=(sens.get("decay") if sens else None),
        multi_asset_ok=(multi.get("ok") if multi else None),
        regime_profitable_count=st.session_state.get("lab_regime_profitable"),
    )
    st.session_state["lab_verdict"] = result
    bg, fg = _LAB_VERDICT_COLORS.get(str(result.get("level")), ("#f1f5f9", "#334155"))
    st.markdown(
        "<div style='padding:10px 14px;border-radius:8px;margin-bottom:10px;"
        "background:%s;color:%s;font-weight:700'>%s</div>"
        % (bg, fg, lab_verdict.format_line(result)),
        unsafe_allow_html=True,
    )
    missing = [str(x) for x in (result.get("missing") or []) if x]
    if missing:
        st.caption("缺失证据：" + "、".join(missing) + "（缺项不默认通过）")


def _render_research_archive(archive: Dict[str, Any]) -> None:
    if archive.get("archive_error"):
        st.warning("研究记录未封存：%s" % archive["archive_error"])
    elif archive.get("manifest_path"):
        st.caption("研究记录：%s ｜ 重放：%s" % (
            archive["manifest_path"], archive.get("replay_status") or "不可用",
        ))
        if archive.get("replay_reason"):
            st.caption(str(archive["replay_reason"]))


def _lab_regime_block() -> None:
    """Tab1: split the frozen strategy curve by market regime."""
    with st.expander("分环境测试（牛市 / 震荡市 / 熊市）", expanded=False):
        st.caption(
            "基准：研究起日前冻结的流动性前 300 只等权（历史名册不全）；MA200 + 20 日斜率 + 60 日年化波动率划分环境，"
            "标签按 t-1 生效（当日只用前一交易日已知信息）。"
        )
        ctx = st.session_state.get("lab_ctx") or {}
        spec = st.session_state.get("lab_spec") or {}
        if not ctx or not spec:
            st.info("先在【单标的深度研究】里选好标的与参数。")
            return
        if st.button("运行分环境测试", key="lab_regime_run"):
            with st.spinner("读取等权指数并划分环境…"):
                try:
                    from workbench.core import factor_engine, robustness

                    study = _lab_window(ctx["start"], ctx["end"], ctx["as_of"])
                    pool_cutoff = (date.fromisoformat(study["start"]) - timedelta(days=1)).isoformat()
                    syms = _lab_pool_symbols(factor_engine.liquidity_pool(300, as_of=pool_cutoff))
                    if not syms:
                        raise RuntimeError("本地 DuckDB 里没有可用的流动性样本")
                    frame = bar_reader.market_batch_bars(syms, study["start"], study["effective_end"])
                    universe: Dict[str, Any] = {}
                    for name, group in frame.groupby("thscode"):
                        universe[str(name)] = group.rename(
                            columns={"trade_date": "date"}
                        )[["date", "close"]].to_dict("records")
                    series = robustness.regime_series(robustness.index_frame(universe))
                    snap = bar_reader.pit_snapshot(ctx["symbol"], ctx["start"], ctx["end"], as_of=ctx["as_of"])
                    if not (snap.get("audit") or {}).get("pit_ok"):
                        raise RuntimeError("PIT 审计不通过，拒绝统计")
                    result = backtest.run_backtest(
                        snap["data_ref"], spec,
                        cost_bps=float(ctx["cost_bps"]),
                        t_plus_1=bool(ctx["t_plus_1"]),
                        limit_filter=bool(ctx["limit_filter"]),
                        initial_cash=float(ctx["initial_cash"]),
                        position_pct=float(ctx["position_pct"]),
                    )
                    equity = result.get("equity") or result.get("equity_curve") or []
                    labels = _lab_regime_labels(series, [p.get("date") for p in equity])
                    report = robustness.regime_breakdown(equity, labels)
                    st.session_state["lab_regime"] = report
                    st.session_state["lab_regime_profitable"] = report.get("profitable_regimes")
                except Exception as exc:  # noqa: BLE001 - the panel must not kill the page
                    st.warning("分环境测试失败：%s" % exc)
        report = st.session_state.get("lab_regime") or {}
        if not report or not report.get("regimes"):
            return
        rows: List[Dict[str, Any]] = []
        for name in ("牛市", "震荡市", "熊市"):
            cell = (report.get("regimes") or {}).get(name) or {}
            rows.append({
                "环境": name,
                "交易日": int(cell.get("bars") or 0),
                "状态": cell.get("status") or "-",
                "夏普": _lab_num(cell.get("sharpe")),
                "总收益": _fmt_pct(cell.get("total_return")),
                "最大回撤": _fmt_pct(cell.get("max_drawdown")),
                "胜率": _fmt_pct(cell.get("win_rate")),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "可用环境 %s 个，其中盈利 %s 个；单个环境不足 60 个交易日按“样本不足”处理，"
            "不足两个可用环境时必须整体降级为需观察。"
            % (report.get("usable_regimes"), report.get("profitable_regimes"))
        )


def _lab_sensitivity_block() -> None:
    """Tab1: rerun the frozen spec at 1.5x / 2.0x costs and judge decay."""
    with st.expander("敏感性测试（手续费与滑点 ×1.5 / ×2.0）", expanded=False):
        ctx = st.session_state.get("lab_ctx") or {}
        spec = st.session_state.get("lab_spec") or {}
        if not ctx or not spec:
            st.info("先在【单标的深度研究】里选好标的与参数。")
            return
        base_bps = float(ctx.get("cost_bps") or 10.0)
        st.caption(
            "基准单边成本 %.1f bps；×1.5 = %.1f bps、×2.0 = %.1f bps。"
            "崩塌判据：任一档收益转负，或 ×1.5 档收益缩水超过 50%%。"
            % (base_bps, base_bps * 1.5, base_bps * 2.0)
        )
        if st.button("运行敏感性测试", key="lab_sens_run"):
            with st.spinner("按三档成本重跑同一套参数…"):
                try:
                    from workbench.core import robustness

                    snap = bar_reader.pit_snapshot(ctx["symbol"], ctx["start"], ctx["end"], as_of=ctx["as_of"])
                    if not (snap.get("audit") or {}).get("pit_ok"):
                        raise RuntimeError("PIT 审计不通过，拒绝统计")
                    results: List[Dict[str, Any]] = []
                    for rung in robustness.cost_ladder(base_bps):
                        run = backtest.run_backtest(
                            snap["data_ref"], spec,
                            cost_bps=float(rung["cost_bps"]),
                            t_plus_1=bool(ctx["t_plus_1"]),
                            limit_filter=bool(ctx["limit_filter"]),
                            initial_cash=float(ctx["initial_cash"]),
                            position_pct=float(ctx["position_pct"]),
                        )
                        results.append({
                            "multiplier": float(rung["multiplier"]),
                            "cost_bps": float(rung["cost_bps"]),
                            "total_return": _lab_pick(run, "total_return", 0.0),
                            "sharpe": _lab_pick(run, "sharpe"),
                            "trades": _lab_pick(run, "trades"),
                        })
                    payload = robustness.sensitivity_check(results)
                    st.session_state["lab_sensitivity"] = payload
                except Exception as exc:  # noqa: BLE001
                    st.warning("敏感性测试失败：%s" % exc)
        payload = st.session_state.get("lab_sensitivity") or {}
        rows = payload.get("rows") or []
        if not rows:
            return
        display: List[Dict[str, Any]] = []
        for row in rows:
            display.append({
                "成本倍数": "×%s" % _lab_num(row.get("multiplier"), 1),
                "单边成本": "%s bps" % _lab_num(row.get("cost_bps"), 1),
                "总收益": _fmt_pct(row.get("total_return")),
                "成交笔数": row.get("trades"),
            })
        st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
        st.caption(
            "×1.5 收益缩水 %s；崩塌：%s%s；保本成本约 %s bps（线性外推）。"
            % (
                _fmt_pct(payload.get("decay")),
                "是" if payload.get("collapse") else "否",
                ("（×%s 档）" % _lab_num(payload.get("collapse_at"), 1))
                if payload.get("collapse_at") else "",
                _lab_num(payload.get("breakeven_bps"), 1),
            )
        )


def _lab_multi_asset_block() -> None:
    """Tab1: run the same frozen params across the pool, check breadth."""
    with st.expander("多资产校验（同一套参数，跨行业样本）", expanded=False):
        st.caption(
            "从流动性池抽样，同一套参数逐只跑；若收益靠单只票撑着（top1 贡献 > 60% 或 HHI > 0.5），"
            "或行业覆盖不足 3 个行业、每行业不足 2 只，则判定不具备普适性。"
        )
        ctx = st.session_state.get("lab_ctx") or {}
        spec = st.session_state.get("lab_spec") or {}
        if not ctx or not spec:
            st.info("先在【单标的深度研究】里选好标的与参数。")
            return
        sample_size = st.slider("抽样只数", 6, 24, 12, 2, key="lab_multi_sample")
        if st.button("运行多资产校验", key="lab_multi_run"):
            with st.spinner("同一套参数逐只回测…"):
                try:
                    from workbench.core import factor_engine, robustness, ticker_meta

                    pool = _lab_pool_symbols(
                        factor_engine.liquidity_pool(int(sample_size), as_of=ctx["end"])
                    )
                    if not pool:
                        raise RuntimeError("流动性池为空")
                    industries: Dict[str, str] = {}
                    try:
                        mapping = ticker_meta.labels_map(pool) or {}
                        for sym in pool:
                            meta = mapping.get(sym) or {}
                            industries[sym] = str(meta.get("industry") or "未分类")
                    except Exception:  # noqa: BLE001 - labels are advisory only
                        industries = {}

                    def _run_one(sym: str) -> Optional[Dict[str, Any]]:
                        snap = bar_reader.pit_snapshot(sym, ctx["start"], ctx["end"], as_of=ctx["as_of"])
                        if not (snap.get("audit") or {}).get("pit_ok"):
                            raise RuntimeError("PIT 审计不通过")
                        run = backtest.run_backtest(
                            snap["data_ref"], spec,
                            cost_bps=float(ctx["cost_bps"]),
                            t_plus_1=bool(ctx["t_plus_1"]),
                            limit_filter=bool(ctx["limit_filter"]),
                            initial_cash=float(ctx["initial_cash"]),
                            position_pct=float(ctx["position_pct"]),
                        )
                        equity = run.get("equity") or run.get("equity_curve") or []
                        return {
                            "metrics": {
                                "total_return": _lab_pick(run, "total_return", 0.0),
                                "sharpe": _lab_pick(run, "sharpe"),
                                "max_drawdown": _lab_pick(run, "max_drawdown"),
                                "trades": _lab_pick(run, "trades"),
                            },
                            "equity_curve": equity,
                        }

                    payload = robustness.run_multi_asset(
                        pool, _run_one, industries=industries
                    )
                    st.session_state["lab_multi_asset"] = payload
                except Exception as exc:  # noqa: BLE001
                    st.warning("多资产校验失败：%s" % exc)
        payload = st.session_state.get("lab_multi_asset") or {}
        rows = payload.get("rows") or []
        if not rows:
            return
        display: List[Dict[str, Any]] = []
        for row in rows:
            display.append({
                "标的": row.get("symbol"),
                "行业": row.get("industry"),
                "收益": _fmt_pct(row.get("oos_return")),
                "夏普": _lab_num(row.get("sharpe")),
                "成交": row.get("trades"),
            })
        st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
        conc = payload.get("concentration") or {}
        cover = payload.get("coverage") or {}
        st.caption(
            "行业覆盖 %s 个（%s）；top1 贡献 %s、HHI %s；结论：%s%s"
            % (
                cover.get("industry_count"),
                "通过" if cover.get("ok") else "不足",
                _fmt_pct(conc.get("top1")),
                _lab_num(conc.get("hhi"), 3),
                "通过" if payload.get("ok") else "未通过",
                ("（%s）" % payload.get("note")) if payload.get("note") else "",
            )
        )
        if payload.get("errors"):
            st.caption("失败 %d 只（已计入 errors，未用 0 填充）：%s" % (
                len(payload["errors"]),
                "、".join(str(e.get("symbol")) for e in payload["errors"][:6]),
            ))


def _lab_dates() -> Dict[str, str]:
    """Tab2 / Tab3 date defaults: reuse the deep-research context when present."""
    ctx = st.session_state.get("lab_ctx") or {}
    latest = str(ctx.get("end") or _default_date_range()[1])
    return {"start": str(ctx.get("start") or LONG_HISTORY_START),
            "end": latest, "as_of": str(ctx.get("as_of") or latest)}


def _lab_window(start: str, end: str, as_of: str) -> Dict[str, str]:
    """Resolve the same cutoff for universe selection and price bars."""
    try:
        first, last, decision = (date.fromisoformat(str(v).strip()) for v in (start, end, as_of))
    except ValueError as exc:
        raise ValueError("请用 YYYY-MM-DD 填写开始日期、结束日期和决策日。") from exc
    effective_end = min(last, decision)
    if first > effective_end:
        raise ValueError("开始日期晚于有效结束日；请修改结束日期或决策日。")
    return {"start": str(first), "end": str(last), "as_of": str(decision),
            "effective_end": str(effective_end)}


def _lab_snapshot_caption(snapshot: Dict[str, Any]) -> str:
    audit = snapshot.get("audit") or {}
    return "本次使用不复权快照：%s → %s · %d 根日线 · 校验 %s" % (
        audit.get("first_bar") or "—", audit.get("last_bar") or "—",
        int(audit.get("rows_returned") or audit.get("rows") or 0), audit.get("frame_sha1_10") or "—",
    )


def _lab_spec_from_config(strategy: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Turn Tab2 / Tab3 widgets into the exact backtest spec."""
    if strategy == param_scan.STRATEGY_MOMENTUM:
        return {
            "type": "momentum_breakout",
            "breakout_window": int(cfg["breakout_window"]),
            "adx_window": int(cfg["adx_window"]),
            "adx_threshold": float(cfg["adx_threshold"]),
            "fast_ma": int(cfg["fast_ma"]),
            "slow_ma": int(cfg["slow_ma"]),
            "exit_mode": "managed",
            "atr_stop_mult": 2.0,
        }
    return {
        "type": "bollinger_rsi",
        "bb_window": int(cfg["bb_window"]),
        "bb_k": float(cfg["bb_k"]),
        "rsi_window": int(cfg["rsi_window"]),
        "rsi_entry": float(cfg["rsi_entry"]),
        "rsi_exit": float(cfg["rsi_exit"]),
    }


def _lab_strategy_caption(strategy: str, cfg: Dict[str, Any]) -> str:
    """Human-readable one-liner for the big "当前执行" label."""
    if strategy == param_scan.STRATEGY_MOMENTUM:
        return "动量突破 (窗口%d, ADX>%g)" % (
            int(cfg["breakout_window"]), float(cfg["adx_threshold"]),
        )
    return "布林带均值回归 (窗口%d, %.1fσ)" % (int(cfg["bb_window"]), float(cfg["bb_k"]))


def _lab_strategy_config(prefix: str, *, strategy_key: str, defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Independent strategy + parameter widgets (Tab2 and Tab3 never share state)."""
    labels = {
        param_scan.STRATEGY_BOLLINGER: "布林带 + RSI 均值回归",
        param_scan.STRATEGY_MOMENTUM: "动量突破策略",
    }
    options = [param_scan.STRATEGY_BOLLINGER, param_scan.STRATEGY_MOMENTUM]
    current = st.selectbox(
        "策略", options, index=0, key=strategy_key,
        format_func=lambda value: labels.get(value, value),
    )
    cfg: Dict[str, Any] = {}
    if current == param_scan.STRATEGY_MOMENTUM:
        c1, c2, c3 = st.columns(3)
        cfg["breakout_window"] = c1.number_input(
            "突破窗口（日）", 10, 120, int(defaults.get("breakout_window", 20)), 1, key=prefix + "_bo",
        )
        cfg["adx_window"] = c2.number_input(
            "ADX 周期", 6, 30, int(defaults.get("adx_window", 14)), 1, key=prefix + "_adxw",
        )
        cfg["adx_threshold"] = c3.number_input(
            "ADX 阈值", 5.0, 60.0, float(defaults.get("adx_threshold", 25.0)), 1.0, key=prefix + "_adxt",
        )
        c4, c5 = st.columns(2)
        cfg["fast_ma"] = c4.number_input(
            "快线 MA", 5, 60, int(defaults.get("fast_ma", 20)), 1, key=prefix + "_fast",
        )
        cfg["slow_ma"] = c5.number_input(
            "慢线 MA", 20, 250, int(defaults.get("slow_ma", 60)), 1, key=prefix + "_slow",
        )
    else:
        c1, c2, c3 = st.columns(3)
        cfg["bb_window"] = c1.number_input(
            "布林窗口（日）", 10, 120, int(defaults.get("bb_window", 20)), 1, key=prefix + "_bbw",
        )
        cfg["bb_k"] = c2.number_input(
            "标准差倍数", 1.0, 4.0, float(defaults.get("bb_k", 2.0)), 0.1, key=prefix + "_bbk",
        )
        cfg["rsi_window"] = c3.number_input(
            "RSI 周期", 6, 30, int(defaults.get("rsi_window", 14)), 1, key=prefix + "_rsiw",
        )
        c4, c5 = st.columns(2)
        cfg["rsi_entry"] = c4.number_input(
            "RSI 买入阈值", 5.0, 50.0, float(defaults.get("rsi_entry", 30.0)), 1.0, key=prefix + "_rsie",
        )
        cfg["rsi_exit"] = c5.number_input(
            "RSI 卖出阈值", 50.0, 95.0, float(defaults.get("rsi_exit", 50.0)), 1.0, key=prefix + "_rsix",
        )
    return {
        "strategy": current,
        "spec": _lab_spec_from_config(current, cfg),
        "cfg": cfg,
        "caption": _lab_strategy_caption(current, cfg),
    }


def _chart_style(figure: Any, *, title: str = "", height: int = 320) -> Any:
    try:
        base = str(st.get_option("theme.base") or "light").lower()
    except Exception:  # noqa: BLE001 - outside a run context
        base = "light"
    figure.update_layout(
        template="plotly_dark" if base == "dark" else "plotly_white",
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=12),
    )
    return figure


def _fmt_eta(seconds: Any) -> str:
    """Human ETA for long scans."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "未知"
    if value <= 0:
        return "0 秒"
    if value < 60:
        return "%d 秒" % int(round(value))
    minutes = int(value // 60)
    rest = int(round(value - minutes * 60))
    if minutes >= 60:
        return "%d 小时 %d 分" % (minutes // 60, minutes % 60)
    return "%d 分 %d 秒" % (minutes, rest)


def _lab_stock_names(symbols: List[str], *, allow_network: bool = True) -> Dict[str, str]:
    """Display names for codes: DuckDB/ticker_meta first, one batched quote call last.

    The DuckDB dump stores codes without names and ticker_meta sometimes holds the
    code itself as a placeholder, so a missing name is filled once through
    stock_names.resolve_names (Sina batch, cached in data/stock_names.json).
    Never raises: an unresolved code simply renders as "—".
    """
    codes: List[str] = []
    for value in symbols or []:
        code = str(value or "").strip()
        if code and code not in codes:
            codes.append(code)
    names: Dict[str, str] = {}
    missing: List[str] = []
    try:
        from workbench.core import ticker_meta
    except Exception:  # noqa: BLE001 - cosmetic only
        ticker_meta = None  # type: ignore[assignment]
    for code in codes:
        name = ""
        if ticker_meta is not None:
            try:
                name = str((ticker_meta.lookup(code) or {}).get("name") or "").strip()
            except Exception:  # noqa: BLE001
                name = ""
        if name and not name.isdigit():
            names[code] = name
        else:
            missing.append(code)
    if missing:
        try:
            from workbench.core import stock_names
            cached = stock_names.resolve_names(missing, allow_network=False) or {}
        except Exception:  # noqa: BLE001
            cached = {}
        for code in list(missing):
            name = str(cached.get(code) or "").strip()
            if name and not name.isdigit():
                names[code] = name
                missing.remove(code)
    if missing and allow_network:
        try:
            from workbench.core import stock_names
            fetched = stock_names.resolve_names(missing, allow_network=True) or {}
        except Exception:  # noqa: BLE001 - offline is a normal state
            fetched = {}
        for code in list(missing):
            name = str(fetched.get(code) or "").strip()
            if name and not name.isdigit():
                names[code] = name
    return names


def _lab_stock_name(symbol: str) -> str:
    """Single-code convenience wrapper; fills "—" when the name is unknown."""
    code = str(symbol or "").strip()
    if not code:
        return "—"
    return _lab_stock_names([code]).get(code, "—")


def _lab_sweep_archive_controls() -> None:
    """Pick a frozen sweep batch; loading never reruns the backtest."""
    try:
        archived = lab_context.list_sweeps(limit=10)
    except Exception:  # noqa: BLE001 - a corrupt archive must not block the panel
        archived = []
    if not archived:
        return
    with st.expander("历史海选批次（按 run_id 归档，可回看）", expanded=False):
        st.caption("每次海选按 run_id 不可覆盖归档；这里只读本地记录，不重跑回测，也不调用模型。")
        labels: Dict[str, str] = {}
        for item in archived:
            run_id = str(item.get("run_id") or "")
            generated = str(item.get("generated_at") or "未记录生成时间")
            requested = item.get("requested")
            returned = item.get("returned")
            count = ("%s/%s 返回/请求" % (returned, requested)) if requested is not None else ("%s 只" % returned)
            labels["%s ｜ %s ｜ %s" % (generated, run_id[:10] or "无ID", count)] = run_id
        choice = st.selectbox("选择批次", list(labels), key="lab_sweep_archive_select")
        if st.button("载入该批次", key="lab_sweep_archive_load"):
            loaded = lab_context.load_sweep_archive(labels[choice])
            if not loaded or not (loaded.get("rows") or loaded.get("errors")):
                st.error("这个归档批次不可用或已损坏；没有覆盖当前结果。")
                return
            st.session_state["lab_sweep"] = loaded
            st.session_state["lab_sweep_origin"] = "archive"
            st.session_state["lab_sweep_pool"] = lab_context.robust_pool(loaded)
            st.rerun()


def _lab_historical_pool_panel(start: str, end: str, as_of: str, limit: int) -> None:
    from workbench.core import historical_pool

    with st.expander("历史逐日组池（只读）"):
        st.caption(
            "按本地未复权日线重建收盘后的候选池：逐日只取当天及以前 20 个本地交易日，"
            "要求当日成交额有效且至少有 15 日有效观测，再按均成交额取前 N。"
            "同一标的同一天有多条记录时不计该日。"
        )
        st.warning(
            "本库没有可核验的历史上市、退市及停复牌名册，也没有当时版本的逐日快照。"
            "缺失、退市或后来补录的标的可能偏移样本；不能据此排除幸存者偏差。"
            "本面板只审计组池，不模拟调仓，不改海选批次。"
        )
        try:
            bounds = _lab_window(start, end, as_of)
            last = date.fromisoformat(bounds["effective_end"])
            first = max(date.fromisoformat(bounds["start"]), last - timedelta(days=89))
        except ValueError:
            last = date.today()
            first = last - timedelta(days=89)
        c1, c2 = st.columns(2)
        first_text = c1.text_input("组池开始日期", str(first), key="lab_history_start")
        last_text = c2.text_input("组池结束日期", str(last), key="lab_history_end")
        st.caption(
            "沿用上方决策日 %s 和前 %d 只；单次最多 %d 个日历日。表中只列本库有股票日线的交易日。"
            % (as_of, limit, historical_pool.MAX_CALENDAR_DAYS)
        )
        request = (first_text.strip(), last_text.strip(), as_of.strip(), limit)
        if st.button("重建历史逐日组池", key="lab_history_run"):
            try:
                with st.spinner("从本地日线逐日重建组池…"):
                    pool = historical_pool.reconstruct(
                        request[0], request[1], as_of=request[2], limit=limit,
                    )
                st.session_state["lab_history_result"] = (request, pool)
                st.session_state.pop("lab_history_day", None)
            except Exception as exc:  # noqa: BLE001 - independent of the sweep
                st.error("无法重建历史组池：%s" % exc)
                return
        previous = st.session_state.get("lab_history_result")
        if previous is None:
            return
        if previous[0] != request:
            st.info("日期、决策日或前 N 已修改，请重新重建查看本次结果。")
            return
        _, pool = previous
        days, members = pool.days, pool.members
        if days.empty:
            st.info("有效区间内，本库没有符合 A 股代码段的未复权日线。")
            return
        st.caption(
            "有效截止 %s ｜ 本地覆盖 %s ~ %s（%d 日）｜ %d 日未组成池，其中 %d 日不足 20 日回看"
            % (pool.effective_end, days["trade_date"].iloc[0], days["trade_date"].iloc[-1], len(days),
               int((days["selected"] == 0).sum()),
               int((days["lookback_sessions"] < historical_pool.LOOKBACK_SESSIONS).sum()))
        )
        st.dataframe(days.rename(columns={
            "trade_date": "组池日", "lookback_sessions": "回看交易日", "observed": "有日线",
            "usable": "当日成交额有效", "eligible": "符合资格", "selected": "实际入池",
        }), hide_index=True, width="stretch")
        options = days["trade_date"].tolist()
        day = st.selectbox("查看某日入池成员", options, index=len(options) - 1, key="lab_history_day")
        subset = members.loc[members["trade_date"] == day]
        if subset.empty:
            st.info("该日没有满足口径的入池成员。")
        else:
            st.dataframe(subset.drop(columns="trade_date").rename(columns={
                "pool_rank": "排名", "thscode": "标的", "avg_turnover": "均成交额（元）",
                "valid_days": "有效观测日", "first_observation": "首个有效观测日",
            }), hide_index=True, width="stretch")
        filename = "%s_%s_top%d.csv" % (pool.start, pool.effective_end, pool.limit)
        c3, c4 = st.columns(2)
        c3.download_button("下载每日覆盖 CSV", days.to_csv(index=False).encode("utf-8-sig"),
                           file_name="pool_coverage_" + filename, mime="text/csv", on_click="ignore")
        if not members.empty:
            c4.download_button("下载全部入池明细 CSV", members.to_csv(index=False).encode("utf-8-sig"),
                               file_name="pool_members_" + filename, mime="text/csv", on_click="ignore")


def _market_sweep_panel() -> None:
    """Tab2: independent config, frozen params across the liquid pool."""
    st.caption(
        "本页配置独立于【单标的深度研究】：选好策略与参数后，逐只回测流动性前 N 只；"
        "K 线直连 market.duckdb（不依赖单票 CSV 缓存），不跑网格、不拉财务数据、不写 workbench run；"
        "单只失败进 errors，禁止用 0 填充。"
    )
    defaults = st.session_state.get("lab_spec") or {}
    pick = _lab_strategy_config(
        "lab_sweep", strategy_key="lab_sweep_strategy", defaults=defaults,
    )
    spec = pick["spec"]
    c1, c2 = st.columns(2)
    limit = c1.selectbox("流动性前 N", [200, 500, 1000], index=0, key="lab_sweep_limit")
    batch = c2.number_input("批大小（流式刷新）", 10, 200, 50, 10, key="lab_sweep_batch")
    dates = _lab_dates()
    d1, d2, d3 = st.columns(3)
    start = d1.text_input("开始日期", dates["start"], key="lab_sweep_start")
    end = d2.text_input("结束日期", dates["end"], key="lab_sweep_end")
    as_of = d3.text_input("决策日 as_of", dates["as_of"], key="lab_sweep_as_of")
    st.markdown("### 当前执行：%s" % pick["caption"])
    st.caption("冻结参数：%s" % json.dumps(spec, ensure_ascii=False))
    st.caption("海选按有效截止日冻结一份股票池再回看整段，不是历史逐日选股，不能排除幸存者偏差。")
    _lab_historical_pool_panel(start, end, as_of, int(limit))
    from workbench.ui import research_tasks

    if st.button("开始全市场海选", type="primary", key="lab_sweep_run"):
        try:
            window = _lab_window(start, end, as_of)
            research_tasks.submit("lab_sweep", "research.sweep", {
                "window": {k: window[k] for k in ("start", "end", "as_of")},
                "strategy": str(pick["strategy"]), "spec": spec, "caption": pick["caption"],
                "limit": int(limit), "batch": int(batch), **_lab_sweep_costs(),
            }, timeout_s=1800)
        except Exception as exc:  # noqa: BLE001
            st.error("无法开始海选：%s" % exc)
    delivered = research_tasks.panel("lab_sweep", "research.sweep")
    if delivered is not None:
        task_id, response = delivered
        batch_result = response["result"]
        st.session_state["lab_sweep_pool"] = list(batch_result.get("robust_pool") or [])
        st.session_state["lab_sweep"] = batch_result
        st.session_state["lab_sweep_origin"] = "session"
        stats = batch_result.get("funnel") or {}
        st.caption("已处理 %d 只，完成 %d 只，跳过 %d 只，用时 %s。" % (
            int(stats.get("requested") or 0), int(stats.get("ran") or 0),
            int(stats.get("dropped") or 0), _fmt_eta(float(stats.get("elapsed_seconds") or 0)),
        ))
        for issue in response.get("warnings") or []:
            st.warning(issue)
        research_tasks.consume("lab_sweep", task_id)
    if "lab_sweep" not in st.session_state:
        try:
            from workbench.core import lab_context as _lab_ctx
            _saved = _lab_ctx.load_sweep()
        except Exception:  # noqa: BLE001 - a corrupt cache must not block the page
            _saved = {}
        if isinstance(_saved, dict) and (_saved.get("rows") or _saved.get("errors")):
            st.session_state["lab_sweep"] = _saved
            st.session_state["lab_sweep_origin"] = "disk"
            st.session_state["lab_sweep_pool"] = list(_saved.get("robust_pool") or [])
            st.caption(
                "已恢复上次海选结果（%s，%d 只）；点“开始全市场海选”可覆盖。缓存损坏或不存在时本行不出现。"
                % (str((_saved.get("window") or {}).get("as_of") or _saved.get("saved_at") or "未知日期"),
                   len(_saved.get("rows") or []))
            )
    payload = st.session_state.get("lab_sweep") or {}
    if not payload:
        st.info("还没有海选结果。建议先用流动性前 200 只试跑；完成后可以直接打开全市场诊断。")
        _lab_sweep_archive_controls()
        return
    _lab_sweep_archive_controls()
    st.info(
        "结果定位：这是发现批次（筛选结果），只说明候选在海选规则下入围，不等于样本外验证通过。"
        "验证请用【WFA 穿越验证】；WFA 不会自动回写本批次，改门槛也不会自动重跑这份结果。"
    )
    run_window = payload.get("window") or {}
    if run_window:
        st.caption("下方结果：%s → %s · 有效截止 %s · 本地 DuckDB 不复权日线。" % (
            run_window.get("start") or "—", run_window.get("end") or "—",
            run_window.get("effective_end") or min(run_window.get("end") or "—", run_window.get("as_of") or "—"),
        ))
        try:
            current_window = _lab_window(start, end, as_of)
        except ValueError:
            current_window = {}
        if (any(run_window.get(k) != current_window.get(k) for k in ("start", "end", "as_of"))
                or payload.get("limit") != int(limit) or payload.get("spec") != spec
                or (payload.get("costs") and payload["costs"] != _lab_sweep_costs())):
            st.warning("设置已改变。下方仍是上一次海选；重新运行才会更新候选。")
    else:
        st.caption("这份旧海选未保存日期窗口，无法确认它与当前设置一致。")
    provenance = payload.get("data_provenance") or {}
    coverage = payload.get("coverage") or provenance.get("coverage") or {}
    health = payload.get("data_health") or {}
    if provenance:
        database = provenance.get("database") or {}
        observed = database.get("observed_before") or {}
        db_name = str(database.get("db_path") or database.get("path") or "").replace("\\", "/").split("/")[-1]
        size_mb = float(observed.get("size") or database.get("size_bytes") or 0) / (1024.0 * 1024.0)
        observed_label = ("同一只读事务；文件元数据非内容指纹" if database.get("pinned_transaction")
                          else database.get("mtime") or "—")
        db_label = ("%s（%.1f MB，%s）" % (db_name, size_mb, observed_label) if db_name else "未记录")
        origin_label = {"session": "本次新跑", "archive": "按 run_id 归档回看",
                        "disk": "磁盘最新一份"}.get(str(st.session_state.get("lab_sweep_origin") or ""), "未记录")
        st.markdown("**数据口径与批次溯源**")
        st.warning("本批次的流动池固定于截止日，不是逐日历史可投资名册。早期已退市、停牌或缺行情标的可能漏掉，结果存在终点入池与幸存者偏差，只用于发现候选。")
        p1, p2, p3 = st.columns(3)
        request_n = int(coverage.get("requested") or payload.get("requested") or 0)
        return_n = int(coverage.get("returned") or len(payload.get("rows") or []))
        valid_n = coverage.get("valid")
        p1.metric("请求 / 返回 / 有效", "%d / %d / %s" % (
            request_n, return_n, "—" if valid_n is None else str(int(valid_n))))
        p2.metric("有效覆盖", _fmt_pct(coverage.get("valid_coverage_ratio")))
        p3.metric("数据体检阻断", "%d 只" % int(health.get("blocked") or coverage.get("data_gate_blocked") or 0))
        st.caption(
            "来源 %s · 决策截止 %s · 实际区间 %s → %s · 复权 %s · 数据库 %s · 组池规则 %s · 组池最新日 %s · 批次来源 %s。"
            % (
                {"duckdb_daily": "本地 DuckDB 日线（不复权）"}.get(str(provenance.get("source") or ""), provenance.get("source") or "—"),
                provenance.get("pool_as_of") or "—",
                (provenance.get("window") or {}).get("start") or "—",
                provenance.get("effective_end")
                or (provenance.get("window") or {}).get("effective_end") or "—",
                {"none": "不复权"}.get(str(provenance.get("adjust") or ""), provenance.get("adjust") or "—"),
                db_label,
                provenance.get("pool_rule") or "—",
                provenance.get("pool_last_day") or "—",
                origin_label,
            )
        )
        if coverage.get("no_failures") is False:
            st.warning(
                "本批次不是全量成功：请求 %d 只，返回 %d 只，未完成 %d 只"
                "（无区间日线 %d 只、日线不足 %d 只、体检阻断 %d 只、其它失败 %d 只）。"
                "缺失样本没有用 0 或不存在的指标补齐。"
                % (
                    request_n, return_n, int(coverage.get("errors") or 0),
                    int(coverage.get("missing") or 0),
                    int(coverage.get("short") or 0),
                    int(coverage.get("data_gate_blocked") or 0),
                    max(0, int(coverage.get("other") or 0) - int(coverage.get("data_gate_blocked") or 0)),
                )
            )
        with st.expander("数据体检与组池快照（冻结回看，不重算）"):
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("体检通过", "%d 只" % int(health.get("passed") or 0))
            h2.metric("有警告", "%d 只" % int(health.get("warned") or 0))
            h3.metric("被阻断", "%d 只" % int(health.get("blocked") or 0))
            h4.metric("未及体检", "%d 只" % int(health.get("skipped_before_gate") or 0))
            st.caption(
                "体检在读取快照/日线后、回测前执行；阻断样本不会进入回测，"
                "但仍计入“其它失败”。历史批次没有这些字段时显示“未记录”。"
            )
            blocked_samples = health.get("blocked_samples") or []
            if blocked_samples:
                st.markdown("**阻断样本（最多 20 只）**")
                st.dataframe(
                    pd.DataFrame([
                        {"代码": item.get("symbol") or "—",
                         "阻断原因": "；".join(item.get("blocking") or []) or "未记录"}
                        for item in blocked_samples
                    ]),
                    hide_index=True, width="stretch",
                )
            snapshot = payload.get("pool_snapshot") or []
            if snapshot:
                st.markdown("**冻结组池（按 20 日均成交额降序，最多显示前 50 只）**")
                snap_frame = pd.DataFrame(snapshot[:50]).rename(columns={
                    "rank": "排名", "symbol": "代码", "avg_turnover": "20日均成交额",
                    "sessions": "观测数", "first_day": "首日", "last_day": "末日",
                })
                st.dataframe(snap_frame, hide_index=True, width="stretch")
                st.caption(
                    "快照共 %d 只；排名只代表截止日前流动性，不是收益或推荐。"
                    "回看不会重新选池，避免用今天的数据改写当时的候选。"
                    % len(snapshot)
                )
            else:
                st.caption("这份批次没有保存组池快照（旧版本生成），无法核对当时的选池成员。")
    else:
        st.caption(
            "这份批次未记录数据版本与组池快照（旧版本生成）；"
            "只能看结果，不能据此宣称可精确复现。"
        )
    rows = payload.get("rows") or []
    funnel = payload.get("funnel") or {}
    if funnel:
        st.markdown("**执行漏斗**")
        if funnel.get("elapsed_seconds") is not None:
            st.caption("海选耗时：%s。" % _fmt_eta(funnel["elapsed_seconds"]))
        f1, f2, f3 = st.columns(3)
        f1.metric("请求池", "%d 只" % int(funnel.get("requested") or 0))
        f2.metric("未完成（缺数据或执行失败）", "%d 只" % int(funnel.get("dropped") or 0))
        f3.metric("实际参与回测", "%d 只" % int(funnel.get("ran") or 0))
        st.caption(
            "完成回测：%d 只；非正常完成：%d 只"
            "（DuckDB 无该区间日线 %d 只、日线不足 %d 根 %d 只、数据体检阻断 %d 只、其它失败 %d 只；"
            "体检阻断已计入“其它失败”，不重复计数）。"
            "海选与流动性池共用本地 DuckDB 不复权日线；没有有效指标不填 0。"
            % (
                int(funnel.get("ran") or 0),
                int(funnel.get("dropped") or 0),
                int(funnel.get("missing") or 0),
                int(funnel.get("min_bars") or 60),
                int(funnel.get("short") or 0),
                int(funnel.get("data_gate_blocked") or health.get("blocked") or 0),
                int(funnel.get("other") or 0),
            )
        )
    if not rows:
        failures = payload.get("errors") or []
        if failures:
            st.warning("全部失败：%d 只标的都没有可用结果。请检查日期与本地日线覆盖。" % len(failures))
            with st.expander("未完成原因（最多 20 条）"):
                st.dataframe(pd.DataFrame(failures[:20]), hide_index=True, width="stretch")
        return
    frame = pd.DataFrame(rows)
    frame["total_return"] = pd.to_numeric(frame["total_return"], errors="coerce")
    frame["total_return_pct"] = frame["total_return"] * 100.0
    st.markdown(
        "**分布（%d 只，流动性前 %s，%s）**"
        % (len(frame), payload.get("limit"), payload.get("caption") or "")
    )
    m1, m2, m3, m4 = st.columns(4)
    observed_returns = frame["total_return"].dropna()
    m1.metric("正收益占比", _fmt_pct(float((observed_returns > 0).mean())) if len(observed_returns) else "—")
    m2.metric("中位收益", _fmt_pct(float(observed_returns.median())) if len(observed_returns) else "—")
    m3.metric("夏普 > 0.8 只数", int((pd.to_numeric(frame["sharpe"], errors="coerce") > 0.8).sum()))
    m4.metric("稳健池（夏普≥0.8 且正收益）", len(st.session_state.get("lab_sweep_pool") or []))
    next_col, action_col = st.columns([4, 1])
    next_col.caption(
        "下一步：全市场诊断复用这份结果，先看整体宽度，再筛候选、导出证据包；"
        "不会重新跑回测，也不会自动调用模型。"
    )
    if action_col.button("去 AI 诊股 · 全市场诊断", key="lab_sweep_to_diagnosis"):
        st.session_state["research_handoff"] = {
            "origin": "lab_sweep",
            "run_id": str(payload.get("run_id") or ""),
            "generated_at": payload.get("generated_at"),
            "strategy": payload.get("caption") or payload.get("strategy"),
            "source": "策略实验室 · 全市场海选",
        }
        st.session_state["pending_nav"] = "全市场诊断"
        st.rerun()
    quantile = frame["total_return"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    quantile_rows = [
        {"分位": name, "收益": _fmt_pct(float(value))}
        for name, value in (("P10", quantile.iloc[0]), ("P25", quantile.iloc[1]),
                            ("中位", quantile.iloc[2]), ("P75", quantile.iloc[3]),
                            ("P90", quantile.iloc[4]))
    ]
    st.dataframe(pd.DataFrame(quantile_rows), hide_index=True, width="stretch")
    for column, title in (("total_return_pct", "收益分布（%）"),
                          ("sharpe", "夏普分布"),
                          ("max_drawdown", "最大回撤分布")):
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        figure = go.Figure(go.Histogram(x=values, nbinsx=40, marker_color="#0ea5e9"))
        figure.update_layout(
            title=title, height=260, margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title=title, yaxis_title="只数",
        )
        _chart_style(figure, title=title, height=260)
        st.plotly_chart(figure, width="stretch", key=f"lab_sweep_distribution_{column}")
    st.markdown("### 优秀标的排名（按夏普）")
    ranked = frame.copy()
    ranked["sharpe_num"] = pd.to_numeric(ranked["sharpe"], errors="coerce")
    ranked["trades_num"] = pd.to_numeric(ranked["trades"], errors="coerce").fillna(0)
    ranked["maxdd_num"] = pd.to_numeric(ranked["max_drawdown"], errors="coerce")
    ranked = ranked[(ranked["trades_num"] > 0) & ranked["sharpe_num"].notna() & ranked["total_return"].notna()]
    ranked = ranked.sort_values(["sharpe_num", "total_return"], ascending=[False, False])
    if ranked.empty:
        st.caption("本次没有一只标的产生有效成交（笔数 > 0 且夏普可算），排名为空；空结果不是“没有亏损”。")
    else:
        top = ranked.head(20).reset_index(drop=True)
        codes = [str(sym) for sym in top["symbol"]]
        names = _lab_stock_names(codes, allow_network=False)
        unnamed = [code for code in codes if code not in names]
        labels = [f"{names[code]} {code}" if code in names else code for code in codes]
        chart = go.Figure(go.Bar(
            x=[float(v) * 100.0 for v in top["total_return"]],
            y=labels,
            orientation="h",
            marker_color="#0ea5e9",
            text=["%+.1f%%" % (float(v) * 100.0) for v in top["total_return"]],
            textposition="outside",
            hovertext=[
                "夏普 %s ｜ 回撤 %s ｜ %d 笔"
                % (_lab_num(row.sharpe_num, 2),
                   _fmt_pct(float(row.maxdd_num)) if pd.notna(row.maxdd_num) else "—",
                   int(row.trades_num))
                for row in top.itertuples()
            ],
        ))
        chart.update_layout(
            title="夏普前 20 名的区间收益（同参数、同区间）",
            yaxis_autorange="reversed",
            height=max(280, 22 * len(labels) + 80),
            margin=dict(l=10, r=30, t=40, b=10),
            xaxis_title="区间收益率（%）",
            yaxis_title="",
        )
        _chart_style(chart, title="夏普前 20 名的区间收益（同参数、同区间）", height=max(280, 22 * len(labels) + 80))
        st.plotly_chart(chart, width="stretch", key="lab_sweep_rank_chart")
        table_rows = []
        for position, item in enumerate(top.itertuples(), 1):
            table_rows.append({
                "排名": position,
                "代码": str(item.symbol),
                "名称": names.get(str(item.symbol), "—"),
                "收益率": _fmt_pct(float(item.total_return)),
                "夏普": _lab_num(item.sharpe_num, 2),
                "最大回撤": _fmt_pct(float(item.maxdd_num)) if pd.notna(item.maxdd_num) else "—",
                "笔数": int(item.trades_num),
            })
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
        st.download_button(
            "⬇️ 导出排名 CSV",
            data=pd.DataFrame(table_rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="lab_sweep_rank_%s.csv" % str(payload.get("window", {}).get("as_of") or "latest").replace("-", ""),
            mime="text/csv",
            key="lab_sweep_rank_csv",
        )
        st.caption(
            "排序只用本次单区间回测（同一套冻结参数、同一区间），不是样本外证据；"
            "夏普与收益同时靠前才算优秀，单看收益容易被高波动标的误导。加入自选只写 config/watchlist.txt，不联网、不下单。"
        )
        if unnamed:
            st.caption(
                "本地未缓存以下标的的名称，按代码显示：%s。加入自选不受影响。"
                % "、".join(unnamed[:10])
            )
        st.markdown("**加入自选（前 10 名）**")
        try:
            _watch_codes = {str(item).zfill(6)[:6] for item in (data.WATCHLIST or [])}
        except Exception:  # noqa: BLE001 - the list is advisory only
            _watch_codes = set()
        _added_now = st.session_state.setdefault("lab_sweep_added", set())
        notices: List[Dict[str, str]] = []
        for position, item in enumerate(top.head(10).itertuples(), 1):
            symbol = str(item.symbol)
            name = names.get(symbol, "—")
            col_text, col_button = st.columns([5, 1])
            col_text.markdown(
                "%d. **%s（%s）** ｜ 收益 %s ｜ 夏普 %s ｜ 回撤 %s ｜ %d 笔"
                % (position, name, symbol, _fmt_pct(float(item.total_return)),
                   _lab_num(item.sharpe_num, 2),
                   _fmt_pct(float(item.maxdd_num)) if pd.notna(item.maxdd_num) else "—",
                   int(item.trades_num))
            )
            _already = symbol in _watch_codes or symbol in _added_now
            if _already:
                col_button.button("已在自选", key="lab_sweep_add_%s" % symbol, disabled=True)
            elif col_button.button("加入自选", key="lab_sweep_add_%s" % symbol):
                try:
                    ok = bool(data.add_to_watchlist(symbol))
                except Exception as exc:  # noqa: BLE001 - surface, never crash the page
                    notices.append({"level": "error", "text": "加入自选失败：%s" % exc})
                else:
                    if ok:
                        notices.append({
                            "level": "success",
                            "text": "已把 %s %s 加入自选（config/watchlist.txt）。" % (name, symbol),
                        })
                        _added_now.add(symbol)
                        st.session_state["lab_sweep_added"] = _added_now
                    else:
                        notices.append({"level": "error", "text": "代码 %s 格式不合法，未写入自选。" % symbol})
        for notice in notices:
            if notice["level"] == "success":
                st.success(notice["text"])
            else:
                st.error(notice["text"])
    if payload.get("errors"):
        st.caption("失败 %d 只（已计入 errors，未用 0 填充）：%s" % (
            len(payload["errors"]),
            "、".join(str(e.get("symbol")) for e in payload["errors"][:8]),
        ))
        with st.expander("失败明细（最多 20 条）", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"代码": str(item.get("symbol")), "原因": str(item.get("error"))[:160]}
                    for item in (payload.get("errors") or [])[:20]
                ]),
                hide_index=True,
                width="stretch",
            )

def _lab_sweep_costs() -> Dict[str, float]:
    """Costs frozen for the sweep: same research defaults as the deep tab."""
    ctx = st.session_state.get("lab_ctx") or {}
    return {"cost_bps": float(ctx.get("cost_bps", 10.0))}


def _wfa_panel() -> None:
    """Tab3: independent symbol/params, walk-forward, stitched OOS equity, hold-out."""
    st.caption(
        "严格时序：训练窗内选参 → 紧随其后的测试窗只做样本外；Hold-Out 段只在最后评测一次。"
        "禁止随机 K 折，禁止训练窗与测试窗重叠。"
    )
    handoff = st.session_state.get("lab_wfa_handoff") or {}
    if handoff:
        st.info(
            "已从全市场诊断带入标的 %s ｜ 来源批次 %s ｜ 只预填代码，不会自动运行，"
            "也不改策略、窗口和门槛。"
            % (
                handoff.get("symbol") or "未记录",
                str(handoff.get("run_id") or "未记录")[:12],
            )
        )
        if st.button("清除带入标记", key="lab_wfa_clear_handoff"):
            st.session_state.pop("lab_wfa_handoff", None)
            st.rerun()
    ctx = st.session_state.get("lab_ctx") or {}
    pool = list(st.session_state.get("lab_sweep_pool") or [])
    default_symbol = str(ctx.get("symbol") or "600519")
    s1, s2 = st.columns([1, 2])
    symbol_text = s1.text_input("标的代码（6 位或带后缀）", default_symbol, key="lab_wfa_symbol")
    if pool:
        picked = s2.selectbox(
            "从 Tab2 稳健池选择", ["（不使用）"] + pool, key="lab_wfa_pool_pick",
        )
    else:
        picked = "（不使用）"
        s2.caption(
            "Tab2 还没有稳健标的池：跑一次全市场海选后（夏普 ≥ 0.8 且正收益）会自动出现在这里。"
        )
    if picked and not str(picked).startswith("（"):
        symbol_text = str(picked)
    symbol = str(symbol_text or "").strip()
    defaults = st.session_state.get("lab_spec") or {}
    pick = _lab_strategy_config(
        "lab_wfa", strategy_key="lab_wfa_strategy", defaults=defaults,
    )
    dates = _lab_dates()
    d1, d2, d3 = st.columns(3)
    start = d1.text_input("开始日期", dates["start"], key="lab_wfa_start")
    end = d2.text_input("结束日期", dates["end"], key="lab_wfa_end")
    as_of = d3.text_input("决策日 as_of", dates["as_of"], key="lab_wfa_as_of")
    c1, c2, c3, c4 = st.columns(4)
    mode_label = c1.selectbox(
        "滚动模式",
        ["Rolling（滚动，丢弃旧数据）", "Anchored（锚定起点，数据递增）"],
        key="lab_wfa_mode",
    )
    train_days = c2.selectbox("训练窗（交易日）", [252, 504, 756], index=1, key="lab_wfa_train")
    test_days = c3.selectbox("测试窗（交易日）", [21, 63, 126], index=1, key="lab_wfa_test")
    holdout_days = c4.selectbox("Hold-Out（交易日）", [0, 126, 252], index=1, key="lab_wfa_holdout")
    gap_days = st.number_input(
        "净化隔离期（交易日）", 0, 63, 0, 1, key="lab_wfa_gap",
        help="训练窗结束与测试窗开始之间强制空出的交易日（purge/embargo 合并）。"
             "大于 0 可避免指标与未来标签跨边界重叠造成泄漏；0 表示沿用旧的连续切分。",
    )
    c5, c6, c7 = st.columns(3)
    grid_label = c5.selectbox(
        "参数网格",
        ["粗网格（24 组，默认）", "全网格 400 组（5–10 分钟）"],
        key="lab_wfa_grid",
    )
    workers = c6.slider("并行进程", 1, 4, 1, key="lab_wfa_workers")
    budget = c7.number_input("墙钟预算（秒）", 30, 900, 180, 30, key="lab_wfa_budget")
    cost_sensitivity = st.checkbox(
        "同时重放多档成本（×1.5 / ×2.0）", value=False, key="lab_wfa_cost_sensitivity",
        help="基准验证完成后，在剩余预算内重放相同的样本外测试窗；只改单边成本，不重选参。",
    )
    c8, c9 = st.columns(2)
    overfit_on = c8.checkbox(
        "过拟合诊断（PBO / DSR：在测试窗上按同一网格重跑一遍）",
        value=False, key="lab_wfa_overfit",
    )
    overfit_cells = c9.number_input(
        "诊断网格格数", 4, 40, 24, 4, key="lab_wfa_overfit_cells",
        disabled=not overfit_on,
    )
    st.markdown(
        "### 正在验证：%s | 策略：%s | 训练窗 %d / 测试窗 %d"
        % (symbol or "（未填写）", pick["caption"], int(train_days), int(test_days))
    )
    st.caption(
        "区间 %s..%s（as_of %s）｜网格 %s｜冻结参数：%s"
        % (start, end, as_of, grid_label, json.dumps(pick["spec"], ensure_ascii=False))
    )
    lab_params: Dict[str, Any] = {}
    if str(pick["strategy"]) == param_scan.STRATEGY_MOMENTUM:
        lab_params = {
            "adx_window": int(pick["cfg"]["adx_window"]),
            "fast_ma": int(pick["cfg"]["fast_ma"]),
            "slow_ma": int(pick["cfg"]["slow_ma"]),
        }
    else:
        lab_params = {
            "rsi_window": int(pick["cfg"]["rsi_window"]),
            "rsi_entry": float(pick["cfg"]["rsi_entry"]),
            "rsi_exit": float(pick["cfg"]["rsi_exit"]),
        }
    request = (symbol, start, end, as_of, pick["spec"], mode_label, train_days, test_days,
               holdout_days, gap_days, grid_label, workers, budget, overfit_on,
               overfit_cells if overfit_on else None, _lab_sweep_costs()["cost_bps"], cost_sensitivity)
    from workbench.core import research_engine as re_engine, research_service, validation_engine as ve
    from workbench.ui import research_tasks

    st.caption("普通 WFA 在后台运行；取消不会撤回已登记的开发暴露。留出集仍须单独确认打开。")
    run_wfa = st.button("开始 WFA", type="primary", key="lab_wfa_run")
    open_holdout = st.button(
        "冻结参数并首次打开留出集", key="lab_wfa_open_holdout", disabled=int(holdout_days) <= 0,
        help="Hold-Out 结果看过一次就失去留出意义。此动作不可撤回，同一标的与已用区间重叠不会再次评分。",
    )
    if run_wfa or open_holdout:
        try:
            if not symbol:
                raise ValueError("先填一个标的代码。")
            request_window = _lab_window(start, end, as_of)
            window_args = {k: request_window[k] for k in ("start", "end", "as_of")}
            config = dict(
                mode=(ve.MODE_ROLLING if mode_label.startswith("Rolling") else ve.MODE_ANCHORED),
                train_days=int(train_days), test_days=int(test_days), step_days=int(test_days),
                gap_days=int(gap_days), holdout_days=int(holdout_days),
                grid=(ve.GRID_COARSE if grid_label.startswith("粗") else ve.GRID_FULL),
                strategy=str(pick["strategy"]), cost_bps=float(_lab_sweep_costs()["cost_bps"]),
                t_plus_1=True, limit_filter=True, initial_cash=1e6, position_pct=1.0,
                workers=int(workers), wall_clock_budget_s=float(budget), overfit_diagnostics=bool(overfit_on),
                overfit_cells=int(overfit_cells), cost_sensitivity=bool(cost_sensitivity), **lab_params,
            )
            handoff = str((st.session_state.get("lab_wfa_handoff") or {}).get("run_id") or "")
            if open_holdout:
                if research_tasks.is_active("lab_wfa"):
                    raise ValueError("请先等待本面板的 WFA 完成或取消，再决定是否打开留出集。")
                runner = research_service.ResearchService()
                with st.spinner("正在登记并评估留出集；此操作不可撤回…"):
                    response = runner.wfa(research_service.WfaRequest(
                        symbol.upper(), re_engine.ResearchWindow(**window_args), config), evaluate_holdout=True)
                st.session_state["lab_wfa"] = response["result"]
                st.session_state["lab_wfa_caption"] = pick["caption"]
                st.session_state["lab_wfa_request"] = request
                st.session_state["lab_wfa_snapshot_caption"] = response["snapshot_caption"]
                st.session_state["lab_wfa_source_run_id"] = handoff
                research_tasks.consume("lab_wfa", research_tasks.current_id("lab_wfa"))
                for issue in response.get("gate", {}).get("warnings", []):
                    st.warning("数据体检提示：" + issue)
            else:
                task_id = research_tasks.submit("lab_wfa", "research.wfa", {
                    "symbol": symbol.upper(), "window": window_args, "config": config,
                }, timeout_s=min(1800, int(budget) + 300))
                st.session_state["lab_wfa_submitted"] = (task_id, request, pick["caption"], handoff)
        except re_engine.ResearchError as exc:
            st.error("WFA 失败：%s" % exc)
            for issue in exc.details:
                st.write("- " + issue)
        except Exception as exc:  # noqa: BLE001
            st.error("WFA 失败：%s" % exc)
    delivered = research_tasks.panel("lab_wfa", "research.wfa")
    if delivered is not None:
        task_id, response = delivered
        submitted = st.session_state.get("lab_wfa_submitted")
        result = response["result"]
        _, request_at_submit, caption, source_run_id = (submitted if submitted and submitted[0] == task_id
            else (task_id, None, (result.get("config") or {}).get("strategy") or "本地恢复任务", ""))
        st.session_state["lab_wfa"] = result
        st.session_state["lab_wfa_caption"] = caption
        st.session_state["lab_wfa_request"] = request_at_submit
        st.session_state["lab_wfa_snapshot_caption"] = response["snapshot_caption"]
        st.session_state["lab_wfa_source_run_id"] = source_run_id
        for issue in response.get("gate", {}).get("warnings", []):
            st.warning("数据体检提示：" + issue)
        research_tasks.consume("lab_wfa", task_id)
    payload = st.session_state.get("lab_wfa") or {}
    if not payload:
        st.caption("还没有 WFA 结果。首次使用可选粗网格和默认预算。")
        return
    if st.session_state.get("lab_wfa_snapshot_caption"):
        st.caption(st.session_state["lab_wfa_snapshot_caption"])
    if st.session_state.get("lab_wfa_source_run_id"):
        st.caption(
            "本次 WFA 由诊断批次 %s 带入；WFA 结果不回写该批次，也不改变它的候选状态。"
            % str(st.session_state["lab_wfa_source_run_id"])[:12]
        )
    if st.session_state.get("lab_wfa_request") != request:
        st.warning("下方是之前的 WFA 结果，尚未按当前设置重跑。")
    if payload.get("status") != "ok":
        st.warning(
            "本次 WFA 状态：%s（样本不足或预算耗尽，结论按不完整处理，不得当作通过）。"
            % payload.get("status")
        )
    if (payload.get("holdout_reuse") or {}).get("status") in {"exposed", "unknown"}:
        st.warning("开发期已涉及先前留出，或留出记录不可核验。本轮不能作为独立验证。")
    metrics = payload.get("metrics") or {}
    trades = int(metrics.get("trades") or 0)
    if trades < 3:
        st.warning(
            "⚠️ 策略在当前区间内几乎未触发交易，曲线平坦不代表稳健，请调宽参数。"
        )
    st.markdown(
        "**验证结果：%s | 策略：%s**"
        % (payload.get("symbol"), st.session_state.get("lab_wfa_caption") or "未知")
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("OOS 夏普", _lab_num(metrics.get("oos_sharpe")))
    m2.metric("OOS 总收益", _fmt_pct(metrics.get("oos_total_return")))
    m3.metric("OOS 最大回撤", _fmt_pct(metrics.get("oos_max_dd")))
    m4.metric(
        "IS→OOS 下滑", _fmt_pct(metrics.get("decay")),
        help="正值=样本外比样本内差；负值=样本外更好。",
    )
    m5.metric("总笔数", trades)
    _wfa_windows = payload.get("windows") or []
    _worst = None
    for _win in _wfa_windows:
        _ret = (_win.get("oos") or {}).get("total_return")
        if _ret is None:
            continue
        try:
            _value = float(_ret)
        except (TypeError, ValueError):
            continue
        if _worst is None or _value < _worst[0]:
            _worst = (_value, _win)
    if _worst is not None:
        _worst_win = _worst[1]
        st.caption(
            "最差测试窗：第 %s 窗（%s ~ %s）OOS 收益 %s；共 %d 个测试窗，逐窗明细见下表。"
            % (_worst_win.get("index"), _worst_win.get("test_start"), _worst_win.get("test_end"),
               _fmt_pct(_worst[0]), len(_wfa_windows))
        )
    cost_config = payload.get("config") or {}
    cost_bps = cost_config.get("cost_bps")
    if cost_bps is None:
        st.caption("成本口径：单边 bps；这份结果未记录基准成本。")
    else:
        st.caption("成本口径：单边 %g bps，买入、卖出各计一次。" % float(cost_bps))
    stress = payload.get("cost_sensitivity")
    if stress:
        st.markdown("**样本外成本阶梯**")
        st.caption(
            "只重放已完成的基准测试窗（%d / %d），沿用每窗冻结参数与同一行情快照；"
            "不重选参数，不重跑 Hold-Out，不改变基准判定。"
            % (stress["baseline_windows"], stress["planned_windows"])
        )
        if stress.get("reason"):
            st.info(stress["reason"])
        if stress["status"] == "partial":
            st.warning("有档位未跑完相同测试窗或净值日期不匹配，未列该档收益与差值。")
        comparison = []
        errors = []
        for scenario in stress["scenarios"]:
            values = scenario["metrics"]
            delta = scenario.get("return_delta")
            multiplier = "×%.1f" % scenario["multiplier"]
            comparison.append({
                "成本档": multiplier,
                "单边 bps": scenario["cost_bps"],
                "可比窗口": "%d / %d" % (scenario["windows"], stress["baseline_windows"]),
                "OOS 总收益": _fmt_pct(values.get("oos_total_return")),
                "较基准（百分点）": ("%+.2f" % (100 * delta) if delta is not None else "—"),
                "OOS 夏普": _lab_num(values.get("oos_sharpe")),
                "OOS 最大回撤": _fmt_pct(values.get("oos_max_dd")),
                "总笔数": str(values["trades"]) if "trades" in values else "—",
            })
            errors.extend((multiplier, item) for item in scenario.get("errors", []))
        st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch")
        if errors:
            with st.expander("成本重放异常"):
                for multiplier, item in errors:
                    st.text("%s · 第 %s 窗：%s" % (multiplier, item["window"], item["error"]))
    elif cost_config.get("cost_sensitivity"):
        st.caption("本次未形成可重放的样本外测试窗，无法比较多档成本。")
    else:
        st.caption("这份结果只有基准成本；勾选「同时重放多档成本」后可在同一轮比较。")
    st.caption(
        "结果定位：这是样本外验证结果，只对本次冻结策略、参数和窗口有效；"
        "它不会改变海选批次的候选状态，也不代表未来收益。"
    )
    overfit_block = payload.get("overfit") or {}
    if overfit_block:
        pbo_info = overfit_block.get("pbo") or {}
        dsr_info = overfit_block.get("dsr") or {}
        boot_info = overfit_block.get("bootstrap") or {}
        gate_info = overfit_block.get("gate") or {}
        st.markdown("**过拟合诊断（PBO / 多重检验 DSR）**")
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("PBO 过拟合概率", _fmt_pct(pbo_info.get("pbo")))
        o2.metric("DSR 可信度", _fmt_pct(dsr_info.get("dsr")))
        o3.metric("破产概率", _fmt_pct(boot_info.get("ruin_prob")))
        o4.metric("诊断窗 / 格", "%d / %d" % (int(overfit_block.get("windows") or 0), int(overfit_block.get("cells") or 0)))
        st.caption(overfit_block.get("line") or "")
        if gate_info.get("blocked"):
            st.error(
                "过拟合诊断未通过或证据不足：%s。不能通过这次诊断认定策略稳健。"
                % "；".join(str(x) for x in (gate_info.get("reasons") or []) or ["证据不足"])
            )
        else:
            st.info("当前诊断未触发配置阈值，不构成参数有效或统计显著的证明。")
        st.caption(
            "%s 诊断耗时 %.1f 秒，跳过 %d 窗（测试窗太短）。"
            % (overfit_block.get("note") or "", float(overfit_block.get("elapsed_seconds") or 0.0), int(overfit_block.get("skipped_windows") or 0))
        )
    _lab_pin_controls(
        _lab_pin_payload(
            payload.get("symbol") or symbol,
            (payload.get("config") or {}).get("as_of") or as_of,
            caption=str(pick.get("caption") or "策略"),
            wfa=payload,
        ),
        where="WFA 穿越验证",
        key="lab_pin_wfa",
    )
    _render_research_archive(payload.get("research_archive") or {})
    for note in payload.get("warnings") or []:
        st.warning(str(note))
    integrity = payload.get("integrity") or payload.get("statistics")
    if integrity:
        with st.expander("样本充分性、稳健性与统计限制"):
            st.json(integrity)
    stitched = payload.get("stitched") or {}
    curve = pd.DataFrame(stitched.get("equity") or [])
    if not curve.empty and "equity" in curve.columns:
        curve["date"] = pd.to_datetime(curve.get("date"), errors="coerce")
        figure = go.Figure()
        segments = stitched.get("segments") or [{"start": curve["date"].min(), "end": curve["date"].max()}]
        for segment in segments:
            points = curve[curve["date"].between(pd.Timestamp(segment["start"]), pd.Timestamp(segment["end"]))]
            figure.add_trace(go.Scatter(
                x=points["date"], y=points["equity"], mode="lines", name="样本外拼接净值",
                showlegend=False, line=dict(color="#2563eb"),
            ))
        figure.update_layout(
            height=320, margin=dict(l=10, r=10, t=30, b=10),
            yaxis_title="净值", xaxis_title="",
        )
        _chart_style(figure, title="样本外拼接净值", height=340)
        st.plotly_chart(figure, width="stretch", key="lab_wfa_curve_%s" % uuid.uuid4().hex)
        gaps = stitched.get("gaps") or []
        st.caption(
            "拼接点 %s 个，缺口 %d 段；缺口不插值，样本外曲线不允许跨缺口连线。"
            % (_lab_num(stitched.get("points"), 0), len(gaps))
        )
        _periods = tuple((str(x["from"]), str(x["to"])) for x in (stitched.get("return_intervals") or []))
        if _periods:
            _bench_cache = st.session_state.get("lab_wfa_benchmark") or {}
            try:
                from math import prod
                from workbench.core import market_dump, radar_review

                _stat = market_dump.DB_PATH.stat()
                _key = (_periods, str(market_dump.DB_PATH), _stat.st_size, _stat.st_mtime_ns)
                if _bench_cache.get("key") != _key:
                    with radar_review.DuckDBMarketData() as _db:
                        _returns = _db.market_return_intervals(_periods)
                    _missing = sum(period not in _returns for period in _periods)
                    _value = None if _missing else prod(1.0 + _returns[period] for period in _periods) - 1.0
                    _bench_cache = {"key": _key, "cumulative": _value, "missing": _missing}
                    st.session_state["lab_wfa_benchmark"] = _bench_cache
                if _bench_cache["missing"]:
                    st.caption("同区间市场等权价格基准缺少 %d/%d 段，不插值、不报累计。"
                               % (_bench_cache["missing"], len(_periods)))
                else:
                    st.caption("同区间市场等权价格基准：%s（%d 段样本外收益区间）；仅作背景，"
                               "不含股息、费用，也不代表无幸存者偏差的市场组合。"
                               % (_fmt_pct(_bench_cache["cumulative"]), len(_periods)))
            except Exception as exc:  # noqa: BLE001 - background only
                st.caption("同区间市场等权基准暂不可用（%s）。" % type(exc).__name__)
        elif stitched.get("equity"):
            st.caption("此批次没有计算时保存的原始收益端点，不再从展示采样日期推算基准。")
    windows = payload.get("windows") or []
    if windows:
        window_rows: List[Dict[str, Any]] = []
        for win in windows:
            inside = win.get("is") or {}
            outside = win.get("oos") or {}
            params = win.get("params") or {}
            window_rows.append({
                "序号": win.get("index"),
                "训练区间": "%s ~ %s" % (win.get("train_start"), win.get("train_end")),
                "测试区间": "%s ~ %s" % (win.get("test_start"), win.get("test_end")),
                "选中参数": "w=%s / k=%s" % (
                    _lab_num(params.get("bb_window"), 0), _lab_num(params.get("bb_k"), 2)
                ),
                "IS 夏普": _lab_num(inside.get("sharpe")),
                "OOS 收益": _fmt_pct(outside.get("total_return")),
                "OOS 夏普": _lab_num(outside.get("sharpe")),
                "笔数": win.get("trades"),
                "回退默认": "是" if win.get("params_defaulted") else "否",
            })
        st.dataframe(pd.DataFrame(window_rows), hide_index=True, width="stretch")
        st.download_button(
            "⬇️ 导出逐窗明细 CSV",
            data=pd.DataFrame(window_rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="lab_wfa_windows_%s.csv" % str(payload.get("symbol") or "symbol"),
            mime="text/csv",
            key="lab_wfa_windows_csv",
        )
    holdout = payload.get("holdout") or {}
    st.markdown("**Hold-Out 留出法（处女集只用一次）**")
    if str(holdout.get("status")) == "not_configured":
        st.caption("未预留 Hold-Out；可在上方选择留出交易日。")
    elif holdout.get("status") in {"deferred", "locked", "insufficient", "error"}:
        st.info("留出未评分：%s" % (holdout.get("note") or holdout.get("status")))
    elif int(holdout.get("trades") or 0) == 0:
        st.warning("无交易触发，不构成评估证据。")
    elif holdout.get("sharpe") is not None:
        st.caption(
            "区间 %s..%s（%s 根）｜夏普 %s｜总收益 %s｜最大回撤 %s｜成交 %s 笔｜评测时间 %s"
            % (
                holdout.get("start"), holdout.get("end"), holdout.get("bars"),
                _lab_num(holdout.get("sharpe")), _fmt_pct(holdout.get("total_return")),
                _fmt_pct(holdout.get("max_drawdown")), holdout.get("trades"),
                holdout.get("used_at") or "-",
            )
        )
        st.caption("提示：Hold-Out 结果看过一次就失去留出意义，不要据此反复调参。")
    else:
        st.info("Hold-Out 未给出可用结果：%s" % (holdout.get("note") or holdout.get("status")))

    st.divider()
    st.markdown("**把 WFA 结论带去 AI 诊股**")
    st.caption("只带标的、WFA 状态和样本外摘要；不带持仓账本，不自动调用模型，也不等于买卖建议。")
    if st.button("带入 AI 诊股（WFA 摘要）", key="lab_wfa_to_ai"):
        st.session_state["ai_target_symbol"] = str(symbol)
        st.session_state["ai_market_context"] = {
            "symbol": str(symbol),
            "source": "策略实验室 · WFA",
            "run_id": str(payload.get("run_id") or ""),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "strategy": st.session_state.get("lab_wfa_caption") or "",
            "wfa_status": payload.get("status"),
            "wfa_metrics": metrics,
            "wfa_holdout": holdout,
        }
        st.session_state["pending_nav"] = "AI 诊股"
        st.rerun()

AI_DESK_SECTIONS = ("个股与持仓诊断", "全市场诊断")
PORTFOLIO_SECTIONS = ("持仓与流水", "组合配置", "预警规则", "成交对账")
RADAR_SECTIONS = ("策略海选", "历史复盘")
MARKET_SECTIONS = ("市场温度", "实时看盘", "板块轮动")

PAGE_SECTIONS = {
    "AI 诊股": "ai_desk_section",
    "持仓": "portfolio_section",
    "雷达": "radar_section",
    "大盘": "market_section",
    "策略实验室": "lab_view",
}

# V8.1.0: old top-level entries are now sections inside a parent page.  Keep the
# old names as aliases so pending_nav and bookmarked ?page= links still land on
# the right section instead of silently opening the default page.
PAGE_ALIASES = {
    "全市场诊断": ("AI 诊股", "全市场诊断"),
    "组合": ("持仓", "组合配置"),
    "预警": ("持仓", "预警规则"),
    "复盘": ("雷达", "历史复盘"),
    "实时看盘": ("大盘", "实时看盘"),
    "板块": ("大盘", "板块轮动"),
    "全市场海选回测": ("策略实验室", "全市场海选回测"),
}


def _apply_page_alias(name: Optional[str]) -> Optional[str]:
    if not name:
        return name
    target = PAGE_ALIASES.get(str(name))
    if not target:
        return str(name)
    page, section = target
    st.session_state[PAGE_SECTIONS[page]] = section
    return page


def _section_switch(key: str, options: tuple, default: str) -> str:
    """Render a compact page-level view switch and return the active section.

    Segmented control is the primary widget because it reads like tabs without
    executing every branch.  Radio is the fallback for older Streamlit builds.
    Only the selected branch runs, so online sector calls and review maths do
    not load until the user actually opens that section.
    """
    last_views = st.session_state.setdefault("_last_views", {})
    if st.session_state.get(key) not in options:
        previous = last_views.get(key)
        st.session_state[key] = previous if previous in options else default
    try:
        choice = st.segmented_control(
            "视图",
            list(options),
            key=key,
            label_visibility="collapsed",
        )
    except Exception:  # noqa: BLE001 - keep the page usable on older Streamlit
        choice = st.radio(
            "视图",
            list(options),
            key=key,
            horizontal=True,
            label_visibility="collapsed",
        )
    active = str(choice or default)
    last_views[key] = active
    return active


def main() -> None:
    pages = ["AI 诊股", "数据", "持仓", "策略实验室", "雷达", "大盘", "宏观", "股指期货", "风控"]
    # A live session may still hold a removed top-level entry; move it before
    # the radio is created so a hot reload lands on the new parent page.
    if st.session_state.get("nav") in PAGE_ALIASES:
        st.session_state["nav"] = _apply_page_alias(st.session_state.get("nav"))
    requested = str(st.query_params.get("page") or "").strip()
    # Apply bookmarks when opened/changed, not on each widget interaction.
    if st.session_state.get("_opened_page_link") != requested:
        st.session_state["_opened_page_link"] = requested
        initial_page = _apply_page_alias("策略实验室" if requested == "回测" else requested)
        if initial_page in pages:
            st.session_state["nav"] = initial_page
    pending_nav = st.session_state.pop("pending_nav", None)
    if pending_nav == "回测":
        pending_nav = "策略实验室"
    if pending_nav == "AI 诊股" and st.session_state.get("ai_target_symbol"):
        st.session_state["ai_desk_section"] = "个股与持仓诊断"
    pending_nav = _apply_page_alias(pending_nav)
    if pending_nav in pages:
        st.session_state["nav"] = pending_nav
    default_idx = pages.index("数据")
    with st.sidebar:
        st.title("Quant Workbench")
        st.caption("本地研究 · DRY-RUN")
        page = st.radio(
            "工作区",
            pages,
            index=default_idx,
            key="nav",
        )
        st.divider()
        st.caption("版本：%s" % APP_VERSION)
        st.caption("实时快照不进入回测或风控。实盘关闭，不连接券商。")
    st.markdown(
        "<div style='padding:10px 14px;border:1px solid #fdba74;background:#fff7ed;"
        "border-radius:8px;margin-bottom:12px;color:#7c2d12'><b>DRY-RUN</b> · 只用于研究与模拟，不产生实盘委托。</div>",
        unsafe_allow_html=True,
    )
    if runtime_flags.data_source_fallback():
        st.markdown(
            "<div style='padding:12px 14px;border:2px solid #f59e0b;background:#fffbeb;"
            "border-radius:8px;margin-bottom:12px;color:#92400e;font-weight:700'>"
            "⚠️ 当前为全量回退模式：所有外部数据源强制使用 AkShare（免费源），官方接口暂停。</div>",
            unsafe_allow_html=True,
        )
    # Watchlist CSV freshness is irrelevant to live quotes and DuckDB-only views.
    uses_watchlist_cache = (
        page in {"数据", "风控"}
        or (page == "AI 诊股" and st.session_state.get("ai_desk_section") != "全市场诊断")
        or (page == "持仓" and st.session_state.get("portfolio_section", "持仓与流水") == "持仓与流水")
        or (page == "雷达" and st.session_state.get("radar_section", "策略海选") == "策略海选")
    )
    if uses_watchlist_cache:
        _global_data_lag_banner()
    if page == "AI 诊股":
        page_ai_advisor()
    elif page == "数据":
        page_data()
    elif page == "持仓":
        page_portfolio()
    elif page == "策略实验室":
        page_backtest()
    elif page == "雷达":
        page_radar()
    elif page == "大盘":
        page_market()
    elif page == "宏观":
        page_macro()
    elif page == "股指期货":
        page_futures()
    elif page == "风控":
        page_risk()

    st.divider()
    st.caption("Quant Workbench %s · 全程 dry-run · live 开关关闭" % APP_VERSION)


main()
