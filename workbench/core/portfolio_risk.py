# -*- coding: utf-8 -*-
"""V6.0 组合级风控：行业集中度 / 总仓位 / 单日亏损熔断。

纯函数、只读、JSON-safe，供界面直接渲染：

* 行业集中度：单一行业持仓市值 / 持仓总市值，默认上限 40%；
* 总仓位：持仓总市值 / 账户总资金（缺失时退回总资产），默认上限 80%；
* 单日亏损熔断：当日亏损 / 账户总资金，默认上限 2%。

行业标签按 labels.sector_name 的顺序解析：DuckDB ticker_meta ->
config/symbol_sector.json -> sector_universe.json -> 未分类。本模块不读行情、
不联网、不写台账、不生成订单；返回值只含 JSON 原生类型。

阈值都按 0~1 的比例返回（40% -> 0.40）；limits 覆盖值大于 1 时按百分数解释
（40 -> 0.40）。主入口 evaluate_portfolio 接收 portfolio.mark_to_market 的持仓
行；evaluate 直接接收整份估值 dict。
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

UNCLASSIFIED = "未分类"
SECTOR_LIMIT = 0.40
POSITION_LIMIT = 0.80
DAILY_LOSS_LIMIT = 0.02
DEFAULT_LIMITS = {
    "sector_pct": SECTOR_LIMIT,
    "position_pct": POSITION_LIMIT,
    "daily_loss_pct": DAILY_LOSS_LIMIT,
}
SAFETY = "仅本地只读计算；不生成订单、不改台账；实盘开关保持关闭。"
EPS = 1e-12


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: Any, ndigits: int = 6) -> Optional[float]:
    number = _finite(value)
    return None if number is None else round(number, ndigits)


def _ratio(value: Any, fallback: float) -> float:
    """Parse one limit; values above 1 are read as percent (40 -> 0.40)."""
    number = _finite(value)
    if number is None or number < 0:
        return float(fallback)
    if number > 1.0:
        number = number / 100.0
    return number


def resolve_limits(limits: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """Normalise the three thresholds into 0~1 ratios."""
    raw = dict(limits or {})
    return {
        "sector_pct": _ratio(raw.get("sector_pct", SECTOR_LIMIT), SECTOR_LIMIT),
        "position_pct": _ratio(raw.get("position_pct", POSITION_LIMIT), POSITION_LIMIT),
        "daily_loss_pct": _ratio(raw.get("daily_loss_pct", DAILY_LOSS_LIMIT), DAILY_LOSS_LIMIT),
    }


def _default_sector_lookup(symbol: str) -> str:
    try:
        from workbench.core import labels
        return str(labels.sector_name(symbol) or "").strip()
    except Exception:
        return ""


def resolve_sector(row: Dict[str, Any], sector_lookup: Any = None) -> str:
    """Sector for one holding row; explicit label wins, then lookup, then 未分类."""
    if isinstance(row, dict):
        for key in ("sector", "market_sector", "display_sector", "industry"):
            text = str(row.get(key) or "").strip()
            if text:
                return text
        symbol = str(row.get("symbol") or "").strip()
    else:
        symbol = ""
    if not symbol:
        return UNCLASSIFIED
    lookup = sector_lookup or _default_sector_lookup
    try:
        text = str(lookup(symbol) or "").strip()
    except Exception:
        text = ""
    return text or UNCLASSIFIED


def _normalise_rows(
    rows: Sequence[Dict[str, Any]], sector_lookup: Any = None
) -> List[Dict[str, Any]]:
    holdings: List[Dict[str, Any]] = []
    for raw in rows or []:
        if not isinstance(raw, dict):
            continue
        symbol = str(raw.get("symbol") or "").strip()
        if not symbol:
            continue
        value = _finite(raw.get("market_value"))
        if value is None:
            price = _finite(raw.get("price"))
            shares = _finite(raw.get("shares"))
            if price is not None and shares is not None:
                value = price * shares
        if value is None or value < 0:
            value = 0.0
        day_pnl = _finite(raw.get("day_pnl"))
        if day_pnl is None:
            day_pnl = _finite(raw.get("today_pnl"))
        holdings.append({
            "symbol": symbol,
            "name": str(raw.get("name") or symbol),
            "sector": resolve_sector(raw, sector_lookup),
            "market_value": value,
            "day_pnl": day_pnl,
        })
    return holdings


def _pct_text(value: Any, prefix: Optional[str] = None) -> str:
    number = _finite(value)
    if number is None:
        return "—"
    text = "%.2f%%" % (number * 100.0)
    return "%s %s" % (prefix, text) if prefix else text


def _evaluate(
    rows: Sequence[Dict[str, Any]],
    *,
    total_assets: Any = None,
    total_capital: Any = None,
    market_value: Any = None,
    today_pnl: Any = None,
    sector_lookup: Any = None,
    limits: Optional[Dict[str, Any]] = None,
    as_of: Any = None,
) -> Dict[str, Any]:
    thresholds = resolve_limits(limits)
    holdings = _normalise_rows(rows, sector_lookup)

    computed_value = sum(item["market_value"] for item in holdings)
    given_value = _finite(market_value)
    holdings_value = given_value if given_value is not None else computed_value
    if holdings_value < 0:
        holdings_value = 0.0

    capital = _finite(total_capital)
    capital_source: Optional[str] = "total_capital"
    if capital is None or capital <= 0:
        capital = _finite(total_assets)
        if capital is not None and capital > 0:
            capital_source = "total_assets"
        else:
            capital = None
            capital_source = None

    # --- 行业集中度 -----------------------------------------------------
    buckets: Dict[str, Dict[str, Any]] = {}
    for item in holdings:
        if item["market_value"] <= 0:
            continue
        bucket = buckets.setdefault(item["sector"], {
            "sector": item["sector"],
            "market_value": 0.0,
            "symbols": [],
            "unclassified": item["sector"] == UNCLASSIFIED,
        })
        bucket["market_value"] += item["market_value"]
        bucket["symbols"].append(item["symbol"])

    sectors: List[Dict[str, Any]] = []
    for sector, bucket in buckets.items():
        share = bucket["market_value"] / holdings_value if holdings_value > 0 else None
        sectors.append({
            "sector": sector,
            "market_value": _round(bucket["market_value"], 2),
            "pct": _round(share, 6),
            "count": len(bucket["symbols"]),
            "symbols": list(bucket["symbols"]),
            "unclassified": bool(bucket["unclassified"]),
        })
    sectors.sort(key=lambda item: (-(item["market_value"] or 0.0), item["sector"]))

    top = sectors[0] if sectors else None
    top_share = _finite(top["pct"]) if top else None
    sector_limit = thresholds["sector_pct"]
    sector_red = bool(top_share is not None and top_share > sector_limit + EPS)
    classified_value = sum(
        bucket["market_value"] for bucket in buckets.values()
        if bucket["sector"] != UNCLASSIFIED
    )
    coverage = classified_value / holdings_value if holdings_value > 0 else None

    # --- 总仓位 ---------------------------------------------------------
    position_pct = holdings_value / capital if capital else None
    position_red = bool(
        position_pct is not None and position_pct > thresholds["position_pct"] + EPS
    )

    # --- 单日亏损熔断 ---------------------------------------------------
    pnl = _finite(today_pnl)
    pnl_derived = False
    covered = 0
    if pnl is None:
        total = 0.0
        for item in holdings:
            if item["day_pnl"] is not None:
                total += item["day_pnl"]
                covered += 1
        if covered:
            pnl = total
            pnl_derived = True
    loss = -pnl if pnl is not None and pnl < 0 else 0.0
    loss_pct = loss / capital if (capital and pnl is not None) else None
    daily_red = bool(
        loss_pct is not None and loss_pct > thresholds["daily_loss_pct"] + EPS
    )

    # --- 告警 -----------------------------------------------------------
    alerts: List[Dict[str, Any]] = []
    if not holdings:
        alerts.append({
            "code": "no_positions",
            "level": "info",
            "metric": "portfolio",
            "value": None,
            "limit": None,
            "message": "当前没有持仓，三项组合风控指标均为 0。",
        })

    if sector_red and top:
        if top["unclassified"]:
            message = (
                "行业集中度：未分类持仓占 %.2f%%，超过上限 %.0f%%；"
                "行业数据缺失，请先补全行业标签。"
                % (top_share * 100.0, sector_limit * 100.0)
            )
        else:
            message = (
                "行业集中度：%s 占持仓市值 %.2f%%，超过上限 %.0f%%，"
                "建议分散到其他行业。"
                % (top["sector"], top_share * 100.0, sector_limit * 100.0)
            )
        alerts.append({
            "code": "industry_concentration",
            "level": "red",
            "metric": "industry_concentration",
            "value": _round(top_share, 6),
            "limit": sector_limit,
            "sector": top["sector"],
            "unclassified": bool(top["unclassified"]),
            "symbols": list(top["symbols"]),
            "message": message,
        })

    if position_red:
        alerts.append({
            "code": "position_limit",
            "level": "red",
            "metric": "position_pct",
            "value": _round(position_pct, 6),
            "limit": thresholds["position_pct"],
            "message": (
                "总仓位 %.2f%%，超过上限 %.0f%%（持仓市值 %.2f / 总资金 %.2f），"
                "建议降低仓位。"
                % (
                    position_pct * 100.0,
                    thresholds["position_pct"] * 100.0,
                    holdings_value,
                    capital,
                )
            ),
        })

    if daily_red:
        alerts.append({
            "code": "daily_loss_limit",
            "level": "red",
            "metric": "daily_loss_pct",
            "value": _round(loss_pct, 6),
            "limit": thresholds["daily_loss_pct"],
            "message": (
                "单日亏损 %.2f%%，触发 %.0f%% 熔断（当日亏损 %.2f / 总资金 %.2f），"
                "建议暂停开仓并复核。"
                % (
                    loss_pct * 100.0,
                    thresholds["daily_loss_pct"] * 100.0,
                    loss,
                    capital,
                )
            ),
        })

    if capital is None:
        alerts.append({
            "code": "capital_missing",
            "level": "warn",
            "metric": "position_pct",
            "value": None,
            "limit": thresholds["position_pct"],
            "message": "未填写账户总资金/总资产，总仓位与单日亏损熔断无法计算。",
        })
    if pnl is None:
        alerts.append({
            "code": "today_pnl_missing",
            "level": "warn",
            "metric": "daily_loss_pct",
            "value": None,
            "limit": thresholds["daily_loss_pct"],
            "message": "缺少当日盈亏数据，单日亏损熔断无法计算。",
        })
    elif pnl_derived and covered < len([h for h in holdings if h["market_value"] > 0]):
        alerts.append({
            "code": "today_pnl_partial",
            "level": "warn",
            "metric": "daily_loss_pct",
            "value": _round(pnl, 2),
            "limit": thresholds["daily_loss_pct"],
            "message": "仅 %d 只持仓有当日盈亏，单日亏损熔断可能被低估。" % covered,
        })
    if top and top["unclassified"] and not sector_red:
        alerts.append({
            "code": "industry_unclassified",
            "level": "warn",
            "metric": "industry_concentration",
            "value": _round(top_share, 6),
            "limit": sector_limit,
            "message": (
                "未分类持仓占 %.2f%%，建议补全行业标签以准确评估集中度。"
                % (top_share * 100.0)
            ),
        })

    red_count = sum(1 for alert in alerts if alert["level"] == "red")
    warning_count = sum(1 for alert in alerts if alert["level"] == "warn")
    ok = red_count == 0

    metrics: Dict[str, Any] = {
        "industry_concentration": _round(top_share, 6),
        "position_pct": _round(position_pct, 6),
        "daily_loss_pct": _round(loss_pct, 6),
        "total_market_value": _round(holdings_value, 2),
        "top_sector": top["sector"] if top else None,
        "industry_count": len(sectors),
        "classified_coverage": _round(coverage, 6),
        "today_pnl": _round(pnl, 2),
        "today_pnl_derived": pnl_derived,
        "total_capital": _round(capital, 2),
        "capital_source": capital_source,
        "sector_limit": sector_limit,
        "position_limit": thresholds["position_pct"],
        "daily_loss_limit": thresholds["daily_loss_pct"],
        "sector_concentration": {
            "label": "行业集中度",
            "limit": sector_limit,
            "top_sector": top["sector"] if top else None,
            "top_pct": _round(top_share, 6),
            "breached": sector_red,
            "unclassified": bool(top["unclassified"]) if top else False,
            "industry_count": len(sectors),
            "coverage": _round(coverage, 6),
            "display": _pct_text(top_share, top["sector"] if top else None),
        },
        "total_position": {
            "label": "总仓位",
            "limit": thresholds["position_pct"],
            "market_value": _round(holdings_value, 2),
            "total_capital": _round(capital, 2),
            "capital_source": capital_source,
            "breached": position_red,
            "display": _pct_text(position_pct),
        },
        "daily_loss": {
            "label": "单日亏损熔断",
            "limit": thresholds["daily_loss_pct"],
            "today_pnl": _round(pnl, 2),
            "loss": _round(loss, 2) if pnl is not None else None,
            "loss_pct": _round(loss_pct, 6),
            "available": bool(pnl is not None and capital),
            "derived_from_positions": pnl_derived,
            "breached": daily_red,
            "display": _pct_text(loss_pct),
        },
    }

    holdings_out: List[Dict[str, Any]] = []
    for item in holdings:
        share = item["market_value"] / holdings_value if holdings_value > 0 else None
        holdings_out.append({
            "symbol": item["symbol"],
            "name": item["name"],
            "sector": item["sector"],
            "market_value": _round(item["market_value"], 2),
            "pct": _round(share, 6),
            "day_pnl": _round(item["day_pnl"], 2),
        })
    holdings_out.sort(key=lambda item: (-(item["market_value"] or 0.0), item["symbol"]))

    return {
        "as_of": None if as_of is None else str(as_of),
        "ok": ok,
        "verdict": "PASS" if ok else "BLOCK",
        "metrics": metrics,
        "alerts": alerts,
        "sectors": sectors,
        "holdings": holdings_out,
        "limits": thresholds,
        "red_count": red_count,
        "warning_count": warning_count,
        "safety": SAFETY,
        "generated_at": _now_iso(),
    }


def evaluate_portfolio(
    rows: Sequence[Dict[str, Any]],
    *,
    total_assets: Any = None,
    total_capital: Any = None,
    today_pnl: Any = None,
    sector_lookup: Any = None,
    limits: Optional[Dict[str, Any]] = None,
    as_of: Any = None,
) -> Dict[str, Any]:
    """Evaluate portfolio-level risk from mark_to_market holding rows.

    rows is portfolio.mark_to_market(...)["positions"] (symbol / name /
    market_value / day_pnl or today_pnl). metrics always carries the four flat
    keys industry_concentration / position_pct / daily_loss_pct /
    total_market_value (ratios in 0~1), plus detailed Chinese-friendly blocks.
    ok is True only when no alert has level="red".
    """
    return _evaluate(
        rows,
        total_assets=total_assets,
        total_capital=total_capital,
        market_value=None,
        today_pnl=today_pnl,
        sector_lookup=sector_lookup,
        limits=limits,
        as_of=as_of,
    )


def evaluate_positions(
    positions: Sequence[Dict[str, Any]],
    *,
    total_capital: Any = None,
    market_value: Any = None,
    today_pnl: Any = None,
    total_assets: Any = None,
    sector_lookup: Any = None,
    limits: Optional[Dict[str, Any]] = None,
    as_of: Any = None,
) -> Dict[str, Any]:
    """Same shape as evaluate_portfolio but accepts an explicit 总市值."""
    return _evaluate(
        positions,
        total_assets=total_assets,
        total_capital=total_capital,
        market_value=market_value,
        today_pnl=today_pnl,
        sector_lookup=sector_lookup,
        limits=limits,
        as_of=as_of,
    )


def evaluate(
    valuation: Dict[str, Any],
    *,
    sector_lookup: Any = None,
    limits: Optional[Dict[str, Any]] = None,
    as_of: Any = None,
) -> Dict[str, Any]:
    """Adapter for a whole portfolio.mark_to_market valuation dict."""
    if not isinstance(valuation, dict):
        raise TypeError("valuation 必须是 dict")
    return _evaluate(
        valuation.get("positions") or [],
        total_assets=valuation.get("total_assets"),
        total_capital=valuation.get("total_capital"),
        market_value=valuation.get("market_value"),
        today_pnl=valuation.get("today_pnl"),
        sector_lookup=sector_lookup,
        limits=limits,
        as_of=as_of if as_of is not None else valuation.get("as_of"),
    )
