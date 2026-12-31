# -*- coding: utf-8 -*-
"""Six-dimensional market intelligence for the AI prompt and the UI.

This module is a thin, failure-isolated adapter over the Fuyao API client plus
the DuckDB warehouse.  It never raises out of a public collector: every
upstream failure becomes an errors entry and the affected panel is rendered as
missing instead of crashing the page.

No order, no broker, no write: this is read-only research context.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import financial_deep, hithink_api, market_dump  # noqa: E402
from workbench.core.research_clock import ResearchClock, provider_datetime, research_clock  # noqa: E402


def _ms_date(value: Any) -> Optional[str]:
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return None
    if ms <= 0:
        return None
    try:
        return datetime.utcfromtimestamp(ms / 1000.0).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _code6(value: Any) -> str:
    text = str(value or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    return text.zfill(6) if text.isdigit() else text


def _safe(errors: List[Dict[str, Any]], section: str, fn: Any, default: Any) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - isolation is the point
        errors.append({"section": section, "error": str(exc)})
        return default


def _fetch_news_akshare(code: str, size: int = 10) -> List[Dict[str, Any]]:
    """Fetch stock news from AkShare (free source), normalised to the hithink shape."""
    import akshare as ak  # local import keeps the module import cheap

    frame = ak.stock_news_em(symbol=code)
    rows: List[Dict[str, Any]] = []
    for raw in frame.to_dict("records")[: max(1, int(size))]:
        rows.append({
            "title": str(raw.get("新闻标题") or "").strip(),
            "source": str(raw.get("文章来源") or "东方财富").strip(),
            "publish_time": str(raw.get("发布时间") or "").strip(),
            "publish_time_ms": None,
            "url": str(raw.get("新闻链接") or "").strip(),
            "data_source": "AkShare",
        })
    return [row for row in rows if row.get("title")]


def _collect_news(
    code: str, api: Any, errors: List[Dict[str, Any]], size: int = 10
) -> List[Dict[str, Any]]:
    """AkShare-first news; the original official client remains the fallback.

    Tests and alternate API adapters keep their deterministic injected client.
    The production path (api is the real hithink module) uses AkShare because
    the official finance API does not cover news/announcements reliably.
    """
    if api is hithink_api:
        try:
            rows = _fetch_news_akshare(code, size)
            if rows:
                return rows
            errors.append({"section": "news", "error": "AkShare 个股新闻返回空"})
        except Exception as exc:  # noqa: BLE001 - fall back to official client
            errors.append({"section": "news", "error": "AkShare 个股新闻失败：%s" % exc})
    return _safe(errors, "stock_news", lambda: api.stock_news(code, size), [])


def _seal_fraction(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    if out > 1.0:
        out = out / 100.0
    return max(0.0, min(1.0, out))


def _max_board(stats: Dict[str, Any]) -> Optional[int]:
    values: List[int] = []
    for key in (stats.get("exact_board_counts") or {}).keys():
        try:
            values.append(int(key))
        except (TypeError, ValueError):
            continue
    if not values:
        try:
            values.append(int(stats.get("max_board")))
        except (TypeError, ValueError):
            pass
    return max(values) if values else None


def sentiment_of(stats: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Turn limit-up statistics into the three-state market regime label."""
    stats = stats or {}
    seal = _seal_fraction(stats.get("seal_rate"))
    top = _max_board(stats)
    limit_up = stats.get("limit_up_count")
    touch = stats.get("touch_count")
    break_count = stats.get("break_count")
    if seal is None and top is None and limit_up is None:
        return {
            "available": False,
            "label": "数据缺失",
            "score": None,
            "seal_rate": None,
            "max_board": None,
            "limit_up_count": None,
            "break_count": None,
            "touch_count": None,
            "ladder": [],
            "reason": "涨停统计接口无数据",
        }
    if seal is not None and top is not None and seal >= 0.70 and top >= 3:
        label = "🔥 主升浪"
    elif (seal is not None and seal < 0.40) or (top is not None and top <= 1):
        label = "❄️ 退潮"
    else:
        label = "🌤️ 震荡"
    score_parts = []
    if seal is not None:
        score_parts.append(seal * 60.0)
    if top is not None:
        score_parts.append(min(top, 6) / 6.0 * 25.0)
    if isinstance(limit_up, int):
        score_parts.append(min(limit_up, 100) / 100.0 * 15.0)
    score = int(round(sum(score_parts))) if score_parts else None
    ladder = []
    # The API returns English keys in board_counts (one/two/three/four/five_plus)
    # while exact_board_counts uses numeric strings.  Accept both spellings so the
    # real ladder is never silently empty.
    aliases = {
        "1": ("1", "one", "1板"),
        "2": ("2", "two", "2板"),
        "3": ("3", "three", "3板"),
        "4": ("4", "four", "4板"),
        "5+": ("5+", "five_plus", "fivePlus", "5板", "5板及以上"),
    }
    board_counts = stats.get("board_counts") or {}
    exact_counts = stats.get("exact_board_counts") or {}
    has_counts = bool(board_counts or exact_counts)
    for board_label, keys in aliases.items():
        raw = None
        for key in keys:
            if key in board_counts:
                raw = board_counts.get(key)
                break
        if raw is None:
            for key in keys:
                if key in exact_counts:
                    raw = exact_counts.get(key)
                    break
        if raw is not None:
            ladder.append({"board": board_label, "count": raw})
        elif has_counts:
            # Keep the ladder shape stable: a missing rung means zero stocks,
            # not that the rung does not exist.
            ladder.append({"board": board_label, "count": 0})
    return {
        "available": True,
        "label": label,
        "score": score,
        "seal_rate": seal,
        "max_board": top,
        "limit_up_count": limit_up,
        "break_count": break_count,
        "touch_count": touch,
        "ladder": ladder,
        "reason": "封板率 %.1f%%，最高 %s 连板"
        % ((seal or 0.0) * 100.0, top if top is not None else "缺失"),
    }


def dragon_map(board: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Map six-digit code to the normalised dragon-tiger row."""
    result: Dict[str, Dict[str, Any]] = {}
    if not isinstance(board, dict):
        return result
    for row in board.get("stock_items") or []:
        if not isinstance(row, dict):
            continue
        code = _code6(row.get("ticker") or row.get("thscode"))
        if not code:
            continue
        result[code] = {
            "name": row.get("name"),
            "thscode": row.get("thscode"),
            "change": row.get("change"),
            "net_value": row.get("net_value"),
            "net_rate": row.get("net_rate"),
            "org_net_value": row.get("org_net_value"),
            "org_net_rate": row.get("org_net_rate"),
            "hot_money_net_value": row.get("hot_money_net_value"),
            "buy_value": row.get("buy_value"),
            "sell_value": row.get("sell_value"),
            "limit_reason": row.get("limit_reason"),
            "range_days": row.get("range_days"),
        }
    return result


def collect_market_intel(
    as_of: Optional[str] = None,
    *,
    api: Any = hithink_api,
    radar_result: Optional[Dict[str, Any]] = None,
    concept_loader: Optional[Any] = None,
    include_hot: bool = True,
    include_dragon: bool = True,
    include_pools: bool = False,
) -> Dict[str, Any]:
    """Collect market sentiment, heat, dragon-tiger and concept strength."""
    errors: List[Dict[str, Any]] = []
    day = as_of
    if not day:
        try:
            day = market_dump.latest_trade_date()
        except Exception as exc:
            errors.append({"section": "trade_date", "error": str(exc)})
    stats: Dict[str, Any] = {}
    if day:
        stats = _safe(errors, "limit_up_statistics", lambda: api.limit_up_statistics(day), {})
    else:
        errors.append({"section": "trade_date", "error": "本地数据库没有交易日"})

    hot = _safe(errors, "hot_stock_list", lambda: api.hot_stock_list("day", 10), []) if include_hot else []
    sky = _safe(errors, "skyrocket_list", lambda: api.skyrocket_list("day", 10), []) if include_hot else []
    board = _safe(errors, "dragon_tiger", lambda: api.dragon_tiger_list(day, "all"), {}) if include_dragon else {}
    pools: Dict[str, Any] = {}
    if include_pools and day:
        pools["limit_up"] = _safe(
            errors, "limit_up_pool", lambda: api.limit_up_pool(day, 200), []
        )
        pools["limit_break"] = _safe(
            errors, "limit_break_pool", lambda: api.limit_break_pool(day, 200), []
        )

    concepts = list((radar_result or {}).get("concept_strength") or [])
    warnings: List[str] = []
    if not concepts and concept_loader is not None and day:
        try:
            loaded = concept_loader(day)
            if isinstance(loaded, tuple):
                concepts = list(loaded[0] or [])
                warnings.extend(str(x) for x in (loaded[1] or []))
            else:
                concepts = list(loaded or [])
        except Exception as exc:  # noqa: BLE001 - fallback is best-effort
            errors.append({"section": "concept_strength", "error": str(exc)})
    return {
        "as_of": str(day or ""),
        "trade_date": str((stats or {}).get("trade_date") or day or ""),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sentiment": sentiment_of(stats),
        "stats": stats,
        "hot": hot,
        "skyrocket": sky,
        "dragon": {
            "trade_date": (board or {}).get("trade_date") or day,
            "count": (board or {}).get("count"),
            "stock_count": (board or {}).get("stock_count"),
            "rows": dragon_map(board),
            "board": board,
        },
        "concept_strength": concepts,
        "concept_warnings": warnings,
        "pools": pools,
        "errors": errors,
    }


EVENT_KEYWORDS = ("解禁", "减持", "定增", "问询函")


def _news_day(row: Dict[str, Any]) -> str:
    day = _ms_date(row.get("publish_time_ms"))
    if day:
        return day
    text = str(row.get("publish_time") or "").strip()[:10]
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return ""


def _news_publication(row: Dict[str, Any]) -> Optional[datetime]:
    stamps = [provider_datetime(row.get(key)) for key in ("publish_time_ms", "publish_time") if row.get(key)]
    return max(stamps) if stamps and all(stamps) else None


def eligible_news(news: Sequence[Dict[str, Any]], clock: ResearchClock) -> List[Dict[str, Any]]:
    if not clock.historical:
        return list(news or [])
    return [row for row in news or [] if isinstance(row, dict) and clock.available(_news_publication(row))]


def extract_events(
    news: Sequence[Dict[str, Any]], as_of: Optional[str], days: int = 30
) -> List[Dict[str, Any]]:
    """Match 解禁/减持/定增/问询函 in the last N days, newest first."""
    end_text = str(as_of or date.today().isoformat())[:10]
    try:
        end = date.fromisoformat(end_text)
    except ValueError:
        end = date.today()
    start = (end - timedelta(days=int(days))).isoformat()
    clock = research_clock(as_of)
    out: List[Dict[str, Any]] = []
    for row in eligible_news(news, clock):
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "")
        matched = [word for word in EVENT_KEYWORDS if word in title]
        if not matched:
            continue
        publication = _news_publication(row) if clock.historical else None
        day = publication.date().isoformat() if publication is not None else _news_day(row)
        if day and not (start <= day <= end_text):
            continue
        out.append(
            {
                "date": day or "日期缺失",
                "title": title,
                "source": str(row.get("source") or "未知来源"),
                "keywords": matched,
                "url": row.get("url"),
            }
        )
    out.sort(key=lambda r: str(r.get("date") or ""), reverse=True)
    return out


def _statement_tuple(
    code: str, as_of: Optional[str], api: Any, errors: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Latest annual/quarterly statements published on or before as_of."""
    clock = research_clock(as_of)
    cutoff = (clock.as_of or clock.now.date()).isoformat()
    out: Dict[str, Any] = {}
    specs = (
        ("income", "income_statements"),
        ("balance", "balance_sheets"),
        ("cash", "cash_flow_statements"),
    )
    for key, attr in specs:
        fn = getattr(api, attr, None)
        if fn is None:
            continue
        try:
            rows = fn(code, period="quarterly", limit=8)
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "financials:%s" % key, "error": str(exc)})
            continue
        usable = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            period = financial_deep._day(financial_deep._get(row, "period_end_ms", "period_end", "end_date", "report_date"))
            publication = financial_deep._disclosure(row)
            if period is None or period > cutoff or not financial_deep._publication_usable(publication, clock):
                continue
            if publication and publication.date().isoformat() < period:
                continue
            usable.append((period, publication.isoformat() if publication else "", row, publication))
        if usable:
            period, _, row, publication = max(usable, key=lambda item: item[:2])
            out[key] = row
            out[key + "_period_end"] = period
            out[key + "_date"] = publication.date().isoformat() if publication else None
            out[key + "_published_at"] = publication.isoformat() if publication else None
    return out


def _absolute_financial(
    code: str, as_of: Optional[str], api: Any, errors: List[Dict[str, Any]]
) -> Dict[str, Any]:
    bundle = _statement_tuple(code, as_of, api, errors)
    income = bundle.get("income") or {}
    balance = bundle.get("balance") or {}
    cash = bundle.get("cash") or {}
    try:
        assets = float(balance.get("assets_total"))
    except (TypeError, ValueError):
        assets = None
    try:
        debt = float(balance.get("total_debt"))
    except (TypeError, ValueError):
        debt = None
    debt_ratio = (debt / assets) if (assets and debt is not None) else None
    return {
        "income": income,
        "balance": balance,
        "cash": cash,
        "income_date": bundle.get("income_date"),
        "balance_date": bundle.get("balance_date"),
        "cash_date": bundle.get("cash_date"),
        **{key: bundle[key] for key in bundle if key.endswith(("_period_end", "_published_at"))},
        "parent_holder_net_profit": income.get("parent_holder_net_profit"),
        "act_cash_flow_net": cash.get("act_cash_flow_net"),
        "assets_total": assets,
        "total_debt": debt,
        "debt_ratio": debt_ratio,
        "deducted_net_profit_status": "NOT_PROVIDED",
        "deducted_net_profit_note": "官方接口只提供扣非加权 ROE，未提供扣非净利润绝对值；不得用归母净利润冒充。",
    }


def _report_candidates(as_of: Optional[str]) -> List[str]:
    """Recent report periods, newest first; the API's 5003 falls through."""
    text = str(as_of or date.today().isoformat())
    try:
        year = int(text[:4])
    except (TypeError, ValueError):
        year = date.today().year
    return ["%d-3" % year, "%d-2" % year, "%d-1" % year, "%d-4" % (year - 1)]


def eligible_financial_ratios(data: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    if not clock.historical:
        return data
    raw = data.get("raw")
    publication = max((stamp for stamp in (financial_deep._disclosure(data),
                      financial_deep._disclosure(raw) if isinstance(raw, dict) else None)
                      if stamp is not None), default=None)
    return data if clock.available(publication) else {}


def _financial_bundle(
    code: str,
    as_of: Optional[str],
    api: Any,
    errors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    for report in _report_candidates(as_of):
        try:
            data = api.financial_indicators(code, report)
        except Exception as exc:  # noqa: BLE001
            errors.append({"section": "financials:%s" % report, "error": str(exc)})
            continue
        data = eligible_financial_ratios(data, research_clock(as_of))
        if data and (
            data.get("roe") is not None
            or data.get("net_profit_yoy") is not None
            or data.get("revenue_yoy") is not None
        ):
            return data
    return {}


def stock_intel(
    symbol: Any,
    as_of: Optional[str] = None,
    *,
    api: Any = hithink_api,
    market: Optional[Dict[str, Any]] = None,
    report: Optional[str] = None,
) -> Dict[str, Any]:
    """Six-dimensional stock context; missing pieces stay None/[]."""
    clock = research_clock(as_of)
    errors: List[Dict[str, Any]] = []
    code = _code6(symbol)
    try:
        thscode = api.to_thscode(code)
    except Exception:
        thscode = str(symbol)
    concepts: List[Dict[str, Any]] = []
    sector_status = "HISTORY_UNAVAILABLE" if clock.historical else "SECTOR_EMPTY"
    if code and not clock.historical:
        try:
            raw = api.concepts_for_stocks([code])
        except Exception as exc:  # noqa: BLE001 - explicit enum, never a crash
            errors.append({"section": "concepts_for_stocks", "error": str(exc)})
            sector_status = "API_FAILED"
            raw = {}
        concepts = list(raw.get(code) or []) if isinstance(raw, dict) else []
        if concepts:
            sector_status = "OK"
        elif sector_status != "API_FAILED":
            sector_status = "SECTOR_EMPTY"

    dragon = {}
    dragon_status = "NOT_ON_BOARD"
    if code:
        try:
            raw6 = api.recent_dragon_tiger_for([code], 3, as_of=as_of)
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            errors.append({"section": "recent_dragon_tiger_for", "error": message})
            lowered = message.lower()
            dragon_status = (
                "API_NO_PERMISSION"
                if ("permission" in lowered or "2003" in lowered or "权限" in message)
                else "API_FAILED"
            )
            raw6 = {}
        dragon = dict(raw6.get(code) or {}) if isinstance(raw6, dict) else {}
        if dragon:
            dragon_status = "ON_BOARD" if dragon.get("on_board") else "NOT_ON_BOARD"
        elif dragon_status != "API_NO_PERMISSION":
            dragon_status = "API_FAILED" if raw6 == {} else "NOT_ON_BOARD"

    anomaly = {}
    anomaly_status = "HISTORY_UNAVAILABLE" if clock.historical else "EMPTY"
    if code and not clock.historical:
        error_count = len(errors)
        raw_anom = _safe(errors, "anomaly_analysis", lambda: api.anomaly_analysis([code]), {})
        anomaly = dict(raw_anom.get(code) or {}) if isinstance(raw_anom, dict) else {}
        if any(row.get("section") == "anomaly_analysis" for row in errors[error_count:]):
            anomaly_status = "API_FAILED"
        elif anomaly:
            anomaly_status = "OK"

    valuation = {}
    if code and not clock.historical:
        raw_val = _safe(errors, "valuation_snapshot", lambda: api.valuation_snapshot([code]), {})
        valuation = dict(raw_val.get(code) or {}) if isinstance(raw_val, dict) else {}

    pe_history: Dict[str, Any] = {}
    if code and not clock.historical and hasattr(api, "income_statements") and hasattr(api, "valuation_snapshot"):
        try:
            from workbench.core import pe_history as pe_history_mod
            pe_history = pe_history_mod.build_pe_history(code, as_of=as_of, api=api)
        except Exception as exc:  # noqa: BLE001 - must never break the prompt
            pe_history = {"ok": False, "status": "API_FAILED", "reason": str(exc)}

    if report:
        financial = eligible_financial_ratios(
            _safe(errors, "financial_indicators", lambda: api.financial_indicators(code, report), {}), clock,
        )
    else:
        financial = _financial_bundle(code, as_of, api, errors)

    news = eligible_news(_collect_news(code, api, errors, 10), clock) if code else []
    event_calendar = extract_events(news, as_of, days=30)
    financial_absolute = (
        _absolute_financial(code, as_of, api, errors)
        if code and hasattr(api, "income_statements")
        else {}
    )

    strength = {}
    if market:
        for row in market.get("concept_strength") or []:
            if isinstance(row, dict) and row.get("thscode"):
                strength[str(row["thscode"])] = row
    has_strength = bool(strength)
    concept_items = []
    for item in concepts:
        if not isinstance(item, dict):
            continue
        stat = strength.get(str(item.get("thscode") or "")) or {}
        concept_items.append(
            {
                "thscode": item.get("thscode"),
                "name": item.get("name") or item.get("thscode"),
                # A concept absent from a successful scan genuinely has zero
                # strong/limit-up members today.  If the scan itself is
                # missing, keep None so the prompt shows "data missing".
                "strong_count": int(stat.get("strong_count") or 0) if has_strength else None,
                "limit_up_count": int(stat.get("limit_up_count") or 0) if has_strength else None,
            }
        )
    concept_items.sort(
        key=lambda row: (
            row.get("limit_up_count") or 0,
            row.get("strong_count") or 0,
            str(row.get("name") or ""),
        ),
        reverse=True,
    )
    return {
        "as_of": str(as_of or ""),
        "code": code,
        "thscode": thscode,
        "concepts": concept_items,
        "sector_status": sector_status,
        "dragon": dragon,
        "dragon_status": dragon_status,
        "anomaly": anomaly,
        "anomaly_status": anomaly_status,
        "valuation": valuation,
        "pe_history": pe_history,
        "financial": financial,
        "financial_absolute": financial_absolute,
        "news": news,
        "news_source": "AkShare" if any(row.get("data_source") == "AkShare" for row in news) else ("hithink" if news else "none"),
        "event_calendar": event_calendar,
        "errors": errors,
    }


def collect_ai_intel(
    symbol: Any,
    as_of: Optional[str] = None,
    *,
    api: Any = hithink_api,
    radar_result: Optional[Dict[str, Any]] = None,
    market: Optional[Dict[str, Any]] = None,
    report: Optional[str] = None,
    concept_loader: Optional[Any] = None,
) -> Dict[str, Any]:
    """Market + stock intelligence bundle consumed by ai_prompt_builder."""
    errors: List[Dict[str, Any]] = []
    if market is None:
        market = collect_market_intel(
            as_of, api=api, radar_result=radar_result, concept_loader=concept_loader
        )
    stock = stock_intel(symbol, as_of, api=api, market=market, report=report)
    errors.extend(market.get("errors") or [])
    errors.extend(stock.get("errors") or [])
    return {
        "as_of": str(as_of or market.get("as_of") or ""),
        "market": market,
        "stock": stock,
        "errors": errors,
    }
