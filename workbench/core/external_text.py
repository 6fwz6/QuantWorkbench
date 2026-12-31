# -*- coding: utf-8 -*-
"""External news text helpers for V6.8.

Two jobs only:

1. extract 营业收入 / 归母净利润 / 经营现金流 numbers from *news titles* and
   compare them with the official financial snapshot. No number is invented:
   if the regex does not match, the field is skipped.
2. collect long-term business clues (second curve, capacity, orders ...) for a
   read-only "长期逻辑拼图" section. These clues never feed trading signals.

Pure standard library, no network.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

FIELD_REVENUE = "revenue"
FIELD_NET_PROFIT = "net_profit"
FIELD_CASH_FLOW = "operating_cash_flow"

FIELD_LABELS = {
    FIELD_REVENUE: "营业收入",
    FIELD_NET_PROFIT: "归母净利润",
    FIELD_CASH_FLOW: "经营现金流",
}

_ALIASES = (
    ("营业总收入", FIELD_REVENUE),
    ("营业收入", FIELD_REVENUE),
    ("营收", FIELD_REVENUE),
    ("归母净利润", FIELD_NET_PROFIT),
    ("净利润", FIELD_NET_PROFIT),
    ("经营活动现金流净额", FIELD_CASH_FLOW),
    ("经营现金流净额", FIELD_CASH_FLOW),
    ("经营活动现金流", FIELD_CASH_FLOW),
    ("经营现金流", FIELD_CASH_FLOW),
)

_NUMBER_RE = re.compile(
    r"(?P<field>营业总收入|营业收入|营收|归母净利润|净利润|经营活动现金流净额|经营现金流净额|经营活动现金流|经营现金流)"
    r"[^。；;，,、\n]{0,32}?"
    r"(?P<num>-?\d+(?:\.\d+)?)\s*(?P<unit>亿元|亿|万元|万|元)"
)

_UNIT_FACTOR = {"亿元": 1e8, "亿": 1e8, "万元": 1e4, "万": 1e4, "元": 1.0}

_LONG_TERM_KEYWORDS = (
    "第二曲线", "第二增长曲线", "业绩承诺", "产能", "扩产", "量产", "订单",
    "战略合作", "新业务", "新品", "新产品", "转型", "并购", "研发", "增长点",
    "海外", "客户", "定点", "中标", "项目落地", "技术突破",
)


def _num(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _code_text(value: Any) -> str:
    return str(value or "").strip()


def source_rows(texts: Any) -> List[Dict[str, str]]:
    """Normalize news items to {title, date, source} rows."""
    rows: List[Dict[str, str]] = []
    if isinstance(texts, str):
        rows.append({"title": texts, "date": "", "source": ""})
        return rows
    for entry in texts or []:
        if isinstance(entry, str):
            title = entry.strip()
            if title:
                rows.append({"title": title, "date": "", "source": ""})
            continue
        if not isinstance(entry, dict):
            continue
        title = _code_text(entry.get("title") or entry.get("summary") or entry.get("text"))
        if not title:
            continue
        rows.append({
            "title": title,
            "date": _code_text(entry.get("date") or entry.get("publish_time") or "")[:10],
            "source": _code_text(entry.get("source")),
        })
    return rows


def _field_for(alias: str) -> str:
    for token, field in _ALIASES:
        if alias == token:
            return field
    return FIELD_REVENUE


def extract_financial_mentions(texts: Any) -> List[Dict[str, Any]]:
    """Extract financial numbers from news titles with a conservative regex."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for row in source_rows(texts):
        title = row["title"]
        for match in _NUMBER_RE.finditer(title):
            field = _field_for(match.group("field"))
            number = _num(match.group("num"))
            if number is None:
                continue
            unit = match.group("unit")
            value = round(number * _UNIT_FACTOR.get(unit, 1.0), 2)
            key = (field, round(value, 4), title)
            if key in seen:
                continue
            seen.add(key)
            start = max(0, match.start() - 20)
            end = min(len(title), match.end() + 20)
            out.append({
                "field": field,
                "field_label": FIELD_LABELS[field],
                "value": value,
                "raw": match.group(0),
                "unit": unit,
                "title": title,
                "excerpt": title[start:end],
                "date": row["date"],
                "source": row["source"] or "新闻",
            })
    return out


def official_financials(financial_absolute: Any) -> Dict[str, Any]:
    """Read the official absolute numbers already fetched for section 6.4."""
    bundle = financial_absolute if isinstance(financial_absolute, dict) else {}
    income = bundle.get("income") if isinstance(bundle.get("income"), dict) else {}
    revenue = _num(income.get("operating_income"))
    net_profit = _num(bundle.get("parent_holder_net_profit"))
    if net_profit is None:
        net_profit = _num(income.get("parent_holder_net_profit"))
    cash = _num(bundle.get("act_cash_flow_net"))
    period = _code_text(bundle.get("income_date") or income.get("period_end_ms") or "")
    return {
        FIELD_REVENUE: revenue,
        FIELD_NET_PROFIT: net_profit,
        FIELD_CASH_FLOW: cash,
        "period": period,
        "available": any(v is not None for v in (revenue, net_profit, cash)),
    }


def format_money(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "暂缺"
    sign = "-" if number < 0 else ""
    number = abs(number)
    if number >= 1e8:
        return "%s%.2f 亿元" % (sign, number / 1e8)
    if number >= 1e4:
        return "%s%.2f 万元" % (sign, number / 1e4)
    return "%s%.2f 元" % (sign, number)


def audit_external_numbers(
    texts: Any,
    financial_absolute: Any,
    *,
    as_of: Optional[str] = None,
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Compare news numbers with the official snapshot, never inventing values."""
    official = official_financials(financial_absolute)
    mentions = extract_financial_mentions(texts)
    rows: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []
    for field in (FIELD_REVENUE, FIELD_NET_PROFIT, FIELD_CASH_FLOW):
        official_value = official.get(field)
        candidates = [m for m in mentions if m.get("field") == field]
        if official_value is None or not candidates:
            continue
        # News list is newest first; keep the first mention for this field.
        chosen = candidates[0]
        diff = chosen["value"] - official_value
        diff_pct = (diff / official_value) if official_value not in (0, None) else None
        conflict = bool(diff_pct is not None and abs(diff_pct) > tolerance)
        row = {
            "field": field,
            "field_label": FIELD_LABELS[field],
            "official": official_value,
            "official_text": format_money(official_value),
            "external": chosen["value"],
            "external_text": format_money(chosen["value"]),
            "diff": diff,
            "diff_text": format_money(diff),
            "diff_pct": diff_pct,
            "conflict": conflict,
            "title": chosen["title"],
            "source": chosen["source"],
            "date": chosen["date"],
            "period": official.get("period") or "",
            "mention_count": len(candidates),
        }
        rows.append(row)
        if conflict:
            conflicts.append(row)
    if rows:
        note = ("外部数字来自新闻标题正则提取，报告期与统计口径可能与官方快照不同；"
                "差异仅作提示，不进入交易判定。")
    elif mentions:
        note = "已从新闻中提取到数字，但官方快照缺少对应字段，无法比对；不推断缺失值。"
    else:
        note = "未从新闻标题中提取到营业收入/归母净利润/经营现金流数字，已跳过，不臆造。"
    return {
        "as_of": str(as_of or "")[:10],
        "available": bool(rows),
        "official": official,
        "mentions": mentions,
        "rows": rows,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
        "note": note,
    }


def _sentences(text: str) -> List[str]:
    return [part.strip() for part in re.split(r"[。；;！!\n]", text) if part.strip()]


def extract_long_term_clues(
    texts: Any,
    *,
    as_of: Optional[str] = None,
    limit: int = 6,
) -> Dict[str, Any]:
    """Collect long-term business clues from titles; observation only."""
    items: List[Dict[str, Any]] = []
    seen = set()
    for row in source_rows(texts):
        title = row["title"]
        pieces = [title] + _sentences(title)
        hit_keywords: List[str] = []
        clue = ""
        for piece in pieces:
            found = [word for word in _LONG_TERM_KEYWORDS if word in piece]
            if found:
                hit_keywords = found
                clue = piece
                break
        if not clue:
            continue
        key = (title, clue)
        if key in seen:
            continue
        seen.add(key)
        items.append({
            "date": row["date"],
            "title": title,
            "source": row["source"] or "新闻",
            "clue": clue[:160],
            "keywords": hit_keywords,
        })
        if len(items) >= max(1, int(limit)):
            break
    return {
        "as_of": str(as_of or "")[:10],
        "available": bool(items),
        "items": items,
        "note": ("长期逻辑线索来自公开新闻标题，仅供观察，不替代技术面信号，也不构成收益承诺。"
                 if items else "近 30 天新闻标题中未提取到长期逻辑线索。"),
    }


__all__ = [
    "FIELD_REVENUE", "FIELD_NET_PROFIT", "FIELD_CASH_FLOW", "FIELD_LABELS",
    "extract_financial_mentions", "official_financials", "format_money",
    "audit_external_numbers", "extract_long_term_clues", "source_rows",
]
