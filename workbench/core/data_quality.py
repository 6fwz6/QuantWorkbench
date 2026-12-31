# -*- coding: utf-8 -*-
"""Data-missing classification for V6.8 prompts.

Three categories are deliberately separate:

* 规则性不适用 (rule-inapplicable): the metric does not exist for the asset
  type, e.g. company financial statements for an ETF;
* 规则性不可得 (rule-unavailable): a provider does not publish this data
  (northbound daily holdings, deducted net profit), so it is not a system bug;
* 技术性失败 (technical failure): timeout, network error, HTTP/API failure.

Only the third category counts as a data-fetch failure in the prompt header.
This module is pure and has no network dependency.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

CAT_INAPPLICABLE = "规则性不适用"
CAT_UNAVAILABLE = "规则性不可得"
CAT_TECHNICAL = "技术性失败"
CAT_PIT = "PIT 缓存未命中"
CATEGORIES = (CAT_INAPPLICABLE, CAT_UNAVAILABLE, CAT_TECHNICAL, CAT_PIT)

_PIT_TOKENS = (
    "历史缓存未命中", "pit 缓存未命中", "pit缓存未命中", "历史日未缓存",
    "未找到 fetched_at", "禁止用今日实时数据回填",
)
_UNAVAILABLE_TOKENS = (
    "未开放", "未提供", "不提供", "停止披露", "不再披露", "无权限",
    "permission", "not provided", "not_provided", "unsupported",
    "不适用", "inapplicable", "not applicable", "无该数据",
    "not_on_board", "market closed", "非交易日",
)
_INAPPLICABLE_TOKENS = (
    "etf", "基金", "不适用个股", "无股东户数", "无限售解禁",
    "无预约披露", "no financial statements",
)
_TECHNICAL_TOKENS = (
    "timeout", "timed out", "超时", "connection", "remote", "disconnected",
    "http", "api_failed", "接口失败", "请求失败", "调用失败", "未返回", "返回为空",
    "empty", "500", "502", "503", "504", "429", "unknown thscode",
    "code=1002", '"code": 1002', "rate limit", "限流",
)


def classify(reason: Any, default: str = CAT_TECHNICAL) -> str:
    """Classify one human-readable failure reason."""
    text = str(reason or "").strip().lower()
    if not text:
        return default
    if any(token in text for token in _INAPPLICABLE_TOKENS):
        return CAT_INAPPLICABLE
    if any(token in text for token in _PIT_TOKENS):
        return CAT_PIT
    if any(token in text for token in _UNAVAILABLE_TOKENS):
        return CAT_UNAVAILABLE
    if any(token in text for token in _TECHNICAL_TOKENS):
        return CAT_TECHNICAL
    return default


def item(section: str, reason: Any, category: Optional[str] = None,
         source: str = "") -> Dict[str, Any]:
    return {
        "section": str(section or "unknown"),
        "reason": str(reason or ""),
        "category": category or classify(reason),
        "source": str(source or ""),
    }


def _from_intel(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    intel = ctx.get("intel") or {}
    if not isinstance(intel, dict):
        return out
    for error in intel.get("errors") or []:
        if not isinstance(error, dict):
            continue
        out.append(item(str(error.get("section") or "intel"), error.get("error") or error.get("reason")))
    stock = intel.get("stock") or {}
    if isinstance(stock, dict):
        if stock.get("dragon_status") == "API_NO_PERMISSION":
            out.append(item("dragon", "龙虎榜接口无权限", CAT_UNAVAILABLE))
        elif stock.get("dragon_status") == "API_FAILED":
            out.append(item("dragon", "龙虎榜接口失败", CAT_TECHNICAL))
    return out


def _from_etf(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    etf = ctx.get("etf") or {}
    if not isinstance(etf, dict) or not etf.get("is_etf"):
        return out
    out.append(item("etf.financials", "ETF 无个股财务报表", CAT_INAPPLICABLE))
    out.append(item("etf.shareholders", "ETF 无股东户数/限售解禁/预约披露", CAT_INAPPLICABLE))
    for error in etf.get("errors") or []:
        text = str(error or "")
        if not text:
            continue
        category = classify(text, CAT_TECHNICAL)
        out.append(item("etf", text, category))
    return out


def _from_holographic(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    holo = ctx.get("holographic") or {}
    if not isinstance(holo, dict):
        return out
    warning = str(holo.get("warning") or "")
    if warning:
        out.append(item("holographic", warning, classify(warning, CAT_UNAVAILABLE)))

    chips = holo.get("chips") if isinstance(holo.get("chips"), dict) else {}
    events = holo.get("events") if isinstance(holo.get("events"), dict) else {}

    def _pit_or_unavailable(reason: Any, default: str = CAT_UNAVAILABLE) -> str:
        text = str(reason or "")
        if any(token in text for token in _PIT_TOKENS):
            return CAT_PIT
        return classify(text, default)

    north = chips.get("northbound") if isinstance(chips.get("northbound"), dict) else {}
    if north.get("available") is False:
        raw_reason = str(north.get("status") or north.get("reason") or "")
        if "历史缓存未命中" in raw_reason:
            reason = raw_reason
            category = CAT_PIT
        elif ("停止披露" in raw_reason or "已停止" in raw_reason
              or north.get("status") == "stale" or "披露已停止" in raw_reason):
            reason = "监管不可得（2024-08-16 起个股北向净买入/持股明细停更）"
            category = CAT_UNAVAILABLE
        else:
            reason = raw_reason or "北向个股日频不可得"
            category = _pit_or_unavailable(raw_reason)
        out.append(item("northbound", reason, category))

    shareholder = chips.get("shareholder") if isinstance(chips.get("shareholder"), dict) else {}
    if shareholder.get("available") is False:
        reason = shareholder.get("reason") or shareholder.get("status") or "股东户数暂无"
        out.append(item("shareholder", reason, _pit_or_unavailable(reason)))

    disclosure = events.get("disclosure") if isinstance(events.get("disclosure"), dict) else {}
    if disclosure.get("available") is False:
        reason = disclosure.get("status") or disclosure.get("reason") or "预约披露暂无"
        out.append(item("disclosure", reason, _pit_or_unavailable(reason)))

    unlock = events.get("unlock") if isinstance(events.get("unlock"), dict) else {}
    if unlock.get("available") is False:
        reason = unlock.get("status") or unlock.get("reason") or "限售解禁暂无"
        out.append(item("unlock", reason, _pit_or_unavailable(reason)))
    return out


def _from_capital_flow(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    bundle = ctx.get("capital_flow") or {}
    if not isinstance(bundle, dict):
        return out
    for missing in bundle.get("missing") or []:
        if isinstance(missing, dict):
            out.append(item(missing.get("section") or "capital_flow", missing.get("reason"),
                            missing.get("category")))
    return out


def collect(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Collect all explicitly-known missing items from a prompt context."""
    items: List[Dict[str, Any]] = []
    items.extend(_from_intel(ctx))
    items.extend(_from_etf(ctx))
    items.extend(_from_holographic(ctx))
    items.extend(_from_capital_flow(ctx))
    # Stable de-duplication: same section + category + reason counts once.
    seen = set()
    unique: List[Dict[str, Any]] = []
    for entry in items:
        key = (entry.get("section"), entry.get("category"), entry.get("reason"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    counts = {category: 0 for category in CATEGORIES}
    for entry in unique:
        category = entry.get("category") if entry.get("category") in counts else CAT_TECHNICAL
        entry["category"] = category
        counts[category] += 1
    technical = [entry for entry in unique if entry.get("category") == CAT_TECHNICAL]
    return {
        "counts": counts,
        "total": len(unique),
        "technical": len(technical),
        "items": unique,
        "technical_items": technical,
    }


def technical_count(intel: Optional[Dict[str, Any]]) -> int:
    """Count technical failures in an intel bundle (used by warnings)."""
    if not isinstance(intel, dict):
        return 0
    count = 0
    for error in intel.get("errors") or []:
        if not isinstance(error, dict):
            continue
        if classify(error.get("error") or error.get("reason")) == CAT_TECHNICAL:
            count += 1
    return count


def summary_line(ctx: Dict[str, Any]) -> str:
    info = collect(ctx)
    counts = info["counts"]
    parts = [
        "技术性失败 %d 项" % counts[CAT_TECHNICAL],
        "规则性不适用 %d 项" % counts[CAT_INAPPLICABLE],
        "规则性不可得 %d 项" % counts[CAT_UNAVAILABLE],
    ]
    if counts.get(CAT_PIT):
        parts.append("PIT 缓存未命中 %d 项（可回补）" % counts[CAT_PIT])
    line = (
        "> **数据完整性（V6.8）**：%s。仅“技术性失败”计入数据故障；"
        "规则性缺失按对应口径说明，不当作接口故障；PIT 缓存未命中是历史日未缓存，可回补。"
        % "；".join(parts)
    )
    technical = info.get("technical_items") or []
    if technical:
        names = "、".join(str(x.get("section")) for x in technical[:6])
        line += " 失败项：%s。" % names
    return line


__all__ = [
    "CAT_INAPPLICABLE", "CAT_UNAVAILABLE", "CAT_TECHNICAL", "CAT_PIT",
    "CATEGORIES", "classify", "item", "collect", "technical_count", "summary_line",
]
