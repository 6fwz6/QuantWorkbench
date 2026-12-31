# -*- coding: utf-8 -*-
"""V7.6.0: durable research / execution evidence for the AI prompt.

The V7.5.0 tools (HRP, stress, alerts, reconcile, capacity, plateau, regime,
experiments, preflight) are useful on their own, but their conclusions used to
live only in the Streamlit session.  This module stores a small, curated record
of each conclusion under reports/prompt_evidence and gives the prompt builder a
deterministic bundle.

Design rules:
- only explicit user saves are written; no background thread, no broker, no API;
- the payload is JSON-safe and small (no DataFrames, no raw price series);
- a record is evidence with a timestamp, never a live market fact;
- a corrupt file is skipped, not fatal.
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from workbench.core.research_clock import CHINA, ResearchClock, market_datetime, research_clock

SCHEMA_VERSION = 1
DEFAULT_MAX_AGE_DAYS = 30
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "reports" / "prompt_evidence"

# kind -> (label, scope).  "portfolio" and "account" evidence applies to every
# symbol; "symbol" evidence is only shown for the diagnostic symbol.
KINDS: Dict[str, Tuple[str, str]] = {
    "preflight": ("数据体检", "symbol"),
    "hrp": ("HRP 组合权重", "portfolio"),
    "stress": ("组合压力测试", "portfolio"),
    "capacity": ("容量与冲击", "symbol"),
    "regime": ("状态归因", "symbol"),
    "plateau": ("参数平台", "symbol"),
    "experiments": ("实验对比", "account"),
    "reconcile": ("成交对账", "account"),
    "alerts": ("预警规则与触发", "account"),
}

_ORDER: Tuple[str, ...] = tuple(KINDS)
_SCOPES = {kind: scope for kind, (_label, scope) in KINDS.items()}


def label_for(kind: str) -> str:
    """Human label for a kind; unknown kinds fall back to the raw string."""
    return KINDS.get(str(kind), (str(kind), "symbol"))[0]


def _json_safe(value: Any) -> Any:
    """Convert common research objects into strict JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    # numpy / pandas scalars expose .item(); DataFrames expose .to_dict().
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except (TypeError, ValueError):
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _json_safe(to_dict())
        except (TypeError, ValueError):
            pass
    return str(value)


def _clean_symbol(symbol: Any) -> str:
    return str(symbol or "").strip()


def _clean_as_of(as_of: Any) -> str:
    day = market_datetime(as_of, date_only=True)
    return day.date().isoformat() if day is not None else ""


def _dir(root: Optional[Path]) -> Path:
    target = Path(root) if root is not None else DEFAULT_ROOT
    target.mkdir(parents=True, exist_ok=True)
    return target


def _validate_kind(kind: str) -> str:
    key = str(kind or "").strip().lower()
    if key not in KINDS:
        raise ValueError("未知证据类型：%s（可选：%s）" % (kind, "、".join(_ORDER)))
    return key


def save(
    kind: str,
    payload: Dict[str, Any],
    *,
    symbol: Any = "",
    as_of: Any = "",
    note: str = "",
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Atomically persist one curated evidence record and return it."""
    key = _validate_kind(kind)
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是 dict，不能把整段回测结果原样塞进来")
    now = datetime.now(CHINA)
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": key,
        "label": label_for(key),
        "scope": _SCOPES[key],
        "symbol": _clean_symbol(symbol),
        "as_of": _clean_as_of(as_of),
        "saved_at": now.isoformat(timespec="seconds"),
        "note": str(note or "").strip()[:500],
        "payload": _json_safe(payload),
    }
    stamp = now.strftime("%Y%m%dT%H%M%S_%f")
    name = "%s__%s__%s.json" % (key, record["symbol"] or "ALL", stamp)
    target = _dir(root) / name
    temp = target.with_suffix(".json.part")
    text = json.dumps(record, ensure_ascii=False, indent=2)
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, target)
    record["path"] = str(target)
    return record


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if str(payload.get("kind") or "") not in KINDS:
        return None
    if not isinstance(payload.get("payload"), dict):
        return None
    payload["path"] = str(path)
    return payload


def _age_days(record: Dict[str, Any], *, now: datetime) -> Optional[float]:
    moment = market_datetime(record.get("saved_at"))
    if moment is None or moment > now:
        return None
    return (now - moment).total_seconds() / 86400.0


def available_at_decision(record: Dict[str, Any], clock: ResearchClock) -> bool:
    """Historical evidence needs the exact decision day and an actual save time."""
    saved = market_datetime(record.get("saved_at"))
    if not clock.historical:
        # Live may show unverifiable legacy records as stale, but never future ones.
        return saved is None or saved <= clock.now
    return clock.has_day(record.get("as_of"), exact=True) and clock.available(saved)


def latest(
    kind: str,
    *,
    symbol: Any = "",
    root: Optional[Path] = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    now: Optional[datetime] = None,
    as_of: Any = "",
    historical: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Newest eligible, non-corrupt record for the requested scope."""
    clock = research_clock(as_of, historical=historical, now=now)
    key = _validate_kind(kind)
    wanted = _clean_symbol(symbol)
    directory = Path(root) if root is not None else DEFAULT_ROOT
    if not directory.exists():
        return None
    records: List[Dict[str, Any]] = []
    for path in directory.glob("%s__*.json" % key):
        record = _read(path)
        if record is None or not available_at_decision(record, clock):
            continue
        own = str(record.get("symbol") or "")
        if wanted and own and own != wanted and _SCOPES.get(key) == "symbol":
            continue
        records.append(record)
    if not records:
        return None
    records.sort(
        key=lambda item: (market_datetime(item.get("saved_at")) or datetime.min.replace(tzinfo=CHINA),
                          str(item.get("path") or "")),
        reverse=True,
    )
    record = records[0]
    age = _age_days(record, now=clock.cutoff or clock.now)
    record["age_days"] = None if age is None else round(age, 2)
    record["stale"] = bool(age is None or age > float(max_age_days))
    return record


def load_for(
    symbol: Any,
    *,
    as_of: Any = "",
    root: Optional[Path] = None,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    now: Optional[datetime] = None,
    historical: Optional[bool] = None,
) -> Dict[str, Any]:
    """Bundle eligible evidence. Live mismatches/staleness remain advisory flags."""
    wanted = _clean_symbol(symbol)
    day = _clean_as_of(as_of)
    clock = research_clock(as_of, historical=historical, now=now)
    records: List[Dict[str, Any]] = []
    for kind in _ORDER:
        record = latest(kind, symbol=wanted, root=root, max_age_days=max_age_days,
                        now=clock.now, as_of=as_of, historical=clock.historical)
        if record is None:
            continue
        record = dict(record)
        record["as_of_mismatch"] = bool(day and record.get("as_of") and record.get("as_of") != day)
        records.append(record)
    return {
        "schema_version": SCHEMA_VERSION,
        "symbol": wanted,
        "as_of": day,
        "generated_at": clock.now.isoformat(timespec="seconds"),
        "count": len(records),
        "records": records,
    }


def bundle(symbol: Any, **kwargs: Any) -> Dict[str, Any]:
    """Alias used by the UI export button."""
    return load_for(symbol, **kwargs)


def _num(value: Any) -> str:
    try:
        return "—" if value is None else "%.2f" % float(value)
    except (TypeError, ValueError):
        return "—"


def _signed(value: Any) -> str:
    try:
        return "—" if value is None else "%+.2f" % float(value)
    except (TypeError, ValueError):
        return "—"


def _signed_pct(value: Any) -> str:
    try:
        return "—" if value is None else "%+.2f%%" % (float(value) * 100)
    except (TypeError, ValueError):
        return "—"


def _money(value: Any) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "—"
    if abs(amount) >= 1e8:
        return "%.2f 亿" % (amount / 1e8)
    if abs(amount) >= 1e4:
        return "%.1f 万" % (amount / 1e4)
    return "%.0f 元" % amount


def summary_line(record: Dict[str, Any]) -> str:
    """One compact, kind-specific line; no fabricated fields."""
    payload = record.get("payload") or {}
    kind = str(record.get("kind") or "")
    if kind == "hrp":
        weights = payload.get("weights") or {}
        top = sorted(weights.items(), key=lambda pair: float(pair[1] or 0), reverse=True)[:5]
        weight_text = "、".join("%s %.1f%%" % (key, float(value) * 100) for key, value in top)
        parts = []
        if weight_text:
            parts.append("权重 " + weight_text)
        for label, key, pct in (("有效下注", "effective_bets", False),
                                ("最大回撤", "max_drawdown", True),
                                ("年化波动", "volatility", True)):
            value = payload.get(key)
            if value is not None:
                parts.append("%s %s" % (label, "%.2f" % float(value) if not pct else "%.2f%%" % (float(value) * 100)))
        return "；".join(parts) or "已保存 HRP 权重"
    if kind == "stress":
        worst = payload.get("worst") or {}
        if worst:
            return "最差情景 %s：亏 %.2f%%（%.0f 元）" % (
                worst.get("scenario") or "—", float(worst.get("loss_pct") or 0) * 100,
                abs(float(worst.get("loss_amount") or 0)))
        return "已保存压力测试情景"
    if kind == "capacity":
        return "ADV %s；当前参与率 %.3f%%；单边冲击 %.1f bps；扣冲击年化 %.2f%%；容量上限 %s" % (
            _money(payload.get("adv_amount")), float(payload.get("participation") or 0) * 100,
            float(payload.get("impact_bps") or 0), float(payload.get("net_return") or 0) * 100,
            _money(payload.get("capacity_aum")))
    if kind == "plateau":
        params = payload.get("params") or {}
        text = " · ".join("%s=%g" % (key, float(value)) for key, value in params.items())
        return "推荐 %s；平台分 %.3f；自身 %s；邻域 %s" % (
            text or "—", float(payload.get("plateau_score") or 0),
            _num(payload.get("metric")), _num(payload.get("neighbour_mean")))
    if kind == "regime":
        return "已知 %s 天 / 预热 %s 天；超额最好 %s %s" % (
            payload.get("known_days", "—"), payload.get("unknown_days", "—"),
            payload.get("best_label") or "—", _signed_pct(payload.get("best_excess")))
    if kind == "experiments":
        return "对比 %s 条实验；最佳 Δ夏普 %s（%s）" % (
            payload.get("count", "—"), _signed(payload.get("best_delta")),
            payload.get("best_label") or "—")
    if kind == "reconcile":
        stats = payload.get("stats") or {}
        return "匹配 %s/%s 笔；数量匹配率 %s%%；加权滑点 %s bp；费用差 %s 元" % (
            stats.get("matched_count", "—"), stats.get("broker_count", "—"),
            stats.get("qty_match_pct", "—"), _num(stats.get("weighted_adverse_bps")),
            _num(stats.get("fee_diff")))
    if kind == "alerts":
        return "启用 %s/%s 条规则；本次命中 %s 条；历史触发 %s 次" % (
            payload.get("enabled", "—"), payload.get("total", "—"),
            payload.get("hit_count", "—"), payload.get("history_count", "—"))
    if kind == "preflight":
        return "%s；阻断 %s 项；警告 %s 项；%s 根行情" % (
            "通过" if payload.get("ok") else "不通过",
            len(payload.get("blocking") or []), len(payload.get("warnings") or []),
            payload.get("rows", "—"))
    return "已保存 %s" % label_for(kind)


def available_kinds() -> List[Dict[str, str]]:
    """Ordered kind metadata for the UI."""
    return [{"kind": kind, "label": _label, "scope": scope} for kind, (_label, scope) in KINDS.items()]


__all__ = [
    "SCHEMA_VERSION", "DEFAULT_MAX_AGE_DAYS", "DEFAULT_ROOT", "KINDS", "label_for",
    "save", "latest", "load_for", "bundle", "summary_line", "available_kinds",
]
