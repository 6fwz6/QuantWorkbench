# -*- coding: utf-8 -*-
"""V7.5.0: local alert rules (price / move / volume / drawdown).

Rules live in one JSON file. Evaluation is manual and local: no push,
no broker call, no background thread. Cooldown stops the same rule from
repeating on every refresh.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "alerts.json"

RULE_KINDS: Dict[str, str] = {
    "price_above": "价格高于",
    "price_below": "价格低于",
    "pct_above": "单日涨幅超过（%）",
    "pct_below": "单日跌幅超过（%）",
    "volume_ratio": "量比高于（倍）",
    "drawdown": "距 60 日高点回撤超过（%）",
}

DEFAULT_COOLDOWN_MINUTES = 24 * 60
MAX_HISTORY = 200


def _now() -> datetime:
    return datetime.now().replace(microsecond=0)


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read the rules file; a missing or broken file yields an empty state."""
    target = Path(path) if path is not None else DEFAULT_PATH
    if not target.exists():
        return {"rules": [], "history": []}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"rules": [], "history": []}
    rules = payload.get("rules") if isinstance(payload, dict) else None
    history = payload.get("history") if isinstance(payload, dict) else None
    return {
        "rules": [item for item in rules if isinstance(item, dict)] if isinstance(rules, list) else [],
        "history": [item for item in history if isinstance(item, dict)] if isinstance(history, list) else [],
    }


def save(state: Dict[str, Any], path: Optional[Path] = None) -> Path:
    target = Path(path) if path is not None else DEFAULT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rules": list(state.get("rules") or []),
        "history": list(state.get("history") or [])[-MAX_HISTORY:],
        "updated_at": _now().isoformat(sep=" "),
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def new_rule(
    symbol: str,
    kind: str,
    threshold: float,
    *,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    note: str = "",
    enabled: bool = True,
) -> Dict[str, Any]:
    code = str(symbol or "").strip()
    if not code:
        raise ValueError("缺少标的代码")
    if kind not in RULE_KINDS:
        raise ValueError("未知规则类型：%s" % kind)
    value = float(threshold)
    if kind in {"price_above", "price_below", "volume_ratio"} and value <= 0:
        raise ValueError("阈值必须为正数")
    if kind in {"pct_above", "pct_below", "drawdown"} and not (0 < value < 100):
        raise ValueError("百分比阈值应在 0–100 之间")
    return {
        "id": uuid.uuid4().hex[:10],
        "symbol": code,
        "kind": kind,
        "threshold": value,
        "cooldown_minutes": max(0, int(cooldown_minutes)),
        "note": str(note or "").strip(),
        "enabled": bool(enabled),
        "created_at": _now().isoformat(sep=" "),
        "last_triggered": "",
    }


def add_rule(state: Dict[str, Any], rule: Dict[str, Any]) -> Dict[str, Any]:
    state.setdefault("rules", []).append(dict(rule))
    return state


def remove_rule(state: Dict[str, Any], rule_id: str) -> bool:
    before = len(state.get("rules") or [])
    state["rules"] = [rule for rule in state.get("rules") or [] if rule.get("id") != rule_id]
    return len(state["rules"]) != before


def toggle_rule(state: Dict[str, Any], rule_id: str, enabled: bool) -> bool:
    for rule in state.get("rules") or []:
        if rule.get("id") == rule_id:
            rule["enabled"] = bool(enabled)
            return True
    return False


def describe(rule: Dict[str, Any]) -> str:
    kind = str(rule.get("kind") or "")
    label = RULE_KINDS.get(kind, kind)
    threshold = float(rule.get("threshold") or 0.0)
    if kind in {"pct_above", "pct_below", "drawdown"}:
        return "%s %.2f%%" % (label, threshold)
    if kind == "volume_ratio":
        return "%s %.2f 倍" % (label, threshold)
    return "%s %.2f" % (label, threshold)


def _metric(rule: Dict[str, Any], bars: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Return observed value and whether the rule fires, or None if no data."""
    if bars is None or len(bars) == 0:
        return None
    work = bars.copy()
    work["close"] = pd.to_numeric(work.get("close"), errors="coerce")
    work = work.dropna(subset=["close"])
    if work.empty:
        return None
    kind = str(rule.get("kind") or "")
    threshold = float(rule.get("threshold") or 0.0)
    close = float(work["close"].iloc[-1])
    if kind == "price_above":
        return {"observed": close, "hit": close > threshold}
    if kind == "price_below":
        return {"observed": close, "hit": close < threshold}
    if kind in {"pct_above", "pct_below"}:
        move = pd.to_numeric(work.get("pct_chg"), errors="coerce").dropna()
        if move.empty:
            change = (close / float(work["close"].iloc[-2]) - 1.0) * 100.0 if len(work) >= 2 else None
            if change is None:
                return None
        else:
            change = float(move.iloc[-1])
        hit = change > threshold if kind == "pct_above" else change < -abs(threshold)
        return {"observed": change, "hit": hit}
    if kind == "volume_ratio":
        volume = pd.to_numeric(work.get("volume"), errors="coerce").dropna()
        if len(volume) < 3:
            return None
        base = float(volume.iloc[-21:-1].mean()) if len(volume) > 21 else float(volume.iloc[:-1].mean())
        if base <= 0:
            return None
        ratio = float(volume.iloc[-1]) / base
        return {"observed": ratio, "hit": ratio > threshold}
    if kind == "drawdown":
        window = work["close"].tail(60)
        peak = float(window.max())
        if peak <= 0:
            return None
        drawdown = (peak - close) / peak * 100.0
        return {"observed": drawdown, "hit": drawdown > threshold}
    return None


def evaluate(
    state: Dict[str, Any],
    bars_by_symbol: Dict[str, pd.DataFrame],
    *,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Check every enabled rule and return the ones that fire past cooldown."""
    moment = now or _now()
    events: List[Dict[str, Any]] = []
    for rule in state.get("rules") or []:
        if not rule.get("enabled", True):
            continue
        symbol = str(rule.get("symbol") or "")
        bars = bars_by_symbol.get(symbol)
        metric = _metric(rule, bars)
        if metric is None or not metric.get("hit"):
            continue
        last = str(rule.get("last_triggered") or "")
        if last:
            try:
                elapsed = moment - datetime.fromisoformat(last)
            except ValueError:
                elapsed = None
            cooldown = int(rule.get("cooldown_minutes") or 0)
            if elapsed is not None and elapsed < timedelta(minutes=cooldown):
                continue
        observed = float(metric.get("observed") or 0.0)
        events.append({
            "rule_id": rule.get("id"),
            "symbol": symbol,
            "kind": rule.get("kind"),
            "label": describe(rule),
            "observed": round(observed, 4),
            "threshold": float(rule.get("threshold") or 0.0),
            "at": moment.isoformat(sep=" "),
            "message": "%s %s：%s（实际 %.2f）" % (
                symbol, str(rule.get("note") or "预警"), describe(rule), observed),
        })
    return events


def record(
    state: Dict[str, Any],
    events: Sequence[Dict[str, Any]],
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Stamp last_triggered on the rules that fired and append history."""
    moment = (now or _now()).isoformat(sep=" ")
    by_id = {rule.get("id"): rule for rule in state.get("rules") or []}
    for event in events:
        rule = by_id.get(event.get("rule_id"))
        if rule is None:
            continue
        rule["last_triggered"] = moment
        if not rule.get("first_triggered"):
            rule["first_triggered"] = moment
        state.setdefault("history", []).append(dict(event))
    state["history"] = list(state.get("history") or [])[-MAX_HISTORY:]
    return state


def evaluate_and_record(
    bars_by_symbol: Dict[str, pd.DataFrame],
    *,
    path: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    state = load(path)
    events = evaluate(state, bars_by_symbol, now=now)
    record(state, events, now=now)
    save(state, path)
    return {"events": events, "state": state}


def rules_frame(state: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for rule in state.get("rules") or []:
        rows.append({
            "代码": rule.get("symbol"),
            "条件": describe(rule),
            "启用": "是" if rule.get("enabled", True) else "否",
            "冷却(小时)": round(float(rule.get("cooldown_minutes") or 0) / 60.0, 1),
            "备注": rule.get("note") or "",
            "上次触发": rule.get("last_triggered") or "—",
        })
    return pd.DataFrame(rows, columns=["代码", "条件", "启用", "冷却(小时)", "备注", "上次触发"])


def history_frame(state: Dict[str, Any]) -> pd.DataFrame:
    rows = [
        {
            "时间": item.get("at"),
            "代码": item.get("symbol"),
            "条件": item.get("label"),
            "实际": item.get("observed"),
            "说明": item.get("message"),
        }
        for item in (state.get("history") or [])
    ]
    rows.reverse()
    return pd.DataFrame(rows, columns=["时间", "代码", "条件", "实际", "说明"])


__all__ = [
    "DEFAULT_PATH",
    "MAX_HISTORY",
    "RULE_KINDS",
    "add_rule",
    "describe",
    "evaluate",
    "evaluate_and_record",
    "history_frame",
    "load",
    "new_rule",
    "record",
    "remove_rule",
    "rules_frame",
    "save",
    "toggle_rule",
]
