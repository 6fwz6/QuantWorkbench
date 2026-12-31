# -*- coding: utf-8 -*-
"""Local macro "outer brain" adapter.

The user maintains a standalone 宏观信息 folder (snapshots, alerts, briefs
and event CSVs).  This module only reads that local folder and turns the
newest artefacts into one stable dictionary::

    {
        "available": True,
        "date": "2026-10-30",
        "events": [...],
        "external_markets": {...},
        "risk_level": "高",
        "summary": "...",
        ...
    }

Safety rules
------------
* No network access of any kind.  Only the local folder is read.
* A missing / empty / malformed folder degrades silently to available=False
  with the text 今日宏观数据暂缺.
* The module never raises for malformed input: the caller can always render
  the card and the rest of the workbench keeps working.
"""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MACRO_DIR = ROOT / "宏观信息"
# V6.4: keep the legacy macro "outer brain" cache in its own file.  It used
# to share data/cache/macro_context.json with the concurrent macro page cache,
# so every card render overwrote the fresh five-task context.
DEFAULT_CACHE_PATH = ROOT / "data" / "cache" / "macro_legacy_context.json"

SCHEMA_VERSION = "macro.context.v1"
RISK_LOW = "低"
RISK_MEDIUM = "中"
RISK_HIGH = "高"

MISSING_TEXT = "今日宏观数据暂缺"
HIGH_WARNING = (
    "⚠️ 宏观风险预警：今日外围市场剧烈波动，"
    "请注意系统性风险，建议轻仓或观望。"
)

_KEYWORDS = (
    "FOMC", "CPI", "非农", "纳斯达克", "纳指", "美元指数", "基差",
    "美债", "原油", "黄金", "VIX", "关税", "降息", "加息", "缩表", "衰退",
    "贴水", "升水", "人民币", "汇率",
)
_HIGH_WORDS = (
    "战争", "冲突升级", "暴跌", "熔断", "高风险", "系统性风险",
    "严重", "危机", "衰退", "加息", "缩表",
)
_MEDIUM_WORDS = (
    "风险", "警惕", "波动", "贴水", "倒挂", "制裁", "关税", "承压", "谨慎",
)

_OVERSEAS_LABELS = {
    "a50": "富时中国A50",
    "nq100": "纳斯达克100",
    "nasdaq": "纳斯达克",
    "spx": "标普500",
    "vix": "VIX恐慌指数",
    "oil": "原油",
    "gold": "黄金",
    "cnh": "美元/离岸人民币",
}

_DATE_COLUMNS = ("date", "日期", "交易日", "trade_date", "day", "时间")
_SEVERITY_COLUMNS = ("severity", "级别", "风险级别", "impact", "level", "等级")
_TITLE_COLUMNS = ("event", "事件", "标题", "title", "name", "rule_name")
_DETAIL_COLUMNS = ("detail", "内容", "摘要", "summary", "text", "description")


def _now(now: Optional[datetime] = None) -> datetime:
    return now or datetime.now()


def _as_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _json_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _artifact_day(path: Optional[Path], payload: Any) -> str:
    """Eight-digit date of a macro artefact: its own date, else its file name."""
    text = ""
    if isinstance(payload, dict):
        text = str(payload.get("date") or payload.get("as_of") or "")
    digits = re.sub(r"\D", "", text)[:8]
    if len(digits) == 8:
        return digits
    stem = path.stem if path is not None else ""
    return re.sub(r"\D", "", stem)[:8]


def pick_newest(options: Iterable[Any]) -> Optional[Dict[str, Any]]:
    """Newest (ctx, path) by artefact date; ties keep the first candidate."""
    ordered = [item for item in options if item is not None]
    if not ordered:
        return None
    week = [(_artifact_day(item[1], item[0]), item[0], item[1]) for item in ordered]
    week.sort(key=lambda row: row[0], reverse=True)
    day, ctx, path = week[0]
    skipped = sorted({str(row[2].name) for row in week[1:] if row[0] < day})
    return {"day": day, "ctx": ctx, "path": path, "skipped": skipped}


def _latest(paths: Iterable[Path]) -> Optional[Path]:
    items = [p for p in paths if p.is_file()]
    if not items:
        return None
    return max(items, key=lambda p: (p.stat().st_mtime, p.name))


def find_macro_dir(root: Optional[Path] = None) -> Optional[Path]:
    """Find the 宏观信息 folder without scanning the whole disk.

    Resolution order:
    1. <root>/宏观信息 (the normal location);
    2. a shallow directory whose name contains 宏观信息 or macro;
    3. any shallow directory containing a 简报 / snapshots child.
    """
    base = Path(root) if root is not None else ROOT
    exact = base / "宏观信息"
    if exact.is_dir():
        return exact

    skip = {
        ".git", ".venv-t0", "runtime", "node_modules", "dist", "reports",
        "data", "tmp", "__pycache__", "scripts", "workbench", "t0_bot",
        "提示词", "脚本",
    }
    try:
        for current, dirs, _files in os.walk(base):
            cur = Path(current)
            try:
                depth = len(cur.relative_to(base).parts)
            except ValueError:
                continue
            if depth >= 2:
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if d.casefold() not in skip and not d.startswith(".")]
            for dirname in list(dirs):
                lower = dirname.casefold()
                candidate = cur / dirname
                if "宏观信息" in dirname or "macro" in lower:
                    return candidate
                if (candidate / "简报").is_dir() or (candidate / "snapshots").is_dir():
                    return candidate
    except Exception:
        pass
    return None


def _severity(value: Any) -> str:
    raw = _as_text(value).casefold()
    if raw in ("high", "高", "严重", "critical", "error"):
        return RISK_HIGH
    if raw in ("medium", "中", "警告", "warning", "warn"):
        return RISK_MEDIUM
    if raw in ("low", "低", "info", "提示", "information", "normal"):
        return RISK_LOW
    if any(word in raw for word in ("high", "高", "严重", "critical")):
        return RISK_HIGH
    if any(word in raw for word in ("medium", "中", "警告", "warn")):
        return RISK_MEDIUM
    return RISK_LOW


def _risk_level(value: Any, fallback: str = RISK_LOW) -> str:
    raw = _as_text(value).casefold()
    if raw in ("高", "high", "高風險", "高风险"):
        return RISK_HIGH
    if raw in ("中", "medium", "中等"):
        return RISK_MEDIUM
    if raw in ("低", "low", "低风险"):
        return RISK_LOW
    if "高" in raw:
        return RISK_HIGH
    if "中" in raw:
        return RISK_MEDIUM
    if "低" in raw:
        return RISK_LOW
    return fallback


# V6.12.1: the local risk rating is driven only by index-futures basis and
# overseas equity/VIX moves.  Geopolitical headlines are no longer fetched and
# must never raise the local rating.
_RISK_EVENT_WORDS = (
    "期指", "基差", "贴水", "升水", "外盘", "纳指", "纳斯达克", "标普", "VIX",
)


def _max_risk(*values: str) -> str:
    order = {RISK_LOW: 0, RISK_MEDIUM: 1, RISK_HIGH: 2}
    best = RISK_LOW
    for value in values:
        if order.get(value, 0) > order.get(best, 0):
            best = value
    return best


def _risk_from_external(external: Optional[Dict[str, Dict[str, Any]]]) -> str:
    """Risk from NASDAQ/S&P futures drops and VIX spikes only."""
    external = external if isinstance(external, dict) else {}
    risk = RISK_LOW
    for code in ("nq100", "nasdaq", "spx"):
        item = external.get(code)
        chg = item.get("chg_pct") if isinstance(item, dict) else None
        if chg is None:
            continue
        if chg <= -0.03:
            return RISK_HIGH
        if chg <= -0.015:
            risk = _max_risk(risk, RISK_MEDIUM)
    vix = external.get("vix")
    vix_chg = vix.get("chg_pct") if isinstance(vix, dict) else None
    if vix_chg is not None:
        if vix_chg >= 0.20:
            return RISK_HIGH
        if vix_chg >= 0.10:
            risk = _max_risk(risk, RISK_MEDIUM)
    return risk


def _risk_from_events(
    events: List[Dict[str, Any]],
    external: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    relevant = []
    for item in events:
        text = (_as_text(item.get("title")) + " " + _as_text(item.get("detail"))).upper()
        if any(word.upper() in text for word in _RISK_EVENT_WORDS):
            relevant.append(item)
    risk = RISK_LOW
    if any(_severity(item.get("severity")) == RISK_HIGH for item in relevant):
        risk = RISK_HIGH
    elif any(_severity(item.get("severity")) == RISK_MEDIUM for item in relevant):
        risk = RISK_MEDIUM
    return _max_risk(risk, _risk_from_external(external))


def _pct(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if abs(number) > 1.0:
        number = number / 100.0
    return number


def _normalise_external(payload: Any) -> Dict[str, Dict[str, Any]]:
    """Normalise snapshot overseas (or a daily JSON map) to a stable map."""
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(payload, list):
        iterable = []
        for item in payload:
            if isinstance(item, dict):
                key = item.get("key") or item.get("code") or item.get("label")
                iterable.append((str(key or ""), item))
    elif isinstance(payload, dict):
        iterable = list(payload.items())
    else:
        return out

    for key, raw in iterable:
        if not isinstance(raw, dict):
            continue
        code = _as_text(key).casefold() or _as_text(raw.get("code")).casefold()
        if not code:
            continue
        label = _as_text(raw.get("label") or raw.get("name") or _OVERSEAS_LABELS.get(code, code))
        last = raw.get("last")
        try:
            last_f = float(last) if last is not None else None
        except (TypeError, ValueError):
            last_f = None
        chg = raw.get("chg_pct")
        if chg is None and last_f is not None:
            candidates = raw.get("prev_close_candidates") or []
            if isinstance(candidates, list) and candidates:
                try:
                    prev = float(candidates[0])
                    chg = (last_f / prev - 1.0) if prev else None
                except (TypeError, ValueError):
                    chg = None
            elif raw.get("prev_close") is not None:
                try:
                    prev = float(raw.get("prev_close"))
                    chg = (last_f / prev - 1.0) if prev else None
                except (TypeError, ValueError):
                    chg = None
        out[code] = {
            "label": label,
            "last": last_f,
            "chg_pct": _pct(chg),
            "data_date": _as_text(raw.get("data_date")),
            "confidence": _as_text(raw.get("confidence")),
        }
    return out


def _event(
    title: Any,
    detail: Any = "",
    severity: Any = RISK_LOW,
    *,
    rule_id: Any = "",
    source: Any = "",
) -> Dict[str, Any]:
    return {
        "severity": _severity(severity),
        "title": _as_text(title) or "宏观事件",
        "detail": _as_text(detail),
        "rule_id": _as_text(rule_id),
        "source": _as_text(source),
    }


def _normalise_events(payload: Any, source: str = "") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if isinstance(payload, dict):
        payload = list(payload.values())
    if not isinstance(payload, list):
        return items
    for raw in payload:
        if isinstance(raw, dict):
            items.append(
                _event(
                    raw.get("title") or raw.get("rule_name") or raw.get("name") or raw.get("event"),
                    raw.get("detail") or raw.get("text") or raw.get("summary") or raw.get("description") or "",
                    raw.get("severity") or raw.get("level") or raw.get("risk") or RISK_LOW,
                    rule_id=raw.get("rule_id") or raw.get("id") or "",
                    source=source,
                )
            )
        else:
            items.append(_event(raw, "", RISK_LOW, source=source))
    seen = set()
    unique: List[Dict[str, Any]] = []
    for item in items:
        key = (item["severity"], item["title"], item["detail"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    order = {RISK_HIGH: 0, RISK_MEDIUM: 1, RISK_LOW: 2}
    unique.sort(key=lambda x: order.get(x["severity"], 9))
    return unique[:12]


def _short(text: Any, limit: int = 120) -> str:
    value = re.sub(r"\s+", " ", _as_text(text))
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _signed_pct(value: Optional[float]) -> str:
    if value is None:
        return "缺失"
    return "%+.2f%%" % (value * 100.0)


def _external_brief(external: Dict[str, Dict[str, Any]], limit: int = 3) -> str:
    parts: List[str] = []
    for code in ("a50", "nq100", "nasdaq", "spx", "vix"):
        item = external.get(code)
        if not item or item.get("chg_pct") is None:
            continue
        parts.append("%s %s" % (item.get("label"), _signed_pct(item.get("chg_pct"))))
        if len(parts) >= limit:
            break
    return "、".join(parts)


def _summary_from_events(events: List[Dict[str, Any]], external: Dict[str, Dict[str, Any]], risk: str) -> str:
    parts: List[str] = []
    high = [e for e in events if e["severity"] == RISK_HIGH]
    medium = [e for e in events if e["severity"] == RISK_MEDIUM]
    if high:
        parts.append("%s %d 项" % (high[0]["title"], len(high)))
    if medium:
        parts.append("%s %d 项" % (medium[0]["title"], len(medium)))
    ext = _external_brief(external)
    if ext:
        parts.append("外盘 " + ext)
    if not parts:
        parts.append("本地宏观产出未触发高风险规则")
    return "；".join(parts) + "。风险等级：%s。" % risk


def _make_context(
    *,
    available: bool,
    day: Optional[str],
    report_day: Optional[str],
    events: List[Dict[str, Any]],
    external: Dict[str, Dict[str, Any]],
    risk: str,
    summary: str,
    source: str,
    source_kind: str,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    risk = _risk_from_events(events, external)
    return {
        "schema": SCHEMA_VERSION,
        "available": bool(available),
        "date": day or "",
        "report_date": report_day or "",
        "events": events,
        "external_markets": external,
        "risk_level": risk,
        "summary": summary,
        "warning": HIGH_WARNING if risk == RISK_HIGH else "",
        "source": source,
        "source_kind": source_kind,
        "warnings": list(warnings or []),
    }


def _empty_context(reason: str, now: Optional[datetime] = None, warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    today = _now(now).date().isoformat()
    return _make_context(
        available=False,
        day=today,
        report_day=None,
        events=[],
        external={},
        risk=RISK_LOW,
        summary="%s（%s）" % (MISSING_TEXT, reason),
        source="",
        source_kind="missing",
        warnings=warnings,
    )


def _date_from_name(path: Path) -> Tuple[Optional[str], Optional[str]]:
    match = re.search(r"(20\d{6})(?:_(\d{4}))?", path.name)
    if not match:
        try:
            stamp = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
            return stamp, None
        except Exception:
            return None, None
    raw = match.group(1)
    try:
        return "%s-%s-%s" % (raw[0:4], raw[4:6], raw[6:8]), match.group(2)
    except Exception:
        return None, None


def _parse_daily_json(path: Path) -> Optional[Dict[str, Any]]:
    payload = _json_load(path)
    if payload is None:
        return None
    events = _normalise_events(payload.get("events") or payload.get("alerts"), str(path))
    external = _normalise_external(payload.get("external_markets") or payload.get("overseas"))
    risk = _risk_from_events(events, external)
    summary = _as_text(payload.get("summary")) or _summary_from_events(events, external, risk)
    day = _as_text(payload.get("date") or payload.get("trade_date") or payload.get("report_date"))
    report_day = _as_text(payload.get("report_date") or payload.get("generated_at"))
    if not day:
        day, _ = _date_from_name(path)
    return _make_context(
        available=True,
        day=day or None,
        report_day=report_day or day or None,
        events=events,
        external=external,
        risk=risk,
        summary=summary,
        source=str(path),
        source_kind="json_daily",
    )


def _parse_snapshot_only(snapshot: Dict[str, Any], path: Path) -> Dict[str, Any]:
    external = _normalise_external(snapshot.get("overseas"))
    events: List[Dict[str, Any]] = []
    futures = snapshot.get("futures") or {}
    if isinstance(futures, dict):
        for product, block in futures.items():
            if not isinstance(block, dict):
                continue
            main = block.get("main")
            contracts = {str(c.get("code")): c for c in block.get("contracts") or [] if isinstance(c, dict)}
            contract = contracts.get(str(main)) if main else None
            if not contract and contracts:
                contract = next(iter(contracts.values()))
            if not contract:
                continue
            basis_pct = _pct(contract.get("basis_pct"))
            if basis_pct is not None and basis_pct <= -0.008:
                sev = RISK_HIGH if basis_pct <= -0.010 else RISK_MEDIUM
                events.append(
                    _event(
                        "期指贴水超阈值",
                        "%s %s 基差 %.2f（%s）" % (
                            product, contract.get("code") or "", float(contract.get("basis") or 0), _signed_pct(basis_pct)
                        ),
                        sev,
                        source=str(path),
                    )
                )
    for code, item in external.items():
        chg = item.get("chg_pct")
        if chg is None:
            continue
        if chg <= -0.03:
            events.append(_event("外盘大幅下跌", "%s %s" % (item.get("label"), _signed_pct(chg)), RISK_HIGH, source=str(path)))
        elif chg <= -0.015:
            events.append(_event("外盘明显下跌", "%s %s" % (item.get("label"), _signed_pct(chg)), RISK_MEDIUM, source=str(path)))
    events = _normalise_events(events, str(path))
    risk = _risk_from_events(events, external)
    day = _as_text(snapshot.get("trade_date") or snapshot.get("expected_trade_date"))
    report_day = _as_text(snapshot.get("ingest_ts"))[:10] or day
    return _make_context(
        available=True,
        day=day or None,
        report_day=report_day or None,
        events=events,
        external=external,
        risk=risk,
        summary=_summary_from_events(events, external, risk),
        source=str(path),
        source_kind="snapshot",
    )


def _parse_alert_snapshot(alert_path: Path, snapshot_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    alert = _json_load(alert_path)
    if alert is None:
        return None
    snapshot = _json_load(snapshot_path) if snapshot_path is not None else None
    raw_events = alert.get("alerts") or []
    events: List[Dict[str, Any]] = []
    if isinstance(raw_events, list):
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            events.append(
                _event(
                    raw.get("rule_name") or raw.get("rule_id") or "宏观规则触发",
                    raw.get("text") or raw.get("detail") or "",
                    raw.get("severity"),
                    rule_id=raw.get("rule_id") or "",
                    source=str(alert_path),
                )
            )
    events = _normalise_events(events, str(alert_path))
    external = _normalise_external((snapshot or {}).get("overseas"))
    risk = _risk_from_events(events, external)
    day = _as_text(alert.get("trade_date") or (snapshot or {}).get("trade_date"))
    report_day = _as_text(alert.get("generated_at"))[:10] or day
    return _make_context(
        available=True,
        day=day or None,
        report_day=report_day or None,
        events=events,
        external=external,
        risk=risk,
        summary=_summary_from_events(events, external, risk),
        source=str(alert_path),
        source_kind="json_alerts",
    )


def _markdown_candidates(folder: Path) -> List[Path]:
    patterns = ["简报/*.md", "**/*简报*.md", "*.md"]
    found: List[Path] = []
    for pattern in patterns:
        try:
            found.extend(folder.glob(pattern))
        except Exception:
            continue
    seen = set()
    out: List[Path] = []
    for path in found:
        if path in seen or not path.is_file():
            continue
        name = path.name.casefold()
        if any(word in name for word in ("readme", "说明", "方案", "提示词")):
            continue
        seen.add(path)
        out.append(path)
    return out


def _parse_markdown(path: Path) -> Optional[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    if not text.strip():
        return None
    events: List[Dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip(" \t#*-|")
        if not line or re.fullmatch(r"[-: ]+", line):
            continue
        upper = line.upper()
        if not any(word.upper() in upper for word in _KEYWORDS):
            continue
        severity = RISK_LOW
        if any(word in line for word in _HIGH_WORDS):
            severity = RISK_HIGH
        elif any(word in line for word in _MEDIUM_WORDS):
            severity = RISK_MEDIUM
        title = next((word for word in _KEYWORDS if word.upper() in upper), "宏观事件")
        events.append(_event(title, _short(line, 160), severity, source=str(path)))
    events = _normalise_events(events, str(path))
    risk = _risk_from_events(events, {})

    summary = ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for index, line in enumerate(lines):
        if line.startswith("判断") or line.startswith("结论"):
            for follow in lines[index + 1:]:
                if follow and not follow.startswith("#"):
                    summary = _short(follow, 160)
                    break
        if summary:
            break
    if not summary:
        for line in lines:
            if line.startswith("#") or line.startswith(">"):
                continue
            summary = _short(line, 160)
            if summary:
                break
    if not summary:
        summary = "本地宏观简报无可提取摘要"
    day, _time = _date_from_name(path)
    if not day:
        day = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
    return _make_context(
        available=True,
        day=day,
        report_day=day,
        events=events,
        external={},
        risk=risk,
        summary=summary,
        source=str(path),
        source_kind="markdown",
        warnings=["Markdown 简报模式：外盘涨跌未结构化，external_markets 为空。"] if not events else [],
    )


def _csv_candidates(folder: Path) -> List[Path]:
    try:
        return [p for p in folder.rglob("*.csv") if p.is_file()]
    except Exception:
        return []


def _find_column(fieldnames: Iterable[str], candidates: Tuple[str, ...]) -> Optional[str]:
    for name in fieldnames:
        lower = str(name).strip().casefold()
        if lower in candidates:
            return name
    for name in fieldnames:
        lower = str(name).strip().casefold()
        if any(word in lower for word in candidates):
            return name
    return None


def _parse_csv(path: Path, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except Exception:
        return None
    if not rows:
        return None
    fields = list(rows[0].keys())
    date_col = _find_column(fields, _DATE_COLUMNS)
    severity_col = _find_column(fields, _SEVERITY_COLUMNS)
    title_col = _find_column(fields, _TITLE_COLUMNS)
    detail_col = _find_column(fields, _DETAIL_COLUMNS)
    target = _now(now).date().isoformat()
    if date_col:
        dates = []
        for row in rows:
            raw = _as_text(row.get(date_col))
            match = re.search(r"(20\d{2})[-/.]?(\d{2})[-/.]?(\d{2})", raw)
            if match:
                dates.append("%s-%s-%s" % match.groups())
        if dates:
            target = target if target in dates else max(dates)
    selected = []
    for row in rows:
        raw = _as_text(row.get(date_col)) if date_col else ""
        if raw and target not in raw:
            continue
        title = row.get(title_col) if title_col else "宏观事件"
        detail = row.get(detail_col) if detail_col else "；".join(
            "%s=%s" % (k, v) for k, v in row.items() if v not in (None, "")
        )
        severity = row.get(severity_col) if severity_col else RISK_LOW
        selected.append(_event(title, _short(detail, 160), severity, source=str(path)))
    selected = _normalise_events(selected, str(path))
    risk = _risk_from_events(selected, {})
    summary = "本地宏观事件表 %d 条（日期 %s）。风险等级：%s。" % (len(selected), target, risk)
    return _make_context(
        available=True,
        day=target,
        report_day=target,
        events=selected,
        external={},
        risk=risk,
        summary=summary,
        source=str(path),
        source_kind="csv",
        warnings=["CSV 事件表模式：外盘涨跌未结构化，external_markets 为空。"] if not selected else [],
    )


def _write_cache(context: Dict[str, Any], cache_path: Optional[Path]) -> bool:
    """Best-effort cache write; failure is surfaced as a warning, never raised."""
    path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception as exc:  # noqa: BLE001 - cache failure must not block the card
        warnings = list(context.get("warnings") or [])
        message = "本地宏观摘要缓存写入失败：%s: %s" % (type(exc).__name__, exc)
        if message not in warnings:
            warnings.append(message)
        context["warnings"] = warnings
        return False


def _get_macro_summary_local(
    root: Optional[Path] = None,
    *,
    cache_path: Optional[Path] = None,
    write_cache: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Read the newest local macro artefacts and return one stable dictionary.

    Priority: explicit *_daily.json > alerts + snapshot > Markdown brief >
    CSV event table.  Every branch is guarded; this function never raises.
    """
    warnings: List[str] = []
    try:
        folder = find_macro_dir(root)
        if folder is None:
            ctx = _empty_context("未找到本地“宏观信息”文件夹", now)
            if write_cache:
                _write_cache(ctx, cache_path)
            return ctx

        # 1) explicit daily JSON
        daily_paths: List[Path] = []
        try:
            daily_paths = list(folder.rglob("*_daily.json"))
        except Exception as exc:  # noqa: BLE001 - fall through to other artefacts
            warnings.append("扫描 daily JSON 失败，已降级到其它来源：%s: %s" % (type(exc).__name__, exc))
        daily = _latest(daily_paths)
        if daily is not None:
            ctx = _parse_daily_json(daily)
            if ctx is not None:
                ctx["warnings"] = warnings
                if write_cache:
                    _write_cache(ctx, cache_path)
                return ctx
            warnings.append("daily JSON 解析失败，已尝试后备格式：%s" % daily.name)

        # 2) alerts + snapshots
        alerts = _latest(folder.glob("数据/alerts/*.json"))
        if alerts is None:
            alerts = _latest(folder.glob("**/alerts/*.json"))
        snapshots = _latest(folder.glob("数据/snapshots/**/*.json"))
        if snapshots is None:
            snapshots = _latest(folder.glob("**/snapshots/**/*.json"))
        # The auto macro snapshot lives at the folder root, not under snapshots/.
        root_snapshot = folder / "auto_macro_snapshot.json"
        if not root_snapshot.is_file():
            root_snapshot = None
        # Compare the artefacts own dates instead of trusting whichever source
        # happens to match first: a stale alerts file used to win over a newer
        # snapshot and date the whole macro block months in the past (V7.4.0).

        alert_ctx = None
        if alerts is not None:
            alert_ctx = _parse_alert_snapshot(alerts, snapshots)
            if alert_ctx is None or not alert_ctx.get("events"):
                warnings.append("alerts JSON 解析失败或没有事件，已改试 snapshot：%s" % alerts.name)
                alert_ctx = None
        snapshot_ctxs = []
        for candidate in (snapshots, root_snapshot):
            if candidate is None:
                continue
            payload = _json_load(candidate)
            if payload is None:
                continue
            parsed = _parse_snapshot_only(payload, candidate)
            if parsed.get("events") or parsed.get("external_markets") or parsed.get("date"):
                snapshot_ctxs.append((parsed, candidate))
            else:
                warnings.append("snapshot 未产生可展示的宏观事件，已尝试后备格式：%s" % candidate.name)
        options = []
        if alert_ctx is not None:
            options.append((alert_ctx, alerts))
        options.extend(snapshot_ctxs)
        best = pick_newest(options) if options else None
        if best is not None:
            best_day = str(best["day"] or "")
            ctx = best["ctx"]
            best_path = best["path"]
            skipped = best["skipped"]
            if skipped:
                warnings.append(
                    "已按文件自带日期取最新宏观来源 %s（%s）；更旧的 %s 未采用。"
                    % (best_path.name, best_day or "日期未知", "、".join(skipped)))
            if not ctx.get("events") and alert_ctx is not None and alert_ctx.get("events"):
                # Keep the newer date, but do not silently drop the older events.
                ctx["events"] = alert_ctx.get("events")
                warnings.append(
                    "宏观事件仍来自较早的 %s（%s），已按原日期标注。"
                    % (alerts.name, str(alert_ctx.get("date") or "日期未知")))
            ctx["warnings"] = warnings
            ctx["source_file"] = best_path.name
            if write_cache:
                _write_cache(ctx, cache_path)
            return ctx

        # 3) Markdown brief
        markdown = _latest(_markdown_candidates(folder))
        if markdown is not None:
            ctx = _parse_markdown(markdown)
            if ctx is not None:
                ctx["warnings"] = warnings + list(ctx.get("warnings") or [])
                if write_cache:
                    _write_cache(ctx, cache_path)
                return ctx
            warnings.append("Markdown 简报解析失败，已尝试后备格式：%s" % markdown.name)

        # 4) CSV event table
        csv_file = _latest(_csv_candidates(folder))
        if csv_file is not None:
            ctx = _parse_csv(csv_file, now)
            if ctx is not None:
                ctx["warnings"] = warnings + list(ctx.get("warnings") or [])
                if write_cache:
                    _write_cache(ctx, cache_path)
                return ctx
            warnings.append("CSV 事件表解析失败：%s" % csv_file.name)

        ctx = _empty_context("本地“宏观信息”文件夹内没有可解析的产出", now, warnings)
        ctx["source"] = str(folder)
        if write_cache:
            _write_cache(ctx, cache_path)
        return ctx
    except Exception as exc:  # noqa: BLE001 - macro must never break the app
        ctx = _empty_context("解析宏观信息失败（%s: %s）" % (type(exc).__name__, exc), now, warnings)
        if write_cache:
            _write_cache(ctx, cache_path)
        return ctx


def _load_auto_external(folder: Path) -> Dict[str, Any]:
    """Read 宏观信息/auto_macro_snapshot.json produced by macro_scraper."""
    try:
        path = folder / "auto_macro_snapshot.json"
        if not path.exists():
            matches = list(folder.glob("**/auto_macro_snapshot.json"))
            if not matches:
                return {}
            path = matches[0]
        payload = _json_load(path)
        if not isinstance(payload, dict) or payload.get("schema") != "macro.auto.v1":
            return {}
        items = payload.get("items")
        if not isinstance(items, dict):
            return {}
        external = _normalise_external(items)
        for code, item in external.items():
            raw = items.get(code) if isinstance(items, dict) else None
            if isinstance(raw, dict):
                item["source"] = _as_text(raw.get("source"))
                item["ok"] = bool(raw.get("ok"))
                item["confidence"] = _as_text(raw.get("confidence")) or "auto"
        return {
            "external": external,
            "fetched_at": _as_text(payload.get("fetched_at")),
            "ok_count": payload.get("ok_count"),
            "fail_count": payload.get("fail_count"),
            "path": str(path),
        }
    except Exception as exc:  # noqa: BLE001 - auto snapshot is advisory only
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


def _overlay_auto_external(ctx: Dict[str, Any], folder: Optional[Path]) -> Dict[str, Any]:
    """Prefer the newest automatic overseas snapshot over stale local values."""
    if not isinstance(ctx, dict) or folder is None:
        return ctx
    auto = _load_auto_external(folder)
    if auto.get("error"):
        warnings = list(ctx.get("warnings") or [])
        message = "外盘自动快照读取失败，已保留本地值：%s" % auto["error"]
        if message not in warnings:
            warnings.append(message)
        ctx["warnings"] = warnings
        return ctx
    if not auto or not auto.get("external"):
        return ctx
    merged = dict(ctx.get("external_markets") or {})
    merged.update(auto["external"])
    ctx["external_markets"] = merged
    ctx["auto_external"] = auto
    warnings = list(ctx.get("warnings") or [])
    note = "外盘涨跌来自自动抓取快照（%s）" % (auto.get("fetched_at") or "时间未知")
    if note not in warnings:
        warnings.append(note)
    ctx["warnings"] = warnings
    return ctx


def get_macro_summary(
    root: Optional[Path] = None,
    *,
    cache_path: Optional[Path] = None,
    write_cache: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Local macro summary with the newest auto-fetched overseas snapshot overlay."""
    ctx = _get_macro_summary_local(
        root,
        cache_path=cache_path,
        write_cache=False,
        now=now,
    )
    try:
        folder = find_macro_dir(root)
        ctx = _overlay_auto_external(ctx, folder)
    except Exception as exc:  # noqa: BLE001 - overlay must never break the card
        warnings = list(ctx.get("warnings") or [])
        message = "外盘自动快照叠加失败，已保留本地值：%s: %s" % (type(exc).__name__, exc)
        if message not in warnings:
            warnings.append(message)
        ctx["warnings"] = warnings
    if write_cache:
        _write_cache(ctx, cache_path)
    return ctx


def read_cached_context(cache_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Read the last written macro context (for diagnostics/tests)."""
    path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    return _json_load(path)


# Small aliases kept intentionally explicit for callers/tests.
macro_dir = find_macro_dir
get_summary = get_macro_summary
