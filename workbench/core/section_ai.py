"""Cross-page AI evidence packs for macro, market, sectors and radar review.

The module is deterministic: it turns page payloads into a compact evidence
list (E1, E2, ...), builds a prompt, validates the model reply and audits the
citations. It never calls a model itself and never produces trade instructions.

Version: V8.0.0
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCHEMA_VERSION = "v8.0.0"

SECTION_MACRO = "macro"
SECTION_MARKET = "market"
SECTION_SECTORS = "sectors"
SECTION_REVIEW = "review"
SECTIONS = (SECTION_MACRO, SECTION_MARKET, SECTION_SECTORS, SECTION_REVIEW)

_PERCENT_RE = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*%")
_DATE_RE = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")
_SAMPLE_RE = re.compile(r"样本\s*([\d,]+)")

SECTION_LABELS = {
    SECTION_MACRO: "宏观环境",
    SECTION_MARKET: "大盘温度",
    SECTION_SECTORS: "板块轮动",
    SECTION_REVIEW: "雷达复盘",
}

SECTION_ALIASES = {
    "宏观": SECTION_MACRO,
    "宏观分析": SECTION_MACRO,
    "macro": SECTION_MACRO,
    "大盘": SECTION_MARKET,
    "大盘分析": SECTION_MARKET,
    "market": SECTION_MARKET,
    "板块": SECTION_SECTORS,
    "板块分析": SECTION_SECTORS,
    "sector": SECTION_SECTORS,
    "sectors": SECTION_SECTORS,
    "复盘": SECTION_REVIEW,
    "review": SECTION_REVIEW,
}

VERDICTS = {
    SECTION_MACRO: ("偏多", "中性", "偏空", "数据不足"),
    SECTION_MARKET: ("进攻", "均衡", "防守", "数据不足"),
    SECTION_SECTORS: ("主线清晰", "轮动加快", "普跌退潮", "数据不足"),
    SECTION_REVIEW: ("有效", "待观察", "样本不足"),
}

CONFIDENCES = ("高", "中", "低")
DEFAULT_MAX_PROMPT_CHARS = 60000
REPORT_ROOT = Path(__file__).resolve().parents[2] / "reports" / "section_ai"

__all__ = [
    "SCHEMA_VERSION", "SECTION_MACRO", "SECTION_MARKET", "SECTION_SECTORS", "SECTION_REVIEW",
    "SECTIONS", "SECTION_LABELS", "VERDICTS", "CONFIDENCES", "DEFAULT_MAX_PROMPT_CHARS",
    "REPORT_ROOT", "normalize_section", "section_label", "verdict_options",
    "build_evidence", "fingerprint", "build_prompt", "prompt_stats", "validate_report",
    "audit_report", "report_markdown", "save_report", "load_recent_reports",
]


def normalize_section(value: Any) -> str:
    """Normalise a section name; unknown names raise ValueError."""
    name = str(value or "").strip()
    if name in SECTIONS:
        return name
    alias = SECTION_ALIASES.get(name.lower()) or SECTION_ALIASES.get(name)
    if alias:
        return alias
    raise ValueError("未知的研究模块：%s" % name)


def section_label(value: Any) -> str:
    try:
        return SECTION_LABELS[normalize_section(value)]
    except ValueError:
        return str(value or "")


def verdict_options(value: Any) -> List[str]:
    try:
        return list(VERDICTS[normalize_section(value)])
    except ValueError:
        return ["数据不足"]


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _pct(value: Any, digits: int = 2, signed: bool = True) -> str:
    number = _number(value)
    if number is None:
        return "—"
    pattern = "%+." + str(digits) + "f%%" if signed else "%." + str(digits) + "f%%"
    return pattern % number


def _ratio_pct(value: Any, digits: int = 2, signed: bool = True) -> str:
    """Format a 0–1 ratio as percentage points (review metrics are fractions)."""
    number = _number(value)
    if number is None:
        return "—"
    return _pct(number * 100.0, digits, signed)


def _num(value: Any, digits: int = 2) -> str:
    number = _number(value)
    if number is None:
        return "—"
    return ("%." + str(digits) + "f") % number


def _money(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "—"
    if abs(number) >= 1e8:
        return "%.2f 亿" % (number / 1e8)
    if abs(number) >= 1e4:
        return "%.0f 万" % (number / 1e4)
    return "%.0f" % number


def _text_list(value: Any, limit: int = 12, width: int = 240) -> List[str]:
    """Convert lists/dicts/scalars into short text items without char iteration."""
    out: List[str] = []
    if value is None:
        return out
    if isinstance(value, dict):
        iterable: Iterable[Any] = list(value.values())
    elif isinstance(value, (list, tuple, set)):
        iterable = list(value)
    else:
        iterable = [value]
    for item in iterable:
        if isinstance(item, dict):
            piece = item.get("text") or item.get("summary") or item.get("label") or item.get("name")
            if piece is None:
                piece = json.dumps(item, ensure_ascii=False, default=str)
        else:
            piece = item
        text = str(piece or "").strip()
        if text:
            out.append(text[:width])
        if len(out) >= limit:
            break
    return out


def _pick(payload: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in payload and payload.get(key) not in (None, ""):
            return payload.get(key)
    return default


def _temperature(value: Any) -> tuple:
    if isinstance(value, dict):
        return value.get("score"), value.get("label") or value.get("text") or ""
    return value, ""


def _evidence(eid: str, label: str, value: Any) -> Dict[str, str]:
    return {"id": eid, "label": label, "value": str(value).strip() or "无记录"}


def _macro_evidence(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    view = payload.get("view") if isinstance(payload.get("view"), dict) else {}
    def pick(*keys: str, default: Any = None) -> Any:
        for source in (payload, view):
            if isinstance(source, dict):
                for key in keys:
                    if source.get(key) not in (None, ""):
                        return source.get(key)
        return default

    as_of = pick("as_of", "date", "macro_day", "report_time", default="未记录")
    stale = _number(pick("stale_days"))
    source = str(pick("source", "source_label", default="未记录"))
    risk = str(pick("risk", "risk_level", default="未记录"))
    summary = "；".join(_text_list(pick("summary", "facts", "headline"), limit=6)) or "未提供摘要"
    external_raw = pick("external", "items", "external_markets", default=[])
    external_lines: List[str] = []
    if isinstance(external_raw, dict):
        external_raw = [dict(value, key=key) for key, value in external_raw.items() if isinstance(value, dict)]
    if isinstance(external_raw, list):
        for item in external_raw[:12]:
            if isinstance(item, dict):
                label = str(item.get("label") or item.get("key") or item.get("name") or "指标")
                last = _num(item.get("last", item.get("value")))
                change = _pct(item.get("chg_pct", item.get("change_pct")))
                external_lines.append("%s %s（%s）" % (label, last, change))
            else:
                external_lines.append(str(item)[:120])
    external_text = "；".join(external_lines) or "无外部市场记录"
    events = "；".join(_text_list(pick("events", "event_lines"), limit=8)) or "无事件记录"
    futures = str(pick("futures", "futures_text", default="")).strip()
    warnings = "；".join(_text_list(pick("warnings", "gaps", "missing"), limit=6)) or "未记录数据缺口"
    stale_text = ("%d 天前" % int(stale)) if stale is not None else "未知"
    return [
        _evidence("E1", "数据时点", "宏观日 %s；数据滞后 %s；来源 %s" % (as_of, stale_text, source)),
        _evidence("E2", "风险等级", risk),
        _evidence("E3", "核心摘要", summary),
        _evidence("E4", "外部市场", external_text),
        _evidence("E5", "事件与期货", (events + ("；" + futures if futures else ""))[:600]),
        _evidence("E6", "数据缺口", warnings),
    ]


def _market_evidence(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    as_of = _pick(payload, "trade_date", "as_of", "date", default="未记录")
    source = str(_pick(payload, "source_label", "source", default="未记录"))
    fallback = bool(payload.get("fallback"))
    score, label = _temperature(_pick(payload, "temperature", default={}))
    up = _num(_pick(payload, "up", "up_count"), 0)
    down = _num(_pick(payload, "down", "down_count"), 0)
    flat = _num(_pick(payload, "flat", "flat_count"), 0)
    limit_up = _num(_pick(payload, "limit_up"), 0)
    limit_down = _num(_pick(payload, "limit_down"), 0)
    total = _num(_pick(payload, "total"), 0)
    median = _pct(_pick(payload, "median_pct"))
    gt3 = _num(_pick(payload, "gt3"), 0)
    lt3 = _num(_pick(payload, "lt3"), 0)
    up_ratio = _pct((_number(_pick(payload, "up_ratio")) or 0.0) * 100.0, 1, signed=False)
    ma20 = _pct((_number(_pick(payload, "ma20_above_ratio")) or 0.0) * 100.0, 1, signed=False)
    series = payload.get("series") if isinstance(payload.get("series"), list) else []
    trend = "无序列"
    if series:
        temps = []
        for row in series[-30:]:
            value = row.get("temperature") if isinstance(row, dict) else None
            if isinstance(value, dict):
                value = value.get("score")
            number = _number(value)
            if number is not None:
                temps.append(number)
        if len(temps) >= 2:
            trend = "近 %d 个交易日温度 %s → %s（变化 %s）" % (
                len(temps), _num(temps[0], 1), _num(temps[-1], 1), _num(temps[-1] - temps[0], 1))
        elif temps:
            trend = "近 %d 个交易日温度 %s" % (len(temps), _num(temps[-1], 1))
    gaps = _text_list(_pick(payload, "fallback_note", "warnings", "gaps"), limit=5)
    gap_text = "；".join(gaps) or ("使用了备用数据源" if fallback else "未记录数据缺口")
    return [
        _evidence("E1", "交易日与来源", "%s；来源 %s%s" % (as_of, source, "；备用数据" if fallback else "")),
        _evidence("E2", "市场温度", "%s（%s）" % (_num(score, 1), label or "无标签")),
        _evidence("E3", "涨跌家数", "上涨 %s / 下跌 %s / 平盘 %s；涨停 %s / 跌停 %s；样本 %s" % (
            up, down, flat, limit_up, limit_down, total)),
        _evidence("E4", "涨跌分布", "中位涨幅 %s；涨超 3%% %s 家 / 跌超 3%% %s 家；上涨占比 %s" % (median, gt3, lt3, up_ratio)),
        _evidence("E5", "均线与序列", "MA20 上方占比 %s；%s" % (ma20, trend)),
        _evidence("E6", "数据口径", gap_text),
    ]


def _sector_name(row: Dict[str, Any]) -> str:
    return str(row.get("name") or row.get("sector") or row.get("code") or "未命名")


def _sector_line(row: Dict[str, Any]) -> str:
    return "%s %s（领涨 %s %s）" % (
        _sector_name(row), _pct(row.get("pct")), row.get("leader") or "—", _pct(row.get("leader_pct")))


def _sectors_evidence(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    as_of = _pick(payload, "as_of", "trade_date", "date", default="未记录")
    source = str(_pick(payload, "source_label", "source", default="未记录"))
    rows = payload.get("sectors") if isinstance(payload.get("sectors"), list) else []
    clean = [row for row in rows if isinstance(row, dict)]
    ranked = sorted(clean, key=lambda row: _number(row.get("pct")) if _number(row.get("pct")) is not None else -999.0, reverse=True)
    top = ranked[:8]
    bottom = sorted(clean, key=lambda row: _number(row.get("pct")) if _number(row.get("pct")) is not None else 999.0)[:5]
    flows = [row for row in clean if _number(row.get("flow")) is not None]
    flow_text = "；".join("%s %s" % (_sector_name(row), _money(row.get("flow"))) for row in sorted(
        flows, key=lambda row: _number(row.get("flow")) or 0.0, reverse=True)[:6]) or "资金流数据不可用"
    leaders = "；".join("%s 领涨 %s %s" % (_sector_name(row), row.get("leader") or "—", _pct(row.get("leader_pct")))
                       for row in top[:6]) or "无领涨股记录"
    official = payload.get("official") if isinstance(payload.get("official"), list) else []
    official_text = "；".join(
        "%s %s" % (item.get("name") or item.get("concept") or "概念", _pct(item.get("pct")))
        for item in official[:8] if isinstance(item, dict)) or "无本地官方概念记录"
    breadth = ""
    if top:
        up_count = sum(int(_number(row.get("up_count")) or 0) for row in clean)
        down_count = sum(int(_number(row.get("down_count")) or 0) for row in clean)
        breadth = "板块内上涨合计 %d / 下跌合计 %d；" % (up_count, down_count)
    return [
        _evidence("E1", "时点与来源", "%s；来源 %s；板块数 %d" % (as_of, source, len(clean))),
        _evidence("E2", "涨幅前列", "；".join(_sector_line(row) for row in top) or "无板块数据"),
        _evidence("E3", "跌幅前列", "；".join(_sector_line(row) for row in bottom) or "无板块数据"),
        _evidence("E4", "资金流", flow_text),
        _evidence("E5", "领涨结构", breadth + (leaders or "无领涨股记录")),
        _evidence("E6", "官方概念", official_text),
    ]


def _review_evidence(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    overall = payload.get("overall") if isinstance(payload.get("overall"), dict) else {}
    horizons = overall.get("horizons") if isinstance(overall.get("horizons"), dict) else {}
    horizon_lines = []
    for key in ("1", "3", "5", "10"):
        row = horizons.get(key) if isinstance(horizons.get(key), dict) else {}
        if row:
            horizon_lines.append("T+%s：样本 %s，超额胜率 %s，平均超额 %s" % (
                key, row.get("samples", "—"), _ratio_pct(row.get("win_rate_excess")), _ratio_pct(row.get("avg_excess"))))
    strategies = payload.get("strategies") if isinstance(payload.get("strategies"), list) else []
    strategy_lines = []
    for row in strategies[:6]:
        if isinstance(row, dict):
            strategy_lines.append("%s：批次 %s，信号 %s，T+3 样本 %s，超额胜率 %s，平均超额 %s" % (
                row.get("strategy_label") or row.get("strategy") or "未标注",
                row.get("batches", "—"), row.get("triggered", "—"), row.get("t3_samples", "—"),
                _ratio_pct(row.get("t3_win_rate")), _ratio_pct(row.get("t3_excess"))))
    environment = payload.get("environment") if isinstance(payload.get("environment"), dict) else {}
    env_lines = []
    for name in ("temperature", "macro_risk"):
        rows = environment.get(name) if isinstance(environment.get(name), list) else []
        for row in rows[:4]:
            if isinstance(row, dict):
                env_lines.append("%s %s：信号 %s，T+3 超额 %s" % (
                    name, row.get("bucket") or row.get("label") or "—", row.get("items_total", "—"),
                    _ratio_pct(row.get("t3_excess", row.get("avg_excess")))))
    batches = payload.get("batches") if isinstance(payload.get("batches"), list) else []
    batch_lines = []
    for batch in batches[-8:]:
        if isinstance(batch, dict):
            stats = batch.get("stats") if isinstance(batch.get("stats"), dict) else {}
            batch_lines.append("%s %s：信号 %s，T+3 超额 %s" % (
                batch.get("scan_date") or "—", batch.get("strategy_label") or batch.get("strategy") or "未标注",
                batch.get("triggered", stats.get("triggered", "—")), _ratio_pct(stats.get("t3_excess"))))
    diagnosis = payload.get("diagnosis")
    return [
        _evidence("E1", "样本规模", "批次 %s；触发信号 %s；有入场价 %s" % (
            summary.get("batches", "—"), summary.get("items_total", "—"), summary.get("items_with_entry", "—"))),
        _evidence("E2", "综合表现", "综合超额胜率 %s；平均超额 %s；最佳持有周期 %s" % (
            _ratio_pct(summary.get("overall_win_rate_excess")), _ratio_pct(summary.get("avg_excess")),
            summary.get("best_horizon_label") or "—")),
        _evidence("E3", "分周期表现", "；".join(horizon_lines) or "无分周期样本"),
        _evidence("E4", "策略维度", "；".join(strategy_lines) or "旧批次未标注策略"),
        _evidence("E5", "环境归因", "；".join(env_lines) or "无环境归因"),
        _evidence("E6", "批次明细", "；".join(batch_lines) or "无批次明细"),
        _evidence("E7", "自动诊断", "；".join(_text_list(diagnosis, limit=6)) or "无诊断文本"),
    ]


def build_evidence(section: Any, payload: Any) -> List[Dict[str, str]]:
    """Turn one page payload into an ordered evidence list."""
    name = normalize_section(section)
    data = payload if isinstance(payload, dict) else {}
    if name == SECTION_MACRO:
        return _macro_evidence(data)
    if name == SECTION_MARKET:
        return _market_evidence(data)
    if name == SECTION_SECTORS:
        return _sectors_evidence(data)
    return _review_evidence(data)


def _canonical(payload: Any, depth: int = 0) -> Any:
    if depth > 6:
        return "…"
    if isinstance(payload, dict):
        return {str(key): _canonical(value, depth + 1) for key, value in sorted(payload.items(), key=lambda pair: str(pair[0]))}
    if isinstance(payload, (list, tuple)):
        return [_canonical(item, depth + 1) for item in payload[:200]]
    if isinstance(payload, float):
        return round(payload, 6)
    if isinstance(payload, (str, int, bool)) or payload is None:
        return payload
    return str(payload)


def fingerprint(section: Any, payload: Any) -> str:
    """Stable 32-char digest of the evidence payload."""
    try:
        name = normalize_section(section)
    except ValueError:
        name = str(section or "")
    raw = json.dumps({"section": name, "payload": _canonical(payload)}, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _prompt_header(section: str) -> str:
    label = SECTION_LABELS[section]
    verdicts = " / ".join(VERDICTS[section])
    return (
        "你是量化研究助手，只负责把已计算好的证据整理成可复核的研读摘要，不做预测，不给买卖建议。\n\n"
        "研究模块：%s（%s）\n"
        "任务：基于下方证据包，写一份简短、可核对的中文研读报告。\n\n"
        "硬性要求：\n"
        "1. 只能使用证据包里的数字和事实，不得引入外部数据、新闻或记忆中的行情。\n"
        "2. 每个 key_point 必须列出它引用的证据编号（如 E1、E3），不能引用不存在的编号。\n"
        "3. 证据不足时直接写“数据不足”，不要猜。\n"
        "4. 不提供目标价、仓位、买卖点、收益率承诺或任何交易指令。\n"
        "5. verdict 只能从这些值里选：%s。\n"
        "6. confidence 只能是 高 / 中 / 低。\n"
        "7. 只输出一个 JSON 对象，不要 Markdown 代码围栏，不要额外解释。\n"
        "8. 全部使用简体中文；summary 控制在 200 字以内，key_points 3-6 条。\n\n"
        "输出 JSON 结构：\n"
        "{\n"
        "  \"section\": \"%s\",\n"
        "  \"summary\": \"一句话结论\",\n"
        "  \"verdict\": \"%s\",\n"
        "  \"confidence\": \"中\",\n"
        "  \"key_points\": [\n"
        "    {\"text\": \"事实或判断\", \"evidence\": [\"E1\", \"E3\"]}\n"
        "  ],\n"
        "  \"evidence\": [\"E1\", \"E3\"],\n"
        "  \"risks\": [\"风险或反例\"],\n"
        "  \"next_checks\": [\"下一步需要人工核对什么\"]\n"
        "}\n\n"
        "证据包：\n"
    ) % (label, section, verdicts, section, VERDICTS[section][0])


def _prompt_tail(section: str) -> str:
    return (
        "\n\n输出前自检：\n"
        "- summary 是否只依赖上面的证据？\n"
        "- 每个 key_point 是否都有存在的证据编号？\n"
        "- verdict 是否在允许集合内？\n"
        "- 是否混入了买卖建议、目标价或收益承诺？若有，删掉。\n"
        "- 是否只输出了一个 JSON 对象？\n"
    )


def build_prompt(section: Any, payload: Any, *, max_chars: int = DEFAULT_MAX_PROMPT_CHARS) -> str:
    """Build the section prompt; long evidence is trimmed, the rules stay intact."""
    name = normalize_section(section)
    evidence = build_evidence(name, payload)
    body_lines = []
    for item in evidence:
        body_lines.append("[%s] %s：%s" % (item["id"], item["label"], item["value"]))
    header = _prompt_header(name)
    tail = _prompt_tail(name)
    body = "\n".join(body_lines)
    budget = max(1000, int(max_chars) - len(header) - len(tail) - 80)
    if len(body) > budget:
        body = body[:budget].rstrip() + "\n…（证据过长，已截断；请只依据保留部分作答）"
    return header + body + tail


def prompt_stats(prompt: Any, evidence: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    text = str(prompt or "")
    items = list(evidence or [])
    return {
        "chars": len(text),
        "lines": text.count("\n") + 1 if text else 0,
        "estimated_tokens": int(math.ceil(len(text) / 1.6)) if text else 0,
        "evidence_count": len(items),
    }


def _clean_evidence_ids(value: Any) -> List[str]:
    if value is None:
        return []
    raw = value if isinstance(value, (list, tuple, set)) else [value]
    out: List[str] = []
    for item in raw:
        text = str(item or "").strip().upper()
        if text and text not in out:
            out.append(text)
    return out


def validate_report(report: Any, section: Any, *, evidence_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Validate a model reply against allowed verdicts and real evidence ids."""
    name = normalize_section(section)
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(report, dict):
        return {
            "ok": False, "errors": ["模型返回不是 JSON 对象。"], "warnings": [], "clean": {},
            "counts": {"points": 0, "with_evidence": 0, "unknown_evidence": 0},
        }
    valid_ids = {str(item).upper() for item in (evidence_ids or []) if str(item).strip()}
    summary = str(report.get("summary") or "").strip()
    if not summary:
        errors.append("缺少 summary。")
    allowed = VERDICTS[name]
    verdict = str(report.get("verdict") or "").strip()
    if verdict not in allowed:
        warnings.append("verdict “%s” 不在允许集合内，已改为“数据不足”。" % (verdict or "空"))
        verdict = "数据不足" if "数据不足" in allowed else allowed[-1]
    confidence = str(report.get("confidence") or "").strip()
    if confidence not in CONFIDENCES:
        if confidence:
            warnings.append("confidence “%s” 非法，已改为“中”。" % confidence)
        confidence = "中"
    points_raw = report.get("key_points")
    points: List[Dict[str, Any]] = []
    unknown: List[str] = []
    if not isinstance(points_raw, list):
        if points_raw is not None:
            warnings.append("key_points 不是列表，已忽略。")
        points_raw = []
    for item in points_raw[:12]:
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("point") or item.get("summary") or "").strip()
            ids = _clean_evidence_ids(item.get("evidence") or item.get("evidence_ids") or item.get("id"))
        else:
            text = str(item or "").strip()
            ids = []
        if not text:
            continue
        known = [eid for eid in ids if not valid_ids or eid in valid_ids]
        for eid in ids:
            if valid_ids and eid not in valid_ids and eid not in unknown:
                unknown.append(eid)
        points.append({"text": text[:500], "evidence": known})
    if not points:
        warnings.append("key_points 为空。")
    global_ids = _clean_evidence_ids(report.get("evidence"))
    for eid in global_ids:
        if valid_ids and eid not in valid_ids and eid not in unknown:
            unknown.append(eid)
    if unknown:
        warnings.append("引用了不存在的证据编号：%s。" % "、".join(unknown))
    clean = {
        "section": name,
        "summary": summary[:1200],
        "verdict": verdict,
        "confidence": confidence,
        "key_points": points,
        "evidence": global_ids,
        "risks": _text_list(report.get("risks"), limit=8, width=300),
        "next_checks": _text_list(report.get("next_checks"), limit=8, width=300),
    }
    with_evidence = sum(1 for point in points if point["evidence"])
    return {
        "ok": not errors and bool(points),
        "errors": errors,
        "warnings": warnings,
        "clean": clean,
        "counts": {"points": len(points), "with_evidence": with_evidence, "unknown_evidence": len(unknown)},
    }


def _quantitative_checks(report: Any, evidence: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Flag the common ways a model report breaks the evidence units.

    This is intentionally conservative: it only reports 100x percent conflicts,
    dates absent from the evidence pack and sample counts far from every
    evidenced sample. It never rewrites the report.
    """
    report_parts: List[str] = []
    if isinstance(report, dict):
        report_parts.append(str(report.get("summary") or ""))
        for key in ("key_points", "risks", "next_checks"):
            raw = report.get(key)
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict):
                        report_parts.append(str(item.get("text") or item.get("point") or ""))
                    else:
                        report_parts.append(str(item or ""))
    report_text = " ".join(part for part in report_parts if part)
    evidence_text = " ".join(
        "%s %s" % (item.get("label") or "", item.get("value") or "")
        for item in evidence if isinstance(item, dict)
    )

    def _numbers(pattern: "re.Pattern[str]", text: str) -> List[float]:
        values: List[float] = []
        for raw in pattern.findall(text):
            token = str(raw).replace(",", "")
            try:
                value = float(token)
            except (TypeError, ValueError):
                continue
            if value not in values:
                values.append(value)
        return values

    report_pcts = _numbers(_PERCENT_RE, report_text)
    evidence_pcts = _numbers(_PERCENT_RE, evidence_text)
    percent_conflicts: List[str] = []
    for value in report_pcts:
        if any(abs(other - value) <= max(0.05, abs(value) * 0.01) for other in evidence_pcts):
            continue
        scaled = [other for other in evidence_pcts
                  if abs(other - value * 100.0) <= max(0.15, abs(other) * 0.012)
                  or abs(value - other * 100.0) <= max(0.15, abs(value) * 0.012)]
        if scaled:
            percent_conflicts.append(
                "报告写 %.4g%%，证据是 %.4g%%，两者相差约 100 倍，疑似把比例当成百分数或反之。" % (value, scaled[0])
            )
        if len(percent_conflicts) >= 5:
            break

    report_dates = sorted(set(_DATE_RE.findall(report_text)))
    evidence_dates = set(_DATE_RE.findall(evidence_text))
    date_conflicts = ["报告日期 %s 不在证据包中，请人工核对时点。" % value
                      for value in report_dates if value not in evidence_dates][:5]

    report_samples = [int(value) for value in _numbers(_SAMPLE_RE, report_text)]
    evidence_samples = [int(value) for value in _numbers(_SAMPLE_RE, evidence_text)]
    sample_conflicts: List[str] = []
    if report_samples and evidence_samples:
        for value in report_samples:
            threshold = max(1, int(round(value * 0.01)))
            if not any(abs(other - value) <= threshold for other in evidence_samples):
                sample_conflicts.append(
                    "报告写的样本数 %d 与证据包中的样本数（%s）都对不上，请核对统计口径。"
                    % (value, "、".join(str(other) for other in evidence_samples[:5]))
                )
            if len(sample_conflicts) >= 5:
                break

    return {
        "ok": not (percent_conflicts or date_conflicts or sample_conflicts),
        "percent_values_report": len(report_pcts),
        "percent_values_evidence": len(evidence_pcts),
        "report_dates": len(report_dates),
        "evidence_dates": len(evidence_dates),
        "report_samples": len(report_samples),
        "evidence_samples": len(evidence_samples),
        "percent_conflicts": percent_conflicts,
        "date_conflicts": date_conflicts,
        "sample_conflicts": sample_conflicts,
    }


def audit_report(report: Any, evidence: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Citation coverage and conflict-free audit for one section report."""
    items = report.get("key_points") if isinstance(report, dict) else []
    items = items if isinstance(items, list) else []
    valid = {str(item.get("id") or "").upper() for item in evidence if isinstance(item, dict)}
    valid.discard("")
    used: List[str] = []
    missing: List[str] = []
    unknown: List[str] = []
    covered = 0
    for index, point in enumerate(items, start=1):
        ids = []
        if isinstance(point, dict):
            ids = [str(eid or "").upper() for eid in (point.get("evidence") or [])]
        known = [eid for eid in ids if eid in valid]
        if known:
            covered += 1
        else:
            missing.append("P%d" % index)
        for eid in ids:
            if eid and eid not in valid and eid not in unknown:
                unknown.append(eid)
            if eid and eid in valid and eid not in used:
                used.append(eid)
    global_ids = report.get("evidence") if isinstance(report, dict) else []
    for eid in global_ids if isinstance(global_ids, list) else []:
        text = str(eid or "").upper()
        if text in valid:
            if text not in used:
                used.append(text)
        elif text and text not in unknown:
            unknown.append(text)
    total = len(items)
    coverage = (covered / total) if total else 0.0
    score = 30.0 if not total else 45.0 + 40.0 * coverage + min(15.0, len(used) * 3.0) - min(15.0, len(unknown) * 3.0)
    warnings: List[str] = []
    checks = _quantitative_checks(report, evidence)
    if checks["percent_conflicts"]:
        warnings.append("百分比量纲可能不一致：%s" % "；".join(checks["percent_conflicts"][:3]))
    if checks["date_conflicts"]:
        warnings.append("报告日期不在证据包中：%s" % "；".join(checks["date_conflicts"][:3]))
    if checks["sample_conflicts"]:
        warnings.append("样本数核对不一致：%s" % "；".join(checks["sample_conflicts"][:3]))
    score -= min(9.0, 3.0 * len(checks["percent_conflicts"]) + 2.0 * len(checks["date_conflicts"]) + 2.0 * len(checks["sample_conflicts"]))
    score = int(round(max(0.0, min(100.0, score))))
    if not total:
        warnings.append("没有可审计的要点。")
    elif coverage < 0.6:
        warnings.append("证据覆盖率 %.0f%%，少于六成要点带引用。" % (coverage * 100))
    if unknown:
        warnings.append("存在未知证据编号：%s。" % "、".join(unknown))
    if total and not used:
        warnings.append("所有要点都没有引用证据包。")
    return {
        "ok": bool(total) and coverage >= 0.6 and not unknown,
        "score": score,
        "coverage": round(coverage, 4),
        "counts": {
            "points": total,
            "covered": covered,
            "missing": len(missing),
            "unknown_evidence": len(unknown),
            "aggregate_used": len(used),
        },
        "used": used,
        "missing": missing,
        "unknown": unknown,
        "warnings": warnings,
        "checks": checks,
        "quantitative_ok": checks["ok"],
    }


def _meta_line(meta: Optional[Dict[str, Any]]) -> str:
    data = meta if isinstance(meta, dict) else {}
    bits = []
    if data.get("model"):
        bits.append("模型 %s" % data["model"])
    if data.get("endpoint_host"):
        bits.append("接口 %s" % data["endpoint_host"])
    if data.get("elapsed_ms") is not None:
        bits.append("耗时 %sms" % data["elapsed_ms"])
    if data.get("estimated_cost") is not None:
        bits.append("预估成本 %.4f" % float(data["estimated_cost"]))
    if data.get("fingerprint"):
        bits.append("证据指纹 %s" % data["fingerprint"])
    return " · ".join(bits)


def report_markdown(
    section: Any,
    report: Any,
    evidence: Sequence[Dict[str, Any]],
    *,
    meta: Optional[Dict[str, Any]] = None,
    audit: Optional[Dict[str, Any]] = None,
) -> str:
    """Render one validated report as a self-contained Markdown file."""
    name = normalize_section(section)
    label = SECTION_LABELS[name]
    data = report if isinstance(report, dict) else {}
    lines = ["# %s · AI 研读报告" % label, ""]
    meta_text = _meta_line(meta)
    if meta_text:
        lines += ["_%s_" % meta_text, ""]
    lines.append("> 本报告只整理本地证据，不构成投资建议，不产生买卖指令，也不预测收益。")
    lines.append("")
    lines.append("**结论：%s**　**置信度：%s**" % (data.get("verdict") or "数据不足", data.get("confidence") or "低"))
    lines.append("")
    summary = str(data.get("summary") or "").strip()
    if summary:
        lines += ["## 摘要", "", summary, ""]
    points = data.get("key_points") if isinstance(data.get("key_points"), list) else []
    if points:
        lines += ["## 关键要点", ""]
        for index, point in enumerate(points, start=1):
            if isinstance(point, dict):
                text = str(point.get("text") or "").strip()
                ids = "、".join(str(eid) for eid in (point.get("evidence") or []))
            else:
                text, ids = str(point), ""
            suffix = ("（证据 %s）" % ids) if ids else "（无引用）"
            lines.append("%d. %s%s" % (index, text, suffix))
        lines.append("")
    for title, key in (("风险与反例", "risks"), ("下一步核对", "next_checks")):
        rows = data.get(key) if isinstance(data.get(key), list) else []
        if rows:
            lines += ["## %s" % title, ""]
            lines += ["- %s" % row for row in rows]
            lines.append("")
    if audit:
        lines += [
            "## 证据审计", "",
            "- 得分：%s / 100" % audit.get("score", "—"),
            "- 覆盖率：%.0f%%（%s / %s 条要点带引用）" % (
                float(audit.get("coverage") or 0.0) * 100.0,
                (audit.get("counts") or {}).get("covered", 0),
                (audit.get("counts") or {}).get("points", 0)),
            "- 使用证据：%s" % ("、".join(audit.get("used") or []) or "无"),
        ]
        for warning in audit.get("warnings") or []:
            lines.append("- ⚠️ %s" % warning)
        lines.append("")
    if evidence:
        lines += ["## 证据附录", ""]
        for item in evidence:
            lines.append("- **%s · %s**：%s" % (item.get("id"), item.get("label"), item.get("value")))
        lines.append("")
    lines.append("---")
    lines.append("生成方式：本地证据包 + 单次模型调用（仅在用户点击后）。数据与结论需人工复核。")
    return "\n".join(lines)


def _atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)
    return path


def save_report(
    section: Any,
    report: Any,
    *,
    evidence: Optional[Sequence[Dict[str, Any]]] = None,
    prompt: str = "",
    meta: Optional[Dict[str, Any]] = None,
    root: Optional[Path] = None,
) -> Path:
    """Persist one validated report under reports/section_ai."""
    name = normalize_section(section)
    stamp = datetime.now(timezone.utc).astimezone()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "section": name,
        "section_label": SECTION_LABELS[name],
        "created_at": stamp.isoformat(timespec="seconds"),
        "fingerprint": (meta or {}).get("fingerprint") if isinstance(meta, dict) else "",
        "report": report if isinstance(report, dict) else {},
        "evidence": list(evidence or []),
        "meta": meta if isinstance(meta, dict) else {},
        "prompt_chars": len(str(prompt or "")),
    }
    directory = Path(root) if root is not None else REPORT_ROOT
    filename = "%s_%s_%06d.json" % (name, stamp.strftime("%Y%m%d_%H%M%S"), stamp.microsecond)
    return _atomic_write(directory / filename, json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def load_recent_reports(section: Any, *, limit: int = 5, root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Newest saved reports for one section; unreadable files are skipped."""
    name = normalize_section(section)
    directory = Path(root) if root is not None else REPORT_ROOT
    if not directory.exists():
        return []
    files = sorted(directory.glob("%s_*.json" % name), key=lambda path: path.name, reverse=True)
    out: List[Dict[str, Any]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            data["path"] = str(path)
            out.append(data)
        if len(out) >= max(1, int(limit)):
            break
    return out
