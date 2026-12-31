# -*- coding: utf-8 -*-
"""V7.7.0: whole-market diagnosis and screening on top of a market sweep.

The V7.1 sweep answers "which stocks passed this frozen strategy?" but leaves
the user with a raw ranking.  This module turns that artifact into a compact,
auditable diagnosis:

* normalise rows and surface missing / zero-trade / malformed data instead of
  silently treating them as zero;
* classify each row with explicit, user-visible rules (no hidden model score);
* compute a transparent rank score (a research ordering, never a return
  forecast);
* produce a deterministic Chinese diagnosis and a compact LLM evidence pack;
* validate the LLM JSON so it cannot cite a symbol outside the snapshot.

No broker, no live order path, no automatic model call.  This module only reads
an already-computed sweep payload and writes an explicitly requested report.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "market_diagnosis"
SCHEMA_VERSION = "v7.8.0"

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "min_sharpe": 0.50,
    "min_return": 0.0,
    "max_drawdown": 0.35,
    "min_trades": 3.0,
}

STATUS_LABELS = {
    "candidate": "候选",
    "watch": "观察",
    "reject": "落选",
}

VERDICTS = ("重点跟踪", "观察", "回避")

FLAG_LABELS = {
    "no_trades": "零成交",
    "thin_trades": "交易笔数不足",
    "missing_metrics": "指标缺失",
    "low_sharpe": "夏普不足",
    "non_positive_return": "收益不为正",
    "high_drawdown": "回撤超标",
    "extreme_return": "收益极端（待复核）",
    "drawdown_scaled": "回撤字段按百分数归一",
    "invalid_symbol": "代码无效",
}


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_int(value: Any) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(number):
        return 0
    return max(0, int(number))


def _code(value: Any) -> str:
    text = str(value or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    return text.zfill(6) if text.isdigit() else text


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * min(max(float(q), 0.0), 1.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _pct(value: Any, digits: int = 1, signed: bool = True) -> str:
    number = _as_float(value)
    if number is None:
        return "—"
    if signed:
        return ("%+." + str(int(digits)) + "f%%") % (number * 100.0)
    return ("%." + str(int(digits)) + "f%%") % (number * 100.0)


def _num(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    if number is None:
        return "—"
    return ("%." + str(int(digits)) + "f") % number


def _text_list(value: Any, limit: int = 10, width: int = 200) -> List[str]:
    """Accept one string or a list; never iterate a string character by character."""
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    out: List[str] = []
    for item in items:
        text = str(item).strip()[:width]
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _percentile(values: Sequence[float], value: Optional[float]) -> float:
    """Average-rank percentile in [0, 1]; all-equal / empty -> 0.5."""
    if value is None or not values:
        return 0.5
    ordered = sorted(float(item) for item in values)
    if len(ordered) < 2 or ordered[0] == ordered[-1]:
        return 0.5
    below = sum(1 for item in ordered if item < value)
    equal = sum(1 for item in ordered if item == value)
    return min(max((below + 0.5 * equal) / float(len(ordered)), 0.0), 1.0)


def _thresholds(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    cfg = dict(DEFAULT_THRESHOLDS)
    source = overrides if isinstance(overrides, dict) else {}
    for key in ("min_sharpe", "min_return", "max_drawdown", "min_trades"):
        if key not in source:
            continue
        number = _as_float(source.get(key))
        if number is not None:
            cfg[key] = number
    cfg["max_drawdown"] = min(max(cfg["max_drawdown"], 0.0), 1.0)
    cfg["min_trades"] = max(0.0, cfg["min_trades"])
    return cfg


def _normalise_row(raw: Dict[str, Any], index: int, thresholds: Dict[str, float]) -> Dict[str, Any]:
    symbol = _code(raw.get("symbol"))
    total_return = _as_float(raw.get("total_return"))
    sharpe = _as_float(raw.get("sharpe"))
    drawdown_raw = _as_float(raw.get("max_drawdown"))
    drawdown = drawdown_raw
    flags: List[str] = []
    if drawdown is not None and 1.0 < drawdown <= 100.0:
        drawdown = drawdown / 100.0
        flags.append("drawdown_scaled")
    trades = _count(raw.get("trades"))
    if not symbol:
        flags.append("invalid_symbol")
    if trades == 0:
        flags.append("no_trades")
    elif trades is not None and trades < int(thresholds["min_trades"]):
        flags.append("thin_trades")
    if any(value is None for value in (sharpe, total_return, drawdown, trades)):
        flags.append("missing_metrics")
    if sharpe is not None and sharpe < thresholds["min_sharpe"]:
        flags.append("low_sharpe")
    if total_return is not None and total_return <= thresholds["min_return"]:
        flags.append("non_positive_return")
    if drawdown is not None and drawdown > thresholds["max_drawdown"]:
        flags.append("high_drawdown")
    if total_return is not None and abs(total_return) >= 3.0:
        flags.append("extreme_return")

    valid = bool(symbol) and bool(trades) and "missing_metrics" not in flags
    hard_failures = sum(
        1 for flag in ("low_sharpe", "non_positive_return", "high_drawdown", "thin_trades")
        if flag in flags
    )
    if not valid or "invalid_symbol" in flags:
        status = "reject"
    elif hard_failures == 0:
        status = "candidate"
    elif hard_failures == 1:
        status = "watch"
    else:
        status = "reject"

    reasons: List[str] = []
    if "invalid_symbol" in flags:
        reasons.append("代码为空或格式无效")
    if "no_trades" in flags:
        reasons.append("零成交，不能计算有效策略指标")
    if "thin_trades" in flags:
        reasons.append("交易笔数少于 %d，统计不稳定" % int(thresholds["min_trades"]))
    if "missing_metrics" in flags:
        reasons.append("收益、夏普、最大回撤或交易笔数缺失")
    if "low_sharpe" in flags and sharpe is not None:
        reasons.append("夏普 %.2f 低于门槛 %.2f" % (sharpe, thresholds["min_sharpe"]))
    if "non_positive_return" in flags and total_return is not None:
        reasons.append("收益 %s，未站上正收益门槛" % _pct(total_return))
    if "high_drawdown" in flags and drawdown is not None:
        reasons.append("最大回撤 %s 高于门槛 %s" % (_pct(drawdown, signed=False), _pct(thresholds["max_drawdown"], signed=False)))
    if "extreme_return" in flags:
        reasons.append("收益超过 300%，需核对区间、复权与成交假设")
    if not reasons:
        reasons.append("通过当前硬筛选")

    return {
        "symbol": symbol,
        "source_index": index,
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": drawdown,
        "max_drawdown_raw": drawdown_raw,
        "trades": trades,
        "valid": valid,
        "flags": flags,
        "status": status,
        "status_label": STATUS_LABELS[status],
        "reasons": reasons,
        "screen_score": 0.0,
    }


def _score_rows(rows: List[Dict[str, Any]]) -> None:
    valid_rows = [row for row in rows if row.get("valid")]
    sharpes = [float(row["sharpe"]) for row in valid_rows if row.get("sharpe") is not None]
    returns = [float(row["total_return"]) for row in valid_rows if row.get("total_return") is not None]
    drawdowns = [float(row["max_drawdown"]) for row in valid_rows if row.get("max_drawdown") is not None]
    trades = [float(row["trades"]) for row in valid_rows]
    for row in rows:
        if not row.get("valid"):
            row["screen_score"] = 0.0
            continue
        sharpe_pct = _percentile(sharpes, row.get("sharpe"))
        return_pct = _percentile(returns, row.get("total_return"))
        drawdown_pct = _percentile(drawdowns, row.get("max_drawdown"))
        trade_pct = _percentile(trades, float(row.get("trades") or 0))
        # Lower drawdown is better, so invert its percentile.  The weights are
        # deliberately fixed and visible in the UI; they are not fitted.
        score = 100.0 * (
            0.45 * sharpe_pct
            + 0.30 * return_pct
            + 0.15 * (1.0 - drawdown_pct)
            + 0.10 * trade_pct
        )
        row["screen_score"] = round(score, 1)


def _stats(rows: List[Dict[str, Any]], requested: int, errors: Sequence[Any], funnel: Dict[str, Any], thresholds: Dict[str, float]) -> Dict[str, Any]:
    valid = [row for row in rows if row.get("valid")]
    returns = [float(row["total_return"]) for row in valid if row.get("total_return") is not None]
    sharpes = [float(row["sharpe"]) for row in valid if row.get("sharpe") is not None]
    drawdowns = [float(row["max_drawdown"]) for row in valid if row.get("max_drawdown") is not None]
    positive = [row for row in valid if float(row.get("total_return") or 0.0) > 0.0]
    robust = [
        row for row in valid
        if float(row.get("sharpe") or 0.0) >= 0.80 and float(row.get("total_return") or 0.0) > 0.0
    ]
    counts = {
        "candidate": sum(1 for row in rows if row.get("status") == "candidate"),
        "watch": sum(1 for row in rows if row.get("status") == "watch"),
        "reject": sum(1 for row in rows if row.get("status") == "reject"),
    }
    total = len(rows)
    return {
        "requested": int(requested or 0),
        "total": total,
        "valid": len(valid),
        "invalid": total - len(valid),
        "zero_trade": sum(1 for row in rows if "no_trades" in (row.get("flags") or [])),
        "missing_metrics": sum(1 for row in rows if "missing_metrics" in (row.get("flags") or [])),
        "positive": len(positive),
        "positive_ratio": (len(positive) / float(len(valid))) if valid else None,
        "robust": len(robust),
        "candidate": counts["candidate"],
        "watch": counts["watch"],
        "reject": counts["reject"],
        "errors": len(list(errors or [])),
        "coverage_ratio": (total / float(requested)) if requested else (1.0 if total else None),
        "median_return": _quantile(returns, 0.50),
        "mean_return": (sum(returns) / len(returns)) if returns else None,
        "p10_return": _quantile(returns, 0.10),
        "p25_return": _quantile(returns, 0.25),
        "p75_return": _quantile(returns, 0.75),
        "p90_return": _quantile(returns, 0.90),
        "best_return": max(returns) if returns else None,
        "worst_return": min(returns) if returns else None,
        "median_sharpe": _quantile(sharpes, 0.50),
        "p10_sharpe": _quantile(sharpes, 0.10),
        "p90_sharpe": _quantile(sharpes, 0.90),
        "best_sharpe": max(sharpes) if sharpes else None,
        "worst_sharpe": min(sharpes) if sharpes else None,
        "median_drawdown": _quantile(drawdowns, 0.50),
        "p10_drawdown": _quantile(drawdowns, 0.10),
        "p90_drawdown": _quantile(drawdowns, 0.90),
        "min_drawdown": min(drawdowns) if drawdowns else None,
        "max_drawdown": max(drawdowns) if drawdowns else None,
        "thresholds": dict(thresholds),
        "funnel": dict(funnel or {}),
    }


def _breadth(stats: Dict[str, Any]) -> Dict[str, Any]:
    ratio = _as_float(stats.get("positive_ratio"))
    med = _as_float(stats.get("median_return"))
    if ratio is None:
        label = "无有效样本"
        tone = "neutral"
        line = "没有足够的有效样本判断市场宽度。"
    elif ratio >= 0.60:
        label = "宽度偏强"
        tone = "positive"
        line = "多数标的取得正收益，策略在这个窗口更像被市场 beta 推着走。"
    elif ratio >= 0.45:
        label = "分化"
        tone = "mixed"
        line = "正收益比例接近一半，选股与节奏比方向判断更重要。"
    else:
        label = "宽度偏弱"
        tone = "negative"
        line = "多数标的没有正收益，先怀疑策略/窗口是否适配，不要急着从落选池里挑“便宜货”。"
    if med is not None and med < 0 and ratio is not None and ratio >= 0.45:
        line += " 正收益比例不低但中位收益为负，说明少数大赢家拉高了表面宽度。"
    return {"label": label, "tone": tone, "line": line, "positive_ratio": ratio, "median_return": med}


def _count(value: Any) -> Optional[int]:
    number = _as_float(value) if not isinstance(value, bool) else None
    return int(number) if number is not None and number >= 0 and number.is_integer() else None


def is_sweep_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    funnel = payload.get("funnel")
    return (any(isinstance(payload.get(key), list) and bool(payload[key]) for key in ("rows", "errors"))
            or (isinstance(funnel, dict) and bool(_count(funnel.get("requested"))))
            or (isinstance(payload.get("rows"), list) and bool(payload.get("run_id") or _count(payload.get("requested")))))


def build_snapshot(payload: Dict[str, Any], *, thresholds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalise one sweep payload into a screening snapshot.

    A malformed row is kept and flagged; it never becomes a zero-return winner.
    """
    blob = payload if isinstance(payload, dict) else {}
    cfg = _thresholds(thresholds)
    raw_rows = blob.get("rows")
    if not isinstance(raw_rows, list):
        raw_rows = []
    rows = [
        _normalise_row(item if isinstance(item, dict) else {}, index, cfg)
        for index, item in enumerate(raw_rows)
    ]
    _score_rows(rows)
    rows.sort(key=lambda row: (-float(row.get("screen_score") or 0.0), row.get("symbol") or ""))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    errors = blob.get("errors") if isinstance(blob.get("errors"), list) else []
    funnel = blob.get("funnel") if isinstance(blob.get("funnel"), dict) else {}
    requested = _count(funnel.get("requested"))
    requested_source = "funnel"
    if requested is None:
        requested = _count(blob.get("requested"))
        requested_source = "payload"
    if requested is None:
        requested = len(rows) + len(errors)
        requested_source = "estimated"
    stats = _stats(rows, requested, errors, funnel, cfg)
    comparable = bool(requested and requested >= len(rows) + len(errors))
    stats.update(pool_limit=_count(blob.get("limit")), requested_source=requested_source,
                 coverage_ratio=(len(rows) / requested if comparable else None),
                 valid_coverage_ratio=(stats["valid"] / requested if comparable else None),
                 coverage_anomaly=requested < len(rows) + len(errors))
    candidates = [row for row in rows if row.get("status") == "candidate"]
    watch = [row for row in rows if row.get("status") == "watch"]
    rejects = [row for row in rows if row.get("status") == "reject"]
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "market_sweep",
        "data_source": str(blob.get("source") or ""),
        "run_id": str(blob.get("run_id") or ""),
        "costs": blob.get("costs") if isinstance(blob.get("costs"), dict) else {},
        "strategy": str(blob.get("strategy") or ""),
        "caption": str(blob.get("caption") or ""),
        "spec": blob.get("spec") if isinstance(blob.get("spec"), dict) else {},
        "window": blob.get("window") if isinstance(blob.get("window"), dict) else {},
        "generated_at": str(blob.get("generated_at") or ""),
        "thresholds": cfg,
        "stats": stats,
        "breadth": _breadth(stats),
        "rows": rows,
        "candidates": candidates,
        "watch": watch,
        "rejects": rejects,
        "errors": errors[:50],
        "funnel": funnel,
        "data_provenance": blob.get("data_provenance") if isinstance(blob.get("data_provenance"), dict) else {},
        "data_health": blob.get("data_health") if isinstance(blob.get("data_health"), dict) else {},
        "coverage": blob.get("coverage") if isinstance(blob.get("coverage"), dict) else {},
    }


def screen(snapshot: Dict[str, Any], *, top_n: int = 30, include_watch: bool = False) -> List[Dict[str, Any]]:
    """Rows already classified by the snapshot thresholds, in rank order."""
    rows: List[Dict[str, Any]] = list(snapshot.get("candidates") or [])
    if include_watch:
        rows.extend(list(snapshot.get("watch") or []))
    rows.sort(key=lambda row: (-float(row.get("screen_score") or 0.0), row.get("symbol") or ""))
    try:
        limit = max(1, int(top_n))
    except (TypeError, ValueError):
        limit = 30
    return rows[:limit]


def _loser_sample(snapshot: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    return sorted(
        (row for row in (snapshot.get("rejects") or []) if row.get("valid")),
        key=lambda row: (float(row.get("total_return") or 0.0), float(row.get("sharpe") or 0.0), row.get("symbol") or ""),
    )[:max(0, limit)]


def _evidence_ids(snapshot: Dict[str, Any], max_candidates: int = 30, max_losers: int = 10) -> Dict[str, Any]:
    candidates = list(snapshot.get("candidates") or [])[:max(0, max_candidates)]
    losers = _loser_sample(snapshot, max_losers)
    mapping: Dict[str, Dict[str, Any]] = {}
    for index, message in enumerate((
        "E1 样本与覆盖率",
        "E2 市场宽度（正收益比例、中位数）",
        "E3 收益/夏普/回撤分位",
        "E4 候选硬筛选计数",
        "E5 数据质量（零成交、缺失、错误）",
        "E6 策略与窗口元数据",
    ), start=1):
        mapping["E%d" % index] = {"kind": "aggregate", "text": message}
    for index, row in enumerate(candidates, start=1):
        mapping["C%02d" % index] = {"kind": "candidate", "symbol": row.get("symbol"), "text": "候选 %s" % row.get("symbol")}
    for index, row in enumerate(losers, start=1):
        mapping["L%02d" % index] = {"kind": "loser", "symbol": row.get("symbol"), "text": "落选样本 %s" % row.get("symbol")}
    mapping["D1"] = {"kind": "data", "text": "零成交与缺失指标"}
    mapping["D2"] = {"kind": "data", "text": "失败明细与漏斗"}
    mapping["D3"] = {"kind": "data", "text": "单窗口/未做样本外的边界"}
    snapshot["evidence_ids"] = mapping
    return mapping


def diagnose(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic Chinese diagnosis; safe to show without any API key."""
    stats = snapshot.get("stats") or {}
    breadth = snapshot.get("breadth") or _breadth(stats)
    total = int(stats.get("total") or 0)
    valid = int(stats.get("valid") or 0)
    generated = str(snapshot.get("generated_at") or "未记录")
    strategy = str(snapshot.get("caption") or snapshot.get("strategy") or "未命名策略")
    headline = "有效样本 %d/%d，正收益 %s，中位收益 %s，中位夏普 %s。" % (
        valid,
        total,
        _pct(stats.get("positive_ratio"), signed=False),
        _pct(stats.get("median_return")),
        _num(stats.get("median_sharpe")),
    )
    facts = [
        "策略：%s；海选生成时间：%s；请求 %d 只%s，返回 %d 只；返回覆盖 %s，有效覆盖 %s。" % (
            strategy,
            generated,
            int(stats.get("requested") or 0),
            "（估算）" if stats.get("requested_source") == "estimated" else "",
            total,
            _pct(stats.get("coverage_ratio"), signed=False),
            _pct(stats.get("valid_coverage_ratio"), signed=False),
        ),
        "宽度：%s（正收益 %d 只，占比 %s）；收益中位数 %s，10/90 分位 %s / %s。" % (
            breadth.get("label"),
            int(stats.get("positive") or 0),
            _pct(stats.get("positive_ratio"), signed=False),
            _pct(stats.get("median_return")),
            _pct(stats.get("p10_return")),
            _pct(stats.get("p90_return")),
        ),
        "风险：回撤中位数 %s，90 分位 %s；夏普中位数 %s，90 分位 %s。" % (
            _pct(stats.get("median_drawdown"), signed=False),
            _pct(stats.get("p90_drawdown"), signed=False),
            _num(stats.get("median_sharpe")),
            _num(stats.get("p90_sharpe")),
        ),
        "筛选：严格候选 %d 只，观察 %d 只，落选 %d 只；夏普≥0.8 且正收益的稳健池 %d 只。" % (
            int(stats.get("candidate") or 0),
            int(stats.get("watch") or 0),
            int(stats.get("reject") or 0),
            int(stats.get("robust") or 0),
        ),
        "数据质量：零成交 %d 只，指标缺失 %d 只，失败 %d 只（失败不按 0 填充）。" % (
            int(stats.get("zero_trade") or 0),
            int(stats.get("missing_metrics") or 0),
            int(stats.get("errors") or 0),
        ),
    ]
    caveats = [
        "这是单窗口、同一份历史数据上的筛选；没有 WFA、PBO/DSR 或真正样本外验证，不能把排序分当成未来收益。",
        "海选按批次截止日构建流动性池，不是历史指数成分，仍有选择偏差；结果不能外推到全市场。",
        "参数与策略本身是人工选择的；候选多不等于策略有效，先看宽度、回撤与失败样本，再谈个股。",
        "本页只做研究与候选整理，不产生买卖指令，不接券商，实盘开关保持关闭。",
    ]
    if int(stats.get("candidate") or 0) == 0:
        caveats.insert(0, "当前门槛下没有严格候选；这不是“没有机会”，而是这组参数在该窗口没有通过硬条件。")
    if int(stats.get("zero_trade") or 0) > 0:
        caveats.append("零成交标的通常是数据不足、停牌或信号从未触发，不能当成 0 收益的“安全标的”。")
    return {
        "headline": headline,
        "breadth": breadth,
        "facts": facts,
        "caveats": caveats,
        "facts_text": "\n".join("- " + item for item in facts),
        "caveats_text": "\n".join("- " + item for item in caveats),
    }


def _table_line(row: Dict[str, Any], evidence: str) -> str:
    return "| %s | %s | %s | %s | %s | %d | %.1f | %s |" % (
        evidence,
        row.get("symbol") or "—",
        _pct(row.get("total_return")),
        _num(row.get("sharpe")),
        _pct(row.get("max_drawdown"), signed=False),
        int(row.get("trades") or 0),
        float(row.get("screen_score") or 0.0),
        "、".join(str(item) for item in (row.get("flags") or [])) or "无",
    )


def build_llm_prompt(snapshot: Dict[str, Any], *, max_candidates: int = 30, max_losers: int = 10) -> str:
    """Compact evidence pack for an LLM; it never contains the full 1000-row dump."""
    _evidence_ids(snapshot, max_candidates=max_candidates, max_losers=max_losers)
    stats = snapshot.get("stats") or {}
    breadth = snapshot.get("breadth") or {}
    diag = diagnose(snapshot)
    candidates = list(snapshot.get("candidates") or [])[:max(0, max_candidates)]
    losers = _loser_sample(snapshot, max_losers)
    lines = [
        "你是一名严谨的 A 股量化研究助理。下面是一份全市场海选的压缩证据包，请只基于包内数据做诊断。",
        "",
        "## 硬约束",
        "1. 只能引用证据编号（E1-E6、C01...、L01...、D1-D3）；每个结论至少附一个证据编号。",
        "2. 不得编造价格、财报、新闻、行业归属、管理层或目标价；包内没有的信息一律写“数据缺失”。",
        "3. 不得把“候选”写成“买入”，不得给出下单、仓位或收益承诺；本任务只做研究与复核。",
        "4. 必须区分：通过硬筛选 / 接近门槛 / 落选，不得只挑赢家。",
        "5. 只输出一个 JSON 对象，不要 Markdown 代码围栏以外的解释。",
        "",
        "## 元数据 [E6]",
        "- 策略：%s" % (snapshot.get("caption") or snapshot.get("strategy") or "未命名"),
        "- 策略参数：%s" % json.dumps(snapshot.get("spec") or {}, ensure_ascii=False, sort_keys=True),
        "- 行情来源：%s；模拟回测成本设置：%s。" % (
            snapshot.get("data_source") or "旧批次未记录",
            json.dumps(snapshot.get("costs") or {}, ensure_ascii=False, sort_keys=True),
        ),
        "- 窗口：%s" % json.dumps(snapshot.get("window") or {}, ensure_ascii=False, sort_keys=True),
        "- 生成时间：%s；实际请求 %d 只%s，返回 %d 只；流动性池上限：%s。" % (
            snapshot.get("generated_at") or "未记录",
            int(stats.get("requested") or 0),
            "（按返回与失败条数推算）" if stats.get("requested_source") == "estimated" else "",
            int(stats.get("total") or 0),
            stats.get("pool_limit") if stats.get("pool_limit") is not None else "未记录",
        ),
        "",
        "## 市场宽度 [E1][E2][E3]",
        "- 有效样本：%d；正收益：%d（%s）；收益中位数：%s；10/90 分位：%s / %s。" % (
            int(stats.get("valid") or 0),
            int(stats.get("positive") or 0),
            _pct(stats.get("positive_ratio"), signed=False),
            _pct(stats.get("median_return")),
            _pct(stats.get("p10_return")),
            _pct(stats.get("p90_return")),
        ),
        "- 夏普中位数：%s；回撤中位数：%s；回撤 90 分位：%s。" % (
            _num(stats.get("median_sharpe")),
            _pct(stats.get("median_drawdown"), signed=False),
            _pct(stats.get("p90_drawdown"), signed=False),
        ),
        "- 宽度判断：%s；%s" % (breadth.get("label") or "—", breadth.get("line") or ""),
        "",
        "## 硬筛选计数 [E4]",
        "- 门槛：夏普≥%.2f，收益>%.1f%%，回撤≤%.1f%%，笔数≥%d。" % (
            float((snapshot.get("thresholds") or {}).get("min_sharpe") or 0.0),
            float((snapshot.get("thresholds") or {}).get("min_return") or 0.0) * 100.0,
            float((snapshot.get("thresholds") or {}).get("max_drawdown") or 0.0) * 100.0,
            int(float((snapshot.get("thresholds") or {}).get("min_trades") or 0.0)),
        ),
        "- 严格候选 %d；观察 %d；落选 %d；稳健池（夏普≥0.8 且正收益）%d。" % (
            int(stats.get("candidate") or 0),
            int(stats.get("watch") or 0),
            int(stats.get("reject") or 0),
            int(stats.get("robust") or 0),
        ),
        "",
        "## 数据质量 [E5][D1][D2]",
        "- 零成交 %d；指标缺失 %d；失败 %d。" % (
            int(stats.get("zero_trade") or 0),
            int(stats.get("missing_metrics") or 0),
            int(stats.get("errors") or 0),
        ),
        "- 漏斗（存在时）：%s。" % json.dumps({
            key: value for key, value in (snapshot.get("funnel") or {}).items()
            if key in ("requested", "ran", "dropped", "missing", "short", "other", "min_bars")
            and _count(value) is not None
        }, ensure_ascii=False, sort_keys=True),
        "- 失败样本不按 0 收益填充；不推断未提供的失败代码。",
        "",
        "## 候选（按透明排序分，不代表收益预测）",
        "| 证据 | 代码 | 收益 | 夏普 | 回撤 | 笔数 | 排序分 | 标签 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(candidates, start=1):
        lines.append(_table_line(row, "C%02d" % index))
    if not candidates:
        lines.append("| — | 无 | — | — | — | 0 | 0 | 当前门槛下无严格候选 |")
    lines.extend([
        "",
        "## 落选样本（用于反证，不要只总结赢家）",
        "| 证据 | 代码 | 收益 | 夏普 | 回撤 | 笔数 | 排序分 | 标签 |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for index, row in enumerate(losers, start=1):
        lines.append(_table_line(row, "L%02d" % index))
    lines.extend([
        "",
        "## 确定性诊断（可引用，但不要照抄）",
        diag["facts_text"],
        "",
        "## 已知边界 [D3]",
        diag["caveats_text"],
        "",
        "## 输出 JSON schema",
        "{",
        '  "summary": "不超过 120 字的总判断",',
        '  "market_view": "不超过 250 字：宽度、分化、策略适配度，必须引用 E 编号",',
        '  "candidates": [',
        '    {"symbol": "6位代码", "verdict": "重点跟踪|观察|回避", "reasons": ["..."], "risks": ["..."], "evidence": ["C01","E2"]}',
        "  ],",
        '  "data_gaps": ["..."],',
        '  "next_checks": ["..."]',
        "}",
        "",
        "JSON 要求：candidates 只允许出现上面候选表中的代码；最多 20 个；每个 verdict 只能是三个值之一；"
        "reasons/risks 各 1-3 条、每条不超过 80 字；evidence 只能使用已知编号。",
    ])
    return "\n".join(lines)


def validate_llm_report(data: Any, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an LLM answer against the snapshot; unknown codes are hard errors."""
    errors: List[str] = []
    warnings: List[str] = []
    raw = data if isinstance(data, dict) else {}
    if not isinstance(data, dict):
        errors.append("报告不是 JSON 对象")
    evidence = snapshot.get("evidence_ids")
    if not isinstance(evidence, dict):
        evidence = _evidence_ids(snapshot)
    known = {str(item.get("symbol") or "") for item in evidence.values() if item.get("kind") == "candidate"}
    evidence_keys = set(evidence)

    summary = str(raw.get("summary") or "").strip()[:500]
    market_view = str(raw.get("market_view") or "").strip()[:1200]
    if not summary:
        warnings.append("summary 为空")
    if not market_view:
        warnings.append("market_view 为空")

    candidates: List[Dict[str, Any]] = []
    rejected_refs: List[Dict[str, str]] = []
    seen = set()
    items = raw.get("candidates") if isinstance(raw.get("candidates"), list) else []
    for item in items[:20]:
        if not isinstance(item, dict):
            warnings.append("candidates 中有非对象条目，已跳过")
            continue
        symbol = _code(item.get("symbol"))
        if not symbol or symbol not in known:
            errors.append("报告引用了证据包之外的代码：%s" % (symbol or "空"))
            continue
        if symbol in seen:
            warnings.append("重复代码已合并：%s" % symbol)
            continue
        seen.add(symbol)
        verdict = str(item.get("verdict") or "").strip()
        if verdict not in VERDICTS:
            warnings.append("%s 的 verdict 不合法，已改为“观察”" % symbol)
            verdict = "观察"
        reasons = _text_list(item.get("reasons"), limit=3, width=160)
        risks = _text_list(item.get("risks"), limit=3, width=160)
        refs = []
        for ref in _text_list(item.get("evidence"), limit=6, width=80):
            text = str(ref).strip().strip("[]")
            if text and text not in evidence_keys:
                warnings.append("%s 引用了未知证据编号 %s" % (symbol, text))
                rejected_refs.append({"symbol": symbol, "ref": text, "kind": "unknown"})
            elif text and evidence[text].get("symbol") not in (None, "", symbol):
                warnings.append("%s 引用了另一只股票的证据编号 %s" % (symbol, text))
                rejected_refs.append({"symbol": symbol, "ref": text, "kind": "wrong_symbol"})
            elif text:
                refs.append(text)
        if not reasons:
            warnings.append("%s 缺少 reasons" % symbol)
        candidates.append({
            "symbol": symbol,
            "verdict": verdict,
            "reasons": reasons or ["报告未给出理由，需人工复核"],
            "risks": risks or ["报告未给出风险，需人工复核"],
            "evidence": refs[:6],
        })
    if not items:
        warnings.append("报告没有给出候选")
    data_gaps = _text_list(raw.get("data_gaps"), limit=10)
    next_checks = _text_list(raw.get("next_checks"), limit=10)
    clean = {
        "summary": summary,
        "market_view": market_view,
        "candidates": candidates,
        "data_gaps": data_gaps,
        "next_checks": next_checks,
    }
    ok = not errors and bool(summary or market_view or candidates)
    return {
        "ok": ok,
        "errors": errors,
        "warnings": warnings[:30],
        "clean": clean,
        "rejected_refs": rejected_refs,
        "counts": {"candidates": len(candidates), "raw_candidates": len(items)},
    }


def audit_report(report: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Check citation coverage and contradictory verdicts; never silently trusts prose."""
    clean = report.get("clean") if isinstance(report.get("clean"), dict) else report
    rows = {str(row.get("symbol") or ""): row for row in (snapshot.get("rows") or snapshot.get("candidates") or [])
            if row.get("symbol")}
    evidence = snapshot.get("evidence_ids") if isinstance(snapshot.get("evidence_ids"), dict) else {}
    known = set(evidence)
    items = clean.get("candidates") if isinstance(clean.get("candidates"), list) else []
    missing: List[Dict[str, str]] = []
    conflicts: List[Dict[str, str]] = []
    used: Dict[str, int] = {}
    covered = 0
    rejected_refs = report.get("rejected_refs") or []
    for ref in rejected_refs:
        if ref.get("kind") == "wrong_symbol":
            conflicts.append({"symbol": ref["symbol"], "issue": "引用了另一只股票的证据 %s" % ref["ref"]})
    for item in items:
        symbol = str(item.get("symbol") or "")
        refs = [str(ref).strip().strip("[]") for ref in (item.get("evidence") or [])]
        refs = [ref for ref in refs if ref]
        valid_refs = [ref for ref in refs if ref in known and evidence[ref].get("symbol") in (None, "", symbol)]
        for ref in refs:
            used[ref] = used.get(ref, 0) + 1
            if ref in known and ref not in valid_refs:
                conflicts.append({"symbol": symbol, "issue": "引用了另一只股票的证据 %s" % ref})
        if any(evidence[ref].get("symbol") == symbol for ref in valid_refs):
            covered += 1
        elif symbol:
            missing.append({"symbol": symbol, "issue": "没有引用该标的自己的有效证据编号"})
        row = rows.get(symbol) or {}
        status = str(row.get("status") or "")
        verdict = str(item.get("verdict") or "")
        if status == "reject" and verdict == "重点跟踪":
            conflicts.append({"symbol": symbol, "issue": "本地硬筛选为落选，报告却给“重点跟踪”"})
        elif status == "candidate" and verdict == "回避":
            conflicts.append({"symbol": symbol, "issue": "本地硬筛选为候选，报告却给“回避”"})
        elif status == "watch" and verdict == "重点跟踪":
            conflicts.append({"symbol": symbol, "issue": "本地仅观察，报告升级为“重点跟踪”"})
    prefix_counts: Dict[str, int] = {}
    for ref in used:
        prefix = ref[0] if ref else "?"
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
    total = len(items)
    coverage = (covered / total) if total else 0.0
    aggregate_used = any(ref in known and evidence[ref].get("kind") in ("aggregate", "data") for ref in used)
    score = 0.0
    if total:
        score += 55.0 * coverage
        score += 20.0 if aggregate_used else 0.0
        score += 25.0 if not conflicts else max(0.0, 25.0 - 8.0 * len(conflicts))
    else:
        score = 0.0
    warnings: List[str] = []
    if missing:
        warnings.append("%d 个候选没有引用自己的有效证据编号。" % len(missing))
    if conflicts:
        warnings.append("%d 处结论或引用与本地证据冲突，需要人工复核。" % len(conflicts))
    if items and not aggregate_used:
        warnings.append("报告未引用可核对的市场宽度/数据边界（E/D）证据。")
    if total and coverage < 0.8:
        warnings.append("证据覆盖率低于 80%，引用链偏弱。")
    unknown = sorted({ref for ref in used if ref not in known}
                     | {ref["ref"] for ref in rejected_refs if ref.get("kind") == "unknown"})
    if unknown:
        warnings.append("存在未知证据编号：%s" % "、".join(unknown[:8]))
    return {
        "ok": bool(total) and not conflicts and coverage >= 0.8 and not unknown,
        "score": round(score, 1),
        "coverage": coverage,
        "counts": {
            "candidates": total,
            "covered": covered,
            "missing": len(missing),
            "conflicts": len(conflicts),
            "unknown_evidence": len(unknown),
            "aggregate_used": aggregate_used,
        },
        "used": dict(sorted(used.items())),
        "prefix_counts": prefix_counts,
        "missing": missing[:20],
        "conflicts": conflicts[:20],
        "unknown": unknown[:20],
        "warnings": warnings,
    }


def report_markdown(report: Dict[str, Any], snapshot: Dict[str, Any], *, meta: Optional[Dict[str, Any]] = None, names: Optional[Dict[str, str]] = None) -> str:
    names = names or {}
    clean = report.get("clean") if isinstance(report.get("clean"), dict) else report
    stats = snapshot.get("stats") or {}
    lines = [
        "# 全市场诊断报告",
        "",
        "- 策略：%s" % (snapshot.get("caption") or snapshot.get("strategy") or "未命名"),
        "- 生成时间：%s" % (snapshot.get("generated_at") or "未记录"),
        "- 样本：有效 %d / 返回 %d / 请求 %d" % (
            int(stats.get("valid") or 0),
            int(stats.get("total") or 0),
            int(stats.get("requested") or 0),
        ),
        "- 门槛：夏普≥%.2f，收益>%.1f%%，回撤≤%.1f%%，笔数≥%d" % (
            float((snapshot.get("thresholds") or {}).get("min_sharpe") or 0.0),
            float((snapshot.get("thresholds") or {}).get("min_return") or 0.0) * 100.0,
            float((snapshot.get("thresholds") or {}).get("max_drawdown") or 0.0) * 100.0,
            int(float((snapshot.get("thresholds") or {}).get("min_trades") or 0.0)),
        ),
    ]
    if meta:
        lines.append("- 模型：%s / %s" % (meta.get("model") or "未记录", meta.get("endpoint_host") or "未记录"))
        lines.append("- 报告生成时间：%s；快照指纹：%s；调用签名：%s" % (
            meta.get("created_at") or "未记录", meta.get("fingerprint") or "未记录", meta.get("signature") or "未记录",
        ))
    lines.extend([
        "",
        "## 总判断",
        "",
        str(clean.get("summary") or "（模型未给出摘要）"),
        "",
        "## 市场宽度与策略适配",
        "",
        str(clean.get("market_view") or "（模型未给出市场判断）"),
        "",
        "## 候选复核",
        "",
        "| 代码 | 名称 | 结论 | 理由 | 风险 | 证据 |",
        "|---|---|---|---|---|---|",
    ])
    for item in (clean.get("candidates") or []):
        symbol = str(item.get("symbol") or "")
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            symbol,
            names.get(symbol, "—"),
            item.get("verdict") or "观察",
            "；".join(item.get("reasons") or []) or "—",
            "；".join(item.get("risks") or []) or "—",
            "、".join(item.get("evidence") or []) or "—",
        ))
    lines.extend([
        "",
        "## 数据缺口",
        "",
        "\n".join("- " + str(item) for item in (clean.get("data_gaps") or [])) or "- 未列出",
        "",
        "## 下一步人工核查",
        "",
        "\n".join("- " + str(item) for item in (clean.get("next_checks") or [])) or "- 未列出",
        "",
        "---",
        "",
        "本报告是研究辅助，不构成投资建议；候选不是买入指令，不接券商、不自动下单。"
        "所有结论只对应本次单窗口海选，未做样本外验证。",
    ])
    return "\n".join(lines)


def report_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze evidence-linked rows; local liquidity is not part of report evidence."""
    fields = ("source", "data_source", "run_id", "strategy", "caption", "spec", "costs", "window", "generated_at",
              "thresholds", "stats", "breadth", "funnel", "evidence_ids")
    out = {key: snapshot.get(key) for key in fields}
    evidence = snapshot.get("evidence_ids") or {}
    symbols = {item.get("symbol") for item in evidence.values() if item.get("symbol")}
    columns = ("symbol", "total_return", "sharpe", "max_drawdown", "trades", "status", "screen_score", "flags", "reasons")
    out["candidates"] = [{key: row.get(key) for key in columns} for row in (snapshot.get("candidates") or [])
                         if not evidence or row.get("symbol") in symbols][:50]
    out["rows"] = [{key: row.get(key) for key in columns} for row in (snapshot.get("rows") or [])
                   if row.get("symbol") in symbols]
    out["errors"] = (snapshot.get("errors") or [])[:20]
    return out


def report_signature(snapshot_fingerprint: str, prompt: str, cfg: Dict[str, Any]) -> str:
    """Bind exact Prompt and request options; never include keys."""
    options = {key: cfg.get(key) for key in ("provider", "base_url", "model", "temperature", "max_tokens")}
    text = json.dumps([snapshot_fingerprint, prompt, options], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_report(
    report: Dict[str, Any],
    snapshot: Dict[str, Any],
    *,
    prompt: str = "",
    raw_response: str = "",
    meta: Optional[Dict[str, Any]] = None,
    signature: str = "",
    created_at: str = "",
    snapshot_fingerprint: str = "",
    directory: Optional[Path] = None,
) -> Path:
    """Atomically persist one explicitly generated report; return its path."""
    target_dir = Path(directory) if directory is not None else REPORT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "fingerprint": snapshot_fingerprint or fingerprint(snapshot),
        "prompt_signature": str(signature or ""),
        "created_at": str(created_at or now.isoformat(timespec="seconds")),
        "saved_at": now.isoformat(timespec="seconds"),
        "report": report,
        "meta": meta or {},
        "prompt": str(prompt or ""),
        "raw_response": str(raw_response or "")[:200000],
        "snapshot": report_snapshot(snapshot),
    }
    path = target_dir / ("market_diagnosis_%s.json" % now.strftime("%Y%m%d_%H%M%S_%f"))
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_recent_reports(limit: int = 5, directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(directory) if directory is not None else REPORT_DIR
    if not root.is_dir():
        return []
    paths = sorted(root.glob("market_diagnosis_*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    out: List[Dict[str, Any]] = []
    for path in paths[:max(0, int(limit))]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            payload["path"] = str(path)
            out.append(payload)
    return out


THRESHOLD_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict": {
        "label": "严格",
        "note": "只保留高夏普、正收益、低回撤且有足够交易样本的标的。",
        "thresholds": {"min_sharpe": 0.80, "min_return": 0.05, "max_drawdown": 0.25, "min_trades": 5.0},
    },
    "balanced": {
        "label": "均衡",
        "note": "默认门槛；在样本量和候选质量之间取平衡。",
        "thresholds": dict(DEFAULT_THRESHOLDS),
    },
    "loose": {
        "label": "宽松",
        "note": "用于观察弱市里仍有一点点优势的标的，数量会明显变多。",
        "thresholds": {"min_sharpe": 0.20, "min_return": -0.05, "max_drawdown": 0.50, "min_trades": 2.0},
    },
}
PRESET_ORDER = ("strict", "balanced", "loose")

PREFLIGHT_MAX_CHARS = 60000
_PATH_PATTERN = re.compile(r"(?i)(?:[a-z]:\\|/users/|/home/|%userprofile%|local_secrets\.json|config[\\/]local_secrets)")
_SECRET_PATTERN = re.compile(r"(?i)(?:\bsk-[a-z0-9_-]{8,}\b|\bbearer\s+[a-z0-9._-]{8,}\b|\bapi[_-]?key\s*[:=]\s*\S{8,})")
_SIX_DIGIT_PATTERN = re.compile(r"(?<![\d-])(\d{6})(?![\d-])")


def preset_options() -> List[Dict[str, Any]]:
    """UI-friendly copies of the three screening presets."""
    return [
        {
            "key": key,
            "label": str(THRESHOLD_PRESETS[key]["label"]),
            "note": str(THRESHOLD_PRESETS[key]["note"]),
            "thresholds": dict(THRESHOLD_PRESETS[key]["thresholds"]),
        }
        for key in PRESET_ORDER
    ]


def preset_thresholds(name: Any) -> Dict[str, float]:
    """Return a fresh threshold dict for one preset; unknown names raise."""
    key = str(name or "").strip().lower()
    if key not in THRESHOLD_PRESETS:
        raise ValueError("未知筛选预设：%s（可选 %s）" % (str(name), "、".join(PRESET_ORDER)))
    return _thresholds(THRESHOLD_PRESETS[key]["thresholds"])


def sensitivity(payload: Dict[str, Any], presets: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Counts under several threshold sets, so a single cut is not mistaken for truth."""
    keys = [str(item).lower() for item in (presets or PRESET_ORDER)]
    out: List[Dict[str, Any]] = []
    for key in keys:
        if key not in THRESHOLD_PRESETS:
            continue
        cfg = preset_thresholds(key)
        snap = build_snapshot(payload if isinstance(payload, dict) else {}, thresholds=cfg)
        stats = snap.get("stats") or {}
        out.append({
            "preset": key,
            "label": str(THRESHOLD_PRESETS[key]["label"]),
            "note": str(THRESHOLD_PRESETS[key]["note"]),
            "min_sharpe": cfg["min_sharpe"],
            "min_return": cfg["min_return"],
            "max_drawdown": cfg["max_drawdown"],
            "min_trades": cfg["min_trades"],
            "valid": int(stats.get("valid") or 0),
            "candidate": int(stats.get("candidate") or 0),
            "watch": int(stats.get("watch") or 0),
            "reject": int(stats.get("reject") or 0),
            "positive_ratio": stats.get("positive_ratio"),
            "median_sharpe": stats.get("median_sharpe"),
        })
    return out


def _as_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.astimezone()
    return moment.astimezone()


def data_freshness(payload: Dict[str, Any], *, now: Optional[datetime] = None, stale_days: float = 7.0) -> Dict[str, Any]:
    """Describe how old the sweep is; missing/invalid timestamps are treated as stale."""
    generated = (payload or {}).get("generated_at") if isinstance(payload, dict) else None
    moment = _as_datetime(generated)
    current = _as_datetime(now) if now is not None else datetime.now().astimezone()
    if moment is None or current is None:
        return {
            "available": False,
            "generated_at": str(generated or ""),
            "age_days": None,
            "age_text": "未记录",
            "stale": True,
            "future": False,
            "note": "海选没有可解析的生成时间，按过期数据处理。",
        }
    seconds = (current - moment).total_seconds()
    future = seconds < -60.0
    age_days = max(0.0, seconds / 86400.0)
    stale = bool(age_days > max(0.0, float(stale_days))) or future
    if future:
        note = "生成时间晚于本机时间，可能来自另一台机器或时区设置不同。"
    elif stale:
        note = "海选已超过 %.0f 天；市场状态可能变化，请先重跑或降低结论强度。" % max(0.0, float(stale_days))
    else:
        note = "海选时间在 %.0f 天内。" % max(0.0, float(stale_days))
    return {
        "available": True,
        "generated_at": str(generated or ""),
        "age_days": round(age_days, 2),
        "age_text": "%.1f 天" % age_days,
        "stale": stale,
        "future": future,
        "note": note,
    }


LIQUIDITY_WINDOW = 20
LIQUIDITY_SOURCE = "DuckDB daily_bars.turnover"


def _iso_day(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    try:
        return date.fromisoformat(text) if len(text) == 10 else None
    except ValueError:
        return None


def liquidity_cutoff(snapshot: Dict[str, Any]) -> Optional[date]:
    """Never replace an unknown backtest window with today's date."""
    window = snapshot.get("window") or {}
    end, as_of = _iso_day(window.get("end")), _iso_day(window.get("as_of"))
    effective = _iso_day(window.get("effective_end"))
    if effective:
        return min(day for day in (end, as_of, effective) if day is not None)
    if end and as_of:
        return min(end, as_of)
    return end if end and not str(window.get("as_of") or "").strip() else None


def turnover_liquidity(bars: Sequence[Dict[str, Any]], cutoff: date) -> Dict[str, Any]:
    """Average recorded positive turnover of up to 20 most recent symbol bars."""
    by_day = {}
    for bar in bars:
        day = _iso_day(bar.get("date"))
        if day is not None and day <= cutoff:
            by_day[day] = _as_float(bar.get("amount"))
    recent = sorted(by_day.items(), reverse=True)[:LIQUIDITY_WINDOW]
    amounts = [(day, amount) for day, amount in recent if amount is not None and amount > 0]
    return {
        "adv_amount": sum(amount for _, amount in amounts) / len(amounts) if amounts else None,
        "bars": len(recent), "samples": len(amounts), "window": LIQUIDITY_WINDOW,
        "source": LIQUIDITY_SOURCE, "cutoff": cutoff.isoformat(),
        "last_bar": recent[0][0].isoformat() if recent else "",
        "last_amount": amounts[0][0].isoformat() if amounts else "",
        "insufficient": len(amounts) < LIQUIDITY_WINDOW,
        "note": "" if amounts else ("成交额缺失或非正" if recent else "本地区间无日线"),
    }


def liquidity_label(adv_amount: Any) -> str:
    """A coarse ADV label; it never changes the strategy status."""
    value = _as_float(adv_amount)
    if value is None:
        return "未补充"
    if value >= 1e9:
        return "充裕"
    if value >= 2e8:
        return "正常"
    if value >= 5e7:
        return "偏薄"
    return "很薄"


def liquidity_text(adv_amount: Any) -> str:
    value = _as_float(adv_amount)
    if value is None:
        return "—"
    if value >= 1e8:
        return "%.2f 亿" % (value / 1e8)
    if value >= 1e4:
        return "%.0f 万" % (value / 1e4)
    return "%.0f" % value


def attach_liquidity(snapshot: Dict[str, Any], metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Attach local liquidity measurements and distinguish absent from not fetched."""
    data = metrics if isinstance(metrics, dict) else {}
    attached = 0
    rows = snapshot.get("rows") if isinstance(snapshot, dict) else None
    for row in (rows or []):
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "")
        item = data.get(symbol)
        if not isinstance(item, dict):
            continue
        adv = _as_float(item.get("adv_amount"))
        row["adv_amount"] = adv
        row["last_close"] = _as_float(item.get("last_close"))
        row["liquidity_bars"] = _as_int(item.get("bars"))
        row["liquidity_window"] = _as_int(item.get("window"))
        row["liquidity_source"] = str(item.get("source") or "")
        row["liquidity_insufficient"] = bool(item.get("insufficient"))
        for key in ("cutoff", "last_bar", "last_amount", "samples", "note"):
            row["liquidity_" + key] = item.get(key)
        row["liquidity_label"] = liquidity_label(adv) if adv is not None else "不可得"
        attached += int(adv is not None)
    total = len(rows or [])
    return {"attached": attached, "missing": max(0, total - attached), "total": total}


def fingerprint(snapshot: Dict[str, Any], *, include_screen: bool = True) -> str:
    """Identify the batch, optionally including the editable screen; omit local enrichment."""
    rows = []
    for row in (snapshot.get("rows") or []):
        if not isinstance(row, dict):
            continue
        rows.append({
            "symbol": str(row.get("symbol") or ""),
            "total_return": row.get("total_return"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "trades": row.get("trades"),
            "status": row.get("status") if include_screen else None,
            "flags": row.get("flags") if include_screen else None,
        })
    rows.sort(key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
    payload = {
        "schema_version": str(snapshot.get("schema_version") or SCHEMA_VERSION),
        "source": str(snapshot.get("source") or ""),
        "strategy": str(snapshot.get("strategy") or ""),
        "caption": str(snapshot.get("caption") or ""),
        "data_source": str(snapshot.get("data_source") or ""),
        "run_id": str(snapshot.get("run_id") or ""),
        "spec": snapshot.get("spec") or {},
        "costs": snapshot.get("costs") or {},
        "funnel": snapshot.get("funnel") or {},
        "errors": snapshot.get("errors") or [],
        "error_count": (snapshot.get("stats") or {}).get("errors"),
        "requested": (snapshot.get("stats") or {}).get("requested"),
        "pool_limit": (snapshot.get("stats") or {}).get("pool_limit"),
        "window": snapshot.get("window") or {},
        "generated_at": str(snapshot.get("generated_at") or ""),
        "thresholds": (snapshot.get("thresholds") or {}) if include_screen else {},
        "rows": rows,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(blob.encode("utf-8")).hexdigest()


def diagnosis_markdown(
    snapshot: Dict[str, Any],
    *,
    names: Optional[Dict[str, str]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Deterministic, model-free summary of the screen; safe to export alone."""
    names = names or {}
    diag = diagnose(snapshot)
    stats = snapshot.get("stats") or {}
    cfg = snapshot.get("thresholds") or {}
    rows = list(snapshot.get("candidates") or [])
    lines = [
        "# 全市场诊断摘要（本地规则，无模型）",
        "",
        "- 策略：%s" % (snapshot.get("caption") or snapshot.get("strategy") or "未命名"),
        "- 海选生成时间：%s" % (snapshot.get("generated_at") or "未记录"),
        "- 快照指纹：%s" % fingerprint(snapshot),
        "- 门槛：夏普≥%.2f，收益>%.1f%%，回撤≤%.1f%%，笔数≥%d" % (
            float(cfg.get("min_sharpe") or 0.0),
            float(cfg.get("min_return") or 0.0) * 100.0,
            float(cfg.get("max_drawdown") or 0.0) * 100.0,
            int(float(cfg.get("min_trades") or 0.0)),
        ),
        "- 样本：有效 %d / 返回 %d / 请求 %d；正收益占比 %s；收益中位数 %s；夏普中位数 %s" % (
            int(stats.get("valid") or 0),
            int(stats.get("total") or 0),
            int(stats.get("requested") or 0),
            _pct(stats.get("positive_ratio"), signed=False),
            _pct(stats.get("median_return")),
            _num(stats.get("median_sharpe")),
        ),
        "- 分类：候选 %d / 观察 %d / 落选 %d / 零成交 %d / 失败 %d" % (
            int(stats.get("candidate") or 0),
            int(stats.get("watch") or 0),
            int(stats.get("reject") or 0),
            int(stats.get("zero_trade") or 0),
            int(stats.get("errors") or 0),
        ),
    ]
    window = snapshot.get("window") or {}
    cutoff = liquidity_cutoff(snapshot)
    lines.extend([
        "- 批次来源：%s；回测行情：%s；批次 ID：%s" % (
            (meta or {}).get("source") or "未记录", snapshot.get("data_source") or "未记录", snapshot.get("run_id") or "未记录",
        ),
        "- 请求窗口：%s 至 %s；决策日：%s；有效截止：%s" % (
            window.get("start") or "未记录", window.get("end") or "未记录", window.get("as_of") or "未记录",
            cutoff.isoformat() if cutoff else "未记录",
        ),
        "- 策略参数：%s；回测成本：%s" % (json.dumps(snapshot.get("spec") or {}, ensure_ascii=False, sort_keys=True),
                                            json.dumps(snapshot.get("costs") or {}, ensure_ascii=False, sort_keys=True)),
    ])
    if (meta or {}).get("note"):
        lines.append("- 说明：%s" % str(meta["note"]))
    lines.extend([
        "",
        "## 判断",
        "",
        str(diag.get("headline") or "暂无。"),
        "",
        str(diag.get("facts_text") or ""),
        "",
        "## 候选",
        "",
        "| 排名 | 代码 | 名称 | 收益% | 夏普 | 回撤% | 笔数 | 排序分 | 标签 |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    if not rows:
        lines.append("| — | — | — | — | — | — | — | — | 当前门槛下没有候选 |")
    for row in rows:
        labels = "、".join(FLAG_LABELS.get(str(flag), str(flag)) for flag in (row.get("flags") or [])) or "—"
        lines.append("| %d | %s | %s | %s | %s | %s | %d | %.1f | %s |" % (
            int(row.get("rank") or 0),
            str(row.get("symbol") or ""),
            str(names.get(str(row.get("symbol"))) or "—").replace("|", "／"),
            _pct(row.get("total_return")),
            _num(row.get("sharpe")),
            _pct(row.get("max_drawdown"), signed=False),
            int(row.get("trades") or 0),
            float(row.get("screen_score") or 0.0),
            labels.replace("|", "／"),
        ))
    lines.extend([
        "",
        "## 边界",
        "",
        str(diag.get("caveats_text") or "- 暂无。"),
        "",
        "本摘要只复用一次单窗口海选的统计结果，不是未来收益预测，不构成投资建议，不产生买卖指令。",
    ])
    return "\n".join(lines)


def preflight_prompt(prompt: str, *, snapshot: Dict[str, Any], secret: str = "", max_chars: int = PREFLIGHT_MAX_CHARS) -> Dict[str, Any]:
    """Check a prompt before it leaves the machine; warnings never block by themselves."""
    text = str(prompt or "")
    errors: List[str] = []
    warnings: List[str] = []
    issues: List[Dict[str, str]] = []
    if not text.strip():
        errors.append("Prompt 为空。")
        issues.append({"level": "error", "code": "empty", "message": "Prompt 为空。"})
    limit = max(1000, int(max_chars or PREFLIGHT_MAX_CHARS))
    if len(text) > limit:
        errors.append("Prompt 有 %d 字符，超过预检上限 %d。" % (len(text), limit))
        issues.append({"level": "error", "code": "too_long", "message": "Prompt 超过预检上限。"})
    if _PATH_PATTERN.search(text):
        errors.append("检测到本机路径或密钥文件路径；请先删除后再外发。")
        issues.append({"level": "error", "code": "local_path", "message": "包含本机路径。"})
    if _SECRET_PATTERN.search(text) or (str(secret or "").strip() and str(secret).strip() in text):
        errors.append("检测到疑似 API Key；Prompt 不应包含密钥。")
        issues.append({"level": "error", "code": "secret", "message": "包含疑似密钥。"})
    known = {str(row.get("symbol") or "") for row in (snapshot.get("rows") or []) if isinstance(row, dict)}
    codes = []
    seen = set()
    for code in _SIX_DIGIT_PATTERN.findall(text):
        if code not in seen:
            seen.add(code)
            codes.append(code)
    unknown = [code for code in codes if known and code not in known]
    if unknown:
        warnings.append("发现 %d 个不在本次海选样本里的 6 位数字（可能是日期或外部代码），请核对：%s" % (
            len(unknown), "、".join(unknown[:10])
        ))
        issues.append({"level": "warning", "code": "unknown_codes", "message": "存在未知 6 位数字。"})
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "issues": issues,
        "counts": {
            "chars": len(text),
            "estimated_tokens": int(math.ceil(len(text) / 1.6)) if text else 0,
            "codes": len(codes),
            "unknown_codes": len(unknown),
        },
    }


__all__ = [
    "SCHEMA_VERSION", "DEFAULT_THRESHOLDS", "STATUS_LABELS", "VERDICTS", "FLAG_LABELS",
    "THRESHOLD_PRESETS", "PRESET_ORDER", "PREFLIGHT_MAX_CHARS",
    "is_sweep_payload", "build_snapshot", "screen", "diagnose", "build_llm_prompt",
    "validate_llm_report", "report_markdown", "report_snapshot", "report_signature", "save_report", "load_recent_reports",
    "preset_options", "preset_thresholds", "sensitivity", "data_freshness",
    "liquidity_cutoff", "turnover_liquidity", "liquidity_label", "liquidity_text", "attach_liquidity", "fingerprint",
    "diagnosis_markdown", "preflight_prompt", "audit_report",
]
