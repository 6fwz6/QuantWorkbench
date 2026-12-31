# -*- coding: utf-8 -*-
"""V7.1.0: strategy-lab results read back by the AI prompt.

The lab persists two artifacts: one JSON per walk-forward run (reports/validation/*.json)
and the latest market-sweep cache (reports/validation/sweep_latest.json).  This module
turns them into the 【策略实验室深度验证】 prompt section so the diagnosis cannot ignore
out-of-sample evidence that the user already paid for.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from workbench.core import verdict as lab_verdict

ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT / "reports" / "validation"
SWEEP_PATH = VALIDATION_DIR / "sweep_latest.json"
SCHEMA_VERSION = "v7.1.0"
# V8.4.0: every sweep is also archived by run_id.  The latest cache above stays
# readable so older prompts, tests and bookmarks keep working.
ARCHIVE_SCHEMA_VERSION = "v8.4.0"
SWEEP_ARCHIVE_DIR = VALIDATION_DIR / "sweeps"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

ROBUST_SHARPE = 0.8
TOP_HALF = 0.50


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _code(symbol: Any) -> str:
    return str(symbol or "").split(".")[0].strip()


def _pct(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    if number is None:
        return "暂无"
    return ("%+." + str(int(digits)) + "f%%") % (number * 100.0)


def _num(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    if number is None:
        return "暂无"
    return ("%." + str(int(digits)) + "f") % number


def list_reports(directory: Optional[Path] = None) -> List[Path]:
    """Every persisted lab artifact, newest first; sweep caches excluded."""
    root = Path(directory) if directory is not None else VALIDATION_DIR
    if not root.is_dir():
        return []
    paths = [p for p in root.glob("*.json") if not p.name.startswith("sweep_")]
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return paths


def wfa_for(symbol: Any, directory: Optional[Path] = None) -> Dict[str, Any]:
    """Latest persisted walk-forward payload for one symbol (empty dict if none)."""
    wanted = _code(symbol)
    if not wanted:
        return {}
    for path in list_reports(directory):
        payload = _read_json(path)
        if not payload:
            continue
        if _code(payload.get("symbol")) != wanted:
            continue
        payload = dict(payload)
        payload["report_path"] = str(path)
        return payload
    return {}


def wfa_summary(symbol: Any, directory: Optional[Path] = None) -> Dict[str, Any]:
    """Compact verdict view of the latest WFA for one symbol."""
    payload = wfa_for(symbol, directory)
    if not payload:
        return {"available": False, "symbol": _code(symbol)}
    result = lab_verdict.verdict_from_wfa(payload)
    metrics = payload.get("metrics") or {}
    holdout = payload.get("holdout") or {}
    return {
        "available": True,
        "symbol": _code(payload.get("symbol") or symbol),
        "status": str(payload.get("status") or ""),
        "generated_at": payload.get("generated_at"),
        "report_path": payload.get("report_path"),
        "windows": metrics.get("windows"),
        "trades": metrics.get("trades"),
        "oos_sharpe": _as_float(metrics.get("oos_sharpe")),
        "oos_total_return": _as_float(metrics.get("oos_total_return")),
        "oos_max_dd": _as_float(metrics.get("oos_max_dd")),
        "decay": _as_float(metrics.get("decay")),
        "level": result.get("level"),
        "label": result.get("label"),
        "reasons": list(result.get("reasons") or []),
        "missing": list(result.get("missing") or []),
        "holdout": {
            "status": holdout.get("status"),
            "trades": holdout.get("trades"),
            "sharpe": _as_float(holdout.get("sharpe")),
            "used_at": holdout.get("used_at"),
        },
        "overfit": overfit_summary(payload),
    }


def overfit_summary(payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """PBO / DSR evidence stored next to a WFA run (empty when not computed)."""
    blob = payload if isinstance(payload, dict) else {}
    block = blob.get("overfit") or {}
    pbo_block = block.get("pbo") if isinstance(block.get("pbo"), dict) else {}
    dsr_block = block.get("dsr") if isinstance(block.get("dsr"), dict) else {}
    boot = block.get("bootstrap") if isinstance(block.get("bootstrap"), dict) else {}
    gate = block.get("gate") if isinstance(block.get("gate"), dict) else {}
    pbo = _as_float(pbo_block.get("pbo"))
    dsr = _as_float(dsr_block.get("dsr"))
    return {
        "available": bool(block),
        "status": block.get("status"),
        "pbo": pbo,
        "dsr": dsr,
        "cells": block.get("cells"),
        "windows": block.get("windows"),
        "ruin_prob": _as_float((boot.get("ruin_prob"))),
        "blocked": gate.get("blocked"),
        "reasons": list(gate.get("reasons") or []),
        "line": str(block.get("line") or ""),
    }


def format_overfit_line(summary: Dict[str, Any]) -> str:
    """One prompt line; never lets a missing PBO look like a pass."""
    if not summary.get("available"):
        return "本次未计算 PBO/DSR（策略实验室里勾选“过拟合诊断”后重跑 WFA 才有；未检验不等于通过）。"
    pbo = summary.get("pbo")
    dsr = summary.get("dsr")
    bits = []
    if pbo is None:
        bits.append("PBO 数据不足")
    else:
        bits.append("PBO %.0f%%%s" % (pbo * 100.0, "（>50%，参数是挑出来的）" if pbo > lab_verdict.PBO_LIMIT else ""))
    if dsr is None:
        bits.append("DSR 数据不足")
    else:
        bits.append("DSR %.0f%%%s" % (dsr * 100.0, "（<95%，未跑赢多重检验期望）" if dsr < lab_verdict.DSR_MIN else ""))
    ruin = summary.get("ruin_prob")
    if ruin is not None:
        bits.append("破产概率 %.0f%%" % (ruin * 100.0))
    head = "；".join(bits)
    if summary.get("blocked"):
        return head + "。硬约束：PBO > 50% 或 DSR < 95% 一律判为过拟合，必须给出“放弃”。"
    return head + "。"

def save_sweep(payload: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """Persist the market-sweep cache used by the prompt (atomic replace)."""
    target = Path(path) if path is not None else SWEEP_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = dict(payload or {})
    blob.setdefault("schema_version", SCHEMA_VERSION)
    blob.setdefault("generated_at", datetime.now().isoformat(timespec="seconds"))
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def load_sweep(path: Optional[Path] = None) -> Dict[str, Any]:
    payload = _read_json(Path(path) if path is not None else SWEEP_PATH)
    return payload or {}


def _run_id(value: Any) -> str:
    text = str(value or "").strip()
    return text if _RUN_ID_RE.match(text) else ""


def sweep_archive_path(run_id: Any, directory: Optional[Path] = None) -> Path:
    """Path of one immutable sweep archive; rejects path-like run ids."""
    key = _run_id(run_id)
    if not key:
        raise ValueError("run_id must be 1-64 letters, digits, '-' or '_'")
    root = Path(directory) if directory is not None else SWEEP_ARCHIVE_DIR
    return root / (key + ".json")


def archive_sweep(payload: Dict[str, Any], directory: Optional[Path] = None) -> Path:
    """Persist one sweep under its run_id; an existing file is never replaced."""
    if not isinstance(payload, dict):
        raise ValueError("sweep payload must be a dict")
    key = _run_id(payload.get("run_id"))
    if not key:
        raise ValueError("sweep payload needs a run_id before it can be archived")
    target = sweep_archive_path(key, directory)
    if target.is_file():
        return target
    blob = dict(payload)
    blob.setdefault("schema_version", SCHEMA_VERSION)
    blob["archive_schema_version"] = ARCHIVE_SCHEMA_VERSION
    blob.setdefault("archived_at", datetime.now().astimezone().isoformat(timespec="seconds"))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def sweep_archive_summary(payload: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Small, serialisable header used by batch pickers (never the row table)."""
    blob = payload if isinstance(payload, dict) else {}
    funnel = blob.get("funnel") if isinstance(blob.get("funnel"), dict) else {}
    rows = blob.get("rows") if isinstance(blob.get("rows"), list) else []
    errors = blob.get("errors") if isinstance(blob.get("errors"), list) else []
    requested = funnel.get("requested") or blob.get("requested")
    return {
        "run_id": str(blob.get("run_id") or ""),
        "generated_at": str(blob.get("generated_at") or ""),
        "archived_at": str(blob.get("archived_at") or ""),
        "strategy": str(blob.get("strategy") or ""),
        "caption": str(blob.get("caption") or ""),
        "window": blob.get("window") if isinstance(blob.get("window"), dict) else {},
        "requested": requested,
        "returned": len(rows),
        "errors": len(errors),
        "path": str(path or ""),
        "schema_version": str(blob.get("schema_version") or ""),
    }


def list_sweeps(limit: int = 20, directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Archived sweeps, newest first; corrupt files are skipped, not repaired."""
    root = Path(directory) if directory is not None else SWEEP_ARCHIVE_DIR
    if not root.is_dir() or int(limit) <= 0:
        return []
    paths = [p for p in root.glob("*.json") if _run_id(p.stem)]
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out: List[Dict[str, Any]] = []
    for path in paths:
        payload = _read_json(path)
        if not payload:
            continue
        summary = sweep_archive_summary(payload, path)
        if summary["run_id"] and summary["run_id"] != path.stem:
            continue  # the filename is the archive key; do not trust a mismatched body
        if not summary["run_id"]:
            summary["run_id"] = path.stem
        out.append(summary)
        if len(out) >= int(limit):
            break
    return out


def load_sweep_archive(run_id: Any, directory: Optional[Path] = None) -> Dict[str, Any]:
    """Load one archived sweep by run_id; a mismatched file is not trusted."""
    try:
        path = sweep_archive_path(run_id, directory)
    except ValueError:
        return {}
    payload = _read_json(path)
    if not payload:
        return {}
    stored = str(payload.get("run_id") or path.stem)
    if stored != path.stem:
        return {}
    payload = dict(payload)
    payload.setdefault("run_id", path.stem)
    payload["archive_path"] = str(path)
    return payload


def robust_pool(payload: Optional[Dict[str, Any]] = None, *, min_sharpe: float = ROBUST_SHARPE) -> List[str]:
    """Symbols that are both positive and above the robustness sharpe bar."""
    blob = payload if payload is not None else load_sweep()
    out: List[str] = []
    for row in blob.get("rows") or []:
        sharpe = _as_float(row.get("sharpe"))
        ret = _as_float(row.get("total_return"))
        if sharpe is None or ret is None:
            continue
        if sharpe < float(min_sharpe) or ret <= 0.0:
            continue
        sym = str(row.get("symbol") or "").strip()
        if sym and sym not in out:
            out.append(sym)
    return out


def sweep_position(symbol: Any, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Where one symbol ranks inside the last market sweep."""
    blob = payload if payload is not None else load_sweep()
    rows = list(blob.get("rows") or [])
    wanted = _code(symbol)
    if not rows or not wanted:
        return {"available": False, "symbol": wanted}
    scored = [(str(r.get("symbol") or ""), _as_float(r.get("total_return"))) for r in rows]
    scored = [(s, v) for s, v in scored if s and v is not None]
    if not scored:
        return {"available": False, "symbol": wanted}
    scored.sort(key=lambda item: item[1], reverse=True)
    total = len(scored)
    rank = None
    mine: Optional[float] = None
    for index, (sym, value) in enumerate(scored, start=1):
        if _code(sym) == wanted:
            rank = index
            mine = value
            break
    if rank is None:
        return {"available": False, "symbol": wanted, "total": total}
    pool = set(robust_pool(blob))
    percentile = float(rank) / float(total)
    return {
        "available": True,
        "symbol": wanted,
        "rank": rank,
        "total": total,
        "top_pct": percentile * 100.0,
        "total_return": mine,
        "positive_ratio": (sum(1 for _, v in scored if v > 0.0) / float(total)),
        "in_robust_pool": _code(wanted) in {_code(x) for x in pool},
        "robust_pool_size": len(pool),
        "generated_at": blob.get("generated_at"),
        "strategy": blob.get("strategy"),
    }


def format_wfa_line(summary: Dict[str, Any]) -> str:
    if not summary.get("available"):
        return "尚未进行 WFA 穿越验证，存在过拟合风险。"
    parts = [
        "样本外夏普 %s" % _num(summary.get("oos_sharpe")),
        "IS→OOS %s" % lab_verdict.decay_phrase(summary.get("decay")),
        "判决为：%s %s" % (lab_verdict.ICON.get(str(summary.get("level")), ""), summary.get("label") or "未判决"),
    ]
    detail = ["%s 窗" % _num(summary.get("windows"), 0)]
    if summary.get("oos_total_return") is not None:
        detail.append("样本外收益 %s" % _pct(summary.get("oos_total_return")))
    if summary.get("oos_max_dd") is not None:
        detail.append("最大回撤 %s" % _pct(summary.get("oos_max_dd")))
    if str(summary.get("status") or "") not in ("", "ok"):
        detail.append("状态 %s（不完整，按未通过处理）" % summary.get("status"))
    return "，".join(parts) + "（" + " / ".join(detail) + "）。"


def format_position_line(position: Dict[str, Any]) -> str:
    if not position.get("available"):
        return "全市场海选缓存缺失，无法定位；本次按“未验证”处理，不得当作通过。"
    top = _as_float(position.get("top_pct")) or 100.0
    where = "前 %.1f%%" % top
    if top > 50.0:
        where = "后 %.1f%%（排名 %s/%s）" % (100.0 - top, position.get("rank"), position.get("total"))
    else:
        where = "%s（排名 %s/%s）" % (where, position.get("rank"), position.get("total"))
    pool_text = "属于稳健标的池" if position.get("in_robust_pool") else "不属于稳健标的池"
    return "在全市场海选中，该标的收益处于%s，且%s（本次海选 %s 只，正收益占比 %.1f%%，冻结参数：%s）。" % (
        where, pool_text, position.get("total"),
        (_as_float(position.get("positive_ratio")) or 0.0) * 100.0,
        position.get("strategy") or "未记录",
    )


DECISION_CONSTRAINTS = (
    "1. 如果【WFA 判决】为 ❌ 严重过拟合，或【全市场定位】落在后 50%，无论技术面多好，直接给出“放弃”结论，不得用“技术面强势/题材热度”对冲。",
    "2. 如果该标的通过 WFA 验证（✅ 可实盘候选，或 ⚠️ 需观察但样本外夏普 > 0.8）且在全市场前列（前 50% 且属于稳健标的池），可适度放宽买入条件，但仍受目标价、风控与仓位硬约束。",
    "3. 未跑过 WFA 或没有海选缓存时，必须显式写“策略实验室未验证”，不得把未验证当成通过。",
    "4. 如果【过拟合诊断】给出 PBO > 50% 或 DSR < 95%，该策略的最优参数属于抽样偏差，一律判为“放弃”；PBO/DSR 缺失时只能写“未检验”，不得当作通过。",
)


def prompt_block(symbol: Any, *, directory: Optional[Path] = None, sweep_path: Optional[Path] = None) -> List[str]:
    """Prompt lines for 【策略实验室深度验证】 (Section 3 sub-block)."""
    summary = wfa_summary(symbol, directory)
    position = sweep_position(symbol, load_sweep(sweep_path))
    lines = [
        "### 【策略实验室深度验证】",
        "",
        "> 口径：WFA 为严格时序滚动（训练窗内选参 → 紧随其后的测试窗只做样本外，窗不重叠）；海选为同一套冻结参数在全市场流动性池逐只回测。二者都是样本外证据，优先级高于样本内热力图。",
        "",
        "- 【WFA 判决】：" + format_wfa_line(summary),
        "- 【全市场定位】：" + format_position_line(position),
        "- 【过拟合诊断】：" + format_overfit_line(summary.get("overfit") or {}),
        "- 【决策约束】：",
    ]
    lines.extend("  " + item for item in DECISION_CONSTRAINTS)
    lines.append("")
    return lines


def summarise(symbol: Any, *, directory: Optional[Path] = None, sweep_path: Optional[Path] = None) -> Dict[str, Any]:
    """Machine-readable bundle for tests and callers."""
    return {
        "schema_version": SCHEMA_VERSION,
        "symbol": _code(symbol),
        "wfa": wfa_summary(symbol, directory),
        "position": sweep_position(symbol, load_sweep(sweep_path)),
    }
