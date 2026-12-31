# -*- coding: utf-8 -*-
"""V7.5.0 experiment registry: normalise stored backtest runs and compare them.

Every run the workbench saves under ``reports/workbench_runs/*.json`` carries a
``manifest`` with data provenance, parameters and metrics.  This module turns
those files into a comparable table without guessing anything: missing fields
stay ``None`` and are rendered as ``-`` by the UI.

Design rules:
- read-only; never mutate a stored run;
- a corrupt/partial JSON is skipped, not fatal;
- comparisons warn when data, cost model or period differ, because then the
  metric gap is not attributable to the strategy alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

RUNS_DIR = Path(__file__).resolve().parents[2] / "reports" / "workbench_runs"

METRICS: Tuple[str, ...] = (
    "sharpe", "annual_return", "total_return", "max_drawdown",
    "win_rate", "trades", "round_trips", "exposure",
    "buy_and_hold_return", "final_equity", "max_drawdown_duration_days",
)

# Metric deltas shown in the compare tab.  Direction says which way is better.
DELTA_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("sharpe", "夏普", "up"),
    ("annual_return", "年化收益", "up"),
    ("max_drawdown", "最大回撤", "down"),
    ("win_rate", "胜率", "up"),
    ("trades", "成交笔数", "flat"),
)


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN
        return None
    return out


def _int(value: Any) -> Optional[int]:
    out = _num(value)
    return int(out) if out is not None else None


def load_run(path: Path) -> Optional[Dict[str, Any]]:
    """Load one run JSON; return the manifest dict or None when unusable."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    manifest = payload.get("manifest")
    if not isinstance(manifest, dict):
        return None
    item = dict(manifest)
    item["_path"] = str(path)
    # Keep the post-run audit and the equity length when present; both are
    # useful as trust signals in the table.
    audit = payload.get("audit")
    if isinstance(audit, dict):
        item["_audit"] = audit
    equity = payload.get("equity")
    if isinstance(equity, list):
        item["_equity_points"] = len(equity)
    return item


def scan_runs(directory: Optional[Path] = None, *, limit: int = 500) -> List[Dict[str, Any]]:
    """Scan a run directory newest-first, skipping corrupt files."""
    root = Path(directory) if directory is not None else RUNS_DIR
    if not root.exists():
        return []
    rows: List[Dict[str, Any]] = []
    files = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files[: max(0, int(limit))]:
        item = load_run(path)
        if item is not None:
            rows.append(item)
    rows.sort(key=lambda it: str(it.get("created_at") or ""), reverse=True)
    return rows


def _flatten(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            name = "%s.%s" % (prefix, key) if prefix else str(key)
            _flatten(name, value[key], out)
    elif isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(list(value), ensure_ascii=False, sort_keys=True)
    else:
        out[prefix] = value


def config_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = _manifest_data(payload)
    params = payload.get("parameters") or {}
    flat: Dict[str, Any] = {}
    if isinstance(params, dict):
        _flatten("", params, flat)
    return flat


def _manifest_data(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Accept either a raw run file or an already-unwrapped manifest."""
    manifest = payload.get("manifest")
    if isinstance(manifest, dict):
        merged = dict(manifest)
        if "_path" in payload:
            merged["_path"] = payload["_path"]
        if "_audit" in payload:
            merged["_audit"] = payload["_audit"]
        elif isinstance(payload.get("audit"), dict):
            merged["_audit"] = payload["audit"]
        return merged
    return payload


def normalise(payload: Dict[str, Any]) -> Dict[str, Any]:
    """One flat, display-ready record. Unknown values stay None."""
    payload = _manifest_data(payload)
    metrics = payload.get("metrics") or {}
    period = payload.get("period") or {}
    params = payload.get("parameters") or {}
    spec = params.get("strategy_spec") or {}
    audit = payload.get("_audit") or {}
    fees = params.get("fee_model") or {}
    row: Dict[str, Any] = {
        "run_id": payload.get("run_id"),
        "created_at": payload.get("created_at"),
        "label": payload.get("label"),
        "symbol": payload.get("symbol"),
        "name": payload.get("name"),
        "strategy": spec.get("type") if isinstance(spec, dict) else None,
        "cost_bps": _num(params.get("cost_bps")),
        "cost_mode": params.get("cost_mode"),
        "commission_rate": _num(fees.get("commission_rate")),
        "stamp_duty": _num(fees.get("stamp_duty")),
        "initial_cash": _num(params.get("initial_cash")),
        "position_pct": _num(params.get("position_pct")),
        "t_plus_1": params.get("t_plus_1"),
        "limit_filter": params.get("limit_filter"),
        "bars": _int(period.get("bars")),
        "first": period.get("first"),
        "last": period.get("last"),
        "data_sha": payload.get("data_sha"),
        "data_source": payload.get("data_source"),
        "audit_passed": audit.get("passed") if isinstance(audit, dict) else None,
        "path": payload.get("_path"),
    }
    for key in METRICS:
        row[key] = _num(metrics.get(key))
    row["trades"] = _int(metrics.get("trades"))
    row["round_trips"] = _int(metrics.get("round_trips"))
    row["max_drawdown_duration_days"] = _int(metrics.get("max_drawdown_duration_days"))
    return row


def to_frame(items: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    rows = [normalise(item) for item in items]
    if not rows:
        return pd.DataFrame(columns=["created_at", "symbol", "strategy"] + list(METRICS))
    return pd.DataFrame(rows)


def compare_tokens(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """The fields that must match before metric differences are meaningful."""
    return (
        row.get("symbol"), row.get("strategy"), row.get("first"), row.get("last"),
        row.get("cost_bps"), row.get("data_sha"), row.get("initial_cash"),
    )


def compare(items: Sequence[Dict[str, Any]], baseline_index: int = 0) -> Dict[str, Any]:
    """Normalised rows plus per-metric deltas and comparability warnings."""
    rows = [normalise(item) for item in items]
    if not rows:
        return {"rows": [], "baseline": None, "deltas": [], "warnings": [
            "没有可对比的回测记录。"
        ], "config_diff": {}, "comparable": False}
    base_idx = min(max(int(baseline_index), 0), len(rows) - 1)
    base = rows[base_idx]
    dims = ("symbol", "strategy", "first", "last", "cost_bps", "data_sha", "initial_cash")
    labels = {
        "symbol": "标的", "strategy": "策略", "first": "起始日", "last": "结束日",
        "cost_bps": "成本(bps)", "data_sha": "数据指纹", "initial_cash": "本金",
    }
    warnings: List[str] = []
    for idx, row in enumerate(rows):
        if idx == base_idx:
            continue
        name = "%s %s" % (row.get("symbol") or "-", row.get("created_at") or "-")
        diffs = []
        for dim in dims:
            if row.get(dim) != base.get(dim):
                diffs.append("%s %s→%s" % (labels[dim], base.get(dim, "-"), row.get(dim, "-")))
        if diffs:
            warnings.append("%s 与基线口径不同（%s），收益差不能全归因于策略。" % (name, "；".join(diffs)))

    deltas = []
    for idx, row in enumerate(rows):
        if idx == base_idx:
            continue
        entry: Dict[str, Any] = {
            "run_id": row.get("run_id"),
            "created_at": row.get("created_at"),
            "symbol": row.get("symbol"),
            "strategy": row.get("strategy"),
            "same_caliber": compare_tokens(row) == compare_tokens(base),
        }
        for key, label, direction in DELTA_SPECS:
            a, b = base.get(key), row.get(key)
            if a is None or b is None:
                entry[key] = None
                entry[key + "_delta"] = None
            else:
                entry[key] = b
                entry[key + "_delta"] = b - a
        deltas.append(entry)

    config_diff: Dict[str, Dict[str, Any]] = {}
    base_cfg = config_dict(items[base_idx])
    for item in items:
        row = normalise(item)
        if row.get("run_id") == base.get("run_id"):
            continue
        cfg = config_dict(item)
        diff = {}
        for key in sorted(set(base_cfg) | set(cfg)):
            if base_cfg.get(key) != cfg.get(key):
                diff[key] = {"baseline": base_cfg.get(key), "other": cfg.get(key)}
        config_diff[str(row.get("run_id"))] = diff

    return {
        "rows": rows,
        "baseline": base,
        "deltas": deltas,
        "warnings": warnings,
        "config_diff": config_diff,
        "comparable": all(compare_tokens(row) == compare_tokens(base) for row in rows),
    }


def write_csv(items: Sequence[Dict[str, Any]], path: Path) -> Path:
    """Write the normalised table as UTF-8-SIG so Excel keeps Chinese."""
    frame = to_frame(items)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def display_frame(items: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Human-facing columns; percentages stay as 0-1 decimals."""
    frame = to_frame(items)
    if frame.empty:
        return frame
    rename = {
        "created_at": "时间", "symbol": "代码", "name": "名称", "strategy": "策略",
        "sharpe": "夏普", "annual_return": "年化收益", "total_return": "累计收益",
        "max_drawdown": "最大回撤", "win_rate": "胜率", "trades": "笔数",
        "cost_bps": "成本bps", "data_sha": "数据指纹", "bars": "K线数",
    }
    cols = [c for c in ["created_at", "symbol", "name", "strategy", "sharpe",
                        "annual_return", "total_return", "max_drawdown", "win_rate",
                        "trades", "cost_bps", "data_sha", "bars"] if c in frame.columns]
    out = frame[cols].rename(columns=rename).copy()
    return out


__all__ = [
    "RUNS_DIR", "METRICS", "DELTA_SPECS", "load_run", "scan_runs", "normalise",
    "to_frame", "display_frame", "compare", "config_dict", "write_csv",
]
