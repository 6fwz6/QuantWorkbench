# -*- coding: utf-8 -*-
"""V6.6 strategy research aggregation for the AI prompt.

This module is deliberately read-only.  It scans the local T+0 and rotation
research reports under reports/t0 and reports/rotation, normalises the
full / in-sample / out-of-sample metrics and returns a small, JSON-safe object
that can be embedded in an AI prompt.

Design rules:

* only the local report JSON files are read; nothing is fetched or written;
* metrics stay as raw decimals (sharpe=0.25, max_drawdown=-0.08, ...);
* a malformed file never breaks the aggregation, it becomes an
  available=False item with an explanatory note;
* the T+0 strategy is applicable to the symbol declared at the report top
  level (symbol/instrument/universe) and defaults to 510300 when the report
  does not declare a universe (the existing D2 report does this);
* a rotation report is a portfolio-level strategy.  Its applicability is
  decided only by universe[].symbol; 600519 is not in that ETF pool, so the
  prompt explicitly forbids carrying the strategy conclusion over to a
  single stock.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FRAMEWORK = "V6.6"
VERSION = "6.6"

KIND_T0 = "t0"
KIND_ROTATION = "rotation"
KINDS: Tuple[str, ...] = (KIND_T0, KIND_ROTATION)

T0_DEFAULT_SYMBOL = "510300"
METRIC_FIELDS: Tuple[str, ...] = (
    "sharpe",
    "max_drawdown",
    "win_rate",
    "annual_return",
    "total_return",
    "trades",
)

# Report key variants.  D2 uses out_of_sample, the rotation report uses oos.
FULL_KEYS = ("full", "full_sample", "all")
IN_SAMPLE_KEYS = ("in_sample", "in-sample", "inSample", "is", "ins")
OUT_SAMPLE_KEYS = ("out_of_sample", "out-of-sample", "outSample", "out_sample", "oos")

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"

# Field aliases used by the existing reports.  The first value that parses as
# a finite number wins, so an explicit trades overrides overlay_pairs.
_METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "sharpe": ("sharpe", "sharpe_ratio"),
    "max_drawdown": ("max_drawdown", "max_dd", "maxdrawdown"),
    "win_rate": ("win_rate", "overlay_win_rate", "winrate"),
    "annual_return": ("annual_return", "annualized_return"),
    "total_return": ("total_return", "cumulative_return"),
    "trades": ("trades", "overlay_pairs", "closed_pairs", "fills", "round_trips"),
}

__all__ = [
    "FRAMEWORK",
    "VERSION",
    "KIND_T0",
    "KIND_ROTATION",
    "T0_DEFAULT_SYMBOL",
    "METRIC_FIELDS",
    "collect_strategy_research",
    "format_prompt_lines",
]


def _as_float(value: Any) -> Optional[float]:
    """Return a finite float, or None for a missing/invalid value."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _as_trades(value: Any) -> Optional[int]:
    out = _as_float(value)
    if out is None:
        return None
    return int(round(out))


def _metric_value(block: Dict[str, Any], field: str) -> Any:
    for alias in _METRIC_ALIASES[field]:
        if alias not in block:
            continue
        value = block.get(alias)
        parsed = _as_trades(value) if field == "trades" else _as_float(value)
        if parsed is not None:
            return parsed
    return None


def _empty_metrics() -> Dict[str, Any]:
    return {field: None for field in METRIC_FIELDS}


def _normalise_metrics(block: Any) -> Dict[str, Any]:
    raw = block if isinstance(block, dict) else {}
    return {field: _metric_value(raw, field) for field in METRIC_FIELDS}


def _symbols(value: Any) -> List[str]:
    """Extract ordered, de-duplicated symbols from strings/lists/dicts."""
    out: List[str] = []

    def add(raw: Any) -> None:
        text = str(raw).strip()
        if text and text not in out:
            out.append(text)

    if value is None:
        return out
    if isinstance(value, str):
        for part in value.replace("，", ",").replace(";", ",").replace("|", ",").split(","):
            for token in part.split():
                add(token)
        return out
    if isinstance(value, dict):
        for key in ("symbol", "code", "symbols", "codes", "universe", "instruments", "items", "list"):
            if key in value:
                for symbol in _symbols(value.get(key)):
                    add(symbol)
        return out
    if isinstance(value, (list, tuple, set)):
        for item in value:
            if isinstance(item, str):
                add(item)
            elif isinstance(item, dict):
                for key in ("symbol", "code", "instrument"):
                    if key in item:
                        for symbol in _symbols(item.get(key)):
                            add(symbol)
        return out
    return out


def _t0_scope(payload: Dict[str, Any]) -> List[str]:
    scope: List[str] = []
    for key in ("symbol", "instrument", "universe", "symbols"):
        for symbol in _symbols(payload.get(key)):
            if symbol not in scope:
                scope.append(symbol)
    if not scope:
        scope = [T0_DEFAULT_SYMBOL]
    return scope


def _rotation_scope(payload: Dict[str, Any]) -> List[str]:
    # Strictly portfolio-level: only universe[].symbol decides applicability.
    scope = _symbols(payload.get("universe"))
    if not scope:
        config = payload.get("universe_config")
        if isinstance(config, dict):
            scope = _symbols(config.get("symbols") or config.get("universe"))
    return scope


def _first_block(container: Dict[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    for key in keys:
        value = container.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _extract_blocks(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Read the full/IS/OOS metric blocks from nested or flat report shapes."""
    metrics = payload.get("metrics")
    container = metrics if isinstance(metrics, dict) else payload
    full = _first_block(container, FULL_KEYS)
    in_sample = _first_block(container, IN_SAMPLE_KEYS)
    out_sample = _first_block(container, OUT_SAMPLE_KEYS)
    # Some older reports put the blocks next to metrics.
    full = full or _first_block(payload, FULL_KEYS)
    in_sample = in_sample or _first_block(payload, IN_SAMPLE_KEYS)
    out_sample = out_sample or _first_block(payload, OUT_SAMPLE_KEYS)
    return full, in_sample, out_sample


def _period(payload: Dict[str, Any], full: Dict[str, Any], in_sample: Dict[str, Any],
            out_sample: Dict[str, Any]) -> Any:
    raw = payload.get("period")
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    start = full.get("start") or in_sample.get("start") or out_sample.get("start")
    end = full.get("end") or out_sample.get("end") or in_sample.get("end")
    period: Dict[str, Any] = {}
    if start is not None:
        period["start"] = start
    if end is not None:
        period["end"] = end
    if in_sample:
        period["in_sample"] = {"start": in_sample.get("start"), "end": in_sample.get("end")}
    if out_sample:
        period["out_sample"] = {"start": out_sample.get("start"), "end": out_sample.get("end")}
    return period


def _label(kind: str, payload: Dict[str, Any], path: Path) -> str:
    explicit = payload.get("label") or payload.get("title")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    engine = payload.get("engine")
    strategy = payload.get("strategy")
    if not strategy and isinstance(engine, dict):
        strategy = engine.get("strategy")
    strategy_text = str(strategy).strip() if strategy is not None else ""
    if kind == KIND_T0:
        if strategy_text:
            return "T+0 底仓增强（%s）" % strategy_text
        return "T+0 日内研究"
    if strategy_text:
        return "ETF 动量轮动（%s）" % strategy_text
    return "ETF 动量轮动研究"


def _generated_at(payload: Dict[str, Any]) -> Optional[str]:
    for key in ("generated_at", "created_at", "timestamp"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _usable(metrics: Dict[str, Any]) -> bool:
    return any(value is not None for value in metrics.values())


def _normalise_symbol(symbol: Any) -> Optional[str]:
    if symbol is None:
        return None
    text = str(symbol).strip()
    return text or None


def _item_note(kind: str, available: bool, applicable: bool, symbol: Optional[str],
               scope: Sequence[str], has_in: bool, has_out: bool) -> str:
    if not available:
        return "报告未提供可用的 full/IS/OOS 指标。"
    if symbol is not None and not applicable:
        return "当前标的 %s 不在策略标的池；策略级结论禁止移植到个股。" % symbol
    if not scope:
        return "报告未声明标的池，无法判断适用性。"
    pieces = ["本地只读回测结果"]
    if not has_in or not has_out:
        pieces.append("缺少样本内或样本外分段")
    pieces.append("样本外仅一次切分，无统计保证")
    return "；".join(pieces) + "。"


def _make_item(kind: str, path: Path, payload: Dict[str, Any],
               symbol: Optional[str]) -> Optional[Dict[str, Any]]:
    full_raw, in_raw, out_raw = _extract_blocks(payload)
    if not (full_raw or in_raw or out_raw):
        return None

    full = _normalise_metrics(full_raw)
    in_sample = _normalise_metrics(in_raw)
    out_sample = _normalise_metrics(out_raw)
    available = _usable(full) or _usable(in_sample) or _usable(out_sample)
    if kind == KIND_T0:
        scope = _t0_scope(payload)
    else:
        scope = _rotation_scope(payload)
    applicable = (symbol in scope) if symbol is not None else bool(scope)
    note = _item_note(kind, available, applicable, symbol, scope,
                      _usable(in_sample), _usable(out_sample))
    return {
        "kind": kind,
        "label": _label(kind, payload, path),
        "available": available,
        "applicable": applicable,
        "symbol_scope": list(scope),
        "generated_at": _generated_at(payload),
        "period": _period(payload, full_raw, in_raw, out_raw),
        "full": full,
        "in_sample": in_sample,
        "out_sample": out_sample,
        "note": note,
    }


def _unavailable_item(kind: str, path: Path, note: str) -> Dict[str, Any]:
    scope = [T0_DEFAULT_SYMBOL] if kind == KIND_T0 else []
    return {
        "kind": kind,
        "label": path.stem,
        "available": False,
        "applicable": False,
        "symbol_scope": scope,
        "generated_at": None,
        "period": {},
        "full": _empty_metrics(),
        "in_sample": _empty_metrics(),
        "out_sample": _empty_metrics(),
        "note": note,
    }


def _resolve_dirs(directory: Optional[Any]) -> List[Tuple[str, Path]]:
    base = Path(directory).expanduser() if directory is not None else REPORTS_DIR
    if base.name.lower() in KINDS:
        return [(base.name.lower(), base)]
    return [(KIND_T0, base / "t0"), (KIND_ROTATION, base / "rotation")]


def _json_paths(folder: Path) -> List[Path]:
    try:
        if not folder.is_dir():
            return []
        return sorted(folder.glob("*.json"), key=lambda p: p.name.lower())
    except OSError:
        return []


def collect_strategy_research(symbol: Optional[Any] = None,
                             directory: Optional[Any] = None) -> Dict[str, Any]:
    """Aggregate local T+0 and rotation research reports.

    Parameters
    ----------
    symbol:
        Optional instrument code.  None aggregates the whole reported
        strategy universes.  A code filters applicability, not availability:
        an inapplicable strategy is still returned so the prompt can explain
        why its conclusion must not be carried over.
    directory:
        Optional reports root containing t0/ and rotation/.  Defaults to
        <project>/reports.  Passing a t0 or rotation directory directly also
        works.

    Returns
    -------
    A JSON-safe dict with available, generated_at, symbol, items and
    summary_lines (the output of format_prompt_lines).
    """
    target = _normalise_symbol(symbol)
    items: List[Dict[str, Any]] = []
    for kind, folder in _resolve_dirs(directory):
        for path in _json_paths(folder):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except Exception as exc:  # noqa: BLE001 - corrupt JSON is data, not a crash
                message = "JSON 解析失败：%s: %s" % (type(exc).__name__, exc)
                items.append(_unavailable_item(kind, path, message))
                continue
            if not isinstance(payload, dict):
                continue
            item = _make_item(kind, path, payload, target)
            if item is not None:
                items.append(item)

    generated = [item["generated_at"] for item in items if item.get("generated_at")]
    research: Dict[str, Any] = {
        "available": any(item.get("available") for item in items),
        "generated_at": max(generated) if generated else None,
        "symbol": target,
        "items": items,
    }
    research["summary_lines"] = format_prompt_lines(research)
    return research


def _scope_text(scope: Sequence[Any]) -> str:
    values = [str(value).strip() for value in scope if str(value).strip()]
    return "、".join(values) if values else "未声明"


def _fmt(value: Any, field: str) -> str:
    if value is None:
        return "缺失"
    if field == "trades":
        try:
            return "%d" % int(round(float(value)))
        except (TypeError, ValueError):
            return "缺失"
    parsed = _as_float(value)
    if parsed is None:
        return "缺失"
    if field == "sharpe":
        return "%.3f" % parsed
    return "%.2f%%" % (parsed * 100.0)


def _block_line(label: str, block: Any) -> str:
    metrics = block if isinstance(block, dict) else {}
    return (
        "- %s：夏普 %s；最大回撤 %s；胜率 %s；交易 %s 次；年化 %s；累计 %s"
        % (
            label,
            _fmt(metrics.get("sharpe"), "sharpe"),
            _fmt(metrics.get("max_drawdown"), "max_drawdown"),
            _fmt(metrics.get("win_rate"), "win_rate"),
            _fmt(metrics.get("trades"), "trades"),
            _fmt(metrics.get("annual_return"), "annual_return"),
            _fmt(metrics.get("total_return"), "total_return"),
        )
    )


def format_prompt_lines(research: Optional[Dict[str, Any]]) -> List[str]:
    """Render prompt-ready markdown lines from collect_strategy_research."""
    payload = research if isinstance(research, dict) else {}
    raw_items = payload.get("items")
    items = [item for item in raw_items if isinstance(item, dict)] if isinstance(raw_items, list) else []
    usable = [item for item in items if item.get("available")]

    if not usable:
        return [
            "## 策略样本外表现（本地只读）",
            "",
            "本地暂无日内/轮动研究结果，不得臆造样本外结论。",
        ]

    target = _normalise_symbol(payload.get("symbol"))
    lines: List[str] = [
        "## 策略样本外表现（本地只读）",
        "",
        "- 口径：样本外仅一次切分（7:3），无统计保证；以下均为本地历史回测，不构成投资建议。",
        "",
    ]
    for item in usable:
        kind = str(item.get("kind") or "").lower()
        kind_label = "T+0" if kind == KIND_T0 else "轮动"
        label = str(item.get("label") or "未命名策略").strip()
        lines.append("### %s：%s" % (kind_label, label))
        lines.append("")
        scope = item.get("symbol_scope") if isinstance(item.get("symbol_scope"), list) else []
        lines.append("- 策略标的池：%s" % _scope_text(scope))
        if not item.get("applicable"):
            if target:
                lines.append(
                    "- 不适用：当前标的 %s 不在策略标的池；策略级结论禁止移植到个股。"
                    % target
                )
            else:
                lines.append("- 不适用：无法确认当前标的属于该策略标的池；策略级结论禁止移植到个股。")
            lines.append("")
            continue
        lines.append("- 适用：当前标的属于该策略标的池。")
        lines.append(_block_line("全样本", item.get("full")))
        lines.append(_block_line("样本内（IS）", item.get("in_sample")))
        lines.append(_block_line("样本外（OOS）", item.get("out_sample")))
        lines.append("")
    return lines
