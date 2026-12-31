# -*- coding: utf-8 -*-
"""Post-close radar: scan local strict-PIT daily caches for entry signals.

Read-only by design: no network, no cache writes, no backtest runs, no orders.
The scan reuses the same Bollinger + RSI rule as the backtest engine and
evaluates only the latest cached bar for each local symbol.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402
import quant_mcp as qm  # noqa: E402
from workbench.core import data, radar_strategy  # noqa: E402

SCAN_DIR = ROOT / "reports" / "radar_scans"

DEFAULT_PARAMS: Dict[str, Any] = {
    "bb_window": 20,
    "bb_k": 2.0,
    "rsi_window": 14,
    "rsi_entry": 30.0,
    "rsi_exit": 50.0,
}


def normalize_params(
    params: Optional[Dict[str, Any]] = None,
    strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a validated parameter snapshot.

    Calls without a strategy keep the legacy Bollinger-only shape used by the
    sell radar; buy-side calls opt into the 11-key strategy-aware shape.
    """
    use_strategy = strategy
    raw_strategy = (params or {}).get("strategy") if params else None
    if use_strategy is None and raw_strategy:
        # Older callers (for example the sell radar) pass the backtest label
        # instead of a strategy id. Treat an unknown label as "not specified"
        # so the legacy Bollinger-only shape keeps working.
        try:
            use_strategy = radar_strategy.normalize_strategy(raw_strategy)
        except ValueError:
            use_strategy = None
    if use_strategy is not None:
        return radar_strategy.normalize_params(params, strategy=use_strategy)
    merged = dict(DEFAULT_PARAMS)
    if params:
        merged.update(params)
    bb_window = int(merged["bb_window"])
    bb_k = float(merged["bb_k"])
    rsi_window = int(merged["rsi_window"])
    rsi_entry = float(merged["rsi_entry"])
    rsi_exit = float(merged["rsi_exit"])
    if bb_window < 2 or bb_window > 240:
        raise ValueError("bb_window must be within 2..240")
    if bb_k <= 0:
        raise ValueError("bb_k must be positive")
    if rsi_window < 2 or rsi_window > 120:
        raise ValueError("rsi_window must be within 2..120")
    if not (0.0 <= rsi_entry <= 100.0 and 0.0 <= rsi_exit <= 100.0):
        raise ValueError("RSI thresholds must be within 0..100")
    if rsi_entry > rsi_exit:
        raise ValueError("rsi_entry must be <= rsi_exit")
    return {
        "bb_window": bb_window,
        "bb_k": bb_k,
        "rsi_window": rsi_window,
        "rsi_entry": rsi_entry,
        "rsi_exit": rsi_exit,
    }


def _cache_bounds(symbol: str) -> tuple:
    csv_path, _ = qm._cache_paths(symbol, "none")
    frame = qm._read_cache(csv_path)
    if len(frame) == 0:
        raise RuntimeError("no none cache for %s" % symbol)
    return (
        frame["date"].min().strftime("%Y-%m-%d"),
        frame["date"].max().strftime("%Y-%m-%d"),
    )


def _display_name(symbol: str, none_name: Any = None) -> str:
    name = str(none_name or "").strip()
    if name and name != symbol:
        return name
    qfq_name = str(data.symbol_name(symbol, "qfq") or "").strip()
    return qfq_name if qfq_name and qfq_name != symbol else symbol


def _trigger_reason(
    close: float,
    lower: float,
    rsi: float,
    params: Dict[str, Any],
) -> str:
    return (
        "收盘 %.3f 跌破布林下轨 %.3f（BB%d，±%.1fσ）；"
        "RSI%d=%.2f < %.1f"
        % (
            close,
            lower,
            int(params["bb_window"]),
            float(params["bb_k"]),
            int(params["rsi_window"]),
            rsi,
            float(params["rsi_entry"]),
        )
    )


def scan_all(
    symbols: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    scan_date: Optional[str] = None,
    strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan the latest cached daily bar of every requested symbol.

    The default scan date is the newest last-bar date across all local none
    caches (the same value the data/backtest/risk pages use). A symbol whose
    cache is older than that date is skipped and reported as a laggard rather
    than silently rolling the whole cross-section back. Every evaluated symbol
    uses a strict PIT snapshot with as_of equal to scan_date.
    """
    clean = radar_strategy.normalize_params(params, strategy=strategy)
    requested = list(dict.fromkeys(symbols or data.list_symbols()))
    if not requested:
        raise RuntimeError("本地没有可扫描的标的；请先在数据页添加缓存。")

    skipped: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    bounds: Dict[str, tuple] = {}
    for symbol in requested:
        if not data.cache_exists(symbol, "none"):
            skipped.append(
                {
                    "symbol": symbol,
                    "name": _display_name(symbol),
                    "reason": "没有 none（未复权）回测缓存",
                }
            )
            continue
        try:
            bounds[symbol] = _cache_bounds(symbol)
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})

    if not bounds:
        raise RuntimeError("本地没有可用的 none 缓存；请先在数据页拉取数据。")

    latest_cache_day = max(last for _first, last in bounds.values())
    if scan_date:
        scan_day = pd.Timestamp(scan_date).normalize().strftime("%Y-%m-%d")
    else:
        # V2.1.1: one dynamic latest day for the whole workbench.  Symbols
        # that have not caught up are listed as laggards below, not silently
        # forced onto an older common cross-section.
        scan_day = data.get_latest_trade_date().strftime("%Y-%m-%d")
    scan_coverage = sum(1 for _first, last in bounds.values() if last >= scan_day)

    laggards: List[Dict[str, Any]] = []
    matches: List[Dict[str, Any]] = []
    refs: Dict[str, Dict[str, Any]] = {}
    evaluated = 0
    warmup = radar_strategy.warmup_bars(clean)

    for symbol in requested:
        if symbol not in bounds:
            continue
        first, last = bounds[symbol]
        if last < scan_day:
            laggard = {
                "symbol": symbol,
                "name": _display_name(symbol),
                "last_bar": last,
                "reason": "缓存未更新到扫描日（末根 %s）" % last,
            }
            laggards.append(laggard)
            skipped.append(laggard)
            continue
        try:
            snap = data.snapshot(
                symbol, first, scan_day, as_of=scan_day, adjust="none"
            )
            audit = snap["audit"]
            if not audit.get("pit_ok") or int(audit.get("lookahead_rows") or 0) != 0:
                errors.append(
                    {
                        "symbol": symbol,
                        "error": "PIT 审计不通过：%s"
                        % json.dumps(audit, ensure_ascii=False),
                    }
                )
                continue
            bars = data.load_bars(
                symbol, first, scan_day, as_of=scan_day, adjust="none"
            )
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})
            continue

        if len(bars) < warmup:
            skipped.append(
                {
                    "symbol": symbol,
                    "name": _display_name(symbol, snap.get("name")),
                    "reason": "历史不足（%d 根，至少需要 %d 根）"
                    % (len(bars), warmup),
                }
            )
            continue

        evaluation = radar_strategy.evaluate_latest(bars, clean)
        name = _display_name(symbol, snap.get("name"))
        if evaluation.get("error"):
            skipped.append(
                {
                    "symbol": symbol,
                    "name": name,
                    "reason": str(evaluation.get("error")),
                }
            )
            continue
        metrics = evaluation.get("metrics") or {}
        c = metrics.get("price")
        if c is None:
            skipped.append(
                {
                    "symbol": symbol,
                    "name": name,
                    "reason": "末根指标未形成（warmup 不足）",
                }
            )
            continue

        evaluated += 1
        refs[symbol] = {
            "name": name,
            "data_ref": snap["data_ref"],
            "sha": audit.get("frame_sha1_10"),
            "rows": int(audit.get("rows_returned") or 0),
            "last_bar": audit.get("last_bar"),
            "pit_ok": bool(audit.get("pit_ok")),
            "pit_strict": bool(audit.get("pit_strict")),
            "lookahead_rows": int(audit.get("lookahead_rows") or 0),
        }
        if evaluation["triggered"]:
            match = {
                "symbol": symbol,
                "name": name,
                "strategy": evaluation["strategy"],
                "strategy_label": evaluation["strategy_label"],
                "price": c,
                "date": evaluation.get("date") or str(bars["date"].iloc[-1].date()),
                "reason": evaluation.get("reason") or "",
                "robustness": evaluation.get("robustness") or {},
                "data_ref": snap["data_ref"],
                "sha": audit.get("frame_sha1_10"),
            }
            for key in (
                "bb_lower", "bb_mid", "rsi", "breakout_high", "adx",
                "ma_fast", "ma_slow", "volume_ratio", "atr_pct",
            ):
                if metrics.get(key) is not None:
                    match[key] = metrics[key]
            matches.append(match)

    matches.sort(key=lambda x: x["symbol"])
    return {
        "ok": True,
        "scan_date": scan_day,
        "scan_date_coverage": int(scan_coverage),
        "latest_cache_day": latest_cache_day,
        "generated_at": datetime.now().astimezone().isoformat(),
        "params": clean,
        "strategy": clean["strategy"],
        "strategy_label": radar_strategy.strategy_label(clean["strategy"]),
        "robustness_counts": radar_strategy.robustness_counts(matches),
        "symbols_total": len(requested),
        "evaluated": evaluated,
        "triggered": len(matches),
        "matches": matches,
        "laggards": laggards,
        "skipped": skipped,
        "errors": errors,
        "data_refs": refs,
    }


def scan_all_compare(
    symbols: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    scan_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Run both buy-side strategies over the same local watchlist.

    Each strategy keeps its own parameter snapshot and its own result payload.
    A failure in one leg is reported as a partial comparison instead of
    discarding the successful leg.
    """
    base = radar_strategy.normalize_params(params)
    runs: Dict[str, Dict[str, Any]] = {}
    for strategy in (radar_strategy.STRATEGY_BOLLINGER, radar_strategy.STRATEGY_MOMENTUM):
        try:
            runs[strategy] = scan_all(
                symbols=symbols, params=base, scan_date=scan_date, strategy=strategy
            )
        except Exception as exc:  # noqa: BLE001 - one leg must not hide the other
            runs[strategy] = {
                "ok": False,
                "scope": "watchlist",
                "strategy": strategy,
                "strategy_label": radar_strategy.strategy_label(strategy),
                "error": str(exc),
                "matches": [],
                "skipped": [],
                "errors": [{"scope": "scan_all", "error": str(exc)}],
                "symbols_total": 0,
                "evaluated": 0,
                "triggered": 0,
                "scan_date": scan_date,
                "params": radar_strategy.with_strategy(base, strategy),
            }
    compare = radar_strategy.compare_results(
        runs[radar_strategy.STRATEGY_BOLLINGER],
        runs[radar_strategy.STRATEGY_MOMENTUM],
    )
    first = runs[radar_strategy.STRATEGY_BOLLINGER]
    second = runs[radar_strategy.STRATEGY_MOMENTUM]
    return {
        "ok": bool(first.get("ok", True) and second.get("ok", True)),
        "scope": "watchlist",
        "generated_at": datetime.now().astimezone().isoformat(),
        "scan_date": first.get("scan_date") or second.get("scan_date"),
        "params": {
            radar_strategy.STRATEGY_BOLLINGER: first.get("params"),
            radar_strategy.STRATEGY_MOMENTUM: second.get("params"),
        },
        "strategies": {
            radar_strategy.STRATEGY_BOLLINGER: first,
            radar_strategy.STRATEGY_MOMENTUM: second,
        },
        "bollinger": first,
        "momentum": second,
        "compare": compare,
        "triggered": compare.get("summary") or {},
    }


def scan_csv(result: Dict[str, Any]) -> str:
    """Return the compact user-facing report table as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["股票代码", "股票名称", "策略", "稳健性", "标签", "当前价格", "触发原因", "信号日"]
    )
    for row in result.get("matches") or []:
        strategy = row.get("strategy") or (result.get("params") or {}).get("strategy")
        writer.writerow(
            [
                row.get("symbol"),
                row.get("name"),
                row.get("strategy_label") or radar_strategy.strategy_label(strategy),
                radar_strategy.robustness_text(row.get("robustness")),
                row.get("tag") or "未分类",
                "%.3f" % float(row.get("price") or 0.0),
                row.get("reason"),
                row.get("date"),
            ]
        )
    return buf.getvalue()


def save_scan(
    result: Dict[str, Any], out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Persist a compact scan snapshot. Returns scan_id/path/payload."""
    target = Path(out_dir) if out_dir is not None else SCAN_DIR
    target.mkdir(parents=True, exist_ok=True)
    scan_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    payload = dict(result)
    payload["scan_id"] = scan_id
    payload["saved_at"] = datetime.now().astimezone().isoformat()
    path = target / ("radar_%s.json" % scan_id)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"scan_id": scan_id, "path": str(path), "payload": payload}
