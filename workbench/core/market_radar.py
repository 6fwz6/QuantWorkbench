# -*- coding: utf-8 -*-
"""Market-wide radar over the DuckDB warehouse.

The local watchlist radar stays in workbench.core.radar and keeps its strict-PIT
none-cache semantics.  This module is the second, opt-in scope: it reads the
official ten-year dump in data/market.duckdb, applies a cheap SQL
liquidity/Bollinger/RSI prefilter, then re-computes the exact Wilder RSI and
Bollinger bands on the candidates so the final rule is identical to the
backtest engine (close < lower band and RSI < entry).

Concept membership and strength are enrichment only.  If the official API is
unavailable, missing, rate-limited or returns 3002, the scan still returns its
technical candidates with an empty concept list and a warning; it never
fabricates a concept.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402

from workbench.core import data, hithink_api, market_dump, radar_strategy  # noqa: E402

MARKET_SCAN_DIR = ROOT / "reports" / "market_scans"

DEFAULT_MARKET_PARAMS: Dict[str, Any] = dict(radar_strategy.DEFAULT_PARAMS)
DEFAULT_MARKET_PARAMS.update({
    "min_turnover": 1e8,
    "top_n": 1000,
    "rsi_prefilter": 40.0,
})


def normalize_market_params(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate every radar parameter and return a JSON-friendly snapshot."""
    merged = dict(DEFAULT_MARKET_PARAMS)
    if params:
        merged.update(params)
    clean = radar_strategy.normalize_params(merged)
    min_turnover = float(merged["min_turnover"])
    if min_turnover < 0:
        raise ValueError("min_turnover must be non-negative")
    top_n = int(merged["top_n"])
    if top_n < 1 or top_n > 5000:
        raise ValueError("top_n must be within 1..5000")
    prefilter = float(merged["rsi_prefilter"])
    if not (0.0 <= prefilter <= 100.0):
        raise ValueError("rsi_prefilter must be within 0..100")
    return {
        **clean,
        "min_turnover": min_turnover,
        "top_n": top_n,
        "rsi_prefilter": prefilter,
    }


def _code6(value: Any) -> str:
    text = str(value or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    return text.zfill(6) if text.isdigit() else text


def _name(code: str) -> str:
    try:
        name = str(data.symbol_name(code, "none") or "").strip()
    except Exception:
        name = ""
    return name if name and name != code else code


def _limit_threshold(code6: str) -> float:
    """Approximate daily price-limit as a fraction (ST boards are excluded)."""
    if code6.startswith(("300", "301", "688", "689")):
        return 0.20
    if code6.startswith(("8", "4")):
        return 0.30
    return 0.10


def _trigger_reason(close: float, lower: float, rsi: float, params: Dict[str, Any]) -> str:
    return (
        "收盘 %.3f 跌破布林下轨 %.3f（BB%d，±%.1fσ）；RSI%d=%.2f < %.1f"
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


def _exact_candidates(
    candidates: List[Dict[str, Any]],
    scan_date: str,
    params: Dict[str, Any],
    *,
    strategy: Optional[str] = None,
    con: Any = None,
    include_current_context: bool = True,
) -> tuple:
    """Recompute the exact strategy rule for the SQL candidates.

    The SQL prefilter is only a cheap first pass; this function is the
    authority and follows the same rule as the backtest engine.  It returns
    matches, skipped and errors.
    """
    skipped: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    matches: List[Dict[str, Any]] = []
    if not candidates:
        return matches, skipped, errors

    codes = [str(row.get("thscode")) for row in candidates if row.get("thscode")]
    clean = radar_strategy.normalize_params(params, strategy=strategy)
    warmup = radar_strategy.warmup_bars(clean)
    lookback_days = max(120, int(warmup * 2.2))
    start = (pd.Timestamp(scan_date) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    from workbench.core import bar_reader

    try:
        bars = bar_reader.market_batch_bars(codes, start, scan_date, con=con)
    except Exception as exc:
        return matches, skipped, [{"scope": "load_bars", "error": str(exc)}]
    if bars is None or len(bars) == 0:
        return matches, skipped, [{"scope": "load_bars", "error": "DuckDB 未返回候选行情"}]

    bars = bars.copy()
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    display_name = _name if include_current_context else str
    for code, group in bars.groupby("thscode"):
        group = group.sort_values("trade_date").reset_index(drop=True)
        if group["trade_date"].duplicated().any():
            skipped.append({"symbol": _code6(code), "name": display_name(_code6(code)),
                            "reason": "候选历史存在重复证券交易日，未进行精算"})
            continue
        if len(group) < warmup:
            skipped.append(
                {
                    "symbol": _code6(code),
                    "name": display_name(_code6(code)),
                    "reason": "历史不足（%d 根，至少需要 %d 根）" % (len(group), warmup),
                }
            )
            continue
        last_day = group["trade_date"].iloc[-1].strftime("%Y-%m-%d")
        if last_day != scan_date:
            skipped.append(
                {
                    "symbol": _code6(code),
                    "name": display_name(_code6(code)),
                    "reason": "末根 %s 未到扫描日 %s" % (last_day, scan_date),
                }
            )
            continue
        evaluation = radar_strategy.evaluate_latest(group, clean)
        metrics = evaluation.get("metrics") or {}
        c = metrics.get("price")
        if c is None:
            skipped.append(
                {
                    "symbol": _code6(code),
                    "name": display_name(_code6(code)),
                    "reason": "末根指标未形成（warmup 不足）",
                }
            )
            continue
        if not evaluation.get("triggered"):
            continue
        close = group["close"].astype(float)
        i = len(group) - 1
        prev_close = float(close.iloc[i - 1]) if i > 0 else None
        change_pct = (c / prev_close - 1.0) if prev_close and prev_close > 0 else None
        symbol = _code6(code)
        match = {
            "symbol": symbol,
            "thscode": str(code),
            "name": display_name(symbol),
            "strategy": evaluation["strategy"],
            "strategy_label": evaluation["strategy_label"],
            "price": c,
            "date": evaluation.get("date") or last_day,
            "reason": evaluation.get("reason") or "",
            "robustness": evaluation.get("robustness") or {},
            "change_pct": change_pct,
            "turnover": float(group["turnover"].iloc[i] or 0.0),
            "concepts": [],
            "concept_strength": 0,
            "concept_items": [],
        }
        for key in (
            "bb_lower", "bb_mid", "rsi", "breakout_high", "adx",
            "ma_fast", "ma_slow", "volume_ratio", "atr_pct",
        ):
            if metrics.get(key) is not None:
                match[key] = metrics[key]
        matches.append(match)
    matches.sort(key=lambda row: (row["symbol"],))
    return matches, skipped, errors


def _concept_strength(
    matches: List[Dict[str, Any]],
    strong_rows: List[Dict[str, Any]],
    *,
    api: Any = hithink_api,
) -> tuple:
    """Attach concepts and count strong/limit-up stocks per concept board.

    Returns matches, top_concepts and warnings.  Every API failure degrades to
    no concepts; the technical scan is never discarded because enrichment
    failed.
    """
    warnings: List[str] = []
    if not matches and not strong_rows:
        return matches, [], warnings
    codes: List[str] = []
    for row in list(matches) + list(strong_rows):
        code = _code6(row.get("thscode") or row.get("symbol"))
        if code and code not in codes:
            codes.append(code)
    try:
        membership = api.concepts_for_stocks(codes)
    except Exception as exc:
        warnings.append("概念归属获取失败，已降级为无概念：%s" % str(exc))
        return matches, [], warnings
    if not isinstance(membership, dict):
        warnings.append("概念归属返回格式异常，已降级为无概念。")
        return matches, [], warnings

    counts: Dict[str, Dict[str, Any]] = {}
    for row in strong_rows:
        code = _code6(row.get("thscode") or row.get("symbol"))
        pct = row.get("pct")
        try:
            change = float(pct)
        except (TypeError, ValueError):
            change = 0.0
        is_limit = change >= _limit_threshold(code) - 1e-9
        for item in membership.get(code) or []:
            thscode = str(item.get("thscode") or "")
            if not thscode:
                continue
            entry = counts.setdefault(
                thscode,
                {"thscode": thscode, "name": item.get("name") or thscode,
                 "strong_count": 0, "limit_up_count": 0},
            )
            entry["strong_count"] += 1
            if is_limit:
                entry["limit_up_count"] += 1

    top = sorted(
        counts.values(),
        key=lambda row: (
            int(row.get("limit_up_count") or 0),
            int(row.get("strong_count") or 0),
            str(row.get("name") or ""),
        ),
        reverse=True,
    )[:20]

    for row in matches:
        code = _code6(row.get("symbol") or row.get("thscode"))
        entries = []
        for item in membership.get(code) or []:
            thscode = str(item.get("thscode") or "")
            stat = counts.get(thscode) or {}
            entries.append(
                {
                    "thscode": thscode,
                    "name": item.get("name") or thscode,
                    "strong_count": int(stat.get("strong_count") or 0),
                    "limit_up_count": int(stat.get("limit_up_count") or 0),
                }
            )
        entries.sort(
            key=lambda item: (item["limit_up_count"], item["strong_count"], item["name"]),
            reverse=True,
        )
        row["concepts"] = [item["name"] for item in entries]
        row["concept_items"] = entries
        row["concept_strength"] = max((item["strong_count"] for item in entries), default=0)
    return matches, top, warnings


def concept_strength_for_day(
    as_of: str,
    *,
    api: Any = hithink_api,
    con: Any = None,
    threshold_pct: float = 5.0,
    limit: int = 300,
) -> tuple:
    """Standalone concept-strength snapshot for one trading day.

    Used by the AI prompt when no market-radar scan exists in this session.
    It derives strong stocks from DuckDB as of the requested date and maps
    them to official concept boards; every failure degrades to an empty list
    plus a warning, never raises.
    """
    warnings: List[str] = []
    try:
        strong = market_dump.strong_stocks(
            as_of, threshold_pct=threshold_pct, limit=limit, con=con
        )
        strong_rows = list(strong.get("rows") or [])
    except Exception as exc:  # noqa: BLE001 - enrichment must not break the prompt
        return [], ["强势股统计失败，概念强度为空：%s" % str(exc)[:200]]
    _, top, concept_warnings = _concept_strength([], strong_rows, api=api)
    warnings.extend(concept_warnings)
    return top, warnings


def _join_ticker_meta(matches: List[Dict[str, Any]], con: Any = None) -> int:
    """Merge ticker_meta names/sectors into matches; never breaks the scan.

    Returns how many rows had a metadata row to merge.  Every match leaves with
    a sector (未分类 when unknown) so the radar table, the exported CSV and the
    alert text never render an empty bracket.
    """
    if not matches:
        return 0
    try:
        from workbench.core import ticker_meta

        codes = [str(row.get("symbol") or "") for row in matches]
        meta = ticker_meta.labels_map(codes, con=con)
    except Exception:  # noqa: BLE001 - metadata is best-effort
        meta = {}
    joined = 0
    for row in matches:
        code = _code6(row.get("symbol"))
        entry = meta.get(code) if code else None
        hit = False
        name = str(row.get("name") or "").strip()
        if isinstance(entry, dict):
            found = str(entry.get("name") or "").strip()
            if found and found != code and (not name or name == code):
                row["name"] = found
                name = found
                hit = True
            sector = str(entry.get("sector") or "").strip()
            if sector:
                row["sector"] = sector
                hit = True
        if not str(row.get("sector") or "").strip():
            row["sector"] = "未分类"
        if not name:
            row["name"] = code or ""
        if hit:
            joined += 1
    return joined


def scan_market(
    as_of: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    *,
    enrich: bool = True,
    api: Any = hithink_api,
    con: Any = None,
    name_resolver: Any = None,
    include_current_context: Optional[bool] = None,
) -> Dict[str, Any]:
    """Scan the liquid full-market universe for the same Bollinger+RSI rule."""
    started = time.perf_counter()
    clean = normalize_market_params(params)
    prefilter = clean["strategy"] == radar_strategy.STRATEGY_BOLLINGER
    try:
        base = market_dump.scan_universe(
            as_of,
            bb_window=int(clean["bb_window"]),
            bb_k=float(clean["bb_k"]),
            rsi_window=int(clean["rsi_window"]),
            rsi_prefilter=float(clean["rsi_prefilter"]),
            min_turnover=float(clean["min_turnover"]),
            top_n=int(clean["top_n"]),
            prefilter=prefilter,
            need_bars=radar_strategy.warmup_bars(clean),
            con=con,
        )
    except Exception as exc:
        return {
            "ok": False,
            "scope": "market",
            "error": "全市场数据库不可用：%s" % str(exc),
            "matches": [],
            "skipped": [],
            "errors": [{"scope": "scan_universe", "error": str(exc)}],
            "warnings": [],
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    if not base.get("ok"):
        return {
            "ok": False,
            "scope": "market",
            "error": str(base.get("error") or "全市场数据库没有可用数据"),
            "matches": [],
            "skipped": [],
            "errors": [],
            "warnings": [],
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    scan_date = str(base.get("scan_date"))
    candidates = list(base.get("candidates") or [])
    # Names and concepts from the current catalog are not a historical vintage.
    current_context = as_of is None if include_current_context is None else include_current_context
    matches, skipped, errors = _exact_candidates(
        candidates, scan_date, clean, strategy=clean["strategy"], con=con,
        include_current_context=bool(current_context),
    )
    meta_joined = _join_ticker_meta(matches, con=con) if current_context else 0
    technical_ms = int((time.perf_counter() - started) * 1000)
    warnings: List[str] = []
    if current_context and name_resolver is not None and matches:
        try:
            resolved = name_resolver([row.get("symbol") for row in matches]) or {}
        except Exception as exc:  # noqa: BLE001 - names must never break a scan
            resolved = {}
            warnings.append("股票名称补齐失败，保留代码：%s" % str(exc)[:200])
        if isinstance(resolved, dict):
            for row in matches:
                name = str(resolved.get(_code6(row.get("symbol"))) or "").strip()
                if name:
                    row["name"] = name
    top_concepts: List[Dict[str, Any]] = []
    if not current_context:
        warnings.append("历史扫描不使用现时证券名称、行业或概念；本地行情不是历史时点版本，也不是完整可交易名册。")
    if current_context and enrich and (matches or base.get("universe")):
        strong_rows: List[Dict[str, Any]] = []
        try:
            strong = market_dump.strong_stocks(scan_date, threshold_pct=5.0, limit=300, con=con)
            strong_rows = list(strong.get("rows") or [])
        except Exception as exc:
            warnings.append("强势股统计失败，概念强度为空：%s" % str(exc))
        matches, top_concepts, concept_warnings = _concept_strength(
            matches, strong_rows, api=api
        )
        warnings.extend(concept_warnings)

    enrich_ms = int((time.perf_counter() - started) * 1000) - technical_ms
    db = {}
    try:
        db = market_dump.db_stats(con=con, as_of=scan_date)
    except Exception:
        db = {}
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "scope": "market",
        "scan_date": scan_date,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "params": clean,
        "strategy": clean["strategy"],
        "strategy_label": radar_strategy.strategy_label(clean["strategy"]),
        "robustness_counts": radar_strategy.robustness_counts(matches),
        "universe": int(base.get("universe") or 0),
        "db_symbols": int(base.get("db_symbols") or 0),
        "candidates": len(candidates),
        "evaluated": len(matches) + len(skipped),
        "triggered": len(matches),
        "matches": matches,
        "skipped": skipped,
        "errors": errors,
        "warnings": warnings,
        "concept_strength": top_concepts,
        "meta_joined": meta_joined,
        "current_context": bool(current_context),
        "pool_completeness": "local_observations_only",
        "db": {
            "rows": int(db.get("rows") or 0),
            "symbols": int(db.get("symbols") or 0),
            "first_date": db.get("first_date"),
            "last_date": db.get("last_date"),
        },
        "data_ref": "market/duckdb/%s/%s" % (scan_date, int(db.get("rows") or 0)),
        "elapsed_ms": elapsed_ms,
        "timings": {
            "total_ms": elapsed_ms,
            "prefilter_ms": int(base.get("elapsed_ms") or 0),
            "technical_ms": technical_ms,
            "enrich_ms": max(0, enrich_ms),
        },
    }


def scan_market_safe(
    as_of: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Never-raises wrapper used by the UI and the AI context collector."""
    try:
        return scan_market(as_of, params, **kwargs)
    except Exception as exc:
        return {
            "ok": False,
            "scope": "market",
            "error": "全市场扫描失败：%s" % str(exc),
            "matches": [],
            "skipped": [],
            "errors": [{"scope": "scan_market", "error": str(exc)}],
            "warnings": [],
        }


def scan_market_compare(
    as_of: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run both buy-side strategies over the same DuckDB snapshot.

    The two legs share one scan date and one liquidity universe, so the
    comparison is like-for-like.  A failed leg is reported as partial data
    instead of discarding the successful leg.
    """
    base = normalize_market_params(params)
    options = dict(kwargs)
    options.pop("enrich", None)
    runs: Dict[str, Dict[str, Any]] = {}
    for strategy in (radar_strategy.STRATEGY_BOLLINGER, radar_strategy.STRATEGY_MOMENTUM):
        try:
            runs[strategy] = scan_market_safe(
                as_of,
                dict(base, strategy=strategy),
                enrich=False,
                **options,
            )
        except Exception as exc:  # noqa: BLE001 - one leg must not hide the other
            runs[strategy] = {
                "ok": False,
                "scope": "market",
                "strategy": strategy,
                "strategy_label": radar_strategy.strategy_label(strategy),
                "error": str(exc),
                "matches": [],
                "skipped": [],
                "errors": [{"scope": "scan_market", "error": str(exc)}],
                "warnings": [],
                "params": dict(base, strategy=strategy),
            }
    first = runs[radar_strategy.STRATEGY_BOLLINGER]
    second = runs[radar_strategy.STRATEGY_MOMENTUM]
    all_matches = list(first.get("matches") or []) + list(second.get("matches") or [])
    warnings = list(first.get("warnings") or []) + list(second.get("warnings") or [])
    top_concepts: List[Dict[str, Any]] = []
    scan_day = first.get("scan_date") or second.get("scan_date")
    current_context = options.get("include_current_context")
    if current_context is None:
        current_context = as_of is None
    if current_context and all_matches and scan_day:
        try:
            strong = market_dump.strong_stocks(
                str(scan_day), threshold_pct=5.0, limit=300, con=options.get("con")
            )
            strong_rows = list(strong.get("rows") or [])
        except Exception as exc:  # noqa: BLE001 - enrichment is best-effort
            strong_rows = []
            warnings.append("强势股统计失败，概念强度为空：%s" % str(exc)[:200])
        if strong_rows:
            _, top_concepts, concept_warnings = _concept_strength(
                all_matches, strong_rows, api=options.get("api") or hithink_api
            )
            warnings.extend(concept_warnings)
    compare = radar_strategy.compare_results(first, second)
    errors = list(first.get("errors") or []) + list(second.get("errors") or [])
    return {
        "ok": bool(first.get("ok") and second.get("ok")),
        "partial": bool(first.get("ok") != second.get("ok")),
        "scope": "market",
        "compare": True,
        "scan_date": scan_day,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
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
        "compare_result": compare,
        "triggered": compare.get("summary") or {},
        "matches": all_matches,
        "concept_strength": top_concepts,
        "warnings": warnings,
        "errors": errors,
        "elapsed_ms": int(first.get("elapsed_ms") or 0) + int(second.get("elapsed_ms") or 0),
    }


def scan_csv(result: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["股票代码", "股票名称", "策略", "稳健性", "当前价格", "RSI14", "概念", "触发原因", "信号日"]
    )
    for row in result.get("matches") or []:
        strategy = row.get("strategy") or (result.get("params") or {}).get("strategy")
        writer.writerow(
            [
                row.get("symbol"),
                row.get("name"),
                row.get("strategy_label") or radar_strategy.strategy_label(strategy),
                radar_strategy.robustness_text(row.get("robustness")),
                "%.3f" % float(row.get("price") or 0.0),
                "%.2f" % float(row.get("rsi") or 0.0),
                "、".join(row.get("concepts") or []) or "—",
                row.get("reason"),
                row.get("date"),
            ]
        )
    return buf.getvalue()


def save_scan(
    result: Dict[str, Any], out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Persist a compact JSON snapshot; no raw rows or secrets are written."""
    target = Path(out_dir) if out_dir is not None else MARKET_SCAN_DIR
    target.mkdir(parents=True, exist_ok=True)
    scan_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    payload = dict(result or {})
    payload["scan_id"] = scan_id
    payload["saved_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    path = target / ("market_radar_%s.json" % scan_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"scan_id": scan_id, "path": str(path), "payload": payload}
