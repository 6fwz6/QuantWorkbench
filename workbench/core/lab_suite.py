"""V7.4.0: the auto-run validation suite behind the AI diagnosis button.

Clicking "AI 诊断" used to inject two single-cell backtests.  V7.4.0 also runs
the two robustness strategies (walk-forward, per-regime, cost sensitivity) so
the Prompt can state a verdict instead of a table.

Design rules:
  * read bars from market.duckdb (duckdb_feed), never from a single CSV;
  * one strategy failing never hides the other: errors are reported per leg;
  * results are cached per (symbol, as_of, config hash); a stale cache is
    never silently reused for a different decision day.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SCHEMA_VERSION = "v8.3"

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "lab_suite"

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_INSUFFICIENT = "insufficient"

DEFAULT_LOOKBACK_DAYS = 2555
DEFAULT_COST_BPS = 10.0
DEFAULT_TRAIN_DAYS = 252
DEFAULT_TEST_DAYS = 63
DEFAULT_HOLDOUT_DAYS = 126
DEFAULT_BUDGET_S = 120.0
MIN_BARS = 320

SUITE_SPECS: List[Dict[str, Any]] = [
    {
        "key": "mean_reversion",
        "label": "布林带均值回归",
        "strategy": "bollinger_rsi",
        "spec": {"type": "bollinger_rsi", "bb_window": 20, "bb_k": 2.0,
                 "rsi_window": 14, "rsi_entry": 30.0, "rsi_exit": 50.0},
    },
    {
        "key": "momentum",
        "label": "动量突破",
        "strategy": "momentum_breakout",
        "spec": {"type": "momentum_breakout", "breakout_window": 20,
                 "adx_window": 14, "adx_threshold": 25.0, "fast_ma": 20,
                 "slow_ma": 60, "exit_mode": "managed", "atr_stop_mult": 2.0},
    },
]


def _num(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _day_text(value: Any) -> str:
    if value is None:
        return date.today().isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    return text[:10] if len(text) >= 10 else text


def cache_path(symbol: str, as_of: Any) -> Path:
    safe = "".join(ch for ch in str(symbol) if ch.isalnum() or ch in "-_") or "unknown"
    return CACHE_DIR / ("%s_%s.json" % (safe, _day_text(as_of).replace("-", "")))


def _data_stamp(bars: Any) -> str:
    """Hash the ordered input columns, including fill-critical OHLC and volume."""
    if bars is None or len(bars) == 0:
        return "no-bars"
    if "date" not in bars.columns:
        return "unreadable-bars"
    digest = hashlib.sha256(bars.to_json(orient="split", index=False, date_format="iso",
                                        date_unit="ns", double_precision=15).encode("utf-8"))
    return "%s|%d|%s" % (str(bars["date"].iloc[0])[:10], len(bars), digest.hexdigest())


def _signature(symbol: str, as_of: Any, config: Dict[str, Any],
               data_stamp: str = "") -> str:
    blob = json.dumps({"symbol": str(symbol), "as_of": _day_text(as_of),
                       "config": config, "schema": SCHEMA_VERSION,
                       "data": str(data_stamp or "")},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def load_cached(symbol: str, as_of: Any, signature: str) -> Dict[str, Any]:
    path = cache_path(symbol, as_of)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("signature") != signature:
        return {}
    return data


def cached_payload(symbol: str, as_of: Any) -> Dict[str, Any]:
    """Raw cached suite for this symbol/day (signature not enforced).

    Used only to enrich a manually imported pin with the per-regime and
    cost-sensitivity blocks the user already saw, so the Prompt never says
    "not computed" while the same day's suite had those numbers.
    """
    path = cache_path(symbol, as_of)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if str(data.get("symbol") or "") not in ("", str(symbol)):
        return {}
    return data


def save_cache(symbol: str, as_of: Any, payload: Dict[str, Any]) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path(symbol, as_of)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return str(path)


def _bars(symbol: str, as_of: Any, lookback_days: int):
    from workbench.core import bar_reader
    end = _day_text(as_of)
    end_day = date.fromisoformat(end)
    start = (end_day - timedelta(days=int(lookback_days))).isoformat()
    return bar_reader.market_bars(symbol, start, end, as_of=end)


def _run_window(win: Any, test_bars, spec: Dict[str, Any], cfg: Any,
                data_ref: str) -> Dict[str, Any]:
    """Backtest one WFA window from in-memory DuckDB bars (no CSV ref needed)."""
    from workbench.core import backtest
    return backtest.run_backtest_frame(
        test_bars, spec,
        cost_bps=float(cfg.cost_bps),
        t_plus_1=bool(cfg.t_plus_1),
        limit_filter=bool(cfg.limit_filter),
        initial_cash=float(cfg.initial_cash),
        position_pct=float(cfg.position_pct),
        symbol=str(cfg.symbol or ""),
        compact=False,
    )


def _wfa(symbol: str, bars, spec_key: str, cost_bps: float, as_of: Any,
         budget_s: float, progress: Optional[Callable[[int, int], None]]) -> Dict[str, Any]:
    from workbench.core import validation_engine as ve
    cfg = ve.WfaConfig(
        symbol=str(symbol),
        mode=ve.MODE_ROLLING,
        train_days=DEFAULT_TRAIN_DAYS,
        test_days=DEFAULT_TEST_DAYS,
        step_days=DEFAULT_TEST_DAYS,
        holdout_days=DEFAULT_HOLDOUT_DAYS,
        grid=ve.GRID_COARSE,
        strategy=spec_key,
        cost_bps=float(cost_bps),
        workers=1,
        wall_clock_budget_s=float(budget_s),
        as_of=_day_text(as_of),
    )
    return ve.run_wfa(str(symbol), cfg, data_ref="memory://%s" % str(symbol),
                      bars=bars, progress=progress, backtest_runner=_run_window,
                      persist=False)


def _fee_drag(report: Dict[str, Any]) -> Dict[str, Any]:
    from workbench.core import fees as fee_lib
    try:
        return fee_lib.drag(report)
    except Exception:  # noqa: BLE001 - missing evidence must degrade, not crash
        return {"status": "insufficient", "note": "费用归因失败，按未计算处理"}


def _tail_risk(curve: List[Dict[str, Any]], report: Dict[str, Any]) -> Dict[str, Any]:
    from workbench.core import risk_metrics
    try:
        payload = risk_metrics.from_equity(curve)
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(payload, dict):
        return {}
    duration = (report.get("metrics") or {}).get("max_drawdown_duration_days")
    if duration is not None:
        payload["max_drawdown_duration_days"] = duration
    return payload

def _regime(symbol: str, bars, spec: Dict[str, Any], cost_bps: float) -> Dict[str, Any]:
    from workbench.core import backtest, robustness
    report = backtest.run_backtest_frame(bars, dict(spec), cost_bps=float(cost_bps),
                                         symbol=str(symbol), compact=False)
    curve = [point for point in (report.get("equity_curve") or [])
             if isinstance(point, dict) and point.get("date") and point.get("equity") is not None]
    if len(curve) < 60:
        return {"status": STATUS_INSUFFICIENT,
                "note": "权益曲线不足 60 个点，无法按环境拆分"}
    series = robustness.regime_series(robustness.index_frame({str(symbol): bars}))
    dates = [str(point.get("date"))[:10] for point in curve]
    labels = robustness.regime_for_dates(series, dates)
    equity = [{"date": dates[i], "equity": _num(curve[i].get("equity"))}
              for i in range(len(curve))]
    payload = robustness.regime_breakdown(equity, labels)
    payload["note"] = ("环境标签用本标的自身等权指数近似，t-1 生效；首 200 根为未知，"
                       "某环境不足 60 根记为样本不足。")
    payload["evidence"] = {
        "audit": report.get("audit") or {},
        "data_provenance": report.get("data_provenance") or {},
        "fee_drag": _fee_drag(report),
        "tail_risk": _tail_risk(curve, report),
    }
    return payload


def _sensitivity(symbol: str, bars, spec: Dict[str, Any], base_bps: float) -> Dict[str, Any]:
    from workbench.core import backtest, robustness
    results: List[Dict[str, Any]] = []
    for row in robustness.cost_ladder(float(base_bps)):
        try:
            report = backtest.run_backtest_frame(bars, dict(spec),
                                                cost_bps=float(row["cost_bps"]),
                                                symbol=str(symbol), compact=True)
            metrics = report.get("metrics") or {}
            results.append({"multiplier": row["multiplier"], "cost_bps": row["cost_bps"],
                            "total_return": metrics.get("total_return"),
                            "trades": metrics.get("trades")})
        except Exception as exc:  # noqa: BLE001 - one rung failing must not hide the rest
            results.append({"multiplier": row["multiplier"], "cost_bps": row["cost_bps"],
                            "total_return": None, "trades": None,
                            "error": str(exc)[:160]})
    return robustness.sensitivity_check(results)


def run_suite(symbol: str, *, as_of: Any = None, initial_cash: float = 1_000_000.0,
              cost_bps: float = DEFAULT_COST_BPS, lookback_days: int = DEFAULT_LOOKBACK_DAYS,
              budget_s: float = DEFAULT_BUDGET_S, use_cache: bool = True,
              progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
    """Run WFA plus regime and cost evidence for both suite strategies."""
    started = time.time()
    config = {"cost_bps": float(cost_bps), "lookback_days": int(lookback_days),
              "train": DEFAULT_TRAIN_DAYS, "test": DEFAULT_TEST_DAYS,
              "holdout": DEFAULT_HOLDOUT_DAYS, "initial_cash": float(initial_cash),
              "strategies": [item["key"] for item in SUITE_SPECS]}
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "symbol": str(symbol or ""),
        "as_of": _day_text(as_of),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "signature": "",
        "data_stamp": "",
        "config": config,
        "status": STATUS_OK,
        "strategies": [],
        "elapsed_s": 0.0,
        "cached": False,
        "warnings": [],
    }
    try:
        bars = _bars(symbol, as_of, lookback_days)
    except Exception as exc:  # noqa: BLE001 - a broken feed must degrade, not crash the page
        payload["status"] = STATUS_INSUFFICIENT
        payload["warnings"].append("行情读取失败：%s" % str(exc)[:200])
        return payload
    if bars is None or len(bars) < MIN_BARS:
        payload["status"] = STATUS_INSUFFICIENT
        payload["warnings"].append(
            "本地日线不足 %d 根（实得 %s），未运行套件；请先到【数据】页刷新缓存。"
            % (MIN_BARS, 0 if bars is None else len(bars)))
        return payload
    payload["data_stamp"] = _data_stamp(bars)
    payload["signature"] = _signature(symbol, as_of, config, payload["data_stamp"])
    # Regime/cost legs consume the full range, not just the WFA windows.
    # Register before execution or returning cached research to avoid exposing an
    # interval and later scoring it as an unopened hold-out in the same workbench.
    from workbench.core import holdout_access, validation_engine
    try:
        days = [_day_text(day) for day in bars["date"]]
        receipt = holdout_access.record_research(
            validation_engine.VALIDATION_DIR, symbol=symbol, report_hash=payload["signature"],
            intervals=[{"start": min(days), "end": max(days), "role": "lab_suite", "window": 0}],
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on missing development coverage
        payload["status"] = STATUS_INSUFFICIENT
        payload["warnings"].append("无法登记套件开发范围，未读取策略结果：%s" % str(exc)[:160])
        return payload
    payload["development_access"] = receipt
    if receipt["conflicts"]:
        payload["warnings"].append("套件区间与已开启放弃独立性的留出区间重叠；仅作开发研究。")
    if use_cache:
        cached = load_cached(symbol, as_of, payload["signature"])
        if cached:
            cached["cached"] = True
            cached["development_access"] = receipt
            cached["warnings"] = list(dict.fromkeys((cached.get("warnings") or []) + payload["warnings"]))
            return cached
    total_steps = len(SUITE_SPECS) * 3
    step = 0
    for item in SUITE_SPECS:
        key = str(item["key"])
        spec = dict(item["spec"])
        leg: Dict[str, Any] = {"key": key, "label": str(item["label"]), "ok": True,
                               "error": "", "wfa": {}, "regime": {}, "sensitivity": {},
                               "evidence": {},
                               "report_hash": ""}
        try:
            leg["wfa"] = _wfa(symbol, bars, str(item.get("strategy") or key),
                              cost_bps, as_of, budget_s, None)
            leg["report_hash"] = str((leg["wfa"] or {}).get("report_hash") or "")
        except Exception as exc:  # noqa: BLE001 - report, never fabricate
            leg["ok"] = False
            leg["error"] = "WFA 失败：%s" % str(exc)[:200]
        step += 1
        if progress:
            progress(step, total_steps)
        try:
            leg["regime"] = _regime(symbol, bars, spec, cost_bps)
            leg["evidence"] = dict(leg["regime"].pop("evidence", {}) or {})
        except Exception as exc:  # noqa: BLE001
            leg["regime"] = {"status": STATUS_INSUFFICIENT, "note": "分环境失败：%s" % str(exc)[:160]}
            leg["evidence"] = {}
        step += 1
        if progress:
            progress(step, total_steps)
        try:
            leg["sensitivity"] = _sensitivity(symbol, bars, spec, cost_bps)
        except Exception as exc:  # noqa: BLE001
            leg["sensitivity"] = {"status": STATUS_INSUFFICIENT, "rows": [],
                                  "note": "敏感性失败：%s" % str(exc)[:160]}
        step += 1
        if progress:
            progress(step, total_steps)
        payload["strategies"].append(leg)
    if any(not leg.get("ok") for leg in payload["strategies"]):
        payload["status"] = STATUS_PARTIAL
    payload["elapsed_s"] = round(time.time() - started, 2)
    try:
        payload["cache_path"] = save_cache(symbol, as_of, payload)
    except OSError as exc:
        payload["warnings"].append("套件结果未落盘：%s" % str(exc)[:160])
    return payload


PIN_DIR = ROOT / "reports" / "validation" / "prompt_import"
PIN_KIND = "lab_suite_pin"


def pin_path(symbol: str, as_of: Any) -> Path:
    safe = "".join(ch for ch in str(symbol) if ch.isalnum() or ch in "-_") or "unknown"
    return PIN_DIR / ("%s_%s.json" % (safe, _day_text(as_of).replace("-", "")))


def pin_result(payload: Dict[str, Any], *, notes: str = "") -> Dict[str, Any]:
    """Freeze one finished suite result so the Prompt can cite exactly what the user saw."""
    data = payload if isinstance(payload, dict) else {}
    if str(data.get("status") or "") not in (STATUS_OK, STATUS_PARTIAL):
        raise ValueError("套件尚未跑完（status=%s），不能导入 Prompt"
                         % str(data.get("status") or "unknown"))
    if not data.get("strategies"):
        raise ValueError("套件没有任何策略结果，不能导入 Prompt")
    symbol = str(data.get("symbol") or "")
    as_of = _day_text(data.get("as_of"))
    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": PIN_KIND,
        "symbol": symbol,
        "as_of": as_of,
        "imported_at": datetime.now().isoformat(timespec="seconds"),
        "source": "manual_import",
        "signature": str(data.get("signature") or ""),
        "config": dict(data.get("config") or {}),
        "strategies": data.get("strategies") or [],
        "report_hashes": [str(r) for r in (data.get("report_hashes") or [])
                          or [leg.get("report_hash") for leg in (data.get("strategies") or [])
                              if isinstance(leg, dict) and leg.get("report_hash")]],
        "status": str(data.get("status") or ""),
        "elapsed_s": data.get("elapsed_s"),
        "notes": str(notes or "用户于策略实验室手动导入"),
    }
    PIN_DIR.mkdir(parents=True, exist_ok=True)
    path = pin_path(symbol, as_of)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
    record["path"] = str(path)
    return record


def load_pin(symbol: str, as_of: Any = None) -> Dict[str, Any]:
    """Return the pinned snapshot for this symbol; newest first when as_of is None."""
    target = pin_path(symbol, as_of) if as_of else None
    if target is not None:
        candidates = [target] if target.exists() else []
    else:
        safe = "".join(ch for ch in str(symbol) if ch.isalnum() or ch in "-_") or "unknown"
        candidates = sorted(PIN_DIR.glob("%s_*.json" % safe), reverse=True) if PIN_DIR.exists() else []
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("kind") == PIN_KIND:
            data["path"] = str(path)
            return data
    return {}


def latest_pin(symbol: str) -> Dict[str, Any]:
    """Newest pinned snapshot for a symbol, whatever decision day it was taken on."""
    code = str(symbol or "").strip()
    if not code:
        return {}
    try:
        files = sorted(PIN_DIR.glob("%s_*.json" % code),
                       key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return {}
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a corrupt pin is simply a miss
            continue
        if isinstance(payload, dict) and str(payload.get("kind") or "") == PIN_KIND:
            return payload
    return {}


def pin_status(symbol: str, as_of: Any) -> Dict[str, Any]:
    """Tell the UI whether the pinned evidence is fresh, stale or missing."""
    pin = load_pin(symbol, as_of)
    if not pin:
        older = load_pin(symbol)
        if older:
            return {"state": "stale", "pin": older,
                    "label": "⚠️ 已导入 %s 的快照，与本次决策日 %s 不一致"
                             % (older.get("as_of"), _day_text(as_of))}
        return {"state": "missing", "pin": {}, "label": "⬜ 尚未导入本次结果"}
    return {"state": "imported", "pin": pin,
            "label": "✅ 已导入（as_of %s，%s）" % (pin.get("as_of"),
                                                  str(pin.get("imported_at") or "")[11:16])}


def summarise(payload: Any) -> str:
    data = payload if isinstance(payload, dict) else {}
    if not data:
        return "套件未运行"
    parts = [str(data.get("symbol") or ""), "%.2fs" % float(_num(data.get("elapsed_s")) or 0.0)]
    for leg in data.get("strategies") or []:
        if not isinstance(leg, dict):
            continue
        metrics = (leg.get("wfa") or {}).get("metrics") or {}
        parts.append("%s 夏普 %s" % (str(leg.get("label") or leg.get("key")),
                                     "-" if _num(metrics.get("oos_sharpe")) is None
                                     else "%.2f" % float(_num(metrics.get("oos_sharpe")))))
    return " | ".join(parts)
