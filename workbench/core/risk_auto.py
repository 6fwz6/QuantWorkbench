# -*- coding: utf-8 -*-
"""V5.3 T1: 本地风控自动回测与 Top3 亏损归因。

`analyze_symbol()` 只读取本地 none 复权日线缓存，严格按 as_of 做 PIT 截断，
复用 quant_mcp.BacktestEngine 的成交路径（T+1、一字板、双边成本），返回历史最大
回撤与已实现亏损 Top3。该模块是只读分析层：不保存回测 run、不写缓存、不访问网络、
不修改 PIT/撮合逻辑。数据不足或无完整交易回合时返回 ok=False，不抛异常。
"""
from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import quant_mcp as qm

from . import fees

MIN_BARS = 20
REASON_PREFIX = "无法计算历史回撤"
DEFAULT_SPEC: Dict[str, Any] = {
    "type": "bollinger_rsi",
    "bb_window": 20,
    "bb_k": 2.0,
    "rsi_window": 14,
    "rsi_entry": 30.0,
    "rsi_exit": 50.0,
}


def _symbol_code(symbol: Any) -> str:
    raw = str(symbol).strip().upper()
    for suffix in (".SH", ".SZ", ".BJ"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.split(".")[0] or str(symbol).strip()


def _candidate_symbol_keys(symbol: Any) -> List[str]:
    raw = str(symbol).strip()
    code = _symbol_code(symbol)
    keys: List[str] = []
    for key in (raw, code, raw.upper(), code.upper()):
        if key and key not in keys:
            keys.append(key)
    return keys


def _cache_dirs(cache_dir: Optional[Any]) -> List[Path]:
    """Resolve read-only cache directories without ever creating a directory."""
    if cache_dir is None:
        return [Path(qm.CACHE_DIR)]
    base = Path(cache_dir).expanduser()
    dirs = [base]
    nested = base / "cache"
    if nested.is_dir() and nested != base:
        dirs.append(nested)
    return dirs


def _locate_cache(symbol: Any, cache_dir: Optional[Any]) -> Tuple[Optional[Path], str]:
    code = _symbol_code(symbol)
    for directory in _cache_dirs(cache_dir):
        for key in _candidate_symbol_keys(symbol):
            candidate = directory / ("%s_d1_none.csv" % key)
            if candidate.is_file():
                return candidate, code
    return None, code


def _parse_as_of(as_of: Any) -> Optional[pd.Timestamp]:
    if as_of is None:
        return None
    if isinstance(as_of, int) and 19000101 <= as_of <= 21001231:
        text = str(as_of)
        value = pd.Timestamp("%s-%s-%s" % (text[:4], text[4:6], text[6:8]))
    else:
        value = pd.Timestamp(as_of)
    if pd.isna(value):
        raise ValueError("as_of is not a valid date")
    return value.normalize()


def _merge_spec(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = dict(DEFAULT_SPEC)
    if spec:
        merged.update(dict(spec))
    if "type" not in merged or merged.get("type") is None:
        merged["type"] = "bollinger_rsi"
    return merged


def _temp_run_id(code: str, as_of_text: Optional[str]) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return "auto_%s_%s_%s" % (code, (as_of_text or "latest").replace("-", ""), stamp)


def _base_result(*, symbol: str, as_of_text: Optional[str], capital: float,
                 strategy: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ok": False,
        "reason": "",
        "max_dd": None,
        "run_id": None,
        "data_ref": None,
        "trades": 0,
        "metrics": {},
        "top_losses": [],
        "drawdown_attribution": {},
        "peak_date": None,
        "trough_date": None,
        "recovery_date": None,
        "bars": 0,
        "first_date": None,
        "last_date": None,
        "source": "auto",
        "symbol": symbol,
        "as_of": as_of_text,
        "capital": float(capital),
        "strategy": strategy,
        "fee_model": None,
        "fee_model_label": "",
        "cost_mode": "cost_bps",
    }


def _fail(result: Dict[str, Any], reason: str, **updates: Any) -> Dict[str, Any]:
    result.update(updates)
    result["ok"] = False
    result["max_dd"] = None
    result["reason"] = REASON_PREFIX + "（" + reason + "）"
    return result


def _exit_reason(fill: Dict[str, Any], buy: Optional[Dict[str, Any]],
                 engine: Any, strategy: Dict[str, Any],
                 bars: pd.DataFrame) -> str:
    """Name the exit rule from the recorded fill, falling back to 策略出场."""
    exit_date = str(fill.get("date"))
    entry_date = str(buy.get("date")) if buy else None
    for event in getattr(engine, "trailing_events", []) or []:
        if str(event.get("exit_date")) != exit_date:
            continue
        if entry_date is None or str(event.get("entry_date")) == entry_date:
            return "止损"
    kind = str(strategy.get("type") or "").lower()
    if kind in ("bollinger_rsi", "boll_rsi", "mean_reversion"):
        window = int(strategy.get("bb_window", 20))
        rsi_n = int(strategy.get("rsi_window", 14))
        exit_level = float(strategy.get("rsi_exit", 50.0))
        j = int(fill.get("bar_index", -1)) - 1
        if 0 <= j < len(bars):
            close = bars["close"].astype(float)
            mid = close.rolling(window, min_periods=window).mean()
            rsi = qm.rsi_wilder(close, rsi_n)
            mid_value = mid.iloc[j]
            rsi_value = rsi.iloc[j]
            if not pd.isna(mid_value) and float(close.iloc[j]) >= float(mid_value):
                return "中轨"
            if not pd.isna(rsi_value) and float(rsi_value) > exit_level:
                return "RSI"
    return "策略出场"


def _top_losses(engine: Any, strategy: Dict[str, Any],
                bars: pd.DataFrame, symbol: str) -> List[Dict[str, Any]]:
    """Pair every buy fill with its sell fill and keep the 3 largest realized losses."""
    pairs: List[Dict[str, Any]] = []
    buy: Optional[Dict[str, Any]] = None
    for fill in getattr(engine, "fills", []) or []:
        side = str(fill.get("side"))
        if side == "buy":
            buy = fill
            continue
        if side != "sell":
            continue
        pnl = fill.get("realized_pnl")
        if buy is None or pnl is None:
            buy = None
            continue
        quantity = int(fill.get("qty") or 0)
        entry_cost = float(buy.get("qty") or 0) * float(buy.get("fill_price") or 0.0)
        pnl_value = float(pnl)
        if pnl_value < 0.0:
            pairs.append({
                "entry_date": str(buy.get("date")),
                "exit_date": str(fill.get("date")),
                "symbol": symbol,
                "pnl": qm._round(pnl_value),
                "return_pct": (qm._round(pnl_value / entry_cost)
                               if entry_cost > 0 else None),
                "reason": _exit_reason(fill, buy, engine, strategy, bars),
                "qty": quantity,
            })
        buy = None
    pairs.sort(key=lambda item: float(item.get("pnl") or 0.0))
    return pairs[:3]


def analyze_symbol(symbol: str, as_of: Any, *,
                   capital: float = 1_000_000.0,
                   fee_model: Any = None,
                   spec: Optional[Dict[str, Any]] = None,
                   cache_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Run a silent, point-in-time drawdown analysis for one symbol.

    Parameters
    ----------
    symbol : A-share/ETF code, e.g. "600000".
    as_of : decision date; no bar after it is ever read into the backtest.
    capital : initial cash for the analysis run (default 1,000,000).
    fee_model : optional dict/FeeModel passed to the existing engine; None keeps
        the historical 10 bps-per-side cost path.
    spec : optional strategy spec; default is bollinger_rsi(20, 2.0, 14, 30, 50).
    cache_dir : optional local cache directory; default qm.CACHE_DIR.

    The function never writes a run, never refreshes data and never raises for
    ordinary data problems: the failure reason is returned in `reason`.
    """
    strategy = _merge_spec(spec)
    code = _symbol_code(symbol)
    try:
        resolved_fee = fees.resolve_fee_model(fee_model) if fee_model is not None else None
    except Exception as exc:  # noqa: BLE001 - invalid user fee config must not crash
        result = _base_result(symbol=code, as_of_text=None,
                              capital=capital, strategy=strategy)
        return _fail(result, "参数错误：费用模型无效（%s）" % exc)
    try:
        as_of_ts = _parse_as_of(as_of)
    except Exception as exc:
        result = _base_result(symbol=code, as_of_text=None,
                              capital=capital, strategy=strategy)
        return _fail(result, "参数错误：as_of 无法解析（%s）" % exc)
    as_of_text = as_of_ts.strftime("%Y-%m-%d") if as_of_ts is not None else None
    result = _base_result(symbol=code, as_of_text=as_of_text,
                          capital=capital, strategy=strategy)
    if resolved_fee is not None:
        result.update({
            "fee_model": resolved_fee.as_dict(),
            "fee_model_label": fees.fee_model_label(resolved_fee),
            "cost_mode": "fee_model",
        })
    if not math.isfinite(float(capital)) or float(capital) <= 0.0:
        return _fail(result, "参数错误：capital 必须大于 0")

    path, code = _locate_cache(symbol, cache_dir)
    if path is None:
        return _fail(result, "数据不足：无本地 none 缓存，请先拉取该标的日线")
    result["symbol"] = code

    try:
        cached = qm._read_cache(path)
    except Exception as exc:
        return _fail(result, "数据不足：本地 none 缓存无法读取（%s）" % exc)
    if cached is None or len(cached) == 0:
        return _fail(result, "数据不足：本地 none 缓存为空")
    for column in ("date", "open", "high", "low", "close", "volume"):
        if column not in cached.columns:
            return _fail(result, "数据不足：缓存缺少 %s 列" % column)

    try:
        work = cached.copy()
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        if as_of_ts is not None:
            work = work[work["date"] <= as_of_ts].reset_index(drop=True)
    except Exception as exc:
        return _fail(result, "数据不足：缓存日期无法解析（%s）" % exc)
    if len(work) == 0:
        return _fail(result, "数据不足：as_of 之前没有可用日线")
    bars = int(len(work))
    first_date = pd.Timestamp(work["date"].iloc[0]).strftime("%Y-%m-%d")
    last_date = pd.Timestamp(work["date"].iloc[-1]).strftime("%Y-%m-%d")
    result.update({"bars": bars, "first_date": first_date, "last_date": last_date})
    if bars < MIN_BARS:
        return _fail(result, "数据不足：仅 %d 根日线，至少需要 %d 根"
                     % (bars, MIN_BARS))

    # The ref hash is computed on the raw PIT window, exactly like
    # workbench.core.data.snapshot: volume repair happens after the audit hash.
    raw_window = work.reset_index(drop=True)
    try:
        raw_sha = qm._frame_sha(raw_window)
    except Exception as exc:
        return _fail(result, "数据不足：无法计算数据指纹（%s）" % exc)
    data_ref = qm._make_ref(code, "none", first_date, last_date, raw_sha)
    result["data_ref"] = data_ref

    run_bars = raw_window
    if qm.volume_units is not None:
        try:
            run_bars, _volume_info = qm.volume_units.normalize_volume(raw_window)
        except Exception as exc:
            return _fail(result, "数据不足：成交量单位修复失败（%s）" % exc)

    try:
        engine = qm.BacktestEngine(
            run_bars,
            cost_bps=qm.DEFAULT_COST_BPS,
            t_plus_1=True,
            limit_filter=True,
            initial_cash=float(capital),
            position_pct=1.0,
            fee_model=resolved_fee,
        )
        report = engine.run(strategy)
    except Exception as exc:
        return _fail(result, "回测异常：%s" % exc)

    metrics = dict(report.get("metrics") or {})
    trades = int(metrics.get("trades") or 0)
    round_trips = int(metrics.get("round_trips") or 0)
    max_dd = metrics.get("max_drawdown")
    run_id = _temp_run_id(code, last_date)
    attribution = dict(report.get("drawdown_attribution") or {})
    result.update({
        "run_id": run_id,
        "trades": trades,
        "metrics": metrics,
        "top_losses": _top_losses(engine, strategy, run_bars, code),
        "drawdown_attribution": attribution,
        "peak_date": attribution.get("peak_date"),
        "trough_date": attribution.get("trough_date"),
        "recovery_date": attribution.get("recovery_date"),
    })
    if trades <= 0 or round_trips <= 0:
        return _fail(result, "无交易：回测期内没有完整的买入-卖出回合")
    if max_dd is None:
        return _fail(result, "无交易：回测结果没有可计算的最大回撤")
    try:
        max_dd_value = float(max_dd)
    except (TypeError, ValueError):
        return _fail(result, "无交易：最大回撤不是有效数值")
    if not math.isfinite(max_dd_value):
        return _fail(result, "无交易：最大回撤不是有限数值")

    result.update({"ok": True, "reason": "", "max_dd": max_dd_value})
    return result


__all__ = ["DEFAULT_SPEC", "MIN_BARS", "analyze_symbol"]
