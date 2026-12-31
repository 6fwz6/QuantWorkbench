# -*- coding: utf-8 -*-
"""External-signal backtests on the existing daily engine.

This module is a link/backtest harness, not a strategy verdict.  The B baseline
found no out-of-sample predictive power (RankIC -0.0275, groups non-monotonic),
so its numbers must never be read as evidence for trading the model.

Accepted CSV shape: date,symbol plus exactly one score column from
prob_up / prob / score / signal; rank is optional (1 = best).  A signal column
containing only -1/0/1 is treated as a discrete action (+1 buy/hold, 0 or
-1 exit); any other score is thresholded.  Duplicate date/symbol rows are
rejected so a run cannot silently pick one of two conflicting signals.

Two paths are provided:
* run_single_signal -- one symbol, threshold or discrete signal, reuses the
  existing BacktestEngine (via a thin risk-aware subclass).
* run_portfolio_signal -- top-N names per signal date, equal-weight, shared cash.

Both are daily-bar, dry-run only.  No network, no broker, no live mode.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_mcp as qm  # noqa: E402
from workbench.core import data, preflight, risk  # noqa: E402

RUN_DIR = ROOT / "reports" / "workbench_runs"
SIGNAL_GLOB = "*_signals.csv"
SCORE_COLUMNS = ("prob_up", "prob", "score", "signal")
DEFAULT_THRESHOLD = 0.55
DEFAULT_TOP_N = 3
DEFAULT_STRATEGY_MAX_DD = 0.10
DEFAULT_MAX_TOTAL_LOSS = 0.10
DEFAULT_STOP_ATR_MULT = 2.0


# ---------------------------------------------------------------------------
# signal CSV helpers
# ---------------------------------------------------------------------------

def list_signal_csvs() -> List[Dict[str, Any]]:
    """Newest-first list of prediction signal files, restricted to RUN_DIR."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    for path in sorted(RUN_DIR.glob(SIGNAL_GLOB), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = signal_file_meta(path)
        except Exception as exc:  # a malformed file must not hide the others
            out.append({"path": str(path), "label": "%s (读取失败: %s)" % (path.name, exc),
                        "name": path.name, "error": str(exc)})
            continue
        out.append({
            "path": str(path),
            "name": path.name,
            "label": "%s · %s..%s · %d 行" % (
                path.name, meta["first_date"], meta["last_date"], meta["rows"]),
            "meta": meta,
        })
    return out


def signal_file_meta(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError("signal CSV not found: %s" % p)
    df = load_signal_csv(p)
    run_json = p.with_name(p.name.replace("_signals.csv", ".json"))
    b_verdict = None
    b_rank_ic = None
    if run_json.exists():
        try:
            payload = json.loads(run_json.read_text(encoding="utf-8"))
            b_verdict = payload.get("verdict")
            if b_verdict is None:
                b_verdict = payload.get("result", {}).get("verdict")
            b_rank_ic = payload.get("rank_ic")
            if b_rank_ic is None:
                b_rank_ic = (payload.get("metrics") or {}).get("rank_ic")
            if b_rank_ic is None:
                b_rank_ic = payload.get("result", {}).get("rank_ic")
        except Exception:
            pass
    return {
        "path": str(p),
        "name": p.name,
        "sha256": _sha256_file(p),
        "rows": int(len(df)),
        "symbols": sorted(df["symbol"].unique().tolist()),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_date": df["date"].max().strftime("%Y-%m-%d"),
        "signal_kind": _signal_kind(df),
        "signal_column": str(df["signal_column"].iloc[0]) if len(df) else None,
        "has_rank": bool("rank" in df.columns),
        "b_verdict": b_verdict,
        "b_rank_ic": b_rank_ic,
    }


def load_signal_csv(path: str | Path) -> pd.DataFrame:
    """Load and normalise an external signal CSV.

    The score is copied to prob_up for backward compatibility; the original
    column name and semantic kind are kept in signal_column / signal_kind.
    """
    p = Path(path)
    df = pd.read_csv(p)
    missing = {"date", "symbol"} - set(df.columns)
    if missing:
        raise ValueError("signal CSV missing columns: %s" % ", ".join(sorted(missing)))
    score_col = next((c for c in SCORE_COLUMNS if c in df.columns), None)
    if score_col is None:
        raise ValueError(
            "signal CSV needs one score column: %s" % ", ".join(SCORE_COLUMNS)
        )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["prob_up"] = pd.to_numeric(df[score_col], errors="coerce")
    if df["prob_up"].isna().any():
        raise ValueError("signal CSV has non-numeric %s rows" % score_col)
    if "rank" in df.columns:
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    if score_col == "signal":
        vals = set(float(x) for x in df["prob_up"].unique())
        kind = "discrete" if vals and vals <= {-1.0, 0.0, 1.0} else "score"
    elif score_col in ("prob_up", "prob"):
        kind = "probability"
    else:
        kind = "score"
    df["signal_kind"] = kind
    df["signal_column"] = score_col
    if df.duplicated(["date", "symbol"]).any():
        raise ValueError(
            "signal CSV has duplicate date/symbol rows; keep exactly one row per date+symbol"
        )
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    return df


def _signal_kind(df: pd.DataFrame) -> str:
    if len(df) and "signal_kind" in df.columns:
        return str(df["signal_kind"].iloc[0])
    return "probability"


def _ordered(group: pd.DataFrame) -> pd.DataFrame:
    """Rank ascending when available, otherwise score descending."""
    if "rank" in group.columns and group["rank"].notna().all():
        return group.sort_values(["rank", "prob_up"], ascending=[True, False])
    return group.sort_values("prob_up", ascending=False)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atr_series(bars: pd.DataFrame, window: int = 14) -> np.ndarray:
    """Same ATR definition as data.price_atr: mean of the last 14 true ranges."""
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean().to_numpy(dtype=float)


def _signal_actions_single(bars: pd.DataFrame, sig: pd.DataFrame, threshold: float) -> np.ndarray:
    discrete = _signal_kind(sig) == "discrete"
    by_date = {pd.Timestamp(r.date): float(r.prob_up) for r in sig.itertuples(index=False)}
    out = np.zeros(len(bars), dtype=int)
    for i, dt in enumerate(pd.to_datetime(bars["date"])):
        p = by_date.get(pd.Timestamp(dt))
        if p is None:
            continue
        if discrete:
            # +1 = long/hold, 0 or -1 = exit.  A flat signal is an exit, not a hold.
            out[i] = 1 if p > 0 else -1
        else:
            out[i] = 1 if p >= float(threshold) else -1
    return out


def _signal_targets(df: pd.DataFrame, mode: str, threshold: float, top_n: int) -> Dict[pd.Timestamp, set]:
    """Signal date -> set of symbols to hold.  Decisions use that day's close."""
    mode = str(mode).lower()
    discrete = _signal_kind(df) == "discrete"
    out: Dict[pd.Timestamp, set] = {}
    for dt, group in df.groupby("date", sort=True):
        if discrete:
            candidates = group[group["prob_up"] > 0]
            g = _ordered(candidates)
            if mode in ("top_n", "topn", "rank"):
                picked = g.head(max(int(top_n), 1))["symbol"].tolist()
            elif mode in ("threshold", "single"):
                picked = g["symbol"].tolist()
            else:
                raise ValueError("unknown signal mode %r (use top_n or threshold)" % mode)
        else:
            g = _ordered(group)
            if mode in ("top_n", "topn", "rank"):
                picked = g.head(max(int(top_n), 1))["symbol"].tolist()
            elif mode in ("threshold", "single"):
                picked = g[g["prob_up"] >= float(threshold)]["symbol"].tolist()
            else:
                raise ValueError("unknown signal mode %r (use top_n or threshold)" % mode)
        out[pd.Timestamp(dt)] = set(str(x) for x in picked)
    return out


# ---------------------------------------------------------------------------
# risk-aware single-symbol engine
# ---------------------------------------------------------------------------

class RiskAwareBacktestEngine(qm.BacktestEngine):
    """Existing daily engine + per-buy preflight through workbench.risk.

    A order is reduced to the binding 20% / ATR*2 cap.  If the portfolio
    drawdown gate fails, the buy is blocked rather than silently resized.
    """

    def __init__(self, *args: Any, symbol: str = "", strategy_max_dd: float = DEFAULT_STRATEGY_MAX_DD,
                 max_total_loss_pct: float = DEFAULT_MAX_TOTAL_LOSS,
                 stop_atr_mult: float = DEFAULT_STOP_ATR_MULT, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.symbol = str(symbol)
        self.strategy_max_dd = float(strategy_max_dd)
        self.max_total_loss_pct = float(max_total_loss_pct)
        self.stop_atr_mult = float(stop_atr_mult)
        self.atr = _atr_series(self.bars)
        self.risk_events: List[Dict[str, Any]] = []
        self.invested_pct = min(float(self.position_pct), 0.20)

    def _risk_eval(self, i: int, qty: int, price: float) -> Dict[str, Any]:
        atr_sig = self.atr[i - 1] if i > 0 else float("nan")
        atr14 = None if not math.isfinite(float(atr_sig)) else float(atr_sig)
        equity = self._equity_at_open(i)
        return risk.evaluate_risk(
            {"symbol": self.symbol, "side": "buy", "qty": int(qty), "price": float(price),
             "atr14": atr14, "stop_atr_mult": self.stop_atr_mult, "lot": self.lot},
            {"equity": float(equity), "strategy_max_dd": self.strategy_max_dd,
             "invested_pct": self.invested_pct},
            {"max_position_pct": 0.20, "max_trade_loss_pct": 0.01,
             "max_total_loss_pct": self.max_total_loss_pct, "lot": self.lot},
        )

    def _equity_at_open(self, i: int) -> float:
        return self.cash + self.total_shares() * float(self.o[i])

    def buy(self, i: int, qty: Optional[int] = None, *, reason: str = "signal_entry",
            signal_bar_index: Optional[int] = None) -> bool:
        order = {"reason": reason, "signal_bar_index": signal_bar_index}
        opening = float(self.o[i])
        if (self.limit_gate(i) == "limit_up_locked"
                or not math.isfinite(opening) or opening <= 0):
            return super().buy(i, qty, **order)
        fill = opening * (1.0 + self.cost_bps / 1e4) if self.fee_model is None else opening
        if qty is None:
            budget = min(self.cash * self.position_pct, self._equity_at_open(i) * 0.20)
            qty = int(math.floor(budget / (fill * self.lot))) * self.lot
        qty = int(qty)
        if qty < self.lot:
            self._next_order(i, reason, signal_bar_index)
            self._reject(i, "buy", "below_lot_size")
            return False
        first = self._risk_eval(i, qty, fill)
        if first["verdict"] != "PASS":
            allowed = int(first.get("max_allowed_qty") or 0)
            if allowed >= self.lot:
                second = self._risk_eval(i, allowed, fill)
                if second["verdict"] == "PASS":
                    qty = allowed
                    first = second
            if first["verdict"] != "PASS":
                self._next_order(i, reason, signal_bar_index)
                self._reject(i, "buy", "risk_gate_block")
                self._record_risk(i, qty, first)
                return False
        ok = super().buy(i, qty, **order)
        if ok and self.fills:
            actual = int(self.fills[-1].get("qty") or qty)
            self._record_risk(i, actual, first)
        return ok

    def _record_risk(self, i: int, qty: int, result: Dict[str, Any]) -> None:
        if len(self.risk_events) >= 500:
            return
        self.risk_events.append({
            "date": self._date_str(i),
            "qty": int(qty),
            "verdict": result.get("verdict"),
            "binding": result.get("binding"),
            "checks": result.get("checks"),
        })

    def sell(self, i: int, qty: Optional[int] = None, *, reason: str = "signal_exit",
             signal_bar_index: Optional[int] = None) -> bool:
        before = [dict(x) for x in self.lots]
        ok = super().sell(i, qty, reason=reason, signal_bar_index=signal_bar_index)
        if not ok or not self.fills:
            return ok
        fill = self.fills[-1]
        if fill.get("side") != "sell":
            return ok
        remaining = int(fill["qty"])
        days = 0.0
        first_date = None
        for lot in before:
            if remaining <= 0:
                break
            if self.t_plus_1 and lot["bar_index"] >= i:
                continue
            take = min(int(lot["qty"]), remaining)
            remaining -= take
            days += take * (i - int(lot["bar_index"]))
            if first_date is None:
                first_date = pd.Timestamp(self.dates[int(lot["bar_index"])]).strftime("%Y-%m-%d")
        if fill["qty"] > 0:
            fill["holding_days"] = round(days / int(fill["qty"]), 3)
            fill["entry_date"] = first_date
        return ok

    def report(self, strategy_spec: Dict[str, Any], *, compact: bool = False) -> Dict[str, Any]:
        rep = super().report(strategy_spec, compact=compact)
        _add_trade_metrics(rep, self.fills, self.bars, self.initial_cash)
        rep["risk_preflight"] = {
            "strategy_max_dd": self.strategy_max_dd,
            "invested_pct": self.invested_pct,
            "max_total_loss_pct": self.max_total_loss_pct,
            "events": self.risk_events,
            "blocked": sum(1 for x in self.risk_events if x.get("verdict") != "PASS"),
            "passed": sum(1 for x in self.risk_events if x.get("verdict") == "PASS"),
        }
        return rep


def _trade_metrics(fills: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sells = [f for f in fills if f.get("side") == "sell"]
    wins = [f for f in sells if float(f.get("realized_pnl") or 0.0) > 0]
    losses = [f for f in sells if float(f.get("realized_pnl") or 0.0) < 0]
    avg_win = float(np.mean([float(f["realized_pnl"]) for f in wins])) if wins else None
    avg_loss = float(np.mean([float(f["realized_pnl"]) for f in losses])) if losses else None
    pl_ratio = None
    if avg_win is not None and avg_loss is not None and abs(avg_loss) > 0:
        pl_ratio = avg_win / abs(avg_loss)
    holding = [float(f["holding_days"]) for f in sells if f.get("holding_days") is not None]
    qty = [float(f["qty"]) for f in sells if f.get("holding_days") is not None]
    avg_holding = (sum(h * q for h, q in zip(holding, qty)) / sum(qty)
                   if qty and sum(qty) > 0 else None)
    return {
        "profit_loss_ratio": qm._round(pl_ratio),
        "avg_win": qm._round(avg_win),
        "avg_loss": qm._round(avg_loss),
        "avg_holding_days": qm._round(avg_holding, 3),
        "cost_total": qm._round(sum(float(f.get("cost_amount") or 0.0) for f in fills)),
        "wins": len(wins),
        "losses": len(losses),
    }


def _add_trade_metrics(rep: Dict[str, Any], fills: Sequence[Dict[str, Any]],
                       bars: pd.DataFrame, initial_cash: float) -> None:
    trades = _trade_metrics(fills)
    gross = sum(float(f.get("qty") or 0.0) * float(f.get("ref_price") or 0.0) for f in fills)
    years = max(len(bars) / 252.0, 1e-9)
    rep["metrics"].update(trades)
    rep["metrics"]["turnover"] = qm._round(gross / initial_cash)
    rep["metrics"]["turnover_annual"] = qm._round((gross / initial_cash) / years)
    rep["metrics"]["cost_pct_initial"] = qm._round(trades["cost_total"] / initial_cash)


def _signal_coverage(bars: pd.DataFrame, sig: pd.DataFrame) -> float:
    dates = set(pd.to_datetime(sig["date"]).dt.normalize().tolist())
    n = sum(1 for dt in pd.to_datetime(bars["date"]) if pd.Timestamp(dt) in dates)
    return float(n) / max(len(bars), 1)


def _attach_signal_meta(rep: Dict[str, Any], path: Path, meta: Dict[str, Any],
                        mode: str, bars: pd.DataFrame, sig: pd.DataFrame,
                        extra: Optional[Dict[str, Any]] = None) -> None:
    rep["signal"] = {
        "source": "signal_csv",
        "mode": mode,
        "signal_kind": meta.get("signal_kind"),
        "signal_column": meta.get("signal_column"),
        "csv_path": str(path),
        "csv_sha256": meta["sha256"],
        "rows": meta["rows"],
        "symbols": meta["symbols"],
        "first_date": meta["first_date"],
        "last_date": meta["last_date"],
        "coverage": qm._round(_signal_coverage(bars, sig)),
        "b_verdict": meta.get("b_verdict"),
        "b_rank_ic": meta.get("b_rank_ic"),
        "warning": "外部信号的排序或阈值只是研究输入，不是买卖指令；本运行仅验证链路，不构成策略或实盘建议。",
    }
    if extra:
        rep["signal"].update(extra)


# ---------------------------------------------------------------------------
# single-symbol entry point
# ---------------------------------------------------------------------------

def run_single_signal(symbol: str, start: str, end: str, as_of: str, csv_path: str,
                      threshold: float = DEFAULT_THRESHOLD, cost_bps: float = 10.0,
                      t_plus_1: bool = True, limit_filter: bool = True,
                      initial_cash: float = 1_000_000.0, position_pct: float = 1.0,
                      strategy_max_dd: float = DEFAULT_STRATEGY_MAX_DD,
                      max_total_loss_pct: float = DEFAULT_MAX_TOTAL_LOSS) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one symbol using the existing engine.  Returns (result, snapshot)."""
    snap = data.snapshot(symbol, start, end, as_of=as_of)
    if not snap["audit"].get("pit_ok"):
        raise RuntimeError("PIT audit failed for %s; refusing to backtest" % symbol)
    ref = snap["data_ref"]
    _, adjust, ref_start, ref_end, sha = qm._parse_ref(ref)
    bars = data.load_bars(symbol, ref_start, ref_end, as_of=ref_end)
    got = qm._frame_sha(bars)
    if got != sha:
        raise RuntimeError("data_ref checksum mismatch for %s: ref=%s cache=%s" % (symbol, sha, got))
    gate = preflight.check_bars(bars, as_of=as_of)
    if not gate["ok"]:
        raise preflight.DataGateError(
            "外部信号数据体检不通过：%s" % "；".join(gate["blocking"])
        )
    path = Path(csv_path)
    all_sig = load_signal_csv(path)
    meta = signal_file_meta(path)
    sig = all_sig[all_sig["symbol"] == str(symbol)].copy()
    if len(sig) == 0:
        raise ValueError("signal CSV has no rows for symbol %s" % symbol)
    actions = _signal_actions_single(bars, sig, float(threshold))
    kind = _signal_kind(sig)
    mode = "discrete" if kind == "discrete" else "threshold"
    spec = {
        "type": "external",
        "source": "signal_csv",
        "mode": mode,
        "signals": actions.tolist(),
    }
    if kind != "discrete":
        spec["threshold"] = float(threshold)
    engine = RiskAwareBacktestEngine(
        bars, cost_bps=cost_bps, t_plus_1=t_plus_1, limit_filter=limit_filter,
        initial_cash=initial_cash, position_pct=position_pct, symbol=symbol,
        strategy_max_dd=strategy_max_dd, max_total_loss_pct=max_total_loss_pct,
    )
    result = engine.run(spec)
    # Do not persist the full per-bar signal vector in the run manifest.
    result["strategy"] = {
        "type": "external",
        "source": "signal_csv",
        "mode": mode,
        "signal_kind": kind,
        "signals_count": int(len(actions)),
    }
    if kind != "discrete":
        result["strategy"]["threshold"] = float(threshold)
    result["symbol"] = symbol
    result["adjust"] = adjust
    result["data_ref"] = ref
    result["data_audit"] = {
        "rows": int(len(bars)),
        "first_bar": bars["date"].min().strftime("%Y-%m-%d"),
        "last_bar": bars["date"].max().strftime("%Y-%m-%d"),
        "frame_sha1_10": got,
        "cache_revision_match": True,
    }
    extra = {"signal_kind": kind, "signal_column": meta.get("signal_column")}
    if kind != "discrete":
        extra["threshold"] = float(threshold)
    _attach_signal_meta(result, path, meta, mode, bars, sig, extra)
    result["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    result["data_gate"] = gate
    return result, snap


# ---------------------------------------------------------------------------
# top-N portfolio engine
# ---------------------------------------------------------------------------

class PortfolioSignalEngine:
    """Equal-weight top-N portfolio, daily bars, shared cash, T+1, risk gates."""

    def __init__(self, bars_by_symbol: Dict[str, pd.DataFrame],
                 targets: Dict[pd.Timestamp, set], cost_bps: float = 10.0,
                 t_plus_1: bool = True, limit_filter: bool = True,
                 initial_cash: float = 1_000_000.0, position_pct: float = 1.0,
                 strategy_max_dd: float = DEFAULT_STRATEGY_MAX_DD,
                 max_total_loss_pct: float = DEFAULT_MAX_TOTAL_LOSS,
                 stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
                 limit_pct: float = qm.DEFAULT_LIMIT_PCT, lot: int = qm.DEFAULT_LOT,
                 volume_policy: str = "opening_proxy") -> None:
        self.bars = {s: b.reset_index(drop=True) for s, b in bars_by_symbol.items()}
        self.symbols = sorted(self.bars)
        self.targets = {pd.Timestamp(k).normalize(): set(v) for k, v in targets.items()}
        self.cost_bps = float(cost_bps)
        self.t_plus_1 = bool(t_plus_1)
        self.limit_filter = bool(limit_filter)
        self.initial_cash = float(initial_cash)
        self.position_pct = float(position_pct)
        self.strategy_max_dd = float(strategy_max_dd)
        self.max_total_loss_pct = float(max_total_loss_pct)
        self.stop_atr_mult = float(stop_atr_mult)
        self.limit_pct = float(limit_pct)
        self.lot = int(lot)
        if self.limit_filter and not 0.0 < self.limit_pct < 1.0:
            raise ValueError("limit_pct must be in (0, 1) when limit_filter is enabled")
        self.cash = float(initial_cash)
        self.lots: Dict[str, List[Dict[str, Any]]] = {s: [] for s in self.symbols}
        self.fills: List[Dict[str, Any]] = []
        self.rejected: List[Dict[str, Any]] = []
        self.equity: List[float] = []
        self.held: List[bool] = []
        self.risk_events: List[Dict[str, Any]] = []
        self.last_close: Dict[str, float] = {}
        self.max_target_size = max((len(v) for v in self.targets.values()), default=0)
        self.atr = {s: _atr_series(b) for s, b in self.bars.items()}
        self.volume_policy = volume_policy
        self._volume_evidence = {s: qm.OpeningVolumeEvidence(b, volume_policy) for s, b in self.bars.items()}
        sessions = {s: qm.daily_session_index(b) for s, b in self.bars.items()}
        self.by_date: Dict[str, Dict[pd.Timestamp, int]] = {
            s: {d: i for i, d in enumerate(days)} for s, days in sessions.items()
        }
        self.calendar = sorted({d for days in sessions.values() for d in days})

    def _bar(self, symbol: str, dt: pd.Timestamp) -> Optional[int]:
        return self.by_date[symbol].get(pd.Timestamp(dt))

    def _shares(self, symbol: str) -> int:
        return int(sum(x["qty"] for x in self.lots[symbol]))

    def _available(self, symbol: str, i: int) -> int:
        if not self.t_plus_1:
            return self._shares(symbol)
        return int(sum(x["qty"] for x in self.lots[symbol] if x["bar_index"] < i))

    def _limit_gate(self, symbol: str, i: int, side: str) -> Optional[str]:
        if not self.limit_filter or i <= 0:
            return None
        bb = self.bars[symbol]
        gate = qm.opening_limit_gate(float(bb["open"].iloc[i]),
                                    float(bb["close"].iloc[i - 1]), self.limit_pct)
        if (side == "buy" and gate == "limit_up_locked"
                or side == "sell" and gate == "limit_down_locked"):
            return gate
        return None

    def _reject(self, dt: pd.Timestamp, symbol: str, side: str, reason: str) -> None:
        if len(self.rejected) < 500:
            self.rejected.append({"date": dt.strftime("%Y-%m-%d"), "symbol": symbol,
                                  "side": side, "reason": qm.LEGACY_LIMIT_REASON.get(reason, reason),
                                  "reason_code": reason})

    def _atr_for(self, symbol: str, signal_date: pd.Timestamp) -> Optional[float]:
        idx = self.by_date[symbol].get(pd.Timestamp(signal_date))
        if idx is None:
            return None
        val = float(self.atr[symbol][idx]) if idx < len(self.atr[symbol]) else float("nan")
        return val if math.isfinite(val) and val > 0 else None

    def _equity(self) -> float:
        return self.cash + sum(self._shares(s) * float(self.last_close.get(s, 0.0))
                               for s in self.symbols)

    def _risk(self, symbol: str, dt: pd.Timestamp, price: float, qty: int,
              signal_date: pd.Timestamp, target_size: int) -> Dict[str, Any]:
        equity = self._equity()
        invested = min(self.position_pct, 0.20 * max(int(target_size), 1))
        return risk.evaluate_risk(
            {"symbol": symbol, "side": "buy", "qty": int(qty), "price": float(price),
             "atr14": self._atr_for(symbol, signal_date),
             "stop_atr_mult": self.stop_atr_mult, "lot": self.lot},
            {"equity": float(equity), "strategy_max_dd": self.strategy_max_dd,
             "invested_pct": float(invested)},
            {"max_position_pct": 0.20, "max_trade_loss_pct": 0.01,
             "max_total_loss_pct": self.max_total_loss_pct, "lot": self.lot},
        )

    def _buy(self, symbol: str, dt: pd.Timestamp, i: int, target_size: int,
             signal_date: pd.Timestamp) -> None:
        bb = self.bars[symbol]
        if self._limit_gate(symbol, i, "buy"):
            self._reject(dt, symbol, "buy", "opening_limit_up")
            return
        opening = float(bb["open"].iloc[i])
        if not math.isfinite(opening) or opening <= 0:
            self._reject(dt, symbol, "buy", "invalid_price")
            return
        fill = opening * (1.0 + self.cost_bps / 1e4)
        weight = min(self.position_pct / max(target_size, 1), 0.20)
        budget = min(self.cash, self._equity() * weight)
        qty = int(math.floor(budget / (fill * self.lot))) * self.lot
        if qty < self.lot:
            self._reject(dt, symbol, "buy", "below_lot_size")
            return
        first = self._risk(symbol, dt, fill, qty, signal_date, target_size)
        if first["verdict"] != "PASS":
            allowed = int(first.get("max_allowed_qty") or 0)
            if allowed >= self.lot:
                second = self._risk(symbol, dt, fill, allowed, signal_date, target_size)
                if second["verdict"] == "PASS":
                    qty = allowed
                    first = second
            if first["verdict"] != "PASS":
                self._reject(dt, symbol, "buy", "risk_gate_block")
                self._record_risk(dt, symbol, qty, first)
                return
        if fill * qty > self.cash + 1e-6:
            self._reject(dt, symbol, "buy", "insufficient_cash")
            return
        volume_reason = self._volume_evidence[symbol].accept(i, qty)
        if volume_reason:
            self._reject(dt, symbol, "buy", volume_reason)
            return
        self.cash -= qty * fill
        self.lots[symbol].append({"qty": qty, "bar_index": i, "price": fill, "date": dt})
        self.fills.append({"date": dt.strftime("%Y-%m-%d"), "symbol": symbol, "side": "buy",
                           "qty": qty, "ref_price": qm._round(opening), "execution_price": opening,
                           "fill_price": qm._round(fill), "cost_bps": self.cost_bps,
                           "cost_amount": qm._round(qty * opening * self.cost_bps / 1e4),
                           "cash_after": qm._round(self.cash), "realized_pnl": None})
        self._record_risk(dt, symbol, qty, first)

    def _sell(self, symbol: str, dt: pd.Timestamp, i: int) -> None:
        bb = self.bars[symbol]
        if self._limit_gate(symbol, i, "sell"):
            self._reject(dt, symbol, "sell", "opening_limit_down")
            return
        avail = self._available(symbol, i)
        if avail < self.lot:
            self._reject(dt, symbol, "sell", "t_plus_1_no_available_shares" if self._shares(symbol) else "no_position")
            return
        opening = float(bb["open"].iloc[i])
        if not math.isfinite(opening) or opening <= 0:
            self._reject(dt, symbol, "sell", "invalid_price")
            return
        volume_reason = self._volume_evidence[symbol].accept(i, avail)
        if volume_reason:
            self._reject(dt, symbol, "sell", volume_reason)
            return
        fill = opening * (1.0 - self.cost_bps / 1e4)
        remaining = avail
        cost_basis = 0.0
        hold_qty = 0.0
        hold_days = 0.0
        entry_date = None
        keep: List[Dict[str, Any]] = []
        for lot in self.lots[symbol]:
            if remaining <= 0:
                keep.append(lot)
                continue
            if self.t_plus_1 and lot["bar_index"] >= i:
                keep.append(lot)
                continue
            take = min(int(lot["qty"]), remaining)
            lot["qty"] -= take
            remaining -= take
            cost_basis += take * float(lot["price"])
            hold_qty += take
            hold_days += take * (i - int(lot["bar_index"]))
            if entry_date is None:
                entry_date = lot["date"].strftime("%Y-%m-%d")
            if lot["qty"] > 0:
                keep.append(lot)
        self.lots[symbol] = keep
        self.cash += avail * fill
        self.fills.append({"date": dt.strftime("%Y-%m-%d"), "symbol": symbol, "side": "sell",
                           "qty": avail, "ref_price": qm._round(opening), "execution_price": opening,
                           "fill_price": qm._round(fill), "cost_bps": self.cost_bps,
                           "cost_amount": qm._round(avail * opening * self.cost_bps / 1e4),
                           "cash_after": qm._round(self.cash),
                           "realized_pnl": qm._round(avail * fill - cost_basis),
                           "holding_days": round(hold_days / hold_qty, 3) if hold_qty else None,
                           "entry_date": entry_date})

    def _record_risk(self, dt: pd.Timestamp, symbol: str, qty: int, result: Dict[str, Any]) -> None:
        if len(self.risk_events) >= 500:
            return
        self.risk_events.append({"date": dt.strftime("%Y-%m-%d"), "symbol": symbol,
                                 "qty": int(qty), "verdict": result.get("verdict"),
                                 "binding": result.get("binding"), "checks": result.get("checks")})

    def _rebalance(self, dt: pd.Timestamp, target: set, signal_date: pd.Timestamp) -> None:
        target = set(target)
        self.max_target_size = max(self.max_target_size, len(target))
        for symbol in self.symbols:
            i = self._bar(symbol, dt)
            if i is None:
                continue
            if symbol in target:
                if self._shares(symbol) == 0:
                    self._buy(symbol, dt, i, len(target), signal_date)
            elif self._shares(symbol) > 0:
                self._sell(symbol, dt, i)

    def _mark(self, dt: pd.Timestamp) -> None:
        for symbol in self.symbols:
            i = self._bar(symbol, dt)
            if i is not None:
                self.last_close[symbol] = float(self.bars[symbol]["close"].iloc[i])
        self.equity.append(self._equity())
        self.held.append(any(self._shares(s) > 0 for s in self.symbols))

    def run(self) -> Dict[str, Any]:
        pending: Optional[set] = None
        signal_date: Optional[pd.Timestamp] = None
        for dt in self.calendar:
            if pending is not None and signal_date is not None:
                self._rebalance(dt, pending, signal_date)
            if dt in self.targets:
                pending = set(self.targets[dt])
                signal_date = dt
            self._mark(dt)
        return self.report()

    def report(self) -> Dict[str, Any]:
        eq = np.asarray(self.equity, dtype=float)
        n = len(eq) - 1
        total = float(eq[-1] / eq[0] - 1.0) if eq[0] > 0 else float("nan")
        annual = (float((1.0 + total) ** (252.0 / n) - 1.0)
                  if n > 0 and (1.0 + total) > 0 else None)
        rets = np.diff(eq) / eq[:-1]
        sharpe = None
        if len(rets) > 2 and float(np.std(rets, ddof=1)) > 0:
            sharpe = float(np.mean(rets) / np.std(rets, ddof=1) * math.sqrt(252.0))
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max((peak - eq) / peak)) if float(np.max(peak)) > 0 else None
        sells = [f for f in self.fills if f["side"] == "sell"]
        wins = [f for f in sells if (f.get("realized_pnl") or 0) > 0]
        exposure = sum(1 for h in self.held if h) / max(len(self.held), 1)
        blocks: Dict[str, int] = {}
        for r in self.rejected:
            blocks[r["reason"]] = blocks.get(r["reason"], 0) + 1
        rep: Dict[str, Any] = {
            "ok": True,
            "strategy": {"type": "external", "source": "signal_csv", "mode": "top_n"},
            "symbol": "PORTFOLIO",
            "period": {"first": self.calendar[0].strftime("%Y-%m-%d"),
                       "last": self.calendar[-1].strftime("%Y-%m-%d"),
                       "bars": int(len(self.calendar))},
            "constraints": {"execution": "close targets first eligible next open; carried targets may retry",
                            "fill_price_semantics": "execution_price_before_costs_and_all_in_fill_price",
                            "volume_policy": self.volume_policy,
                            "t_plus_1": self.t_plus_1, "limit_filter": self.limit_filter,
                            "limit_pct": self.limit_pct, "cost_bps_per_side": self.cost_bps,
                            "lot": self.lot, "initial_cash": self.initial_cash,
                            "position_pct": self.position_pct,
                            "portfolio": "equal-weight top-N, no rebalance within a held name"},
            "metrics": {"total_return": qm._round(total), "annual_return": qm._round(annual),
                        "sharpe": qm._round(sharpe), "max_drawdown": qm._round(max_dd),
                        "trades": int(len(self.fills)), "round_trips": int(len(sells)),
                        "win_rate": qm._round(len(wins) / len(sells)) if sells else None,
                        "exposure": qm._round(exposure), "final_equity": qm._round(eq[-1]),
                        "final_cash": qm._round(self.cash)},
            "rejected_orders": self.rejected[:50], "rejected_summary": blocks,
            "volume_diagnostics": [dict(row, symbol=s) for s, evidence in self._volume_evidence.items()
                                   for row in evidence.diagnostics(list(self.by_date[s]))],
            "fills": self.fills[:500],
            "fills_total": int(len(self.fills)),
            "equity_curve": [{"date": dt.strftime("%Y-%m-%d"), "equity": qm._round(v)}
                             for dt, v in zip(self.calendar, self.equity)],
            "risk_preflight": {"strategy_max_dd": self.strategy_max_dd,
                               "invested_pct": qm._round(min(self.position_pct, 0.20 * max(self.max_target_size, 1))),
                               "max_total_loss_pct": self.max_total_loss_pct,
                               "events": self.risk_events,
                               "blocked": sum(1 for x in self.risk_events if x.get("verdict") != "PASS"),
                               "passed": sum(1 for x in self.risk_events if x.get("verdict") == "PASS")},
            "positions_end": {s: int(self._shares(s)) for s in self.symbols if self._shares(s)},
        }
        rep["execution_assumptions"] = qm._execution_assumptions(rep["constraints"])
        rep["execution_assumptions"]["engine"] = "PortfolioSignalEngine"
        rep["execution_assumptions"]["fill_rule"] = rep["constraints"]["execution"]
        _add_trade_metrics(rep, self.fills, pd.DataFrame({"date": self.calendar}), self.initial_cash)
        idx = pd.DatetimeIndex(self.calendar)
        s = pd.Series(self.equity, index=idx)
        monthly = s.resample("ME").last()
        rep["equity_curve_monthly"] = [{"month": ts.strftime("%Y-%m"), "equity": qm._round(v)}
                                       for ts, v in monthly.items()]
        return rep


def run_portfolio_signal(symbols: Iterable[str], start: str, end: str, as_of: str,
                         csv_path: str, mode: str = "top_n", top_n: int = DEFAULT_TOP_N,
                         threshold: float = DEFAULT_THRESHOLD, cost_bps: float = 10.0,
                         t_plus_1: bool = True, limit_filter: bool = True,
                         initial_cash: float = 1_000_000.0, position_pct: float = 1.0,
                         strategy_max_dd: float = DEFAULT_STRATEGY_MAX_DD,
                         max_total_loss_pct: float = DEFAULT_MAX_TOTAL_LOSS
                         ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run equal-weight top-N over the requested symbols.  Returns (result, snapshot)."""
    path = Path(csv_path)
    all_sig = load_signal_csv(path)
    meta = signal_file_meta(path)
    wanted = [str(s).strip() for s in symbols if str(s).strip()]
    if not wanted:
        raise ValueError("portfolio mode needs at least one symbol")
    missing = [s for s in wanted if s not in set(all_sig["symbol"])]
    if missing:
        raise ValueError("signal CSV has no rows for: %s" % ", ".join(missing))
    bars_by_symbol: Dict[str, pd.DataFrame] = {}
    refs: List[str] = []
    shas: List[str] = []
    gates: Dict[str, Dict[str, Any]] = {}
    for symbol in wanted:
        snap = data.snapshot(symbol, start, end, as_of=as_of)
        if not snap["audit"].get("pit_ok"):
            raise RuntimeError("PIT audit failed for %s; refusing to backtest" % symbol)
        _, adjust, ref_start, ref_end, sha = qm._parse_ref(snap["data_ref"])
        bars = data.load_bars(symbol, ref_start, ref_end, as_of=ref_end)
        got = qm._frame_sha(bars)
        if got != sha:
            raise RuntimeError("data_ref checksum mismatch for %s: ref=%s cache=%s" % (symbol, sha, got))
        gate = preflight.check_bars(bars, as_of=as_of)
        if not gate["ok"]:
            raise preflight.DataGateError(
                "%s 数据体检不通过：%s" % (symbol, "；".join(gate["blocking"]))
            )
        gates[symbol] = gate
        bars_by_symbol[symbol] = bars
        refs.append(snap["data_ref"])
        shas.append(got)
    targets = _signal_targets(all_sig[all_sig["symbol"].isin(wanted)], mode, threshold, top_n)
    engine = PortfolioSignalEngine(
        bars_by_symbol, targets, cost_bps=cost_bps, t_plus_1=t_plus_1,
        limit_filter=limit_filter, initial_cash=initial_cash, position_pct=position_pct,
        strategy_max_dd=strategy_max_dd, max_total_loss_pct=max_total_loss_pct,
    )
    result = engine.run()
    result["data_gate"] = {
        "symbols": gates,
        "warnings": ["%s：%s" % (sym, msg) for sym, item in gates.items()
                     for msg in (item.get("warnings") or [])],
    }
    dates = [d for b in bars_by_symbol.values() for d in pd.to_datetime(b["date"])]
    result["data_ref"] = ";".join(refs)
    result["adjust"] = "none"
    result["data_audit"] = {"rows": int(sum(len(b) for b in bars_by_symbol.values())),
                            "first_bar": min(d.strftime("%Y-%m-%d") for d in dates),
                            "last_bar": max(d.strftime("%Y-%m-%d") for d in dates),
                            "frame_sha1_10": "+".join(shas),
                            "cache_revision_match": True,
                            "symbols": sorted(wanted)}
    combined = all_sig[all_sig["symbol"].isin(wanted)]
    _attach_signal_meta(result, path, meta, mode, pd.DataFrame({"date": dates}), combined,
                        {"top_n": int(top_n), "threshold": float(threshold),
                         "signal_kind": meta.get("signal_kind"),
                         "signal_column": meta.get("signal_column")})
    result["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    snapshot = {"symbol": "PORTFOLIO", "name": "预测信号组合",
                "data_ref": result["data_ref"], "source": "local PIT cache; " + ",".join(wanted),
                "audit": result["data_audit"]}
    return result, snapshot
