# -*- coding: utf-8 -*-
"""Baseline experiment only -- NOT a production feature or default entry point.

Daily PIT prediction baseline: 20 price/volume factors + LightGBM.  The
2026-10-26 run was archived as NO_PREDICTIVE_POWER for this sample/factor set
(OOS accuracy 0.479151 vs base 0.517922; RankIC -0.027523; 5 groups not
monotonic).  Do not tune this direction further without a new hypothesis.

Signals are generated on close t and are not live trading instructions. The
default label is the direction of the next 5 trading-day close-to-close return.
Cross-validation is forward-only and purged by the label horizon, so no
validation label can overlap a training feature window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import data  # noqa: E402

RUN_DIR = ROOT / "reports" / "workbench_runs"
DEFAULT_SYMBOLS = ("600519", "600036")
DEFAULT_START = "2023-01-01"
# End/as_of are resolved from the local PIT cache at runtime; never pin a date.
DEFAULT_END: Optional[str] = None
DEFAULT_AS_OF: Optional[str] = None
LABEL_HORIZON = 5
PURGE_DAYS = 5
N_SPLITS = 5
MIN_TRAIN_ROWS = 100
SEED = 42

FEATURES: List[str] = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_5d",
    "vol_20d",
    "downside_vol_20d",
    "volume_ratio_5_20",
    "log_volume_change_1d",
    "volume_z_20",
    "ma_dev_5",
    "ma_dev_20",
    "ma_dev_60",
    "rsi_14",
    "bb_pos_20",
    "bb_width_20",
    "atr_14_pct",
    "range_pct_1d",
    "close_location_1d",
    "gap_open_1d",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rsi_wilder(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def make_features(bars: pd.DataFrame) -> pd.DataFrame:
    """PIT features only: every rolling/ewm term ends at the current bar."""
    df = bars.copy().sort_values("date").drop_duplicates("date").reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)

    ret = close.pct_change()
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    df["ret_1d"] = ret
    df["ret_5d"] = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)
    df["ret_60d"] = close.pct_change(60)
    df["vol_5d"] = ret.rolling(5).std(ddof=0)
    df["vol_20d"] = ret.rolling(20).std(ddof=0)
    df["downside_vol_20d"] = ret.where(ret < 0.0, 0.0).rolling(20).std(ddof=0)
    mean_vol_5 = volume.rolling(5).mean()
    mean_vol_20 = volume.rolling(20).mean()
    df["volume_ratio_5_20"] = mean_vol_5 / mean_vol_20.replace(0.0, np.nan)
    df["log_volume_change_1d"] = np.log1p(volume.clip(lower=0.0)).diff()
    vol_mean_20 = volume.rolling(20).mean()
    vol_std_20 = volume.rolling(20).std(ddof=0)
    df["volume_z_20"] = (volume - vol_mean_20) / vol_std_20.replace(0.0, np.nan)
    df["ma_dev_5"] = close / close.rolling(5).mean() - 1.0
    df["ma_dev_20"] = close / close.rolling(20).mean() - 1.0
    df["ma_dev_60"] = close / close.rolling(60).mean() - 1.0
    df["rsi_14"] = _rsi_wilder(close, 14)
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    upper = mid + 2.0 * std
    lower = mid - 2.0 * std
    width = (upper - lower).replace(0.0, np.nan)
    df["bb_pos_20"] = (close - lower) / width
    df["bb_width_20"] = (upper - lower) / mid.replace(0.0, np.nan)
    df["atr_14_pct"] = tr.rolling(14).mean() / close.replace(0.0, np.nan)
    df["range_pct_1d"] = (high - low) / close.replace(0.0, np.nan)
    hl = (high - low).replace(0.0, np.nan)
    df["close_location_1d"] = (close - low) / hl - 0.5
    df["gap_open_1d"] = open_ / prev_close.replace(0.0, np.nan) - 1.0

    # Label: direction of close(t+5) vs close(t); no future value enters features.
    df["fwd_ret_5d"] = close.shift(-LABEL_HORIZON) / close - 1.0
    df["label_up"] = (df["fwd_ret_5d"] > 0.0).astype("float")
    df.loc[df["fwd_ret_5d"].isna(), "label_up"] = np.nan
    # Maturity date of this row's label: the trading day of this symbol's own
    # fifth forward bar. shift(-5) on the symbol's own calendar, so a suspended
    # or delisted symbol cannot silently mature its label later than the date
    # offset in the fold loop assumes.
    df["label_end"] = df["date"].shift(-LABEL_HORIZON)
    return df


def build_panel(symbols: List[str], start: str, end: str, as_of: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    frames: List[pd.DataFrame] = []
    audit: Dict[str, Any] = {}
    for symbol in symbols:
        bars = data.load_bars(symbol, start, end, as_of=as_of)
        if len(bars) == 0:
            raise RuntimeError("empty PIT bars for %s" % symbol)
        if not bars["date"].is_monotonic_increasing:
            bars = bars.sort_values("date").reset_index(drop=True)
        first = pd.Timestamp(bars["date"].min()).strftime("%Y-%m-%d")
        last = pd.Timestamp(bars["date"].max()).strftime("%Y-%m-%d")
        snap = data.snapshot(symbol, first, end, as_of=as_of)
        a = snap.get("audit", {})
        if not a.get("pit_ok") or int(a.get("lookahead_rows", 0)) != 0:
            raise RuntimeError("PIT audit failed for %s: %r" % (symbol, a))
        check = data.verify_ref(snap["data_ref"])
        if not check.get("ok"):
            raise RuntimeError("data_ref verification failed for %s: %r" % (symbol, check))
        feat = make_features(bars)
        feat["symbol"] = symbol
        frames.append(feat)
        audit[symbol] = {
            "data_ref": snap["data_ref"],
            "data_sha": a.get("frame_sha1_10"),
            "rows": int(len(bars)),
            "first_bar": first,
            "last_bar": last,
            "pit_ok": bool(a.get("pit_ok")),
            "lookahead_rows": int(a.get("lookahead_rows", 0)),
            "window_coverage": a.get("window_coverage"),
            "source": snap.get("source"),
            "cache_last": a.get("cache_last"),
            "requested_start": start,
        }
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel = panel.dropna(subset=FEATURES + ["fwd_ret_5d", "label_up", "label_end"]).copy()
    panel["label_up"] = panel["label_up"].astype(int)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    if panel.empty:
        raise RuntimeError("no rows left after feature/label warm-up")
    return panel, audit


def _spearman(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    try:
        out = a.corr(b, method="spearman")
    except Exception:
        return float("nan")
    return float(out) if pd.notna(out) else float("nan")


def _rank_ic_daily(frame: pd.DataFrame) -> Tuple[float, int]:
    vals: List[float] = []
    for _, g in frame.groupby("date"):
        if len(g) < 2:
            continue
        val = _spearman(g["prob_up"], g["fwd_ret_5d"])
        if math.isfinite(val):
            vals.append(val)
    return (float(np.mean(vals)) if vals else float("nan"), len(vals))


def _rank_ic_symbol(frame: pd.DataFrame) -> float:
    vals: List[float] = []
    for _, g in frame.groupby("symbol"):
        val = _spearman(g["prob_up"], g["fwd_ret_5d"])
        if math.isfinite(val):
            vals.append(val)
    return float(np.mean(vals)) if vals else float("nan")


def _group_returns(oos: pd.DataFrame) -> List[Dict[str, Any]]:
    if len(oos) < 5:
        return []
    ranked = oos.copy()
    ranked["_order"] = ranked["prob_up"].rank(method="first")
    ranked["group"] = pd.qcut(ranked["_order"], 5, labels=False)
    out: List[Dict[str, Any]] = []
    for g in range(5):
        sub = ranked[ranked["group"] == g]
        if sub.empty:
            continue
        out.append(
            {
                "group": g + 1,
                "label": "Q%d" % (g + 1),
                "n": int(len(sub)),
                "prob_min": float(sub["prob_up"].min()),
                "prob_max": float(sub["prob_up"].max()),
                "mean_fwd_ret_5d": float(sub["fwd_ret_5d"].mean()),
                "median_fwd_ret_5d": float(sub["fwd_ret_5d"].median()),
                "win_rate": float((sub["fwd_ret_5d"] > 0.0).mean()),
            }
        )
    return out


def _monotonic(groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    means = [float(g["mean_fwd_ret_5d"]) for g in groups]
    if len(means) < 2:
        return {"monotonic_up": None, "spearman_group_mean": None, "top_minus_bottom": None}
    diffs = np.diff(means)
    monotonic = bool(np.all(diffs > 0))
    order = np.arange(1, len(means) + 1)
    rho = _spearman(pd.Series(order), pd.Series(means))
    return {
        "monotonic_up": monotonic,
        "spearman_group_mean": rho,
        "top_minus_bottom": float(means[-1] - means[0]),
        "group_means": means,
    }


def _fit_fold(X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray) -> Any:
    import lightgbm as lgb

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 15,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 30,
        "lambda_l2": 1.0,
        "seed": SEED,
        "bagging_seed": SEED + 1,
        "feature_fraction_seed": SEED + 2,
        "num_threads": 2,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    train_set = lgb.Dataset(X_train, label=y_train, feature_name=FEATURES, free_raw_data=False)
    booster = lgb.train(params, train_set, num_boost_round=200)
    prob = booster.predict(X_valid, num_iteration=booster.current_iteration())
    return booster, np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)


def _latest_trade_day() -> str:
    """Resolve the newest local PIT trading day; fall back to today if empty."""
    try:
        latest = data.get_latest_trade_date()
        if latest is not None:
            return latest.isoformat() if hasattr(latest, "isoformat") else str(latest)
    except Exception:  # noqa: BLE001 - a missing cache must not crash the CLI
        pass
    return date.today().isoformat()


def run(
    symbols: Optional[List[str]] = None,
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    symbols = list(symbols or DEFAULT_SYMBOLS)
    resolved_end = str(end or _latest_trade_day())
    resolved_as_of = str(as_of or resolved_end)
    panel, audit = build_panel(symbols, start, resolved_end, resolved_as_of)
    dates = np.array(sorted(panel["date"].unique()))
    n_dates = len(dates)
    if n_dates < (N_SPLITS + 1) * 20:
        raise RuntimeError("not enough trading dates for %d folds: %d" % (N_SPLITS, n_dates))
    block = n_dates // (N_SPLITS + 1)
    if block < 20:
        raise RuntimeError("not enough dates per fold: block=%d" % block)
    edges = [block * i for i in range(N_SPLITS + 1)] + [n_dates]

    oos_parts: List[pd.DataFrame] = []
    fold_records: List[Dict[str, Any]] = []
    train_acc_weighted: List[Tuple[float, int]] = []
    importance_sum = np.zeros(len(FEATURES), dtype=float)
    importance_folds = 0

    for k in range(N_SPLITS):
        test_start = int(edges[k + 1])
        test_end = int(edges[k + 2]) if k < N_SPLITS - 1 else n_dates
        test_dates = dates[test_start:test_end]
        train_cutoff = max(0, test_start - PURGE_DAYS)
        train_dates = dates[:train_cutoff]
        if len(train_dates) < 30:
            raise RuntimeError("fold %d has too few training dates: %d" % (k + 1, len(train_dates)))
        train = panel[panel["date"].isin(train_dates)].copy()
        valid = panel[panel["date"].isin(test_dates)].copy()
        # Purge by real label maturity. The date offset above assumes every
        # symbol trades on every union date; when one is suspended, its label
        # matures on its own fifth forward bar, which may fall inside the test
        # block. Such rows must leave the training set (RI-20).
        test_start_date = pd.Timestamp(dates[test_start])
        late = train["label_end"] >= test_start_date
        purged_label_overlap = int(late.sum())
        if purged_label_overlap:
            train = train[~late].copy()
        if len(train) < MIN_TRAIN_ROWS or len(valid) == 0:
            raise RuntimeError("fold %d has too few rows: train=%d valid=%d" % (k + 1, len(train), len(valid)))
        X_train = train[FEATURES].to_numpy(dtype=float)
        y_train = train["label_up"].to_numpy(dtype=int)
        X_valid = valid[FEATURES].to_numpy(dtype=float)
        y_valid = valid["label_up"].to_numpy(dtype=int)
        booster, prob_valid = _fit_fold(X_train, y_train, X_valid)
        prob_train = booster.predict(X_train, num_iteration=booster.current_iteration())
        prob_train = np.clip(np.asarray(prob_train, dtype=float), 1e-6, 1.0 - 1e-6)
        train_acc = float((np.round(prob_train) == y_train).mean())
        valid_acc = float((np.round(prob_valid) == y_valid).mean())
        train_acc_weighted.append((train_acc, len(train)))
        imp = booster.feature_importance(importance_type="gain")
        importance_sum += np.asarray(imp, dtype=float)
        importance_folds += 1
        out = valid[["date", "symbol", "fwd_ret_5d", "label_up"]].copy()
        out["prob_up"] = prob_valid
        out["fold"] = k + 1
        oos_parts.append(out)
        fold_ic, fold_ic_n = _rank_ic_daily(out)
        fold_records.append(
            {
                "fold": k + 1,
                "test_start": pd.Timestamp(test_dates[0]).strftime("%Y-%m-%d"),
                "test_end": pd.Timestamp(test_dates[-1]).strftime("%Y-%m-%d"),
                "train_dates": int(len(train_dates)),
                "train_dates_used": int(train["date"].nunique()),
                "purged_label_overlap_rows": purged_label_overlap,
                "train_last_label_end": (
                    pd.Timestamp(train["label_end"].max()).strftime("%Y-%m-%d")
                    if len(train) else None
                ),
                "purge_rule": "label_maturity",
                "valid_dates": int(len(test_dates)),
                "train_rows": int(len(train)),
                "valid_rows": int(len(valid)),
                "in_sample_accuracy": round(train_acc, 6),
                "out_of_sample_accuracy": round(valid_acc, 6),
                "rank_ic_daily": None if not math.isfinite(fold_ic) else round(fold_ic, 6),
                "rank_ic_days": fold_ic_n,
                "purge_days": PURGE_DAYS,
            }
        )

    oos = pd.concat(oos_parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    oos["rank"] = (
        oos.groupby("date")["prob_up"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    in_acc = sum(a * n for a, n in train_acc_weighted) / max(1, sum(n for _, n in train_acc_weighted))
    oos_acc = float((np.round(oos["prob_up"].to_numpy()) == oos["label_up"].to_numpy()).mean())
    oos_base = float(max(oos["label_up"].mean(), 1.0 - oos["label_up"].mean()))
    ic_daily, ic_days = _rank_ic_daily(oos)
    ic_symbol = _rank_ic_symbol(oos)
    ic_pooled = _spearman(oos["prob_up"], oos["fwd_ret_5d"])
    groups = _group_returns(oos)
    mono = _monotonic(groups)
    if importance_folds:
        importance_sum = importance_sum / float(importance_folds)
    total_imp = float(importance_sum.sum())
    if total_imp > 0:
        importance_norm = importance_sum / total_imp
    else:
        importance_norm = np.zeros_like(importance_sum)
    top_idx = np.argsort(importance_norm)[::-1][:10]
    top_features = [
        {
            "rank": int(i + 1),
            "feature": FEATURES[int(j)],
            "gain_share": round(float(importance_norm[int(j)]), 8),
        }
        for i, j in enumerate(top_idx)
    ]

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_hash = hashlib.sha1(
        ("%s|%s|%s|%s|%s" % (",".join(symbols), start, end, as_of, SEED)).encode("utf-8")
    ).hexdigest()[:8]
    run_id = "predict_%s_%s" % (stamp, seed_hash)
    csv_path = RUN_DIR / ("%s_signals.csv" % run_id)
    json_path = RUN_DIR / ("%s.json" % run_id)
    export = oos[["date", "symbol", "prob_up", "rank"]].copy()
    export["date"] = pd.to_datetime(export["date"]).dt.strftime("%Y-%m-%d")
    export["prob_up"] = export["prob_up"].map(lambda x: "%.8f" % float(x))
    export.to_csv(csv_path, index=False, encoding="utf-8-sig")
    csv_sha = _sha256_file(csv_path)

    primary_ic = ic_daily
    verdict = "NO_PREDICTIVE_POWER"
    if math.isfinite(primary_ic) and primary_ic >= 0.02 and mono.get("monotonic_up") is True:
        verdict = "WEAK_BASELINE_TO_INVESTIGATE"
    payload: Dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "kind": "daily_prediction_baseline",
        "research_only": True,
        "not_a_trading_instruction": True,
        "symbols": symbols,
        "requested_window": [start, end],
        "as_of": as_of,
        "label": {
            "name": "next_5_trading_day_close_to_close_direction",
            "horizon_days": LABEL_HORIZON,
            "positive_if": "close(t+5) > close(t)",
        },
        "features": FEATURES,
        "feature_count": len(FEATURES),
        "audit": audit,
        "panel": {
            "rows": int(len(panel)),
            "dates": int(panel["date"].nunique()),
            "first_date": pd.Timestamp(panel["date"].min()).strftime("%Y-%m-%d"),
            "last_date": pd.Timestamp(panel["date"].max()).strftime("%Y-%m-%d"),
            "rows_by_symbol": {s: int((panel["symbol"] == s).sum()) for s in symbols},
            "dates_by_symbol": {
                s: int(panel.loc[panel["symbol"] == s, "date"].nunique()) for s in symbols
            },
            "note": "510300 cache starts 2023-10-25; no synthetic extension was added.",
        },
        "cv": {
            "scheme": "forward-only purged time-series K-fold",
            "n_splits": N_SPLITS,
            "purge_days": PURGE_DAYS,
            "train_rule": "dates strictly before test block, with last PURGE_DAYS prior dates removed",
            "folds": fold_records,
        },
        "model": {
            "library": "lightgbm",
            "version": __import__("lightgbm").__version__,
            "api": "lgb.train (native)",
            "params": {
                "objective": "binary",
                "num_leaves": 15,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "min_data_in_leaf": 30,
                "lambda_l2": 1.0,
                "num_boost_round": 200,
                "num_threads": 2,
                "seed": SEED,
                "deterministic": True,
            },
        },
        "metrics": {
            "in_sample_accuracy": round(in_acc, 6),
            "out_of_sample_accuracy": round(oos_acc, 6),
            "out_of_sample_base_rate": round(oos_base, 6),
            "accuracy_vs_base": round(oos_acc - oos_base, 6),
            "rank_ic": None if not math.isfinite(primary_ic) else round(primary_ic, 6),
            "rank_ic_definition": "mean daily cross-sectional Spearman(prob_up, fwd_ret_5d); dates with >=2 symbols",
            "rank_ic_days": ic_days,
            "rank_ic_pooled": None if not math.isfinite(ic_pooled) else round(ic_pooled, 6),
            "rank_ic_symbol_mean": None if not math.isfinite(ic_symbol) else round(ic_symbol, 6),
            "rank_ic_symbol_definition": "per-symbol time-series Spearman(prob_up, fwd_ret_5d), then mean",
        },
        "group_returns": groups,
        "monotonicity": mono,
        "top_features": top_features,
        "verdict": verdict,
        "verdict_rule": "NO_PREDICTIVE_POWER if rank_ic < 0.02 or group means are not monotonically increasing; baseline only, no tuning.",
        "signal_csv": str(csv_path),
        "signal_sha256": csv_sha,
        "signal_rows": int(len(export)),
        "data_refs": {s: audit[s]["data_ref"] for s in symbols},
        "data_shas": {s: audit[s]["data_sha"] for s in symbols},
        "warnings": [
            "Two-symbol cross-section makes daily RankIC coarse (2 names -> +/-1 per date).",
            "Overlapping 5-day labels; observations are not independent.",
            "Research baseline, not a live signal; no tuning and no real order path.",
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["json_path"] = str(json_path)
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Daily PIT prediction baseline (research only)")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=None, help="默认取本地 PIT 缓存最新交易日")
    ap.add_argument("--as-of", default=None, help="默认与 --end 相同")
    args = ap.parse_args(argv)
    result = run(
        symbols=[s.strip() for s in args.symbols.split(",") if s.strip()],
        start=args.start,
        end=args.end,
        as_of=args.as_of,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
