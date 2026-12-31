# -*- coding: utf-8 -*-
"""One-off migration: make every stored volume figure mean "shares".

Two stores carry volume:

- data/market.duckdb daily_bars: already shares; only the declaration
  (ticker_meta.volume_unit / volume_factor) is missing.
- data/cache/*_d1_{qfq,none}.csv: mostly shares, but 4 files contain runs of
  rows whose volume is 100x too large (amount/(volume*close) ~ 0.01 instead of
  ~1).  This script rewrites only those rows, then re-signs the cache meta and
  declares volume_unit="shares".

Safety:
- Dry-run is the default: it prints how many rows/columns WOULD change.
- --apply first copies market.duckdb and the whole cache directory to
  data/backup/<stamp>/, then rewrites atomically (tmp file + os.replace).
- Nothing is deleted; the plan is printed so it can be reviewed before apply.

Usage:
    python scripts/clean_volume_units.py            # dry run
    python scripts/clean_volume_units.py --apply    # backup + migrate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "market.duckdb"
CACHE_DIR = ROOT / "data" / "cache"
BACKUP_ROOT = ROOT / "data" / "backup"

SHARE_RATIO_MIN = 0.2   # amount/(volume*close) below this => volume ~100x too large
SHARE_RATIO_MAX = 5.0   # above this => volume ~100x too small (legacy lots)
LOT_RATIO_MIN = 20.0
CACHE_GLOBS = ("*_d1_qfq.csv", "*_d1_none.csv")
UNIT_SHARES = "shares"


def _now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        out = json.loads(path.read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def ratio_series(frame: pd.DataFrame) -> "pd.Series":
    """amount / (volume * close): ~1 means shares, ~100 means lots, ~0.01 means 100x."""
    volume = pd.to_numeric(frame.get("volume"), errors="coerce")
    amount = pd.to_numeric(frame.get("amount"), errors="coerce")
    close = pd.to_numeric(frame.get("close"), errors="coerce")
    valid = (volume > 0) & (amount > 0) & (close > 0)
    out = pd.Series(float("nan"), index=frame.index, dtype="float64")
    out[valid] = amount[valid] / (volume[valid] * close[valid])
    return out


def classify_ratio_frame(frame: pd.DataFrame) -> Dict[str, Any]:
    """Count rows by the two repairable directions; never mutates the frame."""
    ratio = ratio_series(frame)
    valid = ratio.notna()
    too_large = valid & (ratio < SHARE_RATIO_MIN)
    too_small = valid & (ratio > LOT_RATIO_MIN)
    return {
        "rows": int(len(frame)),
        "classifiable_rows": int(valid.sum()),
        "volume_100x_too_large": int(too_large.sum()),
        "volume_100x_too_small": int(too_small.sum()),
        "median_ratio": round(float(ratio[valid].median()), 6) if valid.any() else None,
        "sample_dates": ([
            pd.Timestamp(x).strftime("%Y-%m-%d") for x in frame.loc[too_large, "date"].head(5)
        ] if "date" in frame.columns else []),
    }


def plan_cache_file(csv_path: Path) -> Dict[str, Any]:
    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    frame = pd.read_csv(csv_path, parse_dates=["date"])
    before = classify_ratio_frame(frame)
    meta = _read_json(meta_path)
    fixed = frame.copy(deep=True)
    ratio = ratio_series(frame)
    mask_large = ratio.notna() & (ratio < SHARE_RATIO_MIN)
    mask_small = ratio.notna() & (ratio > LOT_RATIO_MIN)
    if mask_large.any():
        fixed.loc[mask_large, "volume"] = (
            pd.to_numeric(fixed.loc[mask_large, "volume"], errors="coerce") / 100.0
        ).round(0)
    if mask_small.any():
        fixed.loc[mask_small, "volume"] = (
            pd.to_numeric(fixed.loc[mask_small, "volume"], errors="coerce") * 100.0
        ).round(0)
    after = classify_ratio_frame(fixed)
    payload = fixed.to_csv(index=False)
    new_sha1 = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    changed = bool(mask_large.any() or mask_small.any())
    try:
        current_factor = float(meta.get("volume_unit_factor", 1.0) or 1.0)
    except (TypeError, ValueError):
        current_factor = None
    decl_changed = (meta.get("volume_unit") != UNIT_SHARES or current_factor != 1.0)
    new_meta = dict(meta)
    new_meta.update({
        "rows": int(len(fixed)),
        "first": pd.Timestamp(fixed["date"].min()).strftime("%Y-%m-%d") if len(fixed) else None,
        "last": pd.Timestamp(fixed["date"].max()).strftime("%Y-%m-%d") if len(fixed) else None,
        "sha1": new_sha1,
        "sha1_10": new_sha1[:10],
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "volume_unit": UNIT_SHARES,
        "volume_unit_factor": 1.0,
    })
    return {
        "csv_path": str(csv_path),
        "meta_path": str(meta_path),
        "rows": int(len(frame)),
        "before": before,
        "after": after,
        "volume_unit_before": meta.get("volume_unit"),
        "fix_rows": int(mask_large.sum() + mask_small.sum()),
        "fix_too_large_rows": int(mask_large.sum()),
        "fix_too_small_rows": int(mask_small.sum()),
        "sha1_before": meta.get("sha1"),
        "sha1_after": new_sha1,
        "changed": bool(changed or decl_changed),
        "frame": fixed,
        "meta": new_meta,
    }


def apply_cache_plan(plan: Dict[str, Any]) -> None:
    csv_path = Path(plan["csv_path"])
    meta_path = Path(plan["meta_path"])
    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    frame = plan["frame"]
    tmp_csv.write_text(frame.to_csv(index=False), encoding="utf-8")
    os.replace(str(tmp_csv), str(csv_path))
    _write_json_atomic(meta_path, plan["meta"])


def discover_cache_files(cache_dir: Path) -> List[Path]:
    seen: List[Path] = []
    for pattern in CACHE_GLOBS:
        seen.extend(sorted(cache_dir.glob(pattern)))
    return sorted(set(seen))


def plan_database(db_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"db_path": str(db_path), "exists": db_path.exists(),
                           "rows": 0, "planned": 0, "has_volume_columns": False,
                           "current_units": []}
    if not db_path.exists():
        return out
    import duckdb
    con = duckdb.connect(str(db_path))
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "ticker_meta" not in tables:
            return out
        cols = {row[0] for row in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'ticker_meta'").fetchall()}
        out["has_volume_columns"] = {"volume_unit", "volume_factor"} <= cols
        out["rows"] = int(con.execute("SELECT count(*) FROM ticker_meta").fetchone()[0])
        if out["has_volume_columns"]:
            out["planned"] = int(con.execute(
                "SELECT count(*) FROM ticker_meta WHERE volume_unit IS DISTINCT FROM ? "
                "OR volume_factor IS DISTINCT FROM 1.0", [UNIT_SHARES]).fetchone()[0])
            out["current_units"] = [
                {"volume_unit": r[0], "volume_factor": r[1], "n": int(r[2])}
                for r in con.execute(
                    "SELECT volume_unit, volume_factor, count(*) FROM ticker_meta "
                    "GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
            ]
        else:
            out["planned"] = out["rows"]
    finally:
        con.close()
    return out


def apply_database(plan: Dict[str, Any]) -> Dict[str, Any]:
    if not plan.get("exists"):
        return {"ok": False, "reason": "database missing"}
    import duckdb
    from workbench.core import market_dump
    con = duckdb.connect(str(plan["db_path"]))
    try:
        market_dump.ensure_schema(con)
        tickers = [row[0] for row in con.execute(
            "SELECT ticker FROM ticker_meta ORDER BY ticker").fetchall()]
        updated = market_dump.set_ticker_volume_unit(
            tickers, UNIT_SHARES, 1.0, con=con)
        rows = int(con.execute("SELECT count(*) FROM ticker_meta").fetchone()[0])
        units = [
            {"volume_unit": r[0], "volume_factor": r[1], "n": int(r[2])}
            for r in con.execute(
                "SELECT volume_unit, volume_factor, count(*) FROM ticker_meta "
                "GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
        ]
    finally:
        con.close()
    return {"ok": True, "updated_tickers": int(updated), "rows": rows, "units": units}


def make_backup(db_path: Path, cache_dir: Path, backup_root: Path,
                stamp: str) -> Dict[str, Any]:
    dest = backup_root / stamp
    dest.mkdir(parents=True, exist_ok=False)
    out: Dict[str, Any] = {"dir": str(dest), "files": []}
    if db_path.exists():
        target = dest / db_path.name
        shutil.copy2(str(db_path), str(target))
        out["files"].append({"path": str(target), "bytes": int(target.stat().st_size)})
    if cache_dir.exists():
        target_dir = dest / "cache"
        shutil.copytree(str(cache_dir), str(target_dir))
        files = sorted(target_dir.glob("*"))
        out["files"].append({"path": str(target_dir), "files": len(files),
                             "bytes": int(sum(f.stat().st_size for f in files))})
    out["ok"] = True
    return out


def verify_cache(cache_dir: Path) -> Dict[str, Any]:
    files = discover_cache_files(cache_dir)
    bad = []
    total_rows = 0
    for path in files:
        frame = pd.read_csv(path, parse_dates=["date"])
        info = classify_ratio_frame(frame)
        total_rows += info["rows"]
        if info["volume_100x_too_large"] or info["volume_100x_too_small"]:
            bad.append({"file": path.name, **info})
        meta_path = path.with_name(path.stem + "_meta.json")
        meta = _read_json(meta_path)
        try:
            factor = float(meta.get("volume_unit_factor", 1.0) or 1.0)
        except (TypeError, ValueError):
            factor = None
        if meta.get("volume_unit") != UNIT_SHARES or factor != 1.0:
            bad.append({"file": path.name, "meta_declaration": meta.get("volume_unit")})
    return {"files": len(files), "rows": total_rows, "bad": bad,
            "ok": not bad}


def run(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir).resolve()
    db_path = Path(args.db).resolve()
    backup_root = Path(args.backup_root).resolve()
    stamp = args.stamp or _now_stamp()

    cache_files = [] if args.skip_cache else discover_cache_files(cache_dir)
    cache_plans = [plan_cache_file(path) for path in cache_files]
    db_plan = {} if args.skip_db else plan_database(db_path)

    change_files = [p for p in cache_plans if p["changed"]]
    fix_rows = sum(p["fix_rows"] for p in cache_plans)
    print("== volume-unit migration plan (%s) ==" % ("apply" if args.apply else "dry run"))
    print("cache dir : %s" % cache_dir)
    print("db        : %s" % db_path)
    print("cache files scanned : %d" % len(cache_plans))
    print("cache rows scanned  : %d" % sum(p["rows"] for p in cache_plans))
    print("cache files to change: %d" % len(change_files))
    print("cache rows to fix    : %d (too_large=%d, too_small=%d)" % (
        fix_rows,
        sum(p["fix_too_large_rows"] for p in cache_plans),
        sum(p["fix_too_small_rows"] for p in cache_plans)))
    for p in change_files:
        print("  - %s: rows=%d fix=%d unit_before=%r median_ratio=%r -> %r" % (
            Path(p["csv_path"]).name, p["rows"], p["fix_rows"],
            p["volume_unit_before"], p["before"]["median_ratio"],
            p["after"]["median_ratio"]))
    if db_plan:
        print("db ticker_meta rows  : %d" % db_plan.get("rows", 0))
        print("db rows to declare   : %d (has_volume_columns=%r)" % (
            db_plan.get("planned", 0), db_plan.get("has_volume_columns")))
        if db_plan.get("current_units"):
            print("db current units     : %r" % (db_plan["current_units"],))

    summary = {
        "mode": "apply" if args.apply else "dry_run",
        "stamp": stamp,
        "cache_files": len(cache_plans),
        "cache_rows": sum(p["rows"] for p in cache_plans),
        "cache_files_changed": len(change_files),
        "cache_rows_fixed": fix_rows,
        "cache_fix_too_large": sum(p["fix_too_large_rows"] for p in cache_plans),
        "cache_fix_too_small": sum(p["fix_too_small_rows"] for p in cache_plans),
        "db": db_plan,
    }

    if not args.apply:
        print("")
        print("DRY RUN ONLY: nothing written. Re-run with --apply to migrate.")
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0

    if not change_files and not (db_plan and db_plan.get("planned")):
        print("")
        print("Nothing to change; skipping backup.")
        return 0

    backup = make_backup(db_path, cache_dir, backup_root, stamp)
    print("")
    print("backup written: %s (%d entries)" % (backup["dir"], len(backup["files"])))
    summary["backup"] = backup

    if change_files:
        # Rewrite the declaration of every scanned cache file as well: even an
        # untouched file gains an explicit "shares" declaration.
        for plan in cache_plans:
            apply_cache_plan(plan)
        print("cache rewritten: %d files (%d rows fixed)" % (
            len(cache_plans), fix_rows))
    if db_plan and db_plan.get("exists"):
        db_result = apply_database(db_plan)
        summary["db_apply"] = db_result
        print("database declared: %r" % (db_result,))

    cache_verify = {} if args.skip_cache else verify_cache(cache_dir)
    summary["verify"] = {"cache": cache_verify}
    print("verify cache: files=%d rows=%d bad=%d" % (
        cache_verify.get("files", 0), cache_verify.get("rows", 0),
        len(cache_verify.get("bad", []))))
    if cache_verify.get("bad"):
        for item in cache_verify["bad"][:10]:
            print("  BAD %r" % (item,))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if cache_verify.get("ok", True) else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Declare and repair volume units (dry-run by default).")
    parser.add_argument("--apply", action="store_true",
                        help="actually back up and rewrite; without it nothing changes")
    parser.add_argument("--db", default=str(DB_PATH), help="DuckDB path")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="cache directory")
    parser.add_argument("--backup-root", default=str(BACKUP_ROOT), help="backup root")
    parser.add_argument("--stamp", default=None, help="backup stamp (default: now)")
    parser.add_argument("--skip-db", action="store_true", help="do not touch DuckDB")
    parser.add_argument("--skip-cache", action="store_true", help="do not touch cache CSVs")
    parser.add_argument("--json", action="store_true", help="also print the JSON summary")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
