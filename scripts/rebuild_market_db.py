# -*- coding: utf-8 -*-
"""Rebuild data/market.duckdb from the official Fuyao dumps.

Run this after the warehouse file is lost or corrupted::

    python scripts/rebuild_market_db.py --check   # read-only status
    python scripts/rebuild_market_db.py           # download + rebuild

The 10-year dump already on disk is reused (no re-download), and every step is
idempotent: rows are INSERT OR REPLACE keyed by (thscode, trade_date).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import market_dump  # noqa: E402
from workbench.core import ticker_meta  # noqa: E402


def _status() -> dict:
    con = market_dump.connect(read_only=True)
    try:
        rows, first, last, symbols = con.execute(
            "SELECT COUNT(*), MIN(trade_date), MAX(trade_date), COUNT(DISTINCT thscode)"
            " FROM daily_bars"
        ).fetchone()
        tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
        qfq = con.execute("SELECT COUNT(*) FROM qfq_factors").fetchone()[0]
    finally:
        con.close()
    return {
        "rows": int(rows or 0),
        "first": str(first) if first else None,
        "last": str(last) if last else None,
        "symbols": int(symbols or 0),
        "qfq_rows": int(qfq or 0),
        "tables": tables,
    }


def _print_status(tag: str) -> dict:
    stats = _status()
    print("[%s] rows=%s symbols=%s span=%s..%s qfq=%s" % (
        tag, format(stats["rows"], ","), stats["symbols"],
        stats["first"], stats["last"], format(stats["qfq_rows"], ","),
    ))
    print("[%s] tables=%s" % (tag, ", ".join(stats["tables"])))
    return stats


def rebuild(*, force: bool = False) -> int:
    if market_dump.db_ready():
        _print_status("existing")
    else:
        print("[check] market.duckdb is missing; a full rebuild will run")
    daily = market_dump.download_dump("daily-k", force=force)
    print("[dump] daily-k %s rows=%s reused=%s" % (
        daily["path"], format(daily.get("rows") or 0, ","), daily.get("reused")))
    print("[sync] full %s" % market_dump.sync_daily(Path(daily["path"])))
    try:
        recent = market_dump.download_dump("daily-k-10d", force=True)
        print("[sync] 10d %s" % market_dump.sync_daily(Path(recent["path"])))
    except Exception as exc:  # noqa: BLE001 - the 10d top-up is best effort
        print("[warn] 10d top-up failed: %s" % exc)
    try:
        factors = market_dump.download_dump("adjustment-factors", force=True)
        print("[sync] factors %s" % market_dump.sync_adjustment_factors(Path(factors["path"])))
    except Exception as exc:  # noqa: BLE001 - qfq views degrade to raw prices
        print("[warn] adjustment factors failed: %s" % exc)
    try:
        print("[sync] etf caches %s" % market_dump.sync_cache_views())
    except Exception as exc:  # noqa: BLE001 - ETF rows are optional for the radar
        print("[warn] ETF cache sync failed: %s" % exc)
    try:
        print("[sync] ticker meta %s" % ticker_meta.ensure_seeded())
    except Exception as exc:  # noqa: BLE001 - names fall back to bare codes
        print("[warn] ticker meta failed: %s" % exc)
    stats = _print_status("final")
    return 0 if stats["rows"] > 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild data/market.duckdb")
    parser.add_argument("--check", action="store_true", help="read-only status, no writes")
    parser.add_argument("--force", action="store_true", help="re-download the 10y dump")
    args = parser.parse_args(argv)
    if args.check:
        if not market_dump.db_ready():
            print("[check] market.duckdb is missing")
            return 1
        _print_status("check")
        return 0
    return rebuild(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
