#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""CLI for the V2.3 multi-source "add symbol" flow.

Usage:
    python scripts\add_symbol.py 600519
    python scripts\add_symbol.py 510300 --force
    python scripts\add_symbol.py 600519 --json

The command never writes synthetic data. If every source fails it prints each
attempt and exits non-zero without touching the existing cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import add_symbol  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _attempt_lines(attempts) -> list:
    lines = []
    for item in attempts or []:
        status = "OK" if item.get("ok") else ("SKIP" if item.get("skipped") else "FAIL")
        lines.append(
            "[%s] %-9s %-4s %6sms  %s" % (
                item.get("kind", "-"),
                item.get("source", "-"),
                status,
                item.get("elapsed_ms", ""),
                item.get("error") or item.get("note") or "",
            )
        )
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Add one symbol through the multi-source pool")
    parser.add_argument("symbol", help="6-digit code, sh600519 or 600519.SH")
    parser.add_argument("--force", action="store_true", help="ignore existing cache and refetch")
    parser.add_argument("--json", action="store_true", help="print the raw result payload")
    args = parser.parse_args(argv)
    try:
        out = add_symbol.add_symbol(args.symbol, force=bool(args.force))
    except add_symbol.AddSymbolError as exc:
        print("FAILED: %s" % exc, file=sys.stderr)
        for line in _attempt_lines((exc.result or {}).get("attempts")):
            print(line, file=sys.stderr)
        print("No cache file was written or modified.", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI must report, not traceback silently
        print("FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
        return 0
    print(out.get("message") or "OK")
    print("status=%s source=%s amount_source=%s quality=%s sector=%s" % (
        out.get("status"), out.get("source"), out.get("amount_source"),
        out.get("quality"), out.get("sector_name")))
    for key, title in (("qfq", "前复权"), ("none", "不复权")):
        view = out.get(key)
        if view:
            print("%s日线 %s 至 %s，共 %s 条，来源 %s" % (
                title, view.get("first"), view.get("last"), view.get("rows"), view.get("source")))
    for line in _attempt_lines(out.get("attempts")):
        print("attempt " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
