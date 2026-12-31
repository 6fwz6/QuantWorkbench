#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""CLI for the V1.3 incremental cache update.

Usage:
    python scripts\update_all_data.py
    python scripts\update_all_data.py --target 2026-10-23
    python scripts\update_all_data.py --symbols 600519,600036
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import market_history  # noqa: E402
from workbench.core.update_data import main as update_main  # noqa: E402


def main(argv=None) -> int:
    rc = update_main(argv)
    try:
        history = market_history.record_today()
    except Exception as exc:  # noqa: BLE001 - never lose the price-update exit code
        history = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    if history.get("ok"):
        print("market_history: saved %s" % history["path"], flush=True)
    else:
        print(
            "market_history: skipped (%s); log=%s"
            % (history.get("error"), history.get("log_path")),
            flush=True,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
