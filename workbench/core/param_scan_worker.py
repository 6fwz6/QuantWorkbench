"""Isolated worker for the mandatory 400-cell robustness sweep.

The parent (Streamlit) process launches this module with a single JSON
argument and kills it when the 15 second wall-clock budget is exhausted.  A
separate process is required because the sweep is CPU-bound and a thread
cannot be forcibly stopped.

stdout is exactly one UTF-8 JSON object; diagnostics belong on stderr.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from workbench.core.param_scan import run_scan


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv if argv is None else argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - best effort on exotic stdout wrappers
        pass
    if len(args) != 2:
        sys.stdout.write(json.dumps({"ok": False, "error": "worker expects one JSON argument"}, ensure_ascii=False))
        return 2
    try:
        payload: Dict[str, Any] = json.loads(args[1])
    except (TypeError, ValueError) as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": "invalid JSON: %s" % (exc,)}, ensure_ascii=False))
        return 2
    if not isinstance(payload, dict):
        sys.stdout.write(json.dumps({"ok": False, "error": "payload must be an object"}, ensure_ascii=False))
        return 2
    data_ref = str(payload.pop("data_ref", "") or "")
    if not data_ref:
        sys.stdout.write(json.dumps({"ok": False, "error": "data_ref is required"}, ensure_ascii=False))
        return 2
    try:
        scan = run_scan(data_ref, **payload)
    except Exception as exc:  # noqa: BLE001 - parent converts this into degraded prompt
        sys.stdout.write(json.dumps({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}, ensure_ascii=False))
        return 1
    sys.stdout.write(json.dumps(scan, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
