#!/usr/bin/env python3
"""Verify a research bundle or replay its frozen inputs without market I/O."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core.research_archive import replay_archive, verify_archive  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="path to a UUID bundle's manifest.json")
    parser.add_argument("--verify-only", action="store_true", help="check hashes without running the engine")
    parser.add_argument("--expected-sha256", help="manifest digest trusted separately from the bundle")
    args = parser.parse_args(argv)
    check = verify_archive if args.verify_only else replay_archive
    receipt = check(args.manifest, expected_sha256=args.expected_sha256)
    # UTF-8 characters remain representable even on redirected Windows consoles.
    print(json.dumps(receipt, ensure_ascii=True, indent=2))
    if not receipt["integrity_ok"]:
        return 2
    if args.verify_only:
        return 0  # File integrity and current replay eligibility are separate.
    return 0 if receipt["replay_status"] == "matched" else 1


if __name__ == "__main__":
    sys.exit(main())
