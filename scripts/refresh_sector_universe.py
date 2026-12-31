# -*- coding: utf-8 -*-
r"""Freeze the sector names actually shown on the sector page.

Run:
  python scripts\refresh_sector_universe.py
  python scripts\refresh_sector_universe.py --from-history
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

from workbench.core import market_data, sector_classifier  # noqa: E402


def _history_payload() -> dict:
    paths = sorted((ROOT / "reports" / "market_history").glob("*.json"))
    if not paths:
        raise RuntimeError("reports/market_history 下没有快照，无法从本地生成标准名单")
    for path in reversed(paths):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("sectors"):
            return {
                "source": (payload.get("sources") or {}).get("sectors") or "history",
                "source_label": (payload.get("sources") or {}).get("sectors_label") or "本地历史快照",
                "as_of": payload.get("trade_date") or path.stem,
                "sectors": payload.get("sectors") or [],
            }
    raise RuntimeError("历史快照中没有 sectors 字段")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="冻结板块页标准行业名单")
    parser.add_argument("--from-history", action="store_true", help="接口不可用时从本地快照生成")
    parser.add_argument("--out", default=str(sector_classifier.SECTOR_UNIVERSE_PATH))
    args = parser.parse_args(argv)

    try:
        if args.from_history:
            payload = _history_payload()
        else:
            payload = market_data.get_sector_data("auto")
        frozen = sector_classifier.save_sector_universe(payload, Path(args.out))
    except Exception as exc:  # noqa: BLE001 - CLI must report, not traceback
        print("刷新标准名单失败：%s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1

    print("已写入 %s" % Path(args.out))
    print("来源：%s / %s" % (frozen.get("source"), frozen.get("source_label")))
    print("as_of：%s" % frozen.get("as_of"))
    print("行业数：%d" % frozen.get("count"))
    print("名称：" + "、".join(frozen.get("names") or []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
