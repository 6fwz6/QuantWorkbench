# -*- coding: utf-8 -*-
r"""Classify every cached watchlist symbol into the sector-page taxonomy.

Run:
  python scripts\classify_all.py
  python scripts\classify_all.py --force --workers 4
  python scripts\classify_all.py --offline

Safety: network failures become 未分类; they never stop the batch or alter the
PIT price cache.  The command only writes config/symbol_sector.json and a report.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import data, sector_classifier  # noqa: E402


def _report_markdown(results, summary, universe) -> str:
    lines = [
        "# 自选股板块自动分类",
        "",
        "- 生成时间：%s" % datetime.now().replace(microsecond=0).isoformat(),
        "- 标准名单：config/sector_universe.json，%d 个行业，来源 %s，as_of %s"
        % (universe.get("count") or 0, universe.get("source_label") or universe.get("source") or "缺失",
           universe.get("as_of") or "缺失"),
        "- 分类结果：%d 只，其中未分类 %d 只" % (len(results), summary.get("未分类", 0)),
        "- 安全边界：只写配置与报告，不改价格缓存；不联网失败时统一未分类。",
        "",
        "| 代码 | 名称 | 类型 | 原始行业 | 所属板块（页面口径） | 置信度 | 来源 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in results:
        lines.append("| %s | %s | %s | %s | **%s** | %s | %s |" % (
            row.get("symbol"), row.get("name") or "",
            row.get("asset_type") or "",
            row.get("raw_industry") or "—",
            row.get("market_sector") or sector_classifier.UNCLASSIFIED,
            row.get("confidence") or "",
            row.get("source") or "",
        ))
    lines.extend(["", "## 按板块汇总", ""])
    groups = {}
    for row in results:
        groups.setdefault(row.get("market_sector") or sector_classifier.UNCLASSIFIED, []).append(row)
    for name in sorted(groups):
        codes = "、".join("%s %s" % (r.get("symbol"), r.get("name") or "") for r in groups[name])
        lines.append("- **%s**（%d）：%s" % (name, len(groups[name]), codes))
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="批量分类自选股到板块页标准行业")
    parser.add_argument("--force", action="store_true", help="忽略已有配置，重新抓取")
    parser.add_argument("--offline", action="store_true", help="不访问网络，全部未分类（联调用）")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=6.0)
    parser.add_argument("--config", default=str(sector_classifier.SECTOR_CONFIG_PATH))
    parser.add_argument("--universe", default=str(sector_classifier.SECTOR_UNIVERSE_PATH))
    parser.add_argument("--report-dir", default=str(ROOT / "reports"))
    args = parser.parse_args(argv)

    universe = sector_classifier.load_sector_universe(Path(args.universe))
    if not universe.get("names"):
        print("标准名单缺失：%s；请先运行 scripts\\refresh_sector_universe.py" % args.universe, file=sys.stderr)
        return 2

    items = data.list_universe()
    if not items:
        print("本地 data/cache 没有标的", file=sys.stderr)
        return 2
    codes = [str(x["symbol"]) for x in items]
    names = {str(x["symbol"]): str(x.get("name") or "") for x in items}
    results = sector_classifier.classify_many(
        codes, names=names, force=args.force,
        allow_network=not args.offline, workers=args.workers,
        timeout=args.timeout, universe=universe,
    )
    sector_classifier.save_classification(results, path=Path(args.config))
    summary = {}
    for row in results:
        key = row.get("market_sector") or sector_classifier.UNCLASSIFIED
        summary[key] = summary.get(key, 0) + 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / ("SECTOR_CLASSIFY_%s.md" % stamp)
    json_path = out_dir / ("sector_classify_%s.json" % stamp)
    md_path.write_text(_report_markdown(results, summary, universe), encoding="utf-8")
    json_path.write_text(json.dumps({
        "generated_at": datetime.now().replace(microsecond=0).isoformat(),
        "universe": universe,
        "summary": summary,
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("分类完成：%d 只；未分类 %d 只" % (len(results), summary.get(sector_classifier.UNCLASSIFIED, 0)))
    print("| 代码 | 名称 | 所属板块 | 原始行业 | 置信度 |")
    print("|---|---|---|---|---|")
    for row in results:
        print("| %s | %s | %s | %s | %s |" % (
            row.get("symbol"), row.get("name") or "",
            row.get("market_sector") or sector_classifier.UNCLASSIFIED,
            row.get("raw_industry") or "—", row.get("confidence") or "",
        ))
    print("配置：%s" % args.config)
    print("报告：%s" % md_path)
    print("JSON：%s" % json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
