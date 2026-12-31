# -*- coding: utf-8 -*-
r"""V6.0 宏观快照真实抓取 CLI（只读公开行情，不接实盘、不打印任何密钥）。

用法::

    # 抓取全部 8 项并写入 宏观信息/auto_macro_snapshot.json
    python scripts\update_macro.py

    # 只看结果不落盘
    python scripts\update_macro.py --dry-run

    # 只用新浪 / 只用腾讯 / 只用 akshare
    python scripts\update_macro.py --source sina

    # 自定义快照路径 + JSON 输出（给脚本或管道用）
    python scripts\update_macro.py --snapshot 宏观信息/test.json --json

退出码
------
* 0：至少一个指标抓取成功（部分成功也算 0，失败明细打印在 errors 段）；
* 2：全部指标失败（网络整体不可用 / 数据源全挂）。

任何异常都不会冒出进程：宏观看板抓取失败只降级为错误行。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import macro_scraper  # noqa: E402  (需要先补 sys.path)

SOURCES = ("auto", "akshare", "sina", "tencent")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="update_macro.py",
        description="抓取 A50 / 纳指 / 标普 / VIX / 黄金 / 原油 / 离岸人民币 / 美元指数，写入宏观快照。",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="快照输出路径，默认 宏观信息/auto_macro_snapshot.json",
    )
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default="auto",
        help="数据源：auto=按 akshare→新浪→腾讯 依次降级（默认）；也可只指定一家",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=macro_scraper.HTTP_TIMEOUT,
        help="单次 HTTP 超时秒数，默认 %(default)s",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只抓取并打印，不写快照文件",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="打印完整 JSON 快照（便于脚本消费）",
    )
    return parser


def _provider_order(source: str) -> tuple:
    if source == "auto":
        return tuple(macro_scraper.DEFAULT_PROVIDER_ORDER)
    return (source,)


def render(snapshot: dict, *, as_json: bool, dry_run: bool) -> List[str]:
    if as_json:
        return [json.dumps(snapshot, ensure_ascii=False, indent=2)]
    lines = list(macro_scraper.format_lines(snapshot))
    if dry_run:
        lines.append("dry-run：未写入快照文件")
    elif snapshot.get("snapshot_path"):
        lines.append("快照已写入：%s" % snapshot["snapshot_path"])
    else:
        lines.append("警告：快照写入失败（见 errors 中的 write 阶段）")
    return lines


def main(
    argv: Optional[List[str]] = None,
    *,
    update: Optional[Callable[..., Any]] = None,
) -> int:
    args = build_parser().parse_args(argv)
    updater = update if callable(update) else macro_scraper.update_snapshot
    snapshot = updater(
        args.snapshot,
        timeout=args.timeout,
        provider_order=_provider_order(args.source),
        write=not args.dry_run,
    )
    if not isinstance(snapshot, dict):
        print("宏观抓取失败：返回结果不是快照字典", file=sys.stderr)
        return 2

    for line in render(snapshot, as_json=args.json, dry_run=args.dry_run):
        print(line)

    ok_count = snapshot.get("ok_count") or 0
    if ok_count <= 0:
        print(
            "宏观抓取全部失败：%s 项均未取到数据" % (snapshot.get("fail_count") or 0),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
