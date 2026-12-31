#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8.4 数据更新管理 CLI（隔离仓库/隔离副本专用）。

    python -X utf8 scripts/data_admin_v84.py scope --data-dir <隔离副本>
    python -X utf8 scripts/data_admin_v84.py plan  --data-dir <隔离副本> --mode watchlist
    python -X utf8 scripts/data_admin_v84.py run   --data-dir <隔离副本> --source offline
    python -X utf8 scripts/data_admin_v84.py status  --data-dir <隔离副本> --run-id <id>
    python -X utf8 scripts/data_admin_v84.py verify  --data-dir <隔离副本> --run-id <id>
    python -X utf8 scripts/data_admin_v84.py rollback --data-dir <隔离副本> --run-id <id>
    python -X utf8 scripts/data_admin_v84.py recover --data-dir <隔离副本>
    python -X utf8 scripts/data_admin_v84.py runs    --data-dir <隔离副本>
    python -X utf8 scripts/data_admin_v84.py prune   --data-dir <隔离副本> --keep 3

默认拒绝操作仓库自带的 data/（生产目录）；确认要用 --allow-production。
--source live 才会联网（并需要显式 --allow-production 或隔离副本）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import data_update_v84 as v84  # noqa: E402


def _emit(payload) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=v84._json_default)
    sys.stdout.write(text + os.linesep)


def _paths(args) -> v84.Paths:
    return v84.paths_for(args.data_dir)


def _cmd_scope(args) -> int:
    paths = _paths(args)
    views = v84.discover_views(paths, mode="all")
    watch = v84.discover_views(paths, mode="watchlist")
    states = [v84._view_state(v) for v in views]
    ready = [s for s in states if s.get("ready")]
    counts = {}
    for s in states:
        key = "ready" if s.get("ready") else "not_ready"
        counts[key] = counts.get(key, 0) + 1
    _emit({
        "version": v84.VERSION,
        "data_dir": str(paths.data_dir),
        "is_production_dir": v84.is_production(paths),
        "cache_dir": str(paths.cache_dir),
        "all_cache_views": len(views),
        "watchlist_views": len(watch),
        "watchlist_symbols": v84.read_watchlist(paths.data_dir),
        "view_state_counts": counts,
        "not_ready": [{"label": s["label"], "reason": s.get("skip_reason")}
                      for s in states if not s.get("ready")][:30],
        "production_marked": [
            "注意：本命令只读；run/rollback/recover 在未加 --allow-production 时拒绝写这里"
        ],
    })
    return 0


def _cmd_plan(args) -> int:
    paths = _paths(args)
    plan = v84.build_plan(paths, mode=args.mode, symbols=args.symbols,
                          target=args.target, watchlist=None)
    payload = plan.to_dict()
    if args.out:
        v84._write_json_atomic(Path(args.out), payload)
        payload["written_to"] = str(Path(args.out))
    _emit(payload)
    return 0


def _make_cancel_check(args):
    if not args.cancel_file:
        return None
    flag = Path(args.cancel_file)

    def check() -> bool:
        return flag.exists()

    return check


def _cmd_run(args) -> int:
    paths = _paths(args)
    cancel_check = _make_cancel_check(args)
    commit_context = None
    if args.boundary_gate:
        commit_context = v84.boundary_gate(
            args.boundary_gate,
            {"mode": args.mode, "source": args.source,
             "data_dir": str(paths.data_dir)})
    if args.source == "live":
        source = v84.LiveSource(allow_raw_fallback=args.live_allow_raw_fallback)
    else:
        source = v84.NullSource()
    report = v84.run_plan(
        paths,
        mode=args.mode,
        symbols=args.symbols,
        target=args.target,
        source=source,
        retry=v84.RetryPolicy(max_attempts=args.max_attempts,
                              base_delay=args.base_delay,
                              max_delay=args.max_delay),
        cancel_check=cancel_check,
        commit_context=commit_context,
        write_report=bool(args.write_report),
        keep_snapshots=args.keep_snapshots,
        allow_production=args.allow_production,
    )
    _emit({
        "run_id": report["run_id"],
        "status": report["status"],
        "cancelled_at": report.get("cancelled_at"),
        "committed_views": report.get("committed_views"),
        "commit_boundary": report.get("commit_boundary"),
        "counts": report.get("counts"),
        "added_rows": report.get("added_rows"),
        "target_date": report.get("target_date"),
        "recovery": (report.get("recovery") or {}).get("recovered_runs"),
        "report_files": report.get("report_files"),
        "view_lines": ["%s -> %s %s" % (r.get("label"), r.get("status"),
                                        ("+" + str(r.get("added_rows"))) if r.get("added_rows") else "")
                       for r in report.get("views") or []],
    })
    return 0 if report["status"] == "committed" else 1


def _cmd_status(args) -> int:
    _emit(v84.run_status(_paths(args), args.run_id))
    return 0


def _cmd_verify(args) -> int:
    out = v84.verify_run(_paths(args), args.run_id)
    _emit(out)
    return 0 if out.get("ok") else 1


def _cmd_rollback(args) -> int:
    out = v84.rollback_run(_paths(args), args.run_id,
                           allow_production=args.allow_production)
    _emit(out)
    return 0 if not out.get("errors") and not out.get("refused") else 1


def _cmd_recover(args) -> int:
    out = v84.recover(_paths(args), allow_production=args.allow_production)
    _emit(out)
    return 0 if not out.get("errors") else 1


def _cmd_runs(args) -> int:
    _emit({"runs": v84.list_runs(_paths(args), limit=args.limit)})
    return 0


def _cmd_prune(args) -> int:
    _emit(v84.prune_snapshots(_paths(args), keep=args.keep))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantWorkbench V8.4 数据更新管理（隔离）")
    parser.add_argument("command", choices=["scope", "plan", "run", "status",
                                            "verify", "rollback", "recover",
                                            "runs", "prune"])
    parser.add_argument("--data-dir", default=os.environ.get("QUANT_DATA_DIR"))
    parser.add_argument("--mode", choices=["watchlist", "symbols", "all"],
                        default="watchlist")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--target", default=None, help="显式目标交易日 YYYY-MM-DD")
    parser.add_argument("--source", choices=["offline", "simulate", "live"],
                        default="offline",
                        help="offline/simulate 都是离线空源（不编造 bar）")
    parser.add_argument("--live-allow-raw-fallback", action="store_true")
    parser.add_argument("--boundary-gate", default=None,
                        help="提交边界门记录文件：进入边界即写 JSON（供生产任务处理器接入）")
    parser.add_argument("--cancel-file", default=None,
                        help="该文件存在即请求取消（只在采集/暂存边界生效）")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--base-delay", type=float, default=0.5)
    parser.add_argument("--max-delay", type=float, default=4.0)
    parser.add_argument("--keep-snapshots", type=int, default=v84.DEFAULT_SNAPSHOT_KEEP)
    parser.add_argument("--keep", type=int, default=v84.DEFAULT_SNAPSHOT_KEEP)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", default=None, help="plan 输出 JSON 路径")
    parser.add_argument("--write-report", dest="write_report", action="store_true",
                        default=True)
    parser.add_argument("--no-report", dest="write_report", action="store_false")
    parser.add_argument("--allow-production", action="store_true",
                        help="允许写仓库自带 data/（默认拒绝）")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("status", "verify", "rollback") and not args.run_id:
        parser.error("%s 需要 --run-id" % args.command)
    handlers = {
        "scope": _cmd_scope, "plan": _cmd_plan, "run": _cmd_run,
        "status": _cmd_status, "verify": _cmd_verify, "rollback": _cmd_rollback,
        "recover": _cmd_recover, "runs": _cmd_runs, "prune": _cmd_prune,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
