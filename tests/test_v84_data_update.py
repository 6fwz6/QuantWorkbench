#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8.4 原子增量更新器测试（task-10）。

覆盖：计划纯读、幂等合并、限流重试、不完整/无数据隔离、复权修订、未声明量纲、
并发改写、提交失败回滚、崩溃恢复、取消于暂存/提交边界、整批锁互斥、生产目录拒绝、
rollback/verify/run_status、报告落盘与“CSV 不是 DuckDB”边界。

全部在物理隔离的临时数据目录里跑：不写仓库 data/，不联网（FakeSource/NullSource）。
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workbench.core import cache_guard  # noqa: E402
from workbench.core import data_update_v84 as du  # noqa: E402

NOW = datetime(2026, 12, 10, 18, 30)
TARGET = "2026-12-07"
OLD_DATES = ["2026-12-01", "2026-12-02", "2026-12-03"]
# 注意：本沙箱里在 %LOCALAPPDATA%\\Temp 建目录会直接挂住，临时目录一律放工作区。
TMP_ROOT = ROOT / ".v84_test_tmp"


def sha_full(df):
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()


def frame(rows):
    cols = list(du.PRICE_COLUMNS)
    df = pd.DataFrame([tuple(r) for r in rows], columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df[cols]


def base_rows(start_close=10.0):
    rows = []
    close = start_close
    for i, day in enumerate(OLD_DATES):
        open_ = round(close * 0.995, 3)
        rows.append((day, open_, round(close * 1.01, 3), round(open_ * 0.99, 3), close,
                     100000 + i * 1000, (100000 + i * 1000) * close, 0.0))
        close = round(close * 1.002, 3)
    return rows


def new_rows(prev_close, day=TARGET):
    close = round(prev_close * 1.01, 3)
    return [(day, round(prev_close * 1.002, 3), round(close * 1.004, 3),
             round(prev_close * 0.998, 3), close, 120000, 120000 * close, 1.0)]


def bump_close(rows, index, factor):
    day, open_, high, low, close, volume, amount, pct = rows[index]
    new_close = round(close * factor, 3)
    return (day, open_, max(high, round(new_close * 1.01, 3)),
            min(low, round(new_close * 0.99, 3)), new_close, volume,
            round(volume * new_close, 4), float(pct))


class Fixture:
    """隔离的数据目录 + 缓存视图写入器（格式与 quant_mcp 契约一致）。"""

    def __init__(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="v84test-", dir=str(TMP_ROOT)))
        self.data_dir = self.root / "data"
        self.paths = du.paths_for(self.data_dir)
        self.paths.cache_dir.mkdir(parents=True, exist_ok=True)

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
        try:
            TMP_ROOT.rmdir()
        except OSError:
            pass

    def csv_path(self, symbol="000001", adjust="none"):
        return self.paths.cache_dir / ("%s_d1_%s.csv" % (symbol, adjust))

    def meta_path(self, symbol="000001", adjust="none"):
        return self.paths.cache_dir / ("%s_d1_%s_meta.json" % (symbol, adjust))

    def write_view(self, symbol="000001", adjust="none", rows=None,
                   volume_unit="shares", drop_unit=False, extra_meta=None):
        data = frame(rows if rows is not None else base_rows())
        data.to_csv(self.csv_path(symbol, adjust), index=False, date_format="%Y-%m-%d")
        meta = {"rows": int(len(data)),
                "first": data["date"].min().strftime("%Y-%m-%d"),
                "last": data["date"].max().strftime("%Y-%m-%d"),
                "sha1": sha_full(data),
                "updated_at": "2026-12-03T16:00:00+08:00"}
        if not drop_unit:
            meta["volume_unit"] = volume_unit
        meta.update(extra_meta or {})
        self.meta_path(symbol, adjust).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return data


class FakeSource:
    """可编排的假源：可注入错误序列、缺成交额、qfq 退化。"""

    name = "fake-source"

    def __init__(self, rows_by_symbol=None, *, amount_embedded=True,
                 amount_map=None, price_mode=None, failures=None):
        self.rows = dict(rows_by_symbol or {})
        self.amount_embedded = bool(amount_embedded)
        self.amount_map = dict(amount_map or {})
        self.price_mode = price_mode
        self.failures = list(failures or [])
        self.price_calls = 0
        self.amount_calls = 0

    def fetch_prices(self, symbol, start, end, adjust):
        self.price_calls += 1
        if self.failures:
            message = self.failures.pop(0)
            if message:
                raise RuntimeError(message)
        rows = self.rows.get(symbol)
        if rows is None:
            return frame([]), {"mode": adjust, "amount_embedded": True,
                               "source_label": self.name}
        data = frame(rows)
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        data = data[(data["date"] >= lo) & (data["date"] <= hi)].reset_index(drop=True)
        mode = self.price_mode or ("qfq" if adjust == "qfq" else "none")
        return data, {"mode": mode, "amount_embedded": self.amount_embedded,
                      "source_label": self.name}

    def fetch_amount(self, symbol, start, end):
        self.amount_calls += 1
        return dict(self.amount_map)


class DataUpdateV84Test(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.cleanup)
        self.retry = du.RetryPolicy(max_attempts=2, base_delay=0.0,
                                    max_delay=0.0, sleep=lambda seconds: None)

    # -- helpers ---------------------------------------------------------
    def plan(self, **kw):
        kw.setdefault("mode", "symbols")
        kw.setdefault("symbols", ["000001"])
        kw.setdefault("target", TARGET)
        kw.setdefault("now", NOW)
        return du.build_plan(self.fx.paths, **kw)

    def execute(self, source, plan=None, **kw):
        kw.setdefault("now", NOW)
        return du.run_plan(self.fx.paths, plan if plan is not None else self.plan(),
                           source=source, retry=self.retry, **kw)

    def source_for(self, symbol="000001", extra_days=(), failures=None, **kw):
        data = self.fx.write_view(symbol=symbol, rows=base_rows(), drop_unit=False)
        rows = list(base_rows())
        close = float(data["close"].iloc[-1])
        for day in (TARGET,) + tuple(extra_days):
            rows += new_rows(close, day=day)
            close = rows[-1][4]
        return FakeSource({symbol: rows}, failures=failures, **kw)

    # -- plan ------------------------------------------------------------
    def test_plan_is_pure_read(self):
        self.fx.write_view()
        before = sorted(p.name for p in self.fx.paths.cache_dir.iterdir())
        plan = self.plan()
        after = sorted(p.name for p in self.fx.paths.cache_dir.iterdir())
        self.assertEqual(before, after)
        self.assertEqual(plan.target_date, TARGET)
        self.assertEqual(plan.target_source, "explicit")
        self.assertEqual(len(plan.views), 1)
        self.assertTrue(plan.states[0]["ready"])
        self.assertFalse(self.fx.paths.state_dir.exists())

    def test_plan_skips_undeclared_volume_unit(self):
        self.fx.write_view()
        self.fx.write_view(symbol="000002", drop_unit=True)
        plan = self.plan(symbols=["000001", "000002"])
        self.assertEqual([v.symbol for v in plan.views], ["000001"])
        self.assertEqual(len(plan.skipped), 1)
        self.assertIn("volume_unit", plan.skipped[0]["skip_reason"])

    def test_all_mode_covers_cache_views_not_duckdb(self):
        self.fx.write_view()
        self.fx.write_view(symbol="000002")
        plan = self.plan(mode="all", target=TARGET)
        self.assertEqual(len(plan.views), 2)
        self.assertIn("不是 DuckDB 全市场", plan.scope_label)

    def test_target_beyond_cutoff_is_rejected(self):
        self.fx.write_view()
        with self.assertRaises(ValueError):
            self.plan(target="2026-12-11")

    # -- happy path ------------------------------------------------------
    def test_happy_path_commits_and_verifies(self):
        old = self.fx.write_view()
        src = FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))})
        report = self.execute(src)
        self.assertEqual(report["status"], "committed")
        self.assertEqual(report["counts"].get("updated"), 1)
        self.assertEqual(report["committed_views"], ["000001/none"])
        self.assertIsNone(report["cancelled_at"])
        data = du._read_cache(self.fx.csv_path())
        self.assertEqual(len(data), len(old) + 1)
        self.assertEqual(data["date"].max().strftime("%Y-%m-%d"), TARGET)
        meta = json.loads(self.fx.meta_path().read_text(encoding="utf-8"))
        self.assertEqual(meta["sha1"], sha_full(data))
        self.assertEqual(meta["rows"], len(data))
        self.assertEqual(meta["volume_unit"], "shares")
        self.assertEqual(meta["last_update"]["run_id"], report["run_id"])
        status = du.run_status(self.fx.paths, report["run_id"])
        self.assertEqual(status["status"], "committed")
        self.assertEqual(status["committed"], ["000001/none"])
        self.assertTrue(du.verify_run(self.fx.paths, report["run_id"])["ok"])
        self.assertTrue(report["report_files"])
        for name in report["report_files"]:
            self.assertTrue(Path(name).is_file(), name)

    def test_already_latest_is_idempotent(self):
        old = self.fx.write_view()
        plan = self.plan(target=old["date"].max().strftime("%Y-%m-%d"))
        report = self.execute(FakeSource({"000001": base_rows()}), plan=plan)
        self.assertEqual(report["views"][0]["status"], "already_latest")
        self.assertEqual(report["committed_views"], [])

    # -- source faults ---------------------------------------------------
    def test_rate_limit_is_retried_then_commits(self):
        old = self.fx.write_view()
        src = FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))},
                         failures=["429 Too Many Requests", None])
        report = self.execute(src)
        self.assertEqual(report["status"], "committed")
        view = report["views"][0]
        self.assertEqual(len(view["attempts"]), 1)
        self.assertEqual(view["attempts"][0]["class"], "rate_limited")
        self.assertEqual(src.price_calls, 2)

    def test_rate_limit_exhausted_fails_without_writing(self):
        old = self.fx.write_view()
        before = self.fx.csv_path().read_bytes()
        src = FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))},
                         failures=["429 限流", "429 限流"])
        report = self.execute(src)
        self.assertEqual(report["status"], "partial")
        view = report["views"][0]
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error_class"], "rate_limited")
        self.assertEqual(len(view["attempts"]), 2)
        self.assertEqual(self.fx.csv_path().read_bytes(), before)

    def test_no_data_is_quarantined_without_retry(self):
        self.fx.write_view()
        src = FakeSource({"000001": []}, failures=["3001 退市 no data"])
        report = self.execute(src)
        view = report["views"][0]
        self.assertEqual(view["status"], "quarantined")
        self.assertEqual(view["error_class"], "no_data")
        self.assertEqual(len(view["attempts"]), 1)
        self.assertEqual(src.price_calls, 1)

    def test_empty_source_is_incomplete(self):
        self.fx.write_view()
        report = self.execute(FakeSource({"000001": []}))
        view = report["views"][0]
        self.assertEqual(view["status"], "incomplete")
        self.assertEqual(view["error_class"], None)
        self.assertIn("未返回任何 bar", view["reason"])
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["committed_views"], [])

    def test_source_lagging_target_is_incomplete(self):
        self.fx.write_view()
        report = self.execute(FakeSource({"000001": base_rows()}))
        view = report["views"][0]
        self.assertEqual(view["status"], "incomplete")
        self.assertIn(TARGET, view["reason"])

    def test_revision_conflict_is_quarantined(self):
        old = self.fx.write_view()
        rows = base_rows()
        rows[1] = bump_close(rows, 1, 1.05)
        rows += new_rows(float(rows[-1][4]))
        before = self.fx.csv_path().read_bytes()
        report = self.execute(FakeSource({"000001": rows}))
        view = report["views"][0]
        self.assertEqual(view["status"], "quarantined")
        self.assertEqual(view["error_class"], "validation")
        self.assertIn("改写了", view["reason"])
        self.assertEqual(self.fx.csv_path().read_bytes(), before)

    def test_merge_rejects_bar_beyond_target(self):
        old = frame(base_rows())
        incoming = frame(base_rows() + new_rows(10.0, day="2026-12-08"))
        with self.assertRaises(du.StagedValidationError):
            du.merge_increment(old, incoming, label="000001/none",
                               target=pd.Timestamp(TARGET))

    def test_merge_keeps_prefix_and_recomputes_pct(self):
        old = frame(base_rows())
        incoming = frame(base_rows() + new_rows(float(old["close"].iloc[-1])))
        combined, added = du.merge_increment(old, incoming, label="000001/none",
                                             target=pd.Timestamp(TARGET))
        self.assertEqual(added, 1)
        pd.testing.assert_frame_equal(
            combined.iloc[:len(old)].reset_index(drop=True), old)
        expected = round((combined["close"].iloc[-1] / old["close"].iloc[-1] - 1) * 100, 4)
        self.assertAlmostEqual(float(combined["pct_chg"].iloc[-1]), expected, places=4)

    def test_amount_missing_fails_and_never_estimates(self):
        old = self.fx.write_view()
        src = FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))},
                         amount_embedded=False, amount_map={})
        report = self.execute(src)
        view = report["views"][0]
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error_class"], "amount_missing")
        self.assertIn("绝不估算", view["reason"])

    def test_qfq_degraded_to_raw_is_quarantined(self):
        self.fx.write_view(adjust="qfq")
        rows = base_rows() + new_rows(10.0)
        report = self.execute(FakeSource({"000001": rows}, price_mode="raw"),
                          plan=self.plan(symbols=["000001"]))
        view = report["views"][0]
        self.assertEqual(view["status"], "quarantined")
        self.assertEqual(view["error_class"], "qfq_degraded_to_raw")

    # -- concurrency / commit faults -------------------------------------
    def test_concurrent_change_is_not_overwritten(self):
        old = self.fx.write_view()
        plan = self.plan()
        tampered = frame(base_rows() + [("2026-12-04", 10.2, 10.4, 10.0, 10.3,
                                         90000, 927000.0, 0.5)])
        tampered.to_csv(self.fx.csv_path(), index=False, date_format="%Y-%m-%d")
        meta = json.loads(self.fx.meta_path().read_text(encoding="utf-8"))
        meta.update({"rows": len(tampered), "last": "2026-12-04",
                     "sha1": sha_full(tampered)})
        self.fx.meta_path().write_text(json.dumps(meta, indent=2), encoding="utf-8")
        before = self.fx.csv_path().read_bytes()
        report = self.execute(FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
                          plan=plan)
        view = report["views"][0]
        self.assertEqual(view["status"], "quarantined")
        self.assertEqual(view["error_class"], "concurrent_change")
        self.assertEqual(self.fx.csv_path().read_bytes(), before)

    def test_commit_failure_restores_snapshot(self):
        old = self.fx.write_view()
        csv_path = self.fx.csv_path()
        meta_path = self.fx.meta_path()
        old_csv, old_meta = csv_path.read_bytes(), meta_path.read_bytes()
        real_replace = os.replace
        state = {"armed": True}

        def flaky(src, dst, *args, **kw):
            if state["armed"] and Path(dst) == meta_path:
                state["armed"] = False
                raise OSError("injected commit failure")
            return real_replace(src, dst, *args, **kw)

        os.replace = flaky
        try:
            report = self.execute(FakeSource(
                {"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}))
        finally:
            os.replace = real_replace
        view = report["views"][0]
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error_class"], "OSError")
        self.assertEqual(report["committed_views"], [])
        self.assertEqual(csv_path.read_bytes(), old_csv)
        self.assertEqual(meta_path.read_bytes(), old_meta)
        self.assertFalse(state["armed"])

    # -- cancellation ----------------------------------------------------
    def _two_views(self):
        self.fx.write_view()
        self.fx.write_view(symbol="000002")
        rows = {}
        for symbol in ("000001", "000002"):
            data = du._read_cache(self.fx.csv_path(symbol))
            rows[symbol] = base_rows() + new_rows(float(data["close"].iloc[-1]))
        return FakeSource(rows)

    def test_cancel_at_stage_boundary_writes_nothing(self):
        src = self._two_views()
        before = self.fx.csv_path().read_bytes()
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] >= 2

        report = self.execute(src, plan=self.plan(symbols=["000001", "000002"]),
                          cancel_check=cancel)
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["cancelled_at"], "stage")
        self.assertEqual(report["committed_views"], [])
        self.assertEqual(report["counts"].get("skipped"), 1)
        self.assertEqual(self.fx.csv_path().read_bytes(), before)
        status = du.run_status(self.fx.paths, report["run_id"])
        self.assertEqual(status["status"], "cancelled")

    def test_cancel_during_commit_keeps_committed_view(self):
        src = self._two_views()
        before2 = self.fx.csv_path("000002").read_bytes()
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] >= 5

        report = self.execute(src, plan=self.plan(symbols=["000001", "000002"]),
                          cancel_check=cancel)
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["cancelled_at"], "commit")
        self.assertEqual(report["committed_views"], ["000001/none"])
        self.assertNotEqual(self.fx.csv_path("000001").read_bytes().count(b"2026-12-07"), 0)
        self.assertEqual(self.fx.csv_path("000002").read_bytes(), before2)
        status = du.run_status(self.fx.paths, report["run_id"])
        self.assertEqual(status["committed"], ["000001/none"])
        self.assertTrue(du.verify_run(self.fx.paths, report["run_id"])["ok"])

    # -- crash / recovery / rollback -------------------------------------
    def test_recover_restores_unfinished_run(self):
        old = self.fx.write_view()
        run_id = "crashrun0001"
        csv_path = self.fx.csv_path()
        meta_path = self.fx.meta_path()
        old_csv = csv_path.read_bytes()
        snap = self.fx.paths.snapshot_dir / run_id / "000001_none"
        snap.mkdir(parents=True)
        (snap / "csv.bak").write_bytes(old_csv)
        (snap / "meta.bak").write_bytes(meta_path.read_bytes())
        old_sha = du._file_sha256(csv_path)
        new_data = frame(base_rows() + new_rows(float(old["close"].iloc[-1])))
        new_data.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
        new_sha = du._file_sha256(csv_path)
        journal = {
            "schema": du.SCHEMA, "version": du.VERSION, "run_id": run_id,
            "plan_id": "plan-crash", "status": "committing",
            "started_at": "2026-12-10T18:00:00+08:00",
            "entries": {"000001/none": {
                "label": "000001/none", "symbol": "000001", "adjust": "none",
                "csv_path": str(csv_path), "meta_path": str(meta_path),
                "state": "staged", "snapshot_dir": str(snap),
                "old_csv_sha256": old_sha, "new_csv_sha256": new_sha,
                "old_meta_sha256": None,
            }},
        }
        run_dir = self.fx.paths.runs_dir / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "journal.json").write_text(json.dumps(journal, indent=2),
                                              encoding="utf-8")
        out = du.recover(self.fx.paths, now=NOW)
        self.assertEqual(out["restored_views"], 1)
        self.assertIn(run_id, out["recovered_runs"])
        self.assertEqual(csv_path.read_bytes(), old_csv)
        self.assertEqual(du.run_status(self.fx.paths, run_id)["status"],
                         "rolled_back_by_recovery")
        self.assertTrue(du.verify_run(self.fx.paths, run_id)["ok"])

    def test_rollback_restores_and_refuses_external_writes(self):
        old = self.fx.write_view()
        before = self.fx.csv_path().read_bytes()
        report = self.execute(FakeSource(
            {"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}))
        out = du.rollback_run(self.fx.paths, report["run_id"], now=NOW)
        self.assertEqual(out["restored"], ["000001/none"])
        self.assertEqual(out["refused"], [])
        self.assertEqual(self.fx.csv_path().read_bytes(), before)
        self.assertEqual(du.run_status(self.fx.paths, report["run_id"])["status"],
                         "rolled_back")
        # 第二个 run：提交后外部又改过缓存，回滚必须拒绝覆盖
        report2 = self.execute(FakeSource(
            {"000001": base_rows() + new_rows(float(old["close"].iloc[-1]), TARGET)
             + new_rows(round(float(old["close"].iloc[-1]) * 1.01, 3), "2026-12-08")}),
            plan=self.plan(target="2026-12-08"))
        self.assertEqual(report2["status"], "committed")
        csv_path = self.fx.csv_path()
        csv_path.write_bytes(csv_path.read_bytes() + b" ")
        out2 = du.rollback_run(self.fx.paths, report2["run_id"], now=NOW)
        self.assertEqual(out2["restored"], [])
        self.assertTrue(out2["refused"])

    # -- safety boundaries ----------------------------------------------
    def test_batch_lock_is_exclusive(self):
        self.fx.write_view()
        lock = cache_guard.symbol_lock(du.RUN_LOCK_NAME, timeout=0.1,
                                       cache_dir=self.fx.paths.cache_dir)
        with lock:
            with self.assertRaises(du.UpdateBusy):
                self.execute(FakeSource({"000001": base_rows() + new_rows(10.0)}))

    def test_production_data_dir_is_refused(self):
        prod = du.paths_for(du.ROOT / "data")
        self.assertTrue(du.is_production(prod))
        with self.assertRaises(du.ProductionWriteRefused):
            du.run_plan(prod, plan=None, mode="symbols", symbols=["000001"],
                        now=NOW, write_report=False)
        with self.assertRaises(du.ProductionWriteRefused):
            du.recover(prod)

    def test_engine_never_touches_duckdb_or_quant_mcp(self):
        src = (ROOT / "workbench" / "core" / "data_update_v84.py").read_text(
            encoding="utf-8")
        self.assertNotIn("import market_dump", src)
        self.assertNotIn("from workbench.core import market_dump", src)
        self.assertNotIn("import quant_mcp", src)
        self.assertNotIn("from scripts import quant_mcp", src)

    def test_prune_keeps_recent_snapshot_runs(self):
        for i, name in enumerate(("r1", "r2", "r3")):
            target = self.fx.paths.snapshot_dir / name
            target.mkdir(parents=True)
            os.utime(target, (1000 + i, 1000 + i))
        out = du.prune_snapshots(self.fx.paths, keep=2)
        self.assertEqual(out["removed"], ["r1"])
        self.assertEqual(len(out["kept"]), 2)


    # -- commit boundary hook -------------------------------------------
    def test_commit_context_owns_boundary_on_enter(self):
        old = self.fx.write_view()
        csv_path = self.fx.csv_path()
        before = csv_path.read_bytes()
        seen = {"entered": 0, "hook_calls": 0, "during": None}

        class Gate:
            def commit_boundary(self):
                seen["hook_calls"] += 1

        class Factory:
            def __call__(self):
                return self

            def __enter__(self):
                seen["entered"] += 1
                seen["during"] = csv_path.read_bytes()
                return Gate()

            def __exit__(self, exc_type, exc, tb):
                return False

        report = self.execute(
            FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
            commit_context=Factory())
        self.assertEqual(report["status"], "committed")
        self.assertEqual(seen["entered"], 1)
        self.assertEqual(seen["during"], before)
        self.assertEqual(seen["hook_calls"], 0)
        self.assertEqual(report["commit_boundary"]["committed"], ["000001/none"])
        self.assertEqual(report["committed_views"], ["000001/none"])

    def test_cancel_before_boundary_never_enters_context(self):
        old = self.fx.write_view()
        before = self.fx.csv_path().read_bytes()
        calls = {"n": 0, "entered": 0}

        def factory():
            calls["entered"] += 1
            raise AssertionError("boundary must not be entered after cancel")

        def cancel():
            calls["n"] += 1
            return calls["n"] >= 2

        report = self.execute(
            FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
            cancel_check=cancel, commit_context=factory)
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["cancelled_at"], "commit")
        self.assertEqual(calls["entered"], 0)
        self.assertFalse(report["commit_boundary"]["invoked"])
        self.assertEqual(report["committed_views"], [])
        self.assertEqual(self.fx.csv_path().read_bytes(), before)

    def test_boundary_factory_failure_replaces_nothing(self):
        old = self.fx.write_view()
        before = self.fx.csv_path().read_bytes()

        def factory():
            raise RuntimeError("journal gate unavailable")

        report = self.execute(
            FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
            commit_context=factory)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["committed_views"], [])
        self.assertIn("journal gate unavailable", report["fatal"])
        self.assertEqual(self.fx.csv_path().read_bytes(), before)
        self.assertFalse(report["commit_boundary"]["entered"])

    def test_boundary_exit_error_marks_partial_write(self):
        old = self.fx.write_view()

        class Gate:
            def commit_boundary(self):
                self.called = True

        class Factory:
            def __call__(self):
                return self

            def __enter__(self):
                return Gate()

            def __exit__(self, exc_type, exc, tb):
                raise RuntimeError("post-commit notify failed")

        report = self.execute(
            FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
            commit_context=Factory())
        self.assertEqual(report["committed_views"], ["000001/none"])
        self.assertEqual(report["commit_boundary"]["committed_after_error"], 1)
        self.assertIn("post-commit notify failed", report["fatal"])
        data = du._read_cache(self.fx.csv_path())
        self.assertEqual(data["date"].max().strftime("%Y-%m-%d"), TARGET)


    def test_boundary_skipped_when_nothing_staged(self):
        self.fx.write_view()
        calls = {"entered": 0}

        def factory():
            calls["entered"] += 1
            raise AssertionError("nothing staged, boundary must not be entered")

        report = self.execute(FakeSource({"000001": base_rows()}),
                              commit_context=factory)
        self.assertEqual(calls["entered"], 0)
        self.assertFalse(report["commit_boundary"]["invoked"])
        self.assertEqual(report["views"][0]["status"], "incomplete")

    def test_recover_on_start_false_leaves_crashed_run_alone(self):
        old = self.fx.write_view()
        csv_path = self.fx.csv_path()
        meta_path = self.fx.meta_path()
        run_id = "crashrun0002"
        snap = self.fx.paths.snapshot_dir / run_id / "000001_none"
        snap.mkdir(parents=True)
        (snap / "csv.bak").write_bytes(csv_path.read_bytes())
        (snap / "meta.bak").write_bytes(meta_path.read_bytes())
        old_sha = du._file_sha256(csv_path)
        new_data = frame(base_rows() + new_rows(float(old["close"].iloc[-1])))
        new_data.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
        crashed = csv_path.read_bytes()
        new_sha = du._file_sha256(csv_path)
        journal = {"schema": du.SCHEMA, "version": du.VERSION, "run_id": run_id,
                   "plan_id": "p", "status": "committing",
                   "started_at": "2026-12-10T18:00:00+08:00",
                   "entries": {"000001/none": {
                       "label": "000001/none", "symbol": "000001", "adjust": "none",
                       "csv_path": str(csv_path), "meta_path": str(meta_path),
                       "state": "staged", "snapshot_dir": str(snap),
                       "old_csv_sha256": old_sha, "new_csv_sha256": new_sha}}}
        run_dir = self.fx.paths.runs_dir / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "journal.json").write_text(json.dumps(journal, indent=2),
                                              encoding="utf-8")
        report = self.execute(FakeSource({"000001": base_rows()}),
                              recover_on_start=False)
        self.assertEqual(report["recovery"]["checked"], 0)
        self.assertEqual(csv_path.read_bytes(), crashed)
        self.assertEqual(du.run_status(self.fx.paths, run_id)["status"], "committing")
        self.assertEqual(report["status"], "committed")


    def test_file_boundary_gate_records_boundary(self):
        old = self.fx.write_view()
        gate_path = self.fx.root / "gate.json"
        report = self.execute(
            FakeSource({"000001": base_rows() + new_rows(float(old["close"].iloc[-1]))}),
            commit_context=du.boundary_gate(str(gate_path), {"mode": "symbols"}))
        self.assertEqual(report["status"], "committed")
        self.assertTrue(report["commit_boundary"]["entered"])
        record = json.loads(gate_path.read_text(encoding="utf-8"))
        self.assertEqual(record["mode"], "symbols")
        self.assertIn("boundary_at", record)
        self.assertIn("closed_at", record)
        self.assertIsNone(record["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
