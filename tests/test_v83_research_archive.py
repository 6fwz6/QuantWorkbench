"""V8.3 research archive contracts; all data and storage are synthetic."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd

from workbench.core import backtest, bar_reader, data, fees, research_archive as ra, validation_engine as ve


def _bars():
    close = [10.0 + i * 0.05 + (0.95 if i % 11 == 0 else 0.0) for i in range(77)]
    return pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=len(close)),
                         "open": close, "high": [c + 0.15 for c in close],
                         "low": [c - 0.19 for c in close], "close": close,
                         "volume": [210102.123 + i for i in range(len(close))]})


def _run(bars, *, fee_model=None):
    ref = "synthetic-normalized-ref"
    s = {"symbol": "510300", "data_ref": ref, "audit": {"frame_sha1_10": "synthetic"}}
    p = {"ok": True, "bars": bars, "symbol": s["symbol"], "data_ref": ref, "data_audit": s["audit"]}
    r = backtest.run_backtest(ref, {"type": "buy_and_hold"}, prepared=p,
                             position_pct=0.5, fee_model=fee_model)
    return s, r


def _manifest(receipt):
    return json.loads(Path(receipt["manifest_path"]).read_bytes())


def _cli(receipt, *args):
    root = Path(__file__).resolve().parents[1]
    got = subprocess.run([sys.executable, str(root / "scripts" / "replay_research.py"),
                          receipt["manifest_path"], *args], capture_output=True, check=False)
    try:
        return got.returncode, json.loads(got.stdout)
    except (UnicodeError, ValueError) as exc:
        raise AssertionError(f"CLI exited {got.returncode} without a JSON receipt: {got.stderr!r}") from exc


class ResearchArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bars = _bars()

    def test_single_symbol_offline_replay_and_legacy_payload(self):
        tmp_path, bars = self.tmp_path, self.bars
        self.enterContext(patch.object(backtest, "RUN_DIR", tmp_path / "ui"))
        self.enterContext(patch.object(backtest.qm, "quant_backtest_run", lambda *a, **kw: self.fail("reopened cache")))
        self.enterContext(patch.object(backtest.qm, "quant_prepare_ref", lambda *a, **kw: self.fail("reopened cache")))
        bars.loc[0, "volume"] = float("nan")
        snap, result = _run(bars, fee_model=fees.default_fee_model().as_dict())
        a = backtest.save_run(result, snap, label="PIT", bars=bars, archive_root=tmp_path / "bundle")
        changed_wrapper = {**result, "generated_at": "different", "data_ref": "different", "audit": {}}
        assert ra.engine_result_sha256(result) == ra.engine_result_sha256(changed_wrapper)
        b = backtest.save_run({**result, "generated_at": "different"}, snap, bars=bars, archive_root=tmp_path / "bundle")
        assert set(a) == {"manifest", "result"}
        assert a["manifest"]["run_id"] != b["manifest"]["run_id"]
        assert a["manifest"]["manifest_path"] != b["manifest"]["manifest_path"]
        assert a["manifest"]["reproducible"]
        assert Path(a["manifest"]["manifest_path"]).parent.parent == tmp_path / "bundle"
        bundle = _manifest(a["manifest"])
        assert bundle["engine_result_sha256"] == _manifest(b["manifest"])["engine_result_sha256"]
        provenance = bundle["provenance"]
        self.assertEqual(provenance["data_ref"], snap["data_ref"])
        self.assertEqual(provenance["frozen_inputs_sha256"], bundle["artifacts"]["inputs"]["sha256"])
        self.assertTrue(provenance["runtime"]["python"])
        self.assertTrue(provenance["runtime"]["packages"]["pandas"])
        self.assertIsNone(provenance["random_seed"])
        assert backtest.verify_run(backtest.load_run(a["manifest"]["run_id"]))["ok"]
        bars.loc[1, "close"] = 999.99  # original frame is now wrong; archived values remain usable
        ok = ra.replay_archive(a["manifest"]["manifest_path"], expected_sha256=a["manifest"]["manifest_sha256"])
        self.assertTrue(ok["integrity_ok"], ok)
        self.assertEqual(ok["replay_status"], "matched", ok)
        code, receipt = _cli(a["manifest"], "--verify-only", "--expected-sha256", a["manifest"]["manifest_sha256"])
        assert (code, receipt["replay_status"]) == (0, "ready")
        assert "actual_result_sha256" not in receipt
        code, receipt = _cli(a["manifest"])
        self.assertEqual((code, receipt["replay_status"]), (0, "matched"), receipt)
        self.assertEqual(receipt["actual_result_sha256"], ok["actual_result_sha256"], receipt)


    def test_normalized_csv_frozen_before_source_disappears(self):
        cache = self.tmp_path / "cache"
        cache.mkdir()
        self.enterContext(patch.object(data.qm, "CACHE_DIR", cache))
        self.enterContext(patch.object(data, "CACHE_DIR", cache))
        self.enterContext(patch.object(backtest, "RUN_DIR", self.tmp_path / "ui"))
        src, meta = data.qm._cache_paths("510300", "none")
        raw = self.bars.iloc[:10].assign(volume=3000, amount=3_000_000, pct_chg=0.0)
        raw.to_csv(src, index=False)
        meta.write_text(json.dumps({"volume_unit": "lots", "volume_unit_factor": 1.0}), encoding="utf-8")
        start, end = raw["date"].iloc[[0, -1]].dt.strftime("%Y-%m-%d")
        snap = bar_reader.pit_snapshot("510300", start, end, as_of=end)
        ref = snap["data_ref"]
        prepared = backtest.prepare_ref(ref)
        expected = backtest.run_backtest(ref, {"type": "buy_and_hold"})
        # Both files disappear before the prepared execution and archive.
        src.unlink()
        meta.unlink()
        actual = backtest.run_backtest(ref, {"type": "buy_and_hold"}, prepared=prepared)
        assert ra.engine_result_sha256(actual) == ra.engine_result_sha256(expected)
        receipt = backtest.save_run(actual, snap, bars=prepared["bars"])["manifest"]
        inputs = json.loads(Path(receipt["manifest_path"]).with_name("inputs.json").read_bytes())
        assert all(row[-1] == 300_000 for row in inputs["bars"])
        replayed = ra.replay_archive(receipt["manifest_path"])
        assert replayed["replay_status"] == "matched", replayed

    def test_opening_volume_policy_and_diagnostics_are_explicit(self):
        tmp_path, bars = self.tmp_path, self.bars.assign(opening_volume=0.0, volume=0.0)
        snap, proxy = _run(bars)
        assert proxy["volume_diagnostics"]
        without_diagnostics = {**proxy, "volume_diagnostics": []}
        self.assertNotEqual(ra.engine_result_sha256(proxy), ra.engine_result_sha256(without_diagnostics))
        proxy_receipt = ra.archive_backtest(proxy, bars, snap, archive_root=tmp_path)
        frozen = json.loads(Path(proxy_receipt["manifest_path"]).with_name("inputs.json").read_bytes())
        self.assertEqual(frozen["engine_options"].get("volume_policy"), "opening_proxy")
        self.assertEqual(ra.replay_archive(proxy_receipt["manifest_path"])["replay_status"], "matched")

        strict = backtest.qm.BacktestEngine(bars, volume_policy="strict_open").run({"type": "buy_and_hold"})
        self.assertEqual(strict["constraints"]["volume_policy"], "strict_open")
        self.assertFalse(strict["fills"])
        receipt = ra.archive_backtest(strict, bars, snap, archive_root=tmp_path)
        self.assertTrue(receipt["integrity_ok"], receipt)
        self.assertEqual(receipt["replay_status"], "unavailable", receipt)
        self.assertIn("strict_open", receipt["replay_reason"])
        self.assertEqual(set(_manifest(receipt)["artifacts"]), {"result"})
        self.assertEqual(ra.replay_archive(receipt["manifest_path"])["replay_status"], "unavailable")

    def test_missing_inputs_and_unsupported_sweep_are_explicit(self):
        tmp_path, bars = self.tmp_path, self.bars
        self.enterContext(patch.object(backtest, "RUN_DIR", tmp_path / "ui"))
        snap, result = _run(bars)
        miss = backtest.save_run(result, snap)["manifest"]
        assert miss["integrity_ok"] and not miss["reproducible"] and miss["replay_status"] == "unavailable"
        assert "归一日线" in miss["replay_reason"] and not miss["archive_error"]
        assert not backtest.verify_run({"manifest": miss, "result": result})["ok"]
        bars.loc[1, "close"] += 0.00000001  # still the same rounded data_ref provenance
        divergent = backtest.save_run(result, snap, bars=bars)["manifest"]
        assert divergent["replay_status"] == "unavailable" and "不一致" in divergent["replay_reason"]
        sweep = ra.archive_sweep({"run_id": "src", "source": "duckdb_daily", "pool_snapshot": {"count": 2},
                                 "rows": [{"symbol": "510300"}]}, warehouse_identity={"version": "synthetic"},
                                archive_root=tmp_path)
        assert sweep["replay_status"] == "unavailable" and sweep["integrity_ok"]
        assert set(_manifest(sweep)["artifacts"]) == {"result"}
        assert _manifest(sweep)["identity"]["warehouse"] == {"version": "synthetic"}
        assert _cli(sweep, "--verify-only")[0] == 0 and _cli(sweep)[0] == 1


    def test_wfa_replays_only_selected_oos_windows(self):
        tmp_path, bars = self.tmp_path, self.bars
        # Remove an observed weekday between consecutive OOS windows (holiday):
        # stitching must use the archived sessions, not a weekday-only calendar.
        bars = bars.drop(index=35).reset_index(drop=True)
        cfg = ve.WfaConfig(symbol="510300", train_days=25, test_days=10, step_days=10,
                           holdout_days=12, overfit_diagnostics=False, cost_sensitivity=False)
        called = []
        real_runner = ve._backtest_window

        def run_window(win, *a):
            called.append(win.index)
            assert win.index >= 0
            return real_runner(win, *a)

        # Production window result and stitching, with a cheap fixed training grid.
        payload = ve.run_wfa(cfg.symbol, cfg, bars=bars, data_ref="synthetic",
                             scan_runner=lambda *a: {"rows": []}, backtest_runner=run_window)
        assert called and len(payload["windows"]) == len(called)
        assert all(len(w["engine_result_sha256"]) == 64 for w in payload["windows"])
        assert payload["stitched"] != ve.stitch_equity(payload["windows"])
        # Even a historical report with an already opened holdout never consumes it here.
        first_holdout = bars.iloc[-cfg.holdout_days]["date"].strftime("%Y-%m-%d")
        payload["holdout"] = {"status": "ok", "start": first_holdout, "previously_opened": True}
        receipt = ra.archive_wfa(payload, bars, {"data_ref": "synthetic"}, archive_root=tmp_path)
        assert receipt["replay_status"] == "ready", receipt
        inputs = json.loads(Path(receipt["manifest_path"]).with_name("inputs.json").read_bytes())
        assert all(day[0][:10] < first_holdout for w in inputs["windows"] for day in w["bars"])
        assert all(day < first_holdout for day in inputs["trading_dates"])
        assert "holdout" not in inputs
        changed_digest = {**payload, "windows": [dict(w) for w in payload["windows"]]}
        changed_digest["windows"][0]["engine_result_sha256"] = "0" * 64
        mismatched = ra.archive_wfa(changed_digest, bars, {}, archive_root=tmp_path)
        self.enterContext(patch.object(ve, "run_wfa", lambda *a, **kw: self.fail("re-entered training/holdout")))
        self.enterContext(patch.object(ve, "_run_holdout", lambda *a, **kw: self.fail("reopened holdout")))
        self.enterContext(patch.object(ve, "build_spec", lambda *a, **kw: self.fail("re-selected parameters")))
        replayed = ra.replay_archive(receipt["manifest_path"])
        assert replayed["replay_status"] == "matched", replayed
        nonmatch = ra.replay_archive(mismatched["manifest_path"])
        assert nonmatch["integrity_ok"] and nonmatch["replay_status"] == "mismatch", nonmatch
        changed = {**payload, "windows": [{**payload["windows"][0], "test_end": first_holdout}]}
        rejected = ra.archive_wfa(changed, bars, {}, archive_root=tmp_path)
        assert rejected["replay_status"] == "unavailable" and "重叠" in rejected["replay_reason"]


    def test_tamper_missing_file_path_escape_and_code_change(self):
        tmp_path, bars = self.tmp_path, self.bars
        snap, result = _run(bars)
        a, b, c, d = [ra.archive_backtest(result, bars, snap, archive_root=tmp_path) for _ in range(4)]
        pa, pb, pc, pd_ = [Path(x["manifest_path"]) for x in (a, b, c, d)]
        pa.with_name("inputs.json").write_bytes(b"edited")
        pb.with_name("result.json").unlink()
        changed = _manifest(c)
        changed["artifacts"]["inputs"]["path"] = "../inputs.json"
        body = json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        pc.write_bytes(body)
        pc.with_name("manifest.sha256").write_text(hashlib.sha256(body).hexdigest() + "\n", encoding="ascii", newline="\n")
        assert all(ra.verify_archive(path)["replay_status"] == "invalid" for path in (pa, pb, pc))
        assert "path" in ra.verify_archive(pc)["archive_error"]
        assert _cli(a, "--verify-only")[0] == 2
        assert not ra.verify_archive(pd_, expected_sha256="0" * 64)["integrity_ok"]
        self.enterContext(patch.object(ra, "_code_identity", lambda k: {"edited": "changed"}))
        receipt = ra.replay_archive(pd_)
        assert receipt["integrity_ok"] and receipt["replay_status"] == "code_mismatch"


    def test_schema_one_integrity_remains_verifiable(self):
        snap, result = _run(self.bars)
        receipt = ra.archive_backtest(result, self.bars, snap, archive_root=self.tmp_path)
        manifest = _manifest(receipt)
        self.assertEqual(manifest["schema_version"], 2)
        path = Path(receipt["manifest_path"])
        legacy_result = {k: v for k, v in result.items() if k != "volume_diagnostics"}
        raw_result = ra._encode(legacy_result)
        path.with_name("result.json").write_bytes(raw_result)
        manifest["schema_version"] = 1
        manifest["engine_code_sha256"]["workbench/core/research_archive.py"] = "0" * 64
        manifest["engine_result_sha256"] = ra._digest({k: legacy_result[k] for k in ra._LEGACY_ENGINE_KEYS})
        manifest["artifacts"]["result"].update(bytes=len(raw_result), sha256=ra._sha(raw_result))
        raw_manifest = ra._encode(manifest)
        path.write_bytes(raw_manifest)
        path.with_name("manifest.sha256").write_bytes((ra._sha(raw_manifest) + "\n").encode("ascii"))
        verified = ra.verify_archive(path)
        self.assertTrue(verified["integrity_ok"], verified)
        self.assertEqual(verified["replay_status"], "code_mismatch", verified)

    def test_create_only_collision_and_disk_failure(self):
        tmp_path, bars = self.tmp_path, self.bars
        snap, result = _run(bars)
        a = ra.archive_backtest(result, bars, snap, archive_root=tmp_path)
        original = Path(a["manifest_path"]).read_bytes()
        self.enterContext(patch.object(ra, "uuid4", lambda: type("UUID", (), {"hex": _manifest(a)["run_id"]})()))
        collision = ra.archive_backtest(result, bars, snap, archive_root=tmp_path)
        assert not collision["integrity_ok"] and "FileExistsError" in collision["archive_error"]
        assert original == Path(a["manifest_path"]).read_bytes()
        broken = tmp_path / "not-a-directory"
        broken.write_bytes(b"must stay intact")
        failed = ra.archive_backtest(result, bars, snap, archive_root=broken)
        assert failed["archive_error"] and failed["manifest_path"] is None
        assert broken.read_bytes() == b"must stay intact"
