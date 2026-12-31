"""Create-only audit bundles and offline replay of frozen engine inputs.

SHA-256 detects corruption relative to the recorded digest, not authorship.
Keep the returned manifest_sha256 separately to detect a rewritten checksum.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
from datetime import date, datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = ROOT / "reports" / "research_archive"
SCHEMA_VERSION = 2
BAR_COLUMNS = ("date", "open", "high", "low", "close", "volume")
MANIFEST_NAME = "manifest.json"
CHECKSUM_NAME = "manifest.sha256"
ARTIFACTS = {"result": "result.json", "inputs": "inputs.json"}
_LEGACY_ENGINE_KEYS = (
    "ok", "strategy", "period", "constraints", "execution_assumptions",
    "order_ledger_stats", "metrics", "drawdown_attribution", "trailing_stop",
    "managed_exit", "rejected_orders", "rejected_summary", "fills", "fills_total",
    "equity_curve", "equity_curve_monthly",
)
ENGINE_KEYS = (*_LEGACY_ENGINE_KEYS, "volume_diagnostics")
ENGINE_FILES = ("scripts/quant_mcp.py", "workbench/core/fees.py", "workbench/core/research_archive.py")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_UUID = re.compile(r"[0-9a-f]{32}\Z")


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("archive object keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if type(value).__module__.startswith("numpy") and hasattr(value, "item") and getattr(value, "ndim", -1) == 0:
        return _plain(value.item())
    raise TypeError("unsupported archive value: %s" % type(value).__name__)


def _encode(value: Any) -> bytes:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _digest(value: Any) -> str:
    return _sha(_encode(value))


def _load_json(body: bytes) -> Any:
    value = json.loads(body)
    if _encode(value) != body:
        raise ValueError("noncanonical archive JSON")
    return value


def _freeze_bars(bars: Any) -> list:
    if not isinstance(bars, pd.DataFrame) or len(bars) < 3:
        raise ValueError("frozen input needs at least 3 normalized bars")
    if any(c not in bars.columns for c in BAR_COLUMNS) or not bars.columns.is_unique:
        raise ValueError("frozen input needs unique date and OHLCV columns")
    rows = []
    for day, *values in bars.loc[:, list(BAR_COLUMNS)].itertuples(index=False, name=None):
        stamp = pd.Timestamp(day)
        if pd.isna(stamp) or stamp.tzinfo is not None:
            raise ValueError("frozen input needs timezone-naive daily bars")
        numbers = [float(v) for v in values]
        if any(not math.isfinite(v) for v in numbers[:4]) or math.isinf(numbers[4]):
            raise ValueError("frozen input has missing or non-finite OHLC prices or infinite volume")
        rows.append([stamp.isoformat(), *numbers[:4], numbers[4] if math.isfinite(numbers[4]) else None])
    return rows


def _thaw_bars(rows: Any) -> pd.DataFrame:
    bars = pd.DataFrame(rows, columns=list(BAR_COLUMNS))
    bars["date"] = pd.to_datetime(bars["date"], format="ISO8601")
    for col in BAR_COLUMNS[1:]:
        bars[col] = bars[col].astype(float)
    if _freeze_bars(bars) != rows:
        raise ValueError("invalid frozen bars")
    return bars


def bars_sha256(bars: Any) -> str:
    """Exact hash of normalized engine-relevant bars (not the rounded data_ref)."""
    return _digest(_freeze_bars(bars))


def _engine_result(report: Dict[str, Any], *, keys=ENGINE_KEYS) -> Dict[str, Any]:
    missing = [key for key in keys if key not in report]
    if missing or report.get("ok") is not True:
        raise ValueError("full BacktestEngine result missing: %s" % (", ".join(missing) or "ok"))
    return {key: report[key] for key in keys}


def engine_result_sha256(report: Dict[str, Any]) -> str:
    """Hash the engine outputs, not volatile wrappers, local paths or run IDs."""
    return _digest(_engine_result(report))


def _engine_options(constraints: Dict[str, Any]) -> Dict[str, Any]:
    keys = {"cost_bps": "cost_bps_per_side", **{k: k for k in (
        "t_plus_1", "limit_filter", "limit_pct", "lot", "initial_cash", "position_pct",
        "trailing_stop_pct", "trailing_take_profit_pct",
    )}}
    volume_policy = constraints.get("volume_policy")
    if volume_policy != "opening_proxy":
        raise ValueError("不支持封存开盘成交量策略 %r：归档只包含归一日线，不包含逐期开盘成交量证据" % volume_policy)
    options = {name: constraints[field] for name, field in keys.items()}
    options["volume_policy"] = volume_policy
    if "fee_model" in constraints:
        options["fee_model"] = constraints["fee_model"]
    return options


def _code_identity(kind: str) -> Dict[str, str]:
    paths = ENGINE_FILES
    if kind == "wfa":
        paths += ("workbench/core/validation_engine.py",)
    return {rel: _sha((ROOT / rel).read_bytes()) for rel in paths}


def _receipt(path=None, sha=None, *, integrity_ok=False, replay_status="unavailable",
             replay_reason=None, archive_error=None, **extras) -> Dict[str, Any]:
    return {"manifest_path": str(path) if path is not None else None,
            "manifest_sha256": sha, "integrity_ok": bool(integrity_ok),
            "replay_status": replay_status, "replay_reason": replay_reason,
            "archive_error": archive_error, **extras}


def _reason(exc: Exception) -> str:
    return "%s: %s" % (type(exc).__name__, exc)


def _snapshot_identity(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    return {key: snapshot[key] for key in ("symbol", "data_ref", "source", "audit", "adjust") if key in snapshot}


def _write_new(path: Path, body: bytes) -> None:
    with path.open("xb") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())


def _runtime_provenance() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "pandas", "scipy", "duckdb", "pyarrow", "streamlit"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    commit = None
    origin = "unknown"
    dirty = None
    try:
        if (ROOT / ".git").exists():
            def git(*args):
                return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                      text=True, check=True, timeout=3).stdout.strip()
            commit = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
            origin = "local_git"
        else:
            info = json.loads((ROOT / "BUILD_INFO.json").read_text(encoding="utf-8"))
            commit = info.get("source_commit")
            origin = "package_build_info"
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        commit, origin = None, "unknown"
    return {"source_commit": commit, "commit_origin": origin, "tracked_tree_dirty": dirty,
            "python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": packages}


def _run_metadata(kind, payload, identity, inputs) -> dict[str, Any]:
    cfg = payload.get("config") or {}
    stats = payload.get("integrity") or {}
    audit = identity.get("audit") or {}
    cutoff = audit.get("as_of") or cfg.get("as_of") or payload.get("as_of") or payload.get("effective_as_of")
    return {"runtime": _runtime_provenance(), "research_cutoff": cutoff,
            "data_ref": identity.get("data_ref") or payload.get("data_ref"),
            "frozen_inputs_sha256": _digest(inputs) if inputs is not None else None,
            "pool_version": identity.get("pool_snapshot"),
            "random_seed": (stats.get("bootstrap") or {}).get("seed"),
            "warnings": list(stats.get("warnings") or []) + list(payload.get("errors") or []),
            "missing_evidence": [label for absent, label in (
                (not cutoff, "research_cutoff"), (inputs is None, "frozen_replay_input"),
                (kind == "sweep" and not identity.get("pool_snapshot"), "pool_snapshot"),
            ) if absent]}


def _archive(kind: str, payload: Dict[str, Any], identity: Dict[str, Any], *, archive_root=None,
             inputs=None, result_sha=None, replay_reason=None) -> Dict[str, Any]:
    try:
        status = "ready" if inputs is not None else "unavailable"
        run_id = uuid4().hex
        root = Path(archive_root if archive_root is not None else ARCHIVE_ROOT).resolve()
        bodies = {"result": _encode({k: v for k, v in payload.items() if k != "research_archive"})}
        if inputs is not None:
            bodies["inputs"] = _encode(inputs)
        manifest = {
            "schema_version": SCHEMA_VERSION, "run_id": run_id, "kind": kind,
            "created_at": datetime.now(timezone.utc).isoformat(), "identity": identity,
            "provenance": _run_metadata(kind, payload, identity, inputs),
            "replay_status": status, "replay_reason": replay_reason,
            "engine_result_sha256": result_sha,
            "engine_code_sha256": _code_identity(kind) if inputs is not None else {},
            "artifacts": {key: {"path": ARTIFACTS[key], "sha256": _sha(body), "bytes": len(body)}
                          for key, body in bodies.items()},
        }
        manifest_body = _encode(manifest)
        sha = _sha(manifest_body)
        target = root / run_id
        root.mkdir(parents=True, exist_ok=True)
        target.mkdir()  # UUID collision or preexisting path must never be opened for writing.
        for key, body in bodies.items():
            _write_new(target / ARTIFACTS[key], body)
        path = target / MANIFEST_NAME
        _write_new(path, manifest_body)
        # Commit marker: an interrupted bundle has no usable checksum.
        _write_new(target / CHECKSUM_NAME, (sha + "\n").encode("ascii"))
        return _receipt(path, sha, integrity_ok=True, replay_status=status, replay_reason=replay_reason)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return _receipt(replay_reason="归档写入失败，不能离线重放", archive_error=_reason(exc))


def archive_backtest(payload, bars, snapshot, *, archive_root=None) -> Dict[str, Any]:
    """Persist a full single-symbol report independently of its UI run JSON."""
    identity = _snapshot_identity(snapshot)
    try:
        if bars is None:
            raise ValueError("缺少本次引擎实际使用的归一日线，未回读可变缓存")
        rows = _freeze_bars(bars)
        normalized_sha = payload.get("normalized_bars_sha256")
        if normalized_sha is not None and _digest(rows) != normalized_sha:
            raise ValueError("归档输入与本次引擎使用的归一日线哈希不一致")
        period = payload.get("period") or {}
        if period != {"first": rows[0][0][:10], "last": rows[-1][0][:10], "bars": len(rows)}:
            raise ValueError("归档输入与回测报告的日线范围或数量不一致")
        if payload.get("data_ref") is not None and payload["data_ref"] != identity.get("data_ref"):
            raise ValueError("归档快照与本次回测的数据引用不一致")
        result_sha = engine_result_sha256(payload)
        inputs = {"bars": rows, "strategy": payload["strategy"],
                  "engine_options": _engine_options(payload["constraints"])}
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return _archive("backtest", payload, identity, archive_root=archive_root,
                        replay_reason="单标重放不可用：" + _reason(exc))
    return _archive("backtest", payload, identity, archive_root=archive_root,
                    inputs=inputs, result_sha=result_sha)


def _oos_view(window: Dict[str, Any]) -> Dict[str, Any]:
    fields = ("index", "test_start", "test_end", "oos", "trades", "equity")
    if "engine_result_sha256" in window:
        digest = window["engine_result_sha256"]
        if not isinstance(digest, str) or not _HEX.fullmatch(digest):
            raise ValueError("invalid WFA engine result SHA-256")
        fields += ("engine_result_sha256",)
    return {key: window[key] for key in fields}


def _wfa_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"windows": [_oos_view(w) for w in payload["windows"] if w.get("status") == "ok"],
            "stitched": payload["stitched"]}


def archive_wfa(payload, bars, snapshot, *, archive_root=None) -> Dict[str, Any]:
    """Freeze successful OOS slices and selected specs, never holdout bars.

    Offline replay does not train, select parameters, or rerun diagnostics.
    Failed or not-run windows remain visible in the archived original report.
    """
    from workbench.core import validation_engine as ve

    identity = _snapshot_identity(snapshot)
    try:
        cfg = ve.WfaConfig(**payload["config"])
        windows = [w for w in payload["windows"] if w.get("status") == "ok"]
        if not windows:
            raise ValueError("没有已成功完成的 OOS 窗口")
        days = pd.to_datetime(bars["date"])
        if cfg.as_of:
            days = days[days <= pd.Timestamp(cfg.as_of)]
        planned, holdout, _ = ve.plan_windows(list(days), cfg)
        planned_by_index = {w.index: w for w in planned}
        holdout_starts = [block["start"] for block in (
            holdout or {}, (payload.get("diagnostics") or {}).get("holdout") or {},
            payload.get("holdout") or {},
        ) if block.get("start")]
        cases = []
        for w in windows:
            start, end = w["test_start"], w["test_end"]
            if any(pd.Timestamp(end) >= pd.Timestamp(day) for day in holdout_starts):
                raise ValueError("OOS 窗口与已保留的 Hold-Out 重叠，拒绝封存输入")
            if cfg.as_of and pd.Timestamp(end) > pd.Timestamp(cfg.as_of):
                raise ValueError("OOS 窗口超出 as_of")
            window = {k: w[k] for k in ("index", "train_start", "train_end", "test_start", "test_end")}
            plan = planned_by_index.pop(w["index"], None)
            if plan is None or any(getattr(plan, k) != v for k, v in window.items()):
                raise ValueError("已完成 OOS 窗口与冻结日线切分计划不一致")
            rows = _freeze_bars(ve.slice_by_date(bars, start, end))
            if len(rows) != plan.test_bars or [row[0][:10] for row in rows] != [p["date"] for p in w["equity"]]:
                raise ValueError("OOS 归档日线与原始权益曲线日期不一致")
            cases.append({"window": window, "bars": rows,
                          "strategy": ve.build_spec(cfg.strategy, w["params"], cfg=cfg),
                          "has_engine_result_sha256": "engine_result_sha256" in w})
        options = {k: getattr(cfg, k) for k in ("cost_bps", "t_plus_1", "limit_filter", "initial_cash", "position_pct")}
        options["volume_policy"] = "opening_proxy"  # WFA daily-bar windows use the opening proxy.
        result_sha = _digest(_wfa_result(payload))
        last_oos = max(case["window"]["test_end"] for case in cases)
        trading_dates = [day.strftime("%Y-%m-%d") for day in days if day <= pd.Timestamp(last_oos)]
        inputs = {"engine_options": options, "windows": cases, "trading_dates": trading_dates}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return _archive("wfa", payload, identity, archive_root=archive_root,
                        replay_reason="WFA 重放不可用：" + _reason(exc))
    return _archive("wfa", payload, identity, archive_root=archive_root,
                    inputs=inputs, result_sha=result_sha,
                    replay_reason="仅重放已完成的 OOS 窗口及拼接权益；不重选参，不重放留出集。")


def archive_sweep(payload, *, warehouse_identity=None, archive_root=None) -> Dict[str, Any]:
    """Archive the outcome and provenance; a live warehouse is not frozen input."""
    identity = {"warehouse": warehouse_identity, "source": payload.get("source"),
                "source_run_id": payload.get("run_id"), "pool_snapshot": payload.get("pool_snapshot")}
    return _archive("sweep", payload, identity, archive_root=archive_root,
                    replay_reason="未封存全市场逐标的归一日线，不能从可变仓库离线重放。")


def _read_local(path: Path, directory: Path) -> bytes:
    # Fixed sibling names; also reject symlinks/junctions that could escape.
    if path.is_symlink() or path.resolve(strict=True).parent != directory or not path.is_file():
        raise ValueError("archive artifact escapes its bundle or is not a regular file: %s" % path.name)
    return path.read_bytes()


def _read_verified(manifest_path, expected_sha256=None):
    path = Path(manifest_path).absolute()
    directory = path.parent.resolve(strict=True)
    if path.name != MANIFEST_NAME or directory != path.parent or not _UUID.fullmatch(directory.name):
        raise ValueError("expected a UUID bundle manifest.json")
    body = _read_local(path, directory)
    sha = _sha(body)
    sidecar = _read_local(directory / CHECKSUM_NAME, directory).decode("ascii")
    if sidecar != sha + "\n" or (expected_sha256 is not None and expected_sha256 != sha):
        raise ValueError("manifest SHA-256 mismatch")
    manifest = _load_json(body)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] not in (1, SCHEMA_VERSION) or manifest.get("run_id") != directory.name
            or manifest.get("kind") not in ("wfa", "backtest", "sweep")):
        raise ValueError("invalid archive manifest schema or identity")
    status = manifest.get("replay_status")
    if status not in ("ready", "unavailable"):
        raise ValueError("invalid archive replay status")
    digest = manifest.get("engine_result_sha256")
    keys = {"result", "inputs"} if status == "ready" else {"result"}
    if status == "ready" and (manifest["kind"] == "sweep" or not isinstance(digest, str) or not _HEX.fullmatch(digest)):
        raise ValueError("invalid replayable archive")
    if status == "unavailable" and digest is not None:
        raise ValueError("unavailable archive cannot claim replay result")
    files = manifest.get("artifacts")
    if not isinstance(files, dict) or set(files) != keys:
        raise ValueError("missing or unexpected archive artifacts")
    verified = {}
    for key in sorted(keys):
        entry = files[key]
        if not isinstance(entry, dict) or entry.get("path") != ARTIFACTS[key]:
            raise ValueError("invalid archive artifact path: %s" % key)
        raw = _read_local(directory / ARTIFACTS[key], directory)
        if entry.get("bytes") != len(raw) or entry.get("sha256") != _sha(raw):
            raise ValueError("%s SHA-256 or size mismatch" % key)
        verified[key] = _load_json(raw)
    if status == "ready":
        original = verified["result"]
        if manifest["kind"] == "backtest":
            keys = _LEGACY_ENGINE_KEYS if manifest["schema_version"] == 1 else ENGINE_KEYS
            view = _engine_result(original, keys=keys)
        else:
            view = _wfa_result(original)
        if _digest(view) != digest:
            raise ValueError("original result SHA-256 does not match the engine result seal")
    return path, sha, manifest, verified


def _check(manifest_path, expected_sha256, *, verify_only):
    try:
        path, sha, manifest, artifacts = _read_verified(manifest_path, expected_sha256)
    except (OSError, RuntimeError, AttributeError, KeyError, TypeError, ValueError) as exc:
        return _receipt(manifest_path, replay_status="invalid", replay_reason="归档校验失败", archive_error=_reason(exc))
    info = dict(integrity_ok=True, replay_reason=manifest.get("replay_reason"),
                expected_result_sha256=manifest.get("engine_result_sha256"), kind=manifest["kind"])
    if manifest["replay_status"] == "unavailable":
        return _receipt(path, sha, **info)
    try:
        code_matches = manifest.get("engine_code_sha256") == _code_identity(manifest["kind"])
        info["code_matches"] = code_matches
        if not code_matches:
            info["replay_reason"] = "引擎源码 SHA-256 已变化，拒绝声称可重放"
            return _receipt(path, sha, replay_status="code_mismatch", **info)
        if verify_only:
            return _receipt(path, sha, replay_status="ready", **info)
        actual_sha = _digest(_recompute(manifest["kind"], artifacts["inputs"]))
        info["actual_result_sha256"] = actual_sha
        match = actual_sha == info["expected_result_sha256"]
        if not match:
            info["replay_reason"] = "离线重算结果 SHA-256 与原始引擎输出不一致"
        return _receipt(path, sha, replay_status="matched" if match else "mismatch", **info)
    except (OSError, RuntimeError, KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        info["replay_reason"] = "离线重算失败"
        return _receipt(path, sha, replay_status="error", archive_error=_reason(exc), **info)


def verify_archive(manifest_path, *, expected_sha256=None) -> Dict[str, Any]:
    """Verify SHA-256 and code identity without running the engine."""
    return _check(manifest_path, expected_sha256, verify_only=True)


def replay_archive(manifest_path, *, expected_sha256=None) -> Dict[str, Any]:
    """Verify then recompute solely on the archived data and options."""
    return _check(manifest_path, expected_sha256, verify_only=False)


def _recompute(kind: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    from workbench.core import backtest

    options = inputs["engine_options"]
    if kind == "backtest":
        bars = _thaw_bars(inputs["bars"])
        return _engine_result(backtest.qm.BacktestEngine(bars, **options).run(inputs["strategy"]))
    if kind != "wfa":
        raise ValueError("archive type has no local replay engine")
    from workbench.core import validation_engine as ve

    windows = []
    for case in inputs["windows"]:
        bars = _thaw_bars(case["bars"])
        report = backtest.qm.BacktestEngine(bars, **options).run(case["strategy"])
        win = ve.Window(**case["window"], train_bars=0, test_bars=len(bars))
        result = _oos_view(ve._window_result(
            win, {}, report, expected_dates=[day.strftime("%Y-%m-%d") for day in bars["date"]],
        ))
        if case["has_engine_result_sha256"]:
            result["engine_result_sha256"] = engine_result_sha256(report)
        else:
            result.pop("engine_result_sha256", None)
        windows.append(result)
    if not windows:
        raise ValueError("no OOS windows in frozen input")
    return {"windows": windows,
            "stitched": ve.stitch_equity(windows, trading_dates=inputs["trading_dates"])}
