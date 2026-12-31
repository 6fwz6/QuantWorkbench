#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8.4 原子增量数据更新器（隔离实现，task-10）。

为什么另起一份而不是改旧 update_data.py
------------------------------------
旧 workbench/core/update_data.py 的默认范围是 data/cache 下全部缓存 CSV（不是自选），
并且有三处不可逆风险：
  1) 提交顺序是 os.replace(meta) 再 os.replace(csv)。中途崩溃会留下 meta.sha1 与 csv
     不一致的缓存，之后 update_view 一律以 "cache/meta sha mismatch" 失败且无法自愈；
  2) 没有整批互斥，只有每 symbol 的 cache_guard.symbol_lock；
  3) 没有回滚路径（只有崩溃瞬间的 _restore_bytes）。
V8.4 保留旧的“只追加、拒绝复权修订、量纲必须声明、缺成交额绝不估算”等正确语义，
再用 快照 + journal 把它们变成可恢复、可回滚的事务。

暴露给任务管理器的接口
--------------------
    paths      = paths_for(data_dir)                            # 显式路径，无全局状态
    plan       = build_plan(paths, mode=..., target=...)         # 纯读，无副作用
    report     = run_plan(paths, plan, source=..., retry=..., cancel_check=...)  # 阶段化执行
    recover(paths)            -> 未完成 run 全量回滚（run_plan 启动时自动调用）
    rollback_run(paths, rid)  -> 已提交 run 反向恢复
    verify_run(paths, rid)    -> 校验 run 写入的 sha 是否仍与磁盘一致
    run_status(paths, rid)    -> 只读查询一个 run 的持久状态（进程崩溃后仍可查）
    list_runs(paths) / prune_snapshots(paths, keep)

一次 run 的六个阶段
------------------
    discover → plan（读状态、定目标日）→ fetch（带重试/限流分级）
    → validate（列/NaN/OHLC/重复日/复权修订/量纲）→ stage（写 staging，回读校验 sha）
    → snapshot（旧字节存进 snapshots/<run_id>/）→ commit（symbol 锁内两次 os.replace）
    → report（JSON+Markdown，逐视图可追踪）

取消语义（cancel_check）
-----------------------
cancel_check 只在“采集/暂存边界”被检查：一个视图的抓取-校验-暂存是一个不可分割步骤，
提交（两次 rename）同样不可分割。因此：
  * 暂存阶段收到取消 → 不写任何缓存，run 状态 cancelled，report.cancelled_at="stage"；
  * 提交阶段已开始 → 不中断当前视图的两次 rename（否则就是旧代码的崩溃形态），
    提交完当前视图后立即停止后续提交，run 状态 cancelled，report.cancelled_at="commit"，
    且 report.committed_views 明确列出已经持久化的视图——绝不把“已提交”报成“没提交”。
  * 任何情况下 run 目录与 journal 落盘，事后可用 run_status/rollback_run 处理。

硬性边界
--------
* 只写 <data_dir>/cache、<data_dir>/update_v84、<data_dir>/reports/update_v84；
* 不 import scripts/quant_mcp.py（它 import 时就固定 CACHE_DIR，会破坏隔离）；
* 不碰 data/market.duckdb（那由 market_dump 管，CSV 与 DuckDB 是两套存储）；
* 不回填 PIT 标签、不合成 bar、不估算成交额；
* run/rollback/recover 必须显式给 data_dir，且默认拒绝仓库自带的 data/（生产目录）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.core import cache_guard  # noqa: E402
from workbench.core import volume_units  # noqa: E402

VERSION = "8.4.0"
SCHEMA = 1

PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]
LOOKBACK_DAYS = 10
PRICE_TOLERANCE_ABS = 0.005
PRICE_TOLERANCE_REL = 0.001
SESSION_CLOSE = dtime(15, 5)

RUN_LOCK_NAME = "update_v84_run"
DEFAULT_BENCHMARK = "510300"
STATE_DIR_NAME = "update_v84"
DEFAULT_SNAPSHOT_KEEP = 5
REPORT_SUBDIR = Path("reports") / "update_v84"

STATUS_UPDATED = "updated"
STATUS_ALREADY_LATEST = "already_latest"
STATUS_INCOMPLETE = "incomplete"
STATUS_QUARANTINED = "quarantined"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

_PROD_DATA_DIR = (ROOT / "data").resolve()

_RETRY_TOKENS = (
    "rate limit", "rate_limit", "429", "4001", "限流", "请求过于频繁",
    "too many requests", "quota", "timeout", "timed out", "connection",
    "temporarily", "502", "503", "504", "remote end closed",
    "connection reset", "broken pipe",
)
_NO_DATA_TOKENS = (
    "delist", "退市", "unknown thscode", "3001", "1002", "fund not found",
    "no data", "无数据", "not found", "zero usable", "empty payload",
    "no rows", "unknown symbol",
)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
class UpdateError(RuntimeError):
    """每一个 V8.4 更新失败的基类。"""


class UpdateBusy(UpdateError):
    """另一个 V8.4 批量更新持有整批锁。"""


class ProductionWriteRefused(UpdateError):
    """拒绝直接写仓库自带的生产 data 目录。"""


class StagedValidationError(UpdateError):
    """暂存/校验失败；该视图被隔离，不写缓存。"""


class ConcurrentChange(UpdateError):
    """计划之后目标文件被别的写入器改过。"""


class RevisionConflict(StagedValidationError):
    """数据源改写了历史 close；拒绝拼接。"""


class UndeclaredVolumeUnit(StagedValidationError):
    """缓存 meta 没声明 volume_unit；拒绝猜测量纲。"""


class SourceError(UpdateError):
    """一次源调用的失败，带分类与尝试记录。"""

    def __init__(self, message: str, *, error_class: str,
                 attempts: Sequence[Mapping[str, Any]] = ()):
        super().__init__(message)
        self.error_class = error_class
        self.attempts = list(attempts)


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    """V8.4 用到的全部路径；没有任何隐式全局目录。"""

    data_dir: Path
    cache_dir: Path
    state_dir: Path
    staging_dir: Path
    snapshot_dir: Path
    runs_dir: Path
    reports_dir: Path

    def to_dict(self) -> Dict[str, str]:
        return {k: str(getattr(self, k)) for k in (
            "data_dir", "cache_dir", "state_dir", "staging_dir",
            "snapshot_dir", "runs_dir", "reports_dir",
        )}


def paths_for(data_dir: Optional[Any] = None, *, reports_dir: Optional[Any] = None) -> Paths:
    """解析 V8.4 路径集合。缺省 data_dir 读 QUANT_DATA_DIR，再退到 ROOT/data。"""
    if data_dir is None:
        data_dir = os.environ.get("QUANT_DATA_DIR") or (ROOT / "data")
    root = Path(data_dir).expanduser()
    state = root / STATE_DIR_NAME
    reports = Path(reports_dir).expanduser() if reports_dir is not None else (root / REPORT_SUBDIR)
    return Paths(
        data_dir=root,
        cache_dir=root / "cache",
        state_dir=state,
        staging_dir=state / "staging",
        snapshot_dir=state / "snapshots",
        runs_dir=state / "runs",
        reports_dir=reports,
    )


def is_production(paths: Paths) -> bool:
    try:
        return paths.data_dir.resolve() == _PROD_DATA_DIR
    except OSError:
        return str(paths.data_dir) == str(_PROD_DATA_DIR)


def _assert_writable(paths: Paths, allow_production: bool) -> None:
    if is_production(paths) and not allow_production:
        raise ProductionWriteRefused(
            "拒绝直接写生产数据目录 %s；请用 --data-dir 指向隔离副本，"
            "或在确认后传 allow_production=True" % paths.data_dir
        )


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------
def now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default)
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _file_sha256(path: Path) -> Optional[str]:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_sha(df: pd.DataFrame) -> str:
    """与 scripts/quant_mcp.py::_frame_sha 完全一致（10 位，写 data_ref 用）。"""
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()[:10]


def _frame_sha_full(df: pd.DataFrame) -> str:
    """与 quant_mcp._write_cache 写进 meta 的 sha1 完全一致（40 位）。"""
    return hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()


def _read_cache(csv_path: Path) -> pd.DataFrame:
    """与 quant_mcp._read_cache 相同的读取契约。"""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    df = pd.read_csv(csv_path, parse_dates=["date"])
    if "date" not in df.columns:
        raise StagedValidationError("%s: 缓存缺少 date 列" % csv_path.name)
    return df.sort_values("date").reset_index(drop=True)


def _write_cache_at(csv_path: Path, meta_path: Path, df: pd.DataFrame,
                    extra: Mapping[str, Any], *, now: Optional[datetime] = None) -> None:
    """写一对缓存文件，格式与 quant_mcp._write_cache 一致（旧工具链可继续读）。"""
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
    meta: Dict[str, Any] = {
        "rows": int(len(df)),
        "first": df["date"].min().strftime("%Y-%m-%d") if len(df) else None,
        "last": df["date"].max().strftime("%Y-%m-%d") if len(df) else None,
        "sha1": _frame_sha_full(df),
        "updated_at": now_iso(now),
    }
    meta.update(dict(extra or {}))
    Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _restore_file(path: Path, data: Optional[bytes]) -> None:
    path = Path(path)
    if data is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".v84restore.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# views / discovery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ViewSpec:
    symbol: str
    adjust: str
    csv_path: Path
    meta_path: Path

    @property
    def label(self) -> str:
        return "%s/%s" % (self.symbol, self.adjust)


def read_watchlist(data_dir: Optional[Path] = None) -> List[str]:
    """自选范围：config/watchlist.txt 的 6 位代码 + 基准 510300（对齐 UI_WATCHLIST）。"""
    out: List[str] = []
    seen = set()
    candidates = [ROOT / "config" / "watchlist.txt"]
    if data_dir is not None:
        candidates.insert(0, Path(data_dir).parent / "config" / "watchlist.txt")
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        for line in Path(candidate).read_text(encoding="utf-8").splitlines():
            code = line.strip()
            if len(code) == 6 and code.isdigit() and code not in seen:
                seen.add(code)
                out.append(code)
    if DEFAULT_BENCHMARK not in seen:
        out.append(DEFAULT_BENCHMARK)
    return out


def discover_views(paths: Paths, *, mode: str = "watchlist",
                   symbols: Optional[Sequence[str]] = None,
                   watchlist: Optional[Sequence[str]] = None) -> List[ViewSpec]:
    """枚举缓存视图。

    mode="watchlist"（默认）只覆盖自选；"symbols" 用显式清单；"all" 复刻旧
    update_data.discover_views 的全缓存范围（150 视图量级，报告里会写明）。
    """
    cache_dir = Path(paths.cache_dir)
    if not cache_dir.is_dir():
        return []
    wanted: Optional[set] = None
    order: Dict[str, int] = {}
    if mode == "watchlist":
        wl = list(watchlist if watchlist is not None else read_watchlist(paths.data_dir))
        wanted = set(wl)
        order = {s: i for i, s in enumerate(wl)}
    elif mode == "symbols":
        wl = [str(s).strip() for s in (symbols or []) if str(s).strip()]
        wanted = set(wl)
        order = {s: i for i, s in enumerate(wl)}
    elif mode != "all":
        raise ValueError("mode 必须是 watchlist / symbols / all，得到 %r" % (mode,))

    found: List[ViewSpec] = []
    seen = set()
    for adjust in ("qfq", "none"):
        for csv_path in sorted(cache_dir.glob("*_d1_%s.csv" % adjust)):
            symbol = csv_path.name.split("_d1_%s.csv" % adjust)[0]
            if not symbol.isdigit() and not symbol.replace(".", "").isdigit():
                continue
            key = "%s/%s" % (symbol, adjust)
            if key in seen:
                continue
            if wanted is not None and symbol not in wanted:
                continue
            seen.add(key)
            found.append(ViewSpec(
                symbol=symbol,
                adjust=adjust,
                csv_path=csv_path,
                meta_path=csv_path.with_name("%s_d1_%s_meta.json" % (symbol, adjust)),
            ))
    found.sort(key=lambda v: (order.get(v.symbol, 10_000), v.symbol,
                              0 if v.adjust == "qfq" else 1))
    return found


# ---------------------------------------------------------------------------
# planned state
# ---------------------------------------------------------------------------
def _session_cutoff(now: datetime) -> date:
    """最近一个“已完成收盘”的日历日（不含节假日；节假日靠外部日历/显式 target）。"""
    day = now.date()
    if now.time() < SESSION_CLOSE:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def _view_state(spec: ViewSpec) -> Dict[str, Any]:
    """读一个视图的当前状态；永不为该视图抛异常。"""
    state: Dict[str, Any] = {
        "label": spec.label, "symbol": spec.symbol, "adjust": spec.adjust,
        "csv_path": str(spec.csv_path), "meta_path": str(spec.meta_path),
        "rows": 0, "first": None, "last": None,
        "csv_sha256": _file_sha256(spec.csv_path),
        "csv_sha10": None, "meta_sha1": None,
        "volume_unit": None, "volume_multiplier": None, "volume_factor": None,
        "meta_ok": False, "ready": False, "skip_reason": None,
    }
    if state["csv_sha256"] is None:
        state["skip_reason"] = "缓存 CSV 不存在"
        return state
    try:
        frame = _read_cache(spec.csv_path)
    except Exception as exc:  # noqa: BLE001 - 一个坏缓存不能中断计划
        state["skip_reason"] = "缓存不可读：%s: %s" % (type(exc).__name__, str(exc)[:160])
        return state
    if len(frame) == 0:
        state["skip_reason"] = "缓存为空"
        return state
    missing = [c for c in ("date", "open", "high", "low", "close", "volume")
               if c not in frame.columns]
    if missing:
        state["skip_reason"] = "缓存缺少列 %s" % (missing,)
        return state
    state.update({
        "rows": int(len(frame)),
        "first": pd.Timestamp(frame["date"].min()).strftime("%Y-%m-%d"),
        "last": pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d"),
        "csv_sha10": _frame_sha(frame),
    })
    meta = _read_json(spec.meta_path)
    if not meta:
        state["skip_reason"] = "缓存 meta 缺失或不可解析"
        return state
    state["meta_sha1"] = str(meta.get("sha1") or "") or None
    state["meta_ok"] = bool(state["meta_sha1"]
                            and state["meta_sha1"] == _frame_sha_full(frame))
    decl = volume_units.declared_unit(meta)
    state["volume_unit"] = decl.get("unit") if decl.get("declared") else None
    state["volume_multiplier"] = decl.get("multiplier") if decl.get("declared") else None
    state["volume_factor"] = decl.get("factor") if decl.get("declared") else None
    if not decl.get("declared"):
        state["skip_reason"] = "meta 未声明 volume_unit：%s" % (decl.get("reason") or "")
        return state
    if not state["meta_ok"]:
        state["skip_reason"] = "缓存与 meta 的 sha1 不一致（疑似上次崩溃/外部改写）"
        return state
    if "amount" not in frame.columns:
        state["skip_reason"] = "缓存缺少 amount 列；v8.4 不静默补 0"
        return state
    state["ready"] = True
    return state


@dataclass(frozen=True)
class Plan:
    plan_id: str
    created_at: str
    mode: str
    scope_label: str
    target_date: Optional[str]
    target_source: str
    cutoff: str
    views: Tuple[ViewSpec, ...]
    states: Tuple[Dict[str, Any], ...]
    skipped: Tuple[Dict[str, Any], ...]
    notes: Tuple[str, ...]
    data_dir: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA, "version": VERSION, "plan_id": self.plan_id,
            "created_at": self.created_at, "mode": self.mode,
            "scope_label": self.scope_label, "target_date": self.target_date,
            "target_source": self.target_source, "cutoff": self.cutoff,
            "data_dir": self.data_dir, "notes": list(self.notes),
            "views": [dict(s) for s in self.states],
            "skipped": [dict(s) for s in self.skipped],
            "counts": {
                "views": len(self.views),
                "ready": sum(1 for s in self.states if s.get("ready")),
                "skipped": len(self.skipped),
            },
        }


def _plan_id(now: datetime, target: Optional[str], mode: str) -> str:
    seed = "%s|%s|%s" % (now.strftime("%Y%m%dT%H%M%S"), target or "-", mode)
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def build_plan(paths: Paths, *, mode: str = "watchlist",
               symbols: Optional[Sequence[str]] = None,
               target: Optional[str] = None,
               now: Optional[datetime] = None,
               calendar: Optional[Callable[[str, str], Optional[str]]] = None,
               watchlist: Optional[Sequence[str]] = None) -> Plan:
    """生成计划（纯读，无副作用）。目标日：显式 target → calendar → 各视图末根最大值。"""
    started = now or datetime.now()
    cutoff = _session_cutoff(started)
    views = discover_views(paths, mode=mode, symbols=symbols, watchlist=watchlist)
    states = tuple(_view_state(v) for v in views)
    skipped = tuple(s for s in states if not s.get("ready"))
    ready = [s for s in states if s.get("ready")]
    notes: List[str] = []

    target_date: Optional[str] = None
    target_source = ""
    if target:
        ts = pd.Timestamp(target).normalize()
        if ts.date() > cutoff:
            raise ValueError(
                "target %s 晚于已完成收盘 cutoff %s；不预测未来交易日" % (ts.date(), cutoff)
            )
        target_date, target_source = ts.strftime("%Y-%m-%d"), "explicit"
    else:
        if calendar is not None:
            try:
                got = calendar((cutoff - timedelta(days=30)).isoformat(), cutoff.isoformat())
            except Exception as exc:  # noqa: BLE001 - 日历只是建议
                notes.append("交易日历不可用：%s: %s" % (type(exc).__name__, str(exc)[:160]))
                got = None
            if got:
                parsed = pd.Timestamp(str(got)).date()
                if parsed <= cutoff:
                    target_date, target_source = parsed.isoformat(), "official_calendar"
        if not target_date:
            lasts = [s["last"] for s in ready if s.get("last")]
            if lasts:
                target_date, target_source = max(lasts), "observed_cache_max"
                notes.append("无显式 target 与日历，目标日取各视图末根最大值 %s" % target_date)
            else:
                target_date, target_source = cutoff.isoformat(), "cutoff_fallback"
                notes.append("无可用末根，目标日退到 cutoff %s" % cutoff)

    if mode == "watchlist":
        scope_label = "自选（config/watchlist.txt + 510300）"
        if not views:
            notes.append("自选清单在缓存目录里没有 CSV；请先 add_symbol 或改用 mode=all")
    elif mode == "symbols":
        scope_label = "显式 symbol 清单：%d 个" % len(list(symbols or []))
    else:
        scope_label = "全部缓存视图（等价旧 update_data 默认范围，不是 DuckDB 全市场）"
    if skipped:
        notes.append("%d 个视图在计划期不可更新（见 skipped）" % len(skipped))
    return Plan(
        plan_id=_plan_id(started, target_date, mode),
        created_at=now_iso(started),
        mode=mode, scope_label=scope_label,
        target_date=target_date, target_source=target_source,
        cutoff=cutoff.isoformat(),
        views=tuple(v for v, s in zip(views, states) if s.get("ready")),
        states=tuple(s for s in states if s.get("ready")),
        skipped=skipped, notes=tuple(notes), data_dir=str(paths.data_dir),
    )


# ---------------------------------------------------------------------------
# source error classification / retry
# ---------------------------------------------------------------------------
def classify_source_error(message: str) -> str:
    """把源错误分成 no_data / rate_limited / transport / other（决定是否重试）。"""
    text = (message or "").lower()
    for token in _NO_DATA_TOKENS:
        if token in text:
            return "no_data"
    for token in _RETRY_TOKENS:
        if token in text:
            if any(k in text for k in ("429", "4001", "限流", "rate limit",
                                       "too many", "quota", "频繁")):
                return "rate_limited"
            return "transport"
    return "other"


@dataclass(frozen=True)
class RetryPolicy:
    """可重试源错（限流/传输）的退避重试；不可重试错误直接上抛，不浪费配额。"""

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 4.0
    sleep: Callable[[float], None] = time.sleep

    def to_dict(self) -> Dict[str, Any]:
        return {"max_attempts": self.max_attempts,
                "base_delay": self.base_delay, "max_delay": self.max_delay}


def _retry_call(fn: Callable[[], Any], policy: RetryPolicy,
                *, on_attempt: Optional[Callable[[Mapping[str, Any]], None]] = None
                ) -> Tuple[Any, List[Dict[str, Any]]]:
    attempts: List[Dict[str, Any]] = []
    tries = max(1, int(policy.max_attempts))
    for n in range(1, tries + 1):
        try:
            return fn(), attempts
        except Exception as exc:  # noqa: BLE001 - 源错误要分类，不吞
            message = "%s: %s" % (type(exc).__name__, str(exc)[:240])
            cls = classify_source_error(message)
            retryable = cls in ("rate_limited", "transport")
            delay = 0.0
            if retryable and n < tries:
                delay = min(policy.base_delay * (2 ** (n - 1)), policy.max_delay)
            record = {"attempt": n, "error": message, "class": cls,
                      "retryable": retryable, "delay_s": round(delay, 3)}
            attempts.append(record)
            if on_attempt is not None:
                on_attempt(record)
            if not retryable or n >= tries:
                raise SourceError(message, error_class=cls, attempts=attempts) from exc
            if delay > 0:
                policy.sleep(delay)
    raise SourceError("源调用没有产生结果", error_class="other", attempts=attempts)


class NullSource:
    """离线模拟源：返回空 frame，绝不编造 bar（--source simulate 走这里）。"""

    name = "simulated-offline"

    def fetch_prices(self, symbol: str, start: str, end: str, adjust: str):
        frame = pd.DataFrame(columns=PRICE_COLUMNS)
        return frame, {"mode": "none" if adjust == "none" else "qfq",
                       "source_label": self.name, "amount_embedded": False,
                       "price_source": self.name}

    def fetch_amount(self, symbol: str, start: str, end: str) -> Dict[str, float]:
        return {}


class LiveSource:
    """真实数据源适配器（默认不启用；必须显式 --source live）。

    量纲契约：fetch_daily 返回的 volume 是“手”，这里乘 100 变成 shares 交给引擎；
    引擎再按缓存 meta 声明的单位换算回去。qfq 源退化为 raw 时由引擎拒绝拼接。
    注意：本适配器未在本次离线任务里联网验收，只复用旧的 source_pool 口径。
    """

    name = "live:source_pool"

    def __init__(self, allow_raw_fallback: bool = False):
        self.allow_raw_fallback = bool(allow_raw_fallback)

    def fetch_prices(self, symbol: str, start: str, end: str, adjust: str):
        from workbench.core.fetchers import pool as source_pool

        frame, meta = source_pool.fetch_daily(symbol, start, end, adjust=adjust,
                                             require_last=end)
        out = frame.copy()
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce") * 100.0
        qfq_ok = bool(getattr(meta, "qfq_equivalent", False))
        mode = "qfq" if (adjust == "qfq" and qfq_ok) else "raw"
        if adjust == "qfq" and not qfq_ok and not self.allow_raw_fallback:
            mode = "raw"
        return out, {
            "mode": mode,
            "source_label": str(getattr(meta, "source_label", "") or ""),
            "price_source": str(getattr(meta, "price_source", "") or ""),
            "amount_embedded": bool(getattr(meta, "amount_embedded", False)),
            "attempts": [dict(a) if isinstance(a, Mapping) else str(a)
                         for a in (getattr(meta, "attempts", ()) or ())],
        }

    def fetch_amount(self, symbol: str, start: str, end: str) -> Dict[str, float]:
        from workbench.core.fetchers import pool as source_pool

        last_error = None
        for source_name in source_pool.ordered_sources("amount"):
            for call in (
                lambda s=source_name: source_pool.fetch_amount(s, symbol, start, end),
                lambda s=source_name: source_pool.fetch_amount(symbol, start, end, source=s),
                lambda s=source_name: source_pool.fetch_amount(symbol, start, end),
            ):
                try:
                    got = call()
                except TypeError as exc:
                    last_error = exc
                    continue
                except Exception as exc:  # noqa: BLE001 - 换下一个源
                    last_error = exc
                    continue
                mapping: Dict[str, float] = {}
                if isinstance(got, Mapping):
                    for key, value in got.items():
                        try:
                            mapping[pd.Timestamp(key).strftime("%Y-%m-%d")] = float(value)
                        except (TypeError, ValueError):
                            continue
                if mapping:
                    return mapping
        raise SourceError("成交额源全部失败/为空：%s" % (str(last_error)[:160] if last_error else "no source"),
                          error_class="other")


# ---------------------------------------------------------------------------
# validation / merge
# ---------------------------------------------------------------------------
def _normalise_price_frame(frame: Any) -> pd.DataFrame:
    if isinstance(frame, pd.DataFrame):
        df = frame.copy()
    else:
        df = pd.DataFrame(frame)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns:
        raise StagedValidationError("源数据缺少 date 列：%s" % (list(df.columns),))
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise StagedValidationError("源数据缺少 %s 列" % col)
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    else:
        df["amount"] = float("nan")
    return df.sort_values("date").reset_index(drop=True)


def _validate_prices(df: pd.DataFrame, *, label: str) -> None:
    if len(df) == 0:
        raise StagedValidationError("%s: 空数据" % label)
    if df["date"].isna().any():
        raise StagedValidationError("%s: 存在无法解析的日期" % label)
    core = ["open", "high", "low", "close", "volume"]
    if df[core].isna().any().any():
        bad = int(df[core].isna().any(axis=1).sum())
        raise StagedValidationError("%s: %d 行存在 NaN" % (label, bad))
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise StagedValidationError("%s: 存在非正价格" % label)
    if (df["volume"] < 0).any():
        raise StagedValidationError("%s: 存在负成交量" % label)
    bad_ohlc = ((df["high"] < df[["open", "close"]].max(axis=1))
                | (df["low"] > df[["open", "close"]].min(axis=1))
                | (df["high"] < df["low"]))
    if bad_ohlc.any():
        raise StagedValidationError("%s: %d 行 OHLC 越界" % (label, int(bad_ohlc.sum())))
    dup = df["date"].duplicated()
    if dup.any():
        raise StagedValidationError("%s: %d 行日期重复" % (label, int(dup.sum())))
    if not df["date"].is_monotonic_increasing:
        raise StagedValidationError("%s: 日期未升序" % label)


def merge_increment(existing: pd.DataFrame, incoming: pd.DataFrame, *,
                    label: str, target: pd.Timestamp) -> Tuple[pd.DataFrame, int]:
    """只追加 date > old_last 的行；旧前缀逐值不变；拒绝复权修订与越界 target。"""
    for col in PRICE_COLUMNS:
        if col not in existing.columns:
            raise StagedValidationError("%s: 缓存缺少 %s 列，拒绝在不完整表上拼接" % (label, col))
    old = existing.copy()
    old["date"] = pd.to_datetime(old["date"]).dt.normalize()
    old = old.sort_values("date").reset_index(drop=True)
    _validate_prices(old, label="%s(old)" % label)
    new = incoming.copy()
    _validate_prices(new, label="%s(new)" % label)
    if (new["date"] > target).any():
        over = new.loc[new["date"] > target, "date"].max()
        raise StagedValidationError("%s: 源数据越过 target %s（最大 %s）"
                                    % (label, target.strftime("%Y-%m-%d"),
                                       pd.Timestamp(over).strftime("%Y-%m-%d")))
    overlap = new[new["date"].isin(set(old["date"]))][["date", "close"]]
    if len(overlap):
        pair = old[["date", "close"]].merge(overlap, on="date", suffixes=("_old", "_new"))
        diff = (pair["close_new"] - pair["close_old"]).abs()
        tol = (pair["close_old"].abs() * PRICE_TOLERANCE_REL).clip(lower=PRICE_TOLERANCE_ABS)
        bad = diff > tol
        if bad.any():
            worst = pair.loc[bad].iloc[0]
            raise RevisionConflict(
                "%s: 数据源改写了 %d 个重叠 close（例 %s: 旧 %.4f 新 %.4f）；拒绝拼接，"
                "请人工核对复权基准" % (label, int(bad.sum()),
                                       pd.Timestamp(worst["date"]).strftime("%Y-%m-%d"),
                                       float(worst["close_old"]), float(worst["close_new"])))
    old_last = old["date"].max()
    fresh = new[new["date"] > old_last].copy()
    if len(fresh) == 0:
        return old, 0
    if fresh["amount"].isna().any():
        raise StagedValidationError("%s: 新增行缺成交额（不估算）" % label)
    if (fresh.loc[fresh["volume"] > 0, "amount"] <= 0).any():
        raise StagedValidationError("%s: 新增行成交额非正（有量无额）" % label)
    combined = pd.concat([old[PRICE_COLUMNS], fresh[PRICE_COLUMNS]], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)
    if combined["date"].duplicated().any():
        raise StagedValidationError("%s: 拼接后出现重复日期" % label)
    prev_close = float(old["close"].iloc[-1])
    pcts: List[float] = []
    for close in combined["close"].astype(float).tolist()[len(old):]:
        pcts.append(round((close / prev_close - 1.0) * 100.0, 4) if prev_close else 0.0)
        prev_close = float(close)
    combined.loc[combined.index[-len(fresh):], "pct_chg"] = pcts
    prefix = combined.iloc[:len(old)].reset_index(drop=True)
    if not prefix[PRICE_COLUMNS].equals(old[PRICE_COLUMNS].reset_index(drop=True)):
        raise StagedValidationError("%s: 合并改动了旧前缀（内部错误，拒绝写入）" % label)
    return combined, int(len(fresh))


# ---------------------------------------------------------------------------
# journal
# ---------------------------------------------------------------------------
def _run_dir(paths: Paths, run_id: str) -> Path:
    return Path(paths.runs_dir) / run_id


def _journal_path(paths: Paths, run_id: str) -> Path:
    return _run_dir(paths, run_id) / "journal.json"


def _write_journal(paths: Paths, run_id: str, journal: Mapping[str, Any]) -> Path:
    return _write_json_atomic(_journal_path(paths, run_id), journal)


def _new_run_id(now: datetime, plan: Plan) -> str:
    seed = "%s|%s|%s|%s" % (now.isoformat(), plan.plan_id, plan.mode, plan.target_date)
    return "%sT%s-%s-%s" % (now.strftime("%Y%m%d"), now.strftime("%H%M%S"),
                            plan.mode[:4], hashlib.sha1(seed.encode("utf-8")).hexdigest()[:6])


# ---------------------------------------------------------------------------
# staging / commit
# ---------------------------------------------------------------------------
def _stage_files(paths: Paths, run_id: str, label: str) -> Tuple[Path, Path]:
    base = Path(paths.staging_dir) / run_id
    base.mkdir(parents=True, exist_ok=True)
    stem = label.replace("/", "_")
    return base / ("%s.csv" % stem), base / ("%s.meta.json" % stem)


def _stage_view(paths: Paths, run_id: str, spec: ViewSpec, state: Mapping[str, Any],
                plan: Plan, *, source: Any, retry: RetryPolicy, now: datetime,
                on_attempt: Optional[Callable[[Mapping[str, Any]], None]] = None
                ) -> Dict[str, Any]:
    """抓取→校验→暂存一个视图。永不抛：一切失败都变成一个隔离/失败结果。"""
    result: Dict[str, Any] = {
        "label": spec.label, "symbol": spec.symbol, "adjust": spec.adjust,
        "csv_path": str(spec.csv_path), "meta_path": str(spec.meta_path),
        "status": STATUS_FAILED, "reason": None, "error_class": None,
        "added_rows": 0, "target_date": plan.target_date,
        "volume_unit": state.get("volume_unit"),
        "source": getattr(source, "name", type(source).__name__),
        "price_mode": None, "source_label": None, "attempts": [],
        "old_rows": state.get("rows"), "new_rows": None,
        "old_sha10": state.get("csv_sha10"), "new_sha10": None,
        "old_csv_sha256": state.get("csv_sha256"), "new_csv_sha256": None,
        "old_meta_sha256": _file_sha256(Path(spec.meta_path)),
        "staged_csv": None, "staged_meta": None,
        "old_last": state.get("last"), "new_last": None,
        "committed": False, "snapshot_dir": None,
        "data_ref": None,
    }
    try:
        target = pd.Timestamp(plan.target_date).normalize()
        old_last = pd.Timestamp(state["last"])
        if old_last >= target:
            result.update({"status": STATUS_ALREADY_LATEST,
                           "reason": "末根 %s 已到目标日 %s"
                                     % (old_last.strftime("%Y-%m-%d"), target.strftime("%Y-%m-%d"))})
            return result
        start = old_last - timedelta(days=LOOKBACK_DAYS)
        start_text = start.strftime("%Y-%m-%d")
        end_text = target.strftime("%Y-%m-%d")
        existing = _read_cache(spec.csv_path)

        def call_prices():
            return source.fetch_prices(spec.symbol, start_text, end_text, spec.adjust)

        (frame, info), attempts = _retry_call(call_prices, retry, on_attempt=on_attempt)
        result["attempts"] = attempts
        info = dict(info or {})
        result["price_mode"] = info.get("mode")
        result["source_label"] = info.get("source_label") or info.get("price_source")
        if frame is None or len(frame) == 0:
            result.update({"status": STATUS_INCOMPLETE,
                           "reason": "源在 %s 未返回任何 bar；已隔离，不写缓存"
                                     % end_text})
            return result
        incoming = _normalise_price_frame(frame)
        _validate_prices(incoming, label="%s(prices)" % spec.label)
        if spec.adjust == "qfq" and info.get("mode") == "raw":
            result.update({"status": STATUS_QUARANTINED,
                           "error_class": "qfq_degraded_to_raw",
                           "reason": "qfq 源退化为 raw（source=%s）；拒绝把 raw 拼进 qfq 序列"
                                     % result["source_label"]})
            return result
        if target not in set(incoming["date"]):
            last_seen = incoming["date"].max()
            result.update({"status": STATUS_INCOMPLETE,
                           "reason": "源没有 %s 的 bar（最新只到 %s）；已隔离，不写缓存"
                                     % (end_text, pd.Timestamp(last_seen).strftime("%Y-%m-%d")
                                        if pd.notna(last_seen) else "无")})
            return result
        if not bool(info.get("amount_embedded")):
            def call_amount():
                return source.fetch_amount(spec.symbol, start_text, end_text)

            try:
                amounts, amount_attempts = _retry_call(call_amount, retry,
                                                       on_attempt=on_attempt)
            except SourceError as exc:
                result.update({"status": STATUS_FAILED, "error_class": "amount_missing",
                               "reason": "成交额抓取失败（绝不估算）：%s" % str(exc)[:200],
                               "attempts": attempts + exc.attempts})
                return result
            result["attempts"] = attempts + amount_attempts
            if end_text not in amounts:
                result.update({"status": STATUS_FAILED, "error_class": "amount_missing",
                               "reason": "成交额源缺 %s（绝不估算），该视图不更新" % end_text})
                return result
            incoming["amount"] = [amounts.get(ts.strftime("%Y-%m-%d"), float("nan"))
                                  for ts in incoming["date"]]
        combined, added = merge_increment(existing, incoming, label=spec.label,
                                          target=target)
        if added == 0:
            result.update({"status": STATUS_ALREADY_LATEST,
                           "reason": "重叠窗口内没有新 bar"})
            return result
        multiplier = float(state.get("volume_multiplier") or 1.0)
        if multiplier <= 0:
            raise UndeclaredVolumeUnit("%s: volume multiplier 非法（%r）"
                                       % (spec.label, multiplier))
        tail_start = len(combined) - added
        combined.loc[combined.index[tail_start:], "volume"] = (
            combined.loc[combined.index[tail_start:], "volume"].astype(float) / multiplier
        )
        staged_csv, staged_meta = _stage_files(paths, run_id, spec.label)
        old_meta = _read_json(Path(spec.meta_path))
        extra = {k: v for k, v in old_meta.items()
                 if k not in ("rows", "first", "last", "sha1", "updated_at")}
        extra["volume_unit"] = state.get("volume_unit")
        extra["last_update"] = {
            "target_date": plan.target_date, "run_id": run_id,
            "source": getattr(source, "name", type(source).__name__),
            "price_mode": result["price_mode"], "added_rows": added,
            "at": now_iso(now), "version": VERSION,
        }
        _write_cache_at(staged_csv, staged_meta, combined, extra, now=now)
        check = _read_cache(staged_csv)
        if _frame_sha_full(check) != _frame_sha_full(combined):
            raise StagedValidationError("%s: 暂存文件回读 sha 不一致" % spec.label)
        new_last = pd.Timestamp(combined["date"].max()).strftime("%Y-%m-%d")
        result.update({
            "status": STATUS_UPDATED,
            "added_rows": added, "new_rows": int(len(combined)),
            "new_sha10": _frame_sha(combined), "new_last": new_last,
            "staged_csv": str(staged_csv), "staged_meta": str(staged_meta),
            "staged_csv_sha256": _file_sha256(staged_csv),
            "new_csv_sha256": _file_sha256(staged_csv),
            "staged_meta_sha256": _file_sha256(staged_meta),
            "data_ref": "%s/%s/%s/%s/%s" % (
                spec.symbol, spec.adjust,
                pd.Timestamp(combined["date"].min()).strftime("%Y-%m-%d"),
                new_last, _frame_sha(combined)),
        })
        return result
    except SourceError as exc:
        status = STATUS_QUARANTINED if exc.error_class == "no_data" else STATUS_FAILED
        result.update({"status": status, "error_class": exc.error_class,
                       "reason": str(exc)[:400],
                       "attempts": list(exc.attempts) or result["attempts"]})
        return result
    except StagedValidationError as exc:
        result.update({"status": STATUS_QUARANTINED,
                       "error_class": "validation",
                       "reason": str(exc)[:400]})
        return result
    except Exception as exc:  # noqa: BLE001 - 单视图异常必须隔离
        result.update({"status": STATUS_FAILED,
                       "error_class": type(exc).__name__,
                       "reason": ("%s: %s" % (type(exc).__name__, str(exc)[:320]))})
        return result


def _journal_entry(result: Mapping[str, Any], state: str) -> Dict[str, Any]:
    keep = ("label", "symbol", "adjust", "csv_path", "meta_path", "status",
            "reason", "error_class", "added_rows", "old_rows", "new_rows",
            "old_csv_sha256", "new_csv_sha256", "old_meta_sha256",
            "staged_csv", "staged_meta", "volume_unit", "data_ref",
            "old_last", "new_last")
    entry = {k: result.get(k) for k in keep}
    entry["state"] = state
    entry["staged_csv_sha256"] = result.get("staged_csv_sha256")
    entry["staged_meta_sha256"] = result.get("staged_meta_sha256")
    return entry


def _snapshot_dir(paths: Paths, run_id: str, label: str) -> Path:
    return Path(paths.snapshot_dir) / run_id / label.replace("/", "_")


def _restore_from_snapshot(snapshot_dir: Path, csv_path: Path, meta_path: Path) -> None:
    snap = Path(snapshot_dir)
    csv_bytes = (snap / "csv.bak").read_bytes() if (snap / "csv.bak").is_file() else None
    meta_bytes = (snap / "meta.bak").read_bytes() if (snap / "meta.bak").is_file() else None
    if csv_bytes is None:
        raise UpdateError("快照 %s 缺 csv.bak，无法恢复 %s" % (snap, csv_path))
    _restore_file(csv_path, csv_bytes)
    _restore_file(meta_path, meta_bytes)


def _restore_entry(paths: Paths, entry: Mapping[str, Any]) -> Tuple[str, str]:
    """按快照恢复一个视图，返回 (outcome, message)。

    outcome: restored / already_old / missing_snapshot / refused / error。
    以磁盘 sha256 判定“这一笔是不是本 run 写的”，避免误覆盖第三方写入。
    """
    snap = Path(str(entry.get("snapshot_dir") or ""))
    csv_path = Path(str(entry.get("csv_path") or ""))
    meta_path = Path(str(entry.get("meta_path") or ""))
    if not snap.is_dir() or not (snap / "csv.bak").is_file():
        return "missing_snapshot", "快照缺失（%s），保留现场待人工处理" % snap
    current = _file_sha256(csv_path)
    if entry.get("new_csv_sha256") and current == entry.get("new_csv_sha256"):
        try:
            with cache_guard.symbol_lock(str(entry.get("symbol") or "unknown"),
                                        timeout=5.0, cache_dir=paths.cache_dir):
                _restore_from_snapshot(snap, csv_path, meta_path)
        except Exception as exc:  # noqa: BLE001 - 恢复失败要报出来，不吞
            return "error", "恢复失败：%s: %s" % (type(exc).__name__, str(exc)[:200])
        return "restored", ""
    if current == entry.get("old_csv_sha256") or current is None:
        return "already_old", ""
    return "refused", ("磁盘内容既不是本次写入也不是原始版本（%s），未覆盖"
                       % str(current)[:12])


def _commit_view(paths: Paths, run_id: str, result: Dict[str, Any],
                 journal: Dict[str, Any], *, now: datetime) -> None:
    """快照 + 锁内两次原子 replace；失败即按快照恢复该视图。"""
    label = result["label"]
    csv_path = Path(result["csv_path"])
    meta_path = Path(result["meta_path"])
    snap = _snapshot_dir(paths, run_id, label)
    entry = journal["entries"][label]
    with cache_guard.symbol_lock(result["symbol"], timeout=5.0, cache_dir=paths.cache_dir):
        current = _file_sha256(csv_path)
        if current != entry.get("old_csv_sha256"):
            raise ConcurrentChange(
                "%s: 计划后缓存被改动（sha256 %s -> %s）；本次不覆盖"
                % (label, str(entry.get("old_csv_sha256"))[:12], str(current)[:12]))
        snap.mkdir(parents=True, exist_ok=True)
        shutil.copy2(csv_path, snap / "csv.bak")
        if meta_path.is_file():
            shutil.copy2(meta_path, snap / "meta.bak")
        _write_json_atomic(snap / "manifest.json", {
            "run_id": run_id, "label": label, "symbol": result["symbol"],
            "adjust": result["adjust"],
            "old_csv_sha256": entry.get("old_csv_sha256"),
            "old_meta_sha256": entry.get("old_meta_sha256"),
            "new_csv_sha256": entry.get("new_csv_sha256"),
            "added_rows": entry.get("added_rows"),
            "target_date": result.get("target_date"),
            "created_at": now_iso(now), "version": VERSION,
        })
        entry["snapshot_dir"] = str(snap)
        journal["status"] = "committing"
        _write_journal(paths, run_id, journal)
        try:
            os.replace(result["staged_csv"], csv_path)
            os.replace(result["staged_meta"], meta_path)
            written = _file_sha256(csv_path)
            if entry.get("new_csv_sha256") and written != entry["new_csv_sha256"]:
                raise StagedValidationError("%s: 提交后 sha256 与暂存不一致" % label)
        except Exception:
            _restore_from_snapshot(snap, csv_path, meta_path)
            entry["state"] = "aborted"
            journal["entries"][label] = entry
            raise
        entry["state"] = "committed"
        journal["entries"][label] = entry
        _write_journal(paths, run_id, journal)
    result["committed"] = True
    result["snapshot_dir"] = str(snap)


# ---------------------------------------------------------------------------
# recovery / rollback / verify / status
# ---------------------------------------------------------------------------
_TERMINAL = ("committed", "cancelled", "rolled_back", "rolled_back_by_recovery")


def recover(paths: Paths, *, allow_production: bool = False,
            now: Optional[datetime] = None) -> Dict[str, Any]:
    """把所有未终结的 run 回滚掉（幂等）；run_plan 启动时自动调用。"""
    _assert_writable(paths, allow_production)
    out: Dict[str, Any] = {"checked": 0, "recovered_runs": [],
                           "restored_views": 0, "errors": [], "cleaned": []}
    runs_dir = Path(paths.runs_dir)
    if not runs_dir.is_dir():
        return out
    for journal_path in sorted(runs_dir.glob("*/journal.json")):
        journal = _read_json(journal_path)
        out["checked"] += 1
        if not journal:
            out["errors"].append({"journal": str(journal_path), "error": "journal 不可解析"})
            continue
        run_id = str(journal.get("run_id") or journal_path.parent.name)
        if str(journal.get("status")) in _TERMINAL:
            _cleanup_staging(paths, run_id, out)
            continue
        restored = 0
        for label, entry in (journal.get("entries") or {}).items():
            if not isinstance(entry, dict):
                continue
            if entry.get("state") in ("rolled_back", "rolled_back_by_recovery", "aborted"):
                continue
            if not entry.get("snapshot_dir") and entry.get("state") != "committed":
                continue
            outcome, message = _restore_entry(paths, entry)
            if outcome == "restored":
                entry["state"] = "rolled_back_by_recovery"
                restored += 1
            elif outcome == "already_old":
                entry["state"] = "rolled_back_by_recovery"
            elif outcome == "missing_snapshot":
                if entry.get("state") == "committed":
                    out["errors"].append({"run_id": run_id, "label": label,
                                          "error": message or "快照缺失"})
            else:
                out["errors"].append({"run_id": run_id, "label": label,
                                      "error": message})
        journal["status"] = "rolled_back_by_recovery"
        journal["recovered_at"] = now_iso(now)
        journal["recovered_views"] = restored
        _write_journal(paths, run_id, journal)
        _cleanup_staging(paths, run_id, out)
        out["recovered_runs"].append(run_id)
        out["restored_views"] += restored
    return out


def _cleanup_staging(paths: Paths, run_id: str, out: Dict[str, Any]) -> None:
    stage = Path(paths.staging_dir) / run_id
    if stage.is_dir():
        shutil.rmtree(stage, ignore_errors=True)
        out["cleaned"].append(str(stage))


def run_status(paths: Paths, run_id: str) -> Dict[str, Any]:
    """只读查询一个 run 的持久状态（进程已退出也能查）。"""
    journal_path = _journal_path(paths, run_id)
    journal = _read_json(journal_path)
    if not journal:
        raise UpdateError("找不到 run %s 的 journal：%s" % (run_id, journal_path))
    entries = journal.get("entries") or {}
    committed = [label for label, e in entries.items()
                 if isinstance(e, dict) and e.get("state") == "committed"]
    return {
        "run_id": journal.get("run_id") or run_id,
        "status": journal.get("status"),
        "started_at": journal.get("started_at"),
        "finished_at": journal.get("finished_at"),
        "target_date": journal.get("target_date"),
        "mode": journal.get("mode"),
        "data_dir": journal.get("data_dir"),
        "counts": journal.get("counts") or {},
        "committed": committed,
        "cancelled_at": journal.get("cancelled_at"),
        "journal_path": str(journal_path),
        "report_files": journal.get("report_files") or [],
        "views": [{"label": label, "status": (e or {}).get("status"),
                   "state": (e or {}).get("state"),
                   "added_rows": (e or {}).get("added_rows"),
                   "reason": (e or {}).get("reason")}
                  for label, e in entries.items()],
    }


def list_runs(paths: Paths, *, limit: int = 50) -> List[Dict[str, Any]]:
    runs_dir = Path(paths.runs_dir)
    if not runs_dir.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for journal_path in runs_dir.glob("*/journal.json"):
        journal = _read_json(journal_path)
        if not journal:
            continue
        rows.append({
            "run_id": journal.get("run_id") or journal_path.parent.name,
            "status": journal.get("status"),
            "started_at": journal.get("started_at"),
            "finished_at": journal.get("finished_at"),
            "target_date": journal.get("target_date"),
            "mode": journal.get("mode"),
            "counts": journal.get("counts") or {},
            "committed": sum(1 for e in (journal.get("entries") or {}).values()
                             if isinstance(e, dict) and e.get("state") == "committed"),
        })
    rows.sort(key=lambda r: str(r.get("started_at") or ""), reverse=True)
    return rows[:limit]


def verify_run(paths: Paths, run_id: str) -> Dict[str, Any]:
    """校验 run 声称写入的内容是否仍在磁盘上（只读）。"""
    journal = _read_json(_journal_path(paths, run_id))
    if not journal:
        raise UpdateError("找不到 run %s 的 journal" % run_id)
    report: Dict[str, Any] = {"run_id": run_id, "status": journal.get("status"),
                              "ok": True, "views": [], "mismatches": []}
    for label, entry in (journal.get("entries") or {}).items():
        if not isinstance(entry, dict) or entry.get("state") != "committed":
            continue
        csv_path = Path(str(entry.get("csv_path") or ""))
        current = _file_sha256(csv_path)
        expected = entry.get("new_csv_sha256")
        ok = bool(expected) and current == expected
        item = {"label": label, "ok": ok,
                "expected_sha256": expected, "current_sha256": current,
                "snapshot_dir": entry.get("snapshot_dir")}
        report["views"].append(item)
        if not ok:
            report["ok"] = False
            report["mismatches"].append(item)
    return report


def rollback_run(paths: Paths, run_id: str, *, allow_production: bool = False,
                 now: Optional[datetime] = None) -> Dict[str, Any]:
    """反向恢复一个已提交/已取消的 run；磁盘被第三方改过的视图默认拒绝覆盖。"""
    _assert_writable(paths, allow_production)
    journal_path = _journal_path(paths, run_id)
    journal = _read_json(journal_path)
    if not journal:
        raise UpdateError("找不到 run %s 的 journal" % run_id)
    status = str(journal.get("status"))
    if status in ("staging", "committing"):
        raise UpdateError(
            "run %s 仍是 %s（未终结）；请先 recover() 或检查相关进程，"
            "不要在有活跃提交时回滚" % (run_id, status))
    out: Dict[str, Any] = {"run_id": run_id, "restored": [], "refused": [],
                           "errors": [], "journal_path": str(journal_path)}
    for label, entry in (journal.get("entries") or {}).items():
        if not isinstance(entry, dict) or entry.get("state") != "committed":
            continue
        csv_path = Path(str(entry.get("csv_path") or ""))
        meta_path = Path(str(entry.get("meta_path") or ""))
        snap = Path(str(entry.get("snapshot_dir") or ""))
        if not snap.is_dir() or not (snap / "csv.bak").is_file():
            out["errors"].append({"label": label, "error": "快照缺失，无法回滚"})
            continue
        current = _file_sha256(csv_path)
        if entry.get("new_csv_sha256") and current != entry.get("new_csv_sha256")                 and current is not None:
            out["refused"].append({"label": label,
                                   "error": "磁盘内容已不是本 run 写入的版本，拒绝覆盖",
                                   "current_sha256": current})
            continue
        try:
            with cache_guard.symbol_lock(str(entry.get("symbol") or "unknown"),
                                        timeout=5.0, cache_dir=paths.cache_dir):
                _restore_from_snapshot(snap, csv_path, meta_path)
        except Exception as exc:  # noqa: BLE001
            out["errors"].append({"label": label, "error": "%s: %s"
                                  % (type(exc).__name__, str(exc)[:200])})
            continue
        entry["state"] = "rolled_back"
        out["restored"].append(label)
    journal["status"] = "rolled_back"
    journal["rolled_back_at"] = now_iso(now)
    journal["rolled_back_views"] = out["restored"]
    _write_journal(paths, run_id, journal)
    _cleanup_staging(paths, run_id, {"cleaned": []})
    return out


def prune_snapshots(paths: Paths, keep: int = DEFAULT_SNAPSHOT_KEEP) -> Dict[str, Any]:
    """只保留最近 keep 个 run 的快照目录（keep<=0 表示全留）。"""
    out: Dict[str, Any] = {"kept": [], "removed": [], "keep": keep}
    root = Path(paths.snapshot_dir)
    if not root.is_dir():
        return out
    runs = sorted([p for p in root.iterdir() if p.is_dir()],
                  key=lambda p: p.stat().st_mtime, reverse=True)
    if keep and keep > 0:
        for stale in runs[keep:]:
            shutil.rmtree(stale, ignore_errors=True)
            out["removed"].append(stale.name)
        out["kept"] = [p.name for p in runs[:keep]]
    else:
        out["kept"] = [p.name for p in runs]
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _count_statuses(results: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {
        STATUS_UPDATED: 0, STATUS_ALREADY_LATEST: 0, STATUS_INCOMPLETE: 0,
        STATUS_QUARANTINED: 0, STATUS_FAILED: 0, STATUS_SKIPPED: 0,
    }
    for res in results:
        key = str(res.get("status"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _render_markdown(report: Mapping[str, Any]) -> str:
    counts = report.get("counts") or {}
    lines: List[str] = []
    lines.append("# V8.4 数据更新报告 %s" % report.get("run_id"))
    lines.append("")
    lines.append("- 状态：**%s**" % report.get("status"))
    lines.append("- 范围：%s" % report.get("scope_label"))
    lines.append("- 目标日：%s（来源 %s，cutoff %s）"
                 % (report.get("target_date"), report.get("target_source"), report.get("cutoff")))
    lines.append("- 数据源：%s" % report.get("source"))
    lines.append("- 数据目录（隔离）：%s" % report.get("data_dir"))
    lines.append("- 开始/结束：%s / %s（耗时 %.1fs）"
                 % (report.get("started_at"), report.get("finished_at"),
                    float(report.get("elapsed_seconds") or 0.0)))
    if report.get("cancelled_at"):
        lines.append("- **取消点：%s**；已提交视图：%s"
                     % (report["cancelled_at"],
                        ", ".join(report.get("committed_views") or []) or "无"))
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    lines.append("| 状态 | 视图数 |")
    lines.append("| --- | --- |")
    for key in (STATUS_UPDATED, STATUS_ALREADY_LATEST, STATUS_INCOMPLETE,
                STATUS_QUARANTINED, STATUS_FAILED, STATUS_SKIPPED):
        lines.append("| %s | %d |" % (key, int(counts.get(key, 0))))
    lines.append("| 新增行合计 | %d |" % int(report.get("added_rows") or 0))
    lines.append("")
    lines.append("## 逐视图")
    lines.append("")
    lines.append("| 视图 | 状态 | 新增行 | 末根 | 说明 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for res in report.get("views") or []:
        reason = str(res.get("reason") or "")
        reason = reason.replace("|", "\\|")[:120]
        lines.append("| %s | %s | %s | %s -> %s | %s |"
                     % (res.get("label"), res.get("status"),
                        res.get("added_rows"),
                        res.get("old_last") or "-", res.get("new_last") or res.get("old_last") or "-",
                        reason))
    skipped = report.get("skipped") or []
    if skipped:
        lines.append("")
        lines.append("## 计划期跳过（未参与本次更新）")
        lines.append("")
        for item in skipped:
            lines.append("- %s：%s" % (item.get("label"), item.get("skip_reason")))
    notes = report.get("notes") or []
    if notes:
        lines.append("")
        lines.append("## 备注")
        lines.append("")
        for note in notes:
            lines.append("- %s" % note)
    effects = report.get("persistent_side_effects") or {}
    lines.append("")
    lines.append("## 持久副作用（可追踪）")
    lines.append("")
    lines.append("- journal：%s" % effects.get("journal"))
    lines.append("- 快照目录：%s" % effects.get("snapshot_dir"))
    lines.append("- 已写入缓存的视图：%s"
                 % (", ".join(effects.get("cache_writes") or []) or "无"))
    for path in effects.get("report_files") or []:
        lines.append("- 报告文件：%s" % path)
    recovery = report.get("recovery") or {}
    if recovery.get("recovered_runs"):
        lines.append("")
        lines.append("## 启动时崩溃恢复")
        lines.append("")
        for run_id in recovery["recovered_runs"]:
            lines.append("- 回滚未完成 run：%s" % run_id)
        if recovery.get("errors"):
            lines.append("- 恢复异常：%s" % recovery["errors"])
    lines.append("")
    lines.append("## 复现命令")
    lines.append("")
    lines.append("    python -X utf8 scripts/data_admin_v84.py run --data-dir <隔离副本> "
                 "--mode %s --target %s" % (report.get("mode"), report.get("target_date")))
    lines.append("")
    lines.append("回滚：python -X utf8 scripts/data_admin_v84.py rollback --data-dir <隔离副本> "
                 "--run-id %s" % report.get("run_id"))
    lines.append("")
    return "\n".join(lines)


def _write_report(paths: Paths, report: Dict[str, Any],
                  *, now: Optional[datetime] = None) -> List[str]:
    out_dir = Path(paths.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / ("DATA_UPDATE_V84_%s.json" % stamp)
    md_path = out_dir / ("DATA_UPDATE_V84_%s.md" % stamp)
    _write_json_atomic(json_path, report)
    md_text = _render_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    written = [str(json_path), str(md_path)]
    for name, text in (("DATA_UPDATE_V84_LATEST.json", None),
                       ("DATA_UPDATE_V84_LATEST.md", md_text)):
        latest = out_dir / name
        if text is None:
            _write_json_atomic(latest, report)
        else:
            latest.write_text(text, encoding="utf-8")
        written.append(str(latest))
    return written


# ---------------------------------------------------------------------------
# run_plan
# ---------------------------------------------------------------------------
class BoundaryGate:
    """最小提交边界门：进入即写标记，退出写关闭时间；实现 commit_boundary()。

    生产接入时换成自己的 JournalGate / 审批门即可，引擎不依赖具体实现。
    """

    def __init__(self, path: str, meta: Optional[Mapping[str, Any]] = None) -> None:
        self.path = Path(path)
        self.meta = dict(meta or {})
        self.record: Dict[str, Any] = {"pid": os.getpid()}

    def __enter__(self) -> "BoundaryGate":
        self.record["opened_at"] = now_iso()
        self.record["boundary_at"] = now_iso()
        self._flush()
        return self

    def commit_boundary(self) -> None:
        """兼容显式调用；与 __enter__ 等价（幂等，不重复记时间）。"""
        self.record.setdefault("boundary_at", now_iso())
        self._flush()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.record["closed_at"] = now_iso()
        self.record["error"] = (None if exc is None
                                else "%s: %s" % (exc_type.__name__, str(exc)[:200]))
        self._flush()
        return False

    def _flush(self) -> None:
        payload = dict(self.meta, **self.record)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass


def boundary_gate(path: str,
                  meta: Optional[Mapping[str, Any]] = None) -> Callable[[], "BoundaryGate"]:
    """返回零参工厂，可直接传给 run_plan(commit_context=...)。"""
    return lambda: BoundaryGate(path, meta)


def _is_cancelled(cancel_check: Optional[Callable[[], bool]],
                  notes: List[str]) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception as exc:  # noqa: BLE001 - 取消信号坏了不能阻断更新
        notes.append("cancel_check 抛异常，按未取消处理：%s: %s"
                     % (type(exc).__name__, str(exc)[:120]))
        return False


def _cancelled_result(spec: ViewSpec, reason: str) -> Dict[str, Any]:
    return {"label": spec.label, "symbol": spec.symbol, "adjust": spec.adjust,
            "csv_path": str(spec.csv_path), "meta_path": str(spec.meta_path),
            "status": STATUS_SKIPPED, "reason": reason, "error_class": "cancelled",
            "added_rows": 0, "committed": False}


def _sync_entry(journal: Dict[str, Any], result: Mapping[str, Any],
                default_state: str) -> None:
    label = str(result.get("label"))
    entry = journal["entries"].get(label) or _journal_entry(result, default_state)
    entry.update({k: result.get(k) for k in
                  ("status", "reason", "error_class", "added_rows",
                   "new_last", "new_csv_sha256") if k in result})
    if not entry.get("state") or entry.get("state") in ("staged", "none"):
        entry["state"] = default_state
    journal["entries"][label] = entry


def run_plan(paths: Paths, plan: Optional[Plan] = None, *,
             mode: str = "watchlist",
             symbols: Optional[Sequence[str]] = None,
             target: Optional[str] = None,
             source: Optional[Any] = None,
             retry: Optional[RetryPolicy] = None,
             cancel_check: Optional[Callable[[], bool]] = None,
             commit_context: Optional[Callable[[], Any]] = None,
             progress: Optional[Callable[[int, int, str, str], None]] = None,
             now: Optional[datetime] = None,
             calendar: Optional[Callable[[str, str], Optional[str]]] = None,
             write_report: bool = True,
             keep_snapshots: int = DEFAULT_SNAPSHOT_KEEP,
             allow_production: bool = False,
             recover_on_start: bool = True) -> Dict[str, Any]:
    """执行一次增量更新。永不因单个视图失败而中断；返回值即可交付报告。"""
    started = now or datetime.now()
    retry = retry or RetryPolicy()
    source = source if source is not None else NullSource()
    _assert_writable(paths, allow_production)
    notes: List[str] = []
    recovery = recover(paths, allow_production=allow_production, now=started) \
        if recover_on_start else {"checked": 0, "recovered_runs": [], "restored_views": 0,
                                  "errors": [], "cleaned": []}
    if recovery.get("recovered_runs"):
        notes.append("启动时回滚了 %d 个未完成 run：%s"
                     % (len(recovery["recovered_runs"]), ", ".join(recovery["recovered_runs"])))
    if recovery.get("errors"):
        notes.append("崩溃恢复存在异常：%s" % (recovery["errors"],))

    if plan is None:
        plan = build_plan(paths, mode=mode, symbols=symbols, target=target,
                          now=started, calendar=calendar)
    run_id = _new_run_id(started, plan)
    journal: Dict[str, Any] = {
        "schema": SCHEMA, "version": VERSION, "run_id": run_id,
        "plan_id": plan.plan_id, "status": "staging",
        "started_at": now_iso(started), "finished_at": None,
        "mode": plan.mode, "scope_label": plan.scope_label,
        "target_date": plan.target_date, "target_source": plan.target_source,
        "cutoff": plan.cutoff, "data_dir": str(paths.data_dir),
        "source": getattr(source, "name", type(source).__name__),
        "cancelled_at": None, "entries": {}, "counts": {}, "fatal": None,
        "report_files": [],
    }
    results: List[Dict[str, Any]] = []
    committed_labels: List[str] = []
    cancelled_at: Optional[str] = None
    fatal: Optional[str] = None
    lock = None
    try:
        lock = cache_guard.symbol_lock(RUN_LOCK_NAME, timeout=0.2,
                                       cache_dir=paths.cache_dir)
        lock.__enter__()
    except cache_guard.CacheBusyError as exc:
        raise UpdateBusy("另一个 V8.4 更新持有整批锁（%s）；请稍后重试" % exc) from exc
    try:
        _write_journal(paths, run_id, journal)
        pairs = list(zip(plan.views, plan.states))
        stop_at = len(pairs)
        for idx, (spec, state) in enumerate(pairs, 1):
            if _is_cancelled(cancel_check, notes):
                cancelled_at = "stage"
                stop_at = idx - 1
                break
            result = _stage_view(paths, run_id, spec, state, plan,
                                 source=source, retry=retry, now=started)
            results.append(result)
            _sync_entry(journal, result,
                        "staged" if result["status"] == STATUS_UPDATED else "none")
            _write_journal(paths, run_id, journal)
            if progress is not None:
                try:
                    progress(idx, len(pairs), result["label"], result["status"])
                except Exception as exc:  # noqa: BLE001 - 进度回调不能破坏更新
                    notes.append("progress 回调异常：%s" % str(exc)[:120])
        for spec, _state in pairs[stop_at:]:
            results.append(_cancelled_result(spec, "取消于暂存边界，未抓取"))

        boundary: Dict[str, Any] = {"invoked": False, "entered": False,
                                    "at": None, "error": None,
                                    "committed": [], "committed_after_error": 0}

        def _commit_all(check_cancel: bool) -> None:
            nonlocal cancelled_at
            for result in results:
                if result.get("status") != STATUS_UPDATED:
                    continue
                if check_cancel and _is_cancelled(cancel_check, notes):
                    cancelled_at = "commit"
                    break
                try:
                    _commit_view(paths, run_id, result, journal, now=started)
                    committed_labels.append(result["label"])
                except ConcurrentChange as exc:
                    result.update({"status": STATUS_QUARANTINED,
                                   "error_class": "concurrent_change",
                                   "reason": str(exc)[:300]})
                except Exception as exc:  # noqa: BLE001 - 提交失败不能中断整批
                    result.update({"status": STATUS_FAILED,
                                   "error_class": type(exc).__name__,
                                   "reason": ("%s: %s" % (type(exc).__name__,
                                                          str(exc)[:300]))})
                entry = journal["entries"].get(result["label"]) or {}
                entry.update({"status": result.get("status"),
                              "reason": result.get("reason"),
                              "error_class": result.get("error_class"),
                              "added_rows": result.get("added_rows"),
                              "new_csv_sha256": result.get("new_csv_sha256")})
                if entry.get("state") not in ("committed", "aborted"):
                    entry["state"] = "failed"
                journal["entries"][result["label"]] = entry
                _write_journal(paths, run_id, journal)

        if cancelled_at is None and _is_cancelled(cancel_check, notes):
            cancelled_at = "commit"
        staged_any = any(r.get("status") == STATUS_UPDATED for r in results)
        if cancelled_at is None and (commit_context is None or not staged_any):
            _commit_all(True)
        elif cancelled_at is None:
            if True:
                boundary["invoked"] = True
                manager = None
                try:
                    manager = commit_context()
                except Exception as exc:  # noqa: BLE001 - 边界建不起来就一个字节都不替换
                    boundary["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                    fatal = "commit_context 创建失败，未替换任何缓存：%s" % boundary["error"]
                    notes.append(fatal)
                if manager is not None:
                    try:
                        with manager:
                            # 边界由 manager 自己在 __enter__ 完成；引擎不再回调 hook，
                            # 避免和 WorkerContext / JournalGate 双重记账。
                            boundary["entered"] = True
                            boundary["at"] = now_iso()
                            _commit_all(False)
                    except Exception as exc:  # noqa: BLE001 - 区分“已写入部分 / 什么都没写”
                        boundary["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                        notes.append("commit_boundary 异常：%s" % boundary["error"])
                        boundary["committed_after_error"] = len(committed_labels)
                        if committed_labels:
                            fatal = ("提交边界异常，已有 %d 个视图落盘且未自动回滚"
                                     "（可用 rollback_run 撤销）：%s"
                                     % (len(committed_labels), boundary["error"]))
                        else:
                            fatal = "提交边界异常，未替换任何缓存：%s" % boundary["error"]
        boundary["committed"] = list(committed_labels)
        for result in results:
            if result.get("status") == STATUS_UPDATED and not result.get("committed"):
                for key in ("staged_csv", "staged_meta"):
                    target_path = result.get(key)
                    if target_path and Path(target_path).exists():
                        try:
                            Path(target_path).unlink()
                        except OSError:
                            pass
    except Exception as exc:  # noqa: BLE001 - 未预期异常也要留痕并尝试回滚
        fatal = "%s: %s" % (type(exc).__name__, str(exc)[:400])
        notes.append("未预期异常：%s" % fatal)
        for label in reversed(committed_labels):
            entry = journal["entries"].get(label) or {}
            snap = Path(str(entry.get("snapshot_dir") or ""))
            try:
                if snap.is_dir():
                    _restore_from_snapshot(snap, Path(str(entry.get("csv_path"))),
                                           Path(str(entry.get("meta_path"))))
                    entry["state"] = "rolled_back_by_recovery"
            except Exception:  # noqa: BLE001 - 尽力而为
                entry["state"] = "restore_failed"
            journal["entries"][label] = entry
    finally:
        if lock is not None:
            try:
                lock.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        try:
            prune_summary = prune_snapshots(paths, keep_snapshots)
        except Exception:  # noqa: BLE001
            prune_summary = {"kept": [], "removed": [], "keep": keep_snapshots}
        _cleanup_staging(paths, run_id, {"cleaned": []})

    counts = _count_statuses(results)
    added_total = sum(int(r.get("added_rows") or 0) for r in results)
    if fatal:
        status = "failed"
    elif cancelled_at:
        status = "cancelled"
    elif (counts.get(STATUS_FAILED) or counts.get(STATUS_QUARANTINED)
          or counts.get(STATUS_INCOMPLETE)):
        status = "partial"
    else:
        status = "committed"
    journal["commit_boundary"] = boundary
    journal["status"] = status
    journal["finished_at"] = now_iso()
    journal["cancelled_at"] = cancelled_at
    journal["counts"] = dict(counts, added_rows=added_total,
                             views=len(results), committed=len(committed_labels))
    _write_journal(paths, run_id, journal)

    report: Dict[str, Any] = {
        "schema": SCHEMA, "version": VERSION,
        "run_id": run_id, "plan_id": plan.plan_id,
        "status": status, "fatal": fatal,
        "started_at": now_iso(started), "finished_at": journal["finished_at"],
        "mode": plan.mode, "scope_label": plan.scope_label,
        "target_date": plan.target_date, "target_source": plan.target_source,
        "cutoff": plan.cutoff, "data_dir": str(paths.data_dir),
        "paths": paths.to_dict(),
        "source": journal["source"],
        "counts": counts, "added_rows": added_total,
        "cancelled_at": cancelled_at, "committed_views": committed_labels,
        "commit_boundary": boundary,
        "views": results, "skipped": list(plan.skipped),
        "notes": notes + list(plan.notes),
        "recovery": recovery, "retry": retry.to_dict(),
        "prune": prune_summary,
        "journal": str(_journal_path(paths, run_id)),
        "report_files": [],
        "elapsed_seconds": round((datetime.now() - started).total_seconds(), 2)
        if isinstance(started, datetime) else None,
    }
    if write_report:
        files = _write_report(paths, report)
        report["report_files"] = files
        journal["report_files"] = files
        _write_journal(paths, run_id, journal)
    report["persistent_side_effects"] = {
        "journal": str(_journal_path(paths, run_id)),
        "snapshot_dir": str(Path(paths.snapshot_dir) / run_id),
        "cache_writes": list(committed_labels),
        "report_files": list(report.get("report_files") or []),
        "run_status_available": True,
    }
    return report
