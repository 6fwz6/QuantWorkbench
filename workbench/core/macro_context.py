"""Concurrent macro-context orchestration (V6.4.0 task B).

The old flow ran overseas -> futures -> commodities -> domestic in one
serial chain, which could take several minutes and gave the UI no progress.
This module fans the four independent groups out to a ThreadPoolExecutor,
records per-task status/elapsed time, and commits one atomic JSON document
when every task has settled.

Failures are data, not exceptions: a task failure becomes an explicit Chinese
reason in the status panel and never prevents the other three groups from being
written.  The output keeps the legacy macro snapshot keys so the existing
read-only panels keep working unchanged.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from . import data, macro_scraper, page_cache

CONTEXT_SCHEMA = "macro.context.v1"
TASKS = (
    ("overseas", "外盘"),
    ("futures", "期货基差"),
    ("commodities", "大宗商品"),
    ("macro", "宏观"),
)
TASK_LABELS = dict(TASKS)


def _now(now: Optional[datetime] = None) -> datetime:
    return now if isinstance(now, datetime) else datetime.now()


def _available(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if "available" in value:
        return bool(value.get("available"))
    items = value.get("items")
    if isinstance(items, Mapping):
        return any(isinstance(item, Mapping) and item.get("ok") for item in items.values())
    if isinstance(items, list):
        return any(isinstance(item, Mapping) and (item.get("available") or item.get("ok")) for item in items)
    return bool(value.get("ok_count"))


def _error_text(exc: BaseException) -> str:
    text = "%s: %s" % (type(exc).__name__, exc)
    return text[:240]


def _run_task(key: str, module: Any, now: datetime) -> Dict[str, Any]:
    """Execute one macro group; never raises."""
    started = time.perf_counter()
    try:
        if key == "overseas":
            result = module.fetch_macro_snapshot(now=now)
        elif key == "futures":
            result = module.fetch_index_futures(now=now)
        elif key == "commodities":
            result = module.fetch_commodity_matrix(now=now)
        elif key == "macro":
            # Domestic and overseas macro are independent; run them side by side
            # so one slow upstream cannot consume the whole task budget.
            pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="macro-part")
            futures = {
                pool.submit(module.fetch_domestic_macro, now=now): "domestic",
                pool.submit(module.fetch_global_macro, now=now): "global",
            }
            # V6.10.5: AkShare LPR needs ~6s after Eastmoney; 10s raced it
            # under concurrent macro/global load and silently dropped LPR/社融.
            done, pending = wait(futures, timeout=25.0)
            parts: Dict[str, Any] = {}
            for future in done:
                name = futures[future]
                try:
                    parts[name] = future.result()
                except Exception as exc:  # noqa: BLE001 - degrade per section
                    parts[name] = {"available": False, "reason": _error_text(exc)}
            for future in pending:
                parts[futures[future]] = {
                    "available": False,
                    "reason": "子任务超时（>10s）未返回",
                }
            pool.shutdown(wait=False, cancel_futures=True)
            result = {
                "domestic": parts.get("domestic") or {"available": False, "reason": "国内宏观暂缺"},
                "global": parts.get("global") or {"available": False, "reason": "全球宏观暂缺"},
            }
        else:
            raise ValueError("未知宏观任务：%s" % key)
        available = _available(result)
        if key == "macro":
            available = bool(
                _available((result or {}).get("domestic"))
                or _available((result or {}).get("global"))
            )
        error = ""
        if not available and isinstance(result, Mapping):
            error = str(result.get("reason") or result.get("summary") or "数据源未返回可用数据")
        source_label = ""
        degraded = False
        cache_generated_at = ""
        if key == "macro" and isinstance(result, Mapping):
            for part in ("domestic", "global"):
                section = result.get(part)
                if isinstance(section, Mapping) and section.get("available"):
                    source_label = str(section.get("source_label") or source_label)
                    degraded = bool(degraded or section.get("degraded"))
                    cache_generated_at = str(section.get("cache_generated_at") or cache_generated_at)
        elif isinstance(result, Mapping) and (available or result.get("degraded")):
            source_label = str(result.get("source_label") or "")
            degraded = bool(result.get("degraded"))
            cache_generated_at = str(result.get("cache_generated_at") or "")
        return {
            "key": key,
            "label": TASK_LABELS.get(key, key),
            "ok": bool(available),
            "available": bool(available),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "error": error[:240],
            "source_label": source_label,
            "degraded": degraded,
            "cache_generated_at": cache_generated_at,
            "result": result,
        }
    except Exception as exc:  # noqa: BLE001 - task isolation is the point
        return {
            "key": key,
            "label": TASK_LABELS.get(key, key),
            "ok": False,
            "available": False,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "error": _error_text(exc),
            "result": None,
        }


def _fallback_snapshot(now: datetime) -> Dict[str, Any]:
    """Minimal schema-valid snapshot used when the overseas task fails."""
    return {
        "schema": getattr(macro_scraper, "SCHEMA_VERSION", "macro.auto.v1"),
        "fetched_at": _now(now).isoformat(timespec="seconds"),
        "items": {},
        "errors": [],
        "ok_count": 0,
        "fail_count": 0,
        "futures_basis": {"available": False, "reason": "期货基差暂缺"},
        "commodity_aluminum": {"available": False, "reason": "沪铝数据暂缺"},
        "commodity_matrix": {
            "available": False,
            "as_of": "",
            "items": [],
            "count": 0,
            "ok_count": 0,
            "fail_count": 0,
            "summary": "",
            "reason": "大宗商品暂缺",
            "errors": [],
            "source": "",
            "generated_at": _now(now).isoformat(timespec="seconds"),
        },
        "domestic_macro": {"available": False, "reason": "国内宏观暂缺", "items": []},
        "global_macro": {"available": False, "reason": "全球宏观暂缺", "items": []},
    }


def _trade_date(now: datetime) -> str:
    try:
        return str(data.get_latest_trade_date() or "")[:10]
    except Exception:
        return _now(now).date().isoformat()


def _cache_stamp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text[:16].replace("T", " ")


def format_task_line(task: Mapping[str, Any]) -> str:
    elapsed = task.get("elapsed_seconds")
    try:
        cost = "%.1fs" % float(elapsed)
    except (TypeError, ValueError):
        cost = "—"
    label = task.get("label") or task.get("key")
    source = str(task.get("source_label") or "")
    degraded = bool(task.get("degraded"))
    stamp = _cache_stamp(task.get("cache_generated_at"))
    if task.get("ok"):
        suffix = "（源：%s，耗时 %s）" % (source, cost) if source else "（耗时 %s）" % cost
        return "✅ %s：成功%s" % (label, suffix)
    reason = str(task.get("error") or "失败")
    if degraded or source:
        detail = "源：%s" % (source or "本地缓存")
        if stamp:
            detail += "，抓取于 %s" % stamp
        if reason:
            detail += "，%s" % reason
        icon = "⚠️" if degraded else "❌"
        return "%s %s：超时降级（%s）" % (icon, label, detail)
    return "❌ %s：失败（%s）" % (label, reason)


def task_lines(payload: Optional[Mapping[str, Any]]) -> list:
    if not isinstance(payload, Mapping):
        return []
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping):
        return []
    lines = []
    for key, _ in TASKS:
        task = tasks.get(key)
        if isinstance(task, Mapping):
            lines.append(format_task_line(task))
    return lines


def build_macro_context(
    *,
    now: Optional[datetime] = None,
    module: Any = None,
    max_workers: int = 4,
    progress: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    directory: Optional[Path] = None,
    write_legacy: bool = True,
    timeout_seconds: float = 60.0,
    per_task_timeout_seconds: float = 35.0,
) -> Dict[str, Any]:
    """Run all macro groups concurrently and atomically persist the context.

    A hung upstream must never freeze the page.  After ``timeout_seconds`` the
    still-running groups are recorded as explicit failures; the executor is
    shut down without waiting for those daemon workers.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    mod = module or macro_scraper
    moment = _now(now)
    results: Dict[str, Dict[str, Any]] = {}
    workers = max(1, min(int(max_workers or 4), len(TASKS)))
    total_limit = max(0.1, float(timeout_seconds))
    per_task_limit = max(0.1, min(float(per_task_timeout_seconds), total_limit))
    started_at = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="macro")
    futures = {
        pool.submit(_run_task, key, mod, moment): key for key, _ in TASKS
    }
    submitted_at = {future: time.monotonic() for future in futures}
    pending = set(futures)

    def _record(key: str, task: Dict[str, Any]) -> None:
        results[key] = task
        if callable(progress):
            try:
                progress(key, task)
            except Exception:
                pass

    while pending:
        now_mono = time.monotonic()
        overall_left = total_limit - (now_mono - started_at)
        if overall_left <= 0:
            break
        per_left = min(
            max(0.0, per_task_limit - (now_mono - submitted_at[future]))
            for future in pending
        )
        if per_left <= 0:
            wait_timeout = 0.01
        else:
            wait_timeout = min(0.05, per_left, overall_left)
        done, pending = wait(pending, timeout=wait_timeout, return_when=FIRST_COMPLETED)
        for future in list(done):
            key = futures[future]
            try:
                task = future.result()
            except Exception as exc:  # noqa: BLE001
                task = {
                    "key": key,
                    "label": TASK_LABELS.get(key, key),
                    "ok": False,
                    "available": False,
                    "elapsed_seconds": round(time.monotonic() - submitted_at[future], 3),
                    "error": _error_text(exc),
                    "result": None,
                }
            _record(key, task)
        now_mono = time.monotonic()
        for future in list(pending):
            key = futures[future]
            per_elapsed = now_mono - submitted_at[future]
            overall_elapsed = now_mono - started_at
            if per_elapsed >= per_task_limit or overall_elapsed >= total_limit:
                timed_out_per_task = per_elapsed >= per_task_limit
                limit_text = per_task_limit if timed_out_per_task else total_limit
                reason = "任务超时（>%.0fs）未返回" % limit_text
                task = {
                    "key": key,
                    "label": TASK_LABELS.get(key, key),
                    "ok": False,
                    "available": False,
                    "elapsed_seconds": round(per_elapsed, 3),
                    "error": reason,
                    "timeout": "per_task" if timed_out_per_task else "total",
                    "result": None,
                }
                _record(key, task)
                pending.discard(future)
    pool.shutdown(wait=False, cancel_futures=True)

    ordered = [results[key] for key, _ in TASKS if key in results]
    overseas = (results.get("overseas") or {}).get("result")
    previous = page_cache.read_cache("macro_context", directory)
    if not isinstance(previous, dict):
        previous = {}
    # The legacy snapshot is the second copy of the last successful payload.
    # Use it when the page cache is missing or holds an unavailable section so
    # a transient timeout cannot silently erase the last good macro data.
    try:
        legacy_snapshot = macro_scraper.load_snapshot()
    except Exception:  # noqa: BLE001 - advisory fallback only
        legacy_snapshot = {}
    if isinstance(legacy_snapshot, Mapping):
        for section in (
            "futures_basis",
            "commodity_matrix",
            "commodity_aluminum",
            "domestic_macro",
            "global_macro",
        ):
            cached_section = previous.get(section)
            legacy_section = legacy_snapshot.get(section)
            if (
                (not isinstance(cached_section, Mapping) or not cached_section.get("available"))
                and isinstance(legacy_section, Mapping)
                and legacy_section.get("available")
            ):
                previous[section] = legacy_section
    # Start from a schema-complete document so a failed group can never remove
    # a section the UI/Prompt expects.
    base = _fallback_snapshot(moment)
    if isinstance(overseas, Mapping):
        base.update(overseas)
    base["schema"] = getattr(mod, "SCHEMA_VERSION", base.get("schema") or "macro.auto.v1")
    base["fetched_at"] = moment.isoformat(timespec="seconds")

    carried: List[str] = []

    def _task_ok(key: str) -> bool:
        return bool((results.get(key) or {}).get("ok"))

    def _carry(section: str, task_key: str) -> bool:
        old = previous.get(section)
        if isinstance(old, Mapping) and old.get("available"):
            copied = dict(old)
            stamp = str(
                copied.get("cache_generated_at")
                or copied.get("generated_at")
                or previous.get("generated_at")
                or previous.get("cache_generated_at")
                or ""
            )
            copied["carried_forward"] = True
            copied["carried_from"] = previous.get("generated_at") or previous.get("cache_generated_at") or ""
            copied["carried_reason"] = str((results.get(task_key) or {}).get("error") or "本次抓取失败")
            copied["degraded"] = True
            copied["source_label"] = copied.get("source_label") or "本地缓存"
            copied["cache_generated_at"] = stamp
            base[section] = copied
            task = results.get(task_key)
            if isinstance(task, dict):
                task["degraded"] = True
                task["source_label"] = "本地缓存"
                task["cache_generated_at"] = stamp
            if section not in carried:
                carried.append(section)
            return True
        return False

    futures_result = (results.get("futures") or {}).get("result")
    if _task_ok("futures") and isinstance(futures_result, Mapping):
        base["futures_basis"] = dict(futures_result)
    else:
        _carry("futures_basis", "futures")

    commodities = (results.get("commodities") or {}).get("result")
    if _task_ok("commodities") and isinstance(commodities, Mapping):
        base["commodity_matrix"] = dict(commodities)
        aluminum = next(
            (item for item in (commodities.get("items") or [])
             if isinstance(item, Mapping) and item.get("symbol") == "AL0"),
            None,
        )
        if isinstance(aluminum, Mapping):
            base["commodity_aluminum"] = dict(aluminum)
    else:
        _carry("commodity_matrix", "commodities")
        _carry("commodity_aluminum", "commodities")

    macro_pair = (results.get("macro") or {}).get("result")
    if _task_ok("macro") and isinstance(macro_pair, Mapping):
        if isinstance(macro_pair.get("domestic"), Mapping):
            base["domestic_macro"] = dict(macro_pair["domestic"])
        if isinstance(macro_pair.get("global"), Mapping):
            base["global_macro"] = dict(macro_pair["global"])
    else:
        _carry("domestic_macro", "macro")
        _carry("global_macro", "macro")

    base["carried_forward"] = carried
    base["carried_forward_note"] = (
        "以下分组本次失败，已保留上次成功数据并标记 carried_forward：%s" % "、".join(carried)
        if carried else ""
    )

    trade_date = _trade_date(moment)
    base["trade_date"] = trade_date
    base["generated_at"] = moment.isoformat(timespec="seconds")
    base["tasks"] = {task["key"]: {k: v for k, v in task.items() if k != "result"} for task in ordered}
    base["task_order"] = [key for key, _ in TASKS]
    base["status_line"] = " | ".join(format_task_line(task) for task in ordered)
    base["macro_context"] = {
        "schema": CONTEXT_SCHEMA,
        "generated_at": base["generated_at"],
        "trade_date": trade_date,
        "task_order": base["task_order"],
    }

    try:
        page_cache.write_cache(
            "macro_context", base, generated_at=base["generated_at"], trade_date=trade_date, directory=directory
        )
        base["cache_error"] = ""
    except Exception as exc:  # noqa: BLE001 - page still renders in memory
        base["cache_error"] = "%s: %s" % (type(exc).__name__, exc)
    if write_legacy:
        try:
            writer = getattr(mod, "write_snapshot", None)
            if callable(writer):
                written = writer(base)
                base["legacy_error"] = "" if written else "legacy write_snapshot 返回空路径"
        except Exception as exc:  # noqa: BLE001 - page cache is authoritative
            base["legacy_error"] = "%s: %s" % (type(exc).__name__, exc)
    return base


def load_macro_context(directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    payload = page_cache.read_cache("macro_context", directory)
    if isinstance(payload, dict):
        return payload
    try:
        snapshot = macro_scraper.load_snapshot()
    except Exception:
        return None
    return snapshot if isinstance(snapshot, dict) else None
