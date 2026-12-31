# -*- coding: utf-8 -*-
"""Daily persistence for the market breadth / sector snapshot.

This is a research log, never a trading signal. A snapshot is written only
when both the all-A breadth and the sector ranking are complete; if either
endpoint is throttled, the day is skipped and the reason is appended to
reports/market_history/errors/YYYY-MM-DD.log. No synthetic or partial
snapshot is ever written.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from workbench.core import market_data

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "reports" / "market_history"
SCHEMA_VERSION = 1
MIN_BREADTH_TOTAL = 4000
MIN_SECTORS = 40

BreadthFetcher = Callable[[], Dict[str, Any]]
SectorFetcher = Callable[[], Dict[str, Any]]


def history_dir(out_dir: Optional[Path] = None) -> Path:
    return Path(out_dir) if out_dir is not None else DEFAULT_DIR


def _day(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).date().isoformat()


def _log_failure(out_dir: Path, day: str, message: str) -> Path:
    path = out_dir / "errors" / ("%s.log" % day)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as fh:
        fh.write("[%s] %s\n" % (stamp, message.replace("\n", " ")))
    return path


def _validate(breadth: Dict[str, Any], sectors: Dict[str, Any]) -> None:
    if not isinstance(breadth, dict):
        raise ValueError("大盘宽度返回不是 mapping")
    total = int(breadth.get("total") or 0)
    if total < MIN_BREADTH_TOTAL:
        raise ValueError(
            "全市场快照仅 %d 只，低于完整性下限 %d；疑似限流/部分样本"
            % (total, MIN_BREADTH_TOTAL)
        )
    if not breadth.get("temperature"):
        raise ValueError("大盘宽度缺少 temperature")
    rows = sectors.get("sectors") if isinstance(sectors, dict) else None
    if not isinstance(rows, list) or len(rows) < MIN_SECTORS:
        got = len(rows) if isinstance(rows, list) else 0
        raise ValueError(
            "板块排行仅 %d 个行业，低于完整性下限 %d；疑似限流/部分样本"
            % (got, MIN_SECTORS)
        )
    for row in rows:
        if not isinstance(row, dict) or row.get("pct") is None:
            raise ValueError("板块排行存在缺涨跌幅的行业，拒绝保存")


def _atomic_write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def record_today(
    now: Optional[datetime] = None,
    out_dir: Optional[Path] = None,
    breadth_fetcher: Optional[BreadthFetcher] = None,
    sector_fetcher: Optional[SectorFetcher] = None,
) -> Dict[str, Any]:
    """Fetch and persist one complete market snapshot.

    Returns {ok, trade_date, path?, error?, log_path?}. Never raises for
    endpoint/validation failures; callers decide whether to warn or continue.
    """
    target = history_dir(out_dir)
    day = _day(now)
    try:
        breadth = (breadth_fetcher or market_data.get_market_breadth)()
        sectors = (sector_fetcher or market_data.get_sector_data)()
        _validate(breadth, sectors)
        rows = []
        for rank, item in enumerate(sectors.get("sectors") or [], 1):
            rows.append(
                {
                    "rank": rank,
                    "code": item.get("code"),
                    "name": item.get("name"),
                    "pct": item.get("pct"),
                    "leader": item.get("leader"),
                    "leader_pct": item.get("leader_pct"),
                    "amount": item.get("amount"),
                    "up_count": item.get("up_count"),
                    "down_count": item.get("down_count"),
                }
            )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "trade_date": day,
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "breadth": breadth,
            "temperature": breadth.get("temperature"),
            "sectors": rows,
            "sources": {
                "breadth": breadth.get("source"),
                "breadth_label": breadth.get("source_label"),
                "sectors": sectors.get("source"),
                "sectors_label": sectors.get("source_label"),
                "sectors_as_of": sectors.get("as_of"),
            },
            "complete": True,
        }
        path = target / ("%s.json" % day)
        _atomic_write(path, payload)
        return {"ok": True, "trade_date": day, "path": str(path)}
    except Exception as exc:  # noqa: BLE001 - endpoint failure must not crash update
        message = "%s: %s" % (type(exc).__name__, exc)
        log_path: Optional[Path]
        try:
            log_path = _log_failure(target, day, message)
        except Exception:
            log_path = None
        return {
            "ok": False,
            "trade_date": day,
            "error": message,
            "log_path": str(log_path) if log_path else None,
        }


def load_history(
    limit: int = 30, out_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Return up to limit most recent valid daily snapshots, oldest first."""
    target = history_dir(out_dir)
    if not target.exists():
        return []
    files = sorted(target.glob("????-??-??.json"))
    out: List[Dict[str, Any]] = []
    for path in files[-(int(limit) if limit else len(files)):]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            try:
                _log_failure(
                    target,
                    path.stem,
                    "历史文件读取失败 %s: %s" % (path.name, type(exc).__name__),
                )
            except Exception:
                pass
            continue
        if not isinstance(payload, dict) or payload.get("trade_date") != path.stem:
            continue
        if not payload.get("complete"):
            continue
        out.append(
            {
                "trade_date": payload["trade_date"],
                "saved_at": payload.get("saved_at"),
                "temperature": payload.get("temperature"),
                "breadth": payload.get("breadth"),
                "sources": payload.get("sources"),
                "sector_count": len(payload.get("sectors") or []),
            }
        )
    return out


def history_dates(limit: int = 30, out_dir: Optional[Path] = None) -> List[str]:
    return [row["trade_date"] for row in load_history(limit=limit, out_dir=out_dir)]
