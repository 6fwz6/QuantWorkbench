# -*- coding: utf-8 -*-
"""V6.2 independent index-futures monitor (read-only, official API only).

Builds the JSON contract consumed by the standalone "股指期货" page from the
official Hithink endpoints exposed by workbench.core.hithink_api: main
contracts, daily basis history, whole-variety positions and member positions.
No third-party source and no local database are involved.

Design rules:

* basis follows the official convention close_basis = spot - futures, so a
  positive basis means the futures trade at a discount (贴水);
* the recent edge is measured on |basis_rate| between the last two trading
  days (5 bps threshold, positive = 走阔, negative = 收敛);
* member positions are ranked by long + short; the top 20 are aggregated and
  the top 3 are returned per variety;
* every API/business failure is contained: build_futures_monitor never raises,
  returns ok=False with Chinese reason and whatever partial items were
  collected.

The page-level payload is persisted by write_monitor to
宏观信息/futures_monitor.json (UTF-8, atomic replace) and read back by
read_monitor (missing/broken file -> None).
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from workbench.core import hithink_api

ROOT = Path(__file__).resolve().parents[2]
FUTURES_MONITOR_PATH = ROOT / "宏观信息" / "futures_monitor.json"

DEFAULT_VARIETIES: Tuple[str, ...] = ("IF", "IH", "IM")
DEFAULT_DAYS = 10
EDGE_THRESHOLD_BPS = 5.0
TOP_MEMBER_POOL = 20
TOP_MEMBER_SHOW = 3
CST = timezone(timedelta(hours=8))


def _now() -> datetime:
    return datetime.now(CST)


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _int(value: Any) -> Optional[int]:
    number = _num(value)
    return int(number) if number is not None else None


def _iso_day(value: Any) -> Optional[str]:
    """Normalise a date-ish value to YYYY-MM-DD; return None when invalid."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    digits = text.replace("-", "").replace("/", "")
    if len(digits) == 8 and digits.isdigit():
        try:
            return date(int(digits[:4]), int(digits[4:6]), int(digits[6:])).isoformat()
        except ValueError:
            return None
    return None


def _parse_as_of(value: Any) -> Optional[str]:
    if value is None:
        return None
    day = _iso_day(value)
    if day is None:
        raise ValueError("as_of 必须是 YYYY-MM-DD 或 yyyyMMdd 日期")
    return day


def _normalise_varieties(value: Any) -> Tuple[str, ...]:
    if value is None:
        return DEFAULT_VARIETIES
    if isinstance(value, str):
        raw: List[Any] = [value]
    else:
        try:
            raw = list(value)
        except TypeError:
            raise ValueError("varieties 必须是期货品种序列")
    out: List[str] = []
    for item in raw:
        text = str(item or "").strip().upper()
        if text and text not in out:
            out.append(text)
    if not out:
        raise ValueError("未指定期货品种")
    return tuple(out)


def _normalise_days(value: Any) -> int:
    try:
        days = int(value)
    except (TypeError, ValueError):
        raise ValueError("days 必须是整数")
    return max(1, min(days, 60))


def _describe(exc: BaseException) -> str:
    return "%s: %s" % (type(exc).__name__, exc)


def _result(
    *,
    ok: bool,
    as_of: Optional[str],
    items: List[Dict[str, Any]],
    sentiment: Dict[str, Any],
    errors: List[Dict[str, str]],
    reason: str,
) -> Dict[str, Any]:
    return {
        "ok": ok,
        "as_of": as_of,
        "generated_at": _now().isoformat(timespec="seconds"),
        "items": items,
        "sentiment": sentiment,
        "errors": errors,
        "reason": reason,
    }


def _degraded(reason: str, errors: Optional[List[Dict[str, str]]] = None,
              as_of: Optional[str] = None) -> Dict[str, Any]:
    return _result(
        ok=False,
        as_of=as_of,
        items=[],
        sentiment={"label": "中性/震荡", "level": "neutral", "reasons": [reason]},
        errors=list(errors) if errors else [{"scope": "build", "error": reason}],
        reason=reason,
    )


def _fmt_signed(value: Any) -> str:
    number = _int(value)
    return "%+d" % number if number is not None else "-"


def _series(history: Any, limit: int, as_of: Optional[str]) -> List[Dict[str, Any]]:
    """Trading-day basis rows, ascending, last limit rows only."""
    by_day: Dict[str, Dict[str, Any]] = {}
    for raw in history or []:
        if not isinstance(raw, dict):
            continue
        day = _iso_day(raw.get("date"))
        if not day or (as_of and day > as_of):
            continue
        points = _num(raw.get("close_basis"))
        pct = _num(raw.get("close_basis_rate"))
        rate = round(pct / 100.0, 8) if pct is not None else None
        if rate is None and points is not None:
            spot = _num(raw.get("spot_price")) or _num(raw.get("converted_spot_price"))
            if spot:
                rate = round(points / spot, 8)
        if points is None and rate is None:
            continue
        by_day[day] = {
            "date": day,
            "basis_points": round(points, 4) if points is not None else None,
            "basis_rate": rate,
        }
    ordered = [by_day[day] for day in sorted(by_day)]
    return ordered[-limit:]


def _state(rate: Optional[float], points: Optional[float]) -> str:
    if rate is not None:
        if rate > 1e-9:
            return "贴水"
        if rate < -1e-9:
            return "升水"
        return "平水"
    if points is not None:
        if points > 0:
            return "贴水"
        if points < 0:
            return "升水"
        return "平水"
    return "缺失"


def _edge(series: List[Dict[str, Any]]) -> Tuple[Optional[float], str]:
    """Signed bps change of |basis_rate| between the last two trading days."""
    if len(series) < 2:
        return None, "基差数据不足"
    latest = series[-1].get("basis_rate")
    previous = series[-2].get("basis_rate")
    if latest is None or previous is None:
        return None, "基差率缺失"
    edge = round((abs(latest) - abs(previous)) * 10000.0, 2)
    state = "贴水" if latest > 1e-9 else ("升水" if latest < -1e-9 else "平水")
    if edge >= EDGE_THRESHOLD_BPS:
        text = "%s走阔 %.1fbp" % (state, abs(edge))
    elif edge <= -EDGE_THRESHOLD_BPS:
        text = "%s收敛 %.1fbp" % (state, abs(edge))
    else:
        text = "%s持平 %.1fbp" % (state, abs(edge))
    return edge, text


def _sentiment(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    reasons: List[str] = []
    widen = 0
    ease = 0
    changes = [it.get("net_position_change") for it in items
               if it.get("net_position_change") is not None]
    net_delta = sum(int(v) for v in changes) if changes else None
    for item in items:
        rate = item.get("basis_rate")
        edge = item.get("edge")
        line = "%s：" % item.get("variety")
        if edge is not None and rate is not None:
            line += "%s，基差率 %.2f%%，净持仓变化 %s 手" % (
                item.get("edge_text"), rate * 100.0, _fmt_signed(item.get("net_position_change"))
            )
            if edge >= EDGE_THRESHOLD_BPS:
                widen += 1
            elif edge <= -EDGE_THRESHOLD_BPS:
                ease += 1
        else:
            line += "基差数据不足"
        reasons.append(line)
    if net_delta is not None:
        reasons.append("品种净持仓变化合计 %s 手" % _fmt_signed(net_delta))
    reasons.append("贴水走阔 %d 个品种、收敛 %d 个品种" % (widen, ease))

    if widen and net_delta is not None and net_delta < 0 and widen > ease:
        label, level = "空头压制加剧", "high"
        reasons.insert(0, "贴水走阔且净空增加：走阔 %d 个品种，净持仓变化 %s 手"
                       % (widen, _fmt_signed(net_delta)))
    elif ease or (net_delta is not None and net_delta > 0):
        label, level = "对冲压力缓解", "low"
        reasons.insert(0, "贴水收敛或净空减少：收敛 %d 个品种，净持仓变化 %s 手"
                       % (ease, _fmt_signed(net_delta)))
    else:
        label, level = "中性/震荡", "neutral"
        reasons.insert(0, "贴水边际与净持仓均未形成方向：走阔 %d 个、收敛 %d 个品种"
                       % (widen, ease))
    return {"label": label, "level": level, "reasons": reasons}


def build_futures_monitor(
    *,
    varieties: Any = DEFAULT_VARIETIES,
    days: Any = DEFAULT_DAYS,
    as_of: Any = None,
    api: Any = None,
) -> Dict[str, Any]:
    """Build the independent futures-page payload; never raises.

    api defaults to workbench.core.hithink_api and exists for tests.
    basis_rate is a decimal fraction (0.0144 = 1.44%); edge is the signed bps
    change of |basis_rate| over the last two trading days.
    """
    try:
        return _build(varieties=varieties, days=days, as_of=as_of, api=api)
    except Exception as exc:  # noqa: BLE001 - page data must never break
        return _degraded("期货数据暂缺：%s" % _describe(exc))


def _build(*, varieties: Any, days: Any, as_of: Any, api: Any) -> Dict[str, Any]:
    client = api or hithink_api
    wanted = _normalise_varieties(varieties)
    limit = _normalise_days(days)
    day_cap = _parse_as_of(as_of)
    today = _now().date().isoformat()
    if day_cap and day_cap > today:
        day_cap = today

    errors: List[Dict[str, str]] = []
    try:
        contracts = client.futures_main_contracts(list(wanted))
    except Exception as exc:  # noqa: BLE001
        reason = "期货数据暂缺：主力合约读取失败（%s）" % _describe(exc)
        return _degraded(reason, [{"scope": "contracts", "error": _describe(exc)}],
                         as_of=day_cap or today)

    by_variety: Dict[str, Dict[str, Any]] = {}
    for raw in contracts or []:
        if not isinstance(raw, dict):
            continue
        code = str(raw.get("variety_code") or "").strip().upper()
        if code in wanted and code not in by_variety:
            by_variety[code] = raw
    if not by_variety:
        reason = "期货数据暂缺：官方接口未返回主力合约"
        return _degraded(reason, [{"scope": "contracts", "error": "未返回主力合约"}],
                         as_of=day_cap or today)

    items: List[Dict[str, Any]] = []
    for variety in wanted:
        item: Dict[str, Any] = {
            "variety": variety,
            "contract": "",
            "status": "缺失",
            "basis_points": None,
            "basis_rate": None,
            "edge": None,
            "edge_text": "基差数据不足",
            "net_position": None,
            "net_position_change": None,
            "long_position": None,
            "short_position": None,
            "top_institutions": [],
            "series": [],
            "top20_net_position": None,
            "top20_net_position_change": None,
        }
        contract_row = by_variety.get(variety)
        if contract_row is None:
            errors.append({"scope": "contracts:%s" % variety, "error": "未找到主力合约"})
            items.append(item)
            continue
        thscode = str(contract_row.get("thscode") or contract_row.get("ticker") or "").strip()
        item["contract"] = str(contract_row.get("ticker") or thscode).strip().upper()
        if not thscode:
            errors.append({"scope": "contracts:%s" % variety, "error": "主力合约缺少 thscode"})
            items.append(item)
            continue
        try:
            history = client.futures_basis_history(thscode, days=limit)
        except Exception as exc:  # noqa: BLE001
            errors.append({"scope": "basis:%s" % variety, "error": _describe(exc)})
            history = []
        series = _series(history, limit, day_cap)
        item["series"] = series
        if series:
            latest = series[-1]
            item["basis_points"] = latest["basis_points"]
            item["basis_rate"] = latest["basis_rate"]
            item["status"] = _state(latest["basis_rate"], latest["basis_points"])
            edge, edge_text = _edge(series)
            item["edge"] = edge
            item["edge_text"] = edge_text
        else:
            errors.append({"scope": "basis:%s" % variety, "error": "无有效基差数据"})
        items.append(item)

    basis_days = [it["series"][-1]["date"] for it in items if it["series"]]
    if day_cap:
        as_of_day = day_cap
    elif basis_days:
        as_of_day = max(basis_days)
    else:
        as_of_day = today
    if as_of_day > today:
        as_of_day = today

    positions: Any = []
    companies: Any = []
    try:
        positions = client.futures_positions_daily(as_of_day, list(wanted))
    except Exception as exc:  # noqa: BLE001
        errors.append({"scope": "positions", "error": _describe(exc)})
    try:
        companies = client.futures_company_positions(as_of_day, list(wanted))
    except Exception as exc:  # noqa: BLE001
        errors.append({"scope": "company_positions", "error": _describe(exc)})

    position_by: Dict[str, Dict[str, Any]] = {}
    for raw in positions or []:
        if not isinstance(raw, dict):
            continue
        code = str(raw.get("variety_code") or "").strip().upper()
        if code in wanted and code not in position_by:
            position_by[code] = raw
    company_rows = [raw for raw in (companies or []) if isinstance(raw, dict)]

    for item in items:
        position = position_by.get(item["variety"])
        if position:
            item["net_position"] = _int(position.get("net_position"))
            item["net_position_change"] = _int(position.get("net_position_change"))
            item["long_position"] = _int(position.get("long_position"))
            item["short_position"] = _int(position.get("short_position"))
        rows = [
            raw for raw in company_rows
            if str(raw.get("variety_code") or "").strip().upper() == item["variety"]
        ]
        rows.sort(
            key=lambda raw: (
                (_num(raw.get("long_position")) or 0.0) + (_num(raw.get("short_position")) or 0.0),
                _num(raw.get("volume")) or 0.0,
            ),
            reverse=True,
        )
        pool = rows[:TOP_MEMBER_POOL]
        if pool:
            item["top20_net_position"] = int(
                sum(_num(raw.get("net_position")) or 0 for raw in pool)
            )
            item["top20_net_position_change"] = int(
                sum(_num(raw.get("net_position_change")) or 0 for raw in pool)
            )
            item["top_institutions"] = [
                {
                    "company_name": str(raw.get("company_name") or "").strip(),
                    "net_position": _int(raw.get("net_position")),
                    "net_position_change": _int(raw.get("net_position_change")),
                }
                for raw in pool[:TOP_MEMBER_SHOW]
            ]

    sentiment = _sentiment(items)
    ok = bool(items) and not errors
    if ok:
        reason = ""
    else:
        detail = "；".join(error.get("error") or "" for error in errors[:3])
        reason = "期货数据暂缺：%s" % (detail or "官方期货接口无数据")
    return _result(ok=ok, as_of=as_of_day, items=items,
                   sentiment=sentiment, errors=errors, reason=reason)


def write_monitor(payload: Dict[str, Any], path: Any = None) -> Optional[str]:
    """Atomically write the monitor payload as UTF-8 JSON; None on failure.

    The default target is FUTURES_MONITOR_PATH
    (宏观信息/futures_monitor.json).  Returns the written path on success.
    """
    target = Path(path) if path is not None else FUTURES_MONITOR_PATH
    tmp_name = ""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".futures_monitor.", suffix=".tmp", dir=str(target.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = ""
        return str(target)
    except (OSError, TypeError, ValueError):
        return None
    finally:
        if tmp_name:
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def read_monitor(path: Any = None) -> Optional[Dict[str, Any]]:
    """Read the persisted monitor payload; missing or broken file -> None."""
    target = Path(path) if path is not None else FUTURES_MONITOR_PATH
    try:
        with open(target, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


__all__ = [
    "FUTURES_MONITOR_PATH",
    "DEFAULT_VARIETIES",
    "DEFAULT_DAYS",
    "EDGE_THRESHOLD_BPS",
    "TOP_MEMBER_POOL",
    "TOP_MEMBER_SHOW",
    "build_futures_monitor",
    "write_monitor",
    "read_monitor",
]
