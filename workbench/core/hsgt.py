# -*- coding: utf-8 -*-
"""Shanghai/Shenzhen-Hong Kong Stock Connect (沪深港通) context.

V6.10.4
-------
The exchange stopped publishing northbound daily *net buy* after 2024-08-16.
AkShare mirrors that page, but its dataframe drops the still-populated
`DEAL_AMT` column.  This module therefore reads the public Eastmoney
`RPT_MUTUAL_DEAL_HISTORY` report directly for turnover, and uses AkShare only
for the intraday series that is still published.

Facts verified on 2026-11-06:
* `DEAL_AMT` is in 0.01 亿元 units; divide by 100 to get 亿元.
* northbound minute data is all zero; southbound minute data still moves.
* the northbound individual-stock holding rank endpoint is unavailable/stopped,
  so the Top3 block is explicitly a main-force large-order proxy, never
  presented as northbound stock data.

Everything is read-only: no portfolio write, no order, no QMT.  The snapshot is
cached at data/cache/hsgt_snapshot.json.  Page rendering only reads that cache;
network is touched on an explicit refresh (or from an offline script).
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "cache" / "hsgt_snapshot.json"
SCHEMA_VERSION = "hsgt.v1"

EASTMONEY_DATACENTER = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EASTMONEY_CLIST = "https://push2.eastmoney.com/api/qt/clist/get"
EASTMONEY_CLIST_DELAY = "https://push2delay.eastmoney.com/api/qt/clist/get"
DEAL_REPORT = "RPT_MUTUAL_DEAL_HISTORY"

HTTP_TIMEOUT = 12.0
HISTORY_TIMEOUT = 75.0
MINUTE_TIMEOUT = 10.0
TOP3_TIMEOUT = 10.0
PAGE_SIZE = 600
HISTORY_DAYS = 60

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": UA,
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://data.eastmoney.com/",
}

# Eastmoney MUTUAL_TYPE mapping (verified against the public page):
#   001 沪股通, 003 深股通, 005 北向合计
#   002 港股通(深), 004 港股通(沪), 006 南向合计
TYPE_LABELS = {
    "001": "沪股通",
    "003": "深股通",
    "005": "北向合计",
    "002": "港股通(深)",
    "004": "港股通(沪)",
    "006": "南向合计",
}
NORTH_TOTAL = "005"
SOUTH_TOTAL = "006"
NORTH_BOARDS = ("001", "003")
SOUTH_BOARDS = ("004", "002")

STOPPED_NOTE = "北向日频净买入/个股明细已停更（交易所 2024-08-16 起停止披露）"
PROXY_NOTE = "全市场资金净流入 Top3（北向个股明细已停更，代理展示，非北向数据）"


class HsgtError(RuntimeError):
    """Raised when the upstream snapshot cannot be built."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _date_text(value: Any) -> str:
    text = str(value or "").strip()
    return text[:10] if len(text) >= 10 and text[4] == "-" and text[7] == "-" else ""


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    return round(float(value), digits) if value is not None else None


def _http_json(url: str, params: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(url + "?" + query, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as response:
        raw = response.read()
    if not raw:
        raise HsgtError("沪深港通接口返回空响应")
    payload = json.loads(raw.decode("utf-8", "replace"))
    if not isinstance(payload, dict):
        raise HsgtError("沪深港通接口返回非 JSON 对象")
    if payload.get("success") is False:
        raise HsgtError(str(payload.get("message") or "沪深港通接口返回 success=false"))
    return payload


def _call(fn: Callable[[], Any], timeout: float) -> Any:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(1.0, float(timeout)))
    except FutureTimeout as exc:
        raise TimeoutError("上游 %.0f 秒未返回" % float(timeout)) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def empty_snapshot(reason: str = "沪深港通数据暂缺") -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": False,
        "generated_at": _now_iso(),
        "trade_date": None,
        "north": {},
        "south": {},
        "history": [],
        "minute": {"north": [], "south": [], "unit": "万元", "note": ""},
        "top3": [],
        "top3_proxy": True,
        "top3_source": "",
        "warnings": [str(reason or "沪深港通数据暂缺")],
        "source_notes": [],
    }


def snapshot_path(path: Optional[Any] = None) -> Path:
    return Path(path) if path is not None else CACHE_PATH


def load_snapshot(path: Optional[Any] = None) -> Dict[str, Any]:
    """Read the local cache only; never touches the network."""
    target = snapshot_path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_snapshot("本地暂无沪深港通快照；请点击面板中的刷新按钮。")
    if not isinstance(payload, dict):
        return empty_snapshot("本地沪深港通快照格式无效。")
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("top3_proxy", True)
    return payload


def _atomic_write(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    tmp.replace(path)
    return path


def _deal_params(page_size: int = PAGE_SIZE) -> Dict[str, str]:
    return {
        "reportName": DEAL_REPORT,
        "columns": "TRADE_DATE,MUTUAL_TYPE,DEAL_AMT,NET_DEAL_AMT,BUY_AMT,SELL_AMT,DEAL_NUM",
        "pageNumber": "1",
        "pageSize": str(int(page_size)),
        "sortColumns": "TRADE_DATE",
        "sortTypes": "-1",
        "source": "WEB",
        "client": "WEB",
    }


def fetch_deal_history(timeout: float = HISTORY_TIMEOUT) -> List[Dict[str, Any]]:
    payload = _http_json(EASTMONEY_DATACENTER, _deal_params(), timeout)
    result = payload.get("result") or {}
    rows = result.get("data") or []
    return [row for row in rows if isinstance(row, dict)]


def parse_deal_history(rows: List[Dict[str, Any]], history_days: int = HISTORY_DAYS) -> Dict[str, Any]:
    """Group the six MUTUAL_TYPE rows by date into north/south totals."""
    by_date: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        day = _date_text(row.get("TRADE_DATE"))
        kind = str(row.get("MUTUAL_TYPE") or "").zfill(3)
        if not day or kind not in TYPE_LABELS:
            continue
        by_date.setdefault(day, {})[kind] = row
    dates = sorted(by_date, reverse=True)
    if not dates:
        raise HsgtError("东方财富 RPT_MUTUAL_DEAL_HISTORY 没有可用行")
    latest = dates[0]
    current = by_date[latest]

    def pack(kind: str) -> Dict[str, Any]:
        row = current.get(kind) or {}
        return {
            "type": kind,
            "label": TYPE_LABELS[kind],
            "deal_amt_yi": _round((_num(row.get("DEAL_AMT")) or 0.0) / 100.0, 2)
            if row else None,
            "net_buy_yi": _round((_num(row.get("NET_DEAL_AMT")) or 0.0) / 100.0, 2)
            if row.get("NET_DEAL_AMT") is not None else None,
            "buy_amt_yi": _round((_num(row.get("BUY_AMT")) or 0.0) / 100.0, 2)
            if row.get("BUY_AMT") is not None else None,
            "sell_amt_yi": _round((_num(row.get("SELL_AMT")) or 0.0) / 100.0, 2)
            if row.get("SELL_AMT") is not None else None,
        }

    north = pack(NORTH_TOTAL)
    south = pack(SOUTH_TOTAL)
    north_boards = [pack(kind) for kind in NORTH_BOARDS if current.get(kind)]
    south_boards = [pack(kind) for kind in SOUTH_BOARDS if current.get(kind)]
    if not north.get("deal_amt_yi") and north_boards:
        north["deal_amt_yi"] = _round(sum(x.get("deal_amt_yi") or 0.0 for x in north_boards), 2)
    if not south.get("deal_amt_yi") and south_boards:
        south["deal_amt_yi"] = _round(sum(x.get("deal_amt_yi") or 0.0 for x in south_boards), 2)

    history: List[Dict[str, Any]] = []
    for day in dates[: max(1, int(history_days))]:
        bucket = by_date[day]
        n = bucket.get(NORTH_TOTAL) or {}
        s = bucket.get(SOUTH_TOTAL) or {}
        n_amt = _num(n.get("DEAL_AMT"))
        s_amt = _num(s.get("DEAL_AMT"))
        history.append({
            "date": day,
            "north_deal_yi": _round(n_amt / 100.0, 2) if n_amt is not None else None,
            "south_deal_yi": _round(s_amt / 100.0, 2) if s_amt is not None else None,
        })
    history.reverse()

    north_net_available = any(
        (by_date[d].get(NORTH_TOTAL) or {}).get("NET_DEAL_AMT") is not None for d in dates[:5]
    )
    return {
        "trade_date": latest,
        "north": north,
        "south": south,
        "north_boards": north_boards,
        "south_boards": south_boards,
        "history": history,
        "north_net_available": bool(north_net_available),
        "rows": len(rows),
        "dates": len(dates),
    }


def _akshare_minute(direction: str, timeout: float = MINUTE_TIMEOUT) -> Dict[str, Any]:
    """Read one intraday series through AkShare; degrade to an empty list."""
    def work() -> Dict[str, Any]:
        import akshare as ak  # local import: optional dependency

        frame = ak.stock_hsgt_fund_min_em(symbol=direction)
        if frame is None or getattr(frame, "empty", True):
            raise HsgtError("AkShare 分时返回空表")
        columns = [str(x) for x in list(frame.columns)]
        time_col = next((x for x in columns if "时间" in x), columns[0])
        value_col = next(
            (x for x in columns if direction in x and ("资金" in x or "净" in x)),
            None,
        )
        series: List[Dict[str, Any]] = []
        for _, row in frame.iterrows():
            clock = str(row.get(time_col) or "").strip()
            if len(clock) >= 5:
                clock = clock[-8:] if ":" in clock[-8:] else clock
            value = _num(row.get(value_col)) if value_col else None
            if value is None:
                numbers = [_num(row.get(c)) for c in columns if c != time_col]
                numbers = [x for x in numbers if x is not None and x != 0]
                value = sum(numbers) if numbers else 0.0
            series.append({"time": clock, "value": _round(value, 2)})
        return {
            "ok": True,
            "direction": direction,
            "unit": "万元",
            "rows": len(series),
            "series": series,
        }

    try:
        return _call(work, timeout)
    except Exception as exc:  # noqa: BLE001 - optional panel must not block
        return {
            "ok": False,
            "direction": direction,
            "unit": "万元",
            "rows": 0,
            "series": [],
            "reason": "%s: %s" % (type(exc).__name__, exc),
        }


def fetch_minute(timeout: float = MINUTE_TIMEOUT) -> Dict[str, Any]:
    north = _akshare_minute("北向资金", timeout)
    south = _akshare_minute("南向资金", timeout)
    note_parts = []
    if north.get("ok"):
        if all(abs(float(x.get("value") or 0.0)) < 1e-9 for x in north.get("series") or []):
            note_parts.append("北向分时仍全为 0（已停更），仅南向分时可用。")
    else:
        note_parts.append("北向分时暂缺。")
    if not south.get("ok"):
        note_parts.append("南向分时暂缺。")
    return {
        "north": list(north.get("series") or []),
        "south": list(south.get("series") or []),
        "unit": "万元",
        "north_ok": bool(north.get("ok")),
        "south_ok": bool(south.get("ok")),
        "north_reason": str(north.get("reason") or ""),
        "south_reason": str(south.get("reason") or ""),
        "note": "；".join(note_parts),
    }


def _amount_to_yi(value: Any) -> Optional[float]:
    """Parse THS/Eastmoney amount text such as '6932.32万' or '1.23亿' into 亿元."""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text or text in ("-", "--", "None", "nan"):
        return None
    # THS prints a suffix for 万/亿; a bare number is raw 元 (e.g. 1770.00).
    scale = 1e-8
    if text.endswith("亿"):
        scale = 1.0
        text = text[:-1]
    elif text.endswith("万"):
        scale = 0.0001
        text = text[:-1]
    elif text.endswith("元"):
        scale = 1e-8
        text = text[:-1]
    try:
        return float(text) * scale
    except (TypeError, ValueError):
        return None


def _pct_number(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip().replace("%", "")
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _ths_main_flow_top3(timeout: float) -> List[Dict[str, Any]]:
    """Fallback proxy: THS public individual fund-flow rank (not northbound)."""
    import akshare as ak  # local import so the module stays importable without it

    def _load() -> Any:
        return ak.stock_fund_flow_individual(symbol="即时")

    frame = _call(_load, max(15.0, float(timeout)))
    rows: List[Dict[str, Any]] = []
    for _, row in frame.iterrows():
        symbol = str(row.get("股票代码") or "").strip().zfill(6)
        if not symbol or not symbol.isdigit():
            continue
        net = _amount_to_yi(row.get("净额"))
        if net is None:
            continue
        rows.append({
            "symbol": symbol,
            "name": str(row.get("股票简称") or ""),
            "price": _round(_num(row.get("最新价")), 3),
            "change_pct": _round(_pct_number(row.get("涨跌幅")), 2),
            "net_inflow_yi": _round(net, 4),
            "source": "ths_fund_flow",
        })
    rows.sort(key=lambda item: item.get("net_inflow_yi") or 0.0, reverse=True)
    return rows[:3]


def fetch_main_flow_top3(timeout: float = TOP3_TIMEOUT) -> List[Dict[str, Any]]:
    """Main-force large-order net inflow proxy (NOT northbound stock data)."""
    params = {
        "pn": "1",
        "pz": "5",
        "po": "1",
        "np": "1",
        "fltt": "2",
        "invt": "2",
        "fid": "f62",
        "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
        "fields": "f12,f14,f2,f3,f62",
    }
    payload: Optional[Dict[str, Any]] = None
    last_error: Optional[Exception] = None
    attempt_timeout = min(max(2.0, float(timeout)), 4.0)
    for url in (EASTMONEY_CLIST, EASTMONEY_CLIST_DELAY):
        try:
            payload = _http_json(url, params, attempt_timeout)
            break
        except Exception as exc:  # noqa: BLE001 - retry another public endpoint
            last_error = exc
            time.sleep(0.2)
    if payload is None:
        try:
            return _ths_main_flow_top3(timeout)
        except Exception as fallback_exc:  # noqa: BLE001 - surface both failures
            raise HsgtError("主力大单 Top3 接口不可达：%s: %s；同花顺回退同样失败：%s: %s" % (
                type(last_error).__name__, last_error,
                type(fallback_exc).__name__, fallback_exc,
            ))
    rows = ((payload.get("data") or {}).get("diff") or [])
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        net = _num(row.get("f62"))
        if net is None:
            continue
        out.append({
            "symbol": str(row.get("f12") or ""),
            "name": str(row.get("f14") or ""),
            "price": _round(_num(row.get("f2")), 3),
            "change_pct": _round(_num(row.get("f3")), 2),
            "net_inflow_yi": _round(net / 100000000.0, 2),
            "source": "eastmoney_push2",
        })
    out.sort(key=lambda item: item.get("net_inflow_yi") or 0.0, reverse=True)
    return out[:3]


def build_snapshot(
    *,
    history_timeout: float = HISTORY_TIMEOUT,
    minute_timeout: float = MINUTE_TIMEOUT,
    top3_timeout: float = TOP3_TIMEOUT,
) -> Dict[str, Any]:
    """Fetch all three blocks; any block may fail independently."""
    warnings: List[str] = []
    deal: Dict[str, Any] = {}
    try:
        deal = parse_deal_history(fetch_deal_history(timeout=history_timeout))
    except Exception as exc:  # noqa: BLE001
        warnings.append("成交额/历史数据暂缺：%s: %s" % (type(exc).__name__, exc))
    minute = fetch_minute(timeout=minute_timeout)
    if minute.get("north_reason"):
        warnings.append("北向分时暂缺：%s" % minute["north_reason"])
    if minute.get("south_reason"):
        warnings.append("南向分时暂缺：%s" % minute["south_reason"])
    try:
        top3 = fetch_main_flow_top3(timeout=top3_timeout)
    except Exception as exc:  # noqa: BLE001
        top3 = []
        warnings.append("主力大单 Top3 暂缺：%s: %s" % (type(exc).__name__, exc))
    top3_source = str((top3[0].get("source") if top3 else "") or "")
    if top3:
        warnings.append(PROXY_NOTE)
    if deal and not deal.get("north_net_available"):
        warnings.append(STOPPED_NOTE)

    ok = bool(deal.get("trade_date"))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "generated_at": _now_iso(),
        "trade_date": deal.get("trade_date"),
        "north": deal.get("north") or {},
        "south": deal.get("south") or {},
        "north_boards": deal.get("north_boards") or [],
        "south_boards": deal.get("south_boards") or [],
        "history": deal.get("history") or [],
        "minute": minute,
        "top3": top3,
        "top3_proxy": True,
        "top3_source": top3_source,
        "north_net_available": bool(deal.get("north_net_available")),
        "warnings": warnings,
        "source_notes": [
            "成交额/历史：东方财富 RPT_MUTUAL_DEAL_HISTORY（DEAL_AMT/100 = 亿元）",
            "分时：AkShare stock_hsgt_fund_min_em（北向已停更，南向可用）",
            ("Top3：同花顺个股资金流向即时榜（全市场资金净流入代理，不是北向个股榜）"
             if top3_source == "ths_fund_flow"
             else "Top3：东方财富主力大单净流入排行（代理，不是北向个股榜）"),
            "北向个股净流入榜：当前无可用公开接口，故不展示、不伪造",
        ],
    }
    return payload


def refresh_snapshot(
    path: Optional[Any] = None,
    *,
    history_timeout: float = HISTORY_TIMEOUT,
    minute_timeout: float = MINUTE_TIMEOUT,
    top3_timeout: float = TOP3_TIMEOUT,
) -> Dict[str, Any]:
    payload = build_snapshot(
        history_timeout=history_timeout,
        minute_timeout=minute_timeout,
        top3_timeout=top3_timeout,
    )
    _atomic_write(snapshot_path(path), payload)
    return payload


def _signed_yi(value: Any) -> str:
    number = _num(value)
    return "暂缺" if number is None else "%+.2f 亿元" % number


def _trend(series: List[Dict[str, Any]]) -> str:
    values = [float(x.get("value") or 0.0) for x in series if _num(x.get("value")) is not None]
    if len(values) < 2:
        return "暂缺"
    head = values[0]
    tail = values[-1]
    diff = tail - head
    if abs(diff) < max(1.0, abs(head) * 0.02):
        return "窄幅波动"
    return "尾盘净流入扩大" if diff > 0 else "尾盘净流出扩大"


def format_lines(snapshot: Dict[str, Any]) -> List[str]:
    """Human-readable summary used by the macro page and the AI prompt."""
    if not isinstance(snapshot, dict) or not snapshot.get("trade_date"):
        reason = ""
        warnings = (snapshot or {}).get("warnings") if isinstance(snapshot, dict) else []
        if warnings:
            reason = str(warnings[0])
        return ["沪深港通数据暂缺%s。" % (("：" + reason) if reason else "")]
    north = snapshot.get("north") or {}
    south = snapshot.get("south") or {}
    lines = [
        "交易日 %s ｜ 北向成交额 %s ｜ 南向成交额 %s"
        % (snapshot.get("trade_date"), _signed_yi(north.get("deal_amt_yi")), _signed_yi(south.get("deal_amt_yi")))
    ]
    if snapshot.get("north_net_available"):
        lines.append("北向净买入 %s" % _signed_yi(north.get("net_buy_yi")))
    else:
        lines.append(STOPPED_NOTE)
    top3 = snapshot.get("top3") or []
    if top3:
        lines.append(
            PROXY_NOTE + "：" + "、".join(
                "%s %s（%+.2f 亿元）" % (x.get("symbol"), x.get("name"), float(x.get("net_inflow_yi") or 0.0))
                for x in top3[:3]
            )
        )
    minute = snapshot.get("minute") or {}
    south_series = minute.get("south") or []
    if south_series:
        lines.append("南向分时：%s（%s，单位 %s）" % (_trend(south_series), minute.get("note") or "AkShare", minute.get("unit") or "万元"))
    return lines


def prompt_payload(snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact JSON-safe bundle injected into the AI prompt's capital section."""
    data = snapshot if isinstance(snapshot, dict) else load_snapshot()
    if not data.get("trade_date"):
        return {
            "available": False,
            "reason": "；".join(str(x) for x in (data.get("warnings") or ["沪深港通数据暂缺"]))[:240],
        }
    return {
        "available": True,
        "trade_date": data.get("trade_date"),
        "generated_at": data.get("generated_at"),
        "north_deal_yi": (data.get("north") or {}).get("deal_amt_yi"),
        "south_deal_yi": (data.get("south") or {}).get("deal_amt_yi"),
        "north_net_buy_yi": (data.get("north") or {}).get("net_buy_yi"),
        "north_net_available": bool(data.get("north_net_available")),
        "top3": list(data.get("top3") or [])[:3],
        "top3_proxy": True,
        "top3_source": (
            data.get("top3_source")
            or ((data.get("top3") or [{}])[0] or {}).get("source")
            or ""
        ),
        "south_minute_trend": _trend((data.get("minute") or {}).get("south") or []),
        "south_minute_last": (
            ((data.get("minute") or {}).get("south") or [{}])[-1].get("value")
            if (data.get("minute") or {}).get("south") else None
        ),
        "unit": (data.get("minute") or {}).get("unit") or "万元",
        "warnings": list(data.get("warnings") or []),
    }
