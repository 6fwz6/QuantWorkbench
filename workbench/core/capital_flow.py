# -*- coding: utf-8 -*-
"""Capital-flow context: margin financing and dragon-tiger board detail.

V6.8 scope
----------
* resolve the exchange suffix from DuckDB ticker_meta first (never guess it),
* margin financing from Tushare margin_detail when a token exists, otherwise
  from the public SSE/SZSE daily detail files via AkShare,
* a 20-trading-day dragon-tiger scan.  The official Tonghuashun board is fast
  (about four seconds for 20 sessions), so it is the primary source; when a
  board hit exists the AkShare seat detail is attempted, otherwise the hit's
  aggregate fields are enough,
* every upstream is isolated: the function always returns a JSON-safe bundle
  with explicit status/reason/category fields.

The module is read-only and dry-run.  It never writes the DuckDB database,
never touches the portfolio ledger and never places an order.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import runtime_flags
from .research_clock import CHINA, ResearchClock, market_datetime, research_clock

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "capital_flow"
SCHEMA_VERSION = "capital.flow.v1"
CACHE_TTL_SECONDS = 6 * 3600
DEFAULT_TIMEOUT = 15.0
LHB_DAYS = 20
MARGIN_DAYS = 20

CAT_INAPPLICABLE = "规则性不适用"
CAT_UNAVAILABLE = "规则性不可得"
CAT_TECHNICAL = "技术性失败"

CODE_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$")


def _code6(value: Any) -> str:
    text = str(value or "").strip()
    match = re.search(r"(\d{6})", text)
    return match.group(1) if match else ""


def _now_text(now: Any = None) -> str:
    if isinstance(now, datetime):
        return (now.replace(tzinfo=CHINA) if now.tzinfo is None else now.astimezone(CHINA)).isoformat(timespec="seconds")
    if now:
        return str(now)
    return datetime.now(CHINA).isoformat(timespec="seconds")


def _today() -> str:
    return date.today().isoformat()


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(str(value).replace(",", "").replace("，", "").strip())
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _day(value: Any) -> str:
    text = str(value or "").strip()
    match = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", text)
    return "%s-%s-%s" % match.groups() if match else ""


def _empty_missing(section: str, category: str, reason: str) -> Dict[str, Any]:
    return {"section": section, "category": category, "reason": str(reason or "")}


def _weekdays_back(end: str, count: int) -> List[str]:
    try:
        cursor = date.fromisoformat(end)
    except ValueError:
        cursor = date.today()
    out: List[str] = []
    guard = 0
    while len(out) < count and guard < count * 3 + 30:
        guard += 1
        if cursor.weekday() < 5:
            out.append(cursor.isoformat())
        cursor -= timedelta(days=1)
    return list(reversed(out))


def _read_cache(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_cache(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _cache_path(symbol: str, as_of: str, cache_dir: Optional[Any] = None) -> Path:
    folder = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    return folder / ("%s_%s.json" % (_code6(symbol) or "unknown", as_of))


def _call(fn: Callable[[], Any], timeout: float = DEFAULT_TIMEOUT) -> Any:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(1.0, float(timeout)))
    except FutureTimeout as exc:
        raise TimeoutError("上游 %.0f 秒未返回" % timeout) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _parallel(calls: Iterable[Callable[[], Any]], timeout: float = DEFAULT_TIMEOUT,
              workers: int = 6) -> List[Any]:
    """Run independent upstream calls; return values or exception objects."""
    items = list(calls)
    if not items:
        return []
    pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(items))))
    futures = [pool.submit(fn) for fn in items]
    out: List[Any] = []
    try:
        for future in futures:
            try:
                out.append(future.result(timeout=timeout))
            except Exception as exc:  # noqa: BLE001 - recorded as data
                out.append(exc)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return out


def resolve_ts_code(symbol: Any, *, api: Any = None) -> Dict[str, Any]:
    """Resolve 600519 -> 600519.SH from ticker_meta, never by guessing.

    The official thscode table is a documented fallback; its source is kept in
    the return value so the prompt can state where the suffix came from.
    """
    code = _code6(symbol)
    if not code:
        return {"ok": False, "code": "", "ts_code": "", "source": "", "reason": "证券代码无效"}
    try:
        from workbench.core import market_dump
        conn = market_dump.connect(read_only=True)
        try:
            row = conn.execute(
                "select thscode from ticker_meta where ticker = ? limit 1", [code]
            ).fetchone()
        finally:
            conn.close()
        if row and row[0]:
            text = str(row[0]).strip().upper()
            match = CODE_RE.match(text)
            if match and match.group(1) == code:
                return {"ok": True, "code": code, "ts_code": text,
                        "source": "DuckDB ticker_meta", "reason": ""}
    except Exception:  # noqa: BLE001 - fall through to official table
        pass
    try:
        if api is None:
            from workbench.core import hithink_api as api
        text = str(api.to_thscode(code) or "").strip().upper()
        match = CODE_RE.match(text)
        if match and match.group(1) == code:
            return {"ok": True, "code": code, "ts_code": text,
                    "source": "同花顺官方代码表", "reason": ""}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "code": code, "ts_code": "",
                "source": "", "reason": "无法从 ticker_meta/官方代码表解析交易所后缀（%s）" % type(exc).__name__}
    return {"ok": False, "code": code, "ts_code": "",
            "source": "", "reason": "ticker_meta 无记录，官方代码表也未返回有效后缀"}


def _margin_empty(status: str, source: str = "") -> Dict[str, Any]:
    return {
        "ok": False,
        "status": status,
        "source": source,
        "rows": [],
        "latest_date": "",
        "net_5d": None,
        "net_20d": None,
        "buy_5d": None,
        "repay_5d": None,
        "positive_days": None,
        "unit": "元",
        "reason": status,
    }


def _margin_from_tushare(ts_code: str, as_of: str) -> Dict[str, Any]:
    from workbench.core import tushare_client
    start = (date.fromisoformat(as_of) - timedelta(days=40)).strftime("%Y%m%d")
    end = as_of.replace("-", "")
    frame = tushare_client.query(
        "margin_detail", ts_code=ts_code, start_date=start, end_date=end,
        timeout=20.0,
    )
    if frame is None or len(frame) == 0:
        return _margin_empty("Tushare margin_detail 未返回该标的", "Tushare margin_detail")
    records: List[Dict[str, Any]] = []
    for _, row in frame.iterrows():
        day = _day(row.get("trade_date"))
        if not day or day > as_of:
            continue
        buy = _num(row.get("rzmre"))
        repay = _num(row.get("rzche"))
        balance = _num(row.get("rzye"))
        if buy is None and repay is None:
            continue
        net = (buy or 0.0) - (repay or 0.0)
        records.append({
            "date": day, "buy": buy, "repay": repay, "net": net,
            "balance": balance,
        })
    records.sort(key=lambda x: x["date"])
    records = records[-MARGIN_DAYS:]
    if not records:
        return _margin_empty("Tushare margin_detail 窗口内无有效记录", "Tushare margin_detail")
    return _margin_bundle(records, "Tushare margin_detail", "")


def _margin_from_akshare(code: str, market: str, as_of: str) -> Dict[str, Any]:
    try:
        import akshare as ak
    except Exception as exc:  # noqa: BLE001
        return _margin_empty("暂缺（AkShare 未安装：%s）" % type(exc).__name__, "交易所融资融券明细")
    days = _weekdays_back(as_of, MARGIN_DAYS + 8)
    func = getattr(ak, "stock_margin_detail_sse" if market == "SH" else "stock_margin_detail_szse", None)
    if func is None:
        return _margin_empty("暂缺（AkShare 无对应交易所融资融券函数）", "交易所融资融券明细")
    calls = [lambda d=d: func(date=d.replace("-", "")) for d in days]
    results = _parallel(calls, timeout=12.0, workers=6)
    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    for day, frame in zip(days, results):
        if isinstance(frame, Exception):
            errors.append("%s:%s" % (day, type(frame).__name__))
            continue
        if frame is None or len(frame) == 0:
            continue
        code_col = next((c for c in frame.columns if "代码" in str(c)), "")
        buy_col = next((c for c in frame.columns if "融资买入额" in str(c)), "")
        repay_col = next((c for c in frame.columns if "融资偿还额" in str(c)), "")
        balance_col = next((c for c in frame.columns if "融资余额" in str(c)), "")
        if not (code_col and buy_col and repay_col):
            continue
        work = frame[frame[code_col].map(lambda v: _code6(v) == code)]
        if len(work) == 0:
            continue
        row = work.iloc[0]
        buy = _num(row.get(buy_col))
        repay = _num(row.get(repay_col))
        if buy is None and repay is None:
            continue
        records.append({
            "date": day,
            "buy": buy,
            "repay": repay,
            "net": (buy or 0.0) - (repay or 0.0),
            "balance": _num(row.get(balance_col)) if balance_col else None,
        })
    records.sort(key=lambda x: x["date"])
    records = records[-MARGIN_DAYS:]
    if not records:
        reason = "交易所融资融券明细无该标的"
        if errors:
            reason += "（%d 个交易日请求失败，例如 %s）" % (len(errors), errors[0])
        return _margin_empty(reason, "上交所/深交所融资融券明细（AkShare）")
    return _margin_bundle(records, "上交所/深交所融资融券明细（AkShare）", "；".join(errors[:3]))


def _margin_bundle(records: List[Dict[str, Any]], source: str, warning: str) -> Dict[str, Any]:
    last5 = records[-5:]
    buy5 = sum((row.get("buy") or 0.0) for row in last5) if last5 else None
    repay5 = sum((row.get("repay") or 0.0) for row in last5) if last5 else None
    net5 = sum((row.get("net") or 0.0) for row in last5) if last5 else None
    net20 = sum((row.get("net") or 0.0) for row in records) if records else None
    positive = sum(1 for row in records if (row.get("net") or 0.0) > 0)
    return {
        "ok": True,
        "status": "OK" if not warning else "部分交易日失败，已用成功记录汇总",
        "source": source,
        "rows": records,
        "latest_date": records[-1]["date"] if records else "",
        "net_5d": net5,
        "net_20d": net20,
        "buy_5d": buy5,
        "repay_5d": repay5,
        "positive_days": positive,
        "sample_days": len(records),
        "unit": "元",
        "reason": warning,
    }


def fetch_margin(symbol: Any, as_of: str, *, network: bool = True) -> Dict[str, Any]:
    resolved = resolve_ts_code(symbol)
    if not resolved.get("ok"):
        return _margin_empty("证券代码后缀无法确认：%s" % resolved.get("reason"), "ticker_meta")
    ts_code = str(resolved.get("ts_code") or "")
    market = ts_code.rsplit(".", 1)[-1]
    if not network:
        return _margin_empty("未联网：本次使用本地缓存或暂缺", "Tushare / 交易所融资融券明细")
    try:
        from workbench.core import tushare_client
        if tushare_client.get_token():
            try:
                out = _margin_from_tushare(ts_code, as_of)
                if out.get("ok"):
                    out["ts_code"] = ts_code
                    out["ts_code_source"] = resolved.get("source")
                    return out
                tushare_reason = out.get("reason") or "Tushare 无数据"
            except Exception as exc:  # noqa: BLE001
                tushare_reason = "Tushare 失败（%s: %s）" % (type(exc).__name__, exc)
        else:
            tushare_reason = "未配置 Tushare Token"
    except Exception as exc:  # noqa: BLE001
        tushare_reason = "Tushare 客户端不可用（%s）" % type(exc).__name__
    out = _margin_from_akshare(_code6(symbol), market, as_of)
    out["ts_code"] = ts_code
    out["ts_code_source"] = resolved.get("source")
    if out.get("ok"):
        out["tushare_reason"] = tushare_reason
    else:
        out["reason"] = "Tushare：%s；AkShare：%s" % (tushare_reason, out.get("reason"))
    return out


def _lhb_empty(status: str, source: str = "", category: str = CAT_TECHNICAL) -> Dict[str, Any]:
    return {
        "ok": False,
        "available": False,
        "on_board": False,
        "status": status,
        "source": source,
        "category": category,
        "last_date": "",
        "window_days": LHB_DAYS,
        "checked_days": [],
        "seats": {"buy": [], "sell": []},
        "org_net": None,
        "hot_net": None,
        "net": None,
        "buy_amount": None,
        "sell_amount": None,
        "reason": status,
    }


def _fetch_lhb_seats_akshare(code: str, day: str) -> Dict[str, Any]:
    """Best-effort top-five seats; only called when a board hit exists."""
    try:
        import akshare as ak
    except Exception:  # noqa: BLE001
        return {"ok": False, "buy": [], "sell": [], "reason": "AkShare 未安装"}
    seats = {"buy": [], "sell": []}
    errors: List[str] = []
    for flag, key in (("买入", "buy"), ("卖出", "sell")):
        func = getattr(ak, "stock_lhb_stock_detail_em", None)
        if func is None:
            errors.append("stock_lhb_stock_detail_em 不存在")
            break
        try:
            frame = _call(lambda f=func, g=flag: f(symbol=code, date=day.replace("-", ""), flag=g), timeout=12.0)
        except Exception as exc:  # noqa: BLE001
            errors.append("%s:%s" % (flag, type(exc).__name__))
            continue
        if frame is None or len(frame) == 0:
            continue
        cols = [str(c) for c in frame.columns]
        name_col = next((c for c in cols if "营业部" in c or "机构" in c or "交易营业部" in c), "")
        buy_col = next((c for c in cols if "买入金额" in c), "")
        sell_col = next((c for c in cols if "卖出金额" in c), "")
        if not name_col:
            continue
        for _, row in frame.head(5).iterrows():
            seats[key].append({
                "seat": str(row.get(name_col) or ""),
                "buy": _num(row.get(buy_col)) if buy_col else None,
                "sell": _num(row.get(sell_col)) if sell_col else None,
            })
    return {"ok": bool(seats["buy"] or seats["sell"]), **seats,
            "reason": "；".join(errors[:3])}


def _scan_akshare_lhb(code: str, as_of: str) -> Optional[Dict[str, Any]]:
    """Fallback when the official board scan fails; 20-day window, hard timeout."""
    try:
        import akshare as ak
    except Exception:  # noqa: BLE001
        return None
    func = getattr(ak, "stock_lhb_detail_em", None)
    if func is None:
        return None
    days = _weekdays_back(as_of, LHB_DAYS)
    if not days:
        return None
    start, end = days[0].replace("-", ""), days[-1].replace("-", "")
    try:
        frame = _call(lambda: func(start_date=start, end_date=end), timeout=20.0)
    except Exception:  # noqa: BLE001
        return None
    if frame is None or len(frame) == 0:
        return None
    cols = [str(c) for c in frame.columns]
    code_col = next((c for c in cols if c in ("代码", "股票代码") or "代码" in c), "")
    date_col = next((c for c in cols if "上榜日" in c or "日期" in c), "")
    if not code_col:
        return None
    rows = frame[frame[code_col].astype(str).str.zfill(6) == code]
    if len(rows) == 0:
        return None
    rows = rows.copy()
    if date_col:
        rows[date_col] = rows[date_col].astype(str)
        rows = rows.sort_values(date_col)
    row = rows.iloc[-1]
    last_date = str(row.get(date_col) or "")[:10] if date_col else ""
    net_col = next((c for c in cols if "净买额" in c and "龙虎榜" in c), "")
    buy_col = next((c for c in cols if "买入额" in c and "龙虎榜" in c), "")
    sell_col = next((c for c in cols if "卖出额" in c and "龙虎榜" in c), "")
    seats = _fetch_lhb_seats_akshare(code, last_date) if last_date else {"ok": False, "buy": [], "sell": []}
    return {
        "ok": True,
        "available": True,
        "on_board": True,
        "status": "ON_BOARD",
        "source": "AkShare stock_lhb_detail_em（官方接口失败时回退）+ 东方财富席位明细",
        "category": "OK",
        "last_date": last_date,
        "window_days": LHB_DAYS,
        "checked_days": days,
        "seats": {"buy": seats.get("buy") or [], "sell": seats.get("sell") or []},
        "org_net": None,
        "hot_net": None,
        "net": _num(row.get(net_col)) if net_col else None,
        "buy_amount": _num(row.get(buy_col)) if buy_col else None,
        "sell_amount": _num(row.get(sell_col)) if sell_col else None,
        "reason": "AkShare 回退命中；席位明细%s" % ("已补齐" if seats.get("ok") else "暂缺"),
        "change_pct": None,
        "limit_reason": "",
        "errors": [],
    }


def _scan_official_lhb(code: str, as_of: str, *, api: Any = None) -> Dict[str, Any]:
    if api is None:
        from workbench.core import hithink_api as api
    days = _weekdays_back(as_of, LHB_DAYS)
    checked: List[str] = []
    errors: List[str] = []
    for day in days:
        if day > as_of:
            continue
        checked.append(day)
        try:
            board = api.dragon_tiger_list(date=day, board_type="all")
        except Exception as exc:  # noqa: BLE001
            errors.append("%s:%s" % (day, type(exc).__name__))
            continue
        rows = (board or {}).get("stock_items") or []
        hit = next((row for row in rows if str(row.get("ticker") or "") == code), None)
        if not hit:
            continue
        seats = _fetch_lhb_seats_akshare(code, day)
        out = {
            "ok": True,
            "available": True,
            "on_board": True,
            "status": "ON_BOARD",
            "source": "同花顺官方龙虎榜逐日回溯 + 东方财富席位明细（仅上榜时）",
            "category": "OK",
            "last_date": day,
            "window_days": LHB_DAYS,
            "checked_days": checked,
            "seats": {"buy": seats.get("buy") or [], "sell": seats.get("sell") or []},
            "org_net": _num(hit.get("org_net_value")),
            "hot_net": _num(hit.get("hot_money_net_value")),
            "net": _num(hit.get("net_value")),
            "buy_amount": _num(hit.get("buy_value")),
            "sell_amount": _num(hit.get("sell_value")),
            "reason": "上榜；席位明细%s" % ("已补齐" if seats.get("ok") else "暂缺（%s）" % (seats.get("reason") or "接口无数据")),
            "change_pct": _num(hit.get("change")),
            "limit_reason": str(hit.get("limit_reason") or ""),
            "errors": errors,
        }
        return out
    return {
        "ok": True,
        "available": True,
        "on_board": False,
        "status": "NOT_ON_BOARD",
        "source": "同花顺官方龙虎榜逐日回溯",
        "category": "OK",
        "last_date": "",
        "window_days": LHB_DAYS,
        "checked_days": checked,
        "seats": {"buy": [], "sell": []},
        "org_net": None,
        "hot_net": None,
        "net": None,
        "buy_amount": None,
        "sell_amount": None,
        "reason": "近 %d 个交易日未上龙虎榜" % len(checked) if checked else "交易日窗口为空",
        "errors": errors,
    }


def fetch_lhb(symbol: Any, as_of: str, *, network: bool = True) -> Dict[str, Any]:
    code = _code6(symbol)
    if not code:
        return _lhb_empty("证券代码无效", "", CAT_UNAVAILABLE)
    if not network:
        return _lhb_empty("未联网：本次使用本地缓存或暂缺", "同花顺官方龙虎榜", CAT_UNAVAILABLE)
    if runtime_flags.data_source_fallback():
        fallback = _scan_akshare_lhb(code, as_of)
        if fallback:
            fallback["source"] = "AkShare stock_lhb_detail_em（全局回退模式）"
            fallback["global_fallback"] = True
            return fallback
        empty = _lhb_empty(
            "全局回退模式：AkShare 龙虎榜暂缺",
            "AkShare（全局回退模式）",
            CAT_TECHNICAL,
        )
        empty["global_fallback"] = True
        return empty
    try:
        return _scan_official_lhb(code, as_of)
    except Exception as exc:  # noqa: BLE001
        fallback = _scan_akshare_lhb(code, as_of)
        if fallback:
            return fallback
        return _lhb_empty("龙虎榜接口失败（%s: %s）" % (type(exc).__name__, exc),
                          "同花顺官方龙虎榜 / AkShare 回退", CAT_TECHNICAL)


def _summary(bundle: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    margin = bundle.get("margin") or {}
    if margin.get("ok"):
        lines.append(
            "融资净买入：近 5 日 %s，近 20 日 %s（%s 个交易日，%s）。"
            % (_money(margin.get("net_5d")), _money(margin.get("net_20d")),
               margin.get("sample_days"), margin.get("source"))
        )
    else:
        lines.append("融资融券：%s。" % (margin.get("status") or "暂缺"))
    lhb = bundle.get("lhb") or {}
    if lhb.get("ok") and lhb.get("on_board"):
        lines.append(
            "龙虎榜：近 %s 个交易日最近一次上榜 %s；机构净买 %s，游资净买 %s，总净买 %s。"
            % (lhb.get("window_days"), lhb.get("last_date"),
               _money(lhb.get("org_net")), _money(lhb.get("hot_net")), _money(lhb.get("net")))
        )
    elif lhb.get("ok"):
        lines.append("龙虎榜：%s。" % (lhb.get("reason") or "近 20 个交易日未上榜"))
    else:
        lines.append("龙虎榜：%s。" % (lhb.get("status") or "暂缺"))
    return lines


def _money(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "暂缺"
    sign = "-" if number < 0 else ""
    number = abs(number)
    if number >= 1e8:
        return "%s%.2f 亿元" % (sign, number / 1e8)
    if number >= 1e4:
        return "%s%.2f 万元" % (sign, number / 1e4)
    return "%s%.2f 元" % (sign, number)


def _empty(symbol: Any, as_of: str, reason: str, category: str = CAT_TECHNICAL) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": False,
        "symbol": _code6(symbol),
        "as_of": as_of,
        "generated_at": _now_text(),
        "ts_code": "",
        "ts_code_source": "",
        "margin": _margin_empty(reason, "Tushare / 交易所融资融券明细"),
        "lhb": _lhb_empty(reason, "同花顺官方龙虎榜", category),
        "errors": [_empty_missing("capital_flow", category, reason)],
        "missing": [_empty_missing("capital_flow", category, reason)],
        "summary_lines": ["资金面：%s。" % reason],
    }


def available_at_decision(payload: Any, clock: ResearchClock) -> bool:
    if not isinstance(payload, dict) or not payload:
        return False
    if not clock.historical:
        return True
    if not clock.has_day(payload.get("as_of"), exact=True) or not clock.available(payload.get("generated_at")):
        return False
    for key in ("margin", "lhb"):
        part = payload.get(key) or {}
        if not isinstance(part, dict):
            return False
        if any(part.get(field) and not clock.has_day(part[field])
               for field in ("as_of", "trade_date", "latest_date", "last_date")):
            return False
        if any(part.get(field) and not clock.available(part[field])
               for field in ("generated_at", "fetched_at", "published_at", "available_at")):
            return False
        if any(not isinstance(row, dict) or not clock.has_day(row.get("date"))
               for row in (part.get("rows") or [])):
            return False
        if any(not clock.has_day(day) for day in (part.get("checked_days") or [])):
            return False
    return True


def build(
    symbol: Any,
    as_of: Optional[str] = None,
    *,
    network: bool = True,
    cache_dir: Optional[Any] = None,
    now: Any = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Return margin + LHB context; never raises for a missing upstream."""
    code = _code6(symbol)
    clock = research_clock(as_of, now=market_datetime(now) if now is not None else None)
    day = str(clock.as_of) if clock.as_of else (_day(as_of) or _today())
    if not code:
        return _empty(symbol, day, "证券代码无效", CAT_UNAVAILABLE)
    path = _cache_path(code, day, cache_dir)
    cached = _read_cache(path) if use_cache else {}
    if (cached.get("schema_version") == SCHEMA_VERSION and available_at_decision(cached, clock)
            and (not clock.historical or _code6(cached.get("symbol")) == code)):
        return cached
    if clock.historical:
        return _empty(code, day, "未联网：资金面数据暂缺（历史截止前无可用缓存）", CAT_UNAVAILABLE)
    if not network:
        return _empty(code, day, "未联网：资金面数据暂缺（本地无缓存）", CAT_UNAVAILABLE)
    started = time.time()
    resolved = resolve_ts_code(code)
    margin = fetch_margin(code, day, network=True)
    lhb = fetch_lhb(code, day, network=True)
    missing: List[Dict[str, Any]] = []
    if not margin.get("ok"):
        category = CAT_UNAVAILABLE
        reason = str(margin.get("status") or "")
        if "失败" in reason or "超时" in reason or "未返回" in reason:
            category = CAT_TECHNICAL
        missing.append(_empty_missing("margin", category, reason))
    if not lhb.get("ok"):
        missing.append(_empty_missing("lhb", str(lhb.get("category") or CAT_TECHNICAL),
                                      str(lhb.get("status") or "")))
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ok": bool(margin.get("ok") or lhb.get("ok")),
        "symbol": code,
        "as_of": day,
        "generated_at": _now_text(now),
        "elapsed_ms": int((time.time() - started) * 1000),
        "ts_code": resolved.get("ts_code") or margin.get("ts_code") or "",
        "ts_code_source": resolved.get("source") or "",
        "margin": margin,
        "lhb": lhb,
        "errors": missing,
        "missing": missing,
    }
    payload["summary_lines"] = _summary(payload)
    if payload.get("ok"):
        _write_cache(path, payload)
    return payload


__all__ = [
    "build", "fetch_margin", "fetch_lhb", "resolve_ts_code",
    "CAT_INAPPLICABLE", "CAT_UNAVAILABLE", "CAT_TECHNICAL",
    "SCHEMA_VERSION", "CACHE_DIR",
]
