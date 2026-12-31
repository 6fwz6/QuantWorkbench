# -*- coding: utf-8 -*-
"""Online market-wide snapshots for the V1.9 sector / market pages.

This module is deliberately separate from the Point-in-Time cache in
workbench.core.data: it performs live HTTP reads and returns in-memory
dictionaries only. It never writes a cache, never touches the backtest engine,
and never calls an order path.

Two sources are used because the free endpoints have different failure modes:

* full-market breadth: Sina Market_Center.getHQNodeData (100 rows/page);
* sector ranking: Eastmoney industry boards when reachable, with an explicit
  fallback to Sina's 49 industry buckets. The fallback is labelled in the UI;
  missing fund-flow fields are rendered as "-", never fabricated.

Every public function raises MarketDataError on failure. The Streamlit pages
catch it and show an error, so a blocked endpoint cannot take down the workbench.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SINA_PAGE_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeData"
)
SINA_SECTOR_URL = "https://vip.stock.finance.sina.com.cn/q/view/newSinaHy.php"
EASTMONEY_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"

SINA_PAGE_SIZE = 100
MAX_SINA_PAGES = 70
SINA_MIN_PAGES = 50
SINA_MIN_ROWS = 4000
SINA_SEQUENTIAL_DELAY_SECONDS = 0.5
SECTOR_TTL_SECONDS = 60
BREADTH_TTL_SECONDS = 120

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://finance.sina.com.cn/",
}

_CACHE: Dict[str, Tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()


class MarketDataError(RuntimeError):
    """Raised when a live market endpoint cannot provide a usable snapshot."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return float(value)
    text = str(value).strip().replace(",", "")
    if text in ("", "-", "--", "None", "null", "nan"):
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> Optional[int]:
    number = _num(value)
    return int(number) if number is not None else None


def _cache_get(key: str, ttl: int) -> Optional[Any]:
    with _CACHE_LOCK:
        item = _CACHE.get(key)
    if not item:
        return None
    born, value = item
    if time.time() - born > ttl:
        return None
    return value


def _cache_set(key: str, value: Any) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (time.time(), value)


def clear_cache(prefix: Optional[str] = None) -> None:
    """Clear the in-memory TTL cache (all keys, or those starting with prefix)."""
    with _CACHE_LOCK:
        if prefix is None:
            _CACHE.clear()
            return
        for key in [k for k in _CACHE if k.startswith(prefix)]:
            _CACHE.pop(key, None)


def _request_bytes(url: str, timeout: float = 15.0, encoding: str = "utf-8") -> bytes:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    if not raw:
        raise MarketDataError("接口返回空响应")
    return raw


def _get_json(url: str, timeout: float = 15.0, retries: int = 1) -> Any:
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            raw = _request_bytes(url, timeout=timeout)
            return json.loads(raw.decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001 - translated below
            last = exc
            if attempt < retries:
                time.sleep(0.25 * (attempt + 1))
    raise MarketDataError("%s: %s" % (type(last).__name__, last))


# ---------------------------------------------------------------------------
# Sina full-market rows
# ---------------------------------------------------------------------------
def _sina_page_url(page: int, node: str = "hs_a") -> str:
    query = urllib.parse.urlencode(
        {
            "page": int(page),
            "num": SINA_PAGE_SIZE,
            "sort": "changepercent",
            "asc": 0,
            "node": node,
            "symbol": "",
            "_s_r_a": "page",
        }
    )
    return SINA_PAGE_URL + "?" + query


def _fetch_sina_page(page: int, node: str = "hs_a", timeout: float = 15.0) -> List[dict]:
    payload = _get_json(_sina_page_url(page, node), timeout=timeout, retries=2)
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise MarketDataError("新浪行情返回格式不是列表（page=%s）" % page)
    return [row for row in payload if isinstance(row, dict)]


def _assemble_sina_rows(pages: Dict[int, List[dict]], errors: Optional[Dict[int, str]] = None) -> List[dict]:
    """Merge page batches and reject a partial market."""
    errors = errors or {}
    rows: List[dict] = []
    seen = set()
    stop_page = None
    for page in range(1, MAX_SINA_PAGES + 1):
        if page not in pages:
            raise MarketDataError(
                "全市场快照第 %s 页失败：%s" % (page, errors.get(page, "unknown"))
            )
        batch = pages[page]
        for row in batch:
            code = str(row.get("code") or "").strip()
            if code and code not in seen:
                seen.add(code)
                rows.append(row)
        if len(batch) < SINA_PAGE_SIZE:
            stop_page = page
            break
    if not rows:
        raise MarketDataError("全市场快照为空（新浪 hs_a）")
    if stop_page is None:
        raise MarketDataError("全市场快照页数超过安全上限 %s" % MAX_SINA_PAGES)
    if len(rows) < SINA_MIN_ROWS or stop_page < SINA_MIN_PAGES:
        raise MarketDataError(
            "全市场快照提前结束：仅 %s 页 / %s 行，疑似限流或接口只返回部分样本；"
            "拒绝用部分市场计算宽度" % (stop_page, len(rows))
        )
    return rows


def _fetch_sina_all_rows_concurrent() -> List[dict]:
    pages: Dict[int, List[dict]] = {}
    errors: Dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_fetch_sina_page, p): p for p in range(1, MAX_SINA_PAGES + 1)}
        for future in futures:
            page = futures[future]
            try:
                pages[page] = future.result()
            except Exception as exc:  # noqa: BLE001
                errors[page] = "%s: %s" % (type(exc).__name__, exc)
    return _assemble_sina_rows(pages, errors)


def _fetch_sina_all_rows_sequential() -> List[dict]:
    """Polite fallback for Sina rate limiting: one request at a time.

    The concurrent 56-request burst is often rejected mid-way with a short page.
    Sequential requests with a small delay have been observed to return the full
    market; if they still fail, the caller raises instead of using partial data.
    """
    pages: Dict[int, List[dict]] = {}
    for page in range(1, MAX_SINA_PAGES + 1):
        pages[page] = _fetch_sina_page(page)
        if len(pages[page]) < SINA_PAGE_SIZE:
            break
        time.sleep(SINA_SEQUENTIAL_DELAY_SECONDS)
    return _assemble_sina_rows(pages)


def _fetch_sina_all_rows() -> List[dict]:
    """Fetch every hs_a page and verify page continuity.

    Sina caps num at 100, so a full snapshot is about 56 pages. Pages after the
    first short page are ignored; a missing page inside the sequence is an error
    (a partial market would silently distort breadth). If the concurrent burst
    is rate-limited, retry once sequentially; never fall back to partial rows.
    """
    try:
        return _fetch_sina_all_rows_concurrent()
    except MarketDataError as first:
        try:
            return _fetch_sina_all_rows_sequential()
        except MarketDataError as second:
            raise MarketDataError("%s；串行重试仍失败：%s" % (first, second))


# ---------------------------------------------------------------------------
# sector snapshots
# ---------------------------------------------------------------------------
def _sina_industry_text() -> str:
    try:
        raw = _request_bytes(SINA_SECTOR_URL, timeout=15.0)
    except Exception as exc:  # noqa: BLE001
        raise MarketDataError("新浪行业接口失败：%s: %s" % (type(exc).__name__, exc))
    for encoding in ("gbk", "gb18030", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("gb18030", "replace")


def parse_sina_sectors(raw: str) -> List[dict]:
    """Parse the JS assignment returned by newSinaHy.php.

    Row format observed 2026-10-27:
    code,name,count,avg_price,change,pct,volume,amount,
    leader_symbol,leader_price,leader_change,leader_pct,leader_name
    """
    if not raw:
        raise MarketDataError("新浪行业响应为空")
    match = re.search(r"=\s*(\{.*\})", raw, re.S)
    if not match:
        raise MarketDataError("新浪行业响应无法识别")
    try:
        mapping = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise MarketDataError("新浪行业 JSON 解析失败：%s" % exc)
    if not isinstance(mapping, dict):
        raise MarketDataError("新浪行业 JSON 不是字典")
    sectors: List[dict] = []
    for value in mapping.values():
        parts = str(value).split(",")
        if len(parts) < 13:
            continue
        code = parts[0].strip()
        name = parts[1].strip()
        pct = _num(parts[5])
        if not code or not name or pct is None:
            continue
        leader_symbol = parts[8].strip()
        leader_code = re.sub(r"^(sh|sz|bj)", "", leader_symbol)
        sectors.append(
            {
                "code": code,
                "name": name,
                "pct": pct,
                "count": _int(parts[2]),
                "amount": _num(parts[7]),
                "leader": parts[12].strip() or None,
                "leader_code": leader_code or None,
                "leader_price": _num(parts[9]),
                "leader_pct": _num(parts[11]),
                "fund_flow": None,
                "up_count": None,
                "down_count": None,
            }
        )
    if not sectors:
        raise MarketDataError("新浪行业列表为空")
    if all(abs(item["pct"] or 0.0) < 1e-9 for item in sectors):
        raise MarketDataError(
            "新浪行业返回盘前占位（全部 0.00%），当日行情尚未生成；请 09:30 后重试"
        )
    sectors.sort(key=lambda item: (item["pct"] is None, -(item["pct"] or 0.0)))
    return sectors


def _fetch_sina_sectors() -> List[dict]:
    return parse_sina_sectors(_sina_industry_text())


def _em_clist(
    fs: str,
    fields: str,
    page_size: int = 100,
    page: int = 1,
    fid: str = "f3",
) -> List[dict]:
    query = urllib.parse.urlencode(
        {
            "pn": int(page),
            "pz": int(page_size),
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": fid,
            "fs": fs,
            "fields": fields,
        }
    )
    payload = _get_json(EASTMONEY_CLIST_URL + "?" + query, timeout=12.0, retries=0)
    data = (payload or {}).get("data") or {}
    diff = data.get("diff") or []
    if isinstance(diff, dict):
        diff = list(diff.values())
    if not isinstance(diff, list):
        raise MarketDataError("东财 clist 返回格式异常")
    return [row for row in diff if isinstance(row, dict)]


def _fetch_eastmoney_sectors() -> List[dict]:
    # Eastmoney clist is paginated and defaults to pz=100.  A single call
    # silently truncates the industry universe to the top 100 names, which is
    # exactly how a mapped sector such as "消费电子" used to disappear from the
    # snapshot.  Page until the endpoint returns an empty/short page.
    rows: List[dict] = []
    seen_codes = set()
    for page in range(1, 11):
        batch = _em_clist(
            fs="m:90+t:2+f:!50",
            fields="f12,f14,f2,f3,f6,f8,f62,f104,f105,f128,f136,f140",
            page_size=100,
            page=page,
        )
        if not batch:
            break
        new_codes = 0
        for row in batch:
            code = str(row.get("f12") or "").strip()
            if code and code not in seen_codes:
                seen_codes.add(code)
                rows.append(row)
                new_codes += 1
        if len(batch) < 100 or new_codes == 0:
            break
    sectors: List[dict] = []
    for row in rows:
        code = str(row.get("f12") or "").strip()
        name = str(row.get("f14") or "").strip()
        pct = _num(row.get("f3"))
        if not code or not name or pct is None:
            continue
        sectors.append(
            {
                "code": code,
                "name": name,
                "pct": pct,
                "count": None,
                "amount": _num(row.get("f6")),
                "leader": str(row.get("f128") or "").strip() or None,
                "leader_code": str(row.get("f140") or "").strip() or None,
                "leader_price": _num(row.get("f2")),
                "leader_pct": _num(row.get("f136")),
                "fund_flow": _num(row.get("f62")),
                "up_count": _int(row.get("f104")),
                "down_count": _int(row.get("f105")),
            }
        )
    if not sectors:
        raise MarketDataError("东财行业板块列表为空")
    if all(abs(item["pct"] or 0.0) < 1e-9 for item in sectors):
        raise MarketDataError("东财行业板块返回全 0.00%，当日行情尚未生成")
    sectors.sort(key=lambda item: -(item["pct"] or 0.0))
    return sectors


def get_sector_data(source: str = "auto", force: bool = False) -> dict:
    """Return all industry sectors sorted by today's percent change.

    source='auto' tries Eastmoney first and falls back to Sina, with a warning
    that the two classifications and available fields differ.
    """
    chosen = (source or os.environ.get("QUANT_MARKET_SOURCE") or "auto").strip().lower()
    if chosen not in ("auto", "eastmoney", "sina"):
        raise ValueError("source must be auto/eastmoney/sina")
    cache_key = "sector:%s" % chosen
    if not force:
        cached = _cache_get(cache_key, SECTOR_TTL_SECONDS)
        if cached is not None:
            return cached

    warning = None
    actual = chosen
    sectors: List[dict] = []
    if chosen in ("auto", "eastmoney"):
        try:
            sectors = _fetch_eastmoney_sectors()
            actual = "eastmoney"
        except Exception as exc:  # noqa: BLE001
            if chosen == "eastmoney":
                raise MarketDataError("东财行业板块不可用：%s: %s" % (type(exc).__name__, exc))
            warning = (
                "东财行业板块接口不可用（%s: %s），已降级到新浪行业备用源；"
                "板块分类口径不同，且新浪不提供资金流向/涨跌家数。"
                % (type(exc).__name__, str(exc)[:180])
            )
    if actual in ("auto", "sina") and not sectors:
        try:
            sectors = _fetch_sina_sectors()
            actual = "sina"
        except Exception as exc:  # noqa: BLE001
            if warning:
                raise MarketDataError(
                    "板块数据不可用：东财失败后新浪备用源也失败（%s: %s）"
                    % (type(exc).__name__, exc)
                )
            raise MarketDataError("新浪行业板块不可用：%s: %s" % (type(exc).__name__, exc))

    label = "东方财富行业板块" if actual == "eastmoney" else "新浪行业（备用源，49 个）"
    payload = {
        "source": actual,
        "source_label": label,
        "as_of": _now_iso(),
        "sectors": sectors,
        "top10": sectors[:10],
        "count": len(sectors),
        "fund_flow_available": actual == "eastmoney",
        "breadth_available": actual == "eastmoney",
        "warning": warning,
    }
    _cache_set(cache_key, payload)
    return payload


def _sina_constituents(code: str) -> List[dict]:
    rows: List[dict] = []
    for page in (1, 2):
        batch = _fetch_sina_page(page, node=code)
        rows.extend(batch)
        if len(batch) < SINA_PAGE_SIZE:
            break
    return rows


def _em_constituents(code: str, limit: int) -> List[dict]:
    rows = _em_clist(
        fs="b:%s" % code,
        fields="f12,f14,f2,f3,f6,f8,f20,f62",
        page_size=max(limit, 10),
    )
    result = []
    for row in rows:
        price = _num(row.get("f2"))
        amount = _num(row.get("f6"))
        if price is None or price <= 0:
            continue
        if amount is not None and amount <= 0:
            continue
        result.append(
            {
                "code": str(row.get("f12") or ""),
                "name": str(row.get("f14") or ""),
                "price": price,
                "pct": _num(row.get("f3")),
                "amount": amount,
                "turnover": _num(row.get("f8")),
                "market_cap": _num(row.get("f20")),
                "fund_flow": _num(row.get("f62")),
            }
        )
    result.sort(key=lambda item: (item["pct"] is None, -(item["pct"] or 0.0)))
    return result[:limit]


def get_sector_constituents(
    code: str,
    source: str,
    limit: int = 10,
    force: bool = False,
) -> dict:
    code = str(code or "").strip()
    if not code:
        raise MarketDataError("行业代码为空")
    source = str(source or "").strip().lower()
    if source not in ("eastmoney", "sina"):
        raise ValueError("source must be eastmoney or sina")
    key = "constituents:%s:%s:%s" % (source, code, int(limit))
    filtered_out = 0
    if not force:
        cached = _cache_get(key, SECTOR_TTL_SECONDS)
        if cached is not None:
            return cached
    try:
        if source == "eastmoney":
            rows = _em_constituents(code, limit)
        else:
            raw = _sina_constituents(code)
            # Sina returns suspended rows with trade=0 and changepercent=0.
            # They must never rank as "strong"; drop them explicitly.
            active = []
            for row in raw:
                if not str(row.get("code") or "").strip():
                    continue
                price = _num(row.get("trade"))
                volume = _num(row.get("volume"))
                if price is None or price <= 0:
                    continue
                if volume is not None and volume <= 0:
                    continue
                active.append(row)
            filtered_out = len(raw) - len(active)
            rows = [
                {
                    "code": str(row.get("code") or ""),
                    "name": str(row.get("name") or ""),
                    "price": _num(row.get("trade")),
                    "pct": _num(row.get("changepercent")),
                    "amount": _num(row.get("amount")),
                    "turnover": _num(row.get("turnoverratio")),
                    "market_cap": _num(row.get("nmc")),
                    "fund_flow": None,
                }
                for row in active
            ]
            rows.sort(key=lambda item: (item["pct"] is None, -(item["pct"] or 0.0)))
            rows = rows[:limit]
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, MarketDataError):
            raise
        raise MarketDataError("行业成分股获取失败：%s: %s" % (type(exc).__name__, exc))
    if not rows:
        raise MarketDataError("行业 %s 没有返回成分股" % code)
    payload = {
        "source": source,
        "source_label": "东方财富行业板块" if source == "eastmoney" else "新浪行业（备用源）",
        "code": code,
        "as_of": _now_iso(),
        "rows": rows,
        "filtered_out": filtered_out,
        "limit": int(limit),
    }
    _cache_set(key, payload)
    return payload


# ---------------------------------------------------------------------------
# breadth and temperature
# ---------------------------------------------------------------------------
def _limit_band(code: str, name: str) -> Optional[float]:
    """Return the daily price-limit percentage for a stock, or None for new listings."""
    upper_name = (name or "").upper()
    if upper_name.startswith(("N", "C")):
        return None
    if code.startswith(("300", "301", "688", "689")):
        return 20.0
    if code.startswith(("4", "8", "9")):
        return 30.0
    if "ST" in upper_name:
        return 5.0
    return 10.0


def _bin_distribution(values: Sequence[float]) -> dict:
    counts = [0] * 21
    for value in values:
        index = max(0, min(20, int(math.floor(value)) + 10))
        counts[index] += 1
    labels = ["%+d%%" % center for center in range(-10, 11)]
    return {
        "centers": list(range(-10, 11)),
        "labels": labels,
        "counts": counts,
    }


def summarize_breadth(rows: Iterable[dict], source: str = "sina_hs_a", as_of: Optional[str] = None) -> dict:
    """Turn a Sina/EM-style snapshot into breadth, distribution and temperature."""
    changes: List[float] = []
    limit_up = 0
    limit_down = 0
    flat = 0
    for row in rows:
        code = str(row.get("code") or "").strip()
        name = str(row.get("name") or "").strip()
        pct = _num(row.get("changepercent"))
        volume = _num(row.get("volume"))
        trade = _num(row.get("trade"))
        if not code or pct is None:
            continue
        if volume is not None and volume <= 0:
            continue
        if trade is not None and trade <= 0:
            continue
        changes.append(pct)
        margin = _limit_band(code, name)
        if margin is not None:
            if pct >= margin - 0.15:
                limit_up += 1
            elif pct <= -margin + 0.15:
                limit_down += 1
        if abs(pct) < 1e-9:
            flat += 1

    if not changes:
        raise MarketDataError(
            "盘前/休市：全市场快照成交量为 0，当日行情尚未生成；请 09:30 后重试"
        )
    if all(abs(value) < 1e-9 for value in changes):
        raise MarketDataError(
            "全市场快照涨跌幅全为 0.00%，疑似盘前占位；请 09:30 后重试"
        )
    up = sum(1 for value in changes if value > 0)
    down = sum(1 for value in changes if value < 0)
    total = len(changes)
    median = float(statistics.median(changes))
    mean = float(statistics.fmean(changes))
    distribution = _bin_distribution(changes)
    temperature = compute_temperature(up, down, limit_up, limit_down, median)
    up_ratio = (float(up) / total) if total else 0.0
    if up_ratio >= 0.65:
        structure = "普涨：上涨家数占比 %.1f%%，多数股票同向。" % (up_ratio * 100.0)
    elif up_ratio <= 0.35:
        structure = "普跌：上涨家数占比 %.1f%%，多数股票同向。" % (up_ratio * 100.0)
    elif median > 0 and up_ratio < 0.5:
        structure = "二八分化：中位数 %+.2f%% 为正，但上涨家数不足一半。" % median
    elif median < 0 and up_ratio > 0.5:
        structure = "个股强于指数：上涨家数超过一半，但中位数 %+.2f%% 仍为负。" % median
    else:
        structure = "分化震荡：上涨家数占比 %.1f%%，中位数 %+.2f%%。" % (up_ratio * 100.0, median)
    payload = {
        "source": source,
        "source_label": "新浪财经 · 沪深 A 股快照" if source == "sina_hs_a" else source,
        "as_of": as_of or _now_iso(),
        "total": total,
        "up": up,
        "down": down,
        "flat": flat,
        "up_ratio": up_ratio,
        "down_ratio": float(down) / total if total else 0.0,
        "median_pct": median,
        "mean_pct": mean,
        "gt3": sum(1 for value in changes if value > 3.0),
        "lt3": sum(1 for value in changes if value < -3.0),
        "limit_up": limit_up,
        "limit_down": limit_down,
        "limit_method": "按代码/ST 的涨跌停幅度阈值估算（未校验封单）",
        "distribution": distribution,
        "temperature": temperature,
        "structure": structure,
        "ma20_above_ratio": None,
        "ma20_note": "全市场 20 日均线需要 5000+ 只历史 K 线，当前未接入、未计算；不估算、不冒充。",
    }
    return payload


def compute_temperature(
    up: int,
    down: int,
    limit_up: int,
    limit_down: int,
    median_pct: float,
) -> dict:
    """Blend breadth, limit balance and median into a bounded 0-100 score.

    Weights: 55% up/down breadth, 25% limit-up/down balance, 20% median.
    A Laplace +1 keeps the limit component defined on quiet days. The score is
    a display aid, not a probability or a trading signal.
    """
    up = max(0, int(up or 0))
    down = max(0, int(down or 0))
    limit_up = max(0, int(limit_up or 0))
    limit_down = max(0, int(limit_down or 0))
    breadth = 100.0 * up / (up + down) if (up + down) else 50.0
    limit = 100.0 * (limit_up + 1.0) / (limit_up + limit_down + 2.0)
    median_component = 50.0 + 10.0 * float(median_pct or 0.0)
    score = 0.55 * breadth + 0.25 * limit + 0.20 * median_component
    score = round(max(0.0, min(100.0, score)), 1)
    if score < 30.0:
        label, tone = "冰点", "cold"
    elif score > 70.0:
        label, tone = "过热", "hot"
    else:
        label, tone = "震荡", "neutral"
    return {
        "score": score,
        "label": label,
        "tone": tone,
        "components": {
            "breadth": round(breadth, 2),
            "limit_balance": round(limit, 2),
            "median": round(median_component, 2),
        },
    }


def get_market_breadth(force: bool = False) -> dict:
    """Fetch all A-share quotes and compute breadth in memory (no disk cache)."""
    if not force:
        cached = _cache_get("breadth:sina", BREADTH_TTL_SECONDS)
        if cached is not None:
            return cached
    try:
        rows = _fetch_sina_all_rows()
        payload = summarize_breadth(rows, source="sina_hs_a")
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, MarketDataError):
            raise
        raise MarketDataError("全市场快照获取失败：%s: %s" % (type(exc).__name__, exc))
    _cache_set("breadth:sina", payload)
    return payload
