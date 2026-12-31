# -*- coding: utf-8 -*-
"""V6.0 宏观自动抓取引擎（只抓公开行情，不接实盘、不写 PIT 缓存）。

一次运行把 8 个外盘 / 汇率指标抓成结构化快照：

    富时中国A50期货 / 纳指期货 / 标普500期货 / VIX / 黄金 / 原油 /
    美元兑离岸人民币 / 美元指数

数据源优先级
------------
1. akshare（已安装时）—— 覆盖 COMEX 黄金、NYMEX 原油的实时行情；
2. 新浪 hq（https://hq.sinajs.cn，免密钥，GBK）—— 8 项全覆盖；
3. 腾讯 qt（https://qt.gtimg.cn，免密钥，GBK）—— 覆盖 ES / CL / GC 等外盘期货。

实测结论（2026-10-31）：新浪 hf_ 系列需要 Referer 头；美元指数在新浪代码是
DINIW（hf_DX / hf_DXY / fx_sdxy 均返回空）；akshare 1.20.2 的
futures_foreign_commodity_realtime 只认 COMEX / NYMEX 这类外盘品种代码，
不覆盖 A50 / 纳指 / 标普 / VIX / 汇率，也不提供美元指数实时接口。

任何一档失败都会降级到下一档；全部失败只记 errors，函数绝不抛异常，
调用方（CLI / 后台任务 / UI）永远拿到一个 schema 合法、可展示的部分成功快照。

快照落盘
--------
宏观信息/auto_macro_snapshot.json（UTF-8、原子写、schema macro.auto.v1）::

    {
        "schema": "macro.auto.v1",
        "fetched_at": "2026-11-01T01:40:00+08:00",
        "items": {"a50": {...}, ...},
        "errors": [{"stage": "sina", "detail": "..."}],
        "ok_count": 8,
        "fail_count": 0
    }

每个 item 恒定包含 key/label/last/chg_pct/data_date/source/ok/error；
取不到的指标也占位（ok=False、last=None），方便 UI 与规则层稳定遍历。

约定与安全
----------
* chg_pct 是小数（0.0123 == +1.23%），与 workbench.core.macro_fetcher 的
  overseas 字段口径一致；取不到时为 None（例如新浪美元指数没有昨收字段）。
* 本模块只读公开行情，不读、不打印、不落盘任何密钥。
* 不接实盘 / QMT，不写 PIT 缓存，不改撮合或 T+1 行为。
"""
from __future__ import annotations

import copy
import csv
import html as html_lib
import importlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
    as_completed,
    wait,
)
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from . import hithink_api, runtime_flags

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MACRO_DIR = ROOT / "宏观信息"

SCHEMA_VERSION = "macro.auto.v1"
SNAPSHOT_NAME = "auto_macro_snapshot.json"

SINA_ENDPOINT = "https://hq.sinajs.cn/list="
TENCENT_ENDPOINT = "https://qt.gtimg.cn/q="
HTTP_TIMEOUT = 10.0
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Referer": "https://finance.sina.com.cn",
}

# 指标清单：顺序即快照 items 的输出顺序。
# layout: hf = 新浪/腾讯外盘期货；fx = 新浪汇率；dxy = 新浪美元指数。
ITEMS: Tuple[Dict[str, Any], ...] = (
    {"key": "a50", "label": "富时中国A50期货", "layout": "hf", "sina": "hf_CHA50CFD", "tencent": "hf_CHA50CFD"},
    {"key": "nq100", "label": "纳指期货（NQ）", "layout": "hf", "sina": "hf_NQ", "tencent": "hf_NQ"},
    {"key": "spx", "label": "标普500期货（ES）", "layout": "hf", "sina": "hf_ES", "tencent": "hf_ES"},
    {"key": "vix", "label": "VIX恐慌指数期货", "layout": "hf", "sina": "hf_VX", "tencent": "hf_VX"},
    {"key": "gold", "label": "黄金（COMEX）", "layout": "hf", "sina": "hf_GC", "tencent": "hf_GC", "akshare": "GC"},
    {"key": "oil", "label": "原油（WTI）", "layout": "hf", "sina": "hf_CL", "tencent": "hf_CL", "akshare": "CL"},
    {"key": "cnh", "label": "美元兑离岸人民币", "layout": "fx", "sina": "fx_susdcnh", "tencent": "fx_susdcnh"},
    {"key": "dxy", "label": "美元指数", "layout": "dxy", "sina": "DINIW", "tencent": "DINIW"},
)

ITEM_KEYS: Tuple[str, ...] = tuple(spec["key"] for spec in ITEMS)
SPECS_BY_KEY: Dict[str, Dict[str, Any]] = {spec["key"]: spec for spec in ITEMS}

# akshare 外盘品种代码 -> 行情表里的中文名称。
AKSHARE_NAMES: Dict[str, str] = {"GC": "COMEX黄金", "CL": "NYMEX原油"}

DEFAULT_PROVIDER_ORDER: Tuple[str, ...] = ("akshare", "sina", "tencent")

# V6.1 derivatives: three CFFEX index futures + aluminium cost proxy.
INDEX_FUTURES: Tuple[str, ...] = ("IF", "IH", "IM")
FUTURES_LOOKBACK_DAYS = 8
FUTURES_EDGE_THRESHOLD = 0.0005  # 5 bps of absolute basis rate
COMMODITY_SYMBOL = "AL0"
COMMODITY_LABEL = "沪铝"
COMMODITY_SENSITIVITY_PATH = ROOT / "config" / "commodity_sensitivity.yaml"

# V6.3: full commodity board.  Each item is fetched independently so one
# unavailable symbol never blocks the rest of the board.
COMMODITY_SPECS: Tuple[Dict[str, Any], ...] = (
    {"symbol": "SC0", "name": "原油", "group": "能源化工", "unit": "元/桶", "inventory_name": ""},
    {"symbol": "SA0", "name": "纯碱", "group": "能源化工", "unit": "元/吨", "inventory_name": "纯碱"},
    {"symbol": "MA0", "name": "甲醇", "group": "能源化工", "unit": "元/吨", "inventory_name": "甲醇"},
    {"symbol": "CU0", "name": "沪铜", "group": "有色金属", "unit": "元/吨", "inventory_name": "沪铜"},
    {"symbol": "AL0", "name": "沪铝", "group": "有色金属", "unit": "元/吨", "inventory_name": "沪铝", "shfe_key": "铝"},
    {"symbol": "LC0", "name": "碳酸锂", "group": "有色金属", "unit": "元/吨", "inventory_name": "碳酸锂"},
    {"symbol": "RB0", "name": "螺纹钢", "group": "黑色系", "unit": "元/吨", "inventory_name": "螺纹钢"},
    {"symbol": "I0", "name": "铁矿石", "group": "黑色系", "unit": "元/吨", "inventory_name": "铁矿石"},
    {"symbol": "LH0", "name": "生猪", "group": "农产品", "unit": "元/吨", "inventory_name": "生猪"},
    {"symbol": "M0", "name": "豆粕", "group": "农产品", "unit": "元/吨", "inventory_name": "豆粕"},
)
COMMODITY_SPEC_BY_SYMBOL: Dict[str, Dict[str, Any]] = {
    spec["symbol"]: spec for spec in COMMODITY_SPECS
}
COMMODITY_ALERT_THRESHOLD = 0.05
COMMODITY_FETCH_WORKERS = 10  # 10 independent commodity fetches run in parallel
COMMODITY_LOOKBACK_DAYS = 20
COMMODITY_TIMEOUT = 35.0  # V6.5.1: no more 8s blanket timeout
COMMODITY_AKSHARE_TIMEOUT = (5.0, 30.0)
DOMESTIC_TIMEOUT = 35.0
DOMESTIC_AKSHARE_TIMEOUT = (5.0, 30.0)
EASTMONEY_MACRO_ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EASTMONEY_MACRO_TIMEOUT = 12.0
# Kept for explicit/legacy callers only; V6.5.1 production never uses the
# World Bank annual series as a substitute for monthly China CPI.
WORLD_BANK_CPI_SERIES = "FP.CPI.TOTL.ZG"
WORLD_BANK_TIMEOUT = 8.0

# V6.4.1: last-good section caches.  They are separate from the page cache so
# a failed refresh can never overwrite the last successful raw section.
MACRO_CACHE_DIR = ROOT / "data" / "cache"
COMMODITY_CACHE_PATH = MACRO_CACHE_DIR / "commodity_matrix.json"
DOMESTIC_CACHE_PATH = MACRO_CACHE_DIR / "domestic_macro.json"
TENCENT_HF_ENDPOINT = "https://qt.gtimg.cn/q=hf_GC,hf_SI,hf_CL,hf_AL,hf_CU"
TENCENT_HF_ITEMS: Tuple[Dict[str, str], ...] = (
    {"code": "hf_GC", "symbol": "GC0", "name": "黄金（外盘）"},
    {"code": "hf_SI", "symbol": "SI0", "name": "白银（外盘）"},
    {"code": "hf_CL", "symbol": "CL0", "name": "原油（外盘）"},
    {"code": "hf_AL", "symbol": "AL0", "name": "沪铝（外盘映射）"},
    {"code": "hf_CU", "symbol": "CU0", "name": "沪铜（外盘映射）"},
)
_SINA_RE = re.compile(r'var hq_str_([A-Za-z0-9_]+)="([^"]*)"')
_TENCENT_RE = re.compile(r'v_([A-Za-z0-9_]+)="([^"]*)"')
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")

Provider = Callable[..., Tuple[Dict[str, Dict[str, Any]], List[str]]]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def snapshot_path(macro_dir: Optional[Path] = None) -> Path:
    """快照路径：默认 宏观信息/auto_macro_snapshot.json。"""
    base = Path(macro_dir) if macro_dir is not None else DEFAULT_MACRO_DIR
    return base / SNAPSHOT_NAME


DEFAULT_SNAPSHOT_PATH = snapshot_path()


def _now(now: Optional[datetime] = None) -> datetime:
    return now or datetime.now().astimezone()


def _as_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _num(value: Any) -> Optional[float]:
    """宽松转 float；空串 / None / bool / nan / inf 一律 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _frac_from_percent(value: Any) -> Optional[float]:
    """百分数 -> 小数：-3.65 -> -0.0365。"""
    number = _num(value)
    if number is None:
        return None
    return round(number / 100.0, 8)


def _date_text(value: Any) -> str:
    """只接受 YYYY-MM-DD 形式的日期，其他返回空串。"""
    text = _as_text(value)
    match = _DATE_RE.match(text)
    if not match:
        return ""
    year, month, day = (int(part) for part in match.groups())
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return ""
    return text


def _pick_date(fields: List[str], preferred: Optional[int] = None) -> str:
    """取行情字段里的交易日期：优先指定下标，否则扫第一个合法日期。"""
    if preferred is not None and 0 <= preferred < len(fields):
        value = _date_text(fields[preferred])
        if value:
            return value
    for field in fields:
        value = _date_text(field)
        if value:
            return value
    return ""


def _make_item(
    key: str,
    label: str,
    *,
    last: Optional[float] = None,
    chg_pct: Optional[float] = None,
    data_date: str = "",
    source: str = "",
    ok: bool = False,
    error: str = "",
) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "last": None if last is None else round(float(last), 6),
        "chg_pct": None if chg_pct is None else round(float(chg_pct), 8),
        "data_date": data_date,
        "source": source,
        "ok": bool(ok),
        "error": _as_text(error),
    }


def _http_get(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT,
    encoding: str = "gbk",
) -> Tuple[Optional[str], str]:
    """GET 一段行情文本；任何异常都变成 (None, 错误文本)，绝不抛。"""
    try:
        request = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
        return raw.decode(encoding, "replace"), ""
    except Exception as exc:  # noqa: BLE001 - 网络必须软失败
        return None, "%s: %s" % (type(exc).__name__, exc)



# ---------------------------------------------------------------------------
# V6.4.1: bounded upstream calls, section caches and degradation metadata
# ---------------------------------------------------------------------------
_HTTP_TIMEOUT_LOCK = threading.Lock()
_HTTP_TIMEOUT_PATCHED = False
_HTTP_TIMEOUT_LOCAL = threading.local()


def _install_http_timeout_patch() -> None:
    """Patch requests/curl_cffi session calls with a thread-local timeout.

    AkShare 1.20.2 does not expose set_timeout.  Its transports still go
    through requests or curl_cffi.requests; the patch only supplies a timeout
    when the caller did not, so it cannot override explicit settings.
    """
    global _HTTP_TIMEOUT_PATCHED
    with _HTTP_TIMEOUT_LOCK:
        if _HTTP_TIMEOUT_PATCHED:
            return
        _HTTP_TIMEOUT_PATCHED = True
        try:
            import requests

            original = requests.sessions.Session.request

            def _request(self: Any, method: str, url: str, **kwargs: Any) -> Any:
                if kwargs.get("timeout") is None:
                    kwargs["timeout"] = getattr(_HTTP_TIMEOUT_LOCAL, "value", (5.0, 30.0))
                return original(self, method, url, **kwargs)

            requests.sessions.Session.request = _request
        except Exception:  # noqa: BLE001 - optional dependency
            pass
        try:
            from curl_cffi import requests as curl_requests

            original_curl = curl_requests.Session.request

            def _curl_request(self: Any, method: str, url: str, **kwargs: Any) -> Any:
                if kwargs.get("timeout") is None:
                    kwargs["timeout"] = getattr(_HTTP_TIMEOUT_LOCAL, "value", (5.0, 30.0))
                return original_curl(self, method, url, **kwargs)

            curl_requests.Session.request = _curl_request
        except Exception:  # noqa: BLE001 - optional dependency
            pass


@contextmanager
def _akshare_timeout(value: Tuple[float, float] = COMMODITY_AKSHARE_TIMEOUT) -> Iterator[None]:
    """Bound AkShare for the current thread; fall back to transport patching."""
    akshare = _load_akshare()
    setter = getattr(akshare, "set_timeout", None)
    if callable(setter):
        try:
            setter(value)
        except Exception:  # noqa: BLE001
            setter = None
    if not callable(setter):
        _install_http_timeout_patch()
    previous = getattr(_HTTP_TIMEOUT_LOCAL, "value", None)
    _HTTP_TIMEOUT_LOCAL.value = value
    try:
        yield
    finally:
        if previous is None:
            try:
                delattr(_HTTP_TIMEOUT_LOCAL, "value")
            except AttributeError:
                pass
        else:
            _HTTP_TIMEOUT_LOCAL.value = previous


def _cache_generated_at(section: Dict[str, Any], path: Path) -> str:
    text = _as_text(section.get("generated_at")) or _as_text(section.get("as_of"))
    if text:
        return text
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    except Exception:  # noqa: BLE001
        return ""


def _read_section_cache(path: Path, *, reason: str = "") -> Optional[Dict[str, Any]]:
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict):
        return None
    items = payload.get("items")
    if not payload.get("available") and not items:
        return None
    section = copy.deepcopy(payload)
    generated = _cache_generated_at(section, target)
    section["available"] = True
    section["cache_generated_at"] = generated
    section["degraded"] = True
    section["carried_forward"] = True
    section["source_label"] = "本地缓存"
    section["fallback_reason"] = _as_text(reason)
    return section


def _write_section_cache(path: Path, section: Dict[str, Any]) -> Optional[str]:
    if not isinstance(section, dict) or not section.get("available"):
        return None
    target = Path(path)
    payload = copy.deepcopy(section)
    payload.pop("cache_generated_at", None)
    payload["generated_at"] = _as_text(payload.get("generated_at")) or _now().isoformat(timespec="seconds")
    tmp: Optional[Path] = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        tmp = None
        return str(target)
    except Exception as exc:  # noqa: BLE001 - cache write must never block the page
        section["cache_error"] = "%s: %s" % (type(exc).__name__, exc)
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        return None


def _attach_source_meta(
    section: Dict[str, Any],
    *,
    source_label: str,
    fallback_chain: Optional[List[str]] = None,
    degraded: bool = False,
    reason: str = "",
    cache_generated_at: str = "",
) -> Dict[str, Any]:
    section["source_label"] = _as_text(source_label)
    section["fallback_chain"] = list(fallback_chain or [])
    section["degraded"] = bool(degraded)
    if reason:
        section["fallback_reason"] = _as_text(reason)
        section["reason"] = _as_text(reason)
    if cache_generated_at:
        section["cache_generated_at"] = _as_text(cache_generated_at)
    return section


# ---------------------------------------------------------------------------
# 报文解析
# ---------------------------------------------------------------------------
def _parse_script(text: Optional[str], pattern: "re.Pattern[str]") -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not text:
        return out
    for match in pattern.finditer(text):
        body = match.group(2).strip()
        if body:
            out[match.group(1)] = body.split(",")
    return out


def parse_sina_script(text: Optional[str]) -> Dict[str, List[str]]:
    """解析 var hq_str_<code>="..."；空串（如 hf_DX）直接丢弃。"""
    return _parse_script(text, _SINA_RE)


def parse_tencent_script(text: Optional[str]) -> Dict[str, List[str]]:
    """解析 v_<code>="..."。"""
    return _parse_script(text, _TENCENT_RE)




def parse_tencent_hf_quotes(text: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Parse hf_GC/hf_SI/hf_CL quotes in both real-world layouts.

    Tencent currently returns comma-separated 14-field hf_ quotes; the task
    documentation describes the older tilde-separated 33-field stock layout.
    Both are accepted so a vendor format change cannot silently zero the card.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not text:
        return out
    for match in _TENCENT_RE.finditer(text):
        code = match.group(1)
        body = match.group(2).strip()
        if not body:
            continue
        if "~" in body:
            fields = body.split("~")
            last = _num(fields[3]) if len(fields) > 3 else None
            prev = _num(fields[4]) if len(fields) > 4 else None
            chg = _frac_from_percent(fields[32]) if len(fields) > 32 else None
            day = _pick_date(fields, 30)
        else:
            fields = body.split(",")
            last = _num(fields[0]) if fields else None
            prev = _num(fields[2]) if len(fields) > 2 else None
            chg = _frac_from_percent(fields[1]) if len(fields) > 1 else None
            day = _pick_date(fields, 12)
        if last is None or last <= 0:
            continue
        if chg is None and prev and prev > 0:
            chg = round(last / prev - 1.0, 8)
        out[code] = {"last": last, "prev": prev, "chg_pct": chg, "data_date": day}
    return out


def _tencent_commodity_item(
    meta: Dict[str, str], quote: Dict[str, Any], *, now: Optional[datetime] = None
) -> Dict[str, Any]:
    label = _as_text(meta.get("name")) or _as_text(meta.get("symbol"))
    last = _num(quote.get("last"))
    chg = _num(quote.get("chg_pct"))
    day = _as_text(quote.get("data_date"))
    summary = "%s %s %.4f" % (label, _as_text(meta.get("symbol")), float(last or 0.0))
    if chg is not None:
        summary += "，涨跌幅 %+.2f%%" % (chg * 100.0)
    return {
        "available": True,
        "symbol": _as_text(meta.get("symbol")),
        "name": label,
        "group": "外盘",
        "unit": "",
        "as_of": day,
        "close": last,
        "change_1d": chg,
        "change_5d": None,
        "change_20d": None,
        "atr14": None,
        "atr_pct": None,
        "ma20": None,
        "trend": "缺失",
        "inventory": None,
        "inventory_date": "",
        "inventory_change": None,
        "inventory_5d_change": None,
        "inventory_trend": "缺失",
        "cost_signal": "仅外盘实时价，库存与趋势暂缺",
        "price_ok": True,
        "inventory_ok": False,
        "summary": summary,
        "reason": "",
        "errors": [],
        "source": "腾讯外盘 hf_GC/hf_SI/hf_CL/hf_AL/hf_CU",
        "generated_at": _now(now).isoformat(timespec="seconds"),
    }


def fetch_tencent_commodities(
    *,
    now: Optional[datetime] = None,
    timeout: float = 5.0,
    http_get: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Tencent external gold/silver/oil fallback; never raises."""
    now_dt = _now(now)
    try:
        if http_get is None:
            text, error = _http_get(TENCENT_HF_ENDPOINT, timeout=timeout, encoding="gbk")
        else:
            raw = http_get(TENCENT_HF_ENDPOINT)
            if isinstance(raw, tuple):
                text, error = raw[0], (_as_text(raw[1]) if len(raw) > 1 else "")
            elif isinstance(raw, bytes):
                text, error = raw.decode("gbk", "replace"), ""
            else:
                text, error = _as_text(raw), ""
        if error:
            raise RuntimeError(error)
        quotes = parse_tencent_hf_quotes(text)
    except Exception as exc:  # noqa: BLE001 - fallback is advisory
        return {
            "available": False,
            "items": [],
            "count": 0,
            "ok_count": 0,
            "fail_count": len(TENCENT_HF_ITEMS),
            "reason": "腾讯外盘失败：%s: %s" % (type(exc).__name__, exc),
            "errors": ["腾讯外盘失败：%s: %s" % (type(exc).__name__, exc)],
            "source": "腾讯外盘",
            "source_label": "腾讯外盘",
            "generated_at": now_dt.isoformat(timespec="seconds"),
        }
    items = []
    for meta in TENCENT_HF_ITEMS:
        quote = quotes.get(meta["code"])
        if quote:
            items.append(_tencent_commodity_item(meta, quote, now=now_dt))
    return {
        "available": bool(items),
        "items": items,
        "count": len(items),
        "ok_count": len(items),
        "fail_count": max(0, len(TENCENT_HF_ITEMS) - len(items)),
        "reason": "" if items else "腾讯外盘未返回可解析报价",
        "errors": [] if items else ["腾讯外盘未返回可解析报价"],
        "source": "腾讯外盘",
        "source_label": "腾讯外盘",
        "generated_at": now_dt.isoformat(timespec="seconds"),
    }


def _layout_values(spec: Dict[str, Any], fields: List[str]) -> Tuple[Optional[float], Optional[float], str]:
    """按品种字段布局取出 (last, chg_pct, data_date)。

    实测字段布局（新浪/腾讯）：
    * hf_：0 最新价 / 1 涨跌幅(百分数,可能为空) / 7 昨日结算价 / 12 日期；
    * fx_：1 最新价 / 10 涨跌幅(百分数) / 17 日期；
    * DINIW：1 最新价 / 无涨跌幅 / 10 日期；8 是重复的最新价，做兜底。
    """
    layout = _as_text(spec.get("layout")) or "hf"

    if layout == "fx":
        last = _num(fields[1]) if len(fields) > 1 else None
        if last is None and len(fields) > 8:
            last = _num(fields[8])
        chg = _frac_from_percent(fields[10]) if len(fields) > 10 else None
        return last, chg, _pick_date(fields, 17)

    if layout == "dxy":
        last = _num(fields[1]) if len(fields) > 1 else None
        if last is None and len(fields) > 8:
            last = _num(fields[8])
        return last, None, _pick_date(fields, 10)

    last = _num(fields[0]) if fields else None
    prev = _num(fields[7]) if len(fields) > 7 else None
    chg = _frac_from_percent(fields[1]) if len(fields) > 1 else None
    if chg is None and last and prev and prev > 0:
        chg = round(last / prev - 1.0, 8)
    return last, chg, _pick_date(fields, 12)


def item_from_fields(spec: Dict[str, Any], fields: Optional[List[str]], *, source: str = "") -> Dict[str, Any]:
    """把一条原始行情字段转成 item；取不到时返回 ok=False + error。"""
    key = _as_text(spec.get("key"))
    label = _as_text(spec.get("label")) or key
    if not fields:
        return _make_item(key, label, source=source, ok=False, error="%s 无数据" % (source or "数据源"))
    last, chg, data_date = _layout_values(spec, fields)
    if last is None or last <= 0:
        return _make_item(key, label, source=source, ok=False, error="%s 最新价无效" % (source or "数据源"))
    return _make_item(
        key,
        label,
        last=last,
        chg_pct=chg,
        data_date=data_date,
        source=source,
        ok=True,
    )


# ---------------------------------------------------------------------------
# 数据源（provider）
# ---------------------------------------------------------------------------
def _load_akshare() -> Any:
    """惰性导入 akshare（约 1 秒）；没装或导入失败返回 None。"""
    try:
        return importlib.import_module("akshare")
    except Exception:  # noqa: BLE001 - 可选依赖
        return None


def _row_dicts(table: Any) -> List[Dict[str, Any]]:
    """把 DataFrame / list[dict] 统一成 list[dict]。"""
    if table is None:
        return []
    if isinstance(table, list):
        return [row for row in table if isinstance(row, dict)]
    to_dict = getattr(table, "to_dict", None)
    if callable(to_dict):
        try:
            records = to_dict("records")
        except Exception:  # noqa: BLE001
            return []
        if isinstance(records, list):
            return [row for row in records if isinstance(row, dict)]
    return []


def _match_row(rows: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    for row in rows:
        if _as_text(row.get("名称")) == name:
            return row
    for row in rows:
        row_name = _as_text(row.get("名称"))
        if name and row_name and name in row_name:
            return row
    return None


def _provider_akshare(
    specs: List[Dict[str, Any]],
    *,
    timeout: float = HTTP_TIMEOUT,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """akshare 外盘期货实时行情（覆盖 COMEX黄金 / NYMEX原油）。"""
    wanted = [(spec, _as_text(spec.get("akshare"))) for spec in specs if spec.get("akshare")]
    if not wanted:
        return {}, []
    akshare = _load_akshare()
    if akshare is None:
        return {}, ["akshare 未安装或导入失败"]
    codes = [code for _, code in wanted]
    try:
        table = akshare.futures_foreign_commodity_realtime(symbol=codes)
    except Exception as exc:  # noqa: BLE001 - 上游接口随时可能变
        return {}, ["akshare 外盘实时行情失败：%s: %s" % (type(exc).__name__, exc)]
    rows = _row_dicts(table)
    if not rows:
        return {}, ["akshare 外盘实时行情返回空表"]
    items: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for spec, code in wanted:
        label = spec["label"]
        row = _match_row(rows, AKSHARE_NAMES.get(code, code))
        if row is None:
            errors.append("%s akshare 未返回该品种（%s）" % (label, code))
            continue
        last = _num(row.get("最新价"))
        if last is None or last <= 0:
            errors.append("%s akshare 最新价无效" % label)
            continue
        items[spec["key"]] = _make_item(
            spec["key"],
            label,
            last=last,
            chg_pct=_frac_from_percent(row.get("涨跌幅")),
            data_date=_date_text(row.get("日期")),
            source="akshare",
            ok=True,
        )
    return items, errors


def _provider_sina(
    specs: List[Dict[str, Any]],
    *,
    timeout: float = HTTP_TIMEOUT,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """新浪 hq 行情（一次批量请求，覆盖全部 8 项）。"""
    getter = http_get or _http_get
    codes = [_as_text(spec.get("sina")) for spec in specs if spec.get("sina")]
    if not codes:
        return {}, []
    text, error = getter(SINA_ENDPOINT + ",".join(codes), timeout=timeout, encoding="gbk")
    if text is None:
        return {}, ["sina 请求失败：%s" % (error or "unknown")]
    data = parse_sina_script(text)
    items: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for spec in specs:
        code = _as_text(spec.get("sina"))
        if not code:
            continue
        item = item_from_fields(spec, data.get(code), source="sina")
        if item["ok"]:
            items[item["key"]] = item
        else:
            errors.append("%s %s" % (item["label"], item["error"]))
    return items, errors


def _provider_tencent(
    specs: List[Dict[str, Any]],
    *,
    timeout: float = HTTP_TIMEOUT,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """腾讯 qt 行情（兜底，实测覆盖 ES / CL / GC 等外盘期货）。"""
    getter = http_get or _http_get
    codes = [_as_text(spec.get("tencent")) for spec in specs if spec.get("tencent")]
    if not codes:
        return {}, []
    text, error = getter(TENCENT_ENDPOINT + ",".join(codes), timeout=timeout, encoding="gbk")
    if text is None:
        return {}, ["tencent 请求失败：%s" % (error or "unknown")]
    data = parse_tencent_script(text)
    items: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for spec in specs:
        code = _as_text(spec.get("tencent"))
        if not code:
            continue
        item = item_from_fields(spec, data.get(code), source="tencent")
        if item["ok"]:
            items[item["key"]] = item
        else:
            errors.append("%s %s" % (item["label"], item["error"]))
    return items, errors


PROVIDERS: Dict[str, Provider] = {
    "akshare": _provider_akshare,
    "sina": _provider_sina,
    "tencent": _provider_tencent,
}


# ---------------------------------------------------------------------------
# V6.1 衍生品与成本端（官方期货 / AkShare 沪铝）
# ---------------------------------------------------------------------------
def _empty_futures(reason: str) -> Dict[str, Any]:
    return {
        "available": False,
        "as_of": "",
        "items": [],
        "institutions": [],
        "summary": "期货数据暂缺",
        "institution_summary": "席位数据暂缺",
        "reason": _as_text(reason) or "期货数据暂缺",
        "errors": [],
        "generated_at": _now().isoformat(timespec="seconds"),
    }


def _empty_commodity(reason: str) -> Dict[str, Any]:
    return {
        "available": False,
        "symbol": COMMODITY_SYMBOL,
        "name": COMMODITY_LABEL,
        "as_of": "",
        "summary": "沪铝数据暂缺",
        "reason": _as_text(reason) or "沪铝数据暂缺",
        "price_ok": False,
        "inventory_ok": False,
        "errors": [],
        "generated_at": _now().isoformat(timespec="seconds"),
    }


def _fmt_int(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return "{:,.0f}".format(number)


def _fmt_signed_int(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return "{:+,.0f}".format(number)


def _fmt_signed_points(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return "%+.2f" % number


def _futures_direction(rate: Optional[float]) -> str:
    if rate is None:
        return "缺失"
    if rate > 0.0001:
        return "贴水"
    if rate < -0.0001:
        return "升水"
    return "平水"


def fetch_index_futures(
    *,
    now: Optional[datetime] = None,
    lookback: int = FUTURES_LOOKBACK_DAYS,
    api: Any = None,
) -> Dict[str, Any]:
    """Fetch IF/IH/IM basis and top-20 member positions; never raises.

    Basis convention follows the official API: close_basis = spot - futures,
    so a positive rate means the futures trade at a discount (贴水).  The
    "edge" is measured on |basis rate|: a smaller absolute value is 收敛,
    a larger one is 走阔.  Every failure is returned as a structured reason
    instead of breaking the macro panel.
    """
    client = api or hithink_api
    errors: List[str] = []
    items: List[Dict[str, Any]] = []
    try:
        contracts = client.futures_main_contracts(INDEX_FUTURES)
    except Exception as exc:  # noqa: BLE001 - advisory data only
        return {
            **_empty_futures("%s: %s" % (type(exc).__name__, exc)),
            "errors": ["主力合约：%s: %s" % (type(exc).__name__, exc)],
            "generated_at": _now(now).isoformat(timespec="seconds"),
        }

    by_variety: Dict[str, Dict[str, Any]] = {}
    for row in contracts or []:
        if not isinstance(row, dict):
            continue
        code = _as_text(row.get("variety_code")).upper()
        if code in INDEX_FUTURES and code not in by_variety:
            by_variety[code] = row

    for variety in INDEX_FUTURES:
        contract = by_variety.get(variety)
        if not contract:
            errors.append("%s：未找到主力合约" % variety)
            continue
        thscode = _as_text(contract.get("thscode"))
        try:
            history = client.futures_basis_history(thscode, days=lookback)
        except Exception as exc:  # noqa: BLE001
            errors.append("%s 基差：%s: %s" % (variety, type(exc).__name__, exc))
            continue
        history = [row for row in (history or []) if isinstance(row, dict)]
        if len(history) < 2:
            errors.append("%s 基差：历史样本不足" % variety)
            continue
        latest = history[-1]
        ref = history[-6] if len(history) >= 6 else history[0]
        rate = _num(latest.get("close_basis_rate"))
        ref_rate = _num(ref.get("close_basis_rate"))
        if rate is None or ref_rate is None:
            errors.append("%s 基差率缺失" % variety)
            continue
        rate_fraction = round(rate / 100.0, 8)
        ref_fraction = round(ref_rate / 100.0, 8)
        # Positive = discount (spot above futures).  Convergence means the
        # absolute mispricing shrinks, whichever side of zero it sits on.
        abs_change = round(abs(rate_fraction) - abs(ref_fraction), 8)
        if abs_change < -FUTURES_EDGE_THRESHOLD:
            edge = "收敛"
        elif abs_change > FUTURES_EDGE_THRESHOLD:
            edge = "走阔"
        else:
            edge = "持平"
        state = _futures_direction(rate_fraction)
        sessions = len(history) - 1
        if len(history) >= 6:
            sessions = 5
        basis_points = _num(latest.get("close_basis"))
        text = "%s %s %s 点（%.2f%%），较%d个交易日前%s %.2fpct" % (
            _as_text(contract.get("ticker")) or thscode,
            state,
            "%.2f" % basis_points if basis_points is not None else "-",
            rate_fraction * 100.0,
            sessions,
            edge,
            abs(abs_change) * 100.0,
        )
        series = [
            {
                "date": _as_text(row.get("date")),
                "basis": _num(row.get("close_basis")),
                "basis_rate": (
                    round(_num(row.get("close_basis_rate")) / 100.0, 8)
                    if _num(row.get("close_basis_rate")) is not None else None
                ),
            }
            for row in history
        ]
        items.append({
            "variety": variety,
            "contract": _as_text(contract.get("ticker")) or thscode,
            "thscode": thscode,
            "date": _as_text(latest.get("date")),
            "ref_date": _as_text(ref.get("date")),
            "basis_points": basis_points,
            "basis_rate": rate_fraction,
            "basis_rate_pct": round(rate_fraction * 100.0, 4),
            "basis_state": state,
            "edge": edge,
            "abs_change_pct_points": round(abs_change * 100.0, 4),
            "sessions": sessions,
            "series": series,
            "text": text,
        })

    institutions: List[Dict[str, Any]] = []
    positions_date = max((item.get("date") or "" for item in items), default="")
    try:
        positions = client.futures_positions_daily(
            positions_date or None, INDEX_FUTURES
        )
    except Exception as exc:  # noqa: BLE001
        positions = []
        errors.append("品种持仓：%s: %s" % (type(exc).__name__, exc))
    try:
        companies = client.futures_company_positions(
            positions_date or None, INDEX_FUTURES
        )
    except Exception as exc:  # noqa: BLE001
        companies = []
        errors.append("席位持仓：%s: %s" % (type(exc).__name__, exc))

    positions_by: Dict[str, Dict[str, Any]] = {
        _as_text(row.get("variety_code")).upper(): row
        for row in (positions or [])
        if isinstance(row, dict)
    }
    for variety in INDEX_FUTURES:
        rows = [
            row for row in (companies or [])
            if isinstance(row, dict)
            and _as_text(row.get("variety_code")).upper() == variety
        ]
        if not rows:
            continue
        rows.sort(
            key=lambda row: (
                (_num(row.get("long_position")) or 0.0)
                + (_num(row.get("short_position")) or 0.0),
                _num(row.get("volume")) or 0.0,
            ),
            reverse=True,
        )
        top = rows[:20]
        long_pos = sum(_num(row.get("long_position")) or 0.0 for row in top)
        short_pos = sum(_num(row.get("short_position")) or 0.0 for row in top)
        net_pos = sum(_num(row.get("net_position")) or 0.0 for row in top)
        long_chg = sum(_num(row.get("long_position_change")) or 0.0 for row in top)
        short_chg = sum(_num(row.get("short_position_change")) or 0.0 for row in top)
        net_chg = sum(_num(row.get("net_position_change")) or 0.0 for row in top)
        short_bias = "空单增加" if short_chg > 0 else ("空单减少" if short_chg < 0 else "空单持平")
        net_bias = "净空增加" if net_chg < 0 else ("净空减少" if net_chg > 0 else "净持仓持平")
        text = "%s 前20席位空单 %s 手（%s），净持仓 %s 手（%s %s 手）" % (
            variety,
            _fmt_int(short_pos),
            _fmt_signed_int(short_chg),
            _fmt_signed_int(net_pos),
            net_bias,
            _fmt_int(abs(net_chg)),
        )
        institutions.append({
            "variety": variety,
            "date": positions_date or _as_text(top[0].get("date")),
            "companies": len(top),
            "long_position": int(long_pos),
            "short_position": int(short_pos),
            "net_position": int(net_pos),
            "long_change": int(long_chg),
            "short_change": int(short_chg),
            "net_change": int(net_chg),
            "short_bias": short_bias,
            "net_bias": net_bias,
            "whole_market": positions_by.get(variety) or {},
            "text": text,
        })

    if not items and not institutions:
        result = _empty_futures("；".join(errors) or "官方期货接口无数据")
        result["errors"] = errors
        result["generated_at"] = _now(now).isoformat(timespec="seconds")
        return result

    return {
        "available": bool(items),
        "as_of": max(
            [item.get("date") or "" for item in items]
            + [inst.get("date") or "" for inst in institutions]
        ),
        "items": items,
        "institutions": institutions,
        "summary": "；".join(item["text"] for item in items) or "期货基差数据暂缺",
        "institution_summary": "；".join(inst["text"] for inst in institutions) or "席位数据暂缺",
        "reason": "；".join(errors),
        "errors": errors,
        "generated_at": _now(now).isoformat(timespec="seconds"),
    }


def _akshare_day(value: Any) -> str:
    """Normalise AkShare date columns (Timestamp / ms epoch / yyyyMMdd)."""
    if value is None:
        return ""
    try:
        if hasattr(value, "strftime"):
            return value.strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        pass
    text = _as_text(value)
    if not text:
        return ""
    if re.fullmatch(r"\d{13}", text):
        try:
            return datetime.fromtimestamp(int(text) / 1000.0).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return ""
    if re.fullmatch(r"\d{8}", text):
        return "%s-%s-%s" % (text[:4], text[4:6], text[6:])
    if _DATE_RE.match(text):
        return text
    return text[:10] if _DATE_RE.match(text[:10]) else ""


def _mean(values: List[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


def fetch_commodity_aluminum(
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
) -> Dict[str, Any]:
    """Fetch AL0 daily bars, ATR, and SHFE aluminium inventory; never raises."""
    ak = akshare if akshare is not None else _load_akshare()
    if ak is None:
        return _empty_commodity("AkShare 未安装或导入失败")
    errors: List[str] = []
    today = _now(now)
    price_rows: List[Dict[str, Any]] = []
    try:
        table = ak.futures_main_sina(
            symbol=COMMODITY_SYMBOL,
            start_date=(today.date().replace(year=today.year - 2)).strftime("%Y%m%d"),
            end_date=today.strftime("%Y%m%d"),
        )
        for raw in _row_dicts(table):
            day = _akshare_day(raw.get("日期"))
            close = _num(raw.get("收盘价"))
            if not day or close is None or close <= 0:
                continue
            price_rows.append({
                "date": day,
                "open": _num(raw.get("开盘价")),
                "high": _num(raw.get("最高价")),
                "low": _num(raw.get("最低价")),
                "close": close,
                "volume": _num(raw.get("成交量")),
                "open_interest": _num(raw.get("持仓量")),
            })
    except Exception as exc:  # noqa: BLE001
        errors.append("沪铝日线：%s: %s" % (type(exc).__name__, exc))
    price_rows.sort(key=lambda row: row["date"])
    if len(price_rows) > 260:
        price_rows = price_rows[-260:]

    close = price_rows[-1]["close"] if price_rows else None
    as_of = price_rows[-1]["date"] if price_rows else ""
    change_1d = change_5d = change_20d = None
    atr14 = atr_pct = ma20 = None
    trend = "缺失"
    if len(price_rows) >= 2 and close:
        change_1d = close / price_rows[-2]["close"] - 1.0
    if len(price_rows) >= 6 and close:
        change_5d = close / price_rows[-6]["close"] - 1.0
    if len(price_rows) >= 21 and close:
        change_20d = close / price_rows[-21]["close"] - 1.0
    if len(price_rows) >= 20:
        ma20 = _mean([row["close"] for row in price_rows[-20:]])
    if len(price_rows) >= 15:
        trs: List[float] = []
        for index in range(len(price_rows) - 14, len(price_rows)):
            row = price_rows[index]
            prev = price_rows[index - 1]["close"]
            high = row.get("high") if row.get("high") is not None else row["close"]
            low = row.get("low") if row.get("low") is not None else row["close"]
            trs.append(max(high - low, abs(high - prev), abs(low - prev)))
        atr14 = _mean(trs)
        if atr14 is not None and close:
            atr_pct = atr14 / close
    if close and ma20 and change_20d is not None:
        if close >= ma20 * 1.01 and change_20d > 0.01:
            trend = "上行"
        elif close <= ma20 * 0.99 and change_20d < -0.01:
            trend = "下行"
        else:
            trend = "震荡"

    inventory_rows: List[Dict[str, Any]] = []
    try:
        table = ak.futures_inventory_em(symbol=COMMODITY_LABEL)
        for raw in _row_dicts(table):
            day = _akshare_day(raw.get("日期"))
            stock = _num(raw.get("库存"))
            if not day or stock is None:
                continue
            inventory_rows.append({
                "date": day,
                "inventory": stock,
                "change": _num(raw.get("增减")),
            })
    except Exception as exc:  # noqa: BLE001
        errors.append("沪铝库存：%s: %s" % (type(exc).__name__, exc))

    if not inventory_rows:
        try:
            compact = (as_of or today.strftime("%Y-%m-%d")).replace("-", "")
            receipt = ak.futures_shfe_warehouse_receipt(date=compact)
            table = receipt.get("铝") if isinstance(receipt, dict) else None
            for raw in _row_dicts(table):
                if _as_text(raw.get("ROWSTATUS")) != "2":
                    continue
                stock = _num(raw.get("WRTWGHTS"))
                if stock is None:
                    continue
                inventory_rows.append({
                    "date": as_of or _akshare_day(today),
                    "inventory": stock,
                    "change": _num(raw.get("WRTCHANGE")),
                })
        except Exception as exc:  # noqa: BLE001
            errors.append("上期所仓单：%s: %s" % (type(exc).__name__, exc))

    inventory_rows.sort(key=lambda row: row["date"])
    inventory = inventory_5d = inventory_change = None
    inventory_date = ""
    inventory_trend = "缺失"
    if inventory_rows:
        inventory_rows = inventory_rows[-60:]
        latest_inv = inventory_rows[-1]
        inventory = latest_inv["inventory"]
        inventory_date = latest_inv["date"]
        inventory_change = latest_inv.get("change")
        if inventory_change is None and len(inventory_rows) >= 2:
            inventory_change = inventory - inventory_rows[-2]["inventory"]
        if len(inventory_rows) >= 6:
            inventory_5d = inventory - inventory_rows[-6]["inventory"]
        if inventory_change is not None:
            inventory_trend = "去库" if inventory_change < 0 else ("累库" if inventory_change > 0 else "持平")

    if trend == "上行" and inventory_trend == "去库":
        cost_signal = "沪铝上行且去库，对下游铝材成本构成压制"
    elif trend == "上行":
        cost_signal = "沪铝上行，成本端压力偏强"
    elif trend == "下行":
        cost_signal = "沪铝下行，成本端压力缓解"
    elif trend == "震荡":
        cost_signal = "沪铝震荡，成本端影响偏中性"
    else:
        cost_signal = "沪铝价格趋势缺失，成本端影响无法判断"

    if not price_rows and not inventory_rows:
        result = _empty_commodity("；".join(errors) or "AkShare 沪铝接口无数据")
        result["errors"] = errors
        result["generated_at"] = today.isoformat(timespec="seconds")
        return result

    parts = []
    if close is not None:
        text = "沪铝 %s %s 元/吨" % (COMMODITY_SYMBOL, "%.0f" % close)
        if change_5d is not None:
            text += "，近5日 %+.2f%%" % (change_5d * 100.0)
        if atr14 is not None:
            text += "，ATR14 %.0f" % atr14
        parts.append(text)
    if inventory is not None:
        inv_text = "库存 %s 吨" % _fmt_int(inventory)
        if inventory_change is not None:
            inv_text += "（%s %s 吨）" % (
                "去库" if inventory_change < 0 else ("累库" if inventory_change > 0 else "持平"),
                _fmt_int(abs(inventory_change)),
            )
        parts.append(inv_text)
    if cost_signal:
        parts.append(cost_signal)

    return {
        "available": bool(price_rows or inventory_rows),
        "symbol": COMMODITY_SYMBOL,
        "name": COMMODITY_LABEL,
        "as_of": as_of or inventory_date,
        "close": close,
        "change_1d": change_1d,
        "change_5d": change_5d,
        "change_20d": change_20d,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "ma20": ma20,
        "trend": trend,
        "inventory": inventory,
        "inventory_date": inventory_date,
        "inventory_change": inventory_change,
        "inventory_5d_change": inventory_5d,
        "inventory_trend": inventory_trend,
        "cost_signal": cost_signal,
        "price_ok": bool(price_rows),
        "inventory_ok": bool(inventory_rows),
        "summary": "；".join(parts) or "沪铝数据暂缺",
        "reason": "；".join(errors),
        "errors": errors,
        "source": "AkShare futures_main_sina / futures_inventory_em",
        "generated_at": today.isoformat(timespec="seconds"),
    }


_COMMODITY_EMPTY_FIELDS = (
    "available", "symbol", "name", "group", "as_of", "close", "change_1d",
    "change_5d", "change_20d", "atr14", "atr_pct", "ma20", "trend",
    "inventory", "inventory_date", "inventory_change", "inventory_5d_change",
    "inventory_trend", "cost_signal", "price_ok", "inventory_ok", "summary",
    "reason", "errors", "source", "generated_at",
)


def commodity_spec(symbol: Any) -> Optional[Dict[str, Any]]:
    """Return one commodity spec from the V6.3 board, or None."""
    code = _as_text(symbol).upper()
    return COMMODITY_SPEC_BY_SYMBOL.get(code)


def _empty_commodity_item(
    spec: Dict[str, Any], reason: str, *, now: Optional[datetime] = None
) -> Dict[str, Any]:
    today = _now(now)
    return {
        "available": False,
        "symbol": _as_text(spec.get("symbol")),
        "name": _as_text(spec.get("name")) or _as_text(spec.get("symbol")),
        "group": _as_text(spec.get("group")),
        "as_of": "",
        "close": None,
        "change_1d": None,
        "change_5d": None,
        "change_20d": None,
        "atr14": None,
        "atr_pct": None,
        "ma20": None,
        "trend": "缺失",
        "inventory": None,
        "inventory_date": "",
        "inventory_change": None,
        "inventory_5d_change": None,
        "inventory_trend": "缺失",
        "cost_signal": "数据暂缺，成本端影响无法判断",
        "price_ok": False,
        "inventory_ok": False,
        "summary": "%s数据暂缺" % (_as_text(spec.get("name")) or _as_text(spec.get("symbol"))),
        "reason": _as_text(reason),
        "errors": [_as_text(reason)] if _as_text(reason) else [],
        "source": "AkShare futures_main_sina / futures_inventory_em",
        "generated_at": today.isoformat(timespec="seconds"),
    }


def _commodity_price_rows(ak: Any, spec: Dict[str, Any], errors: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    symbol = _as_text(spec.get("symbol"))
    try:
        table = ak.futures_main_sina(symbol=symbol)
        for raw in _row_dicts(table):
            day = _akshare_day(raw.get("日期"))
            close = _num(raw.get("收盘价"))
            if not day or close is None or close <= 0:
                continue
            rows.append({
                "date": day,
                "open": _num(raw.get("开盘价")),
                "high": _num(raw.get("最高价")),
                "low": _num(raw.get("最低价")),
                "close": close,
                "volume": _num(raw.get("成交量")),
                "open_interest": _num(raw.get("持仓量")),
            })
    except Exception as exc:  # noqa: BLE001
        errors.append("%s 日线：%s: %s" % (symbol, type(exc).__name__, exc))
    rows.sort(key=lambda row: row["date"])
    return rows[-260:]


def _commodity_inventory_rows(ak: Any, spec: Dict[str, Any], as_of: str, errors: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    label = _as_text(spec.get("inventory_name")) or _as_text(spec.get("name"))
    if not _as_text(spec.get("inventory_name")):
        return rows
    try:
        table = ak.futures_inventory_em(symbol=label)
        for raw in _row_dicts(table):
            day = _akshare_day(raw.get("日期"))
            stock = _num(raw.get("库存"))
            if not day or stock is None:
                continue
            rows.append({"date": day, "inventory": stock, "change": _num(raw.get("增减"))})
    except Exception as exc:  # noqa: BLE001
        errors.append("%s 库存：%s: %s" % (label, type(exc).__name__, exc))
    if rows:
        rows.sort(key=lambda row: row["date"])
        return rows[-60:]
    shfe_key = _as_text(spec.get("shfe_key"))
    if shfe_key:
        try:
            compact = (as_of or _now().strftime("%Y-%m-%d")).replace("-", "")
            receipt = ak.futures_shfe_warehouse_receipt(date=compact)
            table = receipt.get(shfe_key) if isinstance(receipt, dict) else None
            for raw in _row_dicts(table):
                if _as_text(raw.get("ROWSTATUS")) != "2":
                    continue
                stock = _num(raw.get("WRTWGHTS"))
                if stock is None:
                    continue
                rows.append({
                    "date": as_of or _akshare_day(_now()),
                    "inventory": stock,
                    "change": _num(raw.get("WRTCHANGE")),
                })
        except Exception as exc:  # noqa: BLE001
            errors.append("%s 上期所仓单：%s: %s" % (shfe_key, type(exc).__name__, exc))
    rows.sort(key=lambda row: row["date"])
    return rows[-60:]


def _commodity_variety_code(symbol: Any) -> str:
    """SC0 -> SC, I0 -> I, M0 -> M (main-continuity suffix is a Sina code)."""
    text = _as_text(symbol).upper()
    if text.endswith("0") and len(text) >= 2:
        return text[:-1]
    return text


def _fetch_official_commodity_rows(
    spec: Dict[str, Any],
    official_api: Any,
    main_contracts: Optional[List[Dict[str, Any]]],
    errors: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Official futures daily + warehouse receipts for one commodity.

    Any missing endpoint, permission error, empty series or parse problem is
    raised to the caller so it can fall back to AkShare as a whole item.  This
    function deliberately does not catch exceptions: one explicit fallback
    point is easier to audit than a half-official/half-AkShare mixture.
    """
    symbol = _as_text(spec.get("symbol")).upper()
    variety = _commodity_variety_code(symbol)
    contracts = main_contracts
    if contracts is None:
        contracts = official_api.futures_main_contracts([variety])
    contract = next(
        (row for row in (contracts or []) if _as_text(row.get("variety_code")).upper() == variety),
        None,
    )
    if not contract:
        raise RuntimeError("官方主力合约列表未找到 %s" % variety)
    thscode = _as_text(contract.get("thscode") or contract.get("ticker")).upper()
    if not thscode:
        raise RuntimeError("官方主力合约 %s 缺少 thscode" % variety)
    price_rows = official_api.futures_prices_daily(thscode, limit=100)
    if not price_rows:
        raise RuntimeError("官方日线无数据（%s）" % thscode)
    inventory_rows: List[Dict[str, Any]] = []
    if _as_text(spec.get("inventory_name")):
        inventory_rows = official_api.futures_warehouse_receipts(thscode, days=60)
        if not inventory_rows:
            raise RuntimeError("官方仓单无数据（%s）" % thscode)
    errors.append("官方接口成功：%s" % thscode)
    return list(price_rows), list(inventory_rows), thscode


def _fetch_commodity_item(
    spec: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
    official_api: Any = None,
    main_contracts: Optional[List[Dict[str, Any]]] = None,
    use_official: bool = False,
) -> Dict[str, Any]:
    """Fetch one commodity; all network/parse errors stay inside the item."""
    errors: List[str] = []
    price_rows: List[Dict[str, Any]] = []
    inventory_rows: List[Dict[str, Any]] = []
    item_source = "AkShare futures_main_sina / futures_inventory_em"
    used_official = False
    if use_official and official_api is not None and akshare is None:
        try:
            price_rows, inventory_rows, thscode = _fetch_official_commodity_rows(
                spec, official_api, main_contracts, errors
            )
            used_official = True
            item_source = "hithink futures/prices/daily + warehouse-receipts/historical"
            if not _as_text(spec.get("inventory_name")):
                item_source = "hithink futures/prices/daily"
            logging.getLogger(__name__).info(
                "commodity %s uses official hithink data (%s)", spec.get("symbol"), thscode
            )
        except Exception as exc:  # noqa: BLE001 - one item must never block the board
            errors.append("官方接口失败，已回退 AkShare：%s" % exc)
            logging.getLogger(__name__).warning(
                "official commodity fetch failed for %s, falling back to AkShare: %s",
                spec.get("symbol"),
                exc,
            )
            price_rows = []
            inventory_rows = []
    if not used_official:
        ak = akshare if akshare is not None else _load_akshare()
        if ak is None:
            item = _empty_commodity_item(
                spec, "；".join(errors + ["AkShare 未安装或不可导入"]), now=now
            )
            item["errors"] = errors
            item["source"] = item_source
            return item
        price_rows = _commodity_price_rows(ak, spec, errors)
    close = price_rows[-1]["close"] if price_rows else None
    as_of = price_rows[-1]["date"] if price_rows else ""
    change_1d = change_5d = change_20d = None
    atr14 = atr_pct = ma20 = None
    trend = "缺失"
    if len(price_rows) >= 2 and close:
        change_1d = close / price_rows[-2]["close"] - 1.0
    if len(price_rows) >= 6 and close:
        change_5d = close / price_rows[-6]["close"] - 1.0
    if len(price_rows) >= 21 and close:
        change_20d = close / price_rows[-21]["close"] - 1.0
    if len(price_rows) >= 20:
        ma20 = _mean([row["close"] for row in price_rows[-20:]])
    if len(price_rows) >= 15:
        trs: List[float] = []
        for index in range(len(price_rows) - 14, len(price_rows)):
            row = price_rows[index]
            prev = price_rows[index - 1]["close"]
            high = row.get("high") if row.get("high") is not None else row["close"]
            low = row.get("low") if row.get("low") is not None else row["close"]
            trs.append(max(high - low, abs(high - prev), abs(low - prev)))
        atr14 = _mean(trs)
        if atr14 is not None and close:
            atr_pct = atr14 / close
    if close and ma20 and change_20d is not None:
        if close >= ma20 * 1.01 and change_20d > 0.01:
            trend = "上行"
        elif close <= ma20 * 0.99 and change_20d < -0.01:
            trend = "下行"
        else:
            trend = "震荡"

    if not used_official:
        inventory_rows = _commodity_inventory_rows(ak, spec, as_of, errors)
    inventory = inventory_change = inventory_5d = None
    inventory_date = ""
    inventory_trend = "缺失"
    if inventory_rows:
        latest = inventory_rows[-1]
        inventory = latest["inventory"]
        inventory_date = latest["date"]
        inventory_change = latest.get("change")
        if inventory_change is None and len(inventory_rows) >= 2:
            inventory_change = inventory - inventory_rows[-2]["inventory"]
        if len(inventory_rows) >= 6:
            inventory_5d = inventory - inventory_rows[-6]["inventory"]
        if inventory_change is not None:
            inventory_trend = "去库" if inventory_change < 0 else ("累库" if inventory_change > 0 else "持平")
    if trend == "上行":
        cost_signal = "%s上行，成本端压力偏强" % (_as_text(spec.get("name")) or _as_text(spec.get("symbol")))
    elif trend == "下行":
        cost_signal = "%s下行，成本端压力缓解" % (_as_text(spec.get("name")) or _as_text(spec.get("symbol")))
    elif trend == "震荡":
        cost_signal = "%s震荡，成本端影响偏中性" % (_as_text(spec.get("name")) or _as_text(spec.get("symbol")))
    else:
        cost_signal = "数据暂缺，成本端影响无法判断"

    if not price_rows and not inventory_rows:
        fallback_reason = "；".join(errors)
        if not fallback_reason:
            fallback_reason = "官方接口无数据" if use_official else "AkShare 接口无数据"
        item = _empty_commodity_item(spec, fallback_reason, now=now)
        item["errors"] = errors
        item["source"] = item_source
        return item

    parts: List[str] = []
    name = _as_text(spec.get("name")) or _as_text(spec.get("symbol"))
    if close is not None:
        text = "%s %s %s" % (name, _as_text(spec.get("symbol")), "%.4f" % close)
        if change_5d is not None:
            text += "，近5日 %+.2f%%" % (change_5d * 100.0)
        if atr14 is not None:
            text += "，ATR14 %.2f" % atr14
        parts.append(text)
    if inventory is not None:
        inv_text = "库存 %s 吨" % _fmt_int(inventory)
        if inventory_change is not None:
            inv_text += "（%s %s 吨）" % (
                "去库" if inventory_change < 0 else ("累库" if inventory_change > 0 else "持平"),
                _fmt_int(abs(inventory_change)),
            )
        parts.append(inv_text)
    if trend != "缺失":
        parts.append("趋势%s" % trend)
    return {
        "available": bool(price_rows or inventory_rows),
        "symbol": _as_text(spec.get("symbol")),
        "name": name,
        "group": _as_text(spec.get("group")),
        "unit": _as_text(spec.get("unit")),
        "as_of": as_of or inventory_date,
        "close": close,
        "change_1d": change_1d,
        "change_5d": change_5d,
        "change_20d": change_20d,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "ma20": ma20,
        "trend": trend,
        "inventory": inventory,
        "inventory_date": inventory_date,
        "inventory_change": inventory_change,
        "inventory_5d_change": inventory_5d,
        "inventory_trend": inventory_trend,
        "cost_signal": cost_signal,
        "price_ok": bool(price_rows),
        "inventory_ok": bool(inventory_rows),
        "summary": "；".join(parts) or "%s数据暂缺" % name,
        "reason": "；".join(errors),
        "errors": errors,
        "source": item_source,
        "source_chain": ["hithink"] if used_official else ["AkShare"],
        "official_ok": used_official,
        "generated_at": _now(now).isoformat(timespec="seconds"),
    }


def fetch_commodity_matrix(
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
    specs: Optional[Any] = None,
    cache_path: Optional[Path] = None,
    tencent_fetch: Optional[Callable[..., Any]] = None,
    allow_official: bool = True,
) -> Dict[str, Any]:
    """Fetch the commodity board with hithink -> AkShare -> Tencent -> cache.

    Explicit specs/akshare/allow_official=False callers are test/CLI probes:
    they keep the old single-source behaviour, never call the official network
    and never read or write the production cache.  The production path first tries the
    official hithink futures endpoints and falls back to AkShare item by item
    unless the global data_source_fallback switch forces AkShare everywhere.
    The production path is bounded to COMMODITY_TIMEOUT seconds before the
    Tencent and cache fallbacks run.
    """
    now_dt = _now(now)
    started = time.perf_counter()
    selected = tuple(specs) if specs is not None else COMMODITY_SPECS
    specs_list = [spec for spec in selected if isinstance(spec, dict)]
    production = specs is None and akshare is None
    items: List[Optional[Dict[str, Any]]] = [None] * len(specs_list)
    global_fallback = runtime_flags.data_source_fallback() if production else False
    official_api: Any = None
    main_contracts: Optional[List[Dict[str, Any]]] = None
    official_attempted = False
    if production and allow_official and not global_fallback:
        official_attempted = True
        try:
            varieties = [_commodity_variety_code(spec.get("symbol")) for spec in specs_list]
            main_contracts = hithink_api.futures_main_contracts(varieties)
            if main_contracts:
                official_api = hithink_api
            else:
                logging.getLogger(__name__).warning(
                    "hithink futures main-list returned no contracts; commodity board falls back to AkShare"
                )
        except Exception as exc:  # noqa: BLE001 - board must not block
            logging.getLogger(__name__).warning(
                "hithink futures main-list failed, commodity board falls back to AkShare: %s", exc
            )
            official_api = None
            main_contracts = None

    def _collect(timeout: Optional[float]) -> None:
        pool = ThreadPoolExecutor(max_workers=max(1, min(COMMODITY_FETCH_WORKERS, len(specs_list) or 1)))
        futures = {
            pool.submit(
                _fetch_commodity_item,
                spec,
                now=now_dt,
                akshare=akshare,
                official_api=official_api,
                main_contracts=main_contracts,
                use_official=bool(official_api is not None),
            ): index
            for index, spec in enumerate(specs_list)
        }
        if timeout is None:
            wait(futures, timeout=None)
            done = set(futures)
            pending = set()
        else:
            done, pending = wait(futures, timeout=max(0.1, float(timeout)))
        for future in done:
            index = futures[future]
            spec = specs_list[index]
            try:
                item = future.result()
            except Exception as exc:  # noqa: BLE001 - one symbol never blocks the board
                item = _empty_commodity_item(
                    spec, "%s: %s" % (type(exc).__name__, exc), now=now_dt
                )
            items[index] = item
        for future in pending:
            index = futures[future]
            spec = specs_list[index]
            items[index] = _empty_commodity_item(
                spec, "任务超时（>%.1fs）未返回" % float(timeout or 0.0), now=now_dt
            )
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)

    if production:
        with _akshare_timeout(COMMODITY_AKSHARE_TIMEOUT):
            _collect(max(0.5, COMMODITY_TIMEOUT - 0.5))
    else:
        _collect(None)

    collected = [item for item in items if isinstance(item, dict)]
    errors: List[str] = []
    for item in collected:
        errors.extend(item.get("errors") or [])
    available_items = [item for item in collected if item.get("available")]
    fallback_chain: List[str] = []
    if production:
        fallback_chain.append("akshare")
        if official_attempted:
            fallback_chain.insert(0, "hithink")
    official_count = sum(1 for item in available_items if item.get("official_ok"))
    if official_count and official_count >= len(available_items):
        source_label = "同花顺官方"
        source = "hithink futures/prices/daily + warehouse-receipts/historical"
    elif official_count:
        source_label = "同花顺官方 + AkShare（部分回退）"
        source = "hithink futures/prices/daily + warehouse-receipts/historical / AkShare futures_main_sina / futures_inventory_em"
    else:
        source_label = "AkShare"
        source = "AkShare futures_main_sina / futures_inventory_em"
    degraded = False

    if production and not available_items:
        fetch_tencent = tencent_fetch or fetch_tencent_commodities
        try:
            tencent = fetch_tencent(now=now_dt)
        except Exception as exc:  # noqa: BLE001 - next fallback
            tencent = {
                "available": False,
                "items": [],
                "reason": "%s: %s" % (type(exc).__name__, exc),
                "errors": ["%s: %s" % (type(exc).__name__, exc)],
            }
        fallback_chain.append("tencent")
        tencent_items = [
            item for item in (tencent.get("items") or []) if isinstance(item, dict) and item.get("available")
        ]
        if tencent_items:
            collected = tencent_items
            available_items = tencent_items
            source_label = "腾讯外盘"
            source = "腾讯外盘 hf_GC/hf_SI/hf_CL"
            degraded = True
            errors.extend(tencent.get("errors") or [])
        else:
            reason = _as_text(tencent.get("reason")) or "腾讯外盘无可用数据"
            errors.append(reason)
            cached = _read_section_cache(Path(cache_path or COMMODITY_CACHE_PATH), reason=reason)
            fallback_chain.append("cache")
            if cached is not None:
                return _attach_source_meta(
                    cached,
                    source_label="本地缓存",
                    fallback_chain=fallback_chain,
                    degraded=True,
                    reason=reason,
                    cache_generated_at=cached.get("cache_generated_at") or "",
                )

    as_of = max((item.get("as_of") or "" for item in available_items), default="")
    summary = "；".join(item.get("summary") or "" for item in available_items[:3])
    section = {
        "available": bool(available_items),
        "as_of": as_of,
        "items": collected,
        "count": len(collected),
        "ok_count": len(available_items),
        "fail_count": len(collected) - len(available_items),
        "summary": summary,
        "reason": "" if available_items else ("；".join(errors[:3]) or "商品数据暂缺"),
        "errors": errors,
        "source": source,
        "source_label": source_label,
        "source_chain": fallback_chain,
        "official_count": official_count,
        "official_attempted": official_attempted,
        "global_fallback": global_fallback,
        "fallback_chain": fallback_chain,
        "degraded": degraded,
        "duration_seconds": round(time.perf_counter() - started, 3),
        "generated_at": now_dt.isoformat(timespec="seconds"),
    }
    if production and available_items:
        _write_section_cache(Path(cache_path or COMMODITY_CACHE_PATH), section)
    return section


def _normalise_industry(industry: Any) -> str:
    text = _as_text(industry).strip()
    for suffix in ("行业", "板块", "业"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    return text.strip()


def symbol_industry(symbol: Any, sector_path: Optional[Path] = None) -> str:
    """Read one stock's industry from config/symbol_sector.json (never guesses)."""
    target = Path(sector_path) if sector_path is not None else ROOT / "config" / "symbol_sector.json"
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - sector mapping is optional
        return ""
    rows = payload.get("symbols") if isinstance(payload, dict) else None
    if not isinstance(rows, dict):
        return ""
    entry = rows.get(_as_text(symbol).zfill(6)) or rows.get(_as_text(symbol))
    if not isinstance(entry, dict):
        return ""
    for key in ("industry", "market_sector", "display_sector"):
        value = _as_text(entry.get(key))
        if value:
            return value
    return ""


def _commodity_codes(value: Any) -> List[str]:
    if value is None:
        return []
    raw = value if isinstance(value, (list, tuple, set)) else [value]
    out: List[str] = []
    for item in raw:
        code = _as_text(item).upper()
        if code and code not in out:
            out.append(code)
    return out


def industry_commodities(
    industry: Any, mapping: Optional[Dict[str, Any]] = None
) -> Dict[str, List[str]]:
    """Match an industry against cost_sensitive / revenue_sensitive maps."""
    data = mapping if isinstance(mapping, dict) else load_commodity_sensitivity()
    needle = _normalise_industry(industry)
    out: Dict[str, List[str]] = {"cost": [], "revenue": []}
    if not needle:
        return out
    for role, key in (("cost", "cost_sensitive"), ("revenue", "revenue_sensitive")):
        table = data.get(key) if isinstance(data.get(key), dict) else {}
        for name, value in table.items():
            if _normalise_industry(name) == needle:
                out[role].extend(_commodity_codes(value))
        out[role] = list(dict.fromkeys(out[role]))
    return out


def commodity_context_for_symbol(
    symbol: Any,
    *,
    snapshot: Optional[Dict[str, Any]] = None,
    sensitivity_path: Optional[Path] = None,
    sector_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build the dynamic industry -> commodity context used by Prompt/UI."""
    key = _as_text(symbol)
    mapping = load_commodity_sensitivity(sensitivity_path)
    industry = symbol_industry(key, sector_path)
    matched = industry_commodities(industry, mapping)
    industry_note = ""
    notes = mapping.get("industry_notes") if isinstance(mapping.get("industry_notes"), dict) else {}
    needle = _normalise_industry(industry)
    for name, text in notes.items():
        if needle and _normalise_industry(name) == needle:
            industry_note = _as_text(text)
            break
    matrix = (snapshot or {}).get("commodity_matrix") if isinstance(snapshot, dict) else None
    matrix_items = (matrix or {}).get("items") if isinstance(matrix, dict) else []
    by_symbol: Dict[str, Dict[str, Any]] = {}
    for item in matrix_items or []:
        if isinstance(item, dict) and _as_text(item.get("symbol")):
            by_symbol[_as_text(item["symbol"]).upper()] = item
    commodity_meta = mapping.get("commodities") if isinstance(mapping.get("commodities"), dict) else {}
    relationships: List[Dict[str, Any]] = []
    for role, label in (("cost", "成本端"), ("revenue", "营收端")):
        for code in matched.get(role, []):
            item = by_symbol.get(code) or {}
            meta = commodity_meta.get(code) if isinstance(commodity_meta.get(code), dict) else {}
            name = _as_text(item.get("name")) or _as_text(meta.get("name")) or code
            relationships.append({
                "symbol": key,
                "industry": industry,
                "role": role,
                "role_label": label,
                "commodity": code,
                "commodity_name": name,
                "item": item,
                "available": bool(item.get("available")),
            })
    return {
        "symbol": key,
        "industry": industry,
        "industry_matched": bool(industry),
        "cost": matched.get("cost", []),
        "revenue": matched.get("revenue", []),
        "relationships": relationships,
        "has_mapping": bool(relationships),
        "available": any(row.get("available") for row in relationships),
        "items": [row.get("item") for row in relationships if row.get("item")],
        "industry_note": industry_note,
        "reason": (
            "" if relationships
            else (industry_note or "暂无明确的大宗商品直接映射")
        ),
        "mapping_source": "config/commodity_sensitivity.yaml",
    }


def load_commodity_sensitivity(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read config/commodity_sensitivity.yaml; any error yields an empty map."""
    target = Path(path) if path is not None else COMMODITY_SENSITIVITY_PATH
    empty = {
        "schema_version": 1,
        "commodities": {},
        "symbols": {},
        "cost_sensitive": {},
        "revenue_sensitive": {},
        "industry_notes": {},
    }
    try:
        yaml = importlib.import_module("yaml")
        payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - mapping is advisory only
        return empty
    if not isinstance(payload, dict):
        return empty
    commodities = payload.get("commodities") if isinstance(payload.get("commodities"), dict) else {}
    symbols = payload.get("symbols") if isinstance(payload.get("symbols"), dict) else {}
    cost_sensitive = payload.get("cost_sensitive") if isinstance(payload.get("cost_sensitive"), dict) else {}
    revenue_sensitive = payload.get("revenue_sensitive") if isinstance(payload.get("revenue_sensitive"), dict) else {}
    industry_notes = payload.get("industry_notes") if isinstance(payload.get("industry_notes"), dict) else {}
    return {
        "schema_version": payload.get("schema_version") or 1,
        "commodities": commodities,
        "symbols": symbols,
        "cost_sensitive": cost_sensitive,
        "revenue_sensitive": revenue_sensitive,
        "industry_notes": industry_notes,
    }


def commodity_for_symbol(
    symbol: Any, path: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Return the configured commodity mapping for one stock, or None."""
    mapping = load_commodity_sensitivity(path)
    key = _as_text(symbol)
    entry = (mapping.get("symbols") or {}).get(key)
    if not isinstance(entry, dict):
        return None
    code = _as_text(entry.get("commodity"))
    if not code:
        return None
    meta = (mapping.get("commodities") or {}).get(code) or {}
    result = dict(entry)
    result["symbol"] = key
    result["commodity"] = code
    result["commodity_name"] = _as_text(meta.get("name")) or code
    result["unit"] = _as_text(meta.get("unit"))
    return result


def attach_derivatives(
    snapshot: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
    futures_api: Any = None,
) -> Dict[str, Any]:
    """Attach V6.1 futures_basis / commodity_aluminum to a snapshot in place."""
    if not isinstance(snapshot, dict):
        return snapshot
    try:
        snapshot["futures_basis"] = fetch_index_futures(now=now, api=futures_api)
    except Exception as exc:  # noqa: BLE001
        snapshot["futures_basis"] = _empty_futures(
            "%s: %s" % (type(exc).__name__, exc)
        )
    try:
        matrix = fetch_commodity_matrix(now=now, akshare=akshare)
    except Exception as exc:  # noqa: BLE001
        matrix = {
            "available": False,
            "as_of": "",
            "items": [],
            "count": 0,
            "ok_count": 0,
            "fail_count": 0,
            "summary": "",
            "reason": "%s: %s" % (type(exc).__name__, exc),
            "errors": [str(exc)],
            "source": "AkShare futures_main_sina / futures_inventory_em",
            "generated_at": _now(now).isoformat(timespec="seconds"),
        }
    snapshot["commodity_matrix"] = matrix
    aluminum = next(
        (item for item in (matrix.get("items") or []) if item.get("symbol") == COMMODITY_SYMBOL),
        None,
    )
    if aluminum is not None:
        snapshot["commodity_aluminum"] = aluminum
    else:
        snapshot["commodity_aluminum"] = _empty_commodity(
            matrix.get("reason") or "沪铝数据暂缺"
        )
    return snapshot



# ---------------------------------------------------------------------------
# V6.2 宏观扩展：国内宏观 / 全球宏观
# ---------------------------------------------------------------------------
# 设计约束（task-19）：
# * 国内 / 全球两块数据都只做公开数据抓取，任何失败都降级为 available=False 的中文原因，
#   绝不抛异常、绝不编造数值；
# * 国内 / 全球指标统一 item 结构：key/label/value/unit/period/released/stale/
#   source/ok/error/previous/previous_period/note；
# * previous 取上一期真实值，取不到就留 None，并用 previous_period 标明上期；
# * stale 只在“最新一期仍不是本月”时为 True，并追加 note 说明展示上期。
_STALE_NOTE = "官方尚未发布本月数据，展示上期"

# period: 数据期列的候选关键字；value: 数值列必须同时包含的若干关键字；
# previous: 数据源自带“前值”列的候选关键字（美股数据有，国内月度数据没有）。
DOMESTIC_INDICATORS: Tuple[Dict[str, Any], ...] = (
    {"key": "cpi_yoy", "label": "CPI同比", "func": "macro_china_cpi", "period": ("月份",),
     "value": (("全国", "同比"),), "previous": (), "unit": "%", "kind": "month"},
    {"key": "ppi_yoy", "label": "PPI同比", "func": "macro_china_ppi", "period": ("月份",),
     "value": (("当月同比",), ("同比",)), "previous": (), "unit": "%", "kind": "month"},
    {"key": "m2_yoy", "label": "M2同比", "func": "macro_china_money_supply", "period": ("月份",),
     "value": (("M2", "同比"),), "previous": (), "unit": "%", "kind": "month"},
    {"key": "shrzgm", "label": "社会融资规模增量", "func": "macro_china_shrzgm", "period": ("月份",),
     "value": (("社会融资规模增量",),), "previous": (), "unit": "亿元", "kind": "month"},
    {"key": "lpr_1y", "label": "1年期LPR", "func": "macro_china_lpr", "period": ("TRADE_DATE",),
     "value": (("LPR1Y",), ("LPR1",)), "previous": (), "unit": "%", "kind": "month"},
    {"key": "lpr_5y", "label": "5年期LPR", "func": "macro_china_lpr", "period": ("TRADE_DATE",),
     "value": (("LPR5Y",), ("LPR5",)), "previous": (), "unit": "%", "kind": "month"},
)
_PBOC_SHRZGM_FUNC = "__pboc_shrzgm__"
_PBOC_BASE = "https://www.pbc.gov.cn"
_PBOC_TIMEOUT = 8.0


def _pboc_domestic_indicators() -> Tuple[Dict[str, Any], ...]:
    """Production domestic specs: social financing comes from the PBOC table."""
    out: List[Dict[str, Any]] = []
    for spec in DOMESTIC_INDICATORS:
        row = dict(spec)
        if _as_text(row.get("key")) == "shrzgm":
            row["func"] = _PBOC_SHRZGM_FUNC
            row["source_label"] = "中国人民银行"
        out.append(row)
    return tuple(out)


def _pboc_parse_shrzgm_html(text: str) -> List[Dict[str, Any]]:
    """Parse the PBOC social-financing increment HTML table.

    The published sheet is GB18030 and carries a meta charset that makes
    pandas/lxml re-decode the already-decoded string, so a tiny stdlib parser
    is both safer and dependency-free.
    """
    rows: List[Dict[str, Any]] = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", text or "", flags=re.I | re.S):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)
        if len(cells) < 2:
            continue
        clean = []
        for cell in cells[:2]:
            value = re.sub(r"<[^>]+>", "", cell)
            value = html_lib.unescape(value).replace("\xa0", " ").strip()
            clean.append(re.sub(r"\s+", "", value))
        match = re.match(r"^(\d{4})[.\-年/](\d{1,2})", clean[0])
        if not match:
            continue
        raw_value = clean[1].replace(",", "").replace("，", "")
        try:
            amount = float(raw_value)
        except ValueError:
            continue
        year, month = int(match.group(1)), int(match.group(2))
        if not (1 <= month <= 12):
            continue
        rows.append({
            "月份": "%04d年%02d月份" % (year, month),
            "社会融资规模增量": amount,
        })
    rows.sort(key=lambda row: row["月份"])
    return rows


def _fetch_pboc_shrzgm_rows(timeout: float = _PBOC_TIMEOUT) -> List[Dict[str, Any]]:
    """Fetch the latest PBOC social-financing increment workbook (HTML)."""
    year = date.today().year
    index_url = "%s/diaochatongjisi/116219/116319/%dntjsj/shrzgm/index.html" % (_PBOC_BASE, year)
    headers = {"Referer": "%s/diaochatongjisi/" % _PBOC_BASE}
    index = _http_bytes(index_url, timeout=timeout, retries=1, backoff=False, headers=headers)
    index_text = index.decode("gb18030", "replace")
    links = []
    for href in re.findall(r"""href=["']([^"']+)["']""", index_text, flags=re.I):
        href = html_lib.unescape(href)
        if "attachDir" in href and href.lower().endswith((".htm", ".html")):
            links.append(urllib.parse.urljoin(index_url, href))
    if not links:
        raise RuntimeError("央行统计页未找到社会融资规模增量表链接")
    sheet = _http_bytes(links[0], timeout=timeout, retries=1, backoff=False, headers=headers)
    rows = _pboc_parse_shrzgm_html(sheet.decode("gb18030", "replace"))
    if not rows:
        raise RuntimeError("央行社会融资规模增量表解析为空")
    return rows


GLOBAL_INDICATORS: Tuple[Dict[str, Any], ...] = (
    # jin10 口径：CPI 同比表用 时间 / 现值 / 前值；其余三张表用 日期 / 今值 / 前值。
    # 列名做候选兜底，akshare 改版时只要语义列仍在就能继续解析。
    {"key": "us_cpi_yoy", "label": "美国CPI同比", "func": "macro_usa_cpi_yoy", "period": ("时间", "日期"),
     "value": (("现值",), ("今值",)), "previous": (("前值",),), "unit": "%", "kind": "event"},
    {"key": "us_core_cpi_mom", "label": "美国核心CPI月率", "func": "macro_usa_core_cpi_monthly",
     "period": ("日期", "时间"), "value": (("今值",), ("现值",)), "previous": (("前值",),), "unit": "%", "kind": "event"},
    {"key": "us_non_farm", "label": "美国非农新增就业", "func": "macro_usa_non_farm",
     "period": ("日期", "时间"), "value": (("今值",), ("现值",)), "previous": (("前值",),), "unit": "万人", "kind": "event"},
    {"key": "us_fed_rate", "label": "美联储联邦基金利率", "func": "macro_bank_usa_interest_rate",
     "period": ("日期", "时间"), "value": (("今值",), ("现值",)), "previous": (("前值",),), "unit": "%", "kind": "event"},
)


def _empty_extra_section(reason: str, now_dt: Optional[datetime] = None) -> Dict[str, Any]:
    return {
        "available": False,
        "as_of": _now(now_dt).isoformat(timespec="seconds"),
        "summary": "",
        "items": [],
        "count": 0,
        "reason": _as_text(reason) or "暂缺：数据不可用",
    }


def _fmt_number(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    if abs(number) >= 1000:
        return "%.1f" % number
    text = ("%.4f" % number).rstrip("0").rstrip(".")
    return text or "0"


def _period_key(value: Any) -> Optional[Tuple[int, int, int]]:
    """把 '2026年09月份' / '202609' / '2026-09-20' / date 转成可比较的 (y,m,d)。"""
    if value is None or isinstance(value, bool):
        return None
    year = getattr(value, "year", None)
    month = getattr(value, "month", None)
    day = getattr(value, "day", None)
    if isinstance(year, int) and isinstance(month, int):
        return (year, month, int(day) if isinstance(day, int) else 0)
    text = _as_text(value)
    if not text:
        return None
    match = re.match(r"^(\d{4})年(\d{1,2})月", text)
    if match:
        return (int(match.group(1)), int(match.group(2)), 0)
    match = re.match(r"^(\d{4})(\d{2})$", text)
    if match:
        return (int(match.group(1)), int(match.group(2)), 0)
    match = re.match(r"^(\d{4})-(\d{1,2})(?:-(\d{1,2}))?$", text)
    if match:
        return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))
    return None


def _period_display(key: Tuple[int, int, int]) -> str:
    if key[2]:
        return "%04d-%02d-%02d" % key
    return "%04d-%02d" % (key[0], key[1])


def _find_col(columns: List[str], keywords: Tuple[str, ...]) -> str:
    for keyword in keywords:
        for col in columns:
            if keyword in col:
                return col
    return ""


def _find_col_all(columns: List[str], groups: Tuple[Tuple[str, ...], ...]) -> str:
    for group in groups:
        for col in columns:
            if all(keyword in col for keyword in group):
                return col
    return ""


def _series_entries(
    rows: List[Dict[str, Any]],
    spec: Dict[str, Any],
    now_dt: datetime,
) -> Dict[str, Any]:
    """挑出某指标全部可用期次并按数据期倒序；缺列 / 空表抛 ValueError。"""
    if not rows:
        raise ValueError("数据为空")
    columns = [str(col) for col in rows[0].keys()]
    period_col = _find_col(columns, spec["period"])
    value_col = _find_col_all(columns, spec["value"])
    if not period_col or not value_col:
        raise ValueError("缺少数据列（period=%s value=%s）" % (period_col or "-", value_col or "-"))
    prev_col = _find_col_all(columns, spec["previous"]) if spec.get("previous") else ""
    now_key = (now_dt.year, now_dt.month, now_dt.day)
    entries: List[Tuple[Tuple[int, int, int], float, Dict[str, Any]]] = []
    for row in rows:
        key = _period_key(row.get(period_col))
        number = _num(row.get(value_col))
        if key is None or number is None or key > now_key:
            continue
        entries.append((key, number, row))
    entries.sort(key=lambda entry: entry[0], reverse=True)
    return {"entries": entries, "value_col": value_col, "prev_col": prev_col, "columns": columns}


def _metric_text(item: Dict[str, Any]) -> str:
    label = _as_text(item.get("label"))
    unit = _as_text(item.get("unit"))
    period = _as_text(item.get("period"))
    suffix = "，上期" if item.get("stale") else ""
    return "%s %s%s（%s%s）" % (label, _fmt_number(item.get("value")), unit, period or "-", suffix)


def _metric_item(
    spec: Dict[str, Any],
    series: Dict[str, Any],
    now_dt: datetime,
    source: str,
) -> Dict[str, Any]:
    entries = series.get("entries") or []
    if not entries:
        return _extra_item(spec, source=source, ok=False, error="无已发布且非未来的数据")
    key, value, row = entries[0]
    previous: Optional[float] = None
    previous_period = ""
    if len(entries) > 1:
        previous = round(float(entries[1][1]), 6)
        previous_period = _period_display(entries[1][0])
    prev_col = _as_text(series.get("prev_col"))
    if prev_col:
        row_prev = _num(row.get(prev_col))
        if row_prev is not None:
            previous = round(float(row_prev), 6)
    stale = False
    if _as_text(spec.get("kind")) == "month" and (key[0], key[1]) < (now_dt.year, now_dt.month):
        stale = True
    note = _STALE_NOTE if stale else ""
    if not stale and _as_text(spec.get("kind")) == "event" and key[2]:
        try:
            age_days = (now_dt.date() - date(key[0], key[1], key[2])).days
        except Exception:  # noqa: BLE001
            age_days = 0
        if age_days > 120:
            note = "数据期较旧（%s），数据源可能尚未更新最新一期" % _period_display(key)
    item = _extra_item(spec, source=source, ok=True)
    item.update(
        {
            "value": round(float(value), 6),
            "period": _period_display(key),
            "released": True,
            "stale": stale,
            "previous": previous,
            "previous_period": previous_period,
            "note": note,
        }
    )
    return item


def _extra_item(
    spec: Dict[str, Any],
    *,
    source: str,
    ok: bool,
    error: str = "",
) -> Dict[str, Any]:
    return {
        "key": _as_text(spec.get("key")),
        "label": _as_text(spec.get("label")),
        "value": None,
        "unit": _as_text(spec.get("unit")),
        "period": "",
        "released": False,
        "stale": False,
        "source": source,
        "ok": bool(ok),
        "error": _as_text(error),
        "previous": None,
        "previous_period": "",
        "note": "",
    }


def _build_extra_section(
    items: List[Dict[str, Any]],
    errors: List[str],
    now_dt: datetime,
    *,
    label: str,
) -> Dict[str, Any]:
    ok_items = [item for item in items if item.get("ok")]
    available = bool(ok_items)
    reason = ""
    if not available:
        detail = ""
        for error in errors:
            if _as_text(error):
                detail = _as_text(error)
                break
        reason = "暂缺：%s 数据不可用" % label
        if detail:
            reason += "（%s）" % detail[:160]
    summary = "；".join(_metric_text(item) for item in ok_items)
    return {
        "available": available,
        "as_of": now_dt.isoformat(timespec="seconds"),
        "fetched_at": now_dt.isoformat(timespec="seconds"),
        "summary": summary,
        "items": items,
        "count": len(items),
        "reason": reason,
        "errors": list(errors),
    }


def _fetch_indicator_rows(
    akshare_mod: Any,
    func_name: str,
    cache: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """调用一个 AkShare 指标函数（同一函数只调一次），返回 list[dict]。"""
    if func_name in cache:
        value = cache[func_name]
        if isinstance(value, Exception):
            raise value
        return value
    if func_name == _PBOC_SHRZGM_FUNC:
        try:
            rows = _fetch_pboc_shrzgm_rows()
        except Exception as exc:  # noqa: BLE001 - single indicator may fail
            error = RuntimeError("%s: %s" % (type(exc).__name__, exc))
            cache[func_name] = error
            raise error
        cache[func_name] = rows
        return rows
    func = getattr(akshare_mod, func_name, None) if akshare_mod is not None else None
    if not callable(func):
        error = RuntimeError("AkShare 缺少函数 %s" % func_name)
        cache[func_name] = error
        raise error
    try:
        table = func()
    except Exception as exc:  # noqa: BLE001 - 单指标失败只降级
        error = RuntimeError("%s: %s" % (type(exc).__name__, exc))
        cache[func_name] = error
        raise error
    rows = _row_dicts(table)
    cache[func_name] = rows
    return rows


def _fetch_extra_group(
    indicators: Tuple[Dict[str, Any], ...],
    *,
    now_dt: datetime,
    akshare_mod: Any,
    label: str,
    concurrent: bool = False,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    errors: List[str] = []
    cache: Dict[str, Any] = {}
    if akshare_mod is None:
        errors.append("akshare 不可用（未安装或导入失败）")
        for spec in indicators:
            items.append(_extra_item(spec, source="akshare", ok=False, error="akshare 不可用"))
        return _build_extra_section(items, errors, now_dt, label=label)

    def _one(spec: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        func_name = _as_text(spec.get("func"))
        source = "akshare:%s" % func_name
        try:
            rows = _fetch_indicator_rows(akshare_mod, func_name, cache)
            series = _series_entries(rows, spec, now_dt)
            item = _metric_item(spec, series, now_dt, source)
            problem = ""
            if not item.get("ok"):
                problem = "%s %s" % (_as_text(spec.get("label")), item.get("error"))
            return item, problem
        except Exception as exc:  # noqa: BLE001 - one indicator only
            detail = ("%s: %s" % (type(exc).__name__, exc))[:200]
            item = _extra_item(spec, source=source, ok=False, error=detail)
            return item, "%s %s" % (_as_text(spec.get("label")), detail)

    if not concurrent or len(indicators) <= 1:
        for spec in indicators:
            item, problem = _one(spec)
            if problem:
                errors.append(problem)
            items.append(item)
        return _build_extra_section(items, errors, now_dt, label=label)

    cap = max(0.5, float(timeout or 8.0))
    pool = ThreadPoolExecutor(max_workers=min(4, len(indicators)))
    results: Dict[int, Tuple[Dict[str, Any], str]] = {}
    future_map: Dict[Any, Tuple[int, Dict[str, Any]]] = {}
    try:
        for idx, spec in enumerate(indicators):
            future = pool.submit(_one, spec)
            future_map[future] = (idx, spec)
        try:
            for future in as_completed(future_map, timeout=cap):
                idx, _spec = future_map[future]
                results[idx] = future.result()
        except FuturesTimeoutError:
            pass
        except Exception as exc:  # noqa: BLE001 - defensive
            errors.append("并发抓取异常：%s: %s" % (type(exc).__name__, exc))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    for idx, spec in enumerate(indicators):
        item, problem = results.get(idx, (None, ""))
        if item is None:
            func_name = _as_text(spec.get("func"))
            source = "akshare:%s" % func_name
            detail = "timeout（>%.0fs）" % cap
            item = _extra_item(spec, source=source, ok=False, error=detail)
            problem = "%s %s" % (_as_text(spec.get("label")), detail)
        if problem:
            errors.append(problem)
        items.append(item)
    return _build_extra_section(items, errors, now_dt, label=label)




def _bounded_call(func: Callable[[], Any], timeout: float, fallback: Any) -> Any:
    """Run a blocking fetcher with a hard wall-clock cap; never raises."""
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(func)
    try:
        return future.result(timeout=max(0.1, float(timeout)))
    except Exception:  # noqa: BLE001 - timeout or upstream error becomes a fallback
        future.cancel()
        return fallback
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def fetch_worldbank_cpi(
    *,
    now: Optional[datetime] = None,
    timeout: float = WORLD_BANK_TIMEOUT,
    frame: Any = None,
) -> Dict[str, Any]:
    """World Bank annual CPI fallback, explicitly labelled as annual data.

    The public REST endpoint is used directly: wbgapi adds a lot of startup
    overhead and its own retry loop, which made this fallback miss the whole
    macro budget even when the endpoint itself answered in ~0.3s.
    """
    now_dt = _now(now)

    def _load() -> Any:
        if frame is not None:
            return frame
        url = (
            "https://api.worldbank.org/v2/country/CHN/indicator/%s"
            "?format=json&per_page=12" % WORLD_BANK_CPI_SERIES
        )
        raw = _http_bytes(url, timeout=timeout, retries=1, backoff=False)
        payload = json.loads(raw.decode("utf-8", "replace"))
        rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            value = _num(row.get("value"))
            year_text = _as_text(row.get("date"))
            if value is None or not year_text:
                continue
            return {
                "available": True,
                "key": "cpi_yoy",
                "value": value,
                "year": year_text,
                "period": year_text,
                "source": "worldbank:%s" % WORLD_BANK_CPI_SERIES,
                "note": "世界银行年度替代指标，不是月度 CPI；仅用于缺口参考",
            }
        raise RuntimeError("世界银行 CPI 无有效数值")

    if frame is None:
        try:
            return _load()
        except Exception as exc:  # noqa: BLE001 - next fallback
            return {
                "available": False,
                "reason": "世界银行 CPI 不可用：%s: %s" % (type(exc).__name__, exc),
                "source": "worldbank:%s" % WORLD_BANK_CPI_SERIES,
            }

    try:
        data_frame = _bounded_call(_load, timeout, None)
        if data_frame is None:
            raise RuntimeError("世界银行接口超时或无响应")
        raw_index = getattr(data_frame, "index", None)
        index = list(raw_index) if raw_index is not None else []
        row = None
        if "CHN" in index:
            row = data_frame.loc["CHN"]
        elif index:
            row = data_frame.iloc[0]
        else:
            row = data_frame.iloc[0] if hasattr(data_frame, "iloc") and len(data_frame) else None
        if row is None:
            raise RuntimeError("世界银行未返回 CHN 行")
        raw_columns = getattr(row, "index", None)
        for column in reversed(list(raw_columns) if raw_columns is not None else []):
            value = _num(row[column])
            if value is None:
                continue
            year = _num(str(column)[2:]) if str(column).startswith("YR") else _num(column)
            year_text = str(int(year)) if year else _as_text(column)
            return {
                "available": True,
                "key": "cpi_yoy",
                "value": value,
                "year": year_text,
                "period": year_text,
                "source": "wbgapi:%s" % WORLD_BANK_CPI_SERIES,
                "note": "世界银行年度替代指标，不是月度 CPI；仅用于缺口参考",
            }
        raise RuntimeError("世界银行 CPI 无有效数值")
    except Exception as exc:  # noqa: BLE001 - next fallback
        return {
            "available": False,
            "reason": "世界银行 CPI 不可用：%s: %s" % (type(exc).__name__, exc),
            "source": "wbgapi:%s" % WORLD_BANK_CPI_SERIES,
        }


def fetch_hithink_domestic(
    *,
    now: Optional[datetime] = None,
    config_path: Optional[Path] = None,
    http_get: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Optional hithink macro adapter.

    The official API currently documents A-share/fund/futures/financial
    statement endpoints but no CPI/PPI/M2 endpoint.  We refuse to guess a URL:
    the adapter activates only when config/hithink_macro.json explicitly
    provides an endpoint and field map.
    """
    now_dt = _now(now)
    try:
        key = str(hithink_api.local_secrets.get_hithink_api_key() or "").strip()
    except Exception:
        key = ""
    if not key:
        return {"available": False, "reason": "同花顺 API Key 未配置", "items": []}
    target = Path(config_path) if config_path is not None else ROOT / "config" / "hithink_macro.json"
    try:
        config = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        config = {}
    endpoint = _as_text((config or {}).get("endpoint")) if isinstance(config, dict) else ""
    if not endpoint:
        return {
            "available": False,
            "reason": "同花顺官方 API 未提供宏观指标端点（未配置 config/hithink_macro.json）",
            "items": [],
        }
    try:
        getter = http_get or (lambda path, params=None: hithink_api._get(path, params=params))
        payload = getter(endpoint, (config or {}).get("params") or {})
        specs = (config or {}).get("items") or []
        items: List[Dict[str, Any]] = []
        for item_spec in specs:
            if not isinstance(item_spec, dict):
                continue
            path = _as_text(item_spec.get("path"))
            node: Any = payload
            for part in [p for p in path.split(".") if p]:
                node = node.get(part) if isinstance(node, dict) else None
            value = _num(node)
            if value is None:
                continue
            base = next((spec for spec in DOMESTIC_INDICATORS if spec.get("key") == item_spec.get("key")), None)
            if not base:
                continue
            item = _extra_item(base, source="hithink:%s" % endpoint, ok=True)
            item["value"] = value
            item["period"] = _as_text(item_spec.get("period")) or now_dt.strftime("%Y-%m")
            item["released"] = True
            items.append(item)
        if not items:
            return {"available": False, "reason": "同花顺宏观端点未返回可解析指标", "items": []}
        return {
            "available": True,
            "items": items,
            "count": len(items),
            "source_label": "同花顺官方",
            "as_of": now_dt.isoformat(timespec="seconds"),
        }
    except Exception as exc:  # noqa: BLE001 - fall through to World Bank/cache
        return {
            "available": False,
            "reason": "同花顺宏观端点失败：%s: %s" % (type(exc).__name__, exc),
            "items": [],
        }


def _merge_indicator_items(base_items: List[Dict[str, Any]], extra_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = [dict(item) for item in base_items]
    by_key = {_as_text(item.get("key")): item for item in merged}
    for extra in extra_items:
        if not isinstance(extra, dict):
            continue
        key = _as_text(extra.get("key"))
        if key in by_key and by_key[key].get("ok"):
            continue
        if key in by_key:
            # Preserve a failure reason from the fallback even when it cannot
            # supply a value; otherwise the item looks silently empty.
            by_key[key].update(extra)
        elif extra.get("ok"):
            merged.append(dict(extra))
    return merged


def _rebuild_extra_section(
    items: List[Dict[str, Any]],
    errors: List[str],
    now_dt: datetime,
    *,
    label: str,
    source_label: str,
    fallback_chain: List[str],
    degraded: bool,
    duration_seconds: float,
) -> Dict[str, Any]:
    section = _build_extra_section(items, errors, now_dt, label=label)
    section["source_label"] = source_label
    section["fallback_chain"] = list(fallback_chain)
    section["degraded"] = bool(degraded)
    section["duration_seconds"] = round(float(duration_seconds), 3)
    section["errors"] = list(errors)
    return section


def _ensure_akshare_ipv4() -> None:
    """Disable IPv6 for AkShare calls.

    The host has an IPv6 route that blackholes the upstream host; disabling
    IPv6 before AkShare's requests cuts LPR from ~219s to ~6s.  This is a
    process-global socket hint, harmless when the dependency is absent.
    """
    try:
        import urllib3.util.connection as _urllib3_connection

        _urllib3_connection.HAS_IPV6 = False
    except Exception:  # noqa: BLE001 - optional dependency, keep going
        pass


def _fetch_akshare_lpr_and_shrzgm(
    now_dt: datetime,
    akshare_mod: Any = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """V6.10.5: LPR / 社融 only, fetched from AkShare and merged into Eastmoney.

    Every failure is returned as an error string and must never abort the
    macro snapshot.
    """
    _ensure_akshare_ipv4()
    ak = akshare_mod if akshare_mod is not None else _load_akshare()
    subset = tuple(
        spec for spec in _pboc_domestic_indicators()
        if _as_text(spec.get("key")) in ("lpr_1y", "lpr_5y", "shrzgm")
    )
    if ak is None:
        return [], ["AkShare LPR/社融：akshare 不可用"]
    try:
        section = _fetch_extra_group(
            subset, now_dt=now_dt, akshare_mod=ak, label="国内宏观 LPR/社融"
        )
    except Exception as exc:  # noqa: BLE001 - never break the macro page
        return [], ["AkShare LPR/社融：%s: %s" % (type(exc).__name__, str(exc)[:160])]
    return list(section.get("items") or []), [str(x) for x in (section.get("errors") or []) if str(x).strip()]


def fetch_domestic_macro(
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
    cache_path: Optional[Path] = None,
    official_fetcher: Optional[Callable[..., Any]] = None,
    worldbank_fetcher: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """抓国内宏观：AkShare 优先 -> 东方财富 -> 本地缓存（永不抛）。

    V6.12.0 keeps monthly macro news on the free AkShare source because the
    official hithink finance API does not cover these indicators.  Eastmoney
    remains a last-resort fallback so one broken upstream never blanks the
    page.  Every returned section carries a machine-readable source and a
    human-readable source_label.

    Explicit akshare=... callers keep the original deterministic path used by
    tests and CLI probes.
    """
    now_dt = _now(now)
    if akshare is not None:
        # Deterministic test/CLI path keeps the legacy AkShare specs.
        section = _fetch_extra_group(
            DOMESTIC_INDICATORS, now_dt=now_dt, akshare_mod=akshare, label="国内宏观"
        )
        section["source"] = "AkShare"
        section["source_label"] = "AkShare"
        section["fallback_chain"] = ["akshare"]
        return section

    started = time.perf_counter()
    errors: List[str] = []
    fallback_chain: List[str] = ["akshare"]
    ak = _load_akshare()
    if ak is None:
        errors.append("AkShare 不可用（未安装或导入失败）")
    else:
        _ensure_akshare_ipv4()
        try:
            section = _fetch_extra_group(
                _pboc_domestic_indicators(), now_dt=now_dt, akshare_mod=ak, label="国内宏观"
            )
        except Exception as exc:  # noqa: BLE001 - never break the macro page
            message = "AkShare 国内宏观抓取失败：%s: %s" % (type(exc).__name__, str(exc)[:160])
            errors.append(message)
            section = _build_extra_section(
                [_extra_item(spec, source="AkShare", ok=False, error="AkShare 抓取失败") for spec in DOMESTIC_INDICATORS],
                [message],
                now_dt,
                label="国内宏观",
            )
        if any(item.get("ok") for item in (section.get("items") or [])):
            errors.extend([str(item) for item in (section.get("errors") or []) if str(item).strip()])
            section["source"] = "AkShare"
            section["source_label"] = "AkShare"
            section["fallback_chain"] = fallback_chain
            section["degraded"] = False
            section["errors"] = list(errors)
            section["duration_seconds"] = round(time.perf_counter() - started, 3)
            section["fetched_at"] = now_dt.isoformat(timespec="seconds")
            if errors and not section.get("reason"):
                section["reason"] = "；".join(errors[:2])
            _write_section_cache(Path(cache_path or DOMESTIC_CACHE_PATH), section)
            return section
        errors.extend([str(item) for item in (section.get("errors") or []) if str(item).strip()])

    # AkShare unavailable or all six indicators failed: Eastmoney fallback.
    fallback_chain.append("eastmoney")
    try:
        from workbench.core import macro_eastmoney  # lazy: keeps module import cheap

        section = macro_eastmoney.fetch_eastmoney_domestic(now=now_dt)
    except Exception as exc:  # noqa: BLE001 - never break the macro page
        message = "国内宏观抓取失败：%s: %s" % (type(exc).__name__, str(exc)[:160])
        section = _build_extra_section(
            [_extra_item(spec, source="eastmoney", ok=False, error="国内宏观抓取失败") for spec in DOMESTIC_INDICATORS],
            [message],
            now_dt,
            label="国内宏观",
        )
        errors.append(message)

    errors.extend([str(item) for item in (section.get("errors") or []) if str(item).strip()])
    section["errors"] = list(errors)
    available = any(item.get("ok") for item in (section.get("items") or []))
    if available:
        section["source"] = "eastmoney"
        section["source_label"] = "东方财富（AkShare 不可用回退）"
        section["duration_seconds"] = round(time.perf_counter() - started, 3)
        section["fetched_at"] = now_dt.isoformat(timespec="seconds")
        section["fallback_chain"] = fallback_chain
        section["degraded"] = True
        if errors and not section.get("reason"):
            section["reason"] = "；".join(errors[:2])
        _write_section_cache(Path(cache_path or DOMESTIC_CACHE_PATH), section)
        return section

    reason = "；".join(errors[:2]) or str(section.get("reason") or "国内宏观数据暂缺")
    cached = _read_section_cache(Path(cache_path or DOMESTIC_CACHE_PATH), reason=reason)
    if cached is not None:
        fallback_chain.append("cache")
        return _attach_source_meta(
            cached,
            source_label="本地缓存",
            fallback_chain=fallback_chain,
            degraded=True,
            reason=reason,
            cache_generated_at=cached.get("cache_generated_at") or "",
        )
    section["available"] = False
    section["reason"] = "暂缺：" + reason
    section["source"] = "eastmoney"
    section["source_label"] = "东方财富（AkShare 不可用回退）"
    section["fallback_chain"] = fallback_chain
    section["degraded"] = True
    section["duration_seconds"] = round(time.perf_counter() - started, 3)
    section["fetched_at"] = now_dt.isoformat(timespec="seconds")
    return section


def fetch_global_macro(
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """抓美国核心宏观：CPI 同比、核心 CPI 月率、非农、联邦基金利率（永不抛）。

    The four indicators are independent upstream calls; V6.12.4 runs them in
    parallel under one hard deadline so a single stalled upstream cannot turn
    the whole global_macro block into available=False.
    """
    now_dt = _now(now)
    ak = akshare if akshare is not None else _load_akshare()
    if akshare is None:
        _ensure_akshare_ipv4()
    return _fetch_extra_group(
        GLOBAL_INDICATORS,
        now_dt=now_dt,
        akshare_mod=ak,
        label="全球宏观",
        concurrent=True,
        timeout=timeout,
    )



def _http_bytes(
    url: str,
    timeout: float = HTTP_TIMEOUT,
    *,
    retries: int = 3,
    backoff: bool = True,
    headers: Optional[Dict[str, str]] = None,
) -> bytes:
    """GET bytes with bounded retries; 429 Retry-After is honoured up to 5s."""
    last_error: Optional[Exception] = None
    attempts = max(1, int(retries))
    request_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
        "Accept": "application/json, text/xml, */*",
    }
    if headers:
        request_headers.update({str(k): str(v) for k, v in headers.items()})
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                delay = 2.0 * (attempt + 1) if backoff else 0.5
                retry_after = ""
                try:
                    retry_after = _as_text(exc.headers.get("Retry-After"))
                except Exception:  # noqa: BLE001
                    retry_after = ""
                if retry_after.isdigit():
                    delay = min(5.0, max(1.0, float(retry_after)))
                time.sleep(delay)
                continue
            raise RuntimeError("HTTP %s %s" % (exc.code, exc.reason)) from exc
        except Exception as exc:  # noqa: BLE001 - 网络软失败
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(1.0 if backoff else 0.2)
                continue
            raise RuntimeError("%s: %s" % (type(exc).__name__, exc)) from exc
    raise RuntimeError("%s: %s" % (type(last_error).__name__ if last_error else "Error", last_error))



def _carry_forward_global_items(
    section: Dict[str, Any],
    previous: Any,
) -> Dict[str, Any]:
    """Keep last-known global values when this run timed out.

    The failed item stays ok=False so the prompt can say the upstream did
    not answer this time; its value/period are retained only as an expired
    reference. This is deliberately limited to global macro: domestic macro
    changed source (MOFCOM -> PBOC), so carrying old MOFCOM values forward
    would mix incompatible definitions.
    """
    if not isinstance(section, dict) or not isinstance(previous, dict):
        return section
    old_items = {
        _as_text(item.get("key")): item
        for item in (previous.get("items") or [])
        if isinstance(item, dict) and _as_text(item.get("key"))
    }
    if not old_items:
        return section
    carried = 0
    merged_items: List[Dict[str, Any]] = []
    for item in (section.get("items") or []):
        if not isinstance(item, dict):
            continue
        if not item.get("ok"):
            old = old_items.get(_as_text(item.get("key")))
            if isinstance(old, dict) and old.get("value") is not None:
                merged = dict(old)
                merged["ok"] = False
                merged["error"] = _as_text(item.get("error")) or "上游本次未返回"
                merged["source"] = old.get("source") or item.get("source")
                merged["note"] = (
                    "上游本次未返回，沿用上次缓存（数据期 %s），仅作过期参考"
                    % (_as_text(old.get("period")) or "未知")
                )
                merged_items.append(merged)
                carried += 1
                continue
        merged_items.append(item)
    section["items"] = merged_items
    section["carried_forward"] = carried
    return section


def attach_macro_extras(
    snapshot: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
    akshare: Any = None,
) -> Dict[str, Any]:
    """原地给快照补 domestic_macro / global_macro 两块（永不抛）。"""
    if not isinstance(snapshot, dict):
        return snapshot
    now_dt = _now(now)
    try:
        snapshot["domestic_macro"] = fetch_domestic_macro(now=now_dt, akshare=akshare)
    except Exception as exc:  # noqa: BLE001
        snapshot["domestic_macro"] = _empty_extra_section(
            "暂缺：国内宏观抓取异常（%s: %s）" % (type(exc).__name__, exc), now_dt
        )
    previous_global = snapshot.get("global_macro")
    try:
        snapshot["global_macro"] = _carry_forward_global_items(
            fetch_global_macro(now=now_dt, akshare=akshare),
            previous_global,
        )
    except Exception as exc:  # noqa: BLE001
        snapshot["global_macro"] = _empty_extra_section(
            "暂缺：全球宏观抓取异常（%s: %s）" % (type(exc).__name__, exc), now_dt
        )
    return snapshot


# ---------------------------------------------------------------------------
# 组装 / 落盘
# ---------------------------------------------------------------------------
def _degraded_snapshot(detail: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    items = {
        spec["key"]: _make_item(spec["key"], spec["label"], ok=False, error="抓取流程异常")
        for spec in ITEMS
    }
    return {
        "schema": SCHEMA_VERSION,
        "fetched_at": _now(now).isoformat(timespec="seconds"),
        "items": items,
        "errors": [{"stage": "fatal", "detail": _as_text(detail)}],
        "ok_count": 0,
        "fail_count": len(ITEMS),
        "futures_basis": _empty_futures("抓取流程异常"),
        "commodity_aluminum": _empty_commodity("抓取流程异常"),
        "commodity_matrix": {
            "available": False, "as_of": "", "items": [], "count": 0,
            "ok_count": 0, "fail_count": 0, "summary": "",
            "reason": "抓取流程异常", "errors": [], "source": "",
            "generated_at": _now(now).isoformat(timespec="seconds"),
        },
        "domestic_macro": _empty_extra_section("暂缺：国内宏观抓取流程异常", now),
        "global_macro": _empty_extra_section("暂缺：全球宏观抓取流程异常", now),
    }


def fetch_macro_snapshot(
    *,
    timeout: float = HTTP_TIMEOUT,
    provider_order: Optional[Tuple[str, ...]] = None,
    providers: Optional[Dict[str, Provider]] = None,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """按数据源顺序抓取全部指标，返回 schema 合法的快照字典（永不抛异常）。

    Args:
        timeout: 单次 HTTP 超时秒数。
        provider_order: 数据源顺序，默认 ("akshare", "sina", "tencent")。
        providers: 数据源注册表覆盖（测试注入用），默认 PROVIDERS。
        http_get: HTTP 取数函数覆盖（测试注入用），默认 _http_get。
        now: fetched_at 注入（测试用）。
    """
    errors: List[Dict[str, Any]] = []
    items: Dict[str, Dict[str, Any]] = {}
    try:
        if provider_order is None:
            order: Tuple[str, ...] = DEFAULT_PROVIDER_ORDER
        elif isinstance(provider_order, str):
            order = (provider_order,)
        else:
            order = tuple(provider_order)
        registry: Dict[str, Provider] = dict(PROVIDERS if providers is None else providers)

        resolved: Dict[str, Dict[str, Any]] = {}
        remaining: List[Dict[str, Any]] = list(ITEMS)
        for name in order:
            if not remaining:
                break
            provider = registry.get(name)
            if provider is None:
                errors.append({"stage": name, "detail": "未知数据源，已跳过"})
                continue
            try:
                produced, provider_errors = provider(
                    remaining,
                    timeout=timeout,
                    http_get=http_get,
                )
            except Exception as exc:  # noqa: BLE001 - 单个数据源异常不外溢
                produced, provider_errors = {}, [
                    "%s 数据源异常：%s: %s" % (name, type(exc).__name__, exc)
                ]
            for detail in provider_errors or []:
                if _as_text(detail):
                    errors.append({"stage": name, "detail": _as_text(detail)})
            for key, item in (produced or {}).items():
                if key in SPECS_BY_KEY and isinstance(item, dict) and item.get("ok"):
                    resolved[key] = item
            remaining = [spec for spec in remaining if spec["key"] not in resolved]

        for spec in ITEMS:
            key = spec["key"]
            found = resolved.get(key)
            if found is not None:
                item = dict(found)
                item["key"] = key
                item["label"] = spec["label"]
                item["ok"] = True
                items[key] = item
                continue
            items[key] = _make_item(
                key,
                spec["label"],
                ok=False,
                error="所有数据源均未取到数据",
            )
            errors.append(
                {"stage": "resolve", "item": key, "detail": "%s 全部数据源失败" % spec["label"]}
            )
    except Exception as exc:  # noqa: BLE001 - 兜底：宏观看板永远不能拖垮主流程
        return _degraded_snapshot("%s: %s" % (type(exc).__name__, exc), now)

    ok_count = sum(1 for item in items.values() if item.get("ok"))
    return {
        "schema": SCHEMA_VERSION,
        "fetched_at": _now(now).isoformat(timespec="seconds"),
        "items": items,
        "errors": errors,
        "ok_count": ok_count,
        "fail_count": len(items) - ok_count,
    }


def write_snapshot(snapshot: Dict[str, Any], path: Optional[Path] = None) -> Optional[str]:
    """原子写快照（临时文件 + os.replace）；成功返回路径，失败返回 None，绝不抛。"""
    target = Path(path) if path is not None else DEFAULT_SNAPSHOT_PATH
    tmp: Optional[Path] = None
    try:
        payload = json.dumps(snapshot, ensure_ascii=False, indent=2)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(payload + "\n", encoding="utf-8")
        os.replace(tmp, target)
        tmp = None
        return str(target)
    except Exception:  # noqa: BLE001 - 落盘失败也不抛
        if tmp is not None:
            try:
                tmp.unlink()
            except Exception:  # noqa: BLE001
                pass
        return None


def read_snapshot(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """读回最近一次快照；缺失 / 损坏 / schema 不符都返回 None。"""
    target = Path(path) if path is not None else DEFAULT_SNAPSHOT_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA_VERSION:
        return None
    return payload


def update_macro_snapshot(
    path: Optional[Path] = None,
    *,
    timeout: float = HTTP_TIMEOUT,
    provider_order: Optional[Tuple[str, ...]] = None,
    providers: Optional[Dict[str, Provider]] = None,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
    now: Optional[datetime] = None,
    write: bool = True,
    include_derivatives: bool = False,
    include_extras: bool = False,
    akshare: Any = None,
    futures_api: Any = None,
) -> Dict[str, Any]:
    """抓取 + 原子落盘，返回快照字典；任何失败都只体现在 errors 里。

    include_derivatives=True additionally fetches the V6.1 futures basis,
    member positions and aluminium cost data.  include_extras=True adds the
    V6.2 domestic_macro / global_macro blocks.  Both default to False so the
    existing 8-item scrapers and their tests stay fully offline; the UI
    button opts in explicitly.
    """
    try:
        snapshot = fetch_macro_snapshot(
            timeout=timeout,
            provider_order=provider_order,
            providers=providers,
            http_get=http_get,
            now=now,
        )
    except Exception as exc:  # noqa: BLE001
        snapshot = _degraded_snapshot("%s: %s" % (type(exc).__name__, exc), now)

    if include_derivatives:
        snapshot = attach_derivatives(
            snapshot, now=now, akshare=akshare, futures_api=futures_api
        )

    if include_extras:
        snapshot = attach_macro_extras(
            snapshot, now=now, akshare=akshare
        )

    if write:
        written = write_snapshot(snapshot, path)
        snapshot["snapshot_path"] = written or ""
        if written is None:
            snapshot["errors"].append(
                {"stage": "write", "detail": "快照写入失败（目录不可写或磁盘异常）"}
            )
    else:
        snapshot["snapshot_path"] = ""
    return snapshot


def update_snapshot(
    path: Optional[Path] = None,
    now: Optional[datetime] = None,
    *,
    timeout: float = HTTP_TIMEOUT,
    provider_order: Optional[Tuple[str, ...]] = None,
    providers: Optional[Dict[str, Provider]] = None,
    http_get: Optional[Callable[..., Tuple[Optional[str], str]]] = None,
    write: bool = True,
    include_derivatives: bool = False,
    include_extras: bool = False,
    akshare: Any = None,
    futures_api: Any = None,
) -> Dict[str, Any]:
    """UI 集成入口：抓取 + 落盘，返回快照字典（永不抛异常）。

    按钮回调直接调用即可：成功用于渲染，失败也只读 errors / fail_count，
    不需要 try/except 包裹。
    """
    return update_macro_snapshot(
        path,
        timeout=timeout,
        provider_order=provider_order,
        providers=providers,
        http_get=http_get,
        now=now,
        write=write,
        include_derivatives=include_derivatives,
        include_extras=include_extras,
        akshare=akshare,
        futures_api=futures_api,
    )


def load_snapshot(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """UI 集成入口：读取上一次快照；没有或损坏返回 None。"""
    return read_snapshot(path)


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------
def _fmt_price(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return ("%.4f" if abs(number) < 10 else "%.2f") % number


def _fmt_pct(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "-"
    return "%+.2f%%" % (number * 100.0)


def format_lines(snapshot: Dict[str, Any]) -> List[str]:
    """把快照渲染成中文文本行（CLI / 日志 / 后续 UI 复用）。"""
    lines: List[str] = []
    if not isinstance(snapshot, dict):
        return ["宏观快照无效（%s）" % type(snapshot).__name__]
    fetched = _as_text(snapshot.get("fetched_at")) or "-"
    ok_count = snapshot.get("ok_count")
    fail_count = snapshot.get("fail_count")
    lines.append(
        "宏观快照 %s  schema=%s  成功 %s / 失败 %s"
        % (fetched, _as_text(snapshot.get("schema")) or "-", ok_count, fail_count)
    )
    items = snapshot.get("items") or {}
    for key in ITEM_KEYS:
        spec = SPECS_BY_KEY[key]
        item = items.get(key) if isinstance(items, dict) else None
        item = item if isinstance(item, dict) else {}
        label = _as_text(item.get("label")) or spec["label"]
        if item.get("ok"):
            lines.append(
                "  %-6s %-16s %12s  %8s  %s  [%s]"
                % (
                    key,
                    label,
                    _fmt_price(item.get("last")),
                    _fmt_pct(item.get("chg_pct")),
                    _as_text(item.get("data_date")) or "-",
                    _as_text(item.get("source")) or "-",
                )
            )
        else:
            lines.append(
                "  %-6s %-16s %12s  %8s  失败：%s"
                % (key, label, "-", "-", _as_text(item.get("error")) or "未知原因")
            )
    for error in snapshot.get("errors") or []:
        if not isinstance(error, dict):
            continue
        stage = _as_text(error.get("stage")) or "?"
        detail = _as_text(error.get("detail"))
        item_key = _as_text(error.get("item"))
        suffix = " (%s)" % item_key if item_key else ""
        lines.append("  [%s]%s %s" % (stage, suffix, detail))

    futures = snapshot.get("futures_basis") or {}
    if isinstance(futures, dict) and futures.get("available"):
        lines.append(
            "期货基差 %s  %s"
            % (_as_text(futures.get("as_of")) or "-", _as_text(futures.get("summary")))
        )
        for inst in futures.get("institutions") or []:
            if isinstance(inst, dict) and inst.get("text"):
                lines.append("  %s" % inst["text"])
    else:
        reason = _as_text((futures or {}).get("reason")) if isinstance(futures, dict) else ""
        lines.append("期货基差：暂缺%s" % (("（%s）" % reason) if reason else ""))

    commodity = snapshot.get("commodity_aluminum") or {}
    if isinstance(commodity, dict) and commodity.get("available"):
        lines.append(
            "沪铝成本端 %s  %s"
            % (_as_text(commodity.get("as_of")) or "-", _as_text(commodity.get("summary")))
        )
    else:
        reason = _as_text((commodity or {}).get("reason")) if isinstance(commodity, dict) else ""
        lines.append("沪铝成本端：暂缺%s" % (("（%s）" % reason) if reason else ""))

    domestic = snapshot.get("domestic_macro") or {}
    if isinstance(domestic, dict) and domestic.get("available"):
        lines.append(
            "国内宏观 %s  %s"
            % (_as_text(domestic.get("as_of")) or "-", _as_text(domestic.get("summary")) or "-")
        )
        for item in domestic.get("items") or []:
            if isinstance(item, dict) and item.get("ok") and item.get("stale"):
                lines.append("  数据期说明：%s" % (_as_text(item.get("note")) or _STALE_NOTE))
                break
    else:
        reason = _as_text((domestic or {}).get("reason")) if isinstance(domestic, dict) else ""
        lines.append("国内宏观：暂缺%s" % (("（%s）" % reason) if reason else ""))

    global_macro = snapshot.get("global_macro") or {}
    if isinstance(global_macro, dict) and global_macro.get("available"):
        lines.append(
            "全球宏观 %s  %s"
            % (_as_text(global_macro.get("as_of")) or "-", _as_text(global_macro.get("summary")) or "-")
        )
    else:
        reason = _as_text((global_macro or {}).get("reason")) if isinstance(global_macro, dict) else ""
        lines.append("全球宏观：暂缺%s" % (("（%s）" % reason) if reason else ""))

    return lines
