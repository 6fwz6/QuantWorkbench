# -*- coding: utf-8 -*-
"""Auto-classify watchlist symbols to the exact sector names shown on the sector page.

The sector page uses one of two live sources:
  * Eastmoney industry board (preferred)
  * Sina 49-industry board (fallback, the only reachable one in this environment)

This module freezes the names actually shown by that page into
config/sector_universe.json and maps each symbol's raw industry to one of those
names.  Classification is multi-level and never leaves a blank sector: official
THS industry -> local config -> Sina 49-industry -> 综合行业.  ETF/LOF symbols are
classified by deterministic name/code rules (宽基/行业/跨境/避险/金融/其他ETF).
A failed network lookup still returns a usable fallback and never blocks the
cache write.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from html import unescape
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
SECTOR_CONFIG_PATH = ROOT / "config" / "symbol_sector.json"
SECTOR_UNIVERSE_PATH = ROOT / "config" / "sector_universe.json"

UNCLASSIFIED = "未分类"
FALLBACK_STOCK_SECTOR = "综合行业"
OTHER_ETF = "其他ETF"
# V6.11.2: when every mapping level misses, the prompt must print this exact
# sentence instead of dropping the sector row or raising.  The classifier still
# keeps a safe internal bucket (综合行业) so cache writes never fail.
SECTOR_PCT_MISSING = "所属板块涨跌幅暂缺"

# The sector page currently falls back to Sina's 49-industry taxonomy.  These
# aliases connect the raw company-industry label to that taxonomy.  Keys and
# values are compared after _normalise(), so punctuation and "行业/板块" suffixes
# do not matter.
SECTOR_ALIASES: Dict[str, str] = {
    "汽车零部件": "汽车制造",
    "汽车": "汽车制造",
    "汽车整车": "汽车制造",
    "汽车制造业": "汽车制造",
    "通信传输设备": "电子信息",
    "通信设备": "电子信息",
    "通信服务": "电子信息",
    "集成电路": "电子器件",
    "半导体": "电子器件",
    "电子元件": "电子器件",
    "其他电子": "电子器件",
    "光学光电子": "电子器件",
    "消费电子": "电子器件",
    "计算机设备": "电子信息",
    "计算机应用": "电子信息",
    "it服务": "电子信息",
    "软件服务": "电子信息",
    "互联网服务": "电子信息",
    "钨": "有色金属",
    "稀土": "有色金属",
    "铝": "有色金属",
    "铜": "有色金属",
    "聚氨酯": "化工行业",
    "化学制品": "化工行业",
    "化学原料": "化工行业",
    "化学纤维": "化纤行业",
    "电机": "发电设备",
    "电气设备": "发电设备",
    "电源设备": "发电设备",
    "综合电力设备商": "发电设备",
    "其它通用机械": "机械行业",
    "通用机械": "机械行业",
    "专用设备": "机械行业",
    "仪器仪表": "仪器仪表",
    "白酒": "酿酒行业",
    "啤酒": "酿酒行业",
    "黄酒": "酿酒行业",
    "百货": "商业百货",
    "商业物业经营": "商业百货",
    "小盘": "综合行业",
    "st板块": "综合行业",
    "led": "电子器件",
    "c39计算机、通信和其他电子设备制造业": "电子器件",
    "c34通用设备制造业": "机械行业",
    "c35专用设备制造业": "机械行业",
    "j67资本市场服务": "金融行业",
    "资本市场服务": "金融行业",
    "次新股": "次新股",
    "综合": "综合行业",
    "综合类": "综合行业",
    "环保工程": "环保行业",
    "环保": "环保行业",
    "燃气": "供水供气",
    "水务": "供水供气",
    "航空运输": "交通运输",
    "港口": "交通运输",
    "高速公路": "公路桥梁",
    "路桥": "公路桥梁",
    "酒店": "酒店旅游",
    "旅游": "酒店旅游",
    "景点": "酒店旅游",
    "银行": "金融行业",
    "保险": "金融行业",
    "证券": "金融行业",
    "多元金融": "金融行业",
    "房地产开发": "房地产",
    "园区开发": "开发区",
    "种植业": "农林牧渔",
    "养殖业": "农林牧渔",
    "农产品加工": "农林牧渔",
    "食品加工": "食品行业",
    "饮料制造": "食品行业",
    "中药": "生物制药",
    "化学制药": "生物制药",
    "生物制品": "生物制药",
    "医药商业": "生物制药",
    "医疗服务": "医疗器械",
    "传媒": "传媒娱乐",
    "营销传播": "传媒娱乐",
    "文化传媒": "传媒娱乐",
    "电力": "电力行业",
    "煤炭开采": "煤炭行业",
    "钢铁": "钢铁行业",
    "水泥": "水泥行业",
    "玻璃": "玻璃行业",
    "建筑装饰": "建筑建材",
    "建筑材料": "建筑建材",
    "家用电器": "家电行业",
    "白色家电": "家电行业",
    "纺织制造": "纺织行业",
    "服装家纺": "服装鞋类",
    "造纸": "造纸行业",
    "包装印刷": "印刷包装",
    "塑料": "塑料制品",
    "橡胶": "化工行业",
    "航天航空": "飞机制造",
    "船舶制造": "船舶制造",
    "贸易": "物资外贸",
    "零售": "商业百货",
    "物流": "交通运输",
    "机场": "交通运输",
}

# ETF/LOF category rules.  Order matters: a cross-border fund may also contain a
# broad-index token, so category detection is deliberately sequential.
_ETF_CATEGORY_RULES: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("跨境ETF", ("恒生", "港股", "香港", "纳斯达克", "纳指", "标普", "日经", "德国",
                 "法国", "美国", "中概", "海外", "qdii", "亚太", "东南亚", "沙特")),
    ("避险ETF", ("黄金", "白银", "豆粕", "有色", "能源化工", "商品", "国债", "债券")),
    ("宽基ETF", ("沪深300", "中证300", "中证500", "中证1000", "中证2000", "中证a500",
                 "上证50", "科创50", "科创100", "创业板", "深证100", "北证50",
                 "msci", "a50", "宽基", "全指", "中证全指")),
    ("金融ETF", ("证券", "银行", "保险", "金融", "券商")),
    ("行业ETF", ("半导体", "芯片", "证券", "银行", "医药", "医疗", "新能源", "光伏",
                 "军工", "消费", "白酒", "食品", "地产", "有色", "煤炭", "钢铁",
                 "化工", "机械", "机器人", "人工智能", "通信", "计算机", "传媒",
                 "农业", "养殖", "电力", "能源", "汽车", "建材", "金融", "科技")),
)

_ETF_SECTOR_MAP: Dict[str, str] = {
    "半导体": "电子器件", "芯片": "电子器件", "通信": "电子信息", "计算机": "电子信息",
    "人工智能": "电子信息", "科技": "电子信息", "证券": "金融行业", "银行": "金融行业",
    "金融": "金融行业", "医药": "生物制药", "医疗": "医疗器械", "新能源": "发电设备",
    "光伏": "发电设备", "电力": "电力行业", "军工": "飞机制造", "消费": "商业百货",
    "白酒": "酿酒行业", "食品": "食品行业", "地产": "房地产", "有色": "有色金属",
    "煤炭": "煤炭行业", "钢铁": "钢铁行业", "化工": "化工行业", "机械": "机械行业",
    "机器人": "机械行业", "传媒": "传媒娱乐", "农业": "农林牧渔", "养殖": "农林牧渔",
    "能源": "石油行业", "汽车": "汽车制造", "建材": "建筑建材",
}

_ETF_CODE_PREFIXES = ("15", "16", "50", "51", "52", "56", "58")

_EM_STOCK_URL = (
    "https://push2.eastmoney.com/api/qt/stock/get"
    "?secid={secid}&fields=f57,f58,f127"
)
_SINA_CORP_URL = (
    "https://vip.stock.finance.sina.com.cn/corp/go.php/"
    "vCI_CorpOtherInfo/stockid/{symbol}/menu_num/2.phtml"
)
_SINA_INDUSTRY_RE = re.compile(
    r"所属行业板块.*?<td\s+class=\"ct\"\s+align=\"center\">([^<]+)</td>",
    re.S | re.I,
)
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QuantWorkbench/2.1.5"


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_sector_universe(path: Optional[Path] = None) -> Dict[str, Any]:
    payload = _read_json(path or SECTOR_UNIVERSE_PATH)
    if payload.get("names") and isinstance(payload.get("names"), list):
        return payload
    return {"schema_version": 1, "names": [], "source": "", "source_label": "", "as_of": ""}


def standard_sector_names(path: Optional[Path] = None) -> List[str]:
    return [str(x) for x in load_sector_universe(path).get("names") or [] if str(x).strip()]


def build_universe_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise get_sector_data() output into the frozen standard-name file."""
    sectors = [s for s in (payload.get("sectors") or []) if isinstance(s, dict)]
    names: List[str] = []
    clean: List[Dict[str, Any]] = []
    seen = set()
    for item in sectors:
        name = str(item.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
        clean.append({"code": item.get("code") or "", "name": name})
    if not names:
        raise ValueError("板块接口返回 0 个行业，拒绝写入空的 sector_universe.json")
    return {
        "schema_version": 1,
        "source": payload.get("source") or "",
        "source_label": payload.get("source_label") or "",
        "as_of": payload.get("as_of") or _now(),
        "count": len(names),
        "names": names,
        "sectors": clean,
        "note": "板块页实际展示的标准行业名；分类器只输出这里的名称，未匹配统一为未分类。",
    }


def save_sector_universe(payload: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or SECTOR_UNIVERSE_PATH
    frozen = build_universe_payload(payload)
    _write_json_atomic(target, frozen)
    return frozen


def _normalise(text: Any) -> str:
    value = str(text or "").strip().lower()
    value = value.replace("（", "(").replace("）", ")")
    value = re.sub(r"[\(（].*?[\)）]", "", value)
    value = re.sub(r"(行业|板块|概念|指数|etf|lof|基金)$", "", value)
    value = re.sub(r"[\s\-_/·.,，、]+", "", value)
    return value


def _alias_lookup(raw: str) -> Optional[str]:
    key = _normalise(raw)
    for alias, target in SECTOR_ALIASES.items():
        if _normalise(alias) == key:
            return target
    return None


# V6.12.2: the snapshot may use any of these labels for the same economic
# sector (Eastmoney's 496-row industry list uses 汽车零部件, while the frozen
# Sina list uses 汽车制造).  Keep them equivalent in both directions instead
# of trusting one taxonomy's parent name.
SECTOR_EQUIVALENCE_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("汽车制造", "汽车零部件", "汽车整车", "汽车", "汽车制造业"),
)


def _sector_keys(raw: Any) -> set:
    key = _normalise(raw)
    if not key:
        return set()
    keys = {key}
    alias = _alias_lookup(raw)
    if alias:
        keys.add(_normalise(alias))
    for group in SECTOR_EQUIVALENCE_GROUPS:
        normalised = {_normalise(item) for item in group}
        if key in normalised:
            keys.update(normalised)
    return keys


def sectors_equivalent(left: Any, right: Any) -> bool:
    """True when two sector labels denote the same taxonomy family.

    This is deliberately a small, explicit equivalence table.  It is used only
    for matching a known membership label against a snapshot row; it never
    replaces the frozen universe and never produces a new sector name.
    """
    a = _sector_keys(left)
    b = _sector_keys(right)
    return bool(a and b and (a & b))


def match_sector_detail(raw: Any, universe: Optional[Dict[str, Any]] = None,
                        threshold: float = 0.72) -> Dict[str, Any]:
    """Three-level sector mapping with an explicit audit trail.

    V6.11.2 levels:
      1. exact / synonym dictionary (SECTOR_ALIASES)
      2. normalized equality, substring containment, then fuzzy ratio
      3. no match -> name=None; callers render SECTOR_PCT_MISSING in the prompt

    The function never raises and never invents a sector outside the frozen
    sector-universe name list.
    """
    text = str(raw or "").strip()
    empty = {"name": None, "level": "unmapped", "matched": False, "raw": text}
    if not text:
        return empty
    names = [str(x) for x in ((universe or load_sector_universe()).get("names") or [])]
    if not names:
        return empty
    # V6.12.2: aliases must win over an exact row from the enlarged union
    # taxonomy, otherwise "通信设备" would map to itself instead of the
    # page-standard "电子信息" (and "汽车零部件" instead of "汽车制造").
    alias = _alias_lookup(text)
    if alias and alias != text and alias in names:
        return {"name": alias, "level": "alias", "matched": True, "raw": text}
    if text in names:
        return {"name": text, "level": "exact", "matched": True, "raw": text}
    normal = _normalise(text)
    for name in names:
        if _normalise(name) == normal:
            return {"name": name, "level": "alias", "matched": True, "raw": text}
    # Level 2: containment first, then fuzzy.  Both are deliberately restricted
    # to the frozen universe so "未分类" can never leak into a display label.
    # Check alias keys too: e.g. "通信设备-5G" contains "通信设备", which maps
    # to the page-standard "电子信息".
    for key, value in (SECTOR_ALIASES or {}).items():
        k = _normalise(key)
        if len(k) >= 2 and len(normal) >= 2 and k in normal and value in names:
            return {"name": value, "level": "contains", "matched": True, "raw": text}
    for name in names:
        n = _normalise(name)
        if len(normal) >= 2 and len(n) >= 2 and (normal in n or n in normal):
            return {"name": name, "level": "contains", "matched": True, "raw": text}
    try:
        from difflib import SequenceMatcher
        scored = sorted(
            ((SequenceMatcher(None, normal, _normalise(n)).ratio(), n) for n in names),
            reverse=True,
        )
        if scored and scored[0][0] >= threshold:
            return {"name": scored[0][1], "level": "fuzzy", "matched": True, "raw": text}
    except Exception:
        return empty
    return empty


def match_sector(raw: Any, universe: Optional[Dict[str, Any]] = None,
                 threshold: float = 0.72) -> Optional[str]:
    """Map one raw industry label to an exact name from the sector page."""
    return match_sector_detail(raw, universe, threshold).get("name")


def asset_type_for(symbol: str, name: str = "") -> str:
    code = str(symbol or "")
    upper = str(name or "").upper()
    if "LOF" in upper:
        return "lof"
    if code.startswith(_ETF_CODE_PREFIXES) and (
        "ETF" in upper or "基金" in upper or code.startswith(("15", "16", "50", "51", "52", "56", "58"))
    ):
        return "etf"
    return "stock"


_ETF_CODE_CATEGORY: Dict[str, Tuple[str, str]] = {
    "510300": ("宽基ETF", "沪深300"), "510330": ("宽基ETF", "沪深300"),
    "510500": ("宽基ETF", "中证500"), "512500": ("宽基ETF", "中证500"),
    "588000": ("宽基ETF", "科创50"), "588080": ("宽基ETF", "科创50"),
    "588870": ("宽基ETF", "科创50"), "159915": ("宽基ETF", "创业板"),
    "159919": ("宽基ETF", "沪深300"), "159841": ("金融ETF", "证券"),
    "512480": ("行业ETF", "半导体"), "512760": ("行业ETF", "半导体"),
    "513380": ("跨境ETF", "恒生"), "513100": ("跨境ETF", "纳指"),
    "518880": ("避险ETF", "黄金"), "161226": ("避险ETF", "白银"),
    "159272": ("行业ETF", "机器人"), "159985": ("避险ETF", "豆粕"),
}


def _etf_category(symbol: str, name: str) -> Tuple[str, str, str]:
    """Return (category, concept, display_sector); never returns 未分类."""
    upper = str(name or "").upper()
    digits = str(symbol or "")
    for category, tokens in _ETF_CATEGORY_RULES:
        for token in tokens:
            if token.upper() in upper:
                return category, token, category
    if digits in _ETF_CODE_CATEGORY:
        category, concept = _ETF_CODE_CATEGORY[digits]
        return category, concept, category
    # Last rule from the spec: broad-index numeric tokens, then a safe bucket.
    for token in ("300", "500", "50", "科创", "创业"):
        if token in digits or token in upper:
            return "宽基ETF", token, "宽基ETF"
    return OTHER_ETF, "未识别指数", OTHER_ETF


def classify_etf(symbol: str, name: str = "") -> Dict[str, Any]:
    category, concept, sector = _etf_category(symbol, name)
    return {
        "symbol": str(symbol),
        "name": str(name or symbol),
        "asset_type": asset_type_for(symbol, name),
        "raw_industry": "",
        "industry": category,
        "market_sector": sector,
        "display_sector": sector,
        "theme": category,
        "concept": concept,
        "is_etf": True,
        "confidence": "etf_rule",
        "source": "rule.etf_name",
        "note": "ETF/LOF 按名称与代码规则归类，不强行映射到个股行业。",
    }


def _fetch_json(url: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Referer": "https://quote.eastmoney.com/"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
        raw = resp.read()
    return json.loads(raw.decode("utf-8", "replace"))


def _fetch_em_industry(symbol: str, timeout: float = 2.5) -> str:
    secid = ("1." if str(symbol).startswith(("5", "6", "9")) else "0.") + str(symbol)
    payload = _fetch_json(_EM_STOCK_URL.format(secid=secid), timeout)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return ""
    raw = str(data.get("f127") or "").strip()
    return "" if raw in {"", "-", "None", "null"} else raw


def _fetch_sina_industry(symbol: str, timeout: float = 6.0) -> str:
    req = urllib.request.Request(
        _SINA_CORP_URL.format(symbol=symbol),
        headers={"User-Agent": _UA, "Referer": "https://finance.sina.com.cn/"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
        body = resp.read().decode("gb18030", "replace")
    match = _SINA_INDUSTRY_RE.search(body)
    if not match:
        return ""
    raw = unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()
    return "" if raw in {"", "-", "None", "null"} else raw


def fetch_stock_industry(symbol: str, timeout: float = 6.0) -> Tuple[str, str]:
    """Raw company industry via the V2.3 AkShare -> Baostock -> Eastmoney chain."""
    try:
        from workbench.core.fetchers.industry import lookup_industry
        hit = lookup_industry(symbol, timeout=max(1.0, float(timeout)))
        return hit.industry, "fetchers.%s" % hit.source
    except Exception:
        return "", "unreachable"


def _stock_result_from_raw(code: str, label: str, raw: str, source: str,
                            uni: Dict[str, Any]) -> Dict[str, Any]:
    detail = match_sector_detail(raw, uni)
    sector = detail.get("name")
    if sector:
        confidence = "exact" if detail.get("level") == "exact" else "alias"
        note = ""
        sector_missing = False
    else:
        # Keep a readable internal bucket for caches/UI, but remember that all
        # three mapping levels missed: the prompt will print 所属板块涨跌幅暂缺.
        sector = str(raw or "").strip() or FALLBACK_STOCK_SECTOR
        confidence = "raw" if str(raw or "").strip() else "fallback"
        note = "官方行业未映射到板块页标准名单，保留原始行业名；Prompt 中板块涨跌幅按缺失处理。"
        sector_missing = True
    return {
        "symbol": code, "name": label, "asset_type": asset_type_for(code, label),
        "raw_industry": str(raw or ""), "industry": str(raw or sector),
        "market_sector": sector, "display_sector": sector,
        "theme": "", "concept": "", "is_etf": False,
        "confidence": confidence, "source": source,
        "mapping_level": str(detail.get("level") or "unmapped"),
        "sector_matched": bool(detail.get("matched")),
        "sector_missing": sector_missing,
        "sector_pct_missing": SECTOR_PCT_MISSING if sector_missing else "",
        "standard_source": uni.get("source_label") or "",
        "standard_as_of": uni.get("as_of") or "",
        "note": note,
    }


def _fallback_stock(code: str, label: str, *, source: str = "fallback.default",
                    error: str = "", asset_type: str = "stock") -> Dict[str, Any]:
    return {
        "symbol": code, "name": label, "asset_type": asset_type,
        "raw_industry": "", "industry": FALLBACK_STOCK_SECTOR,
        "market_sector": FALLBACK_STOCK_SECTOR,
        "display_sector": FALLBACK_STOCK_SECTOR,
        "theme": "", "concept": "", "is_etf": False,
        "confidence": "fallback", "source": source,
        "mapping_level": "unmapped", "sector_matched": False,
        "sector_missing": True, "sector_pct_missing": SECTOR_PCT_MISSING,
        "error": str(error or ""),
        "note": "所有行业接口均失败或未配置；归入综合行业，不阻断缓存写入；Prompt 中板块涨跌幅按缺失处理。",
    }


def _valid_cached(entry: Dict[str, Any]) -> bool:
    value = str((entry or {}).get("market_sector") or "").strip()
    if not value or value == UNCLASSIFIED:
        return False
    if value == FALLBACK_STOCK_SECTOR:
        return str(entry.get("confidence") or "") not in {"fallback", "unclassified", ""}
    return True


def _cached_result(code: str, label: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(entry)
    sector = str(result.get("market_sector") or "").strip()
    result.update({
        "symbol": code,
        "name": str(result.get("name") or label),
        "asset_type": str(result.get("asset_type") or asset_type_for(code, label)),
        "display_sector": str(result.get("display_sector") or sector),
        "is_etf": str(result.get("asset_type") or "") in {"etf", "lof"},
        "confidence": str(result.get("confidence") or "kept"),
        "source": str(result.get("source") or "config.preserved"),
    })
    result.setdefault("industry", sector)
    result.setdefault("concept", "")
    result.setdefault("theme", "")
    result.setdefault("note", "")
    result.setdefault("mapping_level", "cached")
    missing = sector == FALLBACK_STOCK_SECTOR and str(result.get("confidence") or "") in {
        "fallback", "unclassified", ""
    }
    result.setdefault("sector_matched", bool(sector) and not missing)
    result.setdefault("sector_missing", missing)
    result.setdefault("sector_pct_missing", SECTOR_PCT_MISSING if missing else "")
    return result


def _fetch_ths_industry(symbol: str, timeout: float = 6.0) -> Tuple[str, str]:
    """First-level lookup: official THS industry membership."""
    try:
        from workbench.core import hithink_api
        rows = hithink_api.industries_for_stocks([symbol]).get(str(symbol)) or []
        names = [str(row.get("name") or "").strip()
                 for row in rows if isinstance(row, dict) and str(row.get("name") or "").strip()]
        if names:
            return "、".join(names[:3]), "hithink.industry"
        return "", "hithink.industry.empty"
    except Exception as exc:  # noqa: BLE001 - network/key failure falls through
        return "", "hithink.unavailable:%s" % exc


def _classify_stock(code: str, label: str, old: Dict[str, Any],
                    *, allow_network: bool, timeout: float,
                    uni: Dict[str, Any], ths_raw: str = "",
                    ths_source: str = "") -> Dict[str, Any]:
    raw = str(ths_raw or "").strip()
    source = str(ths_source or "")
    if not raw and _valid_cached(old):
        return _cached_result(code, label, old)
    if not raw and old.get("raw_industry"):
        raw = str(old.get("raw_industry") or "").strip()
        source = str(old.get("source") or "config.raw_industry")
    if not raw and allow_network:
        try:
            raw = _fetch_sina_industry(code, timeout=timeout)
            source = "sina.corp_other_info"
        except Exception as exc:  # noqa: BLE001
            source = "sina.unavailable:%s" % exc
    if not raw and allow_network:
        try:
            raw, fetched_source = fetch_stock_industry(code, timeout=timeout)
            if raw:
                source = fetched_source or "fetchers.industry"
        except Exception as exc:  # noqa: BLE001
            source = "fetchers.unavailable:%s" % exc
    if raw:
        return _stock_result_from_raw(code, label, raw, source, uni)
    if _valid_cached(old):
        return _cached_result(code, label, old)
    return _fallback_stock(code, label, source=source or "fallback.default")


def get_sector_info_many(symbols: Iterable[str], *, names: Optional[Dict[str, str]] = None,
                         refresh: bool = False, allow_network: bool = True,
                         timeout: float = 6.0, path: Optional[Path] = None,
                         universe: Optional[Dict[str, Any]] = None,
                         write: bool = True, include_concepts: bool = False,
                         existing: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Classify many symbols with cache, batch THS lookup and safe fallbacks.

    Order: official THS industry -> local config -> Sina company page -> legacy
    fetchers -> 综合行业.  ETF/LOF never hit the network and always get one of
    the six ETF categories.
    """
    codes: List[str] = []
    for item in symbols:
        code = str(item or "").strip()
        if re.fullmatch(r"\d{6}", code) and code not in codes:
            codes.append(code)
    if not codes:
        return []
    name_map = dict(names or {})
    uni = universe or load_sector_universe()
    rows = dict(existing) if existing is not None else (load_config(path).get("symbols") or {})
    out: Dict[str, Dict[str, Any]] = {}
    pending: List[str] = []
    changed: List[str] = []

    for code in codes:
        old = rows.get(code) if isinstance(rows.get(code), dict) else {}
        label = str(name_map.get(code) or old.get("name") or code)
        if asset_type_for(code, label) in {"etf", "lof"}:
            result = classify_etf(code, label)
            result["standard_source"] = uni.get("source_label") or ""
            result["standard_as_of"] = uni.get("as_of") or ""
            if (old.get("market_sector") != result.get("market_sector")
                    or old.get("asset_type") != result.get("asset_type")
                    or old.get("display_sector") != result.get("display_sector")
                    or bool(old.get("is_etf")) != bool(result.get("is_etf"))):
                changed.append(code)
            out[code] = result
            continue
        if not refresh and _valid_cached(old):
            out[code] = _cached_result(code, label, old)
        else:
            pending.append(code)

    ths_map: Dict[str, Any] = {}
    ths_error = ""
    if pending and allow_network:
        try:
            from workbench.core import hithink_api
            ths_map = hithink_api.industries_for_stocks(pending) or {}
        except Exception as exc:  # noqa: BLE001 - per-stock fallback handles it
            ths_error = str(exc)
            ths_map = {}

    for code in pending:
        old = rows.get(code) if isinstance(rows.get(code), dict) else {}
        label = str(name_map.get(code) or old.get("name") or code)
        ths_rows = ths_map.get(code) or []
        ths_names = [str(row.get("name") or "").strip()
                     for row in ths_rows if isinstance(row, dict) and str(row.get("name") or "").strip()]
        result = _classify_stock(
            code, label, old, allow_network=allow_network, timeout=timeout,
            uni=uni, ths_raw="、".join(ths_names[:3]),
            ths_source="hithink.industry" if ths_names else ("" if not ths_error else "hithink.unavailable"),
        )
        if old.get("market_sector") != result.get("market_sector") or old.get("source") != result.get("source"):
            changed.append(code)
        out[code] = result

    if include_concepts and allow_network and codes:
        try:
            from workbench.core import hithink_api
            concept_map = hithink_api.concepts_for_stocks(codes)
            for code in codes:
                result = out.get(code)
                if result is None:
                    continue
                rows_c = concept_map.get(code) or []
                names_c = [str(row.get("name") or "").strip()
                           for row in rows_c if isinstance(row, dict) and str(row.get("name") or "").strip()]
                if names_c:
                    result["concepts"] = names_c[:12]
                    if not result.get("concept"):
                        result["concept"] = names_c[0]
        except Exception as exc:  # noqa: BLE001 - concepts are optional enrichment
            for code in codes:
                if code in out:
                    out[code].setdefault("concept_error", str(exc))

    if write:
        try:
            save_classification([out[c] for c in changed], path=path)
        except Exception as exc:  # noqa: BLE001 - cache write must not break UI
            for code in changed:
                if code in out:
                    out[code]["cache_error"] = str(exc)
    return [out[c] for c in codes if c in out]


def get_sector_info(symbol: str, *, name: str = "", refresh: bool = False,
                    allow_network: bool = True, timeout: float = 6.0,
                    path: Optional[Path] = None,
                    universe: Optional[Dict[str, Any]] = None,
                    write: bool = True, include_concepts: bool = False,
                    existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One symbol, never a blank/未分类 sector.  See get_sector_info_many."""
    code = str(symbol or "").strip()
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError("股票代码必须是 6 位数字：%r" % symbol)
    payload = None
    if existing is not None:
        payload = {code: dict(existing)}
    rows = get_sector_info_many(
        [code], names={code: name} if name else None, refresh=refresh,
        allow_network=allow_network, timeout=timeout, path=path,
        universe=universe, write=write, include_concepts=include_concepts,
        existing=payload,
    )
    if not rows:
        raise ValueError("股票代码必须是 6 位数字：%r" % symbol)
    return rows[0]


def _unclassified(symbol: str, name: str = "", asset_type: str = "unknown",
                  source: str = "fallback.unclassified", error: str = "") -> Dict[str, Any]:
    """Backward-compatible name for the safe sector fallback."""
    return _fallback_stock(
        str(symbol), str(name or symbol), source=source, error=error,
        asset_type=asset_type,
    )


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    return _read_json(path or SECTOR_CONFIG_PATH)


def symbol_entry(symbol: str, path: Optional[Path] = None) -> Dict[str, Any]:
    payload = load_config(path)
    rows = payload.get("symbols") or {}
    entry = rows.get(str(symbol))
    return dict(entry) if isinstance(entry, dict) else {}


def sector_for_symbol(symbol: str, path: Optional[Path] = None) -> str:
    entry = symbol_entry(symbol, path)
    value = str(entry.get("market_sector") or "").strip()
    if value and value != UNCLASSIFIED:
        return value
    try:
        result = get_sector_info(
            symbol, allow_network=False, write=False, path=path,
            existing=entry or None,
        )
        return str(result.get("market_sector") or FALLBACK_STOCK_SECTOR)
    except Exception:
        return FALLBACK_STOCK_SECTOR


def symbols_in_sector(sector_name: str, path: Optional[Path] = None) -> List[str]:
    target = str(sector_name or "").strip()
    if not target or target == UNCLASSIFIED:
        return []
    rows = load_config(path).get("symbols") or {}
    out: List[str] = []
    for code, entry in rows.items():
        if not isinstance(entry, dict):
            continue
        values = {
            str(entry.get("market_sector") or "").strip(),
            str(entry.get("display_sector") or "").strip(),
        }
        if target in values:
            out.append(str(code))
    return out


def classify_symbol(symbol: str, *, name: str = "", force: bool = False,
                    allow_network: bool = True, timeout: float = 6.0,
                    universe: Optional[Dict[str, Any]] = None,
                    existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Classify one symbol without writing the cache (classify_and_save does)."""
    return get_sector_info(
        symbol, name=name, refresh=force, allow_network=allow_network,
        timeout=timeout, universe=universe, write=False, existing=existing,
    )


def classify_many(symbols: Iterable[str], *, names: Optional[Dict[str, str]] = None,
                  force: bool = False, allow_network: bool = True,
                  workers: int = 4, timeout: float = 6.0,
                  progress: Optional[Callable[[str, int, int], None]] = None,
                  universe: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Batch version; one THS request for all pending stock codes."""
    codes = [str(s).strip() for s in symbols if str(s).strip()]
    results = get_sector_info_many(
        codes, names=names, refresh=force, allow_network=allow_network,
        timeout=timeout, universe=universe, write=False,
    )
    if progress:
        total = len(results)
        for index, row in enumerate(results, 1):
            try:
                progress(str(row.get("symbol") or ""), index, total)
            except Exception:
                pass
    return results


def _entry_from_result(result: Dict[str, Any], source_note: str) -> Dict[str, Any]:
    sector = str(result.get("market_sector") or "").strip()
    if not sector or sector == UNCLASSIFIED:
        sector = str(result.get("display_sector") or FALLBACK_STOCK_SECTOR).strip()
    entry = {
        "industry": result.get("industry") or sector,
        "market_sector": sector,
        "display_sector": str(result.get("display_sector") or sector),
        "asset_type": result.get("asset_type") or "unknown",
        "is_etf": bool(result.get("is_etf")),
        "theme": result.get("theme") or "",
        "concept": result.get("concept") or "",
        "raw_industry": result.get("raw_industry") or "",
        "confidence": result.get("confidence") or "fallback",
        "source": result.get("source") or "unknown",
        "standard_source": result.get("standard_source") or "",
        "standard_as_of": result.get("standard_as_of") or "",
        "updated": _now(),
        "note": result.get("note") or "",
    }
    concepts = result.get("concepts")
    if isinstance(concepts, list) and concepts:
        entry["concepts"] = [str(item) for item in concepts[:12] if str(item).strip()]
    if result.get("error"):
        entry["error"] = result["error"]
    return entry


def save_classification(results: Iterable[Dict[str, Any]], *,
                       path: Optional[Path] = None,
                       source_note: Optional[str] = None) -> Dict[str, Any]:
    target = path or SECTOR_CONFIG_PATH
    payload = load_config(target)
    rows = dict(payload.get("symbols") or {})
    for result in results:
        code = str(result.get("symbol") or "").strip()
        if not code:
            continue
        old = rows.get(code) if isinstance(rows.get(code), dict) else {}
        merged = dict(old)
        merged.update(_entry_from_result(result, source_note or ""))
        if not merged.get("name") and result.get("name"):
            merged["name"] = result["name"]
        rows[code] = merged
    payload["schema_version"] = 1
    payload["source_note"] = source_note or (
        "自动分类：个股优先同花顺官方行业，其次本地缓存、新浪公司资料、备用抓取；"
        "均失败时归入综合行业。ETF/LOF 按名称与代码规则归入宽基/行业/跨境/避险/金融/其他ETF，绝不空白。"
    )
    payload["updated"] = _now()
    payload["symbols"] = rows
    _write_json_atomic(target, payload)
    return payload


def classify_and_save(symbol: str, *, name: str = "", force: bool = False,
                      allow_network: bool = True, timeout: float = 6.0,
                      path: Optional[Path] = None,
                      universe_path: Optional[Path] = None) -> Dict[str, Any]:
    result = classify_symbol(
        symbol, name=name, force=force, allow_network=allow_network, timeout=timeout,
        universe=load_sector_universe(universe_path),
    )
    save_classification([result], path=path)
    return result


def universe_summary(path: Optional[Path] = None) -> Dict[str, Any]:
    uni = load_sector_universe(path)
    return {
        "count": len(uni.get("names") or []),
        "source": uni.get("source"),
        "source_label": uni.get("source_label"),
        "as_of": uni.get("as_of"),
        "fallback_sector": FALLBACK_STOCK_SECTOR,
        "etf_categories": ["宽基ETF", "行业ETF", "跨境ETF", "避险ETF", "金融ETF", OTHER_ETF],
    }
