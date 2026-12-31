# -*- coding: utf-8 -*-
"""Build a local, copy-pasteable AI diagnosis prompt.

This module is deliberately offline and read-only:

* no HTTP call, no SDK, no model API;
* only local PIT cache, saved backtest manifests, saved parameter scans and the
  market-history snapshot already written by the app are read;
* the prompt is plain Markdown, assembled with string formatting.

The prompt is a research aid, not an order, not a forecast and not investment
advice.  A missing input is shown as "缺失" instead of being guessed.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from workbench.core import (
    alerts,
    backtest,
    backtest_brief,
    basis_view,
    data,
    data_quality,
    external_text,
    etf_intel,
    financial_deep,
    lab_context,
    market_intel,
    macro_fetcher,
    macro_scraper,
    market_regime,
    param_scan,
    prompt_evidence,
    research_library,
    risk,
)

from workbench.core.research_clock import ResearchClock, market_datetime, provider_datetime, research_clock

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR = ROOT / "reports" / "param_scans"
MARKET_DIR = ROOT / "reports" / "market_history"
PROMPT_DIR = ROOT / "reports" / "ai_prompts"
SECTOR_CONFIG_PATH = ROOT / "config" / "symbol_sector.json"

# V7.4.0: the hard constraints are a separate constant so the six-dimension
# (V5) role branch cannot silently drop them again (audit finding m02616).
ROLE_V7_CONSTRAINTS = (
    "如果【策略实验室深度验证】的 WFA 判决为 ❌ 废弃，或全市场定位落在后 50%，"
    "无论技术面多好都必须给出“放弃”结论；只有通过 WFA 且处于市场前列，"
    "才允许适度放宽买入条件（目标价、风控与仓位硬约束不放宽）。"
    "如果【过拟合诊断】的 PBO > 50% 或 DSR < 95%，说明最优参数是多重比较挑出来的，"
    "一律判为过拟合并给出“放弃”；PBO/DSR 缺失时只能写“未检验”，不得当作通过。"
)

ROLE = (
    "你是一个冷酷、客观的量化风控总监，擅长识别过拟合陷阱和风险收益比极差的策略。"
    "请根据以下真实量化数据给出诊断。" + ROLE_V7_CONSTRAINTS
)

# V6.11.2/V6.11.3: sector pct missing text.  Keep the prefix stable for callers;
# the suffix states whether the sector NAME was mapped or not.
SECTOR_PCT_MISSING = "所属板块涨跌幅暂缺"
SECTOR_PCT_MISSING_MAPPED = SECTOR_PCT_MISSING + "（板块名已映射但快照中无对应数据）"
SECTOR_PCT_MISSING_UNMAPPED = SECTOR_PCT_MISSING + "（板块名称无法识别）"

# V6.11.2: layered entry rules.  Keep the wording stable: both the prompt and
# the regression tests assert these exact sentences.
SIGNAL_LAYER_BASE = "【基础层】：收盘价 < 布林下轨 且 RSI(14) < 30。"
SIGNAL_LAYER_TREND = (
    "【趋势过滤层】（若开启）：在基础层满足的前提下，需额外满足 收盘价 > MA200 "
    "或 MA200 斜率 > 0。不满足则标记“趋势过滤未通过，禁止买入”。"
)
SIGNAL_LAYER_VOLUME = (
    "【量能确认层】（若开启）：在基础层满足的前提下，需满足 当日成交量 > "
    "20日均量 × 80%。不满足则标记“量能未确认，禁止买入”。"
)

INSUFFICIENT_CAPITAL_MESSAGE = (
    "⚠️ 资金不足，无法买足 1 手（100 股）：按当前标的现价与 ATR 风险预算，"
    "当前总资金不足以买入最小交易单位。建议增加本金或选择价格更低的标的。"
)

MIN_LOT_CONSTRAINT = (
    "**资金门槛硬约束**：如果风控结果显示资金不足、无法买入一手，请直接给出"
    "“放弃”结论，并明确提示资金门槛（一手所需资金）；不得假设可以拆股买入，"
    "也不得改为推荐其他标的。"
)

# V6.13.2: accrual margin sign convention. A negative accrual margin means
# operating cash flow exceeds reported profit -> high earnings quality.
ACCRUAL_MARGIN_NOTE = (
    "**应计利润率口径（不得误判）**：应计利润率 = (净利润 - 经营现金流) / 总资产。"
    "若为正（利润 > 现金流），说明存在纸面富贵或应收账款堆积，是利空；"
    "若为负（现金流 > 利润），说明公司回款极佳，盈利质量高，是利好。"
    "请勿因负号而误判为利空。"
)


WALK_FORWARD_CONSTRAINT = (
    "**7:3 样本外硬约束**：如果【7:3样本外验证】显示，推荐的参数组"
    "“样本外夏普为负”或“样本外明显弱于样本内”，请直接判断“该策略严重过拟合，不可用于实盘”，"
    "不要盲目相信样本内收益。判定口径：样本外夏普 < 0，或样本内−样本外下滑 > 0.5"
    "（即样本外−样本内 < -0.5）。"
)

POSITION_ROLE = (
    "你现在是该账户的风控总监，该股已经处于持仓状态。请结合当前技术面、宏观风险，"
    "以及用户的持仓成本，给出‘继续持有 / 逢高减仓 / 立即止损’的明确建议。"
)

POSITION_DECISIONS = "继续持有 / 逢高减仓 / 立即止损"

# V5: only used when the caller supplies the six-dimensional intelligence bundle.
# The legacy ROLE / POSITION_ROLE stay as the offline fallback so that every
# pure-local prompt keeps its previous wording and its existing tests.
V5_ROLE = (
    "你是首席投资总监。结合宏观情绪、资金博弈、板块共振及基本面，判断是否买入。"
    "明确指出情绪配合度、资金认可度及潜在利空。"
    "给出‘强烈买入 / 观望 / 放弃’结论。"
)

V5_POSITION_ROLE = (
    "你是首席投资总监，也是该账户的风控总监。该股已经处于持仓状态。请结合宏观情绪、资金博弈、"
    "板块共振、基本面、当前技术面、宏观风险与用户的持仓成本，"
    "给出‘继续持有 / 逢高减仓 / 立即止损’的明确建议；"
    "明确指出情绪配合度、资金认可度及潜在利空。"
)

V5_DECISIONS = "强烈买入 / 观望 / 放弃"

# V6.7.2: ETF mode.  ETF products have no individual-company financials,
# shareholder counts or unlock calendar.  The branch below tells the model to
# switch to index research instead of reporting "data missing".
ETF_SYSTEM_BRANCH = (
    "**ETF 指数投研模式（硬约束）**：如果你收到的诊断标的是 ETF，请切换为指数投研模式：\n"
    "1. 重点分析其跟踪指数的估值分位、技术面趋势。\n"
    "2. 结合宏观环境、大宗商品映射（若是行业 ETF）判断其景气度。\n"
    "3. 参考其折溢价率与资金流向。\n"
    "4. 严禁因为缺少“利润表”或“股东户数”而得出“数据缺失、无法诊断”的结论。"
)

ETF_DIAGNOSTIC_INSTRUCTION = (
    "5. **ETF 指数投研口径**：基于第 6/7 节，逐条明确回答：\n"
    "   ①估值判断：跟踪指数 PE 处于什么区间/分位，当前是偏贵、中性还是偏低；\n"
    "   ②交易结构：ETF 相对 IOPV 是溢价还是折价，基金份额变化指向净申购还是净赎回；\n"
    "   ③事件判断：基金公告中的分红、拆分、停复牌等事件是否改变持有逻辑；\n"
    "   ④景气与传导：若为行业 ETF，结合宏观环境和商品映射判断其景气度与成本端影响。\n"
    "   个股财务、股东户数、限售解禁、预约披露对 ETF 不适用；不得据此写成“缺少利润表、无法诊断”或“接口异常”。"
)

# V6.7.1: a single hard disclaimer used both at the very top of the exported
# prompt and in the system instruction.  Keep the sentence itself unchanged:
# the AI is told to echo it verbatim as the first line of its answer.
DISCLAIMER = "⚠️ 本诊断基于历史数据与量化模型，仅供研究参考，不构成任何买卖建议。"
DISCLAIMER_BLOCK = "> **%s**" % DISCLAIMER

# V6.7: injected after the six-dimensional intelligence section.  The four
# questions are deliberately kept as one constant so tests and the UI can
# assert the exact wording without duplicating it.
V67_HOLOGRAPHIC_INSTRUCTION = (
    "5. **全息坐标与传导对齐**：基于第 7 节，逐条明确回答：\n"
    "   ①长周期判断：当前价处于近1年/近3年历史区间的什么位置，是历史大底、下跌中继、中段还是高位；\n"
    "   ②筹码判断：股东户数环比在 -1% 到 1% 之间时必须写“基本持平，不构成筹码集中或分散的证据”，不得夸大；北向资金若被标记“已失效废弃”则不得当作可用证据，也不得改写为“暂缺”；只有确实无数据时才写“暂缺”；\n"
    "   ③事件判断：财报预约披露、限售解禁等事件意味着利空已出尽，还是仍有待释放；\n"
    "   ④行业背离判断：近20日相对行业超额为负时，是个股独立利空，还是板块整体拖累。\n"
    "   四点必须逐条回答；缺失字段一律写“暂缺/数据缺失”，不得用模型记忆补齐。"
)

GATE_LABELS = {
    "single_position_le_20pct": "单笔仓位 ≤ 20%",
    "atr2_stop_le_1pct": "ATR×2 止损距离 ≤ 总资金 1%",
    "dd_x_exposure_le_10pct": "历史最大回撤 × 投入比例 ≤ 10%",
    "min_lot_affordable": "一手可买性（前置）",
}

BINDING_LABELS = {
    "20% position cap": "20% 单笔仓位上限",
    "1% ATR stop cap": "1% ATR 风险预算上限",
    "both caps equal": "两条上限相等",
    "20% position cap (ATR unavailable)": "20% 仓位上限（ATR 缺失）",
}


# ---------------------------------------------------------------------------
# small formatting helpers
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
        if out != out:
            return None
        return out
    except (TypeError, ValueError):
        return None


def _period_key(value: Any) -> str:
    """V7.4.0: normalise '2026-3', '2026Q1', '2026-03-31', '20260331' to 'YYYY-MM'."""
    text = str(value or "").strip()
    if not text:
        return ""
    digits = re.findall(r"\d+", text)
    if not digits:
        return text
    if len(digits[0]) == 8:
        return "%s-%s" % (digits[0][:4], digits[0][4:6])
    if len(digits[0]) == 6:
        return "%s-%s" % (digits[0][:4], digits[0][4:6])
    if len(digits[0]) == 4 and len(digits) >= 2:
        try:
            month = int(digits[1])
        except ValueError:
            return text
        if 1 <= month <= 12:
            return "%s-%02d" % (digits[0], month)
    return text


def _period_conflict_line(items: List[Any]) -> str:
    """V7.4.0: flag sections that mix two different fiscal periods."""
    grouped: Dict[str, List[str]] = {}
    for pair in items:
        label, value = (pair + ("", ""))[:2] if isinstance(pair, (list, tuple)) else ("", pair)
        key = _period_key(value)
        if not key:
            continue
        grouped.setdefault(key, []).append(str(label or "字段"))
    if len(grouped) <= 1:
        return ""
    parts = "；".join(
        "%s = %s" % ("、".join(ordered), key) for key, ordered in grouped.items()
    )
    return (
        "**⚠️ 报告期冲突**：%s 不属于同一报告期，数字不能相加、相减或互相校验；"
        "各节只对各自报告期成立，跨期比较须先声明口径。" % parts
    )


def _pct(value: Any, digits: int = 2) -> str:
    out = _num(value)
    return "缺失" if out is None else ("%.*f%%" % (digits, out * 100.0))


def _signed_pct(value: Any, digits: int = 2) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%+.*f%%" % (digits, out * 100.0))


def _fixed(value: Any, digits: int = 2) -> str:
    out = _num(value)
    return "缺失" if out is None else ("%.*f" % (digits, out))


def _money(value: Any) -> str:
    out = _num(value)
    return "缺失" if out is None else ("%.2f" % out)


def _amount_cn(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "缺失"
    sign = "-" if number < 0 else ""
    number = abs(number)
    if number >= 1e8:
        return "%s%.2f 亿元" % (sign, number / 1e8)
    if number >= 1e4:
        return "%s%.2f 万元" % (sign, number / 1e4)
    return "%s%.2f 元" % (sign, number)


def _pct_points(value: Any) -> str:
    """Format a value already expressed in percentage points (3.39 -> +3.39%)."""
    out = _num(value)
    return "缺失" if out is None else ("%+.2f%%" % out)


def _cell(value: Any) -> str:
    text = "—" if value is None or value == "" else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _as_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _fmt_int(value: Any) -> str:
    out = _num(value)
    return "缺失" if out is None else ("%.0f" % out)


def _fmt_int_comma(value: Any) -> str:
    out = _num(value)
    return "缺失" if out is None else format(int(round(out)), ",")


def _signed_int(value: Any) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("+%.0f" if out > 0 else "%.0f") % out


def _signed_num(value: Any, digits: int = 2) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%+.*f" % (digits, out))


def _json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except Exception:
        return str(value)


def _symbol_from_ref(ref: Any) -> str:
    text = str(ref or "").strip()
    return text.split("/", 1)[0] if text else ""


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _day_text(value: Any) -> str:
    """Normalize a date-ish value to YYYY-MM-DD; empty string when invalid."""
    text = str(value or "").strip()[:10]
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return ""


def _month_cn(value: Any) -> str:
    """YYYY-MM-DD -> XXXX年X月; empty string when invalid."""
    day = _day_text(value)
    if not day:
        return ""
    return "%s年%d月" % (day[:4], int(day[5:7]))


# ---------------------------------------------------------------------------
# read-only local collectors
# ---------------------------------------------------------------------------
def _eligible_research_artifact(payload: Any, symbol: str, clock: ResearchClock, *, scan: bool = False) -> Any:
    if not clock.historical:
        return payload
    if not isinstance(payload, dict) or not clock.available(payload.get("created_at")):
        return None
    ref = str(payload.get("data_ref") or "").split("/")
    if len(ref) != 5 or ref[0] != str(symbol) or not all(clock.has_day(day) for day in ref[2:4]):
        return None
    if scan:
        window = payload.get("scan_window")
        if window is not None and (
            not isinstance(window, (list, tuple)) or len(window) != 2
            or not all(clock.has_day(day) for day in window)
        ):
            return None
    else:
        period = payload.get("period")
        if (str(payload.get("symbol")) != str(symbol) or not isinstance(period, dict)
                or not all(clock.has_day(period.get(key)) for key in ("first", "last"))):
            return None
    return payload


def _historical_drawdown(run: Any) -> Optional[float]:
    metrics = (run or {}).get("metrics")
    value = _num(metrics.get("max_drawdown")) if isinstance(metrics, dict) else None
    return value if value is not None and 0.0 <= value <= 1.0 else None


def _historical_risk(decision: Dict[str, Any], dd: Optional[float], exposure: Any, tolerance: Any) -> Dict[str, Any]:
    """Remove the caller's potentially current drawdown-derived checks and advice."""
    exposure_value = _num(exposure)
    limit = _num(tolerance)
    projected = dd * exposure_value if dd is not None and exposure_value is not None else None
    passed = projected is not None and limit is not None and projected <= limit + 1e-9
    checks = [item for item in decision.get("checks") or []
              if isinstance(item, dict) and item.get("gate") != "dd_x_exposure_le_10pct"]
    checks.append({"gate": "dd_x_exposure_le_10pct", "passed": passed, "value": projected,
                   "limit": limit, "detail": "按历史准入回撤与风险敞口重新判定" if projected is not None
                   else "历史可用回撤证据缺失；第三闸不通过。"})
    return {key: decision[key] for key in ("binding", "is_affordable", "min_lot_qty", "min_lot_notional", "dynamic_risk")
            if key in decision} | {"checks": checks, "verdict": "PASS" if all(c.get("passed") for c in checks) else "BLOCK"}


def latest_scan(symbol: str, *, directory: Optional[Path] = None,
                clock: Optional[ResearchClock] = None) -> Optional[Dict[str, Any]]:
    """Newest saved scan whose data_ref belongs to *symbol*; no network."""
    target = Path(directory) if directory is not None else SCAN_DIR
    if not target.exists():
        return None
    paths = sorted(
        target.glob("*.json"),
        key=lambda p: (p.stat().st_mtime_ns, p.name),
        reverse=True,
    )
    admitted = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or not payload.get("ok"):
            continue
        if _symbol_from_ref(payload.get("data_ref")) != str(symbol):
            continue
        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows:
            continue
        result = dict(payload)
        result["path"] = str(path)
        if clock is None or not clock.historical:
            return result
        if _eligible_research_artifact(result, symbol, clock, scan=True):
            admitted.append(result)
    return max(admitted, key=lambda item: market_datetime(item["created_at"]), default=None)


def scan_matches_symbol(scan: Optional[Dict[str, Any]], symbol: str) -> bool:
    return bool(scan) and _symbol_from_ref((scan or {}).get("data_ref")) == str(symbol)


def _market_payload_is_usable(payload: Any) -> bool:
    return bool(
        isinstance(payload, dict)
        and payload.get("complete")
        and payload.get("temperature")
        and isinstance(payload.get("sectors"), list)
    )


def market_snapshot_for(
    as_of: str,
    *,
    directory: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Read exactly ``reports/market_history/<as_of>.json``.

    No nearest-date fallback: if the exact file is absent or invalid, the caller
    must show "当日无本地大盘快照" instead of borrowing another day.
    """
    day = _day_text(as_of)
    if not day:
        return None
    target = Path(directory) if directory is not None else MARKET_DIR
    path = target / ("%s.json" % day)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _market_payload_is_usable(payload):
        return None
    if not _eligible_market_snapshot(payload, research_clock(as_of)):
        return None
    result = dict(payload)
    result["path"] = str(path)
    return result


def latest_market_snapshot(*, directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Newest complete market-history snapshot (kept for diagnostics only)."""
    target = Path(directory) if directory is not None else MARKET_DIR
    if not target.exists():
        return None
    paths = sorted(target.glob("????-??-??.json"), reverse=True)
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _market_payload_is_usable(payload):
            continue
        result = dict(payload)
        result["path"] = str(path)
        return result
    return None


def latest_run_manifest(symbol: str, *, clock: Optional[ResearchClock] = None) -> Optional[Dict[str, Any]]:
    """Newest saved same-symbol backtest manifest, loaded through the engine."""
    try:
        runs = [
            row for row in backtest.list_runs()
            if str(row.get("symbol")) == str(symbol)
        ]
    except Exception:
        return None
    admitted = []
    for row in runs:
        try:
            payload = backtest.load_run(str(row.get("run_id")))
        except Exception:
            continue
        manifest = payload.get("manifest") if isinstance(payload, dict) else None
        if isinstance(manifest, dict) and str(manifest.get("symbol")) == str(symbol):
            if clock is None or not clock.historical:
                return manifest
            if _eligible_research_artifact(manifest, symbol, clock):
                admitted.append(manifest)
    return max(admitted, key=lambda item: market_datetime(item["created_at"]), default=None)


def _normalize_symbol(value: Any) -> str:
    text = str(value or "").strip()
    return text.zfill(6) if text.isdigit() else text


def load_sector_membership(
    symbol: str,
    *,
    path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Read one symbol from config/symbol_sector.json.

    The file is the only source of industry membership.  If it is absent or has
    no entry, return None so the prompt can print 【行业归属缺失】 instead of
    guessing from a watchlist tag.
    """
    target = Path(path) if path is not None else SECTOR_CONFIG_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    entries = payload.get("symbols", payload.get("sectors", payload))
    if not isinstance(entries, dict):
        return None
    raw = entries.get(_normalize_symbol(symbol))
    if isinstance(raw, str):
        industry = raw.strip()
        market_sector = industry
        display_sector = industry
        asset_type = ""
        is_etf = False
    elif isinstance(raw, dict):
        industry = str(raw.get("industry") or raw.get("sector") or "").strip()
        market_sector = str(raw.get("market_sector") or "").strip() or industry
        display_sector = str(raw.get("display_sector") or "").strip() or market_sector or industry
        asset_type = str(raw.get("asset_type") or "").strip().lower()
        is_etf = bool(raw.get("is_etf")) or asset_type in ("etf", "lof")
    else:
        return None
    if not industry and not display_sector:
        return None
    return {
        "industry": industry,
        "market_sector": market_sector or industry,
        "display_sector": display_sector or market_sector or industry,
        "asset_type": asset_type,
        "is_etf": is_etf,
        "source": str(payload.get("source_note") or "config/symbol_sector.json"),
    }


def _offline_sector(symbol: str) -> Dict[str, Any]:
    """Classifier fallback that never touches the network.

    Imported lazily so this module's AST-level offline guard still sees no
    network imports at module scope.
    """
    try:
        from . import sector_classifier

        row = sector_classifier.get_sector_info(
            symbol, allow_network=False, write=False
        )
    except Exception:
        return {}
    return row if isinstance(row, dict) else {}


def _find_sector(
    rows: Sequence[Dict[str, Any]],
    wanted: str,
) -> Optional[Dict[str, Any]]:
    wanted = str(wanted or "").strip()
    if not wanted:
        return None
    for row in rows:
        name = str(row.get("name") or "").strip()
        if name and name == wanted:
            return {
                "name": name,
                "pct": _num(row.get("pct")),
                "leader": row.get("leader"),
                "leader_pct": _num(row.get("leader_pct")),
            }
    if len(wanted) < 2:
        return None
    try:
        from . import sector_classifier

        equivalent = sector_classifier.sectors_equivalent
    except Exception:  # noqa: BLE001 - matching must stay best-effort
        equivalent = None
    if equivalent is not None:
        for row in rows:
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            if equivalent(wanted, name):
                return {
                    "name": name,
                    "pct": _num(row.get("pct")),
                    "leader": row.get("leader"),
                    "leader_pct": _num(row.get("leader_pct")),
                }
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        if wanted in name or name in wanted:
            return {
                "name": name,
                "pct": _num(row.get("pct")),
                "leader": row.get("leader"),
                "leader_pct": _num(row.get("leader_pct")),
            }
    return None


def _exact_sector(
    rows: Sequence[Dict[str, Any]],
    wanted: str,
) -> Optional[Dict[str, Any]]:
    wanted = str(wanted or "").strip()
    if not wanted:
        return None
    for row in rows:
        name = str(row.get("name") or "").strip()
        if name and name == wanted:
            return {
                "name": name,
                "pct": _num(row.get("pct")),
                "leader": row.get("leader"),
                "leader_pct": _num(row.get("leader_pct")),
            }
    return None


def _aggregate_sector(
    rows: Sequence[Dict[str, Any]],
    wanted: str,
) -> Optional[Dict[str, Any]]:
    """Equal-weight proxy from finer industry rows containing the mapped name.

    Eastmoney exposes a flat industry list whose names do not always equal the
    local mapped display name (e.g. 601138 is mapped to 电子器件, while the feed
    carries 消费电子 / 品牌消费电子 / 消费电子零部件及组装).  When there is no
    exact row, the children of the mapped industry are a transparent, local
    proxy: equal-weight their reported pct values.  The exact parent row is not
    included, otherwise it would be double-counted with its own children.
    """
    token = str(wanted or "").strip()
    if len(token) < 2:
        return None
    members: List[Dict[str, Any]] = []
    seen = set()
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name or name == token or token not in name:
            continue
        pct = _num(row.get("pct"))
        if pct is None or name in seen:
            continue
        seen.add(name)
        members.append({"name": name, "pct": pct})
    if not members:
        return None
    members.sort(key=lambda item: item["name"])
    avg = sum(float(item["pct"]) for item in members) / float(len(members))
    return {
        "basis_name": token,
        "pct": avg,
        "members": [item["name"] for item in members],
        "member_pcts": {item["name"]: item["pct"] for item in members},
        "count": len(members),
        "method": "equal_weight",
        "note": "板块名无精确快照行；按包含该名称的细分行业等权平均估算",
    }


def sector_context(
    symbol: str,
    snapshot: Optional[Dict[str, Any]],
    *,
    sector_path: Optional[Path] = None,
    historical: bool = False,
) -> Dict[str, Any]:
    """Industry membership from config live only; market rows may be historical.

    A watchlist tag such as "个股-汽车" is deliberately NOT used as an industry
    guess.  Unknown membership stays unknown and is rendered as 【行业归属缺失】.
    """
    if historical:
        # Current-sector config and online-classifier caches do not version membership.
        from workbench.core.sector_classifier import asset_type_for

        asset_type = asset_type_for(_normalize_symbol(symbol))
        membership = None
        offline = ({"asset_type": asset_type, "is_etf": True, "display_sector": "其他ETF",
                    "source": "代码识别资产类型，不推断历史行业"}
                   if asset_type in ("etf", "lof") else {})
    else:
        membership = load_sector_membership(symbol, path=sector_path)
        offline = _offline_sector(symbol) if not membership else {}
    industry = (membership or {}).get("industry") or offline.get("industry")
    market_sector = (
        (membership or {}).get("market_sector")
        or offline.get("market_sector")
        or industry
    )
    display_sector = (
        (membership or {}).get("display_sector")
        or offline.get("display_sector")
        or market_sector
        or industry
    )
    asset_type = (membership or {}).get("asset_type") or offline.get("asset_type") or ""
    is_etf = bool((membership or {}).get("is_etf") or offline.get("is_etf"))
    rows = (snapshot or {}).get("sectors") or []
    display_key = str(market_sector or display_sector or industry or "").strip()
    industry_key = str(industry or "").strip()
    matched = None
    sector_aggregate = None
    sector_match_mode = "missing"
    if rows:
        display_exact = _exact_sector(rows, display_key)
        industry_exact = _exact_sector(rows, industry_key)
        if display_exact is not None:
            matched = display_exact
            sector_match_mode = "exact"
        elif industry_exact is not None:
            # Prefer a transparent child-industry average when the mapped parent
            # has finer rows; a leaf industry with no children stays exact.
            sector_aggregate = _aggregate_sector(rows, industry_key)
            if sector_aggregate is not None:
                sector_match_mode = "aggregate"
            else:
                matched = industry_exact
                sector_match_mode = "industry_exact"
        else:
            sector_aggregate = _aggregate_sector(rows, industry_key) if industry_key else None
            if sector_aggregate is None and display_key and display_key != industry_key:
                sector_aggregate = _aggregate_sector(rows, display_key)
            if sector_aggregate is not None:
                sector_match_mode = "aggregate"
            else:
                matched = _find_sector(rows, display_key) or _find_sector(rows, industry_key)
                sector_match_mode = "contains" if matched is not None else "missing"
    top = []
    for row in rows[:8]:
        top.append(
            {
                "name": row.get("name"),
                "pct": _num(row.get("pct")),
                "leader": row.get("leader"),
                "leader_pct": _num(row.get("leader_pct")),
            }
        )
    sector_missing = bool(
        (offline or {}).get("sector_missing")
        or (membership or {}).get("sector_missing")
    )
    # "mapped" means the sector NAME is known; it says nothing about whether
    # today's market snapshot contains that exact industry row.  Keep the two
    # failure modes separate so the prompt can explain which one happened.
    membership_mapped = bool(
        membership
        and not (membership or {}).get("sector_missing")
        and (market_sector or display_sector or industry)
    )
    if membership_mapped:
        sector_mapped = True
    elif "sector_matched" in (offline or {}):
        sector_mapped = bool((offline or {}).get("sector_matched"))
    else:
        sector_mapped = bool(
            not sector_missing
            and display_sector
            and display_sector not in {"综合行业", "未分类"}
        )
    aggregate_pct = _num((sector_aggregate or {}).get("pct")) if sector_aggregate else None
    matched_pct = _num((matched or {}).get("pct")) if matched else None
    sector_pct = matched_pct if matched_pct is not None else aggregate_pct
    sector_snapshot_hit = sector_pct is not None
    if sector_snapshot_hit:
        sector_pct_missing = ""
    elif sector_mapped:
        sector_pct_missing = SECTOR_PCT_MISSING_MAPPED
    else:
        sector_pct_missing = SECTOR_PCT_MISSING_UNMAPPED
    return {
        "industry": industry,
        "market_sector": market_sector,
        "display_sector": display_sector,
        "asset_type": asset_type,
        "is_etf": is_etf,
        "industry_source": (membership or {}).get("source") or offline.get("source"),
        "mapping_level": (offline or {}).get("mapping_level") or (membership or {}).get("mapping_level") or "unknown",
        "sector_missing": sector_missing,
        "sector_mapped": sector_mapped,
        "sector_pct_missing": sector_pct_missing,
        "sector_snapshot_hit": sector_snapshot_hit,
        "sector_pct_available": sector_pct is not None,
        "sector_pct_source": "snapshot" if sector_snapshot_hit else "",
        "sector_snapshot_pct": sector_pct,
        "sector_match_mode": sector_match_mode,
        "sector_aggregate": sector_aggregate,
        "sector_pct": sector_pct,
        "industry_missing": not bool(display_sector),
        "industry_fallback": display_sector == "综合行业",
        "matched": matched,
        "top": top,
        "as_of": (snapshot or {}).get("trade_date"),
    }


def apply_industry_estimate(
    sector: Dict[str, Any],
    holographic: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """V6.12.2: make the industry-divergence median the canonical sector pct.

    The snapshot and the industry-divergence module use different taxonomies
    (daily board rows vs DuckDB ticker_meta membership).  When the latter has a
    valid 20-day median, it is the *same* number the Prompt prints in section
    7.3, so section 4 must reuse it instead of saying the board pct is missing.
    """
    if not isinstance(sector, dict) or not sector:
        return sector or {}
    if sector.get("is_etf"):
        return sector
    holo = holographic if isinstance(holographic, dict) else {}
    industry = holo.get("industry") or {}
    if not isinstance(industry, dict) or not industry.get("available"):
        return sector
    pct = _num(industry.get("industry_return_pct"))
    if pct is None:
        return sector
    sector["sector_snapshot_pct"] = _num(sector.get("sector_pct"))
    sector["sector_pct"] = pct
    sector["sector_pct_available"] = True
    sector["sector_pct_missing"] = ""
    sector["sector_pct_source"] = "industry_divergence"
    sector["sector_pct_basis"] = "基于行业成分股中位数估算"
    sector["sector_pct_period"] = "近20日"
    sector["sector_estimate"] = {
        "sector": str(industry.get("sector") or sector.get("market_sector") or ""),
        "as_of": str(industry.get("as_of") or holo.get("as_of") or ""),
        "member_count": int(industry.get("member_count") or 0),
        "industry_return_pct": pct,
        "stock_return_pct": _num(industry.get("stock_return_pct")),
        "excess_pct": _num(industry.get("excess_pct")),
        "signal": str(industry.get("signal") or ""),
    }
    return sector


def sector_pct_lines(
    sector: Dict[str, Any],
    display_sector: str,
    missing_text: str,
) -> List[str]:
    """Render exactly one board-pct line, with a single data source."""
    sector = sector if isinstance(sector, dict) else {}
    estimate = sector.get("sector_estimate") or {}
    estimate_pct = _num(sector.get("sector_pct"))
    if estimate and estimate_pct is not None and sector.get("sector_pct_source") == "industry_divergence":
        count = int(estimate.get("member_count") or 0)
        name = str(estimate.get("sector") or display_sector or "行业")
        return [
            "| 所属板块涨跌幅 | %s（近20日，基于 [%s] 等 %d 只成分股中位数估算） |"
            % (_pct_points(estimate_pct), _cell(name), count),
            "| 板块口径 | 基于行业成分股中位数估算，与 7.3 行业背离同源；"
            "不是当日官方板块指数，不再用外部快照二次匹配 |",
        ]
    matched = sector.get("matched")
    matched_pct = _num(matched.get("pct")) if matched else None
    if matched is not None and matched_pct is not None:
        return ["| 所属板块涨跌幅 | %s %s |" % (
            _cell(matched.get("name")), _pct_points(matched_pct)
        )]
    aggregate = sector.get("sector_aggregate") or {}
    aggregate_pct = _num(aggregate.get("pct")) if aggregate else None
    if aggregate and aggregate_pct is not None:
        members = [str(name) for name in (aggregate.get("members") or []) if str(name).strip()]
        member_text = "/".join(members) if members else "缺失"
        count = int(aggregate.get("count") or len(members) or 0)
        return [
            "| 所属板块涨跌幅 | %s（基于 [%s] 等 %d 个细分行业平均估算） |"
            % (_pct_points(aggregate_pct), _cell(member_text), count),
            "| 板块聚合口径 | 行业“%s”下 %d 个细分行业等权均值；非交易所官方大类指数，仅作背景参考 |"
            % (_cell(aggregate.get("basis_name") or display_sector), count),
        ]
    return ["| 所属板块涨跌幅 | %s |" % missing_text]


# ---------------------------------------------------------------------------
# decision-day indicators (strict none cache, as_of cut)
# ---------------------------------------------------------------------------
def _empty_indicators(as_of: str, reason: str) -> Dict[str, Any]:
    return {
        "as_of": _day_text(as_of) or str(as_of or ""),
        "date": None,
        "rows": 0,
        "close": None,
        "sma20": None,
        "std20": None,
        "upper": None,
        "lower": None,
        "deviation_pct": None,
        "rsi14": None,
        "atr14": None,
        "bb_available": False,
        "rsi_available": False,
        "atr_available": False,
        "complete": False,
        "signal": "【无法判定】",
        "triggered": None,
        "signal_reason": reason,
        "bb_window": 20,
        "bb_k": 2.0,
        "rsi_window": 14,
        "atr_window": 14,
        "warnings": [reason],
        "next_bar_note": "未生成决策日指标；没有可用的下一根日线成交价。",
    }


def decision_indicators(
    symbol: str,
    *,
    as_of: str,
    bb_window: int = 20,
    bb_k: float = 2.0,
    rsi_window: int = 14,
    atr_window: int = 14,
    adjust: str = "none",
) -> Dict[str, Any]:
    """Compute the last-row indicator snapshot from the strict PIT none cache.

    Bollinger uses ddof=0 and RSI uses Wilder smoothing, matching the backtest
    engine. ATR is the mean of the latest atr_window true ranges, matching
    data.price_atr and therefore the risk preflight. Missing history is
    reported as insufficient data, never filled or guessed.
    """
    day = _day_text(as_of)
    if not day:
        return _empty_indicators(as_of, "决策日 as_of 无法解析；未计算指标。")
    try:
        bars = data.load_bars(
            symbol,
            start="1990-01-01",
            end=day,
            as_of=day,
            adjust=adjust,
        )
    except Exception as exc:  # noqa: BLE001 - show the missing source, no fallback
        return _empty_indicators(
            day,
            "读取 %s/%s 本地缓存失败，数据不足无法计算：%s" % (symbol, adjust, exc),
        )
    if len(bars) == 0:
        return _empty_indicators(day, "as_of 之前没有可用 bar，数据不足无法计算。")
    bars = bars.dropna(subset=["close"]).reset_index(drop=True)
    if len(bars) == 0:
        return _empty_indicators(day, "收盘价序列为空，数据不足无法计算。")

    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    n = int(len(close))
    mid = close.rolling(bb_window, min_periods=bb_window).mean()
    sd = close.rolling(bb_window, min_periods=bb_window).std(ddof=0)
    upper = mid + float(bb_k) * sd
    lower = mid - float(bb_k) * sd
    bb_available = bool(pd.notna(mid.iloc[-1]) and pd.notna(sd.iloc[-1]))

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(
        alpha=1.0 / float(rsi_window), adjust=False, min_periods=rsi_window
    ).mean()
    avg_loss = loss.ewm(
        alpha=1.0 / float(rsi_window), adjust=False, min_periods=rsi_window
    ).mean()
    rs = avg_gain / avg_loss.mask(avg_loss == 0.0)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)
    rsi = rsi.where(avg_loss.notna())
    rsi_available = bool(pd.notna(rsi.iloc[-1]))

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr_valid = tr.dropna()
    atr_available = bool(len(tr_valid) >= atr_window)
    atr_series = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr = float(tr_valid.tail(atr_window).mean()) if atr_available else None

    # V6.11 long-horizon coordinates. MA200 is the trend gate used by the
    # strategy; the ATR percentile is the volatility gate used by risk sizing.
    ma_window = 200
    ma_slope_window = 20
    ma200_series = close.rolling(ma_window, min_periods=ma_window).mean()
    ma200 = _num(ma200_series.iloc[-1])
    ma200_prev = _num(ma200_series.shift(ma_slope_window).iloc[-1])
    ma200_slope_pct = None
    if ma200 is not None and ma200_prev not in (None, 0.0):
        ma200_slope_pct = (ma200 - float(ma200_prev)) / float(ma200_prev) * 100.0
    ma200_available = bool(ma200 is not None)
    atr_percentile = None
    atr_percentile_samples = 0
    valid_atr = atr_series.dropna()
    if len(valid_atr) > 0:
        window_atr = valid_atr.tail(252)
        current_atr = float(window_atr.iloc[-1])
        atr_percentile_samples = int(len(window_atr))
        # Must match data.atr_percentile(): a handful of ATR points is not a
        # one-year percentile and must not trigger the 90% risk-budget switch.
        if atr_percentile_samples >= 200 and current_atr > 0.0:
            atr_percentile = float((window_atr <= current_atr).mean())

    close_last = float(close.iloc[-1])
    mid_last = _num(mid.iloc[-1])
    sd_last = _num(sd.iloc[-1])
    upper_last = _num(upper.iloc[-1])
    lower_last = _num(lower.iloc[-1])
    rsi_last = _num(rsi.iloc[-1]) if rsi_available else None
    deviation = None
    if lower_last is not None and lower_last != 0.0:
        deviation = (close_last - lower_last) / lower_last * 100.0

    missing: List[str] = []
    if not bb_available:
        missing.append(
            "%d 日布林带需 %d 根 bar，当前 %d 根" % (bb_window, bb_window, n)
        )
    if not rsi_available:
        missing.append(
            "RSI(%d) 需 %d 根 bar，当前 %d 根" % (rsi_window, rsi_window + 1, n)
        )
    if not atr_available:
        missing.append(
            "ATR(%d) 需 %d 根 bar，当前 %d 根" % (atr_window, atr_window + 1, n)
        )
    warnings = []
    if missing:
        warnings.append(
            "决策日指标不足：" + "；".join(missing) + "。数据不足无法计算，未猜值。"
        )

    triggered: Optional[bool] = None
    signal = "【无法判定】"
    reasons: List[str] = []
    if bb_available and rsi_available:
        below = bool(close_last < float(lower_last))
        rsi_low = bool(rsi_last is not None and rsi_last < 30.0)
        triggered = bool(below and rsi_low)
        if triggered:
            signal = "【触发买入】"
            reasons.append(
                "收盘 %.4f < 下轨 %.4f，且 RSI %.2f < 30"
                % (close_last, float(lower_last), float(rsi_last))
            )
        else:
            signal = "【未触发】"
            if not below:
                reasons.append(
                    "收盘 %.4f 未低于下轨 %.4f" % (close_last, float(lower_last))
                )
            if not rsi_low:
                reasons.append("RSI %.2f 未低于 30" % float(rsi_last))
    else:
        reasons.append("布林带或 RSI 数据不足，无法判定入场条件")

    last_date = pd.Timestamp(bars["date"].iloc[-1]).strftime("%Y-%m-%d")
    if last_date == day:
        next_note = (
            "as_of 之后没有新的已发生 bar；下一根日线尚未发生，无成交价，"
            "仅提示入场条件。"
        )
    else:
        next_note = (
            "as_of 当日无 bar（最后可用 bar %s）；未使用 as_of 之后的数据，"
            "无成交价，仅提示入场条件。" % last_date
        )

    return {
        "as_of": day,
        "date": last_date,
        "rows": n,
        "close": close_last,
        "sma20": mid_last,
        "std20": sd_last,
        "upper": upper_last,
        "lower": lower_last,
        "deviation_pct": deviation,
        "rsi14": rsi_last,
        "atr14": atr,
        "ma200": ma200,
        "ma200_slope_pct": ma200_slope_pct,
        "ma200_available": ma200_available,
        "atr_percentile": atr_percentile,
        "atr_percentile_samples": atr_percentile_samples,
        "bb_available": bb_available,
        "rsi_available": rsi_available,
        "atr_available": atr_available,
        "complete": bool(bb_available and rsi_available and atr_available),
        "signal": signal,
        "triggered": triggered,
        "signal_reason": "；".join(reasons) + "。" if reasons else "条件已满足。",
        "bb_window": int(bb_window),
        "bb_k": float(bb_k),
        "rsi_window": int(rsi_window),
        "atr_window": int(atr_window),
        "warnings": warnings,
        "next_bar_note": next_note,
    }


# ---------------------------------------------------------------------------
# context assembly
# ---------------------------------------------------------------------------
def _gate_value(gate: str, value: Any) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    if gate == "min_lot_affordable":
        return "%d 股" % int(out)
    if gate in GATE_LABELS:
        return _pct(out, 4)
    return _fixed(out, 4)


def position_context(
    position: Optional[Dict[str, Any]],
    *,
    price: Any,
    sector: Optional[Dict[str, Any]] = None,
    market: Optional[Dict[str, Any]] = None,
    as_of: Optional[str] = None,
    price_date: Optional[str] = None,
    total_assets: Any = None,
    atr: Any = None,
    stop_mult: Any = 2.0,
) -> Optional[Dict[str, Any]]:
    """Normalise one held position into the prompt's portfolio block.

    Every number is recomputed from the stored cost/shares/stop plus the
    as_of-truncated local close.  Missing fields stay missing; nothing is
    invented and no network call is made.
    """
    if not isinstance(position, dict) or not position:
        return None
    pos = dict(position)
    warnings: List[str] = []
    buy_price = _num(pos.get("buy_price"))
    shares = _num(pos.get("shares"))
    shares_i = int(shares) if shares is not None and shares > 0 else 0
    stop = _num(pos.get("stop_price"))
    if stop is None:
        stop = _num(pos.get("initial_stop"))
    initial_stop = _num(pos.get("initial_stop"))
    current = _num(price)
    if current is None:
        current = _num(pos.get("price"))
    cost = (buy_price * shares_i) if (buy_price is not None and shares_i) else None
    market_value = (current * shares_i) if (current is not None and shares_i) else None
    pnl = (market_value - cost) if (market_value is not None and cost is not None) else None
    pnl_pct = (
        (current / buy_price - 1.0)
        if (current is not None and buy_price not in (None, 0))
        else None
    )
    distance = (
        (current - stop) / current * 100.0
        if (current not in (None, 0) and stop is not None)
        else None
    )
    total_assets_value = _num(total_assets)
    weight = (
        market_value / total_assets_value
        if (market_value is not None and total_assets_value not in (None, 0))
        else None
    )
    atr_value = _num(atr)
    stop_mult_value = _num(stop_mult)
    if stop_mult_value is None or stop_mult_value <= 0:
        stop_mult_value = 2.0
    atr_stop_price = (
        current - atr_value * stop_mult_value
        if (current is not None and atr_value is not None and atr_value > 0)
        else None
    )
    distance_to_atr_stop = (
        (current - atr_stop_price) / current * 100.0
        if (current not in (None, 0) and atr_stop_price is not None)
        else None
    )
    breached = bool(current is not None and stop is not None and current < stop)
    if buy_price is None:
        warnings.append("持仓记录缺少买入价，无法计算浮动盈亏。")
    if shares_i <= 0:
        warnings.append("持仓记录缺少有效股数，无法计算市值与浮动盈亏。")
    if stop is None:
        warnings.append("持仓记录缺少止损价，无法计算距止损空间。")
    if current is None:
        warnings.append("本地缓存没有可用收盘价，持仓无法估值。")
    if price_date and as_of and str(price_date) < str(as_of):
        warnings.append(
            "持仓估值使用最后一根 bar %s，早于决策日 as_of %s；"
            "该标的当日缓存缺失，未用未来数据补齐。" % (price_date, as_of)
        )
    sector = sector or {}
    matched = sector.get("matched") or {}
    aggregate = sector.get("sector_aggregate") or {}
    market = market or {}
    temp = market.get("temperature") or {}
    holding_days = None
    buy_date = str(pos.get("buy_date") or "")
    if buy_date and as_of:
        try:
            holding_days = (datetime.strptime(str(as_of), "%Y-%m-%d").date()
                            - datetime.strptime(buy_date, "%Y-%m-%d").date()).days
        except ValueError:
            holding_days = None
    return {
        "held": True,
        "buy_date": buy_date,
        "buy_price": buy_price,
        "shares": shares_i,
        "cost": cost,
        "initial_stop": initial_stop,
        "stop_price": stop,
        "stop_source": str(pos.get("stop_source") or ("atr" if stop is not None else "缺失")),
        "stop_updated": str(pos.get("stop_updated") or ""),
        "current_price": current,
        "price_date": str(price_date or pos.get("price_date") or ""),
        "market_value": market_value,
        "total_assets": total_assets_value,
        "weight": weight,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "distance_to_stop_pct": distance,
        "atr": atr_value,
        "atr_stop_mult": stop_mult_value,
        "atr_stop_price": atr_stop_price,
        "distance_to_atr_stop_pct": distance_to_atr_stop,
        "breached": breached,
        "stop_advice": pos.get("stop_advice") or {},
        "holding_days": holding_days,
        "sector_name": (
            matched.get("name")
            or aggregate.get("basis_name")
            or sector.get("market_sector")
            or sector.get("industry")
        ),
        "sector_pct": (
            _num(matched.get("pct"))
            if matched else _num(aggregate.get("pct"))
        ),
        "market_temperature": _num(temp.get("score")),
        "market_label": temp.get("label"),
        "note": str(pos.get("note") or ""),
        "warnings": warnings,
    }


_AVAILABILITY_FIELDS = ("available_at", "published_at", "generated_at", "fetched_at",
                        "snapshot_fetched_at", "saved_at", "cache_generated_at", "ingest_ts")


def _stamps_fit(payload: Dict[str, Any], clock: ResearchClock, *, required: bool = True) -> bool:
    # A report_date may be a copied trade day. It is a proof only if it has a time.
    stamps = [payload[key] for key in _AVAILABILITY_FIELDS if payload.get(key)]
    report_date = payload.get("report_date")
    if market_datetime(report_date) is not None:
        stamps.append(report_date)
    elif report_date and not clock.has_day(report_date):
        return False
    return (bool(stamps) or not required) and all(clock.available(value) for value in stamps)


def _source_supported_at(payload: Any, clock: ResearchClock) -> bool:
    """Separate the observed trading day from when the artifact became available."""
    return (
        isinstance(payload, dict)
        and clock.has_day(payload.get("trade_date"), exact=True)
        and (not clock.historical or _stamps_fit(payload, clock))
    )


def _eligible_market_snapshot(payload: Any, clock: ResearchClock) -> Optional[Dict[str, Any]]:
    if not _source_supported_at(payload, clock):
        return None
    if clock.historical:
        for block in payload.values():
            parts = block if isinstance(block, list) else (block,)
            for part in parts:
                if isinstance(part, dict) and (
                    not _stamps_fit(part, clock, required=False)
                    or any(part.get(key) and not clock.has_day(part[key])
                           for key in ("as_of", "trade_date", "data_date"))
                ):
                    return None
    return payload


def _eligible_connect(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        return {}
    if not clock.historical:
        return payload
    if payload.get("available") and _eligible_market_snapshot(payload, clock):
        return payload
    return {"available": False, "reason": "历史截止前无可证实可用的沪深港通快照"}


def _eligible_holographic(payload: Any, symbol: str, clock: ResearchClock) -> Dict[str, Any]:
    if not clock.historical:
        return payload if isinstance(payload, dict) else {}
    from workbench.core.holographic import historical_context

    return historical_context(payload, clock, symbol=symbol)


def _eligible_dual(payload: Any, symbol: str, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        return {}
    if not clock.historical:
        return payload
    if not clock.has_day(payload.get("as_of"), exact=True):
        return {}
    stamps = payload.get("leg_created_at")
    strategies = payload.get("strategies")
    if (not isinstance(stamps, list) or len(stamps) != len(DUAL_STRATEGY_LABELS)
            or not isinstance(strategies, list) or len(strategies) != len(stamps)
            or not all(isinstance(item, dict) and item.get("ok") for item in strategies)
            or not all(clock.available(stamp) for stamp in stamps)):
        return {}
    if not _eligible_research_artifact(dict(payload, period=payload.get("window")), symbol, clock):
        return {}
    return payload


def _eligible_capital(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        return {}
    if not clock.historical:
        return payload
    from workbench.core.capital_flow import available_at_decision

    out = dict(payload) if available_at_decision(payload, clock) else {}
    if payload.get("hsgt"):
        out["hsgt"] = _eligible_connect(payload["hsgt"], clock)
    return out


def _eligible_macro(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("available") is False:
        return {}
    if not clock.historical:
        return payload
    if not payload.get("available") or not clock.has_day(payload.get("date"), exact=True):
        return {}
    if not _stamps_fit(payload, clock):
        return {}
    auto = payload.get("auto_external")
    if auto and (not isinstance(auto, dict) or not _stamps_fit(auto, clock)):
        return {}  # The original series was overwritten; the aggregate is unprovable.
    external = payload.get("external_markets") or {}
    events = payload.get("events") or []
    if not isinstance(external, dict) or not isinstance(events, (list, tuple)):
        return {}
    parts = list(external.values()) + list(events)
    for part in parts:
        if isinstance(part, dict) and (
            not _stamps_fit(part, clock, required=False)
            or any(part.get(key) and not clock.has_day(part[key])
                   for key in ("data_date", "trade_date", "event_date", "date"))
        ):
            return {}
    return payload


def _eligible_macro_snapshot(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not payload:
        return {}
    if not clock.historical:
        return payload
    if not _stamps_fit(payload, clock):
        return {}
    if any(payload.get(key) and not clock.has_day(payload[key], exact=True)
           for key in ("as_of", "trade_date")):
        return {}
    out = dict(payload)
    # A snapshot's own capture is a conservative bound for its components; a
    # child with inconsistent metadata cannot borrow that bound.
    for key, block in payload.items():
        if isinstance(block, dict) and (
            not _stamps_fit(block, clock, required=False)
            or any(block.get(day_key) and not clock.has_day(block[day_key])
                   for day_key in ("as_of", "trade_date", "data_date"))
        ):
            out.pop(key, None)
    return out


def _eligible_stock(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not clock.historical:
        return payload if isinstance(payload, dict) else {}
    stock = dict(payload)
    # Stock concepts, anomalies and valuation_snapshot are latest-only APIs.
    for key in ("concepts", "anomaly", "valuation", "pe_history"):
        stock.pop(key, None)
    stock["sector_status"] = "HISTORY_UNAVAILABLE"
    stock["financial"] = market_intel.eligible_financial_ratios(stock.get("financial"), clock)
    absolute = stock.get("financial_absolute")
    if isinstance(absolute, dict):
        absolute = dict(absolute)
        for kind, fields in (("income", ("parent_holder_net_profit",)),
                             ("cash", ("act_cash_flow_net",)),
                             ("balance", ("debt_ratio", "assets_total", "total_debt"))):
            if not (clock.has_day(absolute.get(kind + "_period_end")) and
                    clock.available(provider_datetime(absolute.get(kind + "_published_at")))):
                for key in (kind, kind + "_date", kind + "_period_end", kind + "_published_at", *fields):
                    absolute.pop(key, None)
        stock["financial_absolute"] = absolute
    else:
        stock.pop("financial_absolute", None)
    stock["news"] = market_intel.eligible_news(stock.get("news") or [], clock)
    stock["event_calendar"] = market_intel.extract_events(stock["news"], str(clock.as_of))
    if not stock["news"]:
        stock.pop("news_source", None)
    return stock


def _eligible_intel(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not payload or not clock.historical:
        return payload if isinstance(payload, dict) else {}
    if payload.get("as_of") and not clock.has_day(payload["as_of"], exact=True):
        return {}
    out = dict(payload)
    if not _eligible_market_snapshot(out.get("market"), clock):
        out.pop("market", None)
    out["stock"] = _eligible_stock(out.get("stock"), clock)
    return out


def _eligible_deep_financial(payload: Any, clock: ResearchClock) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not clock.historical:
        return payload if isinstance(payload, dict) else {}
    if not payload or (payload.get("as_of") and not clock.has_day(payload["as_of"], exact=True)):
        return {}
    out = dict(payload)
    if not financial_deep.period_available(out.get("latest"), clock):
        for key in ("latest", "periods", "metrics", "audit", "supplemented_fields"):
            out.pop(key, None)
        out["quarters_fetched"] = 0
    for key in ("forecast", "target_price", "audit"):
        item = out.get(key)
        if not isinstance(item, dict) or not clock.available(provider_datetime(item.get("published_at"))):
            out.pop(key, None)
    return out


def make_context(
    symbol: str,
    *,
    name: str,
    as_of: str,
    capital: float,
    price_info: Dict[str, Any],
    decision: Dict[str, Any],
    max_qty: int,
    cap_detail: Optional[Dict[str, Any]] = None,
    qty: int = 0,
    strategy_dd: Optional[float] = 0.10,
    auto_dd: Optional[float] = None,
    auto_run: str = "",
    invested_pct: float = 1.0,
    total_loss: float = 0.10,
    stop_mult: float = 2.0,
    run: Optional[Dict[str, Any]] = None,
    scan: Optional[Dict[str, Any]] = None,
    scan_timeout: bool = False,
    scan_error: str = "",
    robustness: Optional[Dict[str, Any]] = None,
    snapshot: Optional[Dict[str, Any]] = None,
    indicators: Optional[Dict[str, Any]] = None,
    position: Optional[Dict[str, Any]] = None,
    diagnosis_mode: str = "",
    dd_note: str = "",
    intel: Optional[Dict[str, Any]] = None,
    macro: Optional[Dict[str, Any]] = None,
    derivatives: Optional[Dict[str, Any]] = None,
    macro_extras: Optional[Dict[str, Any]] = None,
    futures_pressure: Optional[Dict[str, Any]] = None,
    holographic: Optional[Dict[str, Any]] = None,
    etf: Optional[Dict[str, Any]] = None,
    capital_flow: Optional[Dict[str, Any]] = None,
    financial_deep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a prompt context from already-read local objects."""
    clock = research_clock(as_of)
    day = _day_text(as_of)
    price = _num(price_info.get("price")) or 0.0
    atr = _num(price_info.get("atr14"))
    qty_used = int(qty) if int(qty or 0) > 0 else int(max_qty)
    warnings: List[str] = []
    if clock.historical:
        run = _eligible_research_artifact(run, symbol, clock)
        scan = _eligible_research_artifact(scan, symbol, clock, scan=True)
        robustness = None  # Recompute only from the admitted scan.
        auto_dd = strategy_dd = _historical_drawdown(run)
        auto_run = str((run or {}).get("run_id") or "")
        dd_note = "" if auto_dd is not None else "历史截止前可用的同标的回撤证据缺失，第三闸不通过。"

    snapshot_day = _day_text(snapshot.get("trade_date")) if isinstance(snapshot, dict) else ""
    market = _eligible_market_snapshot(snapshot, clock)
    sector = sector_context(symbol, market, historical=clock.historical)
    etf_info = etf_intel.historical_context(etf, as_of, clock=clock, symbol=symbol) or None
    capital_info = _eligible_capital(capital_flow, clock) or None
    etf_active = bool(
        (isinstance(etf_info, dict) and etf_info.get("is_etf"))
        or sector.get("is_etf")
        or str(sector.get("asset_type") or "").lower() == "etf"
    )
    ind = indicators if isinstance(indicators, dict) else _empty_indicators(
        as_of, "决策日指标未计算；数据缺失。"
    )
    position_info = position_context(
        position,
        price=price if price else None,
        sector=sector,
        market=market,
        as_of=day,
        price_date=price_info.get("date"),
        total_assets=capital,
        atr=atr,
        stop_mult=stop_mult,
    )

    if position_info and position_info.get("warnings"):
        warnings.extend(str(x) for x in position_info["warnings"])
    if ind.get("warnings"):
        warnings.extend(str(x) for x in ind["warnings"])
    scan_timeout = bool(scan_timeout)
    scan_error = str(scan_error or "").strip()
    if scan is None:
        if scan_timeout:
            warnings.append(scan_error or "参数扫描超时，仅基于单次回测；AI 无法诊断过拟合风险。")
        elif scan_error:
            warnings.append(scan_error)
        else:
            warnings.append("未运行参数扫描，AI 将无法诊断过拟合风险。")
    elif run is not None:
        scan_ref = str(scan.get("data_ref") or "")
        run_ref = str(run.get("data_ref") or "")
        if scan_ref and run_ref and scan_ref != run_ref:
            scan_window = scan.get("scan_window") or []
            window_text = (
                "（近 %s 至 %s 的独立 PIT 稳健性窗口）"
                % (scan_window[0], scan_window[1])
                if isinstance(scan_window, (list, tuple)) and len(scan_window) == 2
                else ""
            )
            warnings.append(
                "参数扫描%s的 data_ref（%s）与回测的 data_ref（%s）不是同一份数据，"
                "矩阵与回测指标不能直接横向比较；提示词已同时标注两者。"
                % (window_text, scan_ref, run_ref)
            )
    if run is None:
        warnings.append("未找到同标的回测记录，Prompt 中回测指标会显示缺失。")
    if market is None:
        if snapshot is not None and clock.historical and snapshot_day == day:
            warnings.append("当日无可用本地大盘快照：缺少历史截止前可用时刻，或存在超截止的成分证据。")
        elif snapshot is not None:
            warnings.append(
                "传入的大盘快照交易日（%s）与决策日 as_of（%s）不一致，已丢弃；"
                "当日无本地大盘快照，不得用其他日期替代。"
                % (snapshot_day or "缺失", day or "缺失")
            )
        else:
            warnings.append(
                "当日无本地大盘快照（as_of=%s）；不得使用其他日期快照，"
                "不得臆造大盘温度或板块涨跌幅。" % (day or "缺失")
            )
    robustness_payload = (
        robustness if isinstance(robustness, dict) and robustness
        else _safe_robustness(scan)
    )
    intel_info = _eligible_intel(intel, clock) or None
    if etf_active:
        intel_info = None
    elif intel_info is None:
        warnings.append(
            "未获取六维市场情报（官方 API 未接入或调用失败）；"
            "宏观情绪、资金博弈、板块共振与估值财务维度按“数据缺失”处理，不得臆造。"
        )
    else:
        intel_day = _day_text(intel_info.get("as_of"))
        market_day = _day_text((intel_info.get("market") or {}).get("trade_date"))
        if intel_day and intel_day != day:
            warnings.append(
                "六维情报的 as_of（%s）与决策日 as_of（%s）不一致；"
                "跨日情报只能作为背景参考，不得当作决策时点已知信息。"
                % (intel_day or "缺失", day or "缺失")
            )
        elif market_day and market_day != day:
            warnings.append(
                "六维情报的市场快照交易日（%s）与决策日 as_of（%s）不一致；"
                "该市场环境只能作为当前背景参考，不得当作决策时点已知信息。"
                % (market_day or "缺失", day or "缺失")
            )
        intel_errors = intel_info.get("errors") or []
        if intel_errors:
            warnings.append(
                "六维情报有 %d 项接口失败（%s）；失败维度在 Prompt 中按“数据缺失”呈现，"
                "不影响其他维度。" % (
                    len(intel_errors),
                    "；".join(
                        str(item.get("section") or "unknown")
                        for item in intel_errors[:6]
                        if isinstance(item, dict)
                    ) or "未知",
                )
            )
    macro_info = _eligible_macro(macro, clock) or None
    if clock.historical and not macro_info:
        warnings.append("历史宏观数据暂缺：缺少同决策日且可证实在截止前已知的宏观快照；不参与评级、熔断或强制放弃。")
    elif not macro_info or not macro_info.get("available"):
        warnings.append(
            "今日宏观数据暂缺（本地“宏观信息”文件夹不存在、为空或解析失败）；"
            "不得编造宏观事件、外盘涨跌或风险等级。"
        )
    else:
        macro_day = _day_text(macro_info.get("date"))
        if macro_day and day and macro_day != day:
            warnings.append(
                "宏观数据日（%s）与决策日 as_of（%s）不一致；"
                "只能作为背景参考，不得当作决策时点已知信息，也不得据此改写 PIT 指标。"
                % (macro_day or "缺失", day or "缺失")
            )
    derivatives_info = _eligible_macro_snapshot(derivatives, clock) or None
    if derivatives_info is None:
        warnings.append(
            "未读取期货基差/沪铝快照；Prompt 中【期货市场信号】【成本端传导】按“数据暂缺”呈现，不重复输出第二份期货模块。"
        )
    else:
        futures_info = derivatives_info.get("futures_basis") or {}
        commodity_info = derivatives_info.get("commodity_aluminum") or {}
        if not (futures_info.get("available") or commodity_info.get("available")):
            warnings.append(
                "期货基差与沪铝快照均暂缺；Prompt 已标注“数据暂缺”，不得编造期指升贴水或成本方向。"
            )
        for label, block in (("期货", futures_info), ("沪铝", commodity_info)):
            block_day = _day_text((block or {}).get("as_of"))
            if block_day and day and block_day != day:
                warnings.append(
                    "%s快照交易日（%s）与决策日 as_of（%s）不一致；只能作为当前背景参考，"
                    "不得当作决策时点已知信息。" % (label, block_day, day)
                )
    extras_info = _eligible_macro_snapshot(macro_extras, clock)
    extras_domestic = extras_info.get("domestic_macro") or {}
    extras_global = extras_info.get("global_macro") or {}
    if not any(
        isinstance(block, dict) and block.get("available")
        for block in (extras_domestic, extras_global)
    ):
        warnings.append(
            "国内外宏观快照暂缺；Prompt 的【宏观周期】按“数据暂缺”呈现，"
            "不得编造 CPI/PPI/M2/社融/LPR 或美国核心 CPI/非农/联邦基金利率。"
        )
    pressure_info = _eligible_macro_snapshot(futures_pressure, clock)
    if not pressure_info.get("available"):
        warnings.append(
            "独立期货监控数据暂缺；Prompt 的【期货市场信号】仅展示可用部分，"
            "不得编造 IF/IH/IM 贴水或机构净空持仓变化，也不另起重复的期货压制数据表。"
        )
    holo_info = _eligible_holographic(holographic, symbol, clock) or None
    if etf_active:
        holo_info = None
        for msg in (etf_info or {}).get("warnings") or []:
            text = str(msg or "").strip()
            if text:
                warnings.append(text)
        if not etf_info:
            warnings.append(
                "未读取 ETF 专属数据（指数估值/折溢价/份额/公告）；Prompt 第 6/7 节按“暂缺”呈现，"
                "不得改用个股财务口径补齐。"
            )
    elif holo_info is None:
        warnings.append(
            "未读取全息坐标/筹码/事件/行业背离；Prompt 第 7 节按“暂缺”呈现，"
            "不得臆造历史分位、北向、股东户数、披露日或解禁日。"
        )
    else:
        holo_warning = str(holo_info.get("warning") or "").strip()
        if holo_warning:
            warnings.append(holo_warning)
        holo_day = _day_text(holo_info.get("as_of"))
        if holo_day and day and holo_day != day:
            warnings.append(
                "全息数据的 as_of（%s）与决策日 as_of（%s）不一致；"
                "只能作为背景参考，不得当作决策时点已知信息。"
                % (holo_day, day)
            )
    if holo_info and not etf_active and not clock.historical:
        sector = apply_industry_estimate(sector, holo_info)
    if clock.historical:
        warnings.append("缺少历史行业成分版本，未使用现时行业映射、行业中位回报或板块联动。")
    elif sector.get("industry_missing"):
        warnings.append(
            "【板块归属缺失】%s 未能归类；系统应回退到“综合行业/其他ETF”，"
            "不得臆造具体行业或板块涨跌幅。" % symbol
        )
    elif sector.get("industry_fallback"):
        warnings.append(
            "%s 无精确行业映射，已归入“综合行业”；"
            "不得据此推断具体行业，也不得把综合行业当作真实板块涨跌幅。" % symbol
        )
    elif (
        market is not None
        and sector.get("sector_pct") is None
        and not sector.get("sector_pct_available")
    ):
        if sector.get("is_etf"):
            warnings.append(
                "所属板块为 %s（ETF 规则口径），大盘快照没有同名行业板块；"
                "ETF 不参与概念涨停统计，板块涨跌幅不臆造。"
                % (sector.get("display_sector") or sector.get("market_sector"))
            )
        else:
            warnings.append(
                "行业归属为 %s（本地口径 %s），但当日大盘快照没有匹配板块；"
                "板块涨跌幅按缺失处理，不得臆造。"
                % (sector.get("industry"), sector.get("market_sector"))
            )

    max_dd = _num(strategy_dd)
    tolerance = _num(total_loss)
    if not clock.historical and max_dd is None:
        max_dd = 0.0
    tolerance = 0.0 if tolerance is None else tolerance
    is_position_mode = bool(
        position_info
        and str(diagnosis_mode or "position").lower() == "position"
    )
    gate3_check: Dict[str, Any] = {}
    for item in decision.get("checks") or []:
        if isinstance(item, dict) and item.get("gate") == "dd_x_exposure_le_10pct":
            gate3_check = item
            break
    if is_position_mode:
        # V6.6.3: 持仓体检的 exposure 是“该股当前持仓市值 / 账户总资产”，
        # 不是新增买入名义金额。买入维度的 suggested_qty / notional 必须为空，
        # 防止 Prompt 或 UI 把持仓体检误读成加仓建议。
        market_value = _num(position_info.get("market_value")) or 0.0
        suggested_qty = None
        suggested_notional = None
        exposure = (market_value / float(capital)) if capital > 0 else 0.0
        exposure_source = "当前持仓市值 / 账户总资产（持仓体检口径，自动）"
        exposure_definition = "该股当前持仓市值 / 账户总资产（不是新增买入金额，也不是满仓假设）"
        projected = max_dd * exposure if max_dd is not None else None
        gate3_passed = projected is not None and projected <= tolerance + 1e-9
    else:
        suggested_qty = int(gate3_check.get("suggested_qty") or max_qty or 0)
        suggested_notional = _num(gate3_check.get("suggested_notional"))
        if suggested_notional is None and price > 0 and suggested_qty > 0:
            suggested_notional = price * suggested_qty
        exposure = _num(gate3_check.get("exposure"))
        exposure_source = "第一二闸建议买入名义金额 / 账户总资金（自动）"
        exposure_definition = "第一二闸建议买入名义金额 / 账户总资金（不是满仓假设，也不是用户手填比例）"
        if exposure is None and suggested_notional is not None and capital > 0:
            exposure = suggested_notional / float(capital)
        if exposure is None:
            # V6.2: 第三闸不再假设满仓。缺少自动 exposure 时 fail closed 为 0，
            # 不退回旧的“投入比例”默认 100%。
            exposure = 0.0
            exposure_source = "缺少自动 exposure（fail closed，不假设满仓）"
        exposure = 0.0 if exposure is None else exposure
        projected = _num(gate3_check.get("projected_loss_pct"))
        if clock.historical or projected is None:
            projected = max_dd * exposure if max_dd is not None else None
        gate3_passed = projected is not None and projected <= tolerance + 1e-9
        if not clock.historical and gate3_check.get("passed") is not None:
            gate3_passed = bool(gate3_check.get("passed"))
    if clock.historical:
        decision = _historical_risk(decision, max_dd, exposure, tolerance)
    decision_affordable = decision.get("is_affordable")
    if is_position_mode:
        is_affordable = None
    elif decision_affordable is not None:
        is_affordable = bool(decision_affordable)
    else:
        is_affordable = bool((suggested_qty or 0) > 0)
    exposure = 0.0 if exposure is None else exposure
    run_period = (run or {}).get("period") or {}
    sample_first = run_period.get("first")
    sample_last = run_period.get("last")
    if auto_dd is not None and abs(float(auto_dd) - max_dd) <= 1e-9:
        dd_source = "最近同标的回测（run_id=%s）" % (auto_run or "缺失")
    elif auto_dd is not None:
        dd_source = (
            "手动输入；最近同标的回测 run_id=%s 的 max_dd 为 %.2f%%"
            % (auto_run or "缺失", float(auto_dd) * 100.0)
        )
    else:
        dd_source = ("历史截止前无可用回撤证据" if clock.historical
                     else "手动输入；无同标的回测，样本区间未知")
    auto_dd_value = _num(auto_dd)
    dd_is_manual = bool(
        auto_dd_value is not None and abs(auto_dd_value - max_dd) > 1e-9
    )
    dynamic_risk = decision.get("dynamic_risk") if isinstance(decision.get("dynamic_risk"), dict) else {}
    gate3 = {
        "max_dd": max_dd,
        "dynamic_risk": dynamic_risk,
        "auto_max_dd": auto_dd_value,
        "dd_is_manual": dd_is_manual,
        "exposure": exposure,
        "exposure_source": exposure_source,
        "exposure_definition": exposure_definition,
        "suggested_qty": suggested_qty,
        "suggested_notional": suggested_notional,
        "is_affordable": is_affordable,
        "min_lot_qty": int(decision.get("min_lot_qty") or 100),
        "min_lot_notional": _num(decision.get("min_lot_notional")),
        "market_value": (_num(position_info.get("market_value")) if is_position_mode else None),
        "position_mode": is_position_mode,
        "projected": projected,
        "tolerance": tolerance,
        "passed": bool(gate3_passed),
        "max_dd_source": dd_source,
        "sample_first": sample_first,
        "sample_last": sample_last,
        "sample_bars": run_period.get("bars"),
        "run_id": (
            ((run or {}).get("run_id") or auto_run or "")
            if dd_is_manual
            else (auto_run or (run or {}).get("run_id") or "")
        ),
    }

    return {
        "schema_version": 2,
        "generated_at": _iso_now(),
        "symbol": str(symbol),
        "name": str(name),
        "as_of": str(as_of),
        "price": {
            "date": price_info.get("date"),
            "close": price,
            "atr14": atr,
            "rows": price_info.get("rows"),
        },
        "indicators": ind,
        "account": {
            "capital": float(capital),
            "qty": qty_used,
            "max_qty": 0 if is_position_mode else int(max_qty),
            "planned_notional": None if is_position_mode else price * qty_used,
            "planned_pct": (
                None if is_position_mode
                else ((price * qty_used / float(capital)) if capital else None)
            ),
            "strategy_dd": max_dd,
            "auto_dd": auto_dd,
            "auto_run": auto_run,
            "invested_pct": float(exposure),
            "total_loss": float(tolerance),
            "stop_mult": float(stop_mult),
            "binding": (cap_detail or {}).get("binding") or decision.get("binding"),
        },
        "gate3": gate3,
        "dynamic_risk": dynamic_risk,
        "risk": decision,
        "backtest": run,
        "scan": scan,
        "scan_timeout": scan_timeout,
        "scan_error": scan_error,
        "robustness": robustness_payload or {},
        "market": market,
        "market_missing": market is None,
        "sector": sector,
        "etf": etf_info or {},
        "is_etf": bool(etf_active),
        "asset_type": "etf" if etf_active else str(sector.get("asset_type") or "stock"),
        "mode": str(diagnosis_mode or ("position" if position_info else "scan")),
        "diagnosis_mode": str(diagnosis_mode or ("position" if position_info else "scan")),
        "dd_note": str(dd_note or ""),
        "position": position_info,
        "intel": intel_info,
        "macro": macro_info,
        "derivatives": derivatives_info or {},
        "macro_extras": extras_info,
        "futures_pressure": pressure_info,
        "holographic": holo_info or {},
        "capital_flow": capital_info or {},
        "financial_deep": _eligible_deep_financial(financial_deep, clock),
        "warnings": warnings,
    }


def collect_context(
    symbol: str,
    *,
    as_of: str,
    capital: float,
    qty: int = 0,
    strategy_dd: Optional[float] = None,
    auto_dd: Optional[float] = None,
    auto_run: str = "",
    invested_pct: float = 1.0,
    total_loss: float = 0.10,
    stop_mult: float = 2.0,
    scan: Optional[Dict[str, Any]] = None,
    scan_timeout: bool = False,
    scan_error: str = "",
    robustness: Optional[Dict[str, Any]] = None,
    run: Optional[Dict[str, Any]] = None,
    snapshot: Optional[Dict[str, Any]] = None,
    position: Optional[Dict[str, Any]] = None,
    diagnosis_mode: str = "",
    dd_note: str = "",
    intel: Optional[Dict[str, Any]] = None,
    macro: Optional[Dict[str, Any]] = None,
    derivatives: Optional[Dict[str, Any]] = None,
    macro_extras: Optional[Dict[str, Any]] = None,
    futures_pressure: Optional[Dict[str, Any]] = None,
    holographic: Optional[Dict[str, Any]] = None,
    etf: Optional[Dict[str, Any]] = None,
    capital_flow: Optional[Dict[str, Any]] = None,
    financial_deep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect all local data needed by the prompt.

    This path reads local cache / manifests only.  Any missing source becomes a
    warning or a "缺失" cell; it never triggers a network fetch.
    """
    price_info = data.price_atr(symbol, as_of=str(as_of))
    price = float(price_info["price"])
    atr = _num(price_info.get("atr14"))

    clock = research_clock(as_of)
    historical = clock.historical
    run_manifest = (run if run is not None else
                    latest_run_manifest(symbol, clock=clock) if historical else latest_run_manifest(symbol))
    run_manifest = _eligible_research_artifact(run_manifest, symbol, clock)
    manifest_run = str((run_manifest or {}).get("run_id") or "")
    manifest_dd = _num(((run_manifest or {}).get("metrics") or {}).get("max_drawdown"))
    # V6.2: risk_auto may supply a fresh silent-backtest max_dd that is newer
    # than the last persisted run; it stays "automatic", not a manual override.
    auto_dd_value = auto_dd if auto_dd is not None else manifest_dd
    auto_run_id = str(auto_run or manifest_run)
    if historical:
        auto_dd_value = strategy_dd = _historical_drawdown(run_manifest)
        auto_run_id = manifest_run
    elif strategy_dd is None:
        strategy_dd = auto_dd_value if auto_dd_value is not None else 0.10

    if scan_matches_symbol(scan, symbol):
        scan_payload = scan
    elif scan_timeout or scan_error:
        # V6.8.1: a timed-out live sweep must not silently reuse a stale scan.
        scan_payload = None
    else:
        scan_payload = latest_scan(symbol, clock=clock) if historical else latest_scan(symbol)
    scan_payload = _eligible_research_artifact(scan_payload, symbol, clock, scan=True)
    robustness_payload = (
        robustness if not historical and isinstance(robustness, dict) and robustness
        else _safe_robustness(scan_payload)
    )
    snapshot_payload = (
        snapshot
        if snapshot is not None
        else market_snapshot_for(str(as_of))
    )
    indicators_payload = decision_indicators(symbol, as_of=str(as_of))
    macro_payload = macro if macro is not None else (None if historical else macro_fetcher.get_macro_summary())
    derivatives_payload = (
        derivatives if derivatives is not None else (None if historical else derivatives_context(symbol))
    )
    macro_extras_payload = (
        macro_extras if macro_extras is not None else (None if historical else macro_extras_context())
    )
    futures_pressure_payload = (
        futures_pressure if futures_pressure is not None
        else (None if historical else futures_pressure_context(as_of=str(as_of)))
    )
    etf_payload = etf if isinstance(etf, dict) and etf else None
    etf_flag = bool(
        (isinstance(etf_payload, dict) and etf_payload.get("is_etf"))
        or str((etf_payload or {}).get("asset_type") or "").lower() == "etf"
    )
    if etf_flag:
        # ETF has no shareholder/unlock/industry-divergence semantics; keep the
        # prompt free of stock-only placeholders.
        holographic_payload = {}
    elif isinstance(holographic, dict) and holographic:
        holographic_payload = holographic
    else:
        # Local-only bundle: long-term percentile + industry divergence.
        # No HTTP is attempted here; the UI may pass a pre-fetched network
        # bundle via the holographic argument.
        try:
            from workbench.core import holographic as holographic_mod

            holographic_payload = holographic_mod.local_context(str(symbol), str(as_of))
        except Exception as exc:  # noqa: BLE001 - prompt must remain usable
            holographic_payload = {
                "ok": False,
                "symbol": str(symbol),
                "as_of": str(as_of),
                "warning": "全息坐标读取失败（%s: %s）；第 7 节按暂缺呈现。"
                % (type(exc).__name__, exc),
            }

    atr_percentile = _num(indicators_payload.get("atr_percentile"))
    if atr_percentile is not None and not 0.0 <= atr_percentile <= 1.0:
        atr_percentile = None
    base_risk_pct = float(risk.DEFAULT_MAX_TRADE_LOSS_PCT)
    effective_risk_pct = base_risk_pct * 0.5 if (atr_percentile is not None and atr_percentile >= 0.90) else base_risk_pct
    max_qty, cap_detail = risk.max_buy_qty(
        float(capital),
        price,
        atr if atr and atr > 0 else None,
        stop_atr_mult=float(stop_mult),
        max_position_pct=risk.DEFAULT_MAX_POSITION_PCT,
        max_trade_loss_pct=effective_risk_pct,
    )
    qty_used = int(qty) if int(qty or 0) > 0 else int(max_qty)
    position_mode = bool(
        isinstance(position, dict)
        and str(diagnosis_mode or "position").lower() == "position"
    )
    account = {
        "equity": float(capital),
        "strategy_max_dd": strategy_dd,
        "invested_pct": float(invested_pct),
        "max_total_loss_pct": float(total_loss),
    }
    order = {
        "symbol": symbol,
        "side": "buy",
        "qty": int(qty_used),
        "price": price,
        "atr14": atr if atr and atr > 0 else None,
        "stop_atr_mult": float(stop_mult),
        "lot": 100,
        "atr_percentile": atr_percentile,
    }
    decision = risk.evaluate_risk(
        order,
        account,
        limits={
            "max_position_pct": risk.DEFAULT_MAX_POSITION_PCT,
            "max_trade_loss_pct": risk.DEFAULT_MAX_TRADE_LOSS_PCT,
            "max_total_loss_pct": float(total_loss),
            "stop_atr_mult": float(stop_mult),
            "lot": 100,
        },
        require_affordable=not position_mode,
    )

    return make_context(
        symbol,
        name=str(price_info.get("name") or data.symbol_name(symbol, "none")),
        as_of=str(as_of),
        capital=float(capital),
        price_info=price_info,
        decision=decision,
        max_qty=int(max_qty),
        cap_detail=cap_detail,
        qty=int(qty_used),
        strategy_dd=strategy_dd,
        auto_dd=auto_dd_value,
        auto_run=auto_run_id,
        invested_pct=float(invested_pct),
        total_loss=float(total_loss),
        stop_mult=float(stop_mult),
        run=run_manifest,
        scan=scan_payload,
        scan_timeout=bool(scan_timeout),
        scan_error=str(scan_error or ""),
        robustness=robustness_payload,
        snapshot=snapshot_payload,
        indicators=indicators_payload,
        position=position,
        diagnosis_mode=diagnosis_mode,
        dd_note=dd_note,
        intel=intel,
        macro=macro_payload,
        derivatives=derivatives_payload,
        macro_extras=macro_extras_payload,
        futures_pressure=futures_pressure_payload,
        holographic=holographic_payload,
        etf=etf_payload,
        capital_flow=capital_flow,
        financial_deep=financial_deep,
    )


# ---------------------------------------------------------------------------
# Markdown prompt
# ---------------------------------------------------------------------------
def _safe_robustness(scan: Any) -> Dict[str, Any]:
    """Compute/return the V6.8.1 robustness block without importing at module load."""
    if not isinstance(scan, dict) or not scan.get("rows"):
        return {}
    cached = scan.get("robustness")
    if isinstance(cached, dict) and cached:
        return cached
    try:
        from workbench.core import param_scan

        return param_scan.robustness_stats(scan)
    except Exception:  # noqa: BLE001 - prompt must degrade, never fail
        return {}


def _context_robustness(ctx: Dict[str, Any]) -> Dict[str, Any]:
    if research_clock(ctx.get("as_of")).historical:
        return _safe_robustness(ctx.get("scan"))
    robustness = ctx.get("robustness")
    if isinstance(robustness, dict) and robustness:
        return robustness
    return _safe_robustness(ctx.get("scan"))


def _scan_matrices(scan: Dict[str, Any]) -> Tuple[List[int], List[float], Dict[Tuple[int, float], Dict[str, Any]]]:
    periods = [int(x) for x in (scan.get("grid") or {}).get("periods") or []]
    multipliers = [float(x) for x in (scan.get("grid") or {}).get("multipliers") or []]
    if not periods or not multipliers:
        for row in scan.get("rows") or []:
            try:
                p = int(row.get("bb_window"))
                k = float(row.get("bb_k"))
            except (TypeError, ValueError):
                continue
            if p not in periods:
                periods.append(p)
            if k not in multipliers:
                multipliers.append(k)
    periods = sorted(set(periods))
    multipliers = sorted(set(multipliers))
    by_cell: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for row in scan.get("rows") or []:
        try:
            key = (int(row.get("bb_window")), round(float(row.get("bb_k")), 8))
        except (TypeError, ValueError):
            continue
        by_cell[key] = row
    return periods, multipliers, by_cell


def _matrix(
    periods: Sequence[int],
    multipliers: Sequence[float],
    by_cell: Dict[Tuple[int, float], Dict[str, Any]],
    field: str,
    *,
    percent: bool,
    signed: bool = False,
) -> List[str]:
    head = "| 布林窗口 / 标准差倍数 | " + " | ".join("%.2fσ" % k for k in multipliers) + " |"
    sep = "|---|" + "|".join("---:" for _ in multipliers) + "|"
    lines = [head, sep]
    for period in periods:
        cells: List[str] = []
        for mult in multipliers:
            row = by_cell.get((int(period), round(float(mult), 8)))
            value = (row or {}).get(field)
            out = _num(value)
            if out is None:
                cells.append("—")
            elif percent:
                cells.append(_signed_pct(out) if signed else _pct(out))
            else:
                cells.append(_fixed(out, 2))
        lines.append("| %d 日 | %s |" % (int(period), " | ".join(cells)))
    return lines


def _annual_sharpe_matrix(
    periods: Sequence[int],
    multipliers: Sequence[float],
    by_cell: Dict[Tuple[int, float], Dict[str, Any]],
) -> List[str]:
    head = "| 布林窗口 / 标准差倍数 | " + " | ".join("%.2fσ" % k for k in multipliers) + " |"
    sep = "|---|" + "|".join("---:" for _ in multipliers) + "|"
    lines = [head, sep]
    for period in periods:
        cells: List[str] = []
        for mult in multipliers:
            row = by_cell.get((int(period), round(float(mult), 8))) or {}
            annual = _num(row.get("annual_return"))
            sharpe = _num(row.get("sharpe"))
            if annual is None and sharpe is None:
                cells.append("—")
            else:
                cells.append("%s / %s" % (
                    _signed_pct(annual) if annual is not None else "—",
                    _fixed(sharpe, 2) if sharpe is not None else "—",
                ))
        lines.append("| %d 日 | %s |" % (int(period), " | ".join(cells)))
    return lines


def _wan(value: Any) -> str:
    out = _num(value)
    return "缺失" if out is None else ("%.2f 万元" % (out / 10000.0))


def _clip(value: Any, limit: int = 90) -> str:
    text = _cell(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _holographic_block(context: Dict[str, Any]) -> List[str]:
    """V6.7 section 7: long-term percentile, chips, events, industry divergence."""
    holo = context.get("holographic") or {}
    lines: List[str] = ["### 7. 全息坐标 / 筹码 / 事件 / 行业背离（V6.7）", ""]
    if not isinstance(holo, dict) or not holo:
        lines.append("**暂缺**：未读取全息坐标/筹码/事件/行业背离数据；不得用模型记忆补齐。")
        lines.append("")
        return lines

    def _reason(payload: Any, fallback: str) -> str:
        if isinstance(payload, dict):
            return _as_text(payload.get("reason")) or fallback
        return fallback

    lines.append("#### 7.1 长周期坐标")
    lines.append("")
    long_term = holo.get("long_term") or {}
    rows: List[Dict[str, Any]] = []
    if isinstance(long_term, dict):
        for key in ("year1", "year3"):
            item = long_term.get(key)
            if isinstance(item, dict) and item.get("available"):
                rows.append(item)
    if rows:
        lines.append("| 区间 | 起点 | 终点 | bar 数 | 区间最低 | 区间最高 | 当前价 | 历史分位 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for item in rows:
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    _cell(item.get("label")),
                    _cell(item.get("start")),
                    _cell(item.get("end")),
                    _fmt_int(item.get("bars")),
                    _fixed(item.get("low"), 3),
                    _fixed(item.get("high"), 3),
                    _fixed(item.get("price"), 3),
                    _fixed(item.get("percentile"), 2) + "%",
                )
            )
        lines.append("")
        lines.append(
            "> 口径：%s；复权方式 %s。分位是价格在区间内的位置，不是收益率，也不是估值分位。"
            % (
                _cell(long_term.get("definition") or "(当前价-区间最低)/(区间最高-区间最低)×100%"),
                _cell(long_term.get("adjust") or "qfq"),
            )
        )
    else:
        lines.append("**暂缺**：%s" % _cell(_reason(long_term, "长周期分位不可用")))
    if isinstance(long_term, dict) and _as_text(long_term.get("note")):
        lines.append("")
        lines.append("> %s" % _cell(long_term.get("note")))
    lines.append("")

    lines.append("#### 7.2 筹码结构")
    lines.append("")
    chips = holo.get("chips") or {}
    north = (chips.get("northbound") if isinstance(chips, dict) else None) or {}
    north_stale_days: Optional[int] = None
    if isinstance(north, dict):
        raw_stale = north.get("stale_days")
        try:
            north_stale_days = int(raw_stale) if raw_stale is not None else None
        except (TypeError, ValueError):
            north_stale_days = None
        latest_for_stale = _day_text(north.get("latest_date"))
        as_of_for_stale = _day_text(context.get("as_of"))
        if north_stale_days is None and latest_for_stale and as_of_for_stale:
            try:
                north_stale_days = (
                    date.fromisoformat(as_of_for_stale)
                    - date.fromisoformat(latest_for_stale)
                ).days
            except ValueError:
                north_stale_days = None
    north_latest = _day_text(north.get("latest_date")) if isinstance(north, dict) else ""
    if (
        isinstance(north, dict)
        and north_latest
        and north_stale_days is not None
        and north_stale_days > 30
    ):
        lines.append(
            "- ⚠️ 北向资金数据严重滞后（最新为%s），已失效废弃，不可参与判断。距决策日 %d 天。"
            % (_cell(north.get("latest_date")), north_stale_days)
        )
    elif isinstance(north, dict) and north.get("available"):
        lines.append(
            "- 北向资金：近 5 日 %s 股（%s），区间 %s → %s，最新披露 %s。"
            % (
                _signed_int(north.get("change_5d_shares")),
                _signed_num(north.get("change_5d_pct"), 2) + "%",
                _cell(north.get("window_start")),
                _cell(north.get("latest_date")),
                _cell(north.get("latest_date")),
            )
        )
    else:
        lines.append("- 北向资金：**暂缺**（%s）。" % _cell(_reason(north, "北向个股披露不可得")))
    lines.append(
        "- 口径：北向个股净买入自 2024-08-16 起停止披露（监管不可得），不参与计算。"
    )
    holder = (chips.get("shareholder") if isinstance(chips, dict) else None) or {}
    if isinstance(holder, dict) and holder.get("available"):
        lines.append(
            "- 股东户数：%s 户（%s，%s），上期 %s 户，环比 %s，变动 %s 户；公告日 %s。"
            % (
                _fmt_int_comma(holder.get("holder_num")),
                _cell(holder.get("latest_date")),
                _cell(holder.get("report")),
                _fmt_int_comma(holder.get("prev_holder_num")),
                _pct_points(holder.get("change_pct_points")),
                _signed_int(holder.get("change")),
                _cell(holder.get("notice_date")),
            )
        )
        holder_change = _num(holder.get("change_pct_points"))
        if holder_change is not None and abs(holder_change) <= 1.0:
            lines.append(
                "  > 筹码判定：基本持平，不构成筹码集中或分散的证据"
                "（股东户数环比 %s，位于 -1%% ~ 1%% 区间）；"
                "AI 输出时必须原样使用该判定，严禁夸大微小波动。"
                % _pct_points(holder_change)
            )
        else:
            lines.append(
                "  > 股东户数下降通常指向筹码集中，上升通常指向筹码分散；这是辅助证据，不能单独作为买卖依据。"
            )
    else:
        lines.append("- 股东户数：**暂缺**（%s）。" % _cell(_reason(holder, "股东户数接口不可得")))
    lines.append("")

    lines.append("#### 7.3 事件与背离")
    lines.append("")
    events = holo.get("events") or {}
    disclosure = (events.get("disclosure") if isinstance(events, dict) else None) or {}
    if isinstance(disclosure, dict) and disclosure.get("available"):
        published = "已披露" if disclosure.get("published") else "未披露"
        lines.append(
            "- 财报预约披露：报告期 %s（%s），预约 %s，实际 %s，%s；报告类型 %s。"
            % (
                _cell(disclosure.get("report_period")),
                _cell(disclosure.get("board_name")),
                _cell(disclosure.get("appoint_date") or "暂缺"),
                _cell(disclosure.get("actual_date") or "暂缺"),
                published,
                _cell(disclosure.get("report_type") or "暂缺"),
            )
        )
        lines.append(
            "- 下一次预约披露：%s。"
            % _cell(disclosure.get("next_appoint_date") or "暂缺（接口未返回或已全部披露）")
        )
    else:
        lines.append(
            "- 财报预约披露：**暂缺**（%s）。"
            % _cell(_reason(disclosure, "停牌/未上市/接口不可得"))
        )
    unlock = (events.get("unlock") if isinstance(events, dict) else None) or {}
    if isinstance(unlock, dict) and unlock.get("available"):
        lines.append("- 限售解禁：%s。" % _cell(unlock.get("summary") or "暂缺"))
    else:
        lines.append("- 限售解禁：**暂缺**（%s）。" % _cell(_reason(unlock, "解禁接口不可得")))
    industry = holo.get("industry") or {}
    if isinstance(industry, dict) and industry.get("available"):
        lines.append(
            "- 近 20 日行业背离：本股 %s，行业（%s，%s 只成分股中位数）%s，"
            "超额 %s；判定：**%s**。"
            % (
                _pct_points(industry.get("stock_return_pct")),
                _cell(industry.get("sector")),
                _fmt_int(industry.get("member_count")),
                _pct_points(industry.get("industry_return_pct")),
                _pct_points(industry.get("excess_pct")),
                _cell(industry.get("signal") or "暂缺"),
            )
        )
        if _as_text(industry.get("note")):
            lines.append("  > %s" % _cell(industry.get("note")))
    else:
        lines.append(
            "- 行业背离：**暂缺**（%s）。"
            % _cell(_reason(industry, "行业归属缺失或 DuckDB 成分股不足"))
        )
    if _as_text(holo.get("warning")):
        lines.append("")
        lines.append("> ⚠️ %s" % _cell(holo.get("warning")))
    lines.append("")
    if research_clock(context.get("as_of")).historical:
        lines.append("> 数据来源：长周期为截止前的本地未复权日线；外部证据只引用截止前已抓取的快照；历史行业成分缺失。")
    else:
        lines.append(
            "> 数据来源：长周期为本地 qfq 日线缓存；行业为 DuckDB daily_bars(none) + ticker_meta；"
            "北向/股东户数/预约披露/解禁为东方财富公开数据中心（iFinD 同名接口未开放外部 REST）。"
        )
    lines.append("")
    return lines


_FINANCIAL_SECTOR_WORDS = ("银行", "保险", "证券", "金融")


def _is_financial_sector(context: Dict[str, Any], financial: Dict[str, Any],
                         stock: Optional[Dict[str, Any]] = None) -> bool:
    """True for banks / insurers / brokers / financials (no gross margin)."""
    candidates: List[str] = []
    sector = (context or {}).get("sector")
    if isinstance(sector, dict):
        candidates.extend(
            _as_text(sector.get(key))
            for key in ("display_sector", "market_sector", "industry")
        )
    holo = (context or {}).get("holographic")
    if isinstance(holo, dict):
        candidates.append(_as_text(holo.get("sector")))
    for payload in (financial, stock or {}):
        if isinstance(payload, dict):
            candidates.extend(
                _as_text(payload.get(key))
                for key in ("industry", "sector", "industry_name")
            )
    blob = " ".join(text for text in candidates if text)
    return any(word in blob for word in _FINANCIAL_SECTOR_WORDS)


def _hsgt_intel_lines(context: Dict[str, Any]) -> List[str]:
    """Render the HK Connect sub-section independently of the intel bundle."""
    capital = context.get("capital_flow") or {}
    hsgt_payload = _eligible_connect(context.get("hsgt") or (
        capital.get("hsgt") if isinstance(capital, dict) else None
    ), research_clock(context.get("as_of")))
    lines: List[str] = []
    if not isinstance(hsgt_payload, dict) or not hsgt_payload:
        return lines
    lines.append("#### 6.2.1 沪深港通（成交额与代理资金）")
    lines.append("")
    if not hsgt_payload.get("available"):
        lines.append("**沪深港通数据暂缺**：%s。" % _clip(
            hsgt_payload.get("reason") or "本地快照缺失", 200
        ))
        lines.append("")
        return lines
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append("| 数据交易日 | %s |" % _cell(hsgt_payload.get("trade_date")))
    lines.append("| 北向今日成交额 | %s |" % (
        "%.2f 亿元" % float(hsgt_payload.get("north_deal_yi"))
        if hsgt_payload.get("north_deal_yi") is not None else "暂缺"
    ))
    lines.append("| 南向今日成交额 | %s |" % (
        "%.2f 亿元" % float(hsgt_payload.get("south_deal_yi"))
        if hsgt_payload.get("south_deal_yi") is not None else "暂缺"
    ))
    if hsgt_payload.get("north_net_available"):
        lines.append("| 北向今日净买入 | %s |" % (
            "%.2f 亿元" % float(hsgt_payload.get("north_net_buy_yi"))
            if hsgt_payload.get("north_net_buy_yi") is not None else "暂缺"
        ))
    else:
        lines.append("| 北向净买入 | 已停更（交易所 2024-08-16 起停止披露） |")
    lines.append("")
    top3 = hsgt_payload.get("top3") or []
    if top3:
        first_item = top3[0] if isinstance(top3[0], dict) else {}
        top3_source = str(
            hsgt_payload.get("top3_source") or first_item.get("source") or ""
        )
        if top3_source == "ths_fund_flow":
            top3_column = "全市场资金净流入"
            top3_proxy = "同花顺公开资金流向代理，不是北向个股数据"
        else:
            top3_column = "主力净流入"
            top3_proxy = "主力大单代理，不是北向个股数据"
        lines.append("| 排名 | 代码 | 名称 | %s（亿元） | 代理说明 |" % top3_column)
        lines.append("|---|---|---|---:|---|")
        for rank, item in enumerate(top3[:3], 1):
            if not isinstance(item, dict):
                continue
            lines.append("| %s | %s | %s | %s | %s |" % (
                rank,
                _cell(item.get("symbol")),
                _cell(item.get("name")),
                "%.2f" % float(item.get("net_inflow_yi"))
                if item.get("net_inflow_yi") is not None else "暂缺",
                top3_proxy,
            ))
        lines.append("")
    lines.append("- 南向分时趋势：%s；末值 %s %s。" % (
        _cell(hsgt_payload.get("south_minute_trend")),
        _cell(hsgt_payload.get("south_minute_last")),
        _cell(hsgt_payload.get("unit") or "万元"),
    ))
    lines.append("")
    lines.append(
        "> 北向日频净买入与个股明细已停更；成交额仍可用，Top3 为资金流向代理（非北向个股数据）。"
        "不得把该代理表当作北向个股净流入，也不得据此单独给出买卖结论。"
    )
    lines.append("")
    return lines


def _intel_block(context: Dict[str, Any]) -> List[str]:
    """Render the optional V5 six-dimensional intelligence section.

    The bundle is produced by market_intel.collect_ai_intel() *outside* this
    module.  This function is pure formatting and never imports a network
    client, which keeps the prompt builder offline-testable.
    """
    clock = research_clock(context.get("as_of"))
    intel = _eligible_intel(context.get("intel"), clock) or None
    if not isinstance(intel, dict) or not intel:
        fallback = _hsgt_intel_lines(context)
        if not fallback:
            return []
        return [
            "### 6. 六维市场情报（外部情报暂缺，仅沪深港通可用）",
            "",
            "> 外部情报接口未返回数据；本节仅呈现沪深港通成交额与资金流向代理，"
            "其余维度按暂缺处理，不做推断。",
            "",
        ] + fallback
    market = intel.get("market") or {}
    stock = intel.get("stock") or {}
    sentiment = market.get("sentiment") or {}
    indicators = context.get("indicators") or {}
    as_of_text = _day_text(context.get("as_of"))

    lines: List[str] = []
    lines.append("### 6. 六维市场情报（官方 API，非 PIT 回测数据）")
    lines.append("")
    lines.append(
        "> 该节由独立联网采集器生成，仅作决策上下文，不改变 PIT 缓存、回测撮合与风控口径。"
        "接口失败或字段缺失时按“数据缺失”呈现，不推断、不补值。"
    )
    lines.append("> 情报 as_of：%s；市场快照交易日：%s。" % (
        _cell(intel.get("as_of")),
        _cell(market.get("trade_date")),
    ))
    lines.append("")

    lines.append("#### 6.1 宏观情绪")
    lines.append("")
    if not sentiment.get("available"):
        lines.append("**数据缺失**：涨停统计接口无数据，情绪标签无法判定。")
        lines.append("")
    else:
        ladder = "；".join(
            "%s 板 %s 家" % (_cell(item.get("board")), _cell(item.get("count")))
            for item in sentiment.get("ladder") or []
            if isinstance(item, dict)
        ) or "缺失"
        lines.append("| 项目 | 数值 |")
        lines.append("|---|---|")
        lines.append("| 情绪标签 | **%s** |" % _cell(sentiment.get("label")))
        lines.append("| 情绪评分（0-100） | %s |" % _cell(sentiment.get("score")))
        lines.append("| 封板率 | %s |" % _pct(sentiment.get("seal_rate"), 2))
        lines.append("| 最高连板高度 | %s 板 |" % _cell(sentiment.get("max_board")))
        lines.append("| 涨停 / 炸板 / 触板 | %s / %s / %s 家 |" % (
            _cell(sentiment.get("limit_up_count")),
            _cell(sentiment.get("break_count")),
            _cell(sentiment.get("touch_count")),
        ))
        lines.append("| 连板梯队 | %s |" % _cell(ladder))
        lines.append("| 判定依据 | %s |" % _cell(sentiment.get("reason")))
        lines.append("")
        hot = market.get("hot") or []
        sky = market.get("skyrocket") or []
        if hot:
            lines.append("- 人气榜 Top：%s。" % "、".join(
                "%s(%s)" % (_cell(row.get("name")), _cell(row.get("rank")))
                for row in hot[:5] if isinstance(row, dict)
            ))
        if sky:
            lines.append("- 飙升榜 Top：%s。" % "、".join(
                "%s(%s)" % (_cell(row.get("name")), _cell(row.get("rank")))
                for row in sky[:5] if isinstance(row, dict)
            ))
        if hot or sky:
            lines.append("")

    lines.append("#### 6.2 资金博弈（龙虎榜 + 融资融券）")
    lines.append("")
    capital = _eligible_capital(context.get("capital_flow"), research_clock(context.get("as_of")))
    if capital and ("margin" in capital or "lhb" in capital):
        margin = capital.get("margin") or {}
        lhb = capital.get("lhb") or {}
        lines.append("**融资融券（近 20 个交易日）**")
        lines.append("")
        if margin.get("ok"):
            lines.append("| 项目 | 数值 |")
            lines.append("|---|---:|")
            lines.append("| 融资净买入（近 5 日） | %s |" % _amount_cn(margin.get("net_5d")))
            lines.append("| 融资净买入（近 20 日） | %s |" % _amount_cn(margin.get("net_20d")))
            lines.append("| 融资买入额（近 5 日） | %s |" % _amount_cn(margin.get("buy_5d")))
            lines.append("| 融资偿还额（近 5 日） | %s |" % _amount_cn(margin.get("repay_5d")))
            lines.append("| 净买入为正的交易日 | %s / %s |" % (
                _cell(margin.get("positive_days")), _cell(margin.get("sample_days")),
            ))
            lines.append("| 数据来源 | %s |" % _cell(margin.get("source")))
            if margin.get("tushare_reason"):
                lines.append("| Tushare 状态 | %s |" % _clip(margin.get("tushare_reason"), 100))
        else:
            lines.append("**融资融券数据缺失**：%s。" % _clip(margin.get("status") or margin.get("reason") or "暂缺", 180))
        lines.append("")
        lines.append("**龙虎榜（近 %s 个交易日回溯）**" % _cell(lhb.get("window_days") or 20))
        lines.append("")
        if lhb.get("ok") and lhb.get("on_board"):
            lines.append("| 项目 | 数值 |")
            lines.append("|---|---:|")
            lines.append("| 最近上榜日 | %s |" % _cell(lhb.get("last_date")))
            lines.append("| 机构净买额 | %s |" % _amount_cn(lhb.get("org_net")))
            lines.append("| 游资净买额 | %s |" % _amount_cn(lhb.get("hot_net")))
            lines.append("| 龙虎榜总净买额 | %s |" % _amount_cn(lhb.get("net")))
            lines.append("| 买入总额 / 卖出总额 | %s / %s |" % (
                _amount_cn(lhb.get("buy_amount")), _amount_cn(lhb.get("sell_amount")),
            ))
            lines.append("| 席位明细 | %s |" % _clip(lhb.get("reason"), 160))
            lines.append("| 龙虎榜来源 | %s |" % _cell(lhb.get("source") or "暂缺"))
            lines.append("")
            seats = lhb.get("seats") or {}
            for key, label in (("buy", "买入前 5 席位"), ("sell", "卖出前 5 席位")):
                rows = seats.get(key) or [] if isinstance(seats, dict) else []
                if not rows:
                    continue
                lines.append("**%s**" % label)
                lines.append("")
                lines.append("| 席位 | 买入金额 | 卖出金额 |")
                lines.append("|---|---:|---:|")
                for row in rows[:5]:
                    if not isinstance(row, dict):
                        continue
                    lines.append("| %s | %s | %s |" % (
                        _clip(row.get("seat"), 60),
                        _amount_cn(row.get("buy")),
                        _amount_cn(row.get("sell")),
                    ))
                lines.append("")
        elif lhb.get("ok"):
            lines.append("**NOT_ON_BOARD：近 %s 个交易日未上龙虎榜（已扫描 %s 个交易日）。未上榜本身不是利空，也不等于没有资金关注。**" % (
                _cell(lhb.get("window_days") or 20), _cell(len(lhb.get("checked_days") or [])),
            ))
            lines.append("")
            lines.append("> 龙虎榜来源：%s。" % _cell(lhb.get("source") or "暂缺"))
        else:
            lines.append("**龙虎榜数据缺失**：%s。" % _clip(lhb.get("status") or lhb.get("reason") or "暂缺", 180))
            lines.append("")
        # Combined capital attitude: LHB first, margin as the fallback.
        margin_net = margin.get("net_20d") if margin.get("ok") else None
        lhb_net = lhb.get("net") if (lhb.get("ok") and lhb.get("on_board")) else None
        if margin_net is not None and lhb_net is not None:
            same = (margin_net >= 0) == (lhb_net >= 0)
            lines.append("**联合判断**：融资近 20 日净买入 %s，龙虎榜最近一次净买 %s，两者%s；"
                         "同向时资金态度更一致，背离时需警惕一日游或杠杆与游资方向不一致。" % (
                             _amount_cn(margin_net), _amount_cn(lhb_net), "同向" if same else "背离",
                         ))
        elif margin_net is not None:
            direction = "净买入" if margin_net >= 0 else "净卖出"
            lines.append("**联合判断**：近 20 个交易日龙虎榜无记录，以融资净买入趋势作为资金态度替代指标："
                         "融资近 20 日%s %s；这不等于没有资金关注，也不能替代龙虎榜席位证据。" % (
                             direction, _amount_cn(abs(margin_net)),
                         ))
        elif lhb_net is not None:
            lines.append("**联合判断**：融资数据暂缺，仅以龙虎榜最近一次净买 %s 判断资金态度。" % _amount_cn(lhb_net))
        else:
            lines.append("**联合判断**：融资与龙虎榜均暂缺，本节不作资金态度推断。")
        lines.append("")
        lines.append("> 融资与龙虎榜均为公开数据，仅描述资金行为，不构成买卖建议，也不进入交易判定。")
        lines.append("")
    else:
        dragon = stock.get("dragon") or {}
        board_row = ((market.get("dragon") or {}).get("rows") or {}).get(str(stock.get("code") or "")) or {}
        if dragon.get("on_board") or board_row:
            lines.append("| 项目 | 数值 |")
            lines.append("|---|---:|")
            lines.append("| 近 3 个交易日是否上榜 | 是 |")
            lines.append("| 最近上榜日 | %s |" % _cell(dragon.get("last_date") or market.get("trade_date")))
            lines.append("| 机构净买额 | %s |" % _wan(dragon.get("org_net_value")))
            lines.append("| 游资净买额 | %s |" % _wan(dragon.get("hot_money_net_value")))
            lines.append("| 龙虎榜总净买额 | %s |" % _wan(dragon.get("net_value")))
            if board_row:
                lines.append("| 当日净买率 | %s |" % _pct_points(board_row.get("net_rate")))
                lines.append("| 当日涨跌幅 | %s |" % _pct(board_row.get("change"), 2))
                if board_row.get("limit_reason"):
                    lines.append("| 上榜原因 | %s |" % _cell(board_row.get("limit_reason")))
            board_meta = market.get("dragon") or {}
            lines.append("| 当日龙虎榜覆盖 | %s 只（board_type=%s） |" % (
                _cell(board_meta.get("stock_count")),
                _cell(board_meta.get("board")),
            ))
            lines.append("")
        else:
            dragon_status = str(stock.get("dragon_status") or "NOT_ON_BOARD")
            if dragon_status == "NOT_ON_BOARD":
                lines.append("**NOT_ON_BOARD：近 3 个交易日未上龙虎榜（未上榜本身不是利空，也不等于没有资金关注）。**")
            elif dragon_status == "API_NO_PERMISSION":
                lines.append("**API_NO_PERMISSION：龙虎榜接口无权限或 Key 无该数据权限，无法判断是否上榜，不得据此推断为未上榜。**")
            else:
                lines.append("**API_FAILED：龙虎榜接口调用失败，无法判断是否上榜，不得据此推断为未上榜。**")
            lines.append("")

    lines.extend(_hsgt_intel_lines(context))

    lines.append("#### 6.3 板块效应（官方概念指数）")
    lines.append("")
    concepts = stock.get("concepts") or []
    if concepts:
        lines.append("| 概念 | 指数代码 | 今日涨停家数 | 强势股家数 |")
        lines.append("|---|---|---:|---:|")
        for item in concepts[:10]:
            if not isinstance(item, dict):
                continue
            lines.append("| %s | %s | %s | %s |" % (
                _cell(item.get("name")),
                _cell(item.get("thscode")),
                _cell(item.get("limit_up_count")),
                _cell(item.get("strong_count")),
            ))
        lines.append("")
        lines.append("> 概念强度来自雷达全市场强势股映射；0 表示该概念当日无涨停/强势股命中。")
        lines.append("")
    else:
        sector = context.get("sector") or {}
        display = (
            sector.get("display_sector") or sector.get("market_sector")
            or sector.get("industry") or "综合行业"
        )
        if sector.get("is_etf"):
            lines.append(
                "**所属板块：%s（ETF 规则分类；无概念涨停数据）**" % _cell(display)
            )
            lines.append("")
            lines.append("> ETF 不参与个股概念涨停统计；不得为 ETF 编造概念成分或涨停家数。")
        else:
            sector_status = str(stock.get("sector_status") or "SECTOR_EMPTY")
            if sector_status == "HISTORY_UNAVAILABLE":
                lines.append("**历史概念归属暂缺**：现时概念成分不能回填历史。")
            elif sector_status == "API_FAILED":
                lines.append(
                    "**所属板块：%s（API_FAILED：概念接口调用失败，无法判断概念归属）**" % _cell(display)
                )
                lines.append("")
                lines.append("> 接口失败不等于没有概念；不得据此断言该股不属于任何板块，也不得臆造概念成分。")
            else:
                lines.append(
                    "**所属板块：%s（SECTOR_EMPTY：接口成功但未匹配到概念指数；无概念涨停数据）**" % _cell(display)
                )
                lines.append("")
                lines.append("> 接口成功但为空，才可视为未匹配；不得臆造概念成分或涨停家数。")
        lines.append("")

    lines.append("#### 6.4 估值与财务")
    lines.append("")
    valuation = stock.get("valuation") or {}
    financial = stock.get("financial") or {}
    absolute = stock.get("financial_absolute") or {}
    pe_history = stock.get("pe_history") or {}
    pe_now = _num(valuation.get("pe_ttm"))
    pe_text = _fixed(valuation.get("pe_ttm"), 2)
    if pe_now is not None and pe_now < 0:
        lines.append(
            "**当前 PE 为负（%s），公司亏损，估值失效：不得用 PE 分位判断贵贱，也不得据此推断“低估”。**"
            % pe_text
        )
        lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    ratio_period = str(financial.get("report") or "")
    absolute_period = str(absolute.get("income_period_end") or
                          (absolute.get("income_date") if not clock.historical else "") or "")
    deep_latest_period = str(((context.get("financial_deep") or {}).get("latest") or {}).get("period_end") or "")
    lines.append("| 财务摘要报告期（比率类字段） | %s |" % _cell(ratio_period or "缺失"))
    lines.append("| 官方快照报告期（绝对值字段） | %s |" % _cell(absolute_period or "缺失"))
    lines.append("| PE(TTM) | %s |" % pe_text)
    lines.append("| PE(MRQ) | %s |" % _fixed(valuation.get("pe_mrq"), 2))
    lines.append("| PB(MRQ) | %s |" % _fixed(valuation.get("pb_mrq"), 2))
    lines.append("| PS(TTM) | %s |" % _fixed(valuation.get("ps_ttm"), 2))
    lines.append("| ROE | %s |" % _pct_points(financial.get("roe")))
    if _is_financial_sector(context, financial, stock):
        lines.append("| 毛利率 | 行业属性不适用（金融业无毛利率） |")
    else:
        lines.append("| 毛利率 | %s |" % _pct_points(financial.get("gross_margin")))
    lines.append("| 营收同比 | %s |" % _pct_points(financial.get("revenue_yoy")))
    lines.append("| 归母净利同比 | %s |" % _pct_points(financial.get("net_profit_yoy")))
    if pe_history:
        status = str(pe_history.get("status") or "")
        if pe_history.get("ok"):
            lines.append("| PE(TTM) 十年分位 | %s |" % _pct(pe_history.get("percentile"), 2))
            lines.append("| PE 分位样本 | %s 个交易日（%s 至 %s） |" % (
                _cell(pe_history.get("sample_days")),
                _cell(pe_history.get("sample_start")),
                _cell(pe_history.get("sample_end")),
            ))
            lines.append("| PE 区间（最小 / 中位 / 最大） | %s / %s / %s |" % (
                _fixed(pe_history.get("min_pe"), 2),
                _fixed(pe_history.get("median_pe"), 2),
                _fixed(pe_history.get("max_pe"), 2),
            ))
            lines.append("| 分位口径 | %s |" % _cell(pe_history.get("assumption") or "本地重建，假设总股本不变"))
        elif status == "PE_NEGATIVE":
            lines.append("| PE 十年分位 | 不适用（PE_NEGATIVE：当前 PE 为负，估值失效） |")
        elif status:
            lines.append("| PE 十年分位 | 数据缺失（%s：%s） |" % (
                _cell(status), _clip(pe_history.get("reason"), 120),
            ))
    if absolute:
        net_profit = _num(absolute.get("parent_holder_net_profit"))
        cash_flow = _num(absolute.get("act_cash_flow_net"))
        lines.append("| 归母净利润（年初至今） | %s |" % (
            "缺失" if net_profit is None else ("%.2f 亿元" % (net_profit / 1e8))
        ))
        lines.append("| 经营现金流净额（年初至今） | %s |" % (
            "缺失" if cash_flow is None else ("%.2f 亿元" % (cash_flow / 1e8))
        ))
        lines.append("| 资产负债率 | %s |" % _pct(absolute.get("debt_ratio"), 2))
        deducted = absolute.get("deducted_net_profit_status") or "NOT_PROVIDED"
        lines.append("| 扣非净利润 | 数据缺失（%s：官方接口未提供绝对值，不得用归母净利润冒充） |" % _cell(deducted))
    conflict = _period_conflict_line([
        ("财务摘要", ratio_period),
        ("官方快照", absolute_period),
        ("深度财务(§8)", deep_latest_period),
    ])
    if conflict:
        lines.append("")
        lines.append(conflict)
    lines.append("")
    lines.append(
        "> 财务指标为百分比数值；比率类字段（ROE/毛利率/同比增速）与财务摘要同报告期，绝对值字段来自官方快照，"
        "两者报告期不一致时不得混算（见上方告警）。估值字段缺失即显示“缺失”，不做行业均值替代。"
        "PE 十年分位由本地 DuckDB 日线 + 官方季度利润表重建，假设总股本不变；PE<0 时分位不适用。"
    )
    lines.append("")

    audit = external_text.audit_external_numbers(
        stock.get("news") or [], absolute, as_of=as_of_text,
    )
    lines.append("##### 6.4.1 外部数字审计（新闻 vs 官方快照，仅提示）")
    lines.append("")
    if audit.get("available"):
        lines.append("| 指标 | 官方快照 | 外部新闻 | 差异 | 差异率 | 判定 | 来源标题 |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for row in audit.get("rows") or []:
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                _cell(row.get("field_label")),
                _cell(row.get("official_text")),
                _cell(row.get("external_text")),
                _cell(row.get("diff_text")),
                _cell(_pct(row.get("diff_pct"), 2)),
                "⚠️ 冲突" if row.get("conflict") else "一致",
                _clip(row.get("title"), 70),
            ))
        lines.append("")
        if audit.get("conflict_count"):
            lines.append(
                "**外部数字冲突 %d 项（差异 > 5%%）**；以 6.4 官方快照为准，外部数字仅作交叉核对，不进入交易判定。"
                % int(audit.get("conflict_count") or 0)
            )
        else:
            lines.append("**未发现 >5% 的外部数字冲突**；外部数字仍只作提示，不进入交易判定。")
        lines.append("")
        lines.append("> %s" % _clip(audit.get("note"), 220))
    else:
        lines.append("> %s" % _clip(audit.get("note") or "外部数字审计跳过。", 240))
    lines.append("")

    lines.append("#### 6.5 个股消息（异动与新闻）")
    lines.append("")
    anomaly = stock.get("anomaly") or {}
    anomaly_status = _as_text(stock.get("anomaly_status"))
    historical_anomaly = clock.historical
    if historical_anomaly:
        lines.append(
            "- 官方异动：历史不可回溯（决策日早于今天，当前异动快照不能回填到历史时点）。"
        )
        lines.append("")
    elif anomaly.get("tag_name") or anomaly.get("analysis_content"):
        lines.append("- 官方异动标签：%s" % _clip(anomaly.get("tag_name"), 60))
        lines.append("- 官方异动原因：%s" % _clip(anomaly.get("analysis_content"), 240))
        keywords = anomaly.get("keyword_list") or []
        if keywords:
            lines.append("- 关键词：%s" % _clip("、".join(str(x) for x in keywords[:8]), 120))
        lines.append("")
    elif anomaly_status == "API_FAILED":
        lines.append("- 官方异动：接口请求失败（这不等于“无异常”；请按数据缺失处理）。")
        lines.append("")
    else:
        lines.append("- 官方异动：当前无异动记录（接口已返回，今日无异常标签）。")
        lines.append("")
    news = stock.get("news") or []
    if news:
        lines.append("| # | 新闻标题 | 来源 | 时间 |")
        lines.append("|---:|---|---|---|")
        for idx, item in enumerate(news[:5], 1):
            if not isinstance(item, dict):
                continue
            lines.append("| %d | %s | %s | %s |" % (
                idx,
                _clip(item.get("title"), 70),
                _clip(item.get("source"), 20),
                _clip(item.get("publish_time"), 24),
            ))
        lines.append("")
        news_source = _as_text(stock.get("news_source") or (news[0].get("data_source") if isinstance(news[0], dict) else "")) or "AkShare"
        lines.append("**新闻数据源：** %s（免费源，时效可能受限）。" % _cell(news_source))
        lines.append("")
        lines.append(
            "> 新闻标题中的经营数字是媒体口径/标题原文，未经官方财务接口校验；"
            "不得与 6.4 财务表混用，二者冲突时以 6.4 为准并标注差异。"
        )
        lines.append("")
    else:
        lines.append("**新闻数据缺失**：个股新闻接口无返回，不得编造标题。")
        lines.append("")

    events = stock.get("event_calendar") or []
    lines.append("##### 6.5.1 近期事件日历（近 30 天，as_of 截断）")
    lines.append("")
    if events:
        lines.append("| 日期 | 命中关键词 | 标题 | 来源 |")
        lines.append("|---|---|---|---|")
        for item in events[:10]:
            if not isinstance(item, dict):
                continue
            lines.append("| %s | %s | %s | %s |" % (
                _cell(item.get("date")),
                _cell("、".join(str(x) for x in (item.get("keywords") or []))),
                _clip(item.get("title"), 70),
                _clip(item.get("source"), 20),
            ))
        lines.append("")
        lines.append(
            "> 仅按标题关键词命中，不等同于事件已发生或影响方向；"
            "标题中的日期/比例不得外推，必须结合公告原文判断。"
        )
        lines.append("")
    else:
        lines.append("**近 30 天新闻中未命中“解禁 / 减持 / 定增 / 问询函”关键词**（未命中不等于不存在，需另行核查公告）。")
        lines.append("")

    long_term = external_text.extract_long_term_clues(news, as_of=as_of_text, limit=6)
    lines.append("##### 6.5.2 长期逻辑拼图（仅供观察）")
    lines.append("")
    if long_term.get("available"):
        lines.append("| 日期 | 线索 | 关键词 | 来源 |")
        lines.append("|---|---|---|---|")
        for item in long_term.get("items") or []:
            lines.append("| %s | %s | %s | %s |" % (
                _cell(item.get("date") or "暂缺"),
                _clip(item.get("clue") or item.get("title"), 90),
                _cell("、".join(str(x) for x in (item.get("keywords") or []))),
                _cell(item.get("source") or "新闻"),
            ))
        lines.append("")
        lines.append("> 长期逻辑线索来自公开新闻标题，仅供观察，不替代技术面信号，也不构成收益承诺或目标价。")
    else:
        lines.append("**新闻标题中未提取到第二曲线、业绩承诺、产能、订单等长期线索**（未命中不等于不存在）。")
    lines.append("")

    lines.append("#### 6.6 技术形态（复用决策日指标）")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append("| 收盘价 | %s |" % _fixed(indicators.get("close"), 4))
    lines.append("| RSI(14) | %s |" % _fixed(indicators.get("rsi14"), 2))
    lines.append("| 布林下轨 | %s |" % _fixed(indicators.get("lower"), 4))
    lines.append("| 偏离度 | %s |" % _pct_points(indicators.get("deviation_pct")))
    lines.append("| ATR(14) | %s |" % _fixed(indicators.get("atr14"), 4))
    lines.append("| 策略信号 | **%s** |" % _cell(indicators.get("signal") or "【无法判定】"))
    lines.append("")

    errors = intel.get("errors") or []
    lines.append("#### 6.7 情报缺口")
    lines.append("")
    if errors:
        for item in errors[:10]:
            if not isinstance(item, dict):
                lines.append("- %s" % _clip(item, 120))
                continue
            lines.append("- %s：%s" % (
                _cell(item.get("section") or "unknown"),
                _clip(item.get("error"), 160),
            ))
        lines.append("")
        lines.append("> 以上接口失败已逐项隔离；对应维度按缺失处理，禁止用其他日期或其他标的数据替代。")
    else:
        lines.append("无接口失败记录；仍以各表实际数值为准，缺失字段显示“缺失”。")
    lines.append("")
    return lines


def _position_block(position: Dict[str, Any]) -> List[str]:
    """Render the held-position panel injected before the risk gates."""
    pos = position or {}
    lines: List[str] = []
    lines.append("### 当前持仓（由本地持仓台账注入）")
    lines.append("")
    lines.append(
        "> 该标的已处于持仓状态。以下成本、浮动盈亏与距止损空间均按 as_of 截断的 "
        "none 收盘价重算，不使用 as_of 之后的数据。"
    )
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---|")
    status = "🔴 **BREACHED**（现价已跌破止损，持仓风控阻断）" if pos.get("breached") else "✅ **NORMAL**（现价未跌破止损）"
    lines.append("| 持仓状态 | %s |" % status)
    lines.append("| 买入日 | %s |" % _cell(pos.get("buy_date")))
    holding_days = pos.get("holding_days")
    lines.append("| 持仓天数（自然日） | %s |" % (_cell(holding_days) if holding_days is not None else "缺失"))
    lines.append("| 持仓成本价 | %s |" % _fixed(pos.get("buy_price"), 4))
    lines.append("| 持股数 | %s 股 |" % _cell(pos.get("shares")))
    lines.append("| 持仓成本额 | %s 元 |" % _money(pos.get("cost")))
    lines.append("| 现价 / 数据日 | %s / %s |" % (
        _fixed(pos.get("current_price"), 4), _cell(pos.get("price_date"))
    ))
    lines.append("| 当前市值 | %s 元 |" % _money(pos.get("market_value")))
    lines.append("| 账户总资产 | %s 元 |" % _money(pos.get("total_assets")))
    lines.append("| 总资产仓位占比 | %s |" % _pct(pos.get("weight"), 4))
    pnl = _num(pos.get("pnl"))
    pnl_text = "缺失" if pnl is None else ("%+.2f 元（%s）" % (pnl, _signed_pct(pos.get("pnl_pct"))))
    lines.append("| 浮动盈亏 | %s |" % pnl_text)
    lines.append("| 当前止损价 | %s |" % _fixed(pos.get("stop_price"), 4))
    mult = _num(pos.get("atr_stop_mult"))
    lines.append("| ATR(14)×%s 动态止损价 | %s |" % (
        ("%.2f" % mult) if mult is not None else "2.00",
        _fixed(pos.get("atr_stop_price"), 4),
    ))
    atr_distance = _num(pos.get("distance_to_atr_stop_pct"))
    lines.append("| 距动态止损价（ATR×2）空间 | %s |" % (
        _pct_points(atr_distance) if atr_distance is not None else "缺失"
    ))
    stop_note = _cell(pos.get("stop_source") or "缺失")
    if pos.get("stop_updated"):
        stop_note += "；更新于 %s" % _cell(pos.get("stop_updated"))
    lines.append("| 止损来源 / 更新时间 | %s |" % stop_note)
    distance = _num(pos.get("distance_to_stop_pct"))
    lines.append("| 距止损空间 | %s |" % (_pct_points(distance) if distance is not None else "缺失"))
    advice = pos.get("stop_advice") or {}
    if isinstance(advice, dict) and advice:
        rules = advice.get("rules") or {}
        trailing = rules.get("trailing") or {}
        time_rule = rules.get("time") or {}
        lines.append("| 移动止损建议 | %s |" % _cell(advice.get("suggested_action") or advice.get("action") or "缺失"))
        if trailing:
            lines.append("| 移动止损价 / 峰值 | %s / %s |" % (
                _fixed(trailing.get("stop_price"), 4),
                _fixed(trailing.get("peak_price"), 4),
            ))
            lines.append("| 峰值回撤 / 距移动止损 | %s / %s |" % (
                _pct_points(_num(trailing.get("drawdown_pct"))) if trailing.get("drawdown_pct") is not None else "缺失",
                _pct_points(_num(trailing.get("distance_pct"))) if trailing.get("distance_pct") is not None else "缺失",
            ))
        if time_rule:
            lines.append("| 时间止损（自然日） | %s / %s |" % (
                _cell(time_rule.get("holding_days")),
                _cell(time_rule.get("max_holding_days")),
            ))
        if advice.get("reason"):
            lines.append("| 止损建议原因 | %s |" % _cell(advice.get("reason")))
    sector_pct = _num(pos.get("sector_pct"))
    lines.append("| 所属板块当日涨跌幅 | %s %s |" % (
        _cell(pos.get("sector_name") or "缺失"),
        _pct_points(sector_pct) if sector_pct is not None else "缺失",
    ))
    temp = _num(pos.get("market_temperature"))
    lines.append("| 大盘温度 | %s / 100（%s） |" % (
        _fixed(temp, 1) if temp is not None else "缺失",
        _cell(pos.get("market_label") or "缺失"),
    ))
    if pos.get("note"):
        lines.append("| 持仓备注 | %s |" % _cell(pos.get("note")))
    lines.append("")
    lines.append(
        "> 注意：V6.6.3 起持仓体检的三闸按“当前持仓市值 / 账户总资产”口径计算；"
        "退出判断请结合持仓成本、当前止损价与距止损空间，不给出加仓股数。"
    )
    lines.append("")
    return lines


def derivatives_context(
    symbol: str,
    *,
    macro_snapshot: Optional[Dict[str, Any]] = None,
    sensitivity_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read the latest local macro snapshot's V6.1 derivative fields.

    Pure local read: never calls the official futures API or AkShare, never
    writes a cache.  Missing data stays missing and is rendered explicitly.
    """
    snapshot = macro_snapshot
    if snapshot is None:
        try:
            snapshot = macro_scraper.load_snapshot()
        except Exception:  # noqa: BLE001 - prompt assembly must never fail here
            snapshot = None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    futures = snapshot.get("futures_basis") or {}
    commodity = snapshot.get("commodity_aluminum") or {}
    futures = futures if isinstance(futures, dict) else {}
    commodity = commodity if isinstance(commodity, dict) else {}
    matrix = snapshot.get("commodity_matrix") or {}
    matrix = matrix if isinstance(matrix, dict) else {}
    try:
        mapping = macro_scraper.commodity_for_symbol(
            str(symbol), path=sensitivity_path
        )
    except Exception:  # noqa: BLE001
        mapping = None
    try:
        commodity_context = macro_scraper.commodity_context_for_symbol(
            str(symbol), snapshot=snapshot, sensitivity_path=sensitivity_path
        )
    except Exception:  # noqa: BLE001
        commodity_context = {
            "symbol": str(symbol),
            "industry": "",
            "relationships": [],
            "has_mapping": False,
            "available": False,
            "reason": "暂无明确的大宗商品直接映射",
        }
    return {
        "available": bool(
            futures.get("available")
            or commodity.get("available")
            or matrix.get("available")
        ),
        "snapshot_fetched_at": snapshot.get("fetched_at"),
        "futures_basis": futures,
        "commodity_aluminum": commodity,
        "commodity_matrix": matrix,
        "commodity_mapping": mapping,
        "commodity_context": commodity_context,
    }


def macro_extras_context(
    *,
    macro_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read V6.2 domestic/global macro from the local snapshot.

    Pure local read; no network.  Missing fields stay empty and are rendered as
    “数据暂缺” by the prompt instead of being fabricated.
    """
    snapshot = macro_snapshot
    if snapshot is None:
        try:
            snapshot = macro_scraper.load_snapshot()
        except Exception:  # noqa: BLE001 - prompt assembly must never fail here
            snapshot = None
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    domestic = snapshot.get("domestic_macro") or {}
    global_macro = snapshot.get("global_macro") or {}
    return {
        "snapshot_fetched_at": snapshot.get("fetched_at"),
        "domestic_macro": domestic if isinstance(domestic, dict) else {},
        "global_macro": global_macro if isinstance(global_macro, dict) else {},
    }


def _monitor_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [x for x in items if isinstance(x, dict)]
    return []


def futures_pressure_context(
    *,
    macro_snapshot: Optional[Dict[str, Any]] = None,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Read the independent futures-monitor result (single source of truth).

    V6.8.2: the old futures_basis block inside auto_macro_snapshot.json is no
    longer a fallback.  If today's monitor is missing or stale, the caller must
    render “期指数据暂缺” instead of silently reusing yesterday's numbers.
    Never calls an API.
    """
    del macro_snapshot  # kept for signature compatibility; intentionally unused
    payload: Optional[Dict[str, Any]] = None
    load_error = ""
    try:
        from . import futures_monitor  # local import: optional module

        payload = futures_monitor.read_monitor()
    except Exception as exc:  # noqa: BLE001 - keep the prompt path independent
        payload = None
        load_error = str(exc)
    payload = payload if isinstance(payload, dict) else {}
    items = _monitor_items(payload)
    snapshot_day = _day_text(payload.get("as_of"))
    requested_day = _day_text(as_of)
    reason = _as_text(payload.get("reason"))
    if not payload:
        reason = "独立期货监控尚未生成快照（futures_monitor.json 不存在）"
        if load_error:
            reason = "独立期货监控读取失败：%s" % load_error
    elif not items:
        reason = reason or "独立期货监控无有效数据"
    stale = bool(
        items and requested_day and snapshot_day and requested_day != snapshot_day
    )
    if stale:
        reason = (
            "期货监控快照交易日为 %s，与决策日 as_of %s 不一致；"
            "按任务要求不展示旧数据" % (snapshot_day, requested_day)
        )
    available = bool(payload.get("ok") and items) and not stale
    return {
        "available": available,
        "source": payload.get("source") or "futures_monitor",
        "as_of": payload.get("as_of"),
        "generated_at": payload.get("generated_at"),
        "items": items,
        "sentiment": payload.get("sentiment") if isinstance(payload.get("sentiment"), dict) else {},
        "errors": payload.get("errors") or [],
        "reason": reason,
    }


def _futures_missing_reason(futures: Dict[str, Any]) -> str:
    reason = _as_text(futures.get("reason")) if isinstance(futures, dict) else ""
    return reason or "本地尚无期货基差快照"


def _aluminium_cost_effect(commodity: Dict[str, Any], mapping: Dict[str, Any]) -> str:
    """Plain-language cost transmission based only on measured fields."""
    trend = _as_text(commodity.get("trend"))
    inventory_trend = _as_text(commodity.get("inventory_trend"))
    change_5d = _num(commodity.get("change_5d"))
    direction = ""
    if change_5d is not None:
        if change_5d > 0.002:
            direction = "上行"
        elif change_5d < -0.002:
            direction = "下行"
        else:
            direction = "震荡"
    if not direction:
        direction = trend or "方向未知"
    target = _as_text((mapping or {}).get("name")) or "该标的"
    if direction == "上行" and inventory_trend == "去库":
        return "沪铝上行且去库，成本端抬升，对%s毛利构成压制。" % target
    if direction == "上行" and inventory_trend == "累库":
        return "沪铝上行但累库，成本压力存在，持续性待观察。"
    if direction == "下行" and inventory_trend == "去库":
        return "沪铝下行且去库，成本端压力缓解，对%s毛利偏友好。" % target
    if direction == "下行" and inventory_trend == "累库":
        return "沪铝下行但累库，成本支撑偏弱，传导方向不明确。"
    return "沪铝%s、库存%s，成本端影响偏中性。" % (direction, inventory_trend or "未知")


def _commodity_direction_text(item: Dict[str, Any]) -> str:
    # Keep the sentence consistent with the table's MA20 trend column first;
    # fall back to the 5-day move only when the trend field is unavailable.
    trend = _as_text(item.get("trend"))
    mapped = {"上行": "上涨", "下行": "下跌", "震荡": "震荡"}.get(trend)
    if mapped:
        return mapped
    change_5d = _num(item.get("change_5d"))
    if change_5d is not None:
        if change_5d > 0.002:
            return "上涨"
        if change_5d < -0.002:
            return "下跌"
        return "震荡"
    return "未知"


def _commodity_effect_text(role: str, direction: str) -> str:
    if direction == "上涨":
        return "成本压制" if role == "cost" else "营收利好"
    if direction == "下跌":
        return "成本缓解" if role == "cost" else "营收承压"
    return "影响偏中性"


def _commodity_transmission_lines(
    commodity_context: Dict[str, Any], *, as_of_day: str = ""
) -> List[str]:
    """Render V6.3 dynamic industry -> commodity transmission without hardcoding."""
    ctx = commodity_context if isinstance(commodity_context, dict) else {}
    lines: List[str] = []
    industry = _as_text(ctx.get("industry")) or "未登记行业"
    relationships = [x for x in (ctx.get("relationships") or []) if isinstance(x, dict)]
    if not ctx.get("has_mapping") or not relationships:
        note = _as_text(ctx.get("industry_note"))
        if note:
            lines.append("**无强相关商品**：%s" % _cell(note))
            lines.append("")
        else:
            lines.append("**暂无明确的大宗商品直接映射，宏观大宗影响偏中性。**")
            lines.append("")
        if industry:
            lines.append(
                "> 行业归属：%s；config/commodity_sensitivity.yaml 未登记该行业的成本/营收商品映射，"
                "不得臆造其原材料或成本项。" % _cell(industry)
            )
            lines.append("")
        return lines
    lines.append("**行业归属：** %s → 动态商品映射（config/commodity_sensitivity.yaml）" % _cell(industry))
    lines.append("")
    lines.append("| 关系 | 商品 | 最新价 | 近 5 日 | 趋势 | 库存方向 | 数据日 |")
    lines.append("|---|---|---:|---:|---|---|---|")
    for rel in relationships:
        item = rel.get("item") if isinstance(rel.get("item"), dict) else {}
        lines.append("| %s | %s %s | %s | %s | %s | %s | %s |" % (
            _cell(rel.get("role_label")),
            _cell(rel.get("commodity_name")),
            _cell(rel.get("commodity")),
            _fixed(item.get("close"), 2) if item.get("close") is not None else "暂缺",
            _pct(item.get("change_5d")) if item.get("available") else "暂缺",
            _cell(item.get("trend") or "暂缺") if item.get("available") else "暂缺",
            _cell(item.get("inventory_trend") or "暂缺") if item.get("available") else "暂缺",
            _cell(item.get("as_of") or "暂缺") if item.get("available") else "暂缺",
        ))
    lines.append("")
    for rel in relationships:
        item = rel.get("item") if isinstance(rel.get("item"), dict) else {}
        name = _as_text(rel.get("commodity_name")) or _as_text(rel.get("commodity"))
        if not item.get("available"):
            lines.append(
                "**商品数据暂缺**：关联商品 %s 无本地行情，不得编造价格、库存或传导方向。"
                % _cell(name)
            )
            lines.append("")
            continue
        direction = _commodity_direction_text(item)
        effect = _commodity_effect_text(_as_text(rel.get("role")), direction)
        price = _fixed(item.get("close"), 2)
        lines.append(
            "该股属于%s，核心关联商品%s近期价格%s，趋势%s，对该股构成%s。" % (
                _cell(industry),
                _cell(name),
                price,
                direction,
                effect,
            )
        )
        lines.append("")
    first_item = next((x for x in (ctx.get("items") or []) if isinstance(x, dict)), {})
    mapped_day = _day_text(first_item.get("as_of")) if first_item else ""
    if as_of_day and mapped_day and mapped_day != as_of_day:
        lines.append(
            "> 注意：商品快照交易日（%s）与决策日 as_of（%s）不一致；只能作为当前背景参考，"
            "不得当作决策时点已知信息。" % (_cell(mapped_day), _cell(as_of_day))
        )
        lines.append("")
    return lines


def _futures_monitor_table(items: List[Dict[str, Any]]) -> List[str]:
    """Render IF/IH/IM in one schema; both futures sections share this table.

    V6.8.2: the independent futures monitor is the single source of truth, so
    the basis / net-position numbers rendered here must be identical in
    【期货市场信号】 and 【期货压制指标】.
    """
    lines: List[str] = [
        basis_view.NOTE,
        "",
        "| 品种 | 主力合约 | 状态 | %s | %s | 5 日边际 | 前 20 席位净持仓 | 净持仓变化 |"
        % (basis_view.HEADER_POINTS, basis_view.HEADER_RATE),
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for item in items:
        if not isinstance(item, dict):
            continue
        variety = _as_text(item.get("variety") or item.get("variety_code") or item.get("symbol"))
        contract = _as_text(item.get("contract") or item.get("contract_code"))
        status = basis_view.state(
            _as_text(item.get("status") or item.get("basis_state"))
        )
        basis = _num(item.get("basis_points"))
        if basis is None:
            basis = _num(item.get("close_basis"))
        basis = basis_view.points(basis)
        close_rate = _num(item.get("close_basis_rate"))
        if close_rate is not None:
            rate_text = _pct_points(basis_view.rate_pct(close_rate, percent=True))
        else:
            rate_text = _pct(basis_view.rate(_num(item.get("basis_rate"))))
        edge = _as_text(
            item.get("edge_text") or item.get("edge")
            or item.get("edge_direction") or item.get("marginal")
        )
        net = _num(item.get("net_position"))
        net_chg = _num(item.get("net_position_change"))
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            _cell(variety or "缺失"),
            _cell(contract or "缺失"),
            _cell(status or "缺失"),
            "指标暂缺" if basis is None else _signed_num(basis, 2),
            rate_text,
            _cell(edge or "指标暂缺"),
            "指标暂缺" if net is None else _fmt_int(net),
            "指标暂缺" if net_chg is None else _signed_int(net_chg),
        ))
    lines.append("")
    return lines


def _derivatives_block(context: Dict[str, Any]) -> List[str]:
    """Render V6.1 futures basis and aluminium cost-transmission sections."""
    ctx = context or {}
    payload = ctx.get("derivatives") or {}
    payload = payload if isinstance(payload, dict) else {}
    futures = payload.get("futures_basis") or {}
    futures = futures if isinstance(futures, dict) else {}
    commodity = payload.get("commodity_aluminum") or {}
    commodity = commodity if isinstance(commodity, dict) else {}
    mapping = payload.get("commodity_mapping") or None
    mapping = mapping if isinstance(mapping, dict) else None
    commodity_context = payload.get("commodity_context")
    commodity_context = commodity_context if isinstance(commodity_context, dict) else None
    matrix = payload.get("commodity_matrix") or {}
    matrix = matrix if isinstance(matrix, dict) else {}
    as_of_day = _day_text(ctx.get("as_of"))

    lines: List[str] = ["## 【期货市场信号】", ""]
    raw_pressure = ctx.get("futures_pressure")
    pressure = raw_pressure if isinstance(raw_pressure, dict) else {}
    # make_context always carries the key, so "present" must mean a non-empty
    # payload; an empty dict keeps the legacy derivatives rendering for tests.
    pressure_present = bool(pressure)
    monitor_items = _monitor_items(pressure) if pressure_present else []

    if pressure_present:
        # V6.8.2: IF/IH/IM must come from the newest independent monitor only.
        # The old alert snapshots are never shown here, even as a fallback.
        if not pressure.get("available") or not monitor_items:
            lines.append(
                "**期货数据暂缺**：%s。不得编造股指期货基差、升贴水或席位持仓。"
                % _cell(_futures_missing_reason(pressure))
            )
            lines.append("")
        else:
            lines.append("数据源：%s；快照交易日：%s。" % (
                _cell(pressure.get("source") or "官方期货接口"),
                _cell(_day_text(pressure.get("as_of")) or "缺失"),
            ))
            lines.append("")
            lines.extend(_futures_monitor_table(monitor_items))
            fetched_day = _day_text(pressure.get("as_of"))
            if as_of_day and fetched_day and fetched_day != as_of_day:
                lines.append(
                    "> 注意：期货快照交易日（%s）与决策日 as_of（%s）不一致；"
                    "只能作为当前背景参考，不得当作决策时点已知信息。"
                    % (_cell(fetched_day), _cell(as_of_day))
                )
                lines.append("")
            sentiment = pressure.get("sentiment") if isinstance(pressure.get("sentiment"), dict) else {}
            label = _as_text(sentiment.get("label") or sentiment.get("tag"))
            detail = _as_text(sentiment.get("detail") or sentiment.get("reason"))
            if label:
                lines.append("**期货情绪：** %s" % _cell(label))
                if detail:
                    lines.append("**解读：** %s" % _cell(detail))
                lines.append("")
    elif not futures.get("available"):
        lines.append(
            "**期货数据暂缺**：%s。不得编造股指期货基差、升贴水或席位持仓。"
            % _cell(_futures_missing_reason(futures))
        )
        lines.append("")
    else:
        lines.append(basis_view.NOTE)
        lines.append("")
        lines.append(
            "| 品种 | 主力合约 | 状态 | %s | %s | 近 5 日边际 |"
            % (basis_view.HEADER_POINTS, basis_view.HEADER_RATE)
        )
        lines.append("|---|---|---|---:|---:|---|")
        for item in futures.get("items") or []:
            if not isinstance(item, dict):
                continue
            sessions = item.get("sessions")
            edge = _as_text(item.get("edge")) or "-"
            change = _num(item.get("abs_change_pct_points"))
            edge_text = edge
            if change is not None:
                edge_text += " %.2fpct" % change
            if sessions:
                edge_text += "（%s 个交易日）" % sessions
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                _cell(item.get("variety")),
                _cell(item.get("contract")),
                _cell(basis_view.state(item.get("basis_state"))),
                _signed_num(basis_view.points(item.get("basis_points")), 2),
                _pct_points(
                    basis_view.rate_pct(item.get("basis_rate_pct"), percent=True)
                ),
                _cell(edge_text),
            ))
        lines.append("")
        if futures.get("summary"):
            lines.append("**基差摘要：** %s" % _cell(futures.get("summary")))
            lines.append("")
        lines.append("| 品种 | 前 20 席位空单 | 较前值 | 净持仓 | 净持仓变化 | 解读 |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for inst in futures.get("institutions") or []:
            if not isinstance(inst, dict):
                continue
            net_text = _signed_int(inst.get("net_position"))
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                _cell(inst.get("variety")),
                _fmt_int_comma(inst.get("short_position")),
                _signed_int(inst.get("short_change")),
                net_text,
                _signed_int(inst.get("net_change")),
                _cell(inst.get("net_bias") or inst.get("short_bias")),
            ))
        lines.append("")

    lines.append("## 【成本端传导】")
    lines.append("")
    if commodity_context:
        lines.extend(_commodity_transmission_lines(commodity_context, as_of_day=as_of_day))
        cost_source = _as_text(
            matrix.get("source_label") or commodity.get("source") or "暂缺"
        )
        lines.append("**成本端数据源：** %s。" % _cell(cost_source))
        lines.append("")
        lines.append(
            "> 期货基差与商品成本数据来自独立的宏观抓取快照，不改变 PIT 缓存、"
            "T+1 撮合、一字板过滤与底层风控口径；缺失时按“数据缺失”处理，不得编造。"
        )
        lines.append("")
        return lines
    if mapping:
        lines.append("**产业链映射：** %s → %s（%s）。%s" % (
            _cell(mapping.get("symbol")),
            _cell(mapping.get("commodity_name") or mapping.get("commodity")),
            _cell(mapping.get("unit") or "—"),
            _cell(mapping.get("note") or ""),
        ))
        lines.append("")
    else:
        lines.append(
            "**产业链映射：未配置**。config/commodity_sensitivity.yaml 中未登记 %s 的商品敏感度，"
            "不得臆造其原材料或成本项。" % _cell(ctx.get("symbol"))
        )
        lines.append("")
    if not commodity.get("available"):
        reason = _as_text(commodity.get("reason")) or "本地尚无沪铝快照"
        lines.append(
            "**沪铝数据暂缺**：%s。不得编造沪铝价格、库存或成本方向。" % _cell(reason)
        )
        lines.append("")
    else:
        lines.append("| 项目 | 数值 |")
        lines.append("|---|---|")
        lines.append("| 数据日 | %s |" % _cell(commodity.get("as_of") or "缺失"))
        lines.append("| 沪铝 AL0 收盘 | %s 元/吨 |" % _fixed(commodity.get("close"), 2))
        lines.append("| 近 5 日涨跌 | %s |" % _pct(commodity.get("change_5d")))
        lines.append("| ATR(14) | %s |" % _fixed(commodity.get("atr14"), 2))
        lines.append("| 价格趋势 | %s |" % _cell(commodity.get("trend") or "缺失"))
        lines.append("| 库存 | %s 吨 |" % _fmt_int(commodity.get("inventory")))
        lines.append("| 库存变化 | %s %s 吨 |" % (
            _cell(commodity.get("inventory_trend") or "缺失"),
            _fmt_int(abs(_num(commodity.get("inventory_change")) or 0)),
        ))
        lines.append("")
        if mapping:
            lines.append("**成本判断：** %s" % _cell(
                _aluminium_cost_effect(commodity, mapping)
            ))
            lines.append("")
        if commodity.get("summary"):
            lines.append("**商品摘要：** %s" % _cell(commodity.get("summary")))
            lines.append("")
        fetched_day = _day_text(commodity.get("as_of"))
        if as_of_day and fetched_day and fetched_day != as_of_day:
            lines.append(
                "> 注意：沪铝快照交易日（%s）与决策日 as_of（%s）不一致；"
                "只能作为当前背景参考，不得当作决策时点已知信息。"
                % (_cell(fetched_day), _cell(as_of_day))
            )
            lines.append("")
    cost_source = _as_text(
        matrix.get("source_label") or commodity.get("source") or "暂缺"
    )
    lines.append("**成本端数据源：** %s。" % _cell(cost_source))
    lines.append("")
    lines.append(
        "> 期货基差与商品成本数据来自独立的宏观抓取快照，不改变 PIT 缓存、"
        "T+1 撮合、一字板过滤与底层风控口径；缺失时按“数据缺失”处理，不得编造。"
    )
    lines.append("")
    return lines


def _macro_metric_items(block: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(block, dict):
        return []
    items = block.get("items") or block.get("metrics") or []
    if isinstance(items, dict):
        out: List[Dict[str, Any]] = []
        for key, value in items.items():
            if isinstance(value, dict):
                row = dict(value)
                row.setdefault("key", key)
                out.append(row)
        return out
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def _macro_period_ym(value: Any) -> Optional[Tuple[int, int]]:
    """Parse a macro period into (year, month); None when not parseable."""
    text = _as_text(value)
    if not text:
        return None
    match = re.search(r"(\d{4})\D{0,4}(\d{1,2})", text)
    if not match:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not (1 <= month <= 12):
        return None
    return year, month


def _macro_period_label(value: Any) -> str:
    text = _as_text(value)
    ym = _macro_period_ym(text)
    if ym is None:
        return text or "期次缺失"
    if re.match(r"^\d{4}[-/]\d{2}", text):
        return text[:7]
    return "%04d-%02d" % ym


def _macro_item_stale(item: Dict[str, Any], as_of_day: str) -> bool:
    """Whether a global macro item is old enough to be tagged as expired."""
    if not isinstance(item, dict):
        return False
    period = item.get("period") or item.get("period_label") or item.get("date")
    day = _day_text(period)
    as_of = _day_text(as_of_day)
    if day and as_of:
        try:
            return (date.fromisoformat(as_of) - date.fromisoformat(day)).days > 120
        except ValueError:
            return False
    ym = _macro_period_ym(period)
    as_of_ym = _macro_period_ym(as_of_day)
    if ym and as_of_ym:
        return (as_of_ym[0] - ym[0]) * 12 + (as_of_ym[1] - ym[1]) >= 3
    return False


def _metric_text(item: Dict[str, Any]) -> str:
    value = item.get("value")
    if value is None:
        value = item.get("latest")
    unit = _as_text(item.get("unit"))
    if value is None:
        text = "指标暂缺"
    elif unit in ("%", "pct", "百分点"):
        text = "%s%%" % _fixed(value, 2)
    else:
        text = "%s%s" % (_fixed(value, 2), (" " + unit) if unit else "")
    period = _as_text(item.get("period") or item.get("period_label") or item.get("date"))
    previous = item.get("previous")
    previous_period = _as_text(item.get("previous_period"))
    if previous is not None:
        prev_text = "%s" % _fixed(previous, 2)
        if previous_period:
            prev_text += "（%s）" % previous_period
        text += "；上期 %s" % prev_text
    if period:
        text += "；数据期 %s" % period
    status = _as_text(item.get("status"))
    if status:
        text += "；%s" % status
    return text


def _macro_cycle_block(context: Dict[str, Any]) -> List[str]:
    extras = context.get("macro_extras") or {}
    domestic = extras.get("domestic_macro") or {}
    global_macro = extras.get("global_macro") or {}
    lines: List[str] = ["## 【宏观周期】", ""]
    if not any(
        isinstance(block, dict) and block.get("available")
        for block in (domestic, global_macro)
    ):
        lines.append("**国内外宏观数据暂缺**：本地自动宏观快照尚未抓到对应字段。")
        lines.append("")
        lines.append(
            "> 缺失时请直接写“数据暂缺”，不得编造 CPI/PPI/M2/社融/LPR、"
            "美国核心 CPI/非农/联邦基金利率；也不得据此判定宏观周期。"
        )
        lines.append("")
        return lines

    snapshot_fetched_at = _as_text(
        extras.get("snapshot_fetched_at")
        or domestic.get("fetched_at")
        or global_macro.get("fetched_at")
    )
    if snapshot_fetched_at:
        lines.append("**宏观快照抓取时间：** %s" % _cell(snapshot_fetched_at))
        lines.append("")
    lines.append("### 国内宏观")
    lines.append("")
    domestic_source = _as_text(
        domestic.get("source_label") or domestic.get("source") or "AkShare"
    ) or "AkShare"
    lines.append("**国内宏观数据源：** %s（免费源，时效可能受限）" % _cell(domestic_source))
    lines.append("")
    dom_items = _macro_metric_items(domestic)
    if isinstance(domestic, dict) and domestic.get("available") and dom_items:
        def _by_key(key: str, label_word: str = "") -> Optional[Dict[str, Any]]:
            return next(
                (
                    x for x in dom_items
                    if _as_text(x.get("key")) == key
                    or (label_word and label_word in _as_text(x.get("label") or x.get("name")))
                ),
                None,
            )

        lpr1 = _by_key("lpr_1y", "1年期LPR")
        lpr5 = _by_key("lpr_5y", "5年期LPR")
        sf = _by_key("shrzgm", "社融")
        m2 = _by_key("m2_yoy", "M2")

        def _value_text(item: Optional[Dict[str, Any]], unit: str = "") -> str:
            if not item or item.get("value") is None:
                return "数据暂缺"
            text = "%.2f" % float(item.get("value"))
            return text + unit

        def _period_text(item: Optional[Dict[str, Any]]) -> str:
            return _as_text((item or {}).get("period")) or "期次缺失"

        lines.append(
            "**LPR 与社融：** 1年期LPR: %s，5年期LPR: %s，社融单月增量: %s（期次 %s；"
            "单月值，不与累计值比较）。"
            % (
                _value_text(lpr1, "%"),
                _value_text(lpr5, "%"),
                _value_text(sf, "亿元"),
                _period_text(sf),
            )
        )
        lines.append("")

        as_of_day = _day_text(context.get("as_of"))
        as_of_ym = _macro_period_ym(as_of_day)
        m2_ym = _macro_period_ym((m2 or {}).get("period"))
        sf_ym = _macro_period_ym((sf or {}).get("period"))
        lpr_ym_list = [
            _macro_period_ym((item or {}).get("period"))
            for item in (lpr1, lpr5)
        ]

        def _near_as_of(value: Optional[Tuple[int, int]]) -> bool:
            if not value or not as_of_ym:
                return False
            return abs((as_of_ym[0] - value[0]) * 12 + (as_of_ym[1] - value[1])) <= 1

        lpr_valid = bool(
            lpr1 and lpr1.get("value") is not None
            and lpr5 and lpr5.get("value") is not None
            and all(_near_as_of(value) for value in lpr_ym_list)
        )
        aligned = bool(
            m2_ym and sf_ym
            and abs((m2_ym[0] - sf_ym[0]) * 12 + (m2_ym[1] - sf_ym[1])) <= 1
        )

        def _direction(item: Optional[Dict[str, Any]]) -> str:
            latest = _num((item or {}).get("value"))
            previous = _num((item or {}).get("previous"))
            if latest is None or previous is None:
                return "未知"
            if latest > previous + 1e-9:
                return "上行"
            if latest < previous - 1e-9:
                return "下行"
            return "持平"

        if not (as_of_ym and aligned and lpr_valid):
            lines.append(
                "**信用状态：** 信用状态判定暂停（宏观数据期次不齐）。"
                "M2 期次 %s；社融期次 %s；LPR 期次 %s/%s；决策日 as_of %s。"
                % (
                    _macro_period_label((m2 or {}).get("period")) if m2 else "数据暂缺",
                    _macro_period_label((sf or {}).get("period")) if sf else "数据暂缺",
                    _macro_period_label((lpr1 or {}).get("period")) if lpr1 else "数据暂缺",
                    _macro_period_label((lpr5 or {}).get("period")) if lpr5 else "数据暂缺",
                    as_of_day or "缺失",
                )
            )
        elif _direction(m2) == "未知" or _direction(sf) == "未知":
            lines.append(
                "**信用状态：** 数据暂缺（M2 或社融缺少上期对比值，不推断宽紧）。"
            )
        else:
            lpr_dirs = {_direction(item) for item in (lpr1, lpr5)}
            if "下行" in lpr_dirs:
                lpr_dir = "下调"
            elif "上行" in lpr_dirs:
                lpr_dir = "上调"
            elif "持平" in lpr_dirs:
                lpr_dir = "持平"
            else:
                lpr_dir = "未知"
            m2_dir = _direction(m2)
            sf_dir = _direction(sf)
            m2_up = m2_dir == "上行"
            sf_up = sf_dir == "上行"
            if lpr_dir == "下调" and (m2_up or sf_up):
                conclusion = "偏宽信用（LPR 下调，且 M2 或社融单月增量边际改善）"
            elif lpr_dir == "下调":
                conclusion = "偏宽信用（LPR 下调；数量型指标未同步改善，宽松传导仍待验证）"
            elif lpr_dir == "上调":
                conclusion = "偏紧信用（LPR 上调，融资成本抬升）"
            elif m2_up and sf_up:
                conclusion = "中性偏宽信用（LPR 持平，M2 与社融单月增量均上行）"
            elif (not m2_up) and (not sf_up):
                conclusion = "中性偏紧信用（LPR 持平，M2 与社融单月增量均未改善）"
            else:
                conclusion = "中性信用（LPR 持平，M2 与社融单月增量信号分化）"
            lines.append(
                "**信用状态：** %s。判定依据：LPR %s；M2 %s（期次 %s）；"
                "社融单月增量 %s（期次 %s，单月值，不与累计值比较）。"
                % (
                    conclusion,
                    lpr_dir,
                    m2_dir,
                    _macro_period_label((m2 or {}).get("period")),
                    sf_dir,
                    _macro_period_label((sf or {}).get("period")),
                )
            )
        lines.append("")
        lines.append("| 指标 | 最新值 |")
        lines.append("|---|---|")
        for item in dom_items:
            label = _as_text(item.get("label") or item.get("name") or item.get("key"))
            lines.append("| %s | %s |" % (_cell(label), _cell(_metric_text(item))))
        latest_period = max(
            (_as_text(item.get("period")) for item in dom_items if _as_text(item.get("period"))),
            default="",
        )
        as_of_day = _day_text(context.get("as_of"))
        if latest_period and as_of_day and latest_period[:7] < as_of_day[:7]:
            lines.append("")
            lines.append(
                "> ⚠️ 宏观数据滞后，仅作背景参考，不得直接覆盖今日技术面信号。"
                "（国内宏观最新数据期 %s，决策日 as_of %s）" % (latest_period, as_of_day)
            )
        sf_period = _as_text((sf or {}).get("period"))
        if sf_period and as_of_day and sf_period[:7] < as_of_day[:7]:
            lines.append("")
            lines.append(
                "> ⚠️ 社融增量最新期次为 %s，明显滞后于决策日 %s；"
                "只能作方向参考，不得当作当月信贷数据。" % (sf_period, as_of_day)
            )
        lines.append("")
    else:
        lines.append("**国内宏观数据暂缺**（未抓到 CPI/PPI/M2/社融/LPR，或接口失败）。")
        lines.append("")

    lines.append("### 全球宏观")
    lines.append("")
    glob_items = _macro_metric_items(global_macro)
    if isinstance(global_macro, dict) and global_macro.get("available") and glob_items:
        fed = next(
            (x for x in glob_items if "联邦基金" in _as_text(x.get("label") or x.get("name"))),
            None,
        )
        if fed and fed.get("value") is not None:
            latest = _num(fed.get("value"))
            previous = _num(fed.get("previous"))
            if latest is not None and previous is not None:
                delta = latest - previous
                if delta > 1e-9:
                    edge_text = "较上期上行 %.2f 个百分点，政策利率边际收紧" % delta
                elif delta < -1e-9:
                    edge_text = "较上期下行 %.2f 个百分点，政策利率边际转松" % abs(delta)
                else:
                    edge_text = "较上期持平"
                lines.append("**美联储政策利率边际：** %s（最新 %.2f%%）。" % (edge_text, latest))
                lines.append("")
        lines.append("| 指标 | 最新值 |")
        lines.append("|---|---|")
        for item in glob_items:
            label = _as_text(item.get("label") or item.get("name") or item.get("key"))
            lines.append("| %s | %s |" % (_cell(label), _cell(_metric_text(item))))
        lines.append("")
        as_of_day = _day_text(context.get("as_of"))
        for item in glob_items:
            label = _as_text(item.get("label") or item.get("name") or item.get("key")) or "宏观指标"
            period_text = _macro_period_label(
                item.get("period") or item.get("period_label") or item.get("date")
            )
            if _macro_item_stale(item, as_of_day):
                suffix = "，当前接口未返回最新值" if item.get("ok") is False else ""
                lines.append(
                    "⚠️ %s（数据期 %s，已过期%s），仅供参考。"
                    % (label, period_text, suffix)
                )
            elif item.get("ok") is False:
                lines.append(
                    "⚠️ %s：数据暂缺（接口超时或上游停更，仅供参考）。" % label
                )
        if any(item.get("ok") is False or _macro_item_stale(item, as_of_day) for item in glob_items):
            lines.append("")
    else:
        lines.append("**全球宏观数据暂缺**（未抓到美国核心 CPI/非农/联邦基金利率）。")
        lines.append("")

    lines.append(
        "> 本节数据来自本地自动宏观快照，仅作决策上下文，不参与 PIT 缓存、"
        "回测撮合或风控判定；上游暂不可用时一律显示“数据暂缺”，不阻断主流程。"
    )
    lines.append("")
    return lines


def _futures_pressure_block(context: Dict[str, Any]) -> List[str]:
    pressure = context.get("futures_pressure") or {}
    lines: List[str] = ["## 【期货压制指标】", ""]
    items = _monitor_items(pressure)
    if not pressure.get("available") or not items:
        reason = _as_text(pressure.get("reason")) if isinstance(pressure, dict) else ""
        lines.append("**期货数据暂缺**：%s" % _cell(reason or "独立期货监控尚未生成快照。"))
        lines.append("")
        lines.append(
            "> 不得编造 IF/IH/IM 基差、贴水或机构净空持仓变化；"
            "缺少期货数据时只能按“数据暂缺”处理，不得据此给出方向性结论。"
        )
        lines.append("")
        return lines

    lines.append("数据源：%s；快照交易日：%s。" % (
        _cell(pressure.get("source") or "官方期货接口"),
        _cell(_day_text(pressure.get("as_of")) or "缺失"),
    ))
    lines.append("")
    # V6.8.2: one shared table; no derivatives.futures_basis top-up.
    lines.extend(_futures_monitor_table(items))
    sentiment = pressure.get("sentiment") if isinstance(pressure.get("sentiment"), dict) else {}
    label = _as_text(sentiment.get("label") or sentiment.get("tag"))
    detail = _as_text(sentiment.get("detail") or sentiment.get("reason"))
    if label:
        lines.append("**情绪标签：** %s" % _cell(label))
        if detail:
            lines.append("**解读：** %s" % _cell(detail))
        lines.append("")
    for item in items:
        variety = _as_text(item.get("variety") or item.get("variety_code")).upper()
        if variety not in ("IF", "IH", "IM"):
            continue
        rate = _num(item.get("close_basis_rate") or item.get("basis_rate"))
        edge = _as_text(item.get("edge") or item.get("edge_direction"))
        net_chg = _num(item.get("net_position_change"))
        if rate is not None and rate > 0 and "走阔" in edge and net_chg is not None and net_chg < 0:
            shown = basis_view.rate_pct(rate)
            lines.append(
                "**压制判断：** %s 期货贴水（基差 %.2f%%）且边际走阔，前 20 席位净空增加 %s 手，"
                "机构对冲压力上升，对应板块（尤其中小盘）风险加剧。"
                % (variety, shown, _fmt_int(abs(net_chg)))
            )
        elif rate is not None and rate > 0 and "收敛" in edge:
            lines.append(
                "**压制判断：** %s 仍为期货贴水（基差 %.2f%%）但边际收敛，空头压制在缓解。"
                % (variety, basis_view.rate_pct(rate))
            )
    lines.append("")
    lines.append(
        "> 本节只读独立期货监控快照；期货信号不改变 PIT 缓存、T+1 撮合、"
        "一字板过滤和底层风控口径，也不生成任何订单。"
    )
    lines.append("")
    return lines


_FUTURES_EVENT_WORDS = ("期指", "基差", "股指期货")


def _looks_like_futures_contract(text: str) -> bool:
    """True when text carries an IF/IH/IM contract code such as IF2612."""
    upper = str(text or "").upper()
    for token in ("IF", "IH", "IM"):
        start = 0
        while True:
            index = upper.find(token, start)
            if index < 0:
                break
            tail = upper[index + 2:index + 6]
            if len(tail) == 4 and tail.isdigit():
                return True
            start = index + 1
    return False


def _is_futures_event(item: Dict[str, Any]) -> bool:
    """Old alert-pipeline derivative events must not leak into the macro table."""
    text = " ".join(
        _as_text(item.get(key))
        for key in ("title", "detail", "rule_id", "source")
    )
    if any(word in text for word in _FUTURES_EVENT_WORDS):
        return True
    return _looks_like_futures_contract(text)


def _macro_external_rows(macro: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    external = macro.get("external_markets") if isinstance(macro, dict) else {}
    external = external if isinstance(external, dict) else {}
    rows: List[Tuple[str, Dict[str, Any]]] = []
    for key in ("a50", "nq100", "spx", "vix", "oil", "gold", "cnh"):
        item = external.get(key)
        if isinstance(item, dict):
            rows.append((key, item))
    return rows


def _macro_external_brief(
    rows: Sequence[Tuple[str, Dict[str, Any]]], limit: int = 3
) -> str:
    parts: List[str] = []
    for key, item in rows:
        if item.get("chg_pct") is None:
            continue
        parts.append("%s %s" % (
            _as_text(item.get("label")) or key,
            _signed_pct(item.get("chg_pct"), 2),
        ))
        if len(parts) >= limit:
            break
    return "、".join(parts)


def _macro_event_counts(events: Sequence[Dict[str, Any]], severity: str) -> str:
    counts: List[Tuple[str, int]] = []
    for item in events:
        if _as_text(item.get("severity")) != severity:
            continue
        title = _as_text(item.get("title")) or "未命名事件"
        found = False
        for index, (existing, count) in enumerate(counts):
            if existing == title:
                counts[index] = (existing, count + 1)
                found = True
                break
        if not found:
            counts.append((title, 1))
    return "、".join("%s %d 项" % (title, count) for title, count in counts)


def _macro_summary_from_rows(
    events: Sequence[Dict[str, Any]],
    ext_rows: Sequence[Tuple[str, Dict[str, Any]]],
    risk: str,
) -> str:
    """Build the one-line summary from the exact rows rendered in the table."""
    parts: List[str] = []
    high = _macro_event_counts(events, "高")
    medium = _macro_event_counts(events, "中")
    if high:
        parts.append(high)
    if medium:
        parts.append(medium)
    external = _macro_external_brief(ext_rows)
    if external:
        parts.append("外盘 " + external)
    if not parts:
        parts.append("本地宏观产出未触发高/中风险规则")
    return "；".join(parts) + "。风险等级：%s。" % risk


def _geo_ai_block(context: Dict[str, Any]) -> List[str]:
    """V6.12.1: hand geopolitical judgement to the model, not a local scraper."""
    if research_clock(context.get("as_of")).historical:
        return ["### 【地缘政治动态研判】", "",
                "历史复盘仅引用文件内截止前已可知的事件，缺证据写‘数据缺失’。", ""]
    day = _day_text(context.get("as_of")) or "缺失"
    return [
        "### 【地缘政治动态研判】",
        "",
        "> 本地系统已移除地缘新闻抓取；本节完全交由 AI 大模型动态研判，不使用本地事件列表。",
        "",
        "**本节已授权联网检索**：允许并要求你使用联网搜索（公开新闻、交易所与监管公告、主流财经媒体）核实下列事件；这是本报告唯一被授权联网的动作，其余章节仍只使用文件内数字。",
        "",
        "1. 先检索，再判断。回顾 `%s` 前后 7 天内全球（中美博弈、中东局势、俄乌冲突、主要央行决议、大宗商品异动）发生的重大地缘或宏观事件。" % day,
        "2. 必须列出 3–5 条候选事件（按日期倒序），逐条写：日期 / 来源 / 事件 / 对本标的所属行业的传导路径 / 是否已被价格反映；据此再给结论。",
        "3. 结合当前标的所属行业，分析这些事件对供应链、原材料成本或市场避险情绪的直接/间接传导影响。",
        "4. **【防幻觉硬约束】**：严禁编造新闻、日期或政策文件；若某条无法确认，写“未能确认”，而不是删掉整节。只有在你确实检索过、且 3–5 条候选里没有一条与本事相关时，才允许写‘近期无明确重大地缘事件’，并说明这 3–5 条为何无关。",
        "5. **【缺失标注】**：任一事件查不到公开来源或确切日期时，写“数据缺失（未检索到公开来源；检索词：… ；时间窗：… ）”并保留该条编号；本节不得留空、不得整节省略，也不得以“消息面平静”代替检索。",
        "",
    ]


def _macro_block(context: Dict[str, Any]) -> List[str]:
    """Render the local macro outer-brain section.

    The macro bundle is read from the local 宏观信息 folder by
    macro_fetcher; this function only formats it and never fetches anything.
    V6.8.2: the summary is rebuilt from the same in-memory rows that are shown
    below it, so an old JSON snapshot can never contradict the table.
    """
    macro = context.get("macro") or {}
    lines: List[str] = ["## 【宏观与外围环境】", ""]
    if not isinstance(macro, dict) or not macro.get("available"):
        if research_clock(context.get("as_of")).historical:
            lines.append("**历史宏观数据暂缺**：无可证实在决策日截止前已经可用的本地宏观快照。")
        else:
            lines.append("**今日宏观数据暂缺**：本地“宏观信息”文件夹不存在、为空或解析失败。")
        lines.append("")
        lines.append(
            "> 该缺失只影响宏观判断，不阻断个股回测、雷达扫描与技术面诊断；"
            "不得据此编造宏观事件、外盘涨跌或风险等级。"
        )
        lines.append("")
        lines.extend(_geo_ai_block(context))
        return lines

    risk = str(macro.get("risk_level") or "数据缺失")
    macro_day = _day_text(macro.get("date"))
    as_of_day = _day_text(context.get("as_of"))
    raw_events = [item for item in (macro.get("events") or []) if isinstance(item, dict)]
    events = [item for item in raw_events if not _is_futures_event(item)]
    filtered_futures = len(raw_events) - len(events)
    ext_rows = _macro_external_rows(macro)
    summary = _macro_summary_from_rows(events, ext_rows, risk)

    lines.append("| 项目 | 数值 |")
    lines.append("|---|---|")
    lines.append("| 数据日 | %s |" % _cell(macro_day or macro.get("date") or "缺失"))
    lines.append("| 报告生成日 | %s |" % _cell(macro.get("report_date") or "缺失"))
    lines.append("| 风险等级 | **%s** |" % _cell(risk))
    lines.append("| 一句话总结 | %s |" % _cell(summary))
    lines.append("")
    if risk == "高":
        lines.append("**当前宏观处于高风险状态，外围风险可能压制个股反弹。**")
        lines.append("")
    if macro_day and as_of_day and macro_day != as_of_day:
        lines.append(
            "> 注意：宏观数据日（%s）与决策日 as_of（%s）不一致。"
            "该宏观信息只能作为背景参考，不得当作决策时点已知信息，"
            "不得用它改写 PIT 指标、回测或风控结果。"
            % (_cell(macro_day), _cell(as_of_day))
        )
        lines.append("")
    if filtered_futures:
        lines.append(
            "> V6.8.2：已从宏观事件中剔除 %d 条旧期指告警；"
            "IF/IH/IM 基差与席位数据统一见【期货市场信号】，不再重复输出旧的期货压制数据表。"
            % filtered_futures
        )
        lines.append("")

    if events:
        lines.append("### 重大宏观事件")
        lines.append("")
        lines.append("| 等级 | 事件 | 详情 | 规则 |")
        lines.append("|---|---|---|---|")
        for item in events[:12]:
            lines.append("| %s | %s | %s | %s |" % (
                _cell(item.get("severity")),
                _cell(item.get("title")),
                _cell(item.get("detail")),
                _cell(item.get("rule_id")),
            ))
        lines.append("")
    else:
        lines.append("**重大宏观事件：本地宏观流水线未触发非期指事件。**")
        lines.append("")

    if ext_rows:
        lines.append("### 外盘与汇率")
        lines.append("")
        lines.append("| 市场 | 最新 | 涨跌 | 数据日 | 置信度 |")
        lines.append("|---|---:|---:|---|---|")
        for key, item in ext_rows:
            lines.append("| %s | %s | %s | %s | %s |" % (
                _cell(item.get("label") or key),
                _fixed(item.get("last"), 2),
                _signed_pct(item.get("chg_pct"), 2),
                _cell(item.get("data_date") or "缺失"),
                _cell(item.get("confidence") or "缺失"),
            ))
        lines.append("")
    else:
        lines.append("**外盘涨跌：缺失（本地流水线未提供，不得臆造）。**")
        lines.append("")

    lines.append(
        "> 宏观数据来自本地“宏观信息”流水线，仅作决策背景；"
        "不改变 PIT 缓存、T+1 撮合、一字板过滤与底层风控口径。"
    )
    lines.append("")
    lines.extend(_geo_ai_block(context))
    return lines


def _time_alignment_note(ctx: Dict[str, Any]) -> str:
    """One explicit line that reconciles decision day, market day and macro day."""
    day = _day_text(ctx.get("as_of")) or "缺失"
    price_day = _day_text((ctx.get("price") or {}).get("date")) or "缺失"
    parts = ["决策日为 %s" % day, "行情数据日为 %s" % price_day]
    macro = ctx.get("macro") or {}
    macro_day = _day_text(macro.get("date")) if isinstance(macro, dict) else ""
    if macro_day:
        suffix = "，仅作背景参考" if macro_day != day else ""
        parts.append("宏观数据期为 %s%s" % (macro_day, suffix))
    intel = ctx.get("intel") or {}
    intel_day = _day_text(intel.get("as_of")) if isinstance(intel, dict) else ""
    if intel_day and intel_day != day:
        parts.append("六维情报期为 %s（仅作背景参考）" % intel_day)
    derivatives = ctx.get("derivatives") or {}
    futures = derivatives.get("futures_basis") or {}
    futures_day = _day_text(futures.get("as_of")) if isinstance(futures, dict) else ""
    if futures_day and futures_day != day:
        parts.append("期货快照期为 %s（仅作背景参考）" % futures_day)
    return "> 【时间对齐声明】%s。" % "；".join(parts)


def _position_risk_section(
    position: Dict[str, Any],
    gate3: Dict[str, Any],
    account: Dict[str, Any],
    price: Dict[str, Any],
    dd_note: str = "",
) -> str:
    """V6.6.3: held-position risk block, never a buy-sizing block."""
    pos = position or {}
    max_dd = _num(gate3.get("max_dd"))
    exposure = _num(gate3.get("exposure"))
    projected = _num(gate3.get("projected"))
    tolerance = _num(gate3.get("tolerance"))
    exposure = 0.0 if exposure is None else exposure
    if projected is None and max_dd is not None:
        projected = max_dd * exposure
    tolerance = 0.0 if tolerance is None else tolerance
    passed = projected is not None and projected <= tolerance + 1e-9
    if gate3.get("passed") is not None:
        passed = bool(gate3.get("passed"))
    sample_first = gate3.get("sample_first")
    sample_last = gate3.get("sample_last")
    sample_bars = gate3.get("sample_bars")
    sample_run = gate3.get("run_id")
    if sample_first and sample_last:
        sample_text = "%s 至 %s" % (sample_first, sample_last)
        if sample_bars:
            sample_text += "（%s 根 bar）" % sample_bars
        if sample_run:
            sample_text += "，run_id=%s" % sample_run
    else:
        sample_text = "未知（同标的回测记录缺失；max_dd 为输入假设，不能当作历史事实）"
    lines: List[str] = []
    lines.append("#### 持仓风控（当前持仓市值口径）")
    lines.append("")
    lines.append(
        "> 口径说明：持仓体检不计算建仓股数或买入资金规模；"
        "exposure = 该股当前持仓市值 ÷ 账户总资产，"
        "预期亏损 = 策略历史真实 max_dd × exposure。"
    )
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append("| 当前持仓市值 | %s 元 |" % _money(pos.get("market_value")))
    lines.append("| 账户总资产 | %s 元 |" % _money(account.get("capital")))
    lines.append("| 持仓市值占比（exposure） | %s（= 当前持仓市值 ÷ 账户总资产） |" % _pct(exposure, 4))
    lines.append("| 策略历史最大回撤 (max_dd) | %s（%s） |" % (
        _pct(max_dd, 4), _cell(gate3.get("max_dd_source") or "缺失")
    ))
    lines.append("| 持仓预期最大亏损 | **%s**（max_dd %s × exposure %s） |" % (
        _pct(projected, 4), _pct(max_dd, 4), _pct(exposure, 4)
    ))
    lines.append("| 可容忍总亏损 | %s |" % _pct(tolerance, 4))
    if projected is None:
        lines.append("| 判定结果 | 🔴 **BLOCK**（可用回撤证据缺失） |")
    else:
        lines.append("| 判定结果 | %s（%s %s %s） |" % (
            "✅ **PASS**" if passed else "🔴 **BLOCK**",
            _pct(projected, 4),
            "≤" if passed else ">",
            _pct(tolerance, 4),
        ))
    lines.append("| max_dd 样本区间 | %s |" % _cell(sample_text))
    if dd_note:
        lines.append("| max_dd 诊断说明 | ⚠️ %s |" % _cell(dd_note))
    lines.append("| 当前止损价 / 现价 | %s / %s |" % (
        _fixed(pos.get("stop_price"), 4), _fixed(price.get("close"), 4)
    ))
    lines.append("| 距止损空间 | %s |" % (
        _pct_points(pos.get("distance_to_stop_pct"))
        if pos.get("distance_to_stop_pct") is not None else "缺失"
    ))
    lines.append("")
    lines.append(
        "**持仓体检结论：%s。** 该结论只评估当前持仓的回撤风险与止损空间，"
        "不是加仓建议，也不提供建仓数量。"
        % ("PASS" if passed else "BLOCK")
    )
    lines.append("")
    lines.append(
        "> 回答必须围绕“当前持仓成本、距止损空间、策略回撤风险”给出"
        "“继续持有 / 逢高减仓 / 立即止损”的定性结论；"
        "不得输出任何建仓股数、买入金额或加仓计划。"
    )
    lines.append("")
    return "\n".join(lines)


def _is_etf_context(ctx: Dict[str, Any]) -> bool:
    etf = ctx.get("etf") or {}
    if isinstance(etf, dict) and etf.get("is_etf"):
        return True
    sector = ctx.get("sector") or {}
    if not isinstance(sector, dict):
        return False
    return bool(sector.get("is_etf") or str(sector.get("asset_type") or "").lower() == "etf")


def _signed_int_comma(value: Any) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%+d" % int(round(out))).replace("-", "-")


def _etf_block(ctx: Dict[str, Any]) -> List[str]:
    """Render the ETF-specific sections 6/7.

    Individual-stock endpoints are never rendered here; the wording is
    deliberately "不适用" rather than "接口失败/数据缺失".
    """
    etf = ctx.get("etf") or {}
    if not isinstance(etf, dict):
        etf = {}
    tracking = etf.get("tracking_index") or {}
    valuation = etf.get("valuation") or {}
    quote = etf.get("quote") or {}
    premium = etf.get("premium_discount") or {}
    flow = etf.get("fund_flow") or {}
    nav = etf.get("nav") or {}
    long_term_data = etf.get("long_term") or {}
    announcements = (etf.get("announcements") or {}).get("items") or []
    status = etf.get("status") or {}

    lines: List[str] = []
    lines.append("### 6. 六维市场情报（ETF 口径）")
    lines.append("")
    lines.append("**【资产类型】：ETF (交易型开放式指数基金)**")
    lines.append("")
    sector = ctx.get("sector") or {}
    display = (
        sector.get("display_sector") or sector.get("market_sector")
        or sector.get("industry") or "综合行业"
    )
    lines.append("**所属板块：%s（ETF 规则分类；无概念涨停数据）**" % _cell(display))
    lines.append("")
    lines.append("> ETF 不参与个股概念涨停统计；不得为 ETF 编造概念成分或涨停家数。")
    lines.append("")
    lines.append("【财务指标】：该标的为 ETF，不适用个股财务分析。")
    lines.append("")
    lines.append("【筹码与事件】：ETF 无股东户数、限售解禁与预约披露机制。")
    lines.append("")
    lines.append("【概念共振、涨停统计、北向资金个股持仓】：ETF 不适用个股口径，不参与上述统计。")
    lines.append("")
    if not etf:
        lines.append("**ETF 专属数据暂缺**：未读取跟踪指数估值、折溢价、份额与公告；不得改用个股财务口径补齐。")
        lines.append("")
    else:
        lines.append("| 项目 | 数值 | 说明 |")
        lines.append("|---|---|---|")
        lines.append("| 跟踪指数 | %s · %s | %s |" % (
            _cell(tracking.get("code") or "暂缺"),
            _cell(tracking.get("name") or tracking.get("short") or "暂缺"),
            _cell(tracking.get("status") or "暂缺"),
        ))
        if valuation.get("ok"):
            lines.append("| 指数 PE（市盈率1） | %s | CSIndex 估值文件，数据日 %s |" % (
                _fixed(valuation.get("pe_1"), 2), _cell(valuation.get("as_of")),
            ))
            lines.append("| 指数 PE（市盈率2） | %s | 同一文件的第二口径 |" % _fixed(valuation.get("pe_2"), 2))
            lines.append("| PE 区间分位 | %s | 近 %s 个交易日区间位置，不是 10 年历史分位 |" % (
                _pct_points(valuation.get("pe_20d_percentile")),
                _cell(valuation.get("window_bars") or 0),
            ))
            lines.append("| PE 区间窗口 | %s .. %s | 中证指数官网估值文件窗口 |" % (
                _cell(valuation.get("window_start") or "暂缺"),
                _cell(valuation.get("window_end") or "暂缺"),
            ))
        else:
            lines.append("| 指数 PE / PB | 暂缺 | %s |" % _cell(valuation.get("status") or "跟踪指数估值暂缺"))
        lines.append("| 指数 PB | %s | %s |" % (
            _cell("暂缺" if valuation.get("pb") is None else _fixed(valuation.get("pb"), 2)),
            _cell(valuation.get("pb_status") or "中证指数估值文件不提供 PB"),
        ))
        if quote.get("ok"):
            lines.append("| 场内价格 | %s | 行情时间 %s |" % (
                _fixed(quote.get("price"), 4), _cell(quote.get("quote_time") or "暂缺"),
            ))
            lines.append("| IOPV | %s | 盘中参考净值 |" % _fixed(quote.get("iopv"), 4))
            lines.append("| 折溢价率 | %s（%s） | 行情源直接字段；与 price/IOPV-1 一致 |" % (
                _pct_points(premium.get("premium_pct")),
                _cell(premium.get("premium_label") or "平价"),
            ))
        else:
            lines.append("| 场内价格 / IOPV / 折溢价 | 暂缺 | %s |" % _cell(status.get("quote") or "行情暂缺"))
        if flow.get("ok"):
            lines.append("| 基金份额 | %s 份 | %s |" % (
                _fmt_int_comma(flow.get("shares")), _cell(flow.get("shares_date")),
            ))
            lines.append("| 前一日基金份额 | %s 份 | %s |" % (
                _fmt_int_comma(flow.get("previous_shares")), _cell(flow.get("previous_date") or "暂缺"),
            ))
            lines.append("| 份额变化 | %s 份（%s） | 正数为净申购，负数为净赎回 |" % (
                _signed_int_comma(flow.get("change_shares")),
                _pct_points(flow.get("change_pct")),
            ))
            lines.append("| 净申购/净赎回金额 | %s 元 | %s |" % (
                _money(flow.get("net_subscribe_amount")),
                _cell(flow.get("net_subscribe_basis") or "份额变化 × 单位净值"),
            ))
            if flow.get("net_subscribe_shares_20d") is not None:
                lines.append("| 近 20 日份额变化 | %s 份（%s） | 窗口 %s..%s，共 %s 个交易日 |" % (
                    _signed_int_comma(flow.get("net_subscribe_shares_20d")),
                    _pct_points(flow.get("net_subscribe_pct_20d")),
                    _cell(flow.get("window_start") or "暂缺"),
                    _cell(flow.get("window_end") or "暂缺"),
                    _cell(flow.get("history_days") or "暂缺"),
                ))
                lines.append("| 近 20 日价格变化 | %s | 本地 none 日线收盘口径 |" % _pct_points(flow.get("price_change_pct")))
                lines.append("| 份额资金信号 | **%s** | %s |" % (
                    _cell(flow.get("flow_label") or "暂缺"),
                    _cell(flow.get("interpretation") or ""),
                ))
        else:
            lines.append("| 基金份额 / 净申赎 | 暂缺 | %s |" % _cell(status.get("fund_flow") or "份额暂缺"))
        lines.append("| 单位净值 | %s | %s |" % (
            _fixed(nav.get("unit_nav"), 4),
            (("数据日 %s" % nav.get("nav_date")) if nav.get("ok") else _cell(nav.get("status") or "暂缺")),
        ))
        if announcements:
            lines.append("| 近期基金公告 | %s | 共 %d 条，以下为最近 5 条 |" % (
                _cell("；".join(
                    "%s %s" % (item.get("date"), item.get("title"))
                    for item in announcements[:2]
                )),
                len(announcements),
            ))
        else:
            lines.append("| 近期基金公告 | 暂缺 | 基金公告接口未返回近期记录 |")
        lines.append("")
        if announcements:
            lines.append("**基金公告（最近 5 条）**")
            lines.append("")
            lines.append("| 日期 | 类型 | 标题 |")
            lines.append("|---|---|---|")
            for item in announcements[:5]:
                lines.append("| %s | %s | %s |" % (
                    _cell(item.get("date")), _cell(item.get("type")), _cell(item.get("title")),
                ))
            lines.append("")
        lines.append(
            "> 口径：指数估值来自中证指数官网估值文件；折溢价/IOPV 来自腾讯公开行情；"
            "份额来自上交所/深交所文件；公告与净值来自东方财富公开接口。以上均为公开数据，"
            "不是同花顺官方 API，也不是回测输入。"
        )
        lines.append("")

    lines.append("### 7. 全息坐标 / 筹码 / 事件 / 行业背离（ETF 口径）")
    lines.append("")
    lines.append("【行业背离】：ETF 不适用个股 vs 行业背离分析。")
    lines.append("")
    if long_term_data.get("available"):
        year1 = long_term_data.get("year1") or {}
        year3 = long_term_data.get("year3") or {}
        parts = []
        if year1.get("available"):
            parts.append("近1年 %s 分位（区间 %s..%s，最低 %s / 最高 %s，%s 根）" % (
                _pct_points(year1.get("percentile")),
                _cell(year1.get("start")), _cell(year1.get("end")),
                _fixed(year1.get("low"), 4), _fixed(year1.get("high"), 4),
                _cell(year1.get("bars")),
            ))
        if year3.get("available"):
            parts.append("近3年 %s 分位（区间 %s..%s，最低 %s / 最高 %s，%s 根）" % (
                _pct_points(year3.get("percentile")),
                _cell(year3.get("start")), _cell(year3.get("end")),
                _fixed(year3.get("low"), 4), _fixed(year3.get("high"), 4),
                _cell(year3.get("bars")),
            ))
        lines.append("- 【长周期坐标】%s。口径：ETF 场内价格分位，不是指数 PE 分位。" % "；".join(parts))
    else:
        lines.append("- 【长周期坐标】暂缺（本地 ETF 日线不足 30 根）。")
    if flow.get("ok"):
        lines.append(
            "- 【筹码结构】基金份额 %s 份，较前一日 %s 份；近一日净申赎金额约 %s 元；"
            "近 20 日份额变化 %s 份（%s），价格同期 %s，信号：**%s**。"
            "ETF 无股东户数，不以股东户数判断筹码集中度。"
            % (
                _fmt_int_comma(flow.get("shares")),
                _signed_int_comma(flow.get("change_shares")),
                _money(flow.get("net_subscribe_amount")),
                _signed_int_comma(flow.get("net_subscribe_shares_20d")),
                _pct_points(flow.get("net_subscribe_pct_20d")),
                _pct_points(flow.get("price_change_pct")),
                _cell(flow.get("flow_label") or "暂缺"),
            )
        )
    else:
        lines.append("- 【筹码结构】基金份额暂缺；ETF 无股东户数，不以股东户数替代。")
    if announcements:
        lines.append(
            "- 【事件】最近基金公告：%s。ETF 无限售解禁与预约披露机制。"
            % "；".join(
                "%s %s" % (item.get("date"), item.get("title"))
                for item in announcements[:3]
            )
        )
    else:
        lines.append("- 【事件】近期基金公告暂缺；ETF 无限售解禁与预约披露机制。")
    lines.append("")
    return lines

def _strategy_death_lines(run: Any, scan: Any) -> List[str]:
    """Render the V6.8 strategy-death review from saved backtest/scan data."""
    lines: List[str] = ["**策略死刑审查**", ""]
    if not isinstance(run, dict) or not run:
        return []
    metrics = run.get("metrics") or {}
    params = run.get("parameters") or {}
    spec = params.get("strategy_spec") or {}
    matched = None
    walk_items = []
    if isinstance(scan, dict):
        walk_items = (scan.get("walk_forward") or {}).get("items") or []
    for item in walk_items:
        if not isinstance(item, dict):
            continue
        try:
            if (
                int(item.get("bb_window")) == int(spec.get("bb_window"))
                and abs(float(item.get("bb_k")) - float(spec.get("bb_k"))) < 1e-9
            ):
                matched = item
                break
        except (TypeError, ValueError):
            continue
    source = "全样本"
    if matched is not None:
        source = "样本外（7:3 时间切分）"
        sample = _num(matched.get("out_sample_trades"))
        sharpe = _num(matched.get("out_sample_sharpe"))
        win_rate = _num(matched.get("out_sample_win_rate"))
    else:
        sample = _num(metrics.get("round_trips"))
        if sample is None:
            sample = _num(metrics.get("trades"))
        sharpe = _num(metrics.get("sharpe"))
        win_rate = _num(metrics.get("win_rate"))
    sample_int = int(sample) if sample is not None else 0

    lines.append("> 判定口径：样本交易 > 5 笔，且 夏普 < 0 且 胜率 < 30%。样本量不足时不得轻易宣判死刑。")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append("| 样本来源 | %s |" % source)
    lines.append("| 样本交易笔数 | %s |" % _cell(sample_int))
    lines.append("| 夏普比率 | %s |" % _fixed(sharpe, 3))
    lines.append("| 胜率 | %s |" % _pct(win_rate))
    lines.append("")
    if sample_int <= 5:
        lines.append(
            "**样本量不足（%d 笔，阈值 > 5），不做策略死刑判定。**" % sample_int
        )
    elif sharpe is None or win_rate is None:
        lines.append("**夏普或胜率缺失，不做策略死刑判定。**")
    elif sharpe < 0 and win_rate < 0.30:
        lines.append("🚫 该策略在当前参数下已证实失效，建议更换策略或放弃。")
    else:
        lines.append(
            "**策略死刑条件未触发**：%s %d 笔，夏普 %s，胜率 %s；"
            "这只是历史统计，不构成未来收益保证。" % (
                source, sample_int, _fixed(sharpe, 3), _pct(win_rate),
            )
        )
    lines.append("")
    return lines


def _financial_deep_block(context: Dict[str, Any]) -> List[str]:
    """Render V6.9.2 deep financial quality and expectation anchors.

    Every missing raw field is shown as 暂缺; nothing is estimated.  Financial
    sectors are explicitly marked as not applicable instead of showing zeros.
    """
    clock = research_clock(context.get("as_of"))
    payload = _eligible_deep_financial(context.get("financial_deep"), clock)
    lines: List[str] = [
        "### 8. 深度财务质量与外部预期锚（PIT，本地生成）",
        "",
    ]
    if not isinstance(payload, dict) or not payload:
        lines.append("**该维度数据暂缺**：未获取深度财务包；不得用模型记忆补齐财务数字。")
        lines.append("")
        return lines
    if payload.get("not_applicable"):
        lines.append("**%s。**" % _cell(payload.get("not_applicable")))
        lines.append("")
        lines.append("> 该结论来自行业路由；不得再用通用财务比率评价本公司，也不得视为数据抓取失败。")
        lines.append("")
        return lines
    latest = payload.get("latest") or {}
    metrics = payload.get("metrics") or {}
    forecast = payload.get("forecast") or {}
    target = payload.get("target_price") or {}
    audit = payload.get("audit") or {}

    def _deep_pct(value: Any) -> str:
        num = _num(value)
        return "暂缺" if num is None else ("%.4f%%" % (num * 100.0))

    def _deep_yi(value: Any) -> str:
        num = _num(value)
        return "暂缺" if num is None else ("%.2f 亿元" % (num / 1e8))

    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    lines.append("| 最新可用报告期 | %s |" % _cell(latest.get("period_end") or "暂缺"))
    lines.append("| 披露日（pub_date） | %s |" % _cell(latest.get("pub_date") or "暂缺"))
    if not latest.get("pub_date") or latest.get("pub_date_inferred") or latest.get("publication_verified") is False:
        lines.append("| 披露日口径 | 缺可核实披露时点，不能作为历史证据 |")
    else:
        lines.append("| PIT 校验 | 披露时间不晚于决策日截止；不保证提供方保存原始披露版本 |")
    lines.append("| 数据源 | %s ｜ 已取 %s 期 |" % (
        _cell(payload.get("source") or "暂缺"),
        _cell(payload.get("quarters_fetched")),
    ))
    lines.append("| 应计利润率 | %s |" % _deep_pct(metrics.get("accrual_margin")))
    basis = metrics.get("accrual_basis") or {}
    if basis:
        lines.append("| 应计利润率口径 | 归母 %s − 经营现金流 %s，同期总资产 %s（%s，年初至今） |" % (
            _deep_yi(basis.get("net_profit")),
            _deep_yi(basis.get("ocf")),
            _deep_yi(basis.get("assets_total")),
            _cell(basis.get("period_end") or latest.get("period_end") or "暂缺"),
        ))
    lines.append("| 自由现金流（FCF） | %s |" % _deep_yi(metrics.get("fcf")))
    lines.append("| 真实负债率（扣预收/合同负债） | %s |" % _deep_pct(metrics.get("real_debt_ratio")))
    lines.append("| 指标状态 | %s |" % _cell(metrics.get("status") or "暂缺"))
    if metrics.get("reasons"):
        lines.append("| 暂缺原因 | %s |" % _clip("；".join(str(x) for x in metrics.get("reasons") or []), 300))
    deep_stock = ((context.get("intel") or {}).get("stock") or context.get("stock") or {})
    deep_stock = _eligible_stock(deep_stock, clock)
    deep_ratio_period = str((deep_stock.get("financial") or {}).get("report") or "")
    absolute = deep_stock.get("financial_absolute") or {}
    deep_absolute_period = str(absolute.get("income_period_end") or
                               (absolute.get("income_date") if not clock.historical else "") or "")
    conflict = _period_conflict_line([
        ("深度财务(本节)", latest.get("period_end")),
        ("财务摘要(6.4)", deep_ratio_period),
        ("官方快照(6.4)", deep_absolute_period),
    ])
    if conflict:
        lines.append("")
        lines.append(conflict)
    lines.append("")
    lines.append("> 指标口径：应计利润率 = (归母净利润 - 经营现金流净额) / 总资产；"
                 "FCF = 经营现金流净额 - 资本开支；真实负债率 = (总负债 - 预收/合同负债) / 总资产。"
                 "任一原始字段缺失或分母为 0 时标记暂缺，绝不估算。")
    lines.append("")
    lines.append("> " + ACCRUAL_MARGIN_NOTE)
    lines.append("")

    lines.append("#### 8.1 外部预期锚（非 PIT，仅供背景，不进入交易判定）")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    if forecast.get("ok"):
        lines.append("| 机构预测净利润均值（%s 年） | %s（%s 家，区间 %s ~ %s） |" % (
            _cell(forecast.get("year")),
            _deep_yi(forecast.get("mean")),
            _cell(forecast.get("count")),
            _deep_yi(forecast.get("min")),
            _deep_yi(forecast.get("max")),
        ))
    else:
        lines.append("| 机构预测净利润均值 | 预期数据暂缺（%s） |" % _cell(forecast.get("reason") or "未获取"))
    if target.get("ok") and target.get("anomaly"):
        lines.append("| 目标价均值（近 180 天） | 口径异常（%s）：样本 %s 条 / %s 家机构，区间 %.2f ~ %.2f；不复述均值、不换算、不据此推断涨跌幅 |" % (
            _cell(target.get("anomaly_reason") or "样本异常"),
            _cell(target.get("rows") or target.get("count")),
            _cell(target.get("institutions")),
            float(_num(target.get("min")) or 0.0),
            float(_num(target.get("max")) or 0.0),
        ))
    elif target.get("ok"):
        lines.append("| 目标价均值（近 180 天） | %.4f 元（%s 条 / %s 家机构，区间 %.4f ~ %.4f） |" % (
            float(_num(target.get("mean")) or 0.0),
            _cell(target.get("rows") or target.get("count")),
            _cell(target.get("institutions") or target.get("count")),
            float(_num(target.get("min")) or 0.0),
            float(_num(target.get("max")) or 0.0),
        ))
    else:
        lines.append("| 目标价均值 | 预期数据暂缺（%s） |" % _cell(target.get("reason") or "未获取"))
    lines.append("")
    lines.append("> 预期数据来自公开机构预测/研报快照，非严格 PIT，只作背景；"
                 "不得据此输出目标价、收益承诺或评级。")
    lines.append("")

    lines.append("#### 8.2 多源交叉审计（官方 vs 东方财富）")
    lines.append("")
    if audit.get("ok"):
        diff_pct = _num(audit.get("diff_pct"))
        lines.append("| 项目 | 数值 |")
        lines.append("|---|---:|")
        lines.append("| 官方归母净利润 | %s |" % _deep_yi(audit.get("official")))
        lines.append("| 东财归母净利润 | %s |" % _deep_yi(audit.get("external")))
        lines.append("| 差异率 | %s |" % ("暂缺" if diff_pct is None else "%.2f%%" % (diff_pct * 100.0)))
        lines.append("| 判定 | %s |" % ("⚠️ 冲突 >5%" if audit.get("conflict") else "一致（<=5%）"))
        lines.append("")
        if audit.get("warning"):
            lines.append("**%s**" % _cell(audit.get("warning")))
        lines.append("")
    else:
        lines.append("> 外部审计暂缺：%s" % _cell(audit.get("reason") or "未获取外部报表"))
        lines.append("")
    return lines


def _walk_forward_strategy_lines(scan: Any) -> List[str]:
    """V6.10.3: Top3 sample-out table for the 【策略参数】 section.

    The table is rendered from scan["walk_forward"] only; nothing is re-run.
    Missing or low-power evidence is written as "缺失"/"统计力不足" instead of
    being treated as a pass.
    """
    if not isinstance(scan, dict) or not scan:
        return [
            "- 7:3 样本外验证：缺失（本次未运行参数扫描）；不得声称已完成样本外检验。",
        ]
    walk = scan.get("walk_forward") or {}
    items = [x for x in (walk.get("items") or []) if isinstance(x, dict)]
    if not items:
        note = str(walk.get("note") or "").strip()
        return [
            "- 7:3 样本外验证：未生成（没有同时满足夏普可计算且交易 >= %d 笔的参数组）。"
            % param_scan.MIN_POWER_TRADES,
            "- 统计力不足：不得把全周期最优格当作可交易结论；%s"
            % (_cell(note) if note else "原因缺失"),
        ]
    lines: List[str] = [
        "- 口径：本列 = 样本外夏普 − 样本内夏普；正值=样本外更好，负值=样本外变差。",
        "| 排名 | 布林窗口 | 标准差倍数 | 样本内夏普 | 样本外夏普 | 样本外−样本内 | 样本外笔数 | 状态 |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    severe: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        risk = param_scan.walk_forward_risk(item)
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s | %s |"
            % (
                idx,
                _cell(item.get("bb_window")),
                _fixed(item.get("bb_k"), 2),
                _fixed(risk.get("in_sample_sharpe"), 3),
                _fixed(risk.get("out_sample_sharpe"), 3),
                _fixed(risk.get("decay"), 3),
                _cell(risk.get("out_sample_trades")),
                risk.get("label"),
            )
        )
        if risk.get("severe"):
            severe.append(risk)
        elif risk.get("low_power"):
            weak.append(risk)
    lines.append("")
    if severe:
        lines.append(
            "**⚠️ 样本外恶化警告：Top3 中有 %d 组存在严重过拟合风险（%s）；"
            "该策略严重过拟合，不可用于实盘，不得据样本内收益推荐。**"
            % (
                len(severe),
                "；".join(str(item.get("reason")) for item in severe),
            )
        )
    if weak:
        lines.append(
            "- 统计力不足：%d 组的样本内或样本外交易少于 %d 笔，样本外结论不可单独作为参数选择依据。"
            % (len(weak), param_scan.MIN_POWER_TRADES)
        )
    if not severe and not weak:
        lines.append("- 样本外验证：Top3 样本外夏普均未转负，且样本内−样本外下滑均未超过 0.5。")
    lines.append(
        "- 判定口径：样本外夏普 < 0，或样本内−样本外下滑 > 0.5（样本外−样本内 < -0.5），"
        "即“存在严重的过拟合风险”。样本外只覆盖单一标的、单一区间，不等于未来有效。"
    )
    return lines


MACRO_CIRCUIT_BREAKER_MESSAGE = (
    "🚨 宏观熔断：建议暂停开新仓，或强制降仓。"
)

_MARKET_STATE_BASE_CONSTRAINT = (
    "**市场环境状态机硬约束**：给出任何个股结论前，必须先基于本节数据原样输出"
    "【市场环境状态判定】的四项：趋势、波动率、市场情绪、宏观风险。"
    "若趋势为“下降”且宏观风险为“高”，即使个股技术指标超卖，最终结论也必须为“放弃”，"
    "不得给出“强烈买入”或“逢低吸纳”。"
    "若市场温度 > 85 或宏观风险为“高”，必须明确写出“建议暂停开新仓，或强制降仓”，"
    "不得建议加仓或追高。"
    "本地【宏观风险等级】只由期指基差与外盘（纳指/标普期货、VIX）计算，不含地缘；"
)
MARKET_STATE_CONSTRAINT = _MARKET_STATE_BASE_CONSTRAINT + "请结合你检索到的地缘事件自主调整最终宏观定性，但不得编造。"
_HISTORICAL_MARKET_STATE_CONSTRAINT = _MARKET_STATE_BASE_CONSTRAINT + "历史外部事件只能引用截止前已提供的证据；不得联网补齐。"

MACRO_RISK_RULE = (
    "> 宏观风险评级口径（本地规则，V6.12.1 起）：只由 ① 股指期货基差/贴水 与 ② 外盘"
    "（纳指期货、标普500期货涨跌幅，VIX 涨跌幅）计算，不读事件标题、不含地缘。"
    "阈值：纳指/标普单日跌幅 ≥3%、VIX 单日涨幅 ≥20%，或基差风险被标为“高” → 高；"
    "跌幅 ≥1.5%、VIX 涨幅 ≥10% → 中；其余 → 低。"
    "评级看的是“当日变动与基差”，不是 VIX 的绝对水平——所以同一 VIX 读数在不同日期"
    "得到不同等级是正常的；与旧版相比，唯一的口径变化是地缘新闻不再参与本地评级。"
)


def _macro_risk_inputs(context: Dict[str, Any]) -> str:
    """Readable inputs behind the local risk rating (never invented)."""
    macro = _eligible_macro(context.get("macro"), research_clock(context.get("as_of")))
    external = macro.get("external_markets") if isinstance(macro, dict) else {}
    external = external if isinstance(external, dict) else {}
    parts: List[str] = []
    for code in ("a50", "nq100", "nasdaq", "spx", "vix"):
        item = external.get(code)
        if not isinstance(item, dict):
            continue
        chg = _num(item.get("chg_pct"))
        if chg is None:
            continue
        parts.append("%s %s" % (str(item.get("label") or code), _signed_pct(chg, 2)))
    if not parts:
        return "外盘数据缺失（评级因此只能依赖期指基差）"
    return "、".join(parts)


def market_environment_state(context: Dict[str, Any]) -> Dict[str, Any]:
    """Derive the four market-state labels from local data only.

    Missing inputs stay "数据缺失"; nothing is inferred from outside the
    prompt. The labels are descriptive, not trading signals.
    """
    ctx = context or {}
    indicators = ctx.get("indicators") or {}
    clock = research_clock(ctx.get("as_of"))
    macro = _eligible_macro(ctx.get("macro"), clock)
    market = (_eligible_market_snapshot(ctx.get("market"), clock) if clock.historical else ctx.get("market")) or {}
    close = _num(indicators.get("close"))
    ma200 = _num(indicators.get("ma200"))
    slope = _num(indicators.get("ma200_slope_pct"))
    if close is None or ma200 is None:
        trend = "数据缺失"
        trend_detail = "MA200 或收盘价缺失"
    elif close > ma200 and slope is not None and slope > 0.0:
        trend = "上升"
        trend_detail = "收盘 %.4f > MA200 %.4f，且 MA200 20日斜率 %+.2f%%" % (
            close, ma200, slope)
    elif close < ma200 and slope is not None and slope < 0.0:
        trend = "下降"
        trend_detail = "收盘 %.4f < MA200 %.4f，且 MA200 20日斜率 %+.2f%%" % (
            close, ma200, slope)
    else:
        trend = "震荡"
        trend_detail = "收盘与 MA200 方向不一致或斜率走平"

    atr_pct = _num(indicators.get("atr_percentile"))
    atr_samples = int(indicators.get("atr_percentile_samples") or 0)
    if atr_pct is None:
        volatility = "数据缺失"
        vol_detail = "ATR 近一年分位缺失（样本 %d）" % atr_samples
    elif atr_pct >= 0.70:
        volatility = "高"
        vol_detail = "ATR 处于近一年 %.1f%% 分位（样本 %d）" % (atr_pct * 100, atr_samples)
    elif atr_pct <= 0.30:
        volatility = "低"
        vol_detail = "ATR 处于近一年 %.1f%% 分位（样本 %d）" % (atr_pct * 100, atr_samples)
    else:
        volatility = "中"
        vol_detail = "ATR 处于近一年 %.1f%% 分位（样本 %d）" % (atr_pct * 100, atr_samples)

    temp = market.get("temperature") if isinstance(market, dict) else {}
    temp_score = _num((temp or {}).get("score")) if isinstance(temp, dict) else None
    if temp_score is None:
        sentiment = "数据缺失"
        sentiment_detail = "大盘温度缺失"
    elif temp_score >= 70.0:
        sentiment = "乐观"
        sentiment_detail = "大盘温度 %.1f（%s）" % (
            temp_score, (temp or {}).get("label") or "偏热")
    elif temp_score <= 30.0:
        sentiment = "恐慌"
        sentiment_detail = "大盘温度 %.1f（%s）" % (
            temp_score, (temp or {}).get("label") or "偏冷")
    else:
        sentiment = "中性"
        sentiment_detail = "大盘温度 %.1f（%s）" % (
            temp_score, (temp or {}).get("label") or "中性")

    raw_risk = str((macro or {}).get("risk_level") or "").strip()
    if raw_risk in ("高", "中", "低"):
        macro_risk = raw_risk
        macro_detail = "宏观风险等级 %s" % raw_risk
    else:
        macro_risk = "数据缺失"
        macro_detail = "本地宏观流水线未给出风险等级"
    forced_abandon = bool(trend == "下降" and macro_risk == "高")
    circuit_reasons: List[str] = []
    if macro_risk == "高":
        circuit_reasons.append("宏观风险等级为高")
    if temp_score is not None and temp_score > 85.0:
        circuit_reasons.append("大盘温度 %.1f > 85" % temp_score)
    return {
        "trend": trend,
        "trend_detail": trend_detail,
        "volatility": volatility,
        "volatility_detail": vol_detail,
        "sentiment": sentiment,
        "sentiment_detail": sentiment_detail,
        "macro_risk": macro_risk,
        "macro_detail": macro_detail,
        "forced_abandon": forced_abandon,
        "circuit_breaker": bool(circuit_reasons),
        "circuit_reasons": circuit_reasons,
        "atr_percentile": atr_pct,
        "market_temperature": temp_score,
    }


def _futures_pressure_label(context: Dict[str, Any]) -> str:
    """V6.13.2: the futures sentiment label, empty when unavailable."""
    pressure = (context or {}).get("futures_pressure") or {}
    if not isinstance(pressure, dict):
        return ""
    sentiment = pressure.get("sentiment") or {}
    if not isinstance(sentiment, dict):
        return ""
    return _as_text(sentiment.get("label") or sentiment.get("tag"))


def _fundamental_score_line(symbol: Any) -> str:
    """V6.13.2: unconditional multi-factor row for the 数据面板.

    Reads only the local factor cache (never the network and never a live
    financial fetch). A missing cache row returns an explicit refresh hint
    instead of silently disappearing from the prompt.
    """
    code = str(symbol or "").strip().upper()
    if "." in code:
        code = code.split(".")[0]
    item: Dict[str, Any] = {}
    score: Optional[float] = None
    try:
        from workbench.core import factor_engine

        scores = factor_engine.scores_for([code]) if code else {}
        item = scores.get(code) or {}
        score = _num(item.get("score"))
    except Exception:  # noqa: BLE001 - an optional cache must never break the prompt
        score = None
    if score is None:
        return "【基本面综合得分】：暂无数据（请前往数据页点击刷新因子缓存）"
    parts = ["【基本面综合得分】：%.1f / 100" % score]
    coverage = _num(item.get("coverage"))
    if coverage is not None:
        parts.append("已覆盖 %d 项指标" % int(coverage))
    computed = str(item.get("computed_at") or "").strip()
    if computed:
        stamp = computed[:19].replace("T", " ")
        try:
            if computed.replace(".", "", 1).isdigit():
                stamp = datetime.fromtimestamp(float(computed)).strftime("%Y-%m-%d %H:%M:%S")
        except (OSError, ValueError, OverflowError):
            stamp = computed[:19].replace("T", " ")
        parts.append("缓存更新 %s" % stamp)
    return "；".join(parts) + "（本地缓存，非 PIT，仅供排序参考）"


def _sentence(value: Any) -> str:
    """One sentence with exactly one trailing full stop (verdicts already end in 。)."""
    text = str(value or "").strip().rstrip("\u3002")
    return text + "\u3002"


def _market_state_block(context: Dict[str, Any]) -> List[str]:
    state = market_environment_state(context)
    lines: List[str] = [
        "### 0. 【市场环境状态判定】（结论前置，必须先回答）",
        "",
        "| 维度 | 程序计算 | 判定依据 |",
        "|---|---|---|",
        "| 趋势 | **%s** | %s |" % (state["trend"], state["trend_detail"]),
        "| 波动率 | **%s** | %s |" % (state["volatility"], state["volatility_detail"]),
        "| 市场情绪 | **%s** | %s |" % (state["sentiment"], state["sentiment_detail"]),
        "| 宏观风险 | **%s** | %s |" % (state["macro_risk"], state["macro_detail"]),
        "",
        "> 上述四项目前由本地程序计算；你仍须在报告开头逐项复述并给出同样判定，"
        "然后用后续章节解释原因。不得先给买卖结论再补状态。",
        "",
    ]
    if state["macro_risk"] == "高" and "对冲压力缓解" in _futures_pressure_label(context):
        lines.append(
            "> 宏观风险与期货情绪口径说明：宏观风险高主要由外围波动/期指贴水绝对值偏高导致，"
            "尽管前20席位净空单有所减少（对冲压力缓解），但整体市场预期仍偏弱。"
        )
        lines.append("")
    lines.append(MACRO_RISK_RULE)
    lines.append("> 本次评级输入：%s。" % _macro_risk_inputs(context))
    lines.append("")
    if state["forced_abandon"]:
        lines.append(
            "> 🔴 **强制结论**：趋势=下降且宏观风险=高。即使个股超卖，最终结论必须为“放弃”。"
        )
        lines.append("")
    if state["circuit_breaker"]:
        lines.append(
            "> %s 触发原因：%s。不得建议开新仓；若必须操作，只能降仓或等待风险解除。"
            % (MACRO_CIRCUIT_BREAKER_MESSAGE, "；".join(state["circuit_reasons"]))
        )
        lines.append("")
    else:
        # V7.3.1: silence used to be the only sign that the breaker did NOT
        # fire, so a reader could not tell a lowered rating from a missing
        # section.  Say it out loud, and name the trigger that did apply.
        temp = state.get("market_temperature")
        if str(state["macro_risk"]) in ("数据缺失", "未知", ""):
            lines.append(
                "> ⬜ 宏观数据缺失，本次无法判定是否触发熔断（不得当作“未触发”或“已通过”）。"
                "若最终结论为“放弃”，只能来自策略层证据（WFA 判决 / 过拟合诊断 / 参数面）；报告里必须写明。"
            )
            lines.append("")
            return lines
        lines.append(
            "> ✅ 本次未触发宏观熔断（宏观风险=%s，大盘温度=%s；触发条件为风险=高 或 温度>85）。"
            "若最终结论为“放弃”，触发源不是宏观熔断，而是策略层证据（WFA 判决 / 过拟合诊断 / 参数面）；"
            "报告里必须写明是哪一个。"
            % (state["macro_risk"],
               "缺失" if temp is None else "%.1f" % float(temp))
        )
        lines.append("")
    dynamic = context.get("dynamic_risk") or {}
    if isinstance(dynamic, dict) and dynamic.get("scaled"):
        lines.append(
            "> 🟠 **波动率自适应**：ATR 近一年分位 %.1f%% ≥ 90%%，单笔风险预算由 %.2f%% 自动减半至 %.2f%%。"
            % (
                float(dynamic.get("atr_percentile") or 0.0) * 100.0,
                float(dynamic.get("base_risk_pct") or 0.0) * 100.0,
                float(dynamic.get("effective_risk_pct") or 0.0) * 100.0,
            )
        )
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# V6.13.1: dual-strategy silent backtest + prompt section router.
# ---------------------------------------------------------------------------
PROMPT_VERSION = "V8.4 · Data & Research Infrastructure"

DUAL_STRATEGY_MEAN_REVERSION = "mean_reversion"
DUAL_STRATEGY_MOMENTUM = "momentum_breakout"
DUAL_STRATEGY_LABELS = {
    DUAL_STRATEGY_MEAN_REVERSION: "RSI 均值回归（布林 + RSI）",
    DUAL_STRATEGY_MOMENTUM: "动量突破（20 日新高 + ADX>25 + MA20>MA60）",
}
DUAL_STRATEGY_SPECS = {
    DUAL_STRATEGY_MEAN_REVERSION: {
        "type": "bollinger_rsi",
        "bb_window": 20,
        "bb_k": 2.0,
        "rsi_window": 14,
        "rsi_entry": 30.0,
        "rsi_exit": 50.0,
        "use_trend_filter": True,
        "use_volume_confirm": True,
        "exit_mode": "managed",
        "atr_stop_mult": 2.0,
        "time_stop_days": 20,
        "time_stop_atr": 1.0,
        "partial_fraction": 0.5,
    },
    DUAL_STRATEGY_MOMENTUM: {
        "type": "momentum_breakout",
        "breakout_window": 20,
        "adx_window": 14,
        "adx_threshold": 25.0,
        "fast_ma": 20,
        "slow_ma": 60,
        "exit_mode": "managed",
        "atr_stop_mult": 2.0,
    },
}
DUAL_STRATEGY_NOTE = (
    "同一 PIT data_ref、同一撮合与成本口径；只用于路由的相对强弱判断，不构成收益承诺。"
)


def _dual_metric(metrics: Dict[str, Any], key: str) -> Optional[float]:
    return _num((metrics or {}).get(key))


def _dual_offline_ref(symbol: Any, as_of: Any) -> str:
    """V6.13.2: derive a PIT data_ref from the local none cache, offline.

    Only the local CSV cache is read (no HTTP, no cache rewrite), so the ref
    keeps exactly the same sha1 semantics as workbench.core.data.snapshot.
    """
    code = str(symbol or "").strip().upper().split(".")[0]
    if not code:
        return ""
    try:
        path, _adjust = backtest.qm._cache_paths(code, "none")
        cached = backtest.qm._read_cache(path)
    except Exception:  # noqa: BLE001 - a missing cache just means no fallback
        return ""
    if cached is None or len(cached) == 0 or "date" not in cached.columns:
        return ""
    try:
        days = pd.to_datetime(cached["date"], errors="coerce").dropna()
        if len(days) == 0:
            return ""
        first = pd.Timestamp(days.min()).strftime("%Y-%m-%d")
        last = pd.Timestamp(days.max()).strftime("%Y-%m-%d")
        end = _day_text(as_of) or last
        if end > last:
            end = last
        if end < first:
            return ""
        snapshot = data.snapshot(code, first, end, as_of=end)
    except Exception:  # noqa: BLE001 - degrade to data missing, never raise
        return ""
    return str((snapshot or {}).get("data_ref") or "")

def dual_strategy_backtest(
    symbol: str,
    *,
    as_of: Any = None,
    data_ref: str = "",
    initial_cash: float = 1_000_000.0,
) -> Dict[str, Any]:
    """V6.13.1: silently run both routing strategies on one PIT data_ref.

    The AI diagnosis page passes the data_ref already produced by the silent
    max_dd backtest, so both legs read the exact same audited bars. Failures
    never raise: each leg reports ok=False and a reason instead.
    """
    payload: Dict[str, Any] = {
        "schema_version": "v6.13.2",
        "symbol": str(symbol or ""),
        "as_of": _day_text(as_of),
        "data_ref": str(data_ref or ""),
        "created_at": "",
        "leg_created_at": [],
        "window": {},
        "strategies": [],
        "available": False,
        "warnings": [],
    }
    ref = str(data_ref or "").strip()
    if not ref:
        # V6.13.2: the AI-diagnosis button must always produce both legs, even
        # when the silent max_dd backtest failed and returned no data_ref.
        ref = _dual_offline_ref(symbol, as_of)
        if ref:
            payload["data_ref"] = ref
            payload["warnings"].append(
                "自动回补 PIT data_ref（本地 none 缓存，sha1 校验）：%s"
                % ref.rsplit("/", 1)[-1]
            )
    if not ref:
        payload["warnings"].append("缺少 PIT data_ref，未执行双策略静默回测")
        return payload
    for key, label in DUAL_STRATEGY_LABELS.items():
        item: Dict[str, Any] = {
            "key": key,
            "label": label,
            "ok": False,
            "metrics": {},
            "error": "",
        }
        try:
            result = backtest.run_backtest(
                ref,
                dict(DUAL_STRATEGY_SPECS[key]),
                cost_bps=10.0,
                t_plus_1=True,
                limit_filter=True,
                initial_cash=float(initial_cash),
                position_pct=1.0,
                trailing_stop_pct=0.0,
                trailing_take_profit_pct=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - a failed leg must not block the prompt
            item["error"] = "%s: %s" % (type(exc).__name__, exc)
            payload["strategies"].append(item)
            continue
        if not isinstance(result, dict) or not result.get("ok", True):
            item["error"] = str((result or {}).get("error") or "回测返回 ok=False")
            payload["strategies"].append(item)
            continue
        metrics = result.get("metrics") or {}
        created_at = result.get("generated_at") or result.get("created_at")
        payload["leg_created_at"].append(created_at)
        previous = market_datetime(payload.get("created_at"))
        stamp = market_datetime(created_at)
        if stamp is not None and (previous is None or stamp > previous):
            payload["created_at"] = stamp.isoformat()
        period = result.get("period") or {}
        if period:
            payload["window"] = {
                "first": period.get("first"),
                "last": period.get("last"),
                "bars": period.get("bars"),
            }
        item.update({
            "ok": True,
            "metrics": {
                "total_return": _dual_metric(metrics, "total_return"),
                "max_drawdown": _dual_metric(metrics, "max_drawdown"),
                "sharpe": _dual_metric(metrics, "sharpe"),
                "win_rate": _dual_metric(metrics, "win_rate"),
                "trades": metrics.get("trades"),
                "round_trips": metrics.get("round_trips"),
                "buy_and_hold_return": _dual_metric(metrics, "buy_and_hold_return"),
            },
        })
        payload["strategies"].append(item)
    payload["available"] = bool(payload["strategies"]) and all(
        item.get("ok") for item in payload["strategies"]
    )
    return payload


def _identity_task_block(context: Dict[str, Any]) -> List[str]:
    return [
        "## 【Section 1：身份与任务】",
        "",
        "**角色**：你是一名极其冷酷、客观的量化风控总监，不迎合、不模糊、不承诺收益。",
        "**任务**：结合宏观状态、策略对比与个股数据，给出“买入 / 观望 / 放弃”的结论。",
        "",
    ]


def _external_retrieval_block(context: Dict[str, Any]) -> List[str]:
    if research_clock(context.get("as_of")).historical:
        return ["## 【Section 2：历史证据边界】", "",
                "历史复盘不联网检索，不用模型记忆补齐消息；只使用截止前已可知的文件内证据，缺失则标记。", ""]
    as_of_text = _day_text(context.get("as_of"))
    window = "as_of 前后 7 天（as_of 缺失，无法给出具体日期区间）"
    try:
        day = date.fromisoformat(as_of_text)
    except ValueError:
        day = None
    if day is not None:
        window = "%s ~ %s" % (
            (day - timedelta(days=7)).isoformat(),
            (day + timedelta(days=7)).isoformat(),
        )
    return [
        "## 【Section 2：外部动态检索指令】（前置，必须完成）",
        "",
        "本节不是可选项：**已授权并强制要求你联网检索**（web search / 公开新闻与公告），先检索、再分析；只写“无重大事件”而不给条目，一律视为未完成检索。",
        "",
        "- 检索窗口：%s（锚定 as_of %s，越接近权重越高）；范围：地缘政治、货币/财政/产业政策、行业监管、本标的公告。"
        % (window, _cell(as_of_text or "缺失")),
        "- 数量与格式：至少 3 条、最多 5 条，按日期倒序，每条写清【日期】【来源】【事件】【传导路径】【是否已被价格反映】；没有冲击本标的的事件时，也要列出 3 条“无直接传导”的事件并说明理由，禁止用一句“近期无重大事件”免责。",
        "- 时效：优先 as_of 前 7 天；引用更早事件须注明“该事件已发生 N 天，可能已被定价”。",
        "- 严禁编造：无法确认的事件、日期、数字、政策文件名一律写“未知/数据缺失”；检索结论只用于评估系统性风险，不得编造目标价、收益承诺或交易指令。",
        "",
    ]


def _evidence_detail(record: Dict[str, Any]) -> str:
    """Kind-specific facts; keep the prompt focused on conclusions, not blobs."""
    payload = record.get("payload") or {}
    kind = str(record.get("kind") or "")
    if kind == "hrp":
        weights = payload.get("weights") or {}
        top = sorted(weights.items(), key=lambda pair: float(pair[1] or 0), reverse=True)[:5]
        parts = ["权重 " + "、".join("%s %.1f%%" % (key, float(value) * 100) for key, value in top)] if top else []
        for label, key, pct in (("有效下注", "effective_bets", False),
                                ("年化波动", "volatility", True),
                                ("最大回撤", "max_drawdown", True),
                                ("样本", "observations", False)):
            value = payload.get(key)
            if value is not None:
                parts.append("%s %s" % (label, ("%.2f%%" % (float(value) * 100)) if pct else ("%.2f" % float(value))))
        period = payload.get("period") or []
        if len(period) == 2:
            parts.append("区间 %s → %s" % (period[0], period[1]))
        return "；".join(parts) or "无权重细节"
    if kind == "stress":
        worst = payload.get("worst") or {}
        parts = []
        if worst:
            parts.append("最差 %s：亏 %.2f%%（%.0f 元）" % (
                worst.get("scenario") or "—", float(worst.get("loss_pct") or 0) * 100,
                abs(float(worst.get("loss_amount") or 0))))
        if payload.get("var99_pct") is not None:
            parts.append("相关性压力下 99%% 日 VaR %.2f%%" % (float(payload["var99_pct"]) * 100))
        elif payload.get("var95_pct") is not None:
            parts.append("旧版 VaR %.2f%%（原记录未确认置信水平）" % (float(payload["var95_pct"]) * 100))
        scenarios = payload.get("scenarios") or []
        if scenarios:
            parts.append("情景数 %d" % len(scenarios))
        return "；".join(parts) or "无情景细节"
    if kind == "capacity":
        return "ADV %s；参与率 %.3f%%；单边冲击 %.1f bps；扣冲击年化 %.2f%%；容量上限 %s" % (
            prompt_evidence.summary_line(record).split("；")[0].replace("ADV ", ""),
            float(payload.get("participation") or 0) * 100,
            float(payload.get("impact_bps") or 0),
            float(payload.get("net_return") or 0) * 100,
            prompt_evidence.summary_line(record).split("；")[-1].replace("容量上限 ", ""))
    if kind == "plateau":
        params = payload.get("params") or {}
        text = " · ".join("%s=%g" % (key, float(value)) for key, value in params.items())
        return "推荐 %s；平台分 %.3f；自身 %s；邻域均值 %s；邻格 %s 个；孤立尖峰 %s 个" % (
            text or "—", float(payload.get("plateau_score") or 0),
            "—" if payload.get("metric") is None else "%.3f" % float(payload["metric"]),
            "—" if payload.get("neighbour_mean") is None else "%.3f" % float(payload["neighbour_mean"]),
            payload.get("neighbours", "—"), payload.get("spikes", "—"))
    if kind == "regime":
        return "已知 %s 天 / 预热 %s 天；超额最好 %s %s；最差 %s %s" % (
            payload.get("known_days", "—"), payload.get("unknown_days", "—"),
            payload.get("best_label") or "—",
            "—" if payload.get("best_excess") is None else "%+.2f%%" % (float(payload["best_excess"]) * 100),
            payload.get("worst_label") or "—",
            "—" if payload.get("worst_excess") is None else "%+.2f%%" % (float(payload["worst_excess"]) * 100))
    if kind == "experiments":
        return "对比 %s 条；最佳 Δ夏普 %s（%s）；最差 Δ夏普 %s（%s）；基线 %s" % (
            payload.get("count", "—"),
            "—" if payload.get("best_delta") is None else "%+.2f" % float(payload["best_delta"]),
            payload.get("best_label") or "—",
            "—" if payload.get("worst_delta") is None else "%+.2f" % float(payload["worst_delta"]),
            payload.get("worst_label") or "—", payload.get("baseline") or "—")
    if kind == "reconcile":
        stats = payload.get("stats") or {}
        return "匹配 %s/%s 笔；数量匹配率 %s%%；加权滑点 %s bp；费用差 %s 元；单边缺失 券商 %s / 模拟 %s" % (
            stats.get("matched_count", "—"), stats.get("broker_count", "—"),
            stats.get("qty_match_pct", "—"),
            "—" if stats.get("weighted_adverse_bps") is None else "%.2f" % float(stats["weighted_adverse_bps"]),
            "—" if stats.get("fee_diff") is None else "%.2f" % float(stats["fee_diff"]),
            stats.get("unmatched_broker", "—"), stats.get("unmatched_simulated", "—"))
    if kind == "alerts":
        events = payload.get("events") or []
        parts = ["启用 %s/%s 条，本次命中 %s 条，历史触发 %s 次" % (
            payload.get("enabled", "—"), payload.get("total", "—"),
            payload.get("hit_count", "—"), payload.get("history_count", "—"))]
        if events:
            parts.append("本次事件：" + "；".join(str(item) for item in events[:3]))
        return "；".join(parts)
    if kind == "preflight":
        blocking = payload.get("blocking") or []
        warnings = payload.get("warnings") or []
        detail = "通过" if payload.get("ok") else "不通过"
        if blocking:
            detail += "；阻断：" + "；".join(str(item) for item in blocking[:3])
        if warnings:
            detail += "；警告：" + "；".join(str(item) for item in warnings[:3])
        return detail + "；行情 %s 根" % payload.get("rows", "—")
    return prompt_evidence.summary_line(record)


def _evidence_block(context: Dict[str, Any]) -> List[str]:
    """V7.6.0: render explicitly saved research evidence for the model."""
    bundle = context.get("prompt_evidence")
    if not isinstance(bundle, dict):
        return []
    clock = research_clock(context.get("as_of"))
    records = [record for record in (bundle.get("records") or []) if isinstance(record, dict)
               and prompt_evidence.available_at_decision(record, clock)]
    if not records:
        return []
    lines: List[str] = [
        "### 【已保存的研究与执行证据】（手动保存，非实时行情）",
        "",
        "> 以下记录来自本工作台 V7.5.0 的 HRP、压力测试、预警、对账、容量、平台、状态归因、实验对比与数据体检。"
        "每条都带保存时间；它们不进入 PIT 数据，也不改变信号、撮合或账本。",
        "",
        "| 类型 | 范围 | 保存时间 | 时效 | 关键结论 |",
        "|---|---|---|---|---|",
    ]
    for record in records:
        if not isinstance(record, dict):
            continue
        kind = str(record.get("kind") or "")
        label = str(record.get("label") or prompt_evidence.label_for(kind))
        symbol = str(record.get("symbol") or "")
        scope = symbol or ("组合/账户" if str(record.get("scope") or "") in ("portfolio", "account") else "全部")
        saved = str(record.get("saved_at") or "—")
        flags = []
        if record.get("stale"):
            age = record.get("age_days")
            flags.append("⚠️ 过期%s" % ("" if age is None else " %.0f 天" % float(age)))
        if record.get("as_of_mismatch"):
            flags.append("⚠️ 另一决策日 %s" % str(record.get("as_of") or "—"))
        freshness = "；".join(flags) or "有效"
        summary = _evidence_detail(record).replace("|", "／").replace("\n", " ")
        lines.append("| %s | %s | %s | %s | %s |" % (label, scope, saved, freshness, summary))
    lines.extend([
        "",
        "**证据引用约束**",
        "",
        "- 引用这些记录时必须同时写明“保存时间”和“保存时点”；不得把它们说成当前实时状态。",
        "- 时效为“过期”或“另一决策日”的记录只能作为历史参考，必须明确说明它可能不适用于当前 as_of。",
        "- 压力测试的情景损失是假设，不是预测；平台分只说明参数邻域质量，不等于样本外通过；容量模型只给量级。",
        "- 证据缺失时写“未保存该证据”，不得用别的标的或别的组合的记录代替。",
        "",
    ])
    return lines


def _market_diagnosis_block(context: Dict[str, Any]) -> List[str]:
    """V7.8.0: carry a whole-market screen snapshot into a single-stock prompt."""
    info = context.get("market_diagnosis")
    if not isinstance(info, dict) or not info:
        return []
    symbol = str(info.get("symbol") or "")
    if not symbol or symbol != str(context.get("symbol") or ""):
        return []
    thresholds = info.get("thresholds") if isinstance(info.get("thresholds"), dict) else {}
    flags = [str(item) for item in (info.get("flags") or []) if str(item)]
    flag_text = {
        "low_sharpe": "夏普不足", "non_positive_return": "收益不为正", "high_drawdown": "回撤超标",
        "thin_trades": "笔数不足", "no_trades": "零成交", "missing_metrics": "指标缺失",
        "extreme_return": "收益极端", "drawdown_scaled": "回撤字段归一", "invalid_symbol": "代码无效",
    }.get
    def _pct_or_missing(value: Any) -> str:
        return "缺失" if value is None else _pct(value)
    def _num_or_missing(value: Any, digits: int = 2) -> str:
        number = _num(value)
        return "缺失" if number is None else ("%." + str(digits) + "f") % number
    lines: List[str] = [
        "### 【全市场诊断带入的候选快照】",
        "",
        "> 来源：全市场诊断页的一次海选筛选，不是实时行情，也不是当前买点。"
        "快照只用于解释“这只票为什么进入研究清单”，不改变 PIT、信号、撮合或账本。",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        "| 候选代码 | %s |" % _cell(symbol),
        "| 海选策略 | %s |" % _cell(info.get("strategy") or "未记录"),
        "| 海选生成时间 | %s |" % _cell(info.get("generated_at") or "未记录"),
        "| 快照指纹 | %s |" % _cell(info.get("fingerprint") or "未记录"),
        "| 本地筛选状态 | %s |" % {"candidate": "候选", "watch": "观察", "reject": "落选"}.get(str(info.get("status") or ""), "未记录"),
        "| 排序分（样本内相对位置） | %s |" % _num_or_missing(info.get("screen_score"), 1),
        "| 区间收益 | %s |" % _pct_or_missing(info.get("total_return")),
        "| 夏普 | %s |" % _num_or_missing(info.get("sharpe"), 2),
        "| 最大回撤 | %s |" % _pct_or_missing(info.get("max_drawdown")),
        "| 成交笔数 | %s |" % _num_or_missing(info.get("trades"), 0),
        "| 全市场正收益占比 | %s |" % _pct_or_missing(info.get("positive_ratio")),
        "| 严格候选 / 有效样本 | %s / %s |" % (_num_or_missing(info.get("candidate_count"), 0), _num_or_missing(info.get("valid"), 0)),
        "| 门槛 | 夏普≥%s，收益>%s，回撤≤%s，笔数≥%s |" % (
            _num_or_missing(thresholds.get("min_sharpe"), 2),
            _pct_or_missing(thresholds.get("min_return")),
            _pct_or_missing(thresholds.get("max_drawdown")),
            _num_or_missing(thresholds.get("min_trades"), 0),
        ),
        "| 标签 | %s |" % (_cell("、".join(flag_text(flag, flag) for flag in flags)) if flags else "无"),
        "",
        "**引用边界**",
        "",
        "- 这是单窗口、同一份历史数据上的候选快照；没有 WFA、PBO/DSR 或真正样本外验证。",
        "- 排序分只是该次海选内的透明百分位排序，不是未来收益预测；候选不等于买入信号。",
        "- 若快照时间与本次决策日不同，只能作为历史线索；当前判断必须以本次 as_of 截断的 PIT 数据和三闸为准。",
        "- 不得因为本块而放宽风控、修改信号、虚构目标价或给出收益承诺。",
        "",
    ]
    return lines


def _alerts_block(context: Dict[str, Any]) -> List[str]:
    """Render live alert state only; the mutable store has no historical rule vintages."""
    if research_clock(context.get("as_of")).historical:
        return []
    state = context.get("alerts")
    if not isinstance(state, dict):
        return []
    symbol = str(context.get("symbol") or "")
    rules = [item for item in (state.get("rules") or []) if isinstance(item, dict)]
    history = [item for item in (state.get("history") or []) if isinstance(item, dict)]
    mine_rules = [item for item in rules if str(item.get("symbol") or "") == symbol]
    mine_events = [item for item in history if str(item.get("symbol") or "") == symbol]
    enabled = [item for item in mine_rules if item.get("enabled", True)]
    lines: List[str] = [
        "### 【本地预警规则与触发记录】",
        "",
        "> 规则由用户在本机手动设置，只有点“立即评估”才会用本地日线检查；不推送、不下单、不起后台线程。",
        "",
        "- 全部规则：%d 条（启用 %d 条，历史触发 %d 条）。本标的规则：%d 条（启用 %d 条），本标的触发记录：%d 条。"
        % (len(rules), sum(1 for item in rules if item.get("enabled", True)),
           len(history), len(mine_rules), len(enabled), len(mine_events)),
    ]
    if state.get("error"):
        lines.append("- 预警状态读取失败：%s；本节按暂缺处理。" % str(state.get("error")))
    if not mine_rules:
        lines.append("- 本标的尚未设置预警规则。没有规则不等于风险低，也不代表已经检查过。")
    else:
        lines.append("")
        lines.append("| 条件 | 启用 | 冷却（小时） | 上次触发 | 备注 |")
        lines.append("|---|---|---|---|---|")
        for item in mine_rules:
            lines.append(
                "| %s | %s | %.1f | %s | %s |"
                % (
                    _cell(alerts.describe(item)),
                    "是" if item.get("enabled", True) else "否",
                    float(item.get("cooldown_minutes") or 0) / 60.0,
                    _cell(item.get("last_triggered") or "从未"),
                    _cell(item.get("note") or "—"),
                )
            )
    if mine_events:
        lines.append("")
        lines.append("**最近触发（最多 5 条，时间来自本地评估时点）**")
        lines.append("")
        lines.append("| 时间 | 条件 | 实际值 | 说明 |")
        lines.append("|---|---|---:|---|")
        for event in mine_events[-5:][::-1]:
            lines.append(
                "| %s | %s | %s | %s |"
                % (
                    _cell(event.get("at") or "—"),
                    _cell(event.get("label") or event.get("kind") or "—"),
                    _fixed(event.get("observed"), 2),
                    _cell(event.get("message") or "—"),
                )
            )
    elif mine_rules:
        lines.append("- 本标的规则尚未触发；只能说明当前值没有越过你设定的阈值，不等于安全。")
    lines.extend([
        "",
        "**预警引用约束**",
        "",
        "- 预警只覆盖单票价格、涨跌幅、量比与 60 日回撤，不覆盖基本面、流动性与组合相关性。",
        "- 未触发或被停用不得写成“风险可控”；没有规则时写“未设置预警规则”，不得推断风险低。",
        "- 触发记录是本地手动评估的结果，不是实时行情，也不是止损或下单指令；引用时必须带评估时间。",
        "",
    ])
    return lines


def _dual_strategy_block(context: Dict[str, Any]) -> List[str]:
    dual = context.get("dual_strategy")
    dual = dual if isinstance(dual, dict) else {}
    items = dual.get("strategies") or []
    lines: List[str] = [
        "### 【双策略成绩单对比】（点击 AI 诊断后自动回测）",
        "",
        "- 两腿后台自动回测，共用同一 PIT data_ref、成本与撮合口径；只用于路由的相对强弱判断。",
        "",
    ]
    if not items:
        lines.append(
            "**双策略回测：数据缺失。** 本次未提供均值回归与动量突破的静默回测结果，"
            "不得编造任何总收益、最大回撤、夏普或胜率。"
        )
        lines.append("")
        return lines
    lines.append("| 策略 | 总收益 | 最大回撤 | 夏普比率 | 胜率 | 交易笔数 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for item in items:
        label = str(item.get("label") or item.get("key") or "策略")
        metrics = item.get("metrics") or {}
        if not item.get("ok"):
            lines.append("| %s | 数据缺失 | 数据缺失 | 数据缺失 | 数据缺失 | 数据缺失 |" % _cell(label))
            continue
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                _cell(label),
                _signed_pct(metrics.get("total_return")),
                _pct(metrics.get("max_drawdown")),
                _fixed(metrics.get("sharpe"), 3),
                _pct(metrics.get("win_rate")),
                _cell(metrics.get("trades")),
            )
        )
    lines.append("")
    window = dual.get("window") or {}
    if window.get("first") or window.get("last"):
        lines.append(
            "- 回测窗口：%s ~ %s（%s 根日线，PIT none 未复权）。"
            % (
                _cell(window.get("first") or "缺失"),
                _cell(window.get("last") or "缺失"),
                _cell(window.get("bars") or "缺失"),
            )
        )
    lines.append("- 口径：%s" % DUAL_STRATEGY_NOTE)
    for item in items:
        if item.get("ok"):
            continue
        lines.append(
            "- %s 回测失败：%s"
            % (_cell(item.get("label")), _cell(item.get("error") or "未知原因"))
        )
    lines.append("")
    return lines

def _research_query(ctx: Dict[str, Any]) -> str:
    """Free-text query for the report index: strategy wording plus sector context."""
    bits = []
    for key in ("strategy", "strategy_label", "industry", "sector", "name"):
        value = ctx.get(key)
        if isinstance(value, dict):
            value = value.get("label") or value.get("type") or ""
        if value:
            bits.append(str(value))
    bits.append("择时 动量 均值回归 布林 RSI ADX 过拟合 因子")
    return " ".join(bits)


def build_prompt(context: Dict[str, Any]) -> str:
    """Render the complete Markdown prompt. Pure string assembly."""
    ctx = dict(context or {})
    clock = research_clock(ctx.get("as_of"))
    ctx["macro"] = _eligible_macro(ctx.get("macro"), clock)
    ctx["intel"] = _eligible_intel(ctx.get("intel"), clock)
    ctx["stock"] = _eligible_stock(ctx.get("stock"), clock)
    ctx["financial_deep"] = _eligible_deep_financial(ctx.get("financial_deep"), clock)
    ctx["capital_flow"] = _eligible_capital(ctx.get("capital_flow"), clock)
    ctx["hsgt"] = _eligible_connect(ctx.get("hsgt"), clock)
    ctx["etf"] = etf_intel.historical_context(ctx.get("etf"), ctx.get("as_of"), clock=clock,
                                             symbol=ctx.get("symbol") or "")
    for key in ("derivatives", "macro_extras", "futures_pressure"):
        ctx[key] = _eligible_macro_snapshot(ctx.get(key), clock)
    symbol = str(ctx.get("symbol") or "")
    if clock.historical:
        ctx["holographic"] = _eligible_holographic(ctx.get("holographic"), symbol, clock)
        ctx["dual_strategy"] = _eligible_dual(ctx.get("dual_strategy"), symbol, clock)
        ctx["market"] = _eligible_market_snapshot(ctx.get("market"), clock)
        ctx["market_missing"] = ctx["market"] is None
        ctx["sector"] = sector_context(symbol, ctx["market"], historical=True)
        if isinstance(ctx.get("position"), dict):
            temp = ((ctx["market"] or {}).get("temperature") or {})
            ctx["position"] = dict(ctx["position"], market_temperature=_num(temp.get("score")),
                                   market_label=temp.get("label"), sector_pct=None, sector_name=None)
        run_evidence = _eligible_research_artifact(ctx.get("backtest"), symbol, clock)
        ctx["backtest"] = run_evidence
        ctx["scan"] = _eligible_research_artifact(ctx.get("scan"), symbol, clock, scan=True)
        ctx["robustness"] = {}
        dd = _historical_drawdown(run_evidence)
        gate = dict(ctx.get("gate3") or {})
        exposure, tolerance = _num(gate.get("exposure")), _num(gate.get("tolerance"))
        projected = dd * exposure if dd is not None and exposure is not None else None
        period = (run_evidence or {}).get("period") or {}
        run_id = (run_evidence or {}).get("run_id") or ""
        gate.update(max_dd=dd, auto_max_dd=dd, dd_is_manual=False, projected=projected,
                    passed=projected is not None and tolerance is not None and projected <= tolerance + 1e-9,
                    sample_first=period.get("first"), sample_last=period.get("last"), sample_bars=period.get("bars"),
                    run_id=run_id, max_dd_source=("历史截止前同标的回测" if dd is not None else "历史回撤证据缺失"))
        ctx["gate3"] = gate
        ctx["account"] = dict(ctx.get("account") or {}, strategy_dd=dd, auto_dd=dd, auto_run=run_id)
        ctx["risk"] = _historical_risk(ctx.get("risk") or {}, dd, exposure, tolerance)
        ctx["dd_note"] = "" if dd is not None else "历史截止前可用的同标的回撤证据缺失，第三闸不通过。"
    name = str(ctx.get("name") or "")
    account = ctx.get("account") or {}
    price = ctx.get("price") or {}
    indicators = ctx.get("indicators") or {}
    gate3 = ctx.get("gate3") or {}
    decision = ctx.get("risk") or {}
    run = ctx.get("backtest")
    scan = ctx.get("scan")
    market = ctx.get("market")
    sector = ctx.get("sector") or {}
    position = ctx.get("position") or None
    position_mode = bool(position) and str(
        ctx.get("diagnosis_mode") or ctx.get("mode") or ("position" if position else "scan")
    ).lower() == "position"
    dd_note = str(ctx.get("dd_note") or "").strip()
    intel = ctx.get("intel") or None
    has_intel = isinstance(intel, dict) and bool(intel)
    is_etf = _is_etf_context(ctx)
    warnings = list(ctx.get("warnings") or [])
    robustness = _context_robustness(ctx)
    _scan_rows = (scan.get("rows") if isinstance(scan, dict) else None) or []
    scan_cells = len(_scan_rows)

    lines: List[str] = [DISCLAIMER_BLOCK, ""]
    lines.append("# 量化策略 AI 诊断请求")
    lines.append("")
    lines.append(
        "> 本地生成：%s ｜ Prompt 版本：%s ｜ 全程 dry-run（不接券商、不下单、不调模型 API）。"
        % (_iso_now(), PROMPT_VERSION)
    )
    lines.append("> 【计算口径】：基于未复权（none）价格，除权日可能有缺口。")
    lines.append(_time_alignment_note(ctx))
    lines.append(data_quality.summary_line(ctx))
    lines.append("")
    # V6.13.1: regime/routing moved to Section 3; macro blocks moved to Section 4.
    lines.extend(_identity_task_block(ctx))
    lines.append("### 【AI 角色设定】")
    lines.append("")
    if has_intel:
        lines.append(V5_POSITION_ROLE if position else V5_ROLE)
        # V7.4.0: the V5 role is shorter; the WFA/PBO hard constraints must
        # still reach the model (audit finding: they were dropped when intel).
        lines.append(ROLE_V7_CONSTRAINTS)
    else:
        lines.append(POSITION_ROLE if position else ROLE)
    lines.append("")
    lines.append(ACCRUAL_MARGIN_NOTE)
    if is_etf:
        lines.append("")
        lines.append(ETF_SYSTEM_BRANCH)
    lines.append("")
    if is_etf:
        lines.append(
            "请以指数投研模式分析其跟踪指数的估值分位与技术趋势、宏观与大宗商品映射、"
            "折溢价率与资金流向，评估当前是否具备配置价值。"
            "不得因缺少个股利润表、股东户数或限售解禁而判定“数据缺失、无法诊断”。"
        )
    else:
        lines.append(
            "请结合【宏观与外围环境】【宏观周期】判断系统性风险是否足以抵消个股买点（是则给“放弃/观望”）；"
            "结合【期货市场信号】中基差的边际方向与机构净持仓，判断压制在缓解还是加剧；"
            "结合【成本端传导】评估毛利率压力与供应链风险；"
            + ("仅依据截止前已提供的国内信用、美联储利率和外部事件证据作判断。"
               if clock.historical else
               "把国内宽/紧信用、美联储利率边际，结合【地缘政治动态研判】中你检索到的地缘事件纳入判断。")
            + "缺失数据一律写“数据缺失”，不得编造。"
        )
    lines.append("")
    lines.append("### 【风控与资金门槛硬约束】")
    lines.append("")
    lines.append(_HISTORICAL_MARKET_STATE_CONSTRAINT if clock.historical else MARKET_STATE_CONSTRAINT)
    lines.append("")
    if position is None:
        lines.append(MIN_LOT_CONSTRAINT)
        lines.append("")
    lines.append("### 【策略稳健性与样本外硬约束】")
    lines.append("")
    lines.append("**参数稳健性硬约束**")
    lines.append("")
    lines.append(
        "请结合【参数稳健性统计】，判断该策略是真正的稳健平原，还是过拟合的孤岛。"
        "如果中位数夏普极低或正收益占比不足 50%，请直接给出‘策略不可用’的结论，不要盲目乐观。"
    )
    lines.append("")
    lines.append(WALK_FORWARD_CONSTRAINT)
    lines.append("")
    lines.append("### 【输出格式与目标价约束】")
    lines.append("")
    lines.append("**输出格式硬约束**：返回报告时，第一行必须原样输出：")
    lines.append("")
    lines.append(DISCLAIMER_BLOCK)
    lines.append("")
    if position is not None:
        lines.append(
            "**持仓模式决策约束**：最终结论只能从“继续持有 / 逢高减仓 / 立即止损”三选一，"
            "不得新增其他评级。"
        )
    else:
        lines.append(
            "**空仓/研究模式决策约束**：必须明确回答当前是否值得买入；最终结论只能从"
            "“强烈买入 / 观望 / 放弃”三选一，不得新增其他评级。"
        )
    lines.append("")
    lines.append(
        "**目标价与评级约束**：不得输出、复述或换算任何外部研报的目标价；"
        "不得给出收益承诺；评级只使用上述三档。"
    )
    lines.append("")
    lines.extend(_external_retrieval_block(ctx))
    lines.extend(_evidence_block(ctx))
    lines.extend(_market_diagnosis_block(ctx))
    lines.extend(_alerts_block(ctx))
    lines.append("## 【Section 3：市场状态标签与策略路由】")
    lines.append("")
    lines.extend(market_regime.prompt_block())
    lines.extend(lab_context.prompt_block(str(ctx.get("symbol") or "")))
    lines.extend(_dual_strategy_block(ctx))
    # V7.4.0: the conclusions are generated from the same numbers, not left to
    # the model to summarise (audit finding: the prompt carried data, no verdict).
    lines.extend(backtest_brief.prompt_block(ctx))
    lines.extend(_macro_block(ctx))
    lines.extend(_macro_cycle_block(ctx))
    lines.extend(_derivatives_block(ctx))
    lines.append("## 【计算口径声明】")
    lines.append("")
    lines.append("- 决策日指标严格基于 as_of 截断的 none（未复权）日线缓存；不拿 qfq 回填，不使用 as_of 之后的数据。")
    lines.append("- 布林带 20 日：SMA20 与标准差 STD20 使用 ddof=0；上轨 = SMA20 + 2σ，下轨 = SMA20 - 2σ。")
    lines.append("- RSI(14) 使用 Wilder 平滑；ATR(14) 为最近 14 个真实波幅（TR）的简单均值，与风控模块保持一致。")
    lines.append("- 买入信号采用“基础层 + 过滤层”串联判定；任一层不通过则当日不得买入：")
    lines.append("- " + SIGNAL_LAYER_BASE)
    lines.append("- " + SIGNAL_LAYER_TREND)
    lines.append("- " + SIGNAL_LAYER_VOLUME)
    run_spec: Dict[str, Any] = {}
    if isinstance(run, dict):
        run_params = run.get("parameters") or {}
        run_spec = run_params.get("strategy_spec") or run.get("strategy") or {}
    if isinstance(run_spec, dict) and run_spec:
        lines.append(
            "- 当前回测入场过滤开关：趋势过滤=%s；量能确认=%s。"
            % (
                "开启" if run_spec.get("use_trend_filter") else "关闭",
                "开启" if run_spec.get("use_volume_confirm") else "关闭",
            )
        )
    lines.append("")
    lines.append("")
    lines.append("## 【数据面板】")
    lines.append("")
    lines.extend(_market_state_block(ctx))
    if is_etf:
        lines.append("**【资产类型】：ETF (交易型开放式指数基金)**")
        lines.append("")
    lines.append("#### 多因子基本面得分（本地缓存，非实时抓取）")
    lines.append("")
    lines.append("- " + _fundamental_score_line(symbol))
    lines.append("")
    lines.append("### 1. 基础与风控")
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---|")
    lines.append("| 标的 | %s · %s |" % (_cell(symbol), _cell(name)))
    lines.append("| 决策日 as_of | %s |" % _cell(ctx.get("as_of")))
    lines.append("| 数据日（最后一根 bar） | %s |" % _cell(price.get("date")))
    lines.append("| 最新价 | %s |" % _fixed(price.get("close"), 3))
    lines.append("| ATR(14)（风控用） | %s |" % _fixed(price.get("atr14"), 4))
    lines.append("| 总资金 / 账户总资产 | %s 元 |" % _money(account.get("capital")))
    if position_mode:
        pos = position or {}
        lines.append("| 当前持仓股数 | %s 股 |" % _cell(pos.get("shares")))
        lines.append("| 当前持仓市值 | %s 元 |" % _money(pos.get("market_value")))
        lines.append("| 总资产仓位占比 | %s |" % _pct(pos.get("weight"), 4))
        lines.append("| 持仓成本价 | %s |" % _fixed(pos.get("buy_price"), 4))
    else:
        lines.append("| 系统建议最多可买 | %s 股 |" % _cell(account.get("max_qty")))
        lines.append("| 本次计划股数 | %s 股 |" % _cell(account.get("qty")))
        lines.append("| 计划名义金额 | %s 元 |" % _money(account.get("planned_notional")))
        lines.append("| 本次计划占资金（单笔） | %s |" % _pct(account.get("planned_pct")))
        _cap = _num(account.get("capital"))
        _atr = _num(price.get("atr14"))
        _mult = _num(account.get("stop_mult")) or 2.0
        _risk_budget = (_cap * 0.01) if _cap else None
        _stop_dist = (_atr * _mult) if _atr is not None else None
        _risk_qty = None
        if _risk_budget is not None and _stop_dist and _stop_dist > 0:
            _risk_qty = int(_risk_budget / _stop_dist / 100.0) * 100
        _risk_notional = (_risk_qty * _num(price.get("close"))) if (_risk_qty and _num(price.get("close"))) else None
        lines.append("| 单笔风险预算（总资金 1%%） | %s |" % (
            "缺失" if _risk_budget is None else ("%.2f 元" % _risk_budget)
        ))
        lines.append("| ATR×%.1f 止损距离 | %s |" % (
            _mult,
            "缺失" if _stop_dist is None else ("%.4f 元（%.2f%%）" % (
                _stop_dist, (_stop_dist / _num(price.get("close")) * 100.0) if _num(price.get("close")) else 0.0
            )),
        ))
        lines.append("| 按 1%% 风险预算反推最多可买 | %s 股 |" % (
            "缺失" if _risk_qty is None else _risk_qty
        ))
        lines.append("| 按上述股数占用资金 | %s |" % (
            "缺失" if not _risk_notional or not _cap else _pct(_risk_notional / _cap)
        ))
        lines.append("| 最紧约束 | %s |" % _cell(
            BINDING_LABELS.get(str(account.get("binding")), account.get("binding") or "—")
        ))
    lines.append("")

    if position:
        lines.extend(_position_block(position))

    lines.append("#### 三闸风控预检")
    lines.append("")
    lines.append("| 闸门 | 上限 | 当前值 | 结果 | 具体原因 |")
    lines.append("|---|---:|---:|---|---|")
    for chk in decision.get("checks") or []:
        gate = str(chk.get("gate") or "")
        lines.append(
            "| %s | %s | %s | **%s** | %s |"
            % (
                _cell(GATE_LABELS.get(gate, gate)),
                _gate_value(gate, chk.get("limit")),
                _gate_value(gate, chk.get("value")),
                "PASS" if chk.get("passed") else "BLOCK",
                _cell(chk.get("detail")),
            )
        )
    lines.append("")
    verdict = str(decision.get("verdict") or "缺失")
    lines.append("**三闸结论：%s。**" % verdict)
    if decision.get("suggestions"):
        lines.append("")
        for item in decision.get("suggestions") or []:
            lines.append("- 调整建议：%s" % _cell(item))
    lines.append("")

    max_dd = _num(gate3.get("max_dd"))
    if max_dd is None:
        max_dd = _num(account.get("strategy_dd"))
    exposure = _num(gate3.get("exposure"))
    if exposure is None:
        exposure = _num(account.get("invested_pct"))
    tolerance = _num(gate3.get("tolerance"))
    if tolerance is None:
        tolerance = _num(account.get("total_loss"))
    if not clock.historical and max_dd is None:
        max_dd = 0.0
    exposure = 0.0 if exposure is None else exposure
    tolerance = 0.0 if tolerance is None else tolerance
    suggested_qty = gate3.get("suggested_qty")
    if suggested_qty in (None, ""):
        suggested_qty = account.get("max_qty")
    try:
        suggested_qty = int(suggested_qty) if suggested_qty is not None else None
    except (TypeError, ValueError):
        suggested_qty = None
    suggested_notional = _num(gate3.get("suggested_notional"))
    if suggested_notional is None and suggested_qty and _num(price.get("close")):
        suggested_notional = suggested_qty * _num(price.get("close"))
    projected = _num(gate3.get("projected"))
    if projected is None and max_dd is not None:
        projected = max_dd * exposure
    gate3_passed = projected is not None and projected <= tolerance + 1e-9
    if gate3.get("passed") is not None:
        gate3_passed = bool(gate3.get("passed"))
    if position is None and (
        gate3.get("is_affordable") is False or suggested_qty == 0
    ):
        lines.append("")
        lines.append("> " + INSUFFICIENT_CAPITAL_MESSAGE)
        min_lot_notional = _num(gate3.get("min_lot_notional"))
        if min_lot_notional:
            lines.append("> 一手所需资金约 %s 元。" % _money(min_lot_notional))
        lines.append("")
    sample_first = gate3.get("sample_first")
    sample_last = gate3.get("sample_last")
    sample_bars = gate3.get("sample_bars")
    sample_run = gate3.get("run_id")
    if sample_first and sample_last:
        sample_text = "%s 至 %s" % (sample_first, sample_last)
        if sample_bars:
            sample_text += "（%s 根 bar）" % sample_bars
        if sample_run:
            sample_text += "，run_id=%s" % sample_run
    else:
        sample_text = "未知（同标的回测记录缺失；max_dd 为输入假设，不能当作历史事实）"

    plan_pct = _num(account.get("planned_pct"))
    if sample_first and sample_last:
        dd_basis = "基于历史回测真实 max_dd"
    else:
        dd_basis = "手动输入假设，无同标的回测样本"

    lines.append("#### 第三闸（回撤预算）推导")
    lines.append("")
    lines.append(
        "> 口径说明：先由第一闸（单笔仓位 ≤20%%）与第二闸（ATR×%.1f 止损距离对应的单笔亏损 ≤总资金 1%%）"
        "算出**建议买入股数与名义金额**；第三闸 exposure = 建议买入名义金额 ÷ 账户总资金，"
        "再用该比例 × 策略历史真实 max_dd 得到预期亏损。这里不再假设满仓，也不再由用户手填投入比例。"
        % (_num(account.get("stop_mult")) or 2.0)
    )
    lines.append("")
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---:|")
    auto_max_dd = _num(gate3.get("auto_max_dd"))
    dd_is_manual = bool(gate3.get("dd_is_manual"))
    if dd_is_manual and auto_max_dd is not None:
        lines.append(
            "| 回测真实 max_dd（X%%） / 当前手动设定（Y%%） | 回测真实 %s / 当前手动 %s（判定按手动值） |"
            % (_pct(auto_max_dd, 4), _pct(max_dd, 4))
        )
    else:
        lines.append("| 策略历史最大回撤 (max_dd) | %s（%s） |" % (_pct(max_dd, 4), dd_basis))
    if suggested_qty is not None:
        unit_price = _num(price.get("close"))
        if unit_price and suggested_notional is not None:
            buy_text = "%s 股 × %s 元 = %s 元" % (suggested_qty, _fixed(unit_price, 3), _money(suggested_notional))
        else:
            buy_text = "%s 股" % suggested_qty
    else:
        buy_text = "缺失（三闸未给出建议股数）"
    lines.append("| 第一二闸建议买入名义金额 | %s |" % _cell(buy_text))
    lines.append("| 建议买入资金占比（exposure） | %s（= 建议买入名义金额 ÷ 总资金） |" % _pct(exposure, 4))
    lines.append("| 本次计划买入名义金额占比 | %s（用户计划，仅作对照；不用于第三闸） |" % _pct(plan_pct, 4))
    lines.append(
        "| 第三闸预期最大亏损 | **%s**（max_dd %s × exposure %s） |"
        % (_pct(projected, 4), _pct(max_dd, 4), _pct(exposure, 4))
    )
    lines.append("| 你设定的可容忍总亏损 | %s |" % _pct(tolerance, 4))
    if projected is None:
        lines.append("| 判定结果 | 🔴 **BLOCK**（历史可用回撤证据缺失） |")
    elif gate3_passed:
        lines.append("| 判定结果 | ✅ **PASS**（%s ≤ %s） |" % (_pct(projected, 4), _pct(tolerance, 4)))
        lines.append("| 结论 | ✅ **预期最大亏损 ≤ 容忍度，判定 PASS** |")
    else:
        lines.append("| 判定结果 | 🔴 **BLOCK**（%s > %s） |" % (_pct(projected, 4), _pct(tolerance, 4)))
        lines.append("| 结论 | 🔴 **预期最大亏损 > 容忍度，判定 BLOCK** |")
    lines.append("| max_dd 样本区间 | %s |" % _cell(sample_text))
    lines.append("| max_dd 来源 | %s |" % _cell(gate3.get("max_dd_source") or "缺失"))
    if dd_note:
        lines.append("| max_dd 诊断说明 | ⚠️ %s |" % _cell(dd_note))
    lines.append("")
    lines.append(
        "**第三闸口径核对**：第一二闸建议买入资金占比 %s，结合历史最大回撤 %s，"
        "计算预期亏损 %s，对比容忍度 %s，判定为 %s。"
        % (
            _pct(exposure, 4),
            _pct(max_dd, 4),
            _pct(projected, 4),
            _pct(tolerance, 4),
            "PASS" if gate3_passed else "BLOCK",
        )
    )
    lines.append("")
    if projected is None:
        lines.append("**第三闸判定：BLOCK。** 历史可用回撤证据缺失，禁止进入执行环节。")
    elif gate3_passed:
        lines.append(
            "**第三闸判定：PASS。** 预期最大亏损 %s ≤ 容忍度 %s。"
            % (_pct(projected, 4), _pct(tolerance, 4))
        )
    else:
        lines.append(
            "**第三闸判定：BLOCK。** 预期最大亏损 %s > 容忍度 %s，判定 BLOCK；"
            "禁止进入执行环节。"
            % (_pct(projected, 4), _pct(tolerance, 4))
        )
    lines.append("")

    lines.append("### 2. 决策日指标快照（none 未复权，as_of 截断）")
    lines.append("")
    bb_ok = bool(indicators.get("bb_available"))
    rsi_ok = bool(indicators.get("rsi_available"))
    atr_ok = bool(indicators.get("atr_available"))
    bb_window = int(indicators.get("bb_window") or 20)
    bb_k = _num(indicators.get("bb_k")) or 2.0
    rsi_window = int(indicators.get("rsi_window") or 14)
    atr_window = int(indicators.get("atr_window") or 14)
    rows_n = indicators.get("rows")
    bb_missing = "数据不足无法计算（需 %d 根，当前 %s 根）" % (bb_window, rows_n or 0)
    rsi_missing = "数据不足无法计算（需 %d 根，当前 %s 根）" % (rsi_window + 1, rows_n or 0)
    atr_missing = "数据不足无法计算（需 %d 根，当前 %s 根）" % (atr_window + 1, rows_n or 0)
    lines.append("| 指标 | 数值 | 说明 |")
    lines.append("|---|---:|---|")
    lines.append("| 数据日 | %s | 最后一根可用 bar，严格不越过 as_of |" % _cell(indicators.get("date") or price.get("date")))
    lines.append("| 收盘价 | %s | none 未复权收盘 |" % _fixed(indicators.get("close"), 4))
    lines.append("| SMA20 | %s | 20 日简单移动平均 |" % (_fixed(indicators.get("sma20"), 4) if bb_ok else bb_missing))
    lines.append("| STD20 | %s | 20 日标准差，ddof=0 |" % (_fixed(indicators.get("std20"), 4) if bb_ok else bb_missing))
    lines.append("| 布林上轨 | %s | SMA20 + %.2fσ |" % ((_fixed(indicators.get("upper"), 4) if bb_ok else bb_missing), bb_k))
    lines.append("| 布林下轨 | %s | SMA20 - %.2fσ |" % ((_fixed(indicators.get("lower"), 4) if bb_ok else bb_missing), bb_k))
    dev = _num(indicators.get("deviation_pct"))
    lines.append("| 偏离度 | %s | (收盘价 - 下轨) / 下轨 × 100%% |" % (
        _pct_points(dev) if (bb_ok and dev is not None) else bb_missing
    ))
    lines.append("| RSI(14) | %s | Wilder 平滑 |" % (_fixed(indicators.get("rsi14"), 2) if rsi_ok else rsi_missing))
    lines.append("| ATR(14) | %s | 最近 14 个 TR 的简单均值 |" % (_fixed(indicators.get("atr14"), 4) if atr_ok else atr_missing))
    signal = str(indicators.get("signal") or "【无法判定】")
    lines.append("| 信号判定 | **%s** | 收盘 < 下轨 且 RSI < 30 才触发买入 |" % _cell(signal))
    lines.append("| 未触发原因 / 缺少条件 | %s | 逐项对照，不省略 |" % _cell(indicators.get("signal_reason") or "缺失"))
    lines.append("| 数据量 | %s 根 | as_of 之前全部 bar |" % _cell(rows_n))
    lines.append("| 复权方式 | none（未复权） | 除权日可能有缺口 |")
    lines.append("| 下一根 bar / 成交价 | %s | 仅提示入场条件，不是成交回报 |" % _cell(indicators.get("next_bar_note") or "缺失"))
    lines.append("")
    lines.append("**指标说明**：偏离度 = (收盘价 - 下轨) / 下轨 × 100%%；布林带使用 %d 日、±%.2fσ；RSI 使用 %d 日；ATR 使用 %d 日。" % (
        bb_window, bb_k, rsi_window, atr_window
    ))
    lines.append("")

    lines.append("### 3. 回测表现")
    lines.append("")
    if isinstance(run, dict) and run:
        metrics = run.get("metrics") or {}
        params = run.get("parameters") or {}
        spec = params.get("strategy_spec") or {}
        lines.append("| 指标 | 数值 |")
        lines.append("|---|---:|")
        lines.append("| 总收益 | %s |" % _signed_pct(metrics.get("total_return")))
        lines.append("| 年化收益 | %s |" % _signed_pct(metrics.get("annual_return")))
        lines.append("| 最大回撤 | %s |" % _pct(metrics.get("max_drawdown")))
        lines.append("| 夏普比率 | %s |" % _fixed(metrics.get("sharpe"), 3))
        lines.append("| 胜率 | %s |" % _pct(metrics.get("win_rate")))
        lines.append("| 交易次数 | %s |" % _cell(metrics.get("trades")))
        lines.append("| 完整回合 | %s |" % _cell(metrics.get("round_trips")))
        lines.append("| 在场时间占比 | %s |" % _pct(metrics.get("exposure")))
        lines.append("")
        lines.extend(_strategy_death_lines(run, scan))
        lines.append("| 口径 | 数值 |")
        lines.append("|---|---|")
        lines.append("| run_id | %s |" % _cell(run.get("run_id")))
        lines.append("| 回测区间 | %s |" % _cell(run.get("period")))
        lines.append("| data_ref | %s |" % _cell(run.get("data_ref")))
        lines.append("| 数据哈希 | %s |" % _cell(run.get("data_sha")))
        cost_bps = _num(params.get("cost_bps"))
        fee_label = _as_text(params.get("fee_model_label") or params.get("model_label"))
        if cost_bps is None and fee_label:
            lines.append("| 成本模型 | %s（fee_model） |" % _cell(fee_label))
        else:
            lines.append("| 单边成本 | %s bps |" % _fixed(cost_bps, 2))
        lines.append("| T+1 | %s |" % ("是" if params.get("t_plus_1") else "否"))
        lines.append("| 一字板过滤 | %s |" % ("是" if params.get("limit_filter") else "否"))
        lines.append("| 初始资金 | %s 元 |" % _money(params.get("initial_cash")))
        lines.append("| 仓位比例 | %s |" % _pct(params.get("position_pct")))
        lines.append("")
        lines.append("**策略参数**")
        lines.append("")
        lines.append("    " + _json_text(spec).replace("\n", "\n    "))
        lines.append("[Prompt Text Only] 以下为未来扩展占位（不是 JSON，禁止 json.loads 解析）：")
        lines.append("    exit_strategy: \"batch_take_profit\"")
        lines.append("    _exit_strategy_comment: \"预留：未来将叠加ADX多策略切换与分批退出逻辑\"")
        lines.append("")
        lines.append("**策略参数的 7:3 样本外表现（Top3）**")
        lines.append("")
        lines.extend(_walk_forward_strategy_lines(scan))
        lines.append("")
        attribution = run.get("drawdown_attribution") or {}
        peak = _day_text(attribution.get("peak_date"))
        trough = _day_text(attribution.get("trough_date"))
        recovery = _day_text(attribution.get("recovery_date"))
        dd_pct = _num(attribution.get("drawdown_pct"))
        losers = attribution.get("top_losers") or []
        lines.append("### 3.1 最大回撤归因（来自回测引擎逐 bar 权益曲线）")
        lines.append("")
        if peak and trough:
            recover_text = recovery if recovery else "尚未恢复（回测结束时仍低于前高）"
            lines.append("**历史最大回撤发生于 %s 至 %s，回撤幅度 %s；恢复日：%s。**" % (
                _month_cn(peak), _month_cn(trough), _pct(dd_pct if dd_pct is not None else metrics.get("max_drawdown")), recover_text
            ))
        else:
            lines.append("**该回测记录未保存回撤峰谷日期（缺失）；不得臆造日期。**")
        lines.append("")
        lines.append("| 项目 | 数值 |")
        lines.append("|---|---|")
        lines.append("| 峰值日 | %s |" % (peak or "缺失"))
        lines.append("| 谷底日 | %s |" % (trough or "缺失"))
        lines.append("| 恢复日 | %s |" % (recovery or "尚未恢复"))
        lines.append("| 回撤幅度 | %s |" % _pct(dd_pct if dd_pct is not None else metrics.get("max_drawdown"), 4))
        lines.append("| 峰值权益 | %s 元 |" % _money(attribution.get("peak_equity")))
        lines.append("| 谷底权益 | %s 元 |" % _money(attribution.get("trough_equity")))
        lines.append("")
        if losers:
            total_loss = 0.0
            for row in losers:
                loss = _num(row.get("pnl"))
                if loss is not None:
                    total_loss += loss
            lines.append(
                "**历史最大回撤（%s 至 %s）主要由 %d 笔交易贡献（Top3 合计已实现亏损 %s 元）。**"
                % (
                    _month_cn(peak) if peak else "缺失",
                    _month_cn(trough) if trough else "缺失",
                    len(losers),
                    _money(total_loss),
                )
            )
            lines.append("")
            lines.append("| 排名 | 买入日 | 卖出日 | 买入价 | 卖出价 | 股数 | 亏损比例 | 亏损额(元) | 触发原因 |")
            lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
            for idx, row in enumerate(losers, 1):
                reason = row.get("reason")
                reason_text = {
                    "trailing_stop": "移动止损触发",
                    "signal_exit": "策略信号出场",
                }.get(str(reason), str(reason or "缺失"))
                lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    idx,
                    _cell(row.get("buy_date") or "缺失"),
                    _cell(row.get("sell_date") or "缺失"),
                    _fixed(row.get("buy_price"), 4),
                    _fixed(row.get("sell_price"), 4),
                    _cell(row.get("qty")),
                    _pct(row.get("return_pct"), 4),
                    _money(row.get("pnl")),
                    reason_text,
                ))
        else:
            lines.append("未提取到已实现亏损的完整回合（缺失）；不得据此编造亏损交易。")
    else:
        lines.append("未找到同标的回测记录（缺失）。")
    lines.append("")

    lines.append("### 4. 板块归属与大盘环境（严格匹配 as_of）")
    lines.append("")
    industry = sector.get("industry")
    display_sector = (
        sector.get("display_sector") or sector.get("market_sector") or industry
        or "综合行业"
    )
    lines.append("| 项目 | 数值 |")
    lines.append("|---|---|")
    lines.append("| 所属板块（展示口径） | %s |" % _cell(display_sector))
    sector_mapped = sector.get("sector_mapped")
    if sector_mapped is None:
        sector_mapped = bool(
            display_sector
            and not sector.get("sector_missing")
            and display_sector not in {"综合行业", "未分类"}
        )
    sector_pct_missing = str(sector.get("sector_pct_missing") or "").strip()
    if not sector_pct_missing:
        sector_pct_missing = (
            SECTOR_PCT_MISSING_MAPPED
            if sector_mapped else SECTOR_PCT_MISSING_UNMAPPED
        )
    if industry:
        lines.append("| 行业归属 | %s |" % _cell(industry))
        lines.append("| 行业映射来源 | %s |" % _cell(sector.get("industry_source") or "config/symbol_sector.json"))
        if sector.get("market_sector") and sector.get("market_sector") != industry:
            lines.append("| 本地板块口径 | %s |" % _cell(sector.get("market_sector")))
    elif clock.historical:
        lines.append("| 行业归属 | 暂缺：历史行业成分未留档，不以现时行业回填 |")
    else:
        lines.append("| 行业归属 | %s（规则/兜底分类，不臆造具体行业） |" % _cell(display_sector))
        lines.append("| 行业映射来源 | 同花顺行业/本地配置/新浪行业均未命中 → 综合行业；ETF 按代码/名称规则 |")
    if sector.get("is_etf"):
        lines.append("| 资产类型 | ETF（规则分类，不参与个股概念涨停统计） |")
    if isinstance(market, dict) and market:
        temp = market.get("temperature") or {}
        breadth = market.get("breadth") or {}
        sources = market.get("sources") or {}
        median_pct = _num(breadth.get("median_pct"))
        lines.extend(sector_pct_lines(sector, display_sector, sector_pct_missing))
        lines.append("| 快照交易日 | %s |" % _cell(market.get("trade_date")))
        lines.append("| 大盘温度 | %s / 100 |" % _fixed(temp.get("score"), 1))
        lines.append("| 情绪描述 | %s |" % _cell(temp.get("label")))
        lines.append("| 上涨 / 下跌 / 平盘 | %s / %s / %s |" % (
            _cell(breadth.get("up")), _cell(breadth.get("down")), _cell(breadth.get("flat"))
        ))
        lines.append("| 涨幅中位数 | %s |" % (
            _signed_pct(median_pct / 100.0) if median_pct is not None else "缺失"
        ))
        lines.append("| 涨停 / 跌停 | %s / %s |" % (
            _cell(breadth.get("limit_up")), _cell(breadth.get("limit_down"))
        ))
        lines.append("| 数据源 | %s |" % _cell(
            sources.get("breadth_label") or sources.get("breadth")
        ))
        lines.append("")
        if sector.get("top"):
            lines.append("**当日强势行业（本地快照，前 8）**")
            lines.append("")
            lines.append("| 排名 | 行业 | 涨跌幅 | 领涨股 |")
            lines.append("|---:|---|---:|---|")
            for idx, row in enumerate(sector["top"], 1):
                lines.append("| %d | %s | %s | %s |" % (
                    idx,
                    _cell(row.get("name")),
                    _pct_points(row.get("pct")),
                    _cell(row.get("leader")),
                ))
    else:
        lines.append("| 快照交易日 | **当日无本地大盘快照（as_of=%s）** |" % _cell(ctx.get("as_of")))
        lines.extend(sector_pct_lines(sector, display_sector, sector_pct_missing))
        if sector.get("sector_pct_source") == "industry_divergence":
            lines.append("| 大盘环境 | 缺失；板块涨跌幅仅来自行业成分股中位数，未使用其他日期快照 |")
        else:
            lines.append("| 大盘环境 | 缺失；不得使用其他日期快照，不臆造温度或板块涨跌幅 |")
    lines.append("")

    if isinstance(scan, dict) and scan:
        summary = scan.get("summary") or {}
        periods, multipliers, by_cell = _scan_matrices(scan)
        _rows = scan.get("rows") or []
        _cells = len(_rows) if _rows else len(periods) * len(multipliers)
        grid_label = "%d × %d = %d 组" % (len(periods), len(multipliers), _cells)
        lines.append("### 5. 参数稳健性扫描（%s）" % grid_label)
        lines.append("")
        robust = robustness if isinstance(robustness, dict) else {}
        _pos = int(robust.get("positive_cells") or summary.get("positive_cells") or 0)
        _tot = int(robust.get("cells") or summary.get("cells") or _cells or 0)
        _ratio = (_pos / _tot * 100.0) if _tot else 0.0
        _island = "存在明显孤岛" if robust.get("island") else "未发现明显孤岛"
        _structure = robust.get("structure") or summary.get("level") or "缺失"
        lines.append("#### 【参数摘要】")
        lines.append("")
        lines.append(
            "在 %s 参数组中，正收益 %d 组（%.1f%%），年化中位 %s、夏普中位 %s、"
            "最大回撤中位 %s。参数结构判定为「%s」，%s；最佳格与相邻格夏普差 %s。"
            "结论：%s"
            % (
                grid_label, _pos, _ratio,
                _signed_pct(summary.get("median_annual")),
                _fixed(summary.get("median_sharpe"), 3),
                _pct(summary.get("median_max_drawdown")),
                _cell(_structure), _island,
                _fixed(robust.get("island_gap"), 3),
                _sentence(summary.get("verdict") or robust.get("verdict") or "缺失"),
            )
        )
        lines.append("")
        lines.append(
            "> 阅读顺序：先看本摘要判断是否存在稳健平原，再看样本外，最后才查附录明细；"
            "不要把明细里最亮的一格当作可交易结论。"
        )
        lines.append(
            "> 口径提示：参数扫描沿用经典全卖（中轨或 RSI>50 一次清仓），"
            "不叠加 V6.11 的分批止盈/ATR 移动止损；矩阵只证明参数稳健性，"
            "不能等同于本次管理出场回测的收益。"
        )
        lines.append("")
        lines.append("| 项目 | 数值 |")
        lines.append("|---|---|")
        lines.append("| scan_id | %s |" % _cell(scan.get("scan_id")))
        lines.append("| data_ref | %s |" % _cell(scan.get("data_ref")))
        scan_window = scan.get("scan_window") or []
        if isinstance(scan_window, (list, tuple)) and len(scan_window) == 2:
            lines.append("| 扫描窗口 | %s ~ %s（近 3 年 PIT 稳健性窗口，与单次回测窗口独立） |" % (
                _cell(scan_window[0]), _cell(scan_window[1])
            ))
        lines.append("| 组数 | %s |" % _cell(len(scan.get("rows") or [])))
        lines.append("| 正收益组数 | %s / %s |" % (
            _cell(summary.get("positive_cells")), _cell(summary.get("cells"))
        ))
        lines.append("| 年化中位数 | %s |" % _signed_pct(summary.get("median_annual")))
        lines.append("| 夏普中位数 | %s |" % _fixed(summary.get("median_sharpe"), 3))
        lines.append("| 最大回撤中位数 | %s |" % _pct(summary.get("median_max_drawdown")))
        lines.append("| 扫描判定 | %s |" % _cell(summary.get("level")))
        lines.append("| 扫描结论 | %s |" % _cell(summary.get("verdict")))
        lines.append("")
        robust = robustness if isinstance(robustness, dict) else {}
        if robust:
            pos = int(robust.get("positive_cells") or 0)
            total = int(robust.get("cells") or 0)
            ratio = float(robust.get("positive_ratio") or 0.0) * 100.0
            best_cell = robust.get("best_cell") or {}
            best_text = "窗口 %s / %sσ，夏普 %s" % (
                _cell(best_cell.get("bb_window")),
                _fixed(best_cell.get("bb_k"), 2),
                _fixed(best_cell.get("sharpe"), 3),
            )
            lines.append("#### 【参数稳健性统计】")
            lines.append("")
            lines.append("| 指标 | 数值 |")
            lines.append("|---|---|")
            lines.append("| 正收益组合数 | %d / %d（%.1f%%） |" % (pos, total, ratio))
            lines.append("| 中位数夏普 | %s |" % _fixed(robust.get("median_sharpe"), 3))
            lines.append("| 中位数最大回撤 | %s |" % _pct(robust.get("median_max_drawdown")))
            lines.append("| 参数结构判定 | %s |" % _cell(robust.get("structure")))
            lines.append("| 是否存在孤岛 | %s |" % ("是（疑似孤岛）" if robust.get("island") else "否"))
            lines.append("| 最佳参数格 | %s |" % best_text)
            lines.append("| 相邻参数中位夏普 | %s |" % _fixed(robust.get("best_neighbour_median_sharpe"), 3))
            lines.append("| 最佳格与相邻格差值 | %s |" % _fixed(robust.get("island_gap"), 3))
            lines.append("| 稳健性结论 | %s |" % _cell(robust.get("verdict")))
            lines.append("| 是否可用 | %s |" % ("可用" if robust.get("usable") else "策略不可用"))
            lines.append("")
            oos_items = robust.get("out_of_sample_top3") or []
            if oos_items:
                lines.append("**样本外 Top3（7:3 Walk-Forward）**")
                lines.append("")
                lines.append("| 排名 | 布林窗口 | 标准差倍数 | 全周期夏普 | 样本外夏普 | 样本外笔数 | 样本外−样本内 | 切分日 |")
                lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
                for idx, item in enumerate(oos_items, 1):
                    lines.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                        idx,
                        _cell(item.get("bb_window")),
                        _fixed(item.get("bb_k"), 2),
                        _fixed(item.get("in_sample_sharpe"), 3),
                        _fixed(item.get("out_sample_sharpe"), 3),
                        _cell(item.get("out_sample_trades")),
                        _fixed(item.get("decay"), 3),
                        _cell(item.get("split_date") or "缺失"),
                    ))
            else:
                lines.append("**样本外 Top3：未生成（缺失）；不得声称已完成样本外验证。**")
            lines.append("")
        walk = scan.get("walk_forward") or {}
        wf_items = walk.get("items") or []
        weak = sum(1 for row in _rows if row.get("statistical_power") is False)
        lines.append("")
        lines.append("#### 7:3 样本外（Walk-Forward）验证")
        lines.append("")
        if weak:
            lines.append("- 统计力不足（全周期交易次数 < 5 笔）的参数格：%d 个；这些格子不可单独作为参数选择依据。" % weak)
        if wf_items:
            sharpe_text = "、".join(
                "%s 倍 / %s 日：%s" % (
                    _fixed(item.get("bb_k"), 2),
                    _cell(item.get("bb_window")),
                    _fixed(item.get("out_sample_sharpe"), 3),
                )
                for item in wf_items
            )
            lines.append(
                "**推荐的前 %d 组参数（按全周期夏普），样本外夏普分别为 %s。**"
                % (len(wf_items), sharpe_text)
            )
            lines.append("")
            lines.append(
                "| 排名 | 布林窗口 | 标准差倍数 | 全周期夏普 | 切分日 | 样本内夏普 | 样本外夏普 | 样本外−样本内 | 样本内笔数 | 样本外笔数 |"
            )
            lines.append("|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
            lines.append(
                "- 口径：本列 = 样本外夏普 − 样本内夏普；正值=样本外更好，负值=样本外变差。"
            )
            for idx, item in enumerate(wf_items, 1):
                lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    idx,
                    _cell(item.get("bb_window")),
                    _fixed(item.get("bb_k"), 2),
                    _fixed(item.get("full_sharpe"), 3),
                    _cell(item.get("split_date") or "缺失"),
                    _fixed(item.get("in_sample_sharpe"), 3),
                    _fixed(item.get("out_sample_sharpe"), 3),
                    _fixed(item.get("decay"), 3),
                    _cell(item.get("in_sample_trades")),
                    _cell(item.get("out_sample_trades")),
                ))
            decays = [_num(item.get("decay")) for item in wf_items]
            valid = [d for d in decays if d is not None]
            if valid:
                worst = min(valid)
                best = max(valid)
                lines.append("")
                if best < 0:
                    lines.append(
                        "- 样本外−样本内：Top3 全部为负（最差 %s，最好 %s），"
                        "存在明显的样本内乐观偏差；不得把全周期最优格当作可交易结论。"
                        % (_fixed(worst, 3), _fixed(best, 3))
                    )
                else:
                    lines.append(
                        "- 样本外−样本内区间 %s ~ %s（负值代表样本外变差）；"
                        "仍需结合样本外交易次数与单一区间局限判断，不得据此承诺未来收益。"
                        % (_fixed(worst, 3), _fixed(best, 3))
                    )
            lines.append("")
            lines.append("- 口径：%s" % _cell(param_scan.normalise_walk_note(walk.get("note"))))
        else:
            lines.append("- 本次扫描未生成样本外验证（缺失）；不得声称已做样本外检验。")
        lines.append("")
        lines.append("## 【Section 5：边缘附录（防遗忘区）】")
        lines.append("")
        lines.append("> 本区只放极长明细与防遗忘复述；主结论只允许引用前文数据面板与双策略成绩单。")
        lines.append("")
        lines.append("#### 【附录 A：参数扫描明细（非主结论，仅供复核）】")
        lines.append("")
        lines.append("**A.1 年化收益 / 夏普矩阵** 单元格 = 年化收益 / 夏普")
        lines.append("")
        lines.extend(_annual_sharpe_matrix(periods, multipliers, by_cell))
        lines.append("")
        lines.append("**A.2 最大回撤矩阵** 单元格 = 最大回撤")
        lines.append("")
        lines.extend(_matrix(periods, multipliers, by_cell, "max_drawdown", percent=True))
        lines.append("")
        if summary.get("notes"):
            lines.append("")
            for note in summary["notes"]:
                lines.append("- 扫描提示：%s" % _cell(note))
    else:
        lines.append("### 5. 参数稳健性扫描")
        lines.append("")
        timeout_reason = str(ctx.get("scan_error") or "")
        if ctx.get("scan_timeout") or timeout_reason:
            lines.append(
                "**参数扫描未完成：%s。**"
                % _cell(timeout_reason or "扫描超时，仅基于单次回测")
            )
            lines.append("")
            lines.append(
                "**该维度数据暂缺**：未获得参数矩阵，AI 不得声称策略处于稳健平原，"
                "也不得编造孤岛或样本外统计；只能基于单次回测讨论。"
            )
        else:
            lines.append("**该维度数据暂缺**：未运行参数扫描，AI 将无法诊断过拟合风险。")
            lines.append("")
            lines.append("请在“回测”页对同一标的运行“参数稳健性扫描”后重新生成。")
    lines.append("")

    if not any(str(line).startswith("## 【Section 5") for line in lines):
        lines.append("## 【Section 5：边缘附录（防遗忘区）】")
        lines.append("")
        lines.append("> 本次未生成 400 组参数明细；附录仅保留文末的防遗忘复述。")
        lines.append("")

    lines.append("#### 【附录 B：研报参考库（未验证）】")
    lines.append("")
    lines.extend(research_library.prompt_block(_research_query(ctx)))
    lines.append("")
    if is_etf:
        lines.extend(_etf_block(ctx))
    else:
        if has_intel:
            lines.extend(_intel_block(ctx))
        else:
            fallback_intel = _intel_block(ctx)
            if fallback_intel:
                lines.extend(fallback_intel)
            else:
                lines.append("### 6. 六维市场情报（官方 API，非 PIT 回测数据）")
                lines.append("")
                lines.append("**该维度数据暂缺**：未获取六维市场情报（官方 API 未接入或抓取失败）；不得用模型记忆补齐。")
                lines.append("")

        lines.extend(_holographic_block(ctx))

    lines.extend(_financial_deep_block(ctx))

    lines.append("## 【诊断指令】")
    lines.append("")
    lines.append("请严格按以下顺序执行，不得跳步：")
    lines.append("")
    if position:
        lines.append(
            "1. **持仓技术位置与成本安全垫**：先明确回答当前处于什么技术位置（收盘价相对"
            "布林下轨/中轨、RSI 高低、偏离度），再结合持仓成本、浮动盈亏比例、当前止损价、"
            "距止损空间、ATR、三闸 PASS/BLOCK 与历史回撤，判断这笔已有持仓的风险是否还可承受。"
            "若已 BREACHED 或三闸有 BLOCK，先指出触发项与超限幅度，再给处理动作。"
        )
    else:
        lines.append(
            "1. **技术位置与入场性价比**：先明确回答当前处于什么技术位置（收盘价相对"
            "布林下轨/中轨、RSI 高低、偏离度），再结合 ATR、三闸 PASS/BLOCK、计划仓位"
            "与历史回撤，判断当前价位和仓位是否值得承担风险。若三闸有 BLOCK，先指出"
            "是哪一闸、超限多少，再判断是否还有讨论价值。"
        )
    lines.append(
        "2. **分析参数矩阵**：观察 %s 组年化、夏普、最大回撤的空间分布，明确回答"
        "是“过拟合孤岛”（只有一两个参数赚钱、周围大面积亏损或高回撤）还是"
        "“稳健平原”（相邻参数连续为正、指标平滑）。必须点名具体的窗口和标准差"
        "倍数，不能只看最优格；同时检查最短窗口是否交易次数过少、最长窗口"
        "是否只是少交易导致的假稳健。"
        % (scan_cells or "全部参数")
    )
    if position:
        lines.append(
            "3. **给出持仓决策**：结合持仓成本、浮动盈亏、距止损空间、技术形态、"
            "板块环境与大盘温度，从 **%s** 中三选一，" % POSITION_DECISIONS
            + "明确写出理由、触发条件与最需要继续观察的一个变量。"
            "不得使用“因人而异”“仅供参考”等模糊表述。"
        )
    else:
        final_choices = V5_DECISIONS if has_intel else "坚决放弃 / 耐心观望 / 可极轻仓试错"
        lines.append(
            "3. **给出最终结论**：结合最大回撤、风控状态、大盘温度、板块强弱"
            + ("、六维市场情报" if has_intel else "")
            + "，从 **%s** 中三选一，明确写出理由与" % final_choices
            + "最需要继续验证的一个变量。不得使用“因人而异”“仅供参考”等模糊表述。"
        )
    lines.append(
        "4. **【宏观与新闻催化分析】**：必须单列【宏观与新闻催化分析】小节，按 宏观 / 行业政策 / 新闻舆情 三部分展开；"
        + ("证据不足时标记数据缺失，不强求条数。" if clock.historical else
           "按日期倒序列出 3–5 条带日期的催化事件，每条注明来源与传导路径；只写“无重大新闻”“消息面平静”视为未完成检索。")
        + "再结合上述技术指标，给出综合立体判断：这些催化因素对当前技术"
        "信号是强化还是冲突。"
        + ("第 6 节已提供官方六维情报时，必须引用其中的封板率、龙虎榜净买、"
           "概念强度、估值财务与新闻标题，不得用模型记忆替代文件内数字。"
           if has_intel else "")
        + ("历史复盘不联网；仅引用决策截止前已经可知的证据，不编造。" if clock.historical else
           "本节已授权你联网检索（见 Section 2 与【地缘政治动态研判】）：先检索再写；"
           "检索不到的具体事件、日期、数字、政策文件名一律写“数据缺失（未检索到公开来源）”并注明检索词与时间窗，"
           "不得编造新闻标题或时间点，也不得因为本地没有注入新闻就整节省略。")
    )
    lines.append("")
    if is_etf:
        lines.append(ETF_DIAGNOSTIC_INSTRUCTION)
    else:
        lines.append(V67_HOLOGRAPHIC_INSTRUCTION)
    lines.append("")
    lines.append("**追加约束**：")
    lines.append(
        "- 只用本文件数字，缺失写“数据缺失”；不得编造新闻标题、日期或政策文件；"
        "回测内样本 ≠ 未来收益，不得给收益承诺或目标价。"
    )
    rating_allowed = (
        "“继续持有 / 逢高减仓 / 立即止损”" if position is not None
        else "“强烈买入 / 观望 / 放弃”"
    )
    lines.append(
        "- 目标价隔离：AI 不得输出、复述或换算任何外部研报的目标价；最终结论只允许"
        + rating_allowed + "，不得新增其他评级。"
    )
    lines.append("- 参数扫描是单标的、单区间、日线研究，样本外无效，必须主动指出。")
    lines.append("- 宏观与新闻可基于模型知识，但须标注不确定性、不得编造。")
    lines.append("- 本任务不产生订单、不接实盘，不要建议任何自动下单动作。")
    _has_enum = bool(
        isinstance(intel, dict)
        and (
            intel.get("errors")
            or (intel.get("stock") or {}).get("sector_status") in ("API_FAILED", "SECTOR_EMPTY")
            or (intel.get("stock") or {}).get("dragon_status") in ("API_FAILED", "API_NO_PERMISSION")
            or (intel.get("stock") or {}).get("financial_absolute", {}).get("deducted_net_profit_status") == "NOT_PROVIDED"
        )
    )
    if _has_enum:
        lines.append(
            "- 情报缺失防守规则：当某项接口返回 API_FAILED / API_NO_PERMISSION / SECTOR_EMPTY / NOT_PROVIDED 时，"
            "只能降低该项的置信度并列出可执行的替代核查项（如查公告、查交易所披露）；"
            "严禁仅因单项缺失就把最终结论写成“无限期观望 / 无法判断”。必须在给定选项中明确选一个，并注明置信度与需要补查的具体项。"
        )
    lines.append("")

    lines.append("## 【数据口径与已知限制】")
    lines.append("")
    if scan_cells and int(scan_cells) > 1:
        lines.append(
            "- PIT / 指标 / 撮合口径见【计算口径声明】，此处不重复；%d 组参数扫描复用同一 data_ref，"
            "不是 %d 次独立样本。" % (int(scan_cells), int(scan_cells))
        )
    else:
        lines.append("- PIT / 指标 / 撮合口径见【计算口径声明】，此处不重复；参数扫描若存在，各组复用同一 data_ref，不是独立样本。")
    lines.append("- 大盘温度与板块涨跌幅来自本地保存的盘后快照；只读取与 as_of 日期完全匹配的文件。")
    lines.append("- 板块归属：同花顺行业→本地 config/symbol_sector.json→新浪行业→综合行业；ETF 按名称/代码规则归入宽基/行业/跨境/避险/金融/其他ETF。绝不空白，也不臆造精确行业；无热门概念时写“其他/无热门概念”。")
    if warnings:
        lines.append("")
        for warning in warnings:
            lines.append("- ⚠️ %s" % _cell(warning))
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "请直接给出诊断报告，先结论后论证。篇幅由证据量决定，不设字数上限："
        "每个结论都要能被上面的数字复现（写明口径与出处，必要时列出反证与失效条件），"
        "宁可多写，也不得为压缩篇幅省略关键证据、合并不同口径，或把“未检验”写成“通过”。"
    )
    lines.append("")
    lines.append("## 【强制回答约束】")
    lines.append("")
    lines.append("**第一行硬约束**：返回报告时，第一行必须原样输出：%s" % DISCLAIMER)
    lines.append("")
    if position:
        lines.append(
            "1. 该股已持仓，不要反问是否买入，也不承诺未来收益；摊开浮动盈亏与距止损空间，"
            "再从‘%s’中三选一并写出触发条件。" % POSITION_DECISIONS
        )
    else:
        final_choices = V5_DECISIONS if has_intel else "坚决放弃/耐心观望/可极轻仓试错"
        lines.append(
            "1. 无样本外未来数据，不得承诺收益；必须回答当前技术位置、是否满足入场条件、"
            "不满足时要等什么具体指标，再给出（%s）。" % final_choices
        )
        if has_intel:
            lines.append(
                "3. 必须引用第 6 节数字明确回答：情绪配合度（6.1）、资金认可度（6.2 龙虎榜）、"
                "板块共振（6.3 概念强度）与潜在利空（6.5 异动/新闻），不得空泛表述。"
            )
    lines.append(
        ("4. " if has_intel else "2. ")
        + "报告必须包含独立的 **【宏观与新闻催化分析】** 小节（宏观 / 行业政策 / 新闻舆情，"
        "并判断与技术信号是强化还是冲突）；"
        + ("历史复盘不联网，只用准入证据，不得编造。" if clock.historical else
           "本节允许联网检索，查不到来源的写“数据缺失（未检索到公开来源）”，不得编造，也不得留空。")
    )
    lines.append("")
    lines.append("## 【数据边界声明】")
    lines.append("")
    lines.append("注意：关于‘下一根 bar 成交价’和‘样本外未来数据’，属于决策时点未知的未来数据，本系统无法提供。请基于给定的指标快照，直接给出挂单条件（如：若明日开盘价低于XX则买入），不要索要尚未发生的数据。")
    lines.append("")
    text = "\n".join(lines)
    if position_mode:
        start_marker = "#### 三闸风控预检"
        end_marker = "### 2. 决策日指标快照"
        start_idx = text.find(start_marker)
        end_idx = text.find(end_marker, start_idx + 1) if start_idx >= 0 else -1
        if start_idx >= 0 and end_idx >= 0:
            hold_block = _position_risk_section(
                position or {}, gate3, account, price, str(ctx.get("dd_note") or "")
            )
            text = text[:start_idx] + hold_block + "\n" + text[end_idx:]
    return text


def prompt_filename(context: Dict[str, Any]) -> str:
    symbol = str((context or {}).get("symbol") or "unknown")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return "ai_prompt_%s_%s.md" % (symbol, stamp)


def export_prompt(
    context: Dict[str, Any],
    *,
    directory: Optional[Path] = None,
    text: Optional[str] = None,
) -> Path:
    """Write the Markdown to reports/ai_prompts atomically; returns the path."""
    target = Path(directory) if directory is not None else PROMPT_DIR
    target.mkdir(parents=True, exist_ok=True)
    body = text if text is not None else build_prompt(context)
    path = target / prompt_filename(context)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    return path
