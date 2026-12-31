# -*- coding: utf-8 -*-
"""V6.7.2 asset-type router.

The workbench historically treated every six-digit code as a stock.  ETF codes
then triggered individual-stock endpoints (financial statements, shareholder
counts, unlock calendars, stock news) and produced "Unknown thscode" noise in
the AI prompt.

This module is deliberately dependency-free and offline: it only classifies a
symbol from its code prefix / display name and recognises the official API's
"Unknown thscode" error.  It never performs I/O.
"""
from __future__ import annotations

import re
from typing import Any, Dict

# Exchange-traded funds / LOFs.  These prefixes are intentionally broader than
# the strict ETF list because 15/16/50/51/52/56/58 all trade like funds on the
# Shanghai/Shenzhen exchanges.
ETF_CODE_PREFIXES = ("15", "16", "50", "51", "52", "56", "58")

# Ordinary A-share boards: Shenzhen main/ChiNext, Shanghai main/STAR, Beijing,
# and the legacy B-share prefixes.
STOCK_CODE_PREFIXES = (
    "00", "30", "60", "68",
    "43", "83", "87", "88", "92",
    "20", "90",
)

ETF_NAME_HINTS = ("ETF", "交易型开放式指数基金", "交易型开放式指数证券投资基金")
_ETF_NAME_HINTS_UPPER = tuple(x.upper() for x in ETF_NAME_HINTS)

_UNKNOWN_THSCODE_MARKERS = (
    "unknown thscode",
    "unknown ticker",
    "target not found",
    "未知代码",
    "未知标的",
)


def code6(value: Any) -> str:
    """Return the first six digits of *value*, or an empty string."""
    text = str(value or "").strip()
    match = re.search(r"(\d{6})", text)
    return match.group(1) if match else ""


def looks_like_etf_code(symbol: Any) -> bool:
    code = code6(symbol)
    return bool(code) and code.startswith(ETF_CODE_PREFIXES)


def looks_like_stock_code(symbol: Any) -> bool:
    code = code6(symbol)
    return bool(code) and code.startswith(STOCK_CODE_PREFIXES)


def name_looks_like_etf(name: Any) -> bool:
    text = str(name or "").strip().upper()
    return bool(text) and any(hint in text for hint in _ETF_NAME_HINTS_UPPER)


def is_unknown_thscode_error(exc: Any) -> bool:
    """True when *exc* is the official API's Unknown thscode family.

    The API returns HTTP 200 with a JSON code of 1002 for a code it does not
    know.  Client wrappers raise HithinkAPIError with a message such as
    "[hithink] endpoint=... code=1002 message=Unknown thscode: 510050.SH".
    """
    if exc is None:
        return False
    code = getattr(exc, "code", None)
    if code in (1002, "1002"):
        return True
    text = str(exc or "").lower()
    return any(marker in text for marker in _UNKNOWN_THSCODE_MARKERS)


def resolve(symbol: Any, name: Any = "") -> Dict[str, Any]:
    """Classify *symbol* without network access.

    asset_type is one of "etf" / "stock" / "unknown".  A name hint is only
    consulted when the code prefix is not conclusive, so a stock whose name
    contains an ETF-like word is not accidentally re-routed.
    """
    code = code6(symbol)
    text = str(name or "").strip()
    if not code:
        return {
            "symbol": str(symbol or ""),
            "name": text,
            "asset_type": "unknown",
            "is_etf": False,
            "known": False,
            "reason": "代码不是 6 位数字，无法判定资产类型",
            "source": "unresolved",
        }
    if code.startswith(ETF_CODE_PREFIXES):
        return {
            "symbol": code,
            "name": text,
            "asset_type": "etf",
            "is_etf": True,
            "known": True,
            "reason": "代码前缀 %s 属于 ETF/LOF 号段" % code[:2],
            "source": "code_prefix",
        }
    if code.startswith(STOCK_CODE_PREFIXES):
        if name_looks_like_etf(text):
            return {
                "symbol": code,
                "name": text,
                "asset_type": "etf",
                "is_etf": True,
                "known": True,
                "reason": "名称含 ETF/交易型开放式指数基金：%s" % text,
                "source": "name_hint",
            }
        return {
            "symbol": code,
            "name": text,
            "asset_type": "stock",
            "is_etf": False,
            "known": True,
            "reason": "代码前缀 %s 属于 A 股股票号段" % code[:2],
            "source": "code_prefix",
        }
    if name_looks_like_etf(text):
        return {
            "symbol": code,
            "name": text,
            "asset_type": "etf",
            "is_etf": True,
            "known": True,
            "reason": "名称含 ETF/交易型开放式指数基金：%s" % text,
            "source": "name_hint",
        }
    return {
        "symbol": code,
        "name": text,
        "asset_type": "unknown",
        "is_etf": False,
        "known": False,
        "reason": "代码前缀 %s 既不是已知 A 股号段，也不是 ETF/LOF 号段；需接口探测" % code[:2],
        "source": "unresolved",
    }


def is_etf(symbol: Any, name: Any = "") -> bool:
    return bool(resolve(symbol, name).get("is_etf"))


def etf_index_code(symbol: Any) -> str:
    """Convenience for callers that want the configured tracking index code."""
    try:
        from workbench.core import etf_intel

        return str((etf_intel.tracking_index(symbol) or {}).get("code") or "")
    except Exception:  # noqa: BLE001 - router must never fail the prompt
        return ""
