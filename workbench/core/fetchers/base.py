# -*- coding: utf-8 -*-
"""Shared contracts for the V2.3 multi-source daily-bar fetchers.

Every concrete fetcher returns the same canonical DataFrame:
    date (datetime64[ns]), open, high, low, close, volume, amount

* volume is in lots (100 shares), as required by the data-source contract.
  The PIT cache adapter multiplies by 100 before writing because the existing
  cache and engine store shares.
* amount is in CNY.  A source that cannot provide amount returns NaN for that
  column; the amount fallback chain fills it and refuses to estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import pandas as pd


SOURCE_LABELS: Dict[str, str] = {
    "tencent": "腾讯",
    "sina": "新浪",
    "baostock": "Baostock",
    "akshare": "AkShare",
    "sohu": "搜狐",
    "eastmoney": "东财",
    "hithink": "官方API",
    "etfdatahub": "ETFDataHub",
}


class DataSourceError(RuntimeError):
    """One source failed; the pool may continue with the next source."""

    def __init__(self, source: str, message: str):
        self.source = str(source)
        super().__init__("[%s] %s" % (self.source, message))


class SourceTimeout(DataSourceError):
    """The source did not answer inside the configured timeout."""


class UnsupportedAdjustment(DataSourceError):
    """The source has no genuine series for the requested adjustment."""


@dataclass
class Attempt:
    kind: str
    source: str
    label: str
    ok: bool
    elapsed_ms: int
    symbol: str = ""
    error: str = ""
    skipped: bool = False
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "source": self.source,
            "label": self.label,
            "ok": bool(self.ok),
            "skipped": bool(self.skipped),
            "elapsed_ms": int(self.elapsed_ms),
            "symbol": self.symbol,
            "error": self.error,
            "note": self.note,
        }


@dataclass
class FetchMeta:
    source: str
    source_label: str
    price_source: str
    price_source_url: str = ""
    adjust: str = "none"
    adjusted: bool = False
    qfq_equivalent: bool = False
    amount_embedded: bool = False
    amount_source: str = ""
    amount_source_label: str = ""
    amount_rows_matched: int = 0
    attempts: List[Attempt] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "source_label": self.source_label,
            "price_source": self.price_source,
            "price_source_url": self.price_source_url,
            "adjust": self.adjust,
            "adjusted": bool(self.adjusted),
            "qfq_equivalent": bool(self.qfq_equivalent),
            "amount_embedded": bool(self.amount_embedded),
            "amount_source": self.amount_source,
            "amount_source_label": self.amount_source_label,
            "amount_rows_matched": int(self.amount_rows_matched),
            "attempts": [a.as_dict() for a in self.attempts],
            "notes": list(self.notes),
        }


class DataFetcher:
    """Minimal interface implemented by every source.

    fetch_daily follows the required three-argument signature; the optional
    adjust keyword keeps true qfq and strict-PIT raw series separate.
    """

    name: str = "base"
    label: str = ""
    supports_raw: Set[str] = {"none"}
    supports_qfq: bool = False
    source_url: str = ""

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 5.0) -> pd.DataFrame:
        raise NotImplementedError


def source_label(name: str) -> str:
    return SOURCE_LABELS.get(str(name), str(name))


def market_prefix(symbol: str) -> str:
    """Return sh/sz for a six-digit A-share/ETF/LOF code."""
    code = str(symbol or "").strip().upper().replace(".SH", "").replace(".SZ", "")
    if code.startswith(("5", "6", "9")) or code.startswith(("11", "13", "18")):
        return "sh"
    return "sz"
