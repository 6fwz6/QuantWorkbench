# -*- coding: utf-8 -*-
"""Industry classification fallbacks: AkShare -> Baostock -> Eastmoney.

The value returned here is the provider's raw company industry label.  Mapping
to the board-page taxonomy and writing config/symbol_sector.json remain the
job of workbench.core.sector_classifier, which preserves the existing contract.
"""
from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from .base import DataSourceError, SOURCE_LABELS, market_prefix
from . import health
from .config import ordered_sources

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
EM_STOCK = "https://push2.eastmoney.com/api/qt/stock/get?secid={secid}&fields=f57,f58,f127"
_LOCK = threading.Lock()


@dataclass
class IndustryHit:
    industry: str
    source: str
    label: str = ""

    def as_dict(self) -> dict:
        return {"industry": self.industry, "source": self.source, "label": self.label}


def _clean(value: object) -> str:
    text = str(value or "").strip()
    return "" if text in {"", "-", "None", "null", "nan"} else text


def _akshare_industry(symbol: str, timeout: float) -> str:
    try:
        import akshare as ak
    except ImportError as exc:
        raise DataSourceError("akshare", "package not installed: %s" % exc)
    try:
        frame = ak.stock_individual_info_em(symbol=str(symbol).strip()[-6:])
    except Exception as exc:  # noqa: BLE001 - provider boundary
        raise DataSourceError("akshare", "%s: %s" % (type(exc).__name__, str(exc)[:300]))
    if frame is None or len(frame) == 0:
        raise DataSourceError("akshare", "empty individual info")
    rows = []
    if hasattr(frame, "iterrows"):
        for _, row in frame.iterrows():
            rows.append((_clean(row.get("item")), _clean(row.get("value"))))
    for key, value in rows:
        if key in ("行业", "所属行业"):
            if value:
                return value
    raise DataSourceError("akshare", "individual info has no industry row")


def _baostock_industry(symbol: str, timeout: float) -> str:
    try:
        import baostock as bs
    except ImportError as exc:
        raise DataSourceError("baostock", "package not installed: %s" % exc)
    code = "%s.%s" % (market_prefix(symbol), str(symbol).strip()[-6:])
    with _LOCK:
        login = bs.login()
        if getattr(login, "error_code", "0") != "0":
            raise DataSourceError("baostock", "login failed: %s"
                                  % getattr(login, "error_msg", "unknown"))
        try:
            rs = bs.query_stock_industry(code=code)
            if getattr(rs, "error_code", "0") != "0":
                raise DataSourceError("baostock", "query failed: %s"
                                      % getattr(rs, "error_msg", "unknown"))
            fields = list(getattr(rs, "fields", []) or [])
            row = rs.get_row_data() if rs.next() else []
            if not row:
                raise DataSourceError("baostock", "no industry row for %s" % code)
            if "industry" in fields:
                return _clean(row[fields.index("industry")])
            return _clean(row[3] if len(row) > 3 else row[-2])
        finally:
            try:
                bs.logout()
            except Exception:  # noqa: BLE001
                pass


def _eastmoney_industry(symbol: str, timeout: float) -> str:
    code = str(symbol).strip()[-6:]
    secid = ("1." if market_prefix(code) == "sh" else "0.") + code
    request = urllib.request.Request(
        EM_STOCK.format(secid=secid),
        headers={"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"},
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001 - network boundary
        raise DataSourceError("eastmoney", "%s: %s" % (type(exc).__name__, str(exc)[:300]))
    raw = _clean(((payload or {}).get("data") or {}).get("f127"))
    if not raw:
        raise DataSourceError("eastmoney", "no f127 industry")
    return raw


_ADAPTERS = {
    "akshare": _akshare_industry,
    "baostock": _baostock_industry,
    "eastmoney": _eastmoney_industry,
}


def fetch_industry(source: str, symbol: str, timeout: float = 5.0) -> str:
    adapter = _ADAPTERS.get(str(source).strip().lower())
    if adapter is None:
        raise DataSourceError(source or "industry", "unknown industry source")
    key = str(source).strip().lower()
    if key in ("akshare", "baostock"):
        from . import bounded
        return bounded.query("industry", key, symbol, timeout=timeout)
    return adapter(symbol, timeout)


def lookup_industry(symbol: str, *, sources: Optional[List[str]] = None,
                    timeout: float = 5.0) -> IndustryHit:
    """Try the configured industry sources in order; raise when all fail."""
    names = sources or [s.name for s in ordered_sources("industry") if s.enabled]
    errors: List[str] = []
    for name in names:
        try:
            raw = fetch_industry(name, symbol, timeout)
        except DataSourceError as exc:
            errors.append(str(exc))
            health.record_attempt(kind="industry", source=name,
                                  label=SOURCE_LABELS.get(name, name), ok=False,
                                  elapsed_ms=0, symbol=symbol, error=str(exc))
            continue
        health.record_attempt(kind="industry", source=name,
                              label=SOURCE_LABELS.get(name, name), ok=True,
                              elapsed_ms=0, symbol=symbol)
        return IndustryHit(industry=raw, source=name,
                           label=SOURCE_LABELS.get(name, name))
    raise DataSourceError("industry", "all industry sources failed: " + " | ".join(errors))
