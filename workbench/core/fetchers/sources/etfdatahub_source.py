# -*- coding: utf-8 -*-
"""ETFDataHub fallback for exchange-traded funds.

ETFDataHub (PyPI 1.0.0) is an optional third-party wrapper around several free
ETF sources.  Its own API has three limitations that matter here:

* it only serves unadjusted (raw) prices; it must never be presented as qfq;
* its Eastmoney source caps a request at 1000 bars, so this adapter requests
  three-calendar-year windows and merges them;
* the source column and volume unit differ by provider.  Volume is normalized
  to lots by comparing volume * close with the reported turnover.

The adapter is lazy-imported: a missing package is a normal source failure and
the pool continues with Tencent/Sina.  It never estimates a price or amount.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ..base import DataFetcher, DataSourceError, UnsupportedAdjustment
from ..hithink_fetcher import is_fund_symbol
from ..normalize import normalize_frame

SOURCE_NAME = "etfdatahub"
SOURCE_LABEL = "ETFDataHub"
WINDOW_YEARS = 3


def _windows(start: str, end: str) -> List[tuple[str, str]]:
    first = pd.Timestamp(start).normalize()
    last = pd.Timestamp(end).normalize()
    if first > last:
        raise ValueError("start %s is after end %s" % (start, end))
    out: List[tuple[str, str]] = []
    cursor = first
    while cursor <= last:
        stop = min(cursor + pd.DateOffset(years=WINDOW_YEARS) - pd.Timedelta(days=1), last)
        out.append((cursor.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        cursor = stop + pd.Timedelta(days=1)
    return out


def _num(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _normalize_volume(value: Any, close: Any, amount: Any, source: str) -> float:
    volume = _num(value)
    if volume is None or volume < 0:
        return 0.0
    price = _num(close)
    turnover = _num(amount)
    if price and price > 0 and turnover and turnover > 0:
        implied_shares = turnover / price
        if implied_shares > 0:
            shares_error = abs(volume - implied_shares) / implied_shares
            lots_error = abs(volume - implied_shares / 100.0) / implied_shares
            if shares_error <= 0.25 and shares_error < lots_error:
                return volume / 100.0
            if lots_error <= 0.25:
                return volume
    if "新浪" in str(source or ""):
        return volume / 100.0
    return volume


class EtfDataHubFetcher(DataFetcher):
    name = SOURCE_NAME
    label = SOURCE_LABEL
    supports_raw = {"none"}
    supports_qfq = False
    source_url = "https://pypi.org/project/ETFDataHub/"

    def fetch_daily(self, symbol: str, start: str, end: str,
                    adjust: str = "none", timeout: float = 8.0) -> pd.DataFrame:
        adjust = str(adjust or "none").lower()
        if adjust != "none":
            raise UnsupportedAdjustment(SOURCE_NAME, "ETFDataHub 只提供不复权价，不支持 %s" % adjust)
        if not is_fund_symbol(symbol):
            raise UnsupportedAdjustment(SOURCE_NAME, "ETFDataHub 仅用于 ETF/LOF")
        code = str(symbol).strip()[-6:]
        try:
            from ETFDataHub import get_etf_k_data  # type: ignore
        except Exception as exc:  # noqa: BLE001 - optional dependency boundary
            raise DataSourceError(SOURCE_NAME, "未安装或导入失败：%s" % str(exc)[:200])
        frames: List[pd.DataFrame] = []
        errors: List[str] = []
        for seg_start, seg_end in _windows(start, end):
            try:
                raw = get_etf_k_data(
                    code,
                    beg=pd.Timestamp(seg_start).strftime("%Y%m%d"),
                    end=pd.Timestamp(seg_end).strftime("%Y%m%d"),
                    sources=["sina"],
                )
            except Exception as exc:  # noqa: BLE001 - provider boundary
                errors.append("%s..%s %s" % (seg_start, seg_end, str(exc)[:100]))
                continue
            if raw is None or len(raw) == 0:
                errors.append("%s..%s empty" % (seg_start, seg_end))
                continue
            frame = pd.DataFrame({
                "date": pd.to_datetime(raw.get("日期"), errors="coerce"),
                "open": pd.to_numeric(raw.get("开盘"), errors="coerce"),
                "high": pd.to_numeric(raw.get("最高"), errors="coerce"),
                "low": pd.to_numeric(raw.get("最低"), errors="coerce"),
                "close": pd.to_numeric(raw.get("收盘"), errors="coerce"),
                "volume": [
                    _normalize_volume(v, c, a, s)
                    for v, c, a, s in zip(
                        raw.get("成交量", []), raw.get("收盘", []),
                        raw.get("成交额", []), raw.get("数据源", []),
                    )
                ],
            })
            amounts = pd.to_numeric(raw.get("成交额"), errors="coerce")
            frame["amount"] = amounts.where(amounts > 0)
            frames.append(frame)
        if not frames:
            detail = "；".join(errors[:4]) or "no usable window"
            raise DataSourceError(SOURCE_NAME, "ETFDataHub 无可用数据：%s" % detail)
        merged = pd.concat(frames, ignore_index=True)
        return normalize_frame(
            merged, symbol=str(symbol), source=SOURCE_NAME, start=start, end=end
        )
