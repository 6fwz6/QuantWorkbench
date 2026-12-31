# -*- coding: utf-8 -*-
"""Ordered failover pool for daily bars, turnover amount, and industry.

Contract:
    fetch_daily(symbol, start, end, adjust="none") -> (DataFrame, FetchMeta)

The first source that returns real rows wins.  A failing source is recorded in
reports/data_source_errors/YYYY-MM-DD.log and in the health snapshot, and the
next source is tried.  If every source fails, AllSourcesFailed carries each
attempt so the UI can show the complete error log.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Dict, List, Optional, Tuple

import pandas as pd

from . import bounded, health
from .amount import fetch_amount
from .base import (Attempt, DataFetcher, DataSourceError, FetchMeta,
                   SourceTimeout, SOURCE_LABELS, source_label)
from .config import ordered_sources
from .hithink_fetcher import HithinkFetcher, append_snapshot_bar, is_fund_symbol
from .normalize import amount_embedded, first_last, merge_amounts
from .sources.akshare_source import AkshareFetcher
from .sources.baostock_source import BaostockFetcher
from .sources.etfdatahub_source import EtfDataHubFetcher
from .sources.sina import SinaFetcher
from .sources.tencent import TencentFetcher

_FETCHERS: Dict[str, type] = {
    "hithink": HithinkFetcher,
    "etfdatahub": EtfDataHubFetcher,
    "tencent": TencentFetcher,
    "sina": SinaFetcher,
    "baostock": BaostockFetcher,
    "akshare": AkshareFetcher,
}


class AllSourcesFailed(DataSourceError):
    def __init__(self, kind: str, attempts: List[Attempt]):
        self.kind = kind
        self.attempts = list(attempts)
        detail = " | ".join(
            "%s: %s" % (a.label, a.error or ("skipped" if a.skipped else "failed"))
            for a in attempts
        ) or "no enabled source"
        super().__init__(kind, "all sources failed -> " + detail)


def _get_fetcher(name: str) -> DataFetcher:
    cls = _FETCHERS.get(str(name).strip().lower())
    if cls is None:
        raise DataSourceError(name, "unknown daily source")
    return cls()


def _call_timed(fn, timeout: float, source: str):
    """Run one provider call under a hard wall-clock bound."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=max(1.0, float(timeout)))
    except FuturesTimeoutError:
        future.cancel()
        raise SourceTimeout(source, "timed out after %.1fs" % float(timeout))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _price_source(name: str, adjust: str) -> str:
    if name == "hithink":
        return "hithink.historical %s" % ("forward(qfq)" if adjust == "qfq" else "none")
    if name == "etfdatahub":
        return "ETFDataHub.get_etf_k_data none"
    if name == "tencent":
        return "tencent.fqkline qfq" if adjust == "qfq" else "tencent.kline raw"
    if name == "baostock":
        return "baostock.adjustflag=%s" % ("2(qfq)" if adjust == "qfq" else "3(none)")
    if name == "sina":
        return "sina.getKLineData none"
    if name == "akshare":
        return "akshare.hist %s" % ("qfq" if adjust == "qfq" else "none")
    return name


def _coverage_note(name: str, frame: pd.DataFrame, start: str,
                   end: str) -> str:
    first, last = first_last(frame)
    if not first:
        return ""
    start_ts = pd.Timestamp(start)
    if pd.Timestamp(first) > start_ts + pd.Timedelta(days=45):
        if name == "sina":
            reason = "新浪仅返回最近 1023 根，且接口无时间游标"
        elif name == "akshare":
            reason = "AkShare 上游只覆盖到该日期"
        else:
            reason = "该标的上市日或源覆盖起点晚于请求起点"
        return ("请求窗口 %s..%s，%s实际返回 %s..%s；%s，未补齐、未合成。"
                % (start, end, name, first, last, reason))
    return ""


def _fill_from_official_snapshot(frame: pd.DataFrame, symbol: str,
                                   adjust: str, end: str) -> Tuple[pd.DataFrame, str]:
    """Best-effort one-bar splice from the official fund snapshot.

    This is only a completed daily bar from a real source; any mismatch (open
    session, previous close gap, stale frame) leaves the original frame intact.
    """
    if not HithinkFetcher.configured():
        return frame, ""
    try:
        snapshot = HithinkFetcher().fetch_fund_snapshot(symbol, timeout=5.0)
        return append_snapshot_bar(frame, snapshot, adjust=adjust, end=end)
    except Exception:  # noqa: BLE001 - snapshot is an optional complement
        return frame, ""


def fetch_daily(symbol: str, start: str, end: str, adjust: str = "none", *,
                config_path=None,
                require_last: Optional[str] = None,
                require_first: Optional[str] = None,
                snapshot_fill: bool = False) -> Tuple[pd.DataFrame, FetchMeta]:
    """Fetch daily bars, failing over until a source contains require_last.

    V3.0: a provider can return HTTP 200 with a frame that simply stops at the
    previous session (Tencent did this for 510300 on 2026-10-29).  When the
    caller asks for a completed session, that response is not a hit; it is a
    stale miss and the pool must try the next configured source.
    """
    adjust = str(adjust or "none").lower()
    attempts: List[Attempt] = []
    failures: List[str] = []
    enabled = [s for s in ordered_sources("daily", config_path) if s.enabled]
    if not enabled:
        raise AllSourcesFailed("daily", attempts)
    for source in enabled:
        label = source_label(source.name)
        started = time.perf_counter()
        try:
            fetcher = _get_fetcher(source.name)
        except DataSourceError as exc:
            elapsed = int((time.perf_counter() - started) * 1000)
            attempt = Attempt("daily", source.name, label, False, elapsed,
                              symbol=symbol, error=str(exc))
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=False, elapsed_ms=elapsed, symbol=symbol,
                                  error=str(exc))
            failures.append(str(exc))
            continue
        if source.name == "hithink" and not HithinkFetcher.configured():
            attempt = Attempt("daily", source.name, label, False, 0,
                              symbol=symbol, skipped=True,
                              note="未配置官方 API Key，已跳过")
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=False, elapsed_ms=0, symbol=symbol,
                                  skipped=True, error="official API key not configured")
            continue
        if adjust == "qfq" and not fetcher.supports_qfq:
            attempt = Attempt("daily", source.name, label, False, 0,
                              symbol=symbol, skipped=True,
                              note="不支持前复权，已跳过")
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=False, elapsed_ms=0, symbol=symbol,
                                  skipped=True, error="qfq unsupported")
            continue
        if source.name == "etfdatahub" and not is_fund_symbol(symbol):
            attempt = Attempt("daily", source.name, label, False, 0,
                              symbol=symbol, skipped=True,
                              note="仅用于 ETF/LOF，已跳过")
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=False, elapsed_ms=0, symbol=symbol,
                                  skipped=True, error="ETF only")
            continue
        try:
            if source.name in ("akshare", "baostock"):
                frame = bounded.query("daily", source.name, symbol, start=start, end=end,
                                      adjust=adjust, timeout=source.timeout)
            else:
                frame = _call_timed(
                    lambda f=fetcher, s=source: f.fetch_daily(
                        symbol, start, end, adjust=adjust, timeout=s.timeout),
                    source.timeout, source.name,
                )
            elapsed = int((time.perf_counter() - started) * 1000)
            snapshot_note = ""
            if (snapshot_fill and source.name != "hithink" and is_fund_symbol(symbol)
                    and frame is not None and len(frame.index)
                    and pd.Timestamp(frame["date"].max()) < pd.Timestamp(end)):
                frame, snapshot_note = _fill_from_official_snapshot(
                    frame, symbol, adjust, end)
            frame_first = frame_last = ""
            if frame is not None and len(frame.index):
                try:
                    frame_first = pd.Timestamp(frame["date"].min()).strftime("%Y-%m-%d")
                    frame_last = pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d")
                except Exception:  # noqa: BLE001
                    frame_first = frame_last = ""
            if require_last and (not frame_last or frame_last < str(require_last)):
                note = ("返回末根 %s 早于要求的 %s；判为延迟，继续下一源"
                        % (frame_last or "空", require_last))
                attempt = Attempt("daily", source.name, label, False, elapsed,
                                  symbol=symbol, note=note,
                                  error="stale: last=%s require=%s"
                                        % (frame_last or "-", require_last))
                attempts.append(attempt)
                health.record_attempt(kind="daily", source=source.name, label=label,
                                      ok=False, elapsed_ms=elapsed, symbol=symbol,
                                      error=attempt.error)
                failures.append("%s: %s" % (source.name, note))
                continue
            if (require_first and frame_first
                    and pd.Timestamp(frame_first) > pd.Timestamp(require_first) + pd.Timedelta(days=45)):
                note = ("返回首根 %s 晚于本地已有起点 %s；判为历史缩短，继续下一源"
                        % (frame_first, require_first))
                attempt = Attempt("daily", source.name, label, False, elapsed,
                                  symbol=symbol, note=note,
                                  error="short history: first=%s require=%s"
                                        % (frame_first, require_first))
                attempts.append(attempt)
                health.record_attempt(kind="daily", source=source.name, label=label,
                                      ok=False, elapsed_ms=elapsed, symbol=symbol,
                                      error=attempt.error)
                failures.append("%s: %s" % (source.name, note))
                continue
            attempt = Attempt("daily", source.name, label, True, elapsed,
                              symbol=symbol, note="命中" + ("；" + snapshot_note if snapshot_note else ""))
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=True, elapsed_ms=elapsed, symbol=symbol)
            notes: List[str] = []
            if snapshot_note:
                notes.append(snapshot_note)
            coverage = _coverage_note(source.name, frame, start, end)
            if coverage:
                notes.append(coverage)
            meta = FetchMeta(
                source=source.name, source_label=label,
                price_source=_price_source(source.name, adjust),
                price_source_url=fetcher.source_url, adjust=adjust,
                adjusted=(adjust == "qfq"), qfq_equivalent=False,
                amount_embedded=amount_embedded(frame),
                attempts=attempts, notes=notes,
            )
            return frame, meta
        except Exception as exc:  # noqa: BLE001 - failover boundary
            elapsed = int((time.perf_counter() - started) * 1000)
            attempt = Attempt("daily", source.name, label, False, elapsed,
                              symbol=symbol, error=str(exc))
            attempts.append(attempt)
            health.record_attempt(kind="daily", source=source.name, label=label,
                                  ok=False, elapsed_ms=elapsed, symbol=symbol,
                                  error=str(exc))
            failures.append(str(exc))
    raise AllSourcesFailed("daily", attempts)


def attach_amount(prices: pd.DataFrame, meta: FetchMeta, symbol: str,
                 *, config_path=None) -> Tuple[pd.DataFrame, FetchMeta]:
    """Fill a real turnover amount; never estimate a missing date."""
    if amount_embedded(prices):
        meta.amount_embedded = True
        meta.amount_source = "embedded"
        meta.amount_source_label = "K线自带"
        meta.amount_rows_matched = int(len(prices))
        return prices, meta
    enabled = [s for s in ordered_sources("amount", config_path) if s.enabled]
    attempts = meta.attempts
    for source in enabled:
        label = source_label(source.name)
        started = time.perf_counter()
        try:
            amounts = _call_timed(
                lambda s=source: fetch_amount(s.name, symbol,
                                              prices["date"].min().strftime("%Y-%m-%d"),
                                              prices["date"].max().strftime("%Y-%m-%d"),
                                              timeout=s.timeout),
                source.timeout, source.name,
            )
            merged = merge_amounts(prices, amounts, source.name, require_all=True)
            elapsed = int((time.perf_counter() - started) * 1000)
            health.record_attempt(kind="amount", source=source.name, label=label,
                                  ok=True, elapsed_ms=elapsed, symbol=symbol)
            attempts.append(Attempt("amount", source.name, label, True, elapsed,
                                    symbol=symbol, note="成交额命中"))
            meta.amount_embedded = False
            meta.amount_source = source.name
            meta.amount_source_label = label
            meta.amount_rows_matched = int(len(merged))
            return merged, meta
        except Exception as exc:  # noqa: BLE001 - failover boundary
            elapsed = int((time.perf_counter() - started) * 1000)
            attempts.append(Attempt("amount", source.name, label, False, elapsed,
                                    symbol=symbol, error=str(exc)))
            health.record_attempt(kind="amount", source=source.name, label=label,
                                  ok=False, elapsed_ms=elapsed, symbol=symbol,
                                  error=str(exc))
    raise AllSourcesFailed("amount", [a for a in attempts if a.kind == "amount"])


def fetch_with_amount(symbol: str, start: str, end: str, adjust: str = "none", *,
                      config_path=None,
                      require_last: Optional[str] = None,
                      require_first: Optional[str] = None,
                      snapshot_fill: bool = False) -> Tuple[pd.DataFrame, FetchMeta]:
    """Daily bars plus a real amount series, ready for the PIT cache writer."""
    prices, meta = fetch_daily(symbol, start, end, adjust=adjust,
                               config_path=config_path,
                               require_last=require_last,
                               require_first=require_first,
                               snapshot_fill=snapshot_fill)
    return attach_amount(prices, meta, symbol, config_path=config_path)


def source_health() -> Dict[str, object]:
    return health.snapshot()


__all__ = ["AllSourcesFailed", "fetch_daily", "fetch_with_amount",
           "attach_amount", "source_health"]
