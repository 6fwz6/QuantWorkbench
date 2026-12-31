# -*- coding: utf-8 -*-
"""Multi-source daily data layer (V2.4).

Public entry points:
    pool.fetch_daily(symbol, start, end, adjust="none")
    pool.fetch_with_amount(symbol, start, end, adjust="none")
    industry.lookup_industry(symbol)
    health.snapshot()
"""
from .base import (Attempt, DataFetcher, DataSourceError, FetchMeta,
                   SourceTimeout, UnsupportedAdjustment, source_label)
from .pool import (AllSourcesFailed, attach_amount, fetch_daily,
                   fetch_with_amount, source_health)
from .config import load_config, ordered_sources
from . import hithink_fetcher
from .hithink_fetcher import HithinkFetcher
from .hithink_fetcher import test_connection as hithink_test_connection
from .health import reset_source as health_reset
from .health import snapshot as health_snapshot

__all__ = [
    "Attempt", "DataFetcher", "DataSourceError", "FetchMeta", "SourceTimeout",
    "UnsupportedAdjustment", "source_label", "AllSourcesFailed", "attach_amount",
    "fetch_daily", "fetch_with_amount", "source_health", "load_config",
    "ordered_sources", "health_snapshot", "health_reset", "hithink_fetcher",
    "HithinkFetcher", "hithink_test_connection",
]
