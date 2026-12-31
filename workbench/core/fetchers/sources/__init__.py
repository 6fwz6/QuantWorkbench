# -*- coding: utf-8 -*-
"""Concrete source adapters for the multi-source data layer."""
from .tencent import TencentFetcher
from .sina import SinaFetcher
from .baostock_source import BaostockFetcher
from .akshare_source import AkshareFetcher

__all__ = ["TencentFetcher", "SinaFetcher", "BaostockFetcher", "AkshareFetcher"]
