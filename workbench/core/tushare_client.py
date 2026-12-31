# -*- coding: utf-8 -*-
"""Optional Tushare Pro client (read-only, no key ever logged).

Tushare is not a hard dependency: when the package or token is missing every
caller receives a normal "missing" status instead of an exception escaping the
prompt/UI.  The token is read from, in order:

* TUSHARE_TOKEN environment variable,
* config/local_secrets.json -> tushare.token / tushare.api_key.

Only daily research fields are requested.  This module never writes a database
or places an order.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Dict, Optional

from . import local_secrets

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIMEOUT = 20.0
SECTION = "tushare"


class TushareUnavailable(RuntimeError):
    """Tushare package/token/endpoint is unavailable."""


def get_token(path: Optional[Any] = None) -> str:
    env = str(os.environ.get("TUSHARE_TOKEN") or "").strip()
    if env:
        return env
    payload = local_secrets.load(Path(path) if path is not None else None)
    section = payload.get(SECTION)
    if isinstance(section, str):
        return section.strip()
    if isinstance(section, dict):
        for key in ("token", "api_key"):
            value = str(section.get(key) or "").strip()
            if value:
                return value
    return ""


def status(path: Optional[Any] = None) -> Dict[str, Any]:
    token = get_token(path)
    try:
        import tushare  # noqa: F401
        installed = True
        version = str(getattr(tushare, "__version__", "") or "")
    except Exception:  # noqa: BLE001
        installed = False
        version = ""
    return {
        "configured": bool(token),
        "installed": installed,
        "version": version,
        "source": "TUSHARE_TOKEN 环境变量或 config/local_secrets.json",
    }


_PRO: Any = None


def get_pro() -> Any:
    """Return a lazily initialised tushare.pro_api object.

    The token is passed through set_token only in memory.  A missing
    package/token raises TushareUnavailable with a human-readable reason that
    callers turn into a missing-data label.
    """
    global _PRO
    if _PRO is not None:
        return _PRO
    token = get_token()
    if not token:
        raise TushareUnavailable("未配置 Tushare Token")
    try:
        import tushare as ts
    except Exception as exc:  # noqa: BLE001
        raise TushareUnavailable("未安装 tushare（%s）" % type(exc).__name__) from exc
    try:
        ts.set_token(token)
        _PRO = ts.pro_api()
    except Exception as exc:  # noqa: BLE001
        raise TushareUnavailable("Tushare 初始化失败（%s）" % type(exc).__name__) from exc
    return _PRO


def _run_with_timeout(fn: Any, timeout: float) -> Any:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(1.0, float(timeout)))
    except FutureTimeout as exc:
        raise TimeoutError("Tushare %.0f 秒未返回" % timeout) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def query(endpoint: str, timeout: float = DEFAULT_TIMEOUT, **kwargs: Any) -> Any:
    """Run one pro.query call with a wall-clock timeout.

    Returns the upstream pandas DataFrame unchanged; callers own field
    normalisation.  Never catches upstream errors, so callers can classify
    them (permission vs timeout) explicitly.
    """
    pro = get_pro()
    return _run_with_timeout(lambda: pro.query(endpoint, **kwargs), timeout)


__all__ = [
    "TushareUnavailable", "get_token", "status", "get_pro", "query",
    "DEFAULT_TIMEOUT", "SECTION",
]
