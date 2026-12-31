# -*- coding: utf-8 -*-
"""iFinD (EDB) forward-looking adapter — deliberately a safe skeleton.

The local official-API contract bundle documents A-share, fund, futures,
financial-statement, calendar and special-data endpoints, but it does **not**
document an iFinD EDB REST path.  We therefore refuse to guess a URL: the
adapter performs network I/O only when `config/ifind_config.json` explicitly
provides a token URL and an EDB URL.

Public behaviour:
* disabled / missing endpoint -> a structured `not_configured` result, no I/O;
* token refresh is protected by one process-wide `threading.Lock()` so parallel
  callers cannot overwrite a fresh token or stampede the auth endpoint;
* every network/permission/parse failure returns `ok=False` and never raises;
* callers can always fall back to AkShare.

Nothing here is used by the PIT cache, backtest, T+1 matching or order path.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "ifind_config.json"
DEFAULT_TOKEN_PATH = ROOT / "data" / "cache" / "ifind_token.json"
CST = timezone(timedelta(hours=8))
DEFAULT_TIMEOUT = 10.0
TOKEN_SKEW_SECONDS = 60

#: One lock for the whole process.  Tests may replace `_TOKEN_CACHE`/call
#: `clear_token_cache()`, but the lock object itself must stay singleton.
TOKEN_LOCK = threading.Lock()
_TOKEN_CACHE: Dict[str, Any] = {"access_token": "", "expires_at": 0.0, "path": ""}


class IFindError(RuntimeError):
    """Non-fatal iFinD error; callers should degrade to AkShare."""


def _now(now: Optional[datetime] = None) -> datetime:
    value = now or datetime.now(CST)
    if value.tzinfo is None:
        return value.replace(tzinfo=CST)
    return value


def _as_text(value: Any) -> str:
    return str(value or "").strip()


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n", ""}:
        return False
    return default


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else CONFIG_PATH
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        loaded = {}
    if not isinstance(loaded, dict):
        loaded = {}
    out = dict(loaded)
    out.setdefault("enabled", False)
    out.setdefault("username", "")
    out.setdefault("password", "")
    out.setdefault("client_id", "ifind")
    out.setdefault("token_url", "")
    out.setdefault("edb_url", "")
    out.setdefault("timeout_seconds", DEFAULT_TIMEOUT)
    out.setdefault("token_path", str(DEFAULT_TOKEN_PATH))
    out["_path"] = str(target) if target.is_file() else ""
    return out


def _token_path(config: Mapping[str, Any]) -> Path:
    raw = _as_text(config.get("token_path"))
    path = Path(raw) if raw else DEFAULT_TOKEN_PATH
    if not path.is_absolute():
        path = ROOT / path
    return path


def _read_token(path: Path, now: Optional[datetime] = None) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    token = _as_text(payload.get("access_token"))
    expires = _as_float(payload.get("expires_at"))
    if not token or expires is None:
        return {}
    if expires <= _now(now).timestamp() + TOKEN_SKEW_SECONDS:
        return {}
    return {"access_token": token, "expires_at": expires, "path": str(path)}


def _write_token(path: Path, access_token: str, expires_at: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"access_token": str(access_token), "expires_at": float(expires_at)}
    fd, tmp = tempfile.mkstemp(prefix="ifind_token_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def clear_token_cache() -> None:
    with TOKEN_LOCK:
        _TOKEN_CACHE.update({"access_token": "", "expires_at": 0.0, "path": ""})


def _post_form(url: str, form: Mapping[str, Any], headers: Mapping[str, str], timeout: float) -> Dict[str, Any]:
    body = urllib.parse.urlencode({k: v for k, v in form.items() if v is not None}).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise IFindError("iFinD token response is not a JSON object")
    return payload


def refresh_token(
    *,
    config: Optional[Mapping[str, Any]] = None,
    config_path: Optional[Path] = None,
    force: bool = False,
    http_post: Optional[Callable[..., Dict[str, Any]]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Return a cached/fresh token under one process-wide lock.

    The lock covers both the cache re-check and the HTTP call, so N parallel
    callers produce at most one auth request.
    """
    cfg = dict(config) if isinstance(config, Mapping) else load_config(config_path)
    now_dt = _now(now)
    path = _token_path(cfg)
    with TOKEN_LOCK:
        cached = _TOKEN_CACHE.get("access_token")
        expires = float(_TOKEN_CACHE.get("expires_at") or 0.0)
        if cached and expires > now_dt.timestamp() + TOKEN_SKEW_SECONDS and not force:
            return {"ok": True, "access_token": cached, "expires_at": expires, "cached": True}
        disk = _read_token(path, now_dt)
        if disk and not force:
            _TOKEN_CACHE.update(disk)
            return {"ok": True, "access_token": disk["access_token"],
                    "expires_at": disk["expires_at"], "cached": True}
        if not _as_bool(cfg.get("enabled"), False):
            return {"ok": False, "status": "disabled", "reason": "iFinD 未启用（config/ifind_config.json enabled=false）"}
        token_url = _as_text(cfg.get("token_url"))
        if not token_url:
            return {"ok": False, "status": "not_configured",
                    "reason": "未配置 iFinD token_url；不猜路径、不发起请求，直接回退 AkShare"}
        username = _as_text(cfg.get("username"))
        password = _as_text(cfg.get("password"))
        if not username or not password:
            return {"ok": False, "status": "not_configured",
                    "reason": "iFinD 用户名或密码为空；不发起认证，直接回退 AkShare"}
        form = {
            "grant_type": "password",
            "username": username,
            "password": password,
            "client_id": _as_text(cfg.get("client_id")) or "ifind",
        }
        poster = http_post or _post_form
        try:
            payload = poster(
                token_url, form,
                {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                float(cfg.get("timeout_seconds") or DEFAULT_TIMEOUT),
            )
            if not isinstance(payload, dict):
                raise IFindError("token response is not a dict")
            token = _as_text(payload.get("access_token"))
            if not token and isinstance(payload.get("data"), dict):
                token = _as_text(payload["data"].get("access_token"))
            if not token:
                raise IFindError("token response missing access_token")
            expires_in = _as_float(payload.get("expires_in"))
            if expires_in is None and isinstance(payload.get("data"), dict):
                expires_in = _as_float(payload["data"].get("expires_in"))
            expires_at = now_dt.timestamp() + (expires_in or 3600.0)
            _write_token(path, token, expires_at)
            _TOKEN_CACHE.update({"access_token": token, "expires_at": expires_at, "path": str(path)})
            return {"ok": True, "access_token": token, "expires_at": expires_at, "cached": False}
        except Exception as exc:  # noqa: BLE001 - silent degrade is the contract
            return {"ok": False, "status": "auth_failed",
                    "reason": "iFinD Token 刷新失败：%s: %s" % (type(exc).__name__, str(exc)[:180])}


def _as_dates(start_date: Any, end_date: Any) -> tuple[str, str]:
    def one(value: Any, fallback: datetime) -> str:
        text = _as_text(value)
        if not text:
            return fallback.strftime("%Y-%m-%d")
        text = text.replace("/", "-")
        if len(text) == 8 and text.isdigit():
            return "%s-%s-%s" % (text[:4], text[4:6], text[6:])
        return text[:10]

    today = _now()
    return one(start_date, today - timedelta(days=30)), one(end_date, today)


def _get_json(url: str, headers: Mapping[str, str], timeout: float) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise IFindError("iFinD EDB response is not a JSON object")
    return payload


def _rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("item", "items", "rows", "data"):
            raw = data.get(key)
            if isinstance(raw, list):
                return [row for row in raw if isinstance(row, dict)]
    for key in ("item", "items", "rows"):
        raw = payload.get(key)
        if isinstance(raw, list):
            return [row for row in raw if isinstance(row, dict)]
    return []


def fetch_edb_ifind(
    indicators: Any,
    start_date: Any = None,
    end_date: Any = None,
    *,
    config_path: Optional[Path] = None,
    http_get: Optional[Callable[..., Dict[str, Any]]] = None,
    http_post: Optional[Callable[..., Dict[str, Any]]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Fetch iFinD EDB series, or return a structured no-op result.

    The response shape is intentionally tolerant (item/items/rows/data); the
    only hard requirement is an explicitly configured `edb_url`.  All failures
    return `ok=False` so the caller can keep using AkShare.
    """
    cfg = load_config(config_path)
    codes: List[str] = []
    if isinstance(indicators, str):
        raw_codes = indicators.split(",")
    elif isinstance(indicators, Sequence):
        raw_codes = list(indicators)
    else:
        raw_codes = []
    for raw in raw_codes:
        text = _as_text(raw)
        if text and text not in codes:
            codes.append(text)
    if not codes:
        return {"ok": False, "source": "iFinD", "status": "invalid_request",
                "reason": "未提供 EDB 指标代码", "items": [], "count": 0}
    if not _as_bool(cfg.get("enabled"), False):
        return {"ok": False, "source": "iFinD", "status": "disabled",
                "reason": "iFinD 未启用（config/ifind_config.json enabled=false）",
                "items": [], "count": 0}
    edb_url = _as_text(cfg.get("edb_url"))
    if not edb_url:
        return {"ok": False, "source": "iFinD", "status": "not_configured",
                "reason": "未配置 iFinD edb_url；本地契约未提供该路径，不猜、不发请求，回退 AkShare",
                "items": [], "count": 0}
    auth = refresh_token(config=cfg, http_post=http_post, now=now)
    if not auth.get("ok"):
        return {"ok": False, "source": "iFinD", "status": auth.get("status") or "auth_failed",
                "reason": auth.get("reason") or "iFinD 认证失败", "items": [], "count": 0}
    start_text, end_text = _as_dates(start_date, end_date)
    query = urllib.parse.urlencode({
        "indicators": ",".join(codes),
        "start_date": start_text,
        "end_date": end_text,
    })
    url = edb_url + ("&" if "?" in edb_url else "?") + query
    getter = http_get or _get_json
    try:
        payload = getter(
            url,
            {"Authorization": "Bearer %s" % auth["access_token"], "Accept": "application/json"},
            float(cfg.get("timeout_seconds") or DEFAULT_TIMEOUT),
        )
        items: List[Dict[str, Any]] = []
        for raw in _rows(payload):
            code = _as_text(raw.get("indicator_id") or raw.get("indicator") or raw.get("code"))
            value = _as_float(raw.get("value"))
            if not code or value is None:
                continue
            items.append({
                "indicator_id": code,
                "value": value,
                "date": _as_text(raw.get("date") or raw.get("period") or raw.get("date_ms")),
                "source": "iFinD",
            })
        return {"ok": bool(items), "source": "iFinD", "status": "ok" if items else "no_data",
                "reason": "" if items else "iFinD EDB 未返回可解析数据",
                "items": items, "count": len(items), "start_date": start_text,
                "end_date": end_text, "fetched_at": _now(now).isoformat(timespec="seconds")}
    except Exception as exc:  # noqa: BLE001 - silent degrade
        return {"ok": False, "source": "iFinD", "status": "http_error",
                "reason": "iFinD EDB 抓取失败：%s: %s" % (type(exc).__name__, str(exc)[:180]),
                "items": [], "count": 0}


__all__ = [
    "ROOT", "CONFIG_PATH", "DEFAULT_TOKEN_PATH", "TOKEN_LOCK",
    "IFindError", "load_config", "refresh_token", "clear_token_cache",
    "fetch_edb_ifind",
]
