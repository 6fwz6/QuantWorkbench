# -*- coding: utf-8 -*-
"""Local-only API credentials for optional official data sources.

Security contract:
* the key lives only in config/local_secrets.json on this machine;
* it is never written into source code, logs, reports, cache metadata, or the
  portable ZIP (scripts/build_portable.py has a hard guard);
* the UI only ever reports whether a key exists, never the key itself.
"""
from __future__ import annotations

import json
import os
import stat
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
SECRETS_PATH = ROOT / "config" / "local_secrets.json"

HITHINK_SECTION = "hithink"
LLM_SECTION = "llm"
MAX_KEY_LENGTH = 1024
MAX_BASE_URL_LENGTH = 500
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_MAX_TOKENS = 3000
DEFAULT_LLM_PRICE_INPUT = 0.0
DEFAULT_LLM_PRICE_OUTPUT = 0.0
DEFAULT_LLM_BUDGET = 0.0
MAX_LLM_PRICE = 100000.0
MAX_LLM_BUDGET = 100000.0


def _target(path: Optional[Path] = None) -> Path:
    return Path(path) if path is not None else SECRETS_PATH


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    """Return the stored JSON object; a missing/corrupt file means no secrets."""
    target = _target(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write(payload: Dict[str, Any], path: Optional[Path] = None) -> Path:
    target = _target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, target)
    try:
        os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return target


def _clean_key(api_key: Any) -> str:
    key = str(api_key or "").strip()
    if not key:
        raise ValueError("API Key 不能为空。")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError("API Key 过长。")
    if any(ch.isspace() for ch in key):
        raise ValueError("API Key 中不能包含空白字符。")
    return key


def get_hithink_api_key(path: Optional[Path] = None) -> str:
    section = load(path).get(HITHINK_SECTION)
    if not isinstance(section, dict):
        return ""
    return str(section.get("api_key") or "").strip()


def has_hithink_api_key(path: Optional[Path] = None) -> bool:
    return bool(get_hithink_api_key(path))


def hithink_status(path: Optional[Path] = None) -> Dict[str, Any]:
    """Non-sensitive status for the UI: configured flag plus save timestamp."""
    section = load(path).get(HITHINK_SECTION)
    section = section if isinstance(section, dict) else {}
    return {
        "configured": bool(str(section.get("api_key") or "").strip()),
        "saved_at": str(section.get("saved_at") or ""),
    }


def save_hithink_api_key(api_key: Any, path: Optional[Path] = None) -> Path:
    """Persist the key atomically with owner-only permissions; return the path."""
    key = _clean_key(api_key)
    payload = load(path)
    payload.setdefault("version", 1)
    payload[HITHINK_SECTION] = {"api_key": key, "saved_at": _now()}
    return _write(payload, path)


def clear_hithink_api_key(path: Optional[Path] = None) -> None:
    """Remove the official key; keep any unrelated local secrets intact."""
    target = _target(path)
    payload = load(path)
    payload.pop(HITHINK_SECTION, None)
    if not payload or set(payload) <= {"version"}:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return
    _write(payload, path)


def _safe_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _safe_int(value: Any, default: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return number


def get_llm_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Full local LLM config, including the key. Never pass this to the UI."""
    section = load(path).get(LLM_SECTION)
    section = section if isinstance(section, dict) else {}
    return {
        "provider": str(section.get("provider") or "openai-compatible"),
        "base_url": str(section.get("base_url") or ""),
        "model": str(section.get("model") or ""),
        "api_key": str(section.get("api_key") or "").strip(),
        "temperature": min(max(_safe_float(section.get("temperature"), DEFAULT_LLM_TEMPERATURE), 0.0), 2.0),
        "max_tokens": min(max(_safe_int(section.get("max_tokens"), DEFAULT_LLM_MAX_TOKENS), 128), 8192),
        "price_input_per_m": min(max(_safe_float(section.get("price_input_per_m"), DEFAULT_LLM_PRICE_INPUT), 0.0), MAX_LLM_PRICE),
        "price_output_per_m": min(max(_safe_float(section.get("price_output_per_m"), DEFAULT_LLM_PRICE_OUTPUT), 0.0), MAX_LLM_PRICE),
        "budget_cny": min(max(_safe_float(section.get("budget_cny"), DEFAULT_LLM_BUDGET), 0.0), MAX_LLM_BUDGET),
        "saved_at": str(section.get("saved_at") or ""),
    }


def llm_status(path: Optional[Path] = None) -> Dict[str, Any]:
    """Non-sensitive LLM status for the UI; the key is never returned."""
    cfg = get_llm_config(path)
    return {
        "configured": bool(cfg["api_key"] and cfg["base_url"] and cfg["model"]),
        "has_key": bool(cfg["api_key"]),
        "provider": cfg["provider"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "price_input_per_m": cfg["price_input_per_m"],
        "price_output_per_m": cfg["price_output_per_m"],
        "budget_cny": cfg["budget_cny"],
        "saved_at": cfg["saved_at"],
    }


def save_llm_config(
    *,
    provider: str,
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    price_input_per_m: float = DEFAULT_LLM_PRICE_INPUT,
    price_output_per_m: float = DEFAULT_LLM_PRICE_OUTPUT,
    budget_cny: float = DEFAULT_LLM_BUDGET,
    path: Optional[Path] = None,
) -> Path:
    """Persist an optional LLM config; a blank key preserves the existing one."""
    url = str(base_url or "").strip().rstrip("/")
    if not url or len(url) > MAX_BASE_URL_LENGTH:
        raise ValueError("接口地址不能为空，且长度不能超过 %d。" % MAX_BASE_URL_LENGTH)
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("接口地址必须以 http:// 或 https:// 开头。")
    name = str(model or "").strip()
    if not name:
        raise ValueError("模型名不能为空。")
    existing = get_llm_config(path)
    key = existing["api_key"]
    if api_key is not None and str(api_key).strip():
        key = _clean_key(api_key)
    temp = min(max(_safe_float(temperature, DEFAULT_LLM_TEMPERATURE), 0.0), 2.0)
    limit = min(max(_safe_int(max_tokens, DEFAULT_LLM_MAX_TOKENS), 128), 8192)
    price_in = min(max(_safe_float(price_input_per_m, DEFAULT_LLM_PRICE_INPUT), 0.0), MAX_LLM_PRICE)
    price_out = min(max(_safe_float(price_output_per_m, DEFAULT_LLM_PRICE_OUTPUT), 0.0), MAX_LLM_PRICE)
    budget = min(max(_safe_float(budget_cny, DEFAULT_LLM_BUDGET), 0.0), MAX_LLM_BUDGET)
    payload = load(path)
    payload.setdefault("version", 1)
    payload[LLM_SECTION] = {
        "provider": str(provider or "openai-compatible").strip()[:60] or "openai-compatible",
        "base_url": url,
        "model": name[:200],
        "api_key": key,
        "temperature": temp,
        "max_tokens": limit,
        "price_input_per_m": price_in,
        "price_output_per_m": price_out,
        "budget_cny": budget,
        "saved_at": _now(),
    }
    return _write(payload, path)


def clear_llm_config(path: Optional[Path] = None) -> None:
    """Remove the LLM section and its key; leave the hithink key intact."""
    target = _target(path)
    payload = load(path)
    payload.pop(LLM_SECTION, None)
    if not payload or set(payload) <= {"version"}:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return
    _write(payload, path)


__all__ = [
    "SECRETS_PATH", "HITHINK_SECTION", "LLM_SECTION", "load",
    "get_hithink_api_key", "has_hithink_api_key", "hithink_status",
    "save_hithink_api_key", "clear_hithink_api_key",
    "get_llm_config", "llm_status", "save_llm_config", "clear_llm_config",
]
