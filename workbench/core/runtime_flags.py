# -*- coding: utf-8 -*-
"""Global runtime flags for the Quant Workbench.

The only flag today is `data_source_fallback`:

* `false` (default): prefer the official hithink endpoints where they are
  documented, and fall back to AkShare on any failure.
* `true`: force every external data source to AkShare and show a visible
  banner in the UI.  This is the one-switch rollback path for upstream
  endpoint changes.

The file is intentionally tiny and dependency-light.  Missing files, invalid
YAML or a non-boolean value all resolve to `False` (safe default), never raise;
the page must always render.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:  # PyYAML is a hard dependency of the workbench, but keep import defensive.
    import yaml  # type: ignore
except Exception:  # pragma: no cover - only in a broken install
    yaml = None  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
CONFIG_DIR_PATH = ROOT / "config" / "config.yaml"
FALLBACK_KEY = "data_source_fallback"
FALLBACK_BANNER = "⚠️ 当前为全量回退模式：所有外部数据源强制使用 AkShare（免费源），官方接口暂停。"

_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f", ""}


def _candidate_paths(path: Optional[Path] = None) -> list[Path]:
    if path is not None:
        return [Path(path)]
    out = []
    env = os.environ.get("DSH_QUANT_CONFIG")
    if env:
        out.append(Path(env))
    out.extend([CONFIG_PATH, CONFIG_DIR_PATH])
    return out


def _read_yaml(target: Path) -> Dict[str, Any]:
    if not target.is_file():
        return {}
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return {}
    if yaml is not None:
        try:
            loaded = yaml.safe_load(text)
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            pass
    # Minimal fallback parser: enough for the one flat boolean flag so a
    # missing PyYAML never blocks the rollback switch.
    data: Dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if not key or key.startswith("-"):
            continue
        data[key] = value.strip().strip("'\"")
    return data


def load_global_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Return the merged global config (first existing file wins)."""
    for target in _candidate_paths(path):
        data = _read_yaml(target)
        if data:
            data = dict(data)
            data["_path"] = str(target)
            return data
    return {"_path": ""}


def as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return default


def data_source_fallback(path: Optional[Path] = None) -> bool:
    """True when the operator forced the one-switch AkShare rollback."""
    # An explicit environment variable is useful for drills and CI without
    # editing a tracked file.
    env = os.environ.get("DSH_DATA_SOURCE_FALLBACK")
    if env is not None and str(env).strip() != "":
        return as_bool(env, False)
    cfg = load_global_config(path)
    return as_bool(cfg.get(FALLBACK_KEY), False)


def fallback_config_path(path: Optional[Path] = None) -> str:
    return str(load_global_config(path).get("_path") or "")


def banner_text(path: Optional[Path] = None) -> str:
    return FALLBACK_BANNER if data_source_fallback(path) else ""


__all__ = [
    "ROOT", "CONFIG_PATH", "CONFIG_DIR_PATH", "FALLBACK_KEY", "FALLBACK_BANNER",
    "load_global_config", "as_bool", "data_source_fallback", "fallback_config_path",
    "banner_text",
]
