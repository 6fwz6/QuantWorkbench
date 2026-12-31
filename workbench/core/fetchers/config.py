# -*- coding: utf-8 -*-
"""Read config/data_sources.yaml with safe defaults and validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "config" / "data_sources.yaml"
DEFAULT_TIMEOUT = 5.0
KNOWN_SOURCES = {
    "hithink", "etfdatahub", "tencent", "sina", "baostock", "akshare",
    "sohu", "eastmoney",
}

_DEFAULTS: Dict[str, Any] = {
    "version": 1,
    "daily": [
        {"name": "hithink", "enabled": True, "timeout_seconds": 8},
        {"name": "etfdatahub", "enabled": True, "timeout_seconds": 15},
        # A cold import makes several date slices under one deadline.
        {"name": "tencent", "enabled": True, "timeout_seconds": 20},
        {"name": "sina", "enabled": True, "timeout_seconds": 5},
        {"name": "baostock", "enabled": True, "timeout_seconds": 5},
        {"name": "akshare", "enabled": True, "timeout_seconds": 5},
    ],
    "amount": [
        {"name": "sohu", "enabled": True, "timeout_seconds": 12},
        {"name": "akshare", "enabled": True, "timeout_seconds": 5},
        {"name": "eastmoney", "enabled": True, "timeout_seconds": 5},
    ],
    "industry": [
        {"name": "akshare", "enabled": True, "timeout_seconds": 5},
        {"name": "baostock", "enabled": True, "timeout_seconds": 5},
        {"name": "eastmoney", "enabled": True, "timeout_seconds": 5},
    ],
    "logging": {
        "error_dir": "reports/data_source_errors",
        "health_file": "reports/data_source_health.json",
    },
}


@dataclass(frozen=True)
class SourceConfig:
    name: str
    enabled: bool
    timeout: float


def _as_timeout(value: Any, fallback: float = DEFAULT_TIMEOUT) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    return out if out > 0 else fallback


def _read(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError("无法读取数据源配置 %s：%s" % (path, exc))
    return loaded if isinstance(loaded, dict) else {}


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Return a merged config. A broken file raises; it never silently degrades."""
    target = Path(path) if path is not None else DEFAULT_PATH
    loaded = _read(target)
    merged: Dict[str, Any] = {"version": loaded.get("version", 1)}
    for kind in ("daily", "amount", "industry"):
        raw = loaded.get(kind)
        if not isinstance(raw, list) or not raw:
            raw = _DEFAULTS[kind]
        clean: List[Dict[str, Any]] = []
        seen = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            clean.append({
                "name": name,
                "enabled": bool(item.get("enabled", True)),
                "timeout_seconds": _as_timeout(item.get("timeout_seconds")),
            })
        merged[kind] = clean or _DEFAULTS[kind]
    logging_cfg = loaded.get("logging") if isinstance(loaded.get("logging"), dict) else {}
    merged["logging"] = {
        "error_dir": str(logging_cfg.get("error_dir") or _DEFAULTS["logging"]["error_dir"]),
        "health_file": str(logging_cfg.get("health_file") or _DEFAULTS["logging"]["health_file"]),
    }
    return merged


def ordered_sources(kind: str, path: Optional[Path] = None) -> List[SourceConfig]:
    cfg = load_config(path)
    items = cfg.get(kind) or []
    out: List[SourceConfig] = []
    for item in items:
        if item.get("name") not in KNOWN_SOURCES:
            continue
        out.append(SourceConfig(
            name=str(item["name"]),
            enabled=bool(item.get("enabled", True)),
            timeout=_as_timeout(item.get("timeout_seconds")),
        ))
    return out


def logging_paths(path: Optional[Path] = None) -> tuple[Path, Path]:
    cfg = load_config(path)
    root = DEFAULT_PATH.parent.parent
    error_dir = Path(str(cfg["logging"]["error_dir"]))
    health = Path(str(cfg["logging"]["health_file"]))
    if not error_dir.is_absolute():
        error_dir = root / error_dir
    if not health.is_absolute():
        health = root / health
    return error_dir, health
