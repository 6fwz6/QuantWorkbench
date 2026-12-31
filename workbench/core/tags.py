"""User-facing watchlist tags loaded from config/tags.yaml.

Tags are presentation-only.  They never enter PIT snapshots, backtests or risk
arithmetic; a missing/unknown tag degrades to 未分类 instead of failing a run.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "tags.yaml"
DEFAULT_TAG = "未分类"


class TagConfigError(ValueError):
    """Raised when config/tags.yaml exists but cannot be parsed safely."""


def _normalize_symbol(value: Any) -> str:
    text = str(value).strip()
    if not text:
        raise TagConfigError("tags.yaml 中存在空代码")
    return text.zfill(6) if text.isdigit() else text


@lru_cache(maxsize=8)
def _load_cached(path_text: str, mtime_ns: int) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    del mtime_ns  # part of the cache key only
    path = Path(path_text)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ()
    except yaml.YAMLError as exc:
        raise TagConfigError("config/tags.yaml 解析失败：%s" % exc) from exc
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise TagConfigError("config/tags.yaml 顶层必须是 mapping")
    groups = raw.get("groups")
    if groups is None:
        return ()
    if not isinstance(groups, list):
        raise TagConfigError("config/tags.yaml 的 groups 必须是列表")
    out: List[Tuple[str, Tuple[str, ...]]] = []
    seen: Dict[str, str] = {}
    for idx, item in enumerate(groups):
        if not isinstance(item, dict):
            raise TagConfigError("groups[%d] 必须是 mapping" % idx)
        tag = str(item.get("tag") or "").strip()
        symbols = item.get("symbols")
        if not tag:
            raise TagConfigError("groups[%d] 缺少 tag" % idx)
        if not isinstance(symbols, list) or not symbols:
            raise TagConfigError("分组 %s 的 symbols 必须是非空列表" % tag)
        codes: List[str] = []
        for value in symbols:
            code = _normalize_symbol(value)
            if code in seen:
                raise TagConfigError(
                    "代码 %s 同时出现在 %s 和 %s" % (code, seen[code], tag)
                )
            seen[code] = tag
            codes.append(code)
        out.append((tag, tuple(codes)))
    return tuple(out)


def load_tag_groups(path: Optional[Path] = None) -> List[Tuple[str, List[str]]]:
    """Return [(tag, [symbols])] in config order; missing file -> []."""
    target = Path(path) if path is not None else CONFIG_PATH
    try:
        stat = target.stat()
    except FileNotFoundError:
        return []
    cached = _load_cached(str(target), stat.st_mtime_ns)
    return [(tag, list(codes)) for tag, codes in cached]


def tag_map(path: Optional[Path] = None) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for tag, codes in load_tag_groups(path):
        for code in codes:
            mapping[code] = tag
    return mapping


def group_order(path: Optional[Path] = None) -> Dict[str, int]:
    return {tag: idx for idx, (tag, _codes) in enumerate(load_tag_groups(path))}


def tag_for(symbol: str, path: Optional[Path] = None) -> str:
    return tag_map(path).get(_normalize_symbol(symbol), DEFAULT_TAG)


def format_label(symbol: str, name: str, tag: Optional[str] = None) -> str:
    code = _normalize_symbol(symbol)
    return "[%s] %s · %s" % (tag or DEFAULT_TAG, code, name)


def ordered_universe(
    universe: Sequence[Dict[str, Any]], path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Keep config group order contiguous; unknown symbols go last."""
    order = group_order(path)
    mapping = tag_map(path)
    indexed = list(enumerate(universe))
    indexed.sort(
        key=lambda pair: (
            order.get(mapping.get(str(pair[1].get("symbol")), DEFAULT_TAG), 999),
            pair[0],
        )
    )
    return [item for _idx, item in indexed]


def remove_symbol(symbol: str, path: Optional[Path] = None) -> bool:
    """Remove one code from config/tags.yaml (empty groups are dropped).

    The local cache is intentionally untouched: the symbol disappears from the
    tag-driven pickers but its price history stays available for review.
    """
    target = Path(path) if path is not None else CONFIG_PATH
    code = _normalize_symbol(symbol)
    groups = load_tag_groups(target)
    if not any(code in codes for _tag, codes in groups):
        return False
    payload = {
        "version": 1,
        "groups": [
            {"tag": tag, "symbols": [s for s in codes if s != code]}
            for tag, codes in groups
            if any(s != code for s in codes)
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        "# Quant Workbench 自选股分类\n"
        "# 仅供界面分组展示；不影响 PIT 缓存、回测撮合或风控计算。\n"
        + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    clear_cache()
    return True


def clear_cache() -> None:
    _load_cached.cache_clear()
