"""Offline-first stock-name lookup for the full-market radar.

The DuckDB market dump contains codes but no names.  The full-market radar
still has to render a human-readable name column, so this module keeps a tiny
JSON cache and only falls back to one batched Sina quote request for codes that
are not cached yet.  Every failure is non-fatal: the caller keeps the code.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "stock_names.json"
SINA_QUOTE = "https://hq.sinajs.cn/list="
HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QuantWorkbench/5.0",
}
_LINE = re.compile(r'var hq_str_([a-z]{2})(\d{6})="(.*)";?')
_BATCH = 700


def sina_symbol(code: str) -> Optional[str]:
    text = str(code or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    text = text.zfill(6) if text.isdigit() else text
    if len(text) != 6 or not text.isdigit():
        return None
    if text[0] in "659":
        prefix = "sh"
    elif text[0] in "0123":
        prefix = "sz"
    elif text[0] in "48":
        prefix = "bj"
    else:
        return None
    return prefix + text


def parse_names(raw: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in str(raw or "").splitlines():
        match = _LINE.match(line.strip())
        if not match:
            continue
        name = (match.group(3).split(",") or [""])[0].strip()
        if name:
            out[match.group(2)] = name
    return out


def load_cache(path: Optional[Path] = None) -> Dict[str, str]:
    target = Path(path) if path is not None else CACHE_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in payload.items()
        if str(key).isdigit() and str(value).strip()
    }


def save_cache(mapping: Mapping[str, Any], path: Optional[Path] = None) -> None:
    target = Path(path) if path is not None else CACHE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    payload = json.dumps(dict(mapping), ensure_ascii=False, indent=2, sort_keys=True)
    # Windows antivirus / indexer can briefly lock the destination; a short
    # retry keeps the cache save reliable without changing its atomic shape.
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, target)
            return
        except OSError as exc:  # pragma: no cover - timing dependent
            last_error = exc
            time.sleep(0.02 * (attempt + 1))
    if last_error is not None:
        raise last_error


def _fetch(codes: Iterable[str], timeout: float = 8.0) -> Dict[str, str]:
    pairs = []
    for code in codes:
        symbol = sina_symbol(code)
        if symbol:
            pairs.append((str(code).zfill(6)[-6:], symbol))
    out: Dict[str, str] = {}
    for start in range(0, len(pairs), _BATCH):
        chunk = pairs[start:start + _BATCH]
        url = SINA_QUOTE + ",".join(symbol for _, symbol in chunk)
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("gbk", "replace")
        parsed = parse_names(raw)
        for code, _ in chunk:
            if parsed.get(code):
                out[code] = parsed[code]
    return out


def resolve_names(
    codes: Iterable[str],
    *,
    path: Optional[Path] = None,
    fetch: Any = None,
    allow_network: bool = True,
) -> Dict[str, str]:
    """Return code -> name for the requested codes, never raising."""
    wanted = []
    for code in codes or []:
        text = str(code or "").strip()
        if "." in text:
            text = text.split(".", 1)[0]
        text = text.zfill(6) if text.isdigit() else text
        if len(text) == 6 and text.isdigit() and text not in wanted:
            wanted.append(text)
    if not wanted:
        return {}
    cache = load_cache(path)
    names = {code: cache[code] for code in wanted if cache.get(code)}
    missing = [code for code in wanted if code not in names]
    if missing and allow_network:
        try:
            fetched = (fetch or _fetch)(missing)
        except Exception:
            fetched = {}
        if fetched:
            for code, name in fetched.items():
                text = str(code).strip()
                if text in missing and str(name).strip():
                    names[text] = str(name).strip()
            if any(code not in cache for code in names):
                try:
                    merged = dict(cache)
                    merged.update(names)
                    save_cache(merged, path)
                except Exception:
                    pass
    return names
