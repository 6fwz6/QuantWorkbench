"""One-shot process for SDKs with process-wide state and no reliable I/O timeout."""
from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .base import DataSourceError, SourceTimeout

_ROOT = Path(__file__).resolve().parents[3]
_SUPPORTED = {"daily": {"akshare", "baostock"}, "industry": {"akshare", "baostock"},
              "amount": {"akshare"}}


def _exchange(request):
    name, wait = request["name"], request["timeout"]
    # These public providers need no account tokens. Pass only the normal OS
    # and network environment. Keep the request off the process command line.
    keys = {"WINDIR", "SYSTEMROOT", "SYSTEMDRIVE", "PATH", "PATHEXT", "COMSPEC",
            "USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
            "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
            "ALL_PROXY", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keys}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-s", "-X", "utf8", "-m", "workbench.core.fetchers.bounded"],
            input=json.dumps(request, allow_nan=False).encode("utf-8"), cwd=_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
            timeout=wait, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        # subprocess.run terminates and waits for this particular child.
        raise SourceTimeout(name, "timed out after %.1fs" % wait) from exc
    except OSError as exc:
        raise DataSourceError(name, "SDK process could not start") from exc
    if proc.returncode or len(proc.stdout) > 16_000_000:
        raise DataSourceError(name, "SDK process failed")
    try:
        message = json.loads(proc.stdout)
    except (ValueError, UnicodeError) as exc:
        raise DataSourceError(name, "invalid SDK response") from exc
    if not isinstance(message, dict) or message.get("ok") is not True:
        reason = message.get("error", "") if isinstance(message, dict) else ""
        raise DataSourceError(name, "SDK unavailable " + str(reason)[:80])
    return message.get("value")


def query(kind, name, symbol, *, timeout, start="", end="", adjust="none"):
    if name not in _SUPPORTED.get(kind, ()):
        raise DataSourceError(name, "unsupported SDK request")
    if not math.isfinite(float(timeout)) or not 0 < float(timeout):
        raise DataSourceError(name, "invalid timeout")
    value = _exchange(dict(kind=kind, name=name, symbol=str(symbol), start=str(start),
                           end=str(end), adjust=adjust, timeout=float(timeout)))
    if kind == "industry" and isinstance(value, str) and value.strip():
        return value.strip()
    if kind == "amount" and isinstance(value, dict) and value:
        if all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
               for x in value.values()):
            return value
    if kind == "daily" and isinstance(value, list) and value:
        import pandas as pd
        from .normalize import CANONICAL_COLUMNS, normalize_frame
        if all(isinstance(row, list) and len(row) == len(CANONICAL_COLUMNS) for row in value):
            return normalize_frame(pd.DataFrame(value, columns=CANONICAL_COLUMNS),
                                   symbol=symbol, source=name, start=start, end=end)
    raise DataSourceError(name, "missing or malformed " + kind + " result")


def _execute(kind, name, symbol, start, end, adjust, timeout):
    if name not in _SUPPORTED[kind]:
        raise ValueError("unsupported request")
    if kind == "industry":
        from .industry import _ADAPTERS
        return _ADAPTERS[name](symbol, timeout)
    if kind == "amount":
        from .amount import _akshare_amounts
        return _akshare_amounts(symbol, start, end, timeout)
    from .pool import _get_fetcher
    from .normalize import CANONICAL_COLUMNS
    frame = _get_fetcher(name).fetch_daily(symbol, start, end, adjust=adjust, timeout=timeout)
    rows = []
    for day, *numbers in frame[CANONICAL_COLUMNS].itertuples(index=False, name=None):
        rows.append([day.strftime("%Y-%m-%d")] + [
            float(number) if math.isfinite(float(number)) else None for number in numbers])
    return rows


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(sys.stderr):
            reply = _execute(**json.load(sys.stdin))
            output = json.dumps({"ok": True, "value": reply}, allow_nan=False)
    except Exception as exc:
        # SDK exception strings can contain URL parameters and local paths.
        output = json.dumps({"ok": False, "error": type(exc).__name__})
    sys.stdout.write(output)
