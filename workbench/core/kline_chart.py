# -*- coding: utf-8 -*-
"""V6.6 本地 K 线后端：DuckDB 优先、CSV 回退、严格 as_of 截断。

数据契约
--------
* 默认数据源（db_loader）直接读本地 DuckDB data/market.duckdb 的
  daily_bars（不复权）或 v_daily_qfq（前复权）视图，仅返回
  trade_date <= as_of 的最近 limit 根日线。
* DuckDB 未命中（无库、代码不在库中、查询异常）时回退
  workbench.core.data.load_bars 读取 data/cache/<code>_d1_<adjust>.csv
  PIT 缓存；CSV 同样按 as_of 严格截断，绝不返回未来 bar。
* 日线 volume 统一为「股」（DuckDB 原生为股；CSV 由 data.load_bars 按
  cache meta 的 volume_unit/volume_unit_factor 声明式转换）。
* 任何数据源异常都不向 UI 抛出（参数明显非法时抛 ValueError）：返回
  ok=False + 可读 reason，方便界面提示。

loader 注入契约（测试/上层可替换，均返回 pandas.DataFrame）::

    db_loader(symbol, start, as_of, limit, adjust)   # 已按 as_of 截断，升降不限
    csv_loader(symbol, start, as_of, adjust)

symbol 会被规范化为 6 位裸代码再传给 loader；as_of 为 YYYY-MM-DD。
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

DEFAULT_START = "2015-01-01"
DEFAULT_LIMIT = 260
DEFAULT_WINDOWS = (20, 60)
SOURCE_DUCKDB = "duckdb"
SOURCE_CSV = "csv"
SOURCE_NONE = "none"
EMPTY_REASON = "无本地缓存/数据不足"
_CODE_RE = re.compile(r"^\d{6}$")

DbLoader = Callable[[str, str, str, int, str], pd.DataFrame]
CsvLoader = Callable[[str, str, str, str], pd.DataFrame]


def _bare_symbol(symbol: Any) -> str:
    """把 600519 / 600519.SH / sh600519 统一成 600519（小写、去前缀后缀）。"""
    text = str(symbol if symbol is not None else "").strip().lower()
    text = re.sub(r"^(sh|sz|bj)", "", text)
    if "." in text:
        text = text.split(".", 1)[0]
    return text.strip()


def _as_of_timestamp(as_of: Any) -> Optional[pd.Timestamp]:
    if as_of is None:
        return None
    text = str(as_of).strip()
    if not text:
        return None
    try:
        ts = pd.Timestamp(text)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts.normalize()


def _thscode_for_db(symbol: Any) -> str:
    """6 位代码 -> DuckDB 的 thscode。

    基金/ETF 代码按交易所规则单独处理（hithink_api.to_thscode 的
    18 开头映射到沪市，对基金并不适用）：

    * 5 开头 -> .SH（沪市 ETF/LOF）
    * 15 / 16 / 18 开头 -> .SZ（深市 ETF/LOF/封闭式基金）
    * 其余（A 股、北交所）委托 workbench.core.hithink_api.to_thscode。
    """
    bare = _bare_symbol(symbol)
    if not _CODE_RE.match(bare):
        raise ValueError("代码必须是 6 位数字：%r" % (symbol,))
    if bare.startswith("5"):
        return bare + ".SH"
    if bare[:2] in ("15", "16", "18"):
        return bare + ".SZ"
    from workbench.core.hithink_api import to_thscode

    return to_thscode(bare)


def _short_error(exc: BaseException, limit: int = 160) -> str:
    text = "%s: %s" % (type(exc).__name__, exc)
    text = " ".join(text.split())
    return text[:limit]


def _result(
    ok: bool,
    symbol: str,
    as_of: str,
    source: str,
    bars: List[Dict[str, Any]],
    reason: str,
) -> Dict[str, Any]:
    return {
        "ok": bool(ok),
        "symbol": symbol,
        "as_of": as_of,
        "source": source,
        "bars": bars,
        "count": len(bars),
        "first": bars[0]["date"] if bars else None,
        "last": bars[-1]["date"] if bars else None,
        "reason": reason,
    }


def _frame_to_bars(frame: Any, as_of_ts: pd.Timestamp) -> List[Dict[str, Any]]:
    """DataFrame -> 规范化 bar 列表：严格 <= as_of、合法 OHLC、日期升序去重。"""
    if frame is None:
        return []
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if frame.empty:
        return []
    df = frame.copy()
    if "date" not in df.columns and "trade_date" in df.columns:
        df = df.rename(columns={"trade_date": "date"})
    if "amount" not in df.columns and "turnover" in df.columns:
        df = df.rename(columns={"turnover": "amount"})
    missing = [col for col in ("date", "open", "high", "low", "close") if col not in df.columns]
    if missing:
        raise ValueError("缺少列：%s" % ",".join(missing))

    dates = pd.to_datetime(df["date"], errors="coerce")
    df = df.loc[dates.notna()].copy()
    dates = dates[dates.notna()]
    if df.empty:
        return []
    df["date"] = dates.dt.normalize()
    df = df[df["date"] <= as_of_ts]

    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    good = (
        df[["open", "high", "low", "close"]].notna().all(axis=1)
        & (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    )
    df = df.loc[good]
    if df.empty:
        return []
    for col in ("volume", "amount"):
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    bars: List[Dict[str, Any]] = []
    for row in df.itertuples(index=False):
        bars.append(
            {
                "date": pd.Timestamp(row.date).strftime("%Y-%m-%d"),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
                "amount": float(row.amount),
            }
        )
    return bars


def _default_db_loader(
    symbol: str,
    start: str,
    as_of: str,
    limit: int,
    adjust: str,
) -> pd.DataFrame:
    """读取本地 DuckDB（只读连接），返回最近 limit 根、时间升序的 DataFrame。"""
    from workbench.core import market_dump

    if adjust not in ("none", "qfq"):
        raise ValueError("adjust 仅支持 none/qfq：%r" % (adjust,))
    if not market_dump.db_ready():
        raise RuntimeError("本地 DuckDB 不存在：%s" % market_dump.DB_PATH)
    thscode = _thscode_for_db(symbol)
    table = "v_daily_qfq" if adjust == "qfq" else "daily_bars"
    sql = (
        "SELECT trade_date AS date, open, high, low, close, volume, turnover AS amount "
        "FROM %s WHERE thscode = ? "
        "AND trade_date >= CAST(? AS DATE) AND trade_date <= CAST(? AS DATE) "
        "ORDER BY trade_date DESC LIMIT ?" % table
    )
    con = market_dump.connect(read_only=True)
    try:
        frame = con.execute(sql, [thscode, start, as_of, int(limit)]).fetchdf()
    finally:
        try:
            con.close()
        except Exception:
            pass
    if frame is None or frame.empty:
        return frame
    return frame.iloc[::-1].reset_index(drop=True)


def _default_csv_loader(symbol: str, start: str, as_of: str, adjust: str) -> pd.DataFrame:
    """PIT 缓存回退：data.load_bars 自带 as_of 截断与 volume 声明式换算。"""
    from workbench.core import data as data_module

    return data_module.load_bars(
        symbol, start=start, end=as_of, as_of=as_of, adjust=adjust
    )


def load_ohlc(
    symbol: Any,
    as_of: Any,
    *,
    limit: int = DEFAULT_LIMIT,
    adjust: str = "none",
    db_loader: Optional[DbLoader] = None,
    csv_loader: Optional[CsvLoader] = None,
    start: str = DEFAULT_START,
) -> Dict[str, Any]:
    """按 as_of 严格截断的日线序列，本地 DuckDB 优先、CSV 回退。

    返回 {"ok", "symbol", "as_of", "source", "bars", "count",
    "first", "last", "reason"}；source 为 "duckdb" / "csv" / "none"。
    空数据时 ok=False，reason 以「无本地缓存/数据不足」开头。
    """
    raw_symbol = str(symbol if symbol is not None else "").strip()
    bare = _bare_symbol(raw_symbol)
    if not _CODE_RE.match(bare):
        return _result(
            False, raw_symbol, str(as_of if as_of is not None else ""),
            SOURCE_NONE, [], "代码不是 6 位数字：%r" % (symbol,),
        )
    as_of_ts = _as_of_timestamp(as_of)
    if as_of_ts is None:
        return _result(
            False, bare, str(as_of if as_of is not None else ""),
            SOURCE_NONE, [], "as_of 不是有效日期：%r" % (as_of,),
        )
    as_of_text = as_of_ts.strftime("%Y-%m-%d")

    try:
        limit_i = int(limit)
    except (TypeError, ValueError):
        raise ValueError("limit 必须为正整数：%r" % (limit,))
    if limit_i <= 0:
        raise ValueError("limit 必须为正整数：%r" % (limit,))
    if adjust not in ("none", "qfq"):
        raise ValueError("adjust 仅支持 none/qfq：%r" % (adjust,))

    start_ts = _as_of_timestamp(start)
    if start_ts is None:
        raise ValueError("start 不是有效日期：%r" % (start,))
    start_text = start_ts.strftime("%Y-%m-%d")

    errors: List[str] = []

    db_frame: Any = None
    try:
        db_frame = (db_loader or _default_db_loader)(
            bare, start_text, as_of_text, limit_i, adjust
        )
    except Exception as exc:  # noqa: BLE001 - 数据源失败要回退，不能打断 UI
        errors.append("DuckDB：" + _short_error(exc))

    bars: List[Dict[str, Any]] = []
    if db_frame is not None:
        try:
            bars = _frame_to_bars(db_frame, as_of_ts)
        except Exception as exc:  # noqa: BLE001
            errors.append("DuckDB 解析：" + _short_error(exc))
            bars = []
    if bars:
        bars = bars[-limit_i:]
        return _result(True, bare, as_of_text, SOURCE_DUCKDB, bars, "")

    csv_frame: Any = None
    try:
        csv_frame = (csv_loader or _default_csv_loader)(bare, start_text, as_of_text, adjust)
    except Exception as exc:  # noqa: BLE001
        errors.append("本地CSV：" + _short_error(exc))
    if csv_frame is not None:
        try:
            bars = _frame_to_bars(csv_frame, as_of_ts)
        except Exception as exc:  # noqa: BLE001
            errors.append("本地CSV解析：" + _short_error(exc))
            bars = []
    if bars:
        bars = bars[-limit_i:]
        reason = "DuckDB 未命中，已回退本地 CSV PIT 缓存"
        return _result(True, bare, as_of_text, SOURCE_CSV, bars, reason)

    detail = "；".join(errors) if errors else "DuckDB 与本地 CSV 均无可用日线"
    return _result(
        False, bare, as_of_text, SOURCE_NONE, [],
        EMPTY_REASON + "：" + detail,
    )


def add_moving_averages(
    bars: Sequence[Dict[str, Any]],
    windows: Iterable[int] = DEFAULT_WINDOWS,
) -> List[Dict[str, Any]]:
    """返回带 ma20/ma60 的新 bar 列表（不修改入参）；样本不足为 None。"""
    rows: List[Dict[str, Any]] = [dict(bar) for bar in (bars or [])]
    resolved: List[int] = []
    for window in windows:
        try:
            value = int(window)
        except (TypeError, ValueError):
            raise ValueError("MA 窗口必须为正整数：%r" % (window,))
        if value <= 0:
            raise ValueError("MA 窗口必须为正整数：%r" % (window,))
        if value not in resolved:
            resolved.append(value)
    if not rows:
        return rows

    closes = pd.Series([bar.get("close") for bar in rows], dtype="float64")
    closes = pd.to_numeric(closes, errors="coerce")
    for value in resolved:
        series = closes.rolling(window=value, min_periods=value).mean()
        key = "ma%d" % value
        for row, ma_value in zip(rows, series):
            row[key] = None if pd.isna(ma_value) else round(float(ma_value), 4)
    return rows


def build_kline_figure_payload(
    symbol: Any,
    as_of: Any,
    *,
    limit: int = DEFAULT_LIMIT,
    adjust: str = "none",
    windows: Iterable[int] = DEFAULT_WINDOWS,
    db_loader: Optional[DbLoader] = None,
    csv_loader: Optional[CsvLoader] = None,
    start: str = DEFAULT_START,
) -> Dict[str, Any]:
    """给 UI 直接消费的 K 线 payload。

    结构::

        {
          "ok", "symbol", "as_of", "source", "reason", "count", "first", "last",
          "bars": [{date,open,high,low,close,volume,amount,ma20,ma60}, ...],
          "dates": [YYYY-MM-DD, ...],          # 与 candles/ma/volume 顺序对齐
          "candles": [{date,open,high,low,close}, ...],
          "ma": {"ma20": [float|None, ...], "ma60": [...]},
          "volume": [float, ...],              # 单位：股
          "amount": [float, ...],              # 单位：元
        }

    失败时仍返回同一结构（ok=False、各序列为空、reason 可展示）。
    """
    resolved_windows = tuple(windows)
    loaded = load_ohlc(
        symbol,
        as_of,
        limit=limit,
        adjust=adjust,
        db_loader=db_loader,
        csv_loader=csv_loader,
        start=start,
    )
    bars = add_moving_averages(loaded["bars"], resolved_windows)
    keys: List[str] = []
    for window in resolved_windows:
        key = "ma%d" % int(window)
        if key not in keys:
            keys.append(key)
    dates = [bar["date"] for bar in bars]
    payload = {
        "ok": loaded["ok"],
        "symbol": loaded["symbol"],
        "as_of": loaded["as_of"],
        "source": loaded["source"],
        "reason": loaded["reason"],
        "count": len(bars),
        "first": bars[0]["date"] if bars else None,
        "last": bars[-1]["date"] if bars else None,
        "bars": bars,
        "dates": dates,
        "candles": [
            {
                "date": bar["date"],
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
            }
            for bar in bars
        ],
        "ma": {key: [bar.get(key) for bar in bars] for key in keys},
        "volume": [float(bar.get("volume") or 0.0) for bar in bars],
        "amount": [float(bar.get("amount") or 0.0) for bar in bars],
    }
    return payload


__all__ = [
    "DEFAULT_LIMIT",
    "DEFAULT_START",
    "DEFAULT_WINDOWS",
    "EMPTY_REASON",
    "SOURCE_CSV",
    "SOURCE_DUCKDB",
    "SOURCE_NONE",
    "add_moving_averages",
    "build_kline_figure_payload",
    "load_ohlc",
]
