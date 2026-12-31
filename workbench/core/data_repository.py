# -*- coding: utf-8 -*-
"""V8.4 显式行情仓储（core，无 UI）。

设计边界
--------
- 只读叠加层：复用 bar_reader / quant_mcp / duckdb_feed / market_dump，不刷新、不写库、不改旧接口。
- 显式来源：每个读取方法都必须传 source in {csv, duckdb}；不做隐式跨源回退。
- 显式时点：start/end/cutoff 必须是 ISO 日期；cutoff 是决策时点，bars 只允许 date <= min(end, cutoff)。
- CSV 保留 V8.3 PIT 语义：data_ref / audit 校验，provenance.version 是逐标的 CSV 字节级内容版本（meta.sha1）。
- DuckDB 没有可靠内容版本：只给开库前后文件 stat 的 observed 观测 + 随机事务作用域 session_id；
  同一 stat 不代表同代/同内容（同尺寸同日纠正会碰撞），不能当缓存键。需要整文件指纹时显式调
  market_snapshot_hash()（要求停写且无 WAL，否则拒绝）。
- market_session() 用一个只读连接 + 一个显式事务服务 universe 与查询；事务未建立时海选（sweep_pool）拒绝执行。
- 海选流动性池精确复用 factor_engine.liquidity_pool_detail(limit, as_of=cutoff, con=同连接)，
  返回原 list（字段、筛序、字段名都不变），不用 historical_pool.reconstruct 顶替。
- historical_pool() 仍是 V8.3 的历史重建能力（historical_pool.reconstruct），与实时海选不是同一路径。
- 公司行为只有 ex-date，没有公告时间：pit_mode="ex_date_only"，publication_time_available=false，
  usable_for_strict_pit=false；不把当前证据伪装成历史可得。

错误协议
--------
- 除 market_session() 在连接失败时抛 SourceUnavailableError、sweep_pool() 在事务/查询失败时抛
  RepositoryError 外，所有公开方法返回 dict，失败时 {"ok": False, "error": {code, message, domain, ...}}。
- 旧 wrapper（bar_reader.*、data.load_bars/snapshot、quant_prepare_ref）全部保持原样，本模块不修改它们。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

SCHEMA_VERSION = "v8.4"

SOURCE_CSV = "csv"
SOURCE_DUCKDB = "duckdb"
SOURCES = (SOURCE_CSV, SOURCE_DUCKDB)

ADJUSTS: Dict[str, tuple] = {
    SOURCE_CSV: ("none", "qfq", "hfq"),
    SOURCE_DUCKDB: ("none", "qfq", "qfq_as_of"),
}

BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]
RAW_BATCH_COLUMNS = ["thscode", "trade_date", "open", "high", "low", "close", "volume", "turnover"]
MIN_BARS = 60
POOL_DETAILS = ("summary", "codes", "full")

_SESSION_COUNTER: Dict[tuple, Optional[int]] = {}
_CLOSED = object()


# ---------------------------------------------------------------------------
# 错误类型
# ---------------------------------------------------------------------------
class RepositoryError(ValueError):
    """领域错误。code 稳定，message 面向人，payload() 直接进返回体。"""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.extra = dict(extra)

    def payload(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"code": self.code, "message": self.message, "domain": True}
        out.update(self.extra)
        return out


class SourceUnavailableError(RepositoryError):
    """源不可用（库文件缺失/损坏/被占用，或事务无法建立）。"""

    def __init__(self, message: str, **extra: Any) -> None:
        super().__init__("SOURCE_UNAVAILABLE", message, **extra)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _day_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    return text[:10] if text else None


def _file_stat(path: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"path": str(path) if path is not None else None,
                           "size": None, "mtime_ns": None, "observed_at": _now_iso()}
    if path is None:
        return out
    try:
        st = Path(path).stat()
    except OSError as exc:
        out["error"] = str(exc)
        return out
    out["size"] = int(st.st_size)
    out["mtime_ns"] = int(st.st_mtime_ns)
    return out


def _digest(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _parse_day(value: Any, field: str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value or "").strip()
    if not text:
        raise RepositoryError("INVALID_WINDOW", "%s 不能为空，必须是 ISO 日期 YYYY-MM-DD" % field)
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        raise RepositoryError("INVALID_WINDOW", "%s=%r 不是 ISO 日期（YYYY-MM-DD）" % (field, value)) from None


def _require_source(source: Any) -> str:
    text = str(source or "").strip().lower()
    if not text:
        raise RepositoryError("SOURCE_REQUIRED", "必须显式指定 source=csv 或 source=duckdb；本仓储不做隐式跨源回退")
    if text not in SOURCES:
        raise RepositoryError("UNSUPPORTED_SOURCE", "不支持的 source=%r（只接受 csv / duckdb）" % (source,))
    return text


def _code6(symbol: Any) -> str:
    text = str(symbol or "").strip()
    return text.split(".")[0] if text else ""


def _session_count(start: str, end: str) -> Optional[int]:
    key = (start, end)
    if key in _SESSION_COUNTER:
        return _SESSION_COUNTER[key]
    try:
        from workbench.core import trading_calendar
        count: Optional[int] = len(trading_calendar.trading_days(start, end))
    except Exception:
        count = None
    _SESSION_COUNTER[key] = count
    return count


def _empty_bars() -> pd.DataFrame:
    frame = pd.DataFrame({
        "date": pd.Series([], dtype="datetime64[ns]"),
        "open": pd.Series([], dtype="float64"),
        "high": pd.Series([], dtype="float64"),
        "low": pd.Series([], dtype="float64"),
        "close": pd.Series([], dtype="float64"),
        "volume": pd.Series([], dtype="float64"),
        "amount": pd.Series([], dtype="float64"),
        "pct_chg": pd.Series([], dtype="float64"),
    })
    return frame[list(BAR_COLUMNS)]


def _normalise_bars(frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return _empty_bars()
    out = frame.copy()
    if "date" not in out.columns and "trade_date" in out.columns:
        out = out.rename(columns={"trade_date": "date"})
    if "date" not in out.columns:
        return _empty_bars()
    out["date"] = pd.to_datetime(out["date"])
    for column in BAR_COLUMNS:
        if column == "date":
            continue
        if column not in out.columns:
            out[column] = float("nan")
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out[list(BAR_COLUMNS)].sort_values("date").reset_index(drop=True)


def _max_gap_days(frame: pd.DataFrame) -> int:
    if frame is None or len(frame) == 0:
        return 0
    days = pd.to_datetime(frame["date"]).sort_values().drop_duplicates()
    diff = days.diff().dt.days.dropna()
    return int(diff.max()) if len(diff) else 0


def _adjust_note(adjust: str) -> str:
    if adjust == "qfq":
        return "当前复权因子快照，价格水平随未来分红变化，不是严格 PIT"
    if adjust == "qfq_as_of":
        return "只按 ex_date <= cutoff 的因子近似；公告时间未知，非严格 PIT"
    return "原始未复权价（历史真实成交价）"


def _overall(checks: List[Dict[str, Any]]) -> str:
    fails = [c for c in checks if c.get("ok") is False]
    if any(c.get("severity") == "error" for c in fails):
        return "fail"
    if fails:
        return "warn"
    return "ok"


def _round_or_none(value: Any) -> Optional[float]:
    try:
        return round(float(value), 6) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 只读市场会话
# ---------------------------------------------------------------------------
class MarketSession:
    """一个只读连接 + 一个显式事务。session_id 是随机作用域，不以 stat 相同推断同代。"""

    def __init__(self, repo: "DataRepository", con: Any, cutoff: Optional[str], before: Dict[str, Any]) -> None:
        self._repo = repo
        self._con = con
        self._cutoff = cutoff
        self._before = before
        self._after: Optional[Dict[str, Any]] = None
        self._closed = False
        self.session_id = str(uuid.uuid4())
        self._pinned = False
        try:
            con.execute("BEGIN TRANSACTION")
            self._pinned = True
        except Exception:
            try:
                con.execute("BEGIN")
                self._pinned = True
            except Exception:
                self._pinned = False

    # -- 生命周期 ----------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._pinned:
                self._con.execute("ROLLBACK")
        except Exception:
            pass
        try:
            self._con.close()
        except Exception:
            pass
        self._after = _file_stat(self._repo._duckdb_path())
        self._closed = True

    def __enter__(self) -> "MarketSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def cutoff(self) -> Optional[str]:
        return self._cutoff

    @property
    def pinned(self) -> bool:
        return bool(self._pinned) and not self._closed

    @property
    def observed_before(self) -> Dict[str, Any]:
        return self._before

    @property
    def observed_after(self) -> Optional[Dict[str, Any]]:
        return self._after

    # -- 观测 --------------------------------------------------------------
    def observed(self) -> Dict[str, Any]:
        return {
            "source": SOURCE_DUCKDB,
            "db_path": str(self._repo._duckdb_path()),
            "session_id": self.session_id,
            "cutoff": self._cutoff,
            "pinned_transaction": self.pinned,
            "observed_before": self._before,
            "observed_after": self._after,
            "observation_kind": "file_stat",
            "reliable": False,
            "note": ("session_id 是随机事务作用域；stat 只是观测，不承诺 stat 相同就是同代或同内容；"
                     "同尺寸同日纠正会碰撞，不能做缓存键"),
        }

    def _version(self) -> Dict[str, Any]:
        return {
            "kind": "observed",
            "reliable": False,
            "value": None,
            "db_stat": self._before,
            "observed_at": _now_iso(),
            "note": ("DuckDB 活库没有可靠内容版本：只有开库前后文件 stat；"
                     "需要整文件指纹时用 market_snapshot_hash()（停写且无 WAL）"),
        }

    def provenance(self, adjust: Optional[str], win: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "source": SOURCE_DUCKDB,
            "adapter": "bar_reader.market_bars" if adjust is not None else "market_session",
            "adjust": adjust,
            "adjust_note": _adjust_note(adjust) if adjust is not None else None,
            "schema_version": SCHEMA_VERSION,
            "generated_at": _now_iso(),
            "window": win,
            "version": self._version(),
            "generation": {
                "session_id": self.session_id,
                "scope": "transaction",
                "pinned_transaction": self.pinned,
                "cutoff": self._cutoff,
                "observed_before": self._before,
            },
        }

    # -- 查询 --------------------------------------------------------------
    def bars(self, symbol: Any, start: Any, end: Any, *, cutoff: Any = None, adjust: str = "none") -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": False, "source": SOURCE_DUCKDB, "symbol": str(symbol or ""),
            "adjust": adjust, "window": None, "provenance": None, "coverage": None,
            "bars": _empty_bars(), "error": None,
        }
        try:
            adj = self._repo._require_adjust(SOURCE_DUCKDB, adjust)
            win = self._repo._window(start, end, cutoff if cutoff is not None else self._cutoff)
        except RepositoryError as exc:
            payload["error"] = exc.payload()
            return payload
        payload["adjust"] = adj
        payload["window"] = win
        try:
            result = self._repo._duckdb_bars(self._con, symbol, win, adj, self.provenance(adj, win))
        except RepositoryError as exc:
            payload["error"] = exc.payload()
            return payload
        payload.update(result)
        payload["ok"] = True
        return payload

    def sweep_pool(self, limit: int = 300, *, cutoff: Any = None) -> List[Dict[str, Any]]:
        """海选流动性池：原样返回 factor_engine.liquidity_pool_detail 的 list（字段/筛序不变）。

        事务未建立、cutoff 缺失或查询失败时抛 RepositoryError；不做"无事务也算同代"的降级。
        """
        if self._closed or not self._pinned:
            raise SourceUnavailableError(
                "只读事务未建立（BEGIN 失败或会话已关闭），海选拒绝执行：无事务快照不能当作同代",
                source=SOURCE_DUCKDB,
                session_id=self.session_id,
            )
        raw = cutoff if cutoff is not None else self._cutoff
        if raw is None or not str(raw).strip():
            raise RepositoryError("INVALID_WINDOW", "sweep_pool 需要明确 cutoff（as_of），与查询同代")
        cut = _parse_day(raw, "cutoff")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise RepositoryError("INVALID_LIMIT", "limit 必须是正整数，收到 %r" % (limit,))
        try:
            from workbench.core import factor_engine
        except Exception as exc:
            raise RepositoryError("SWEEP_UNAVAILABLE", "factor_engine 不可用：%s" % exc) from None
        try:
            return factor_engine.liquidity_pool_detail(int(limit), as_of=cut, con=self._con)
        except Exception as exc:
            raise RepositoryError(
                "SWEEP_FAILED",
                "海选流动性池查询失败：%s: %s" % (type(exc).__name__, exc),
                source=SOURCE_DUCKDB,
                cutoff=cut,
            ) from None

    def sweep_pool_codes(self, limit: int = 300, *, cutoff: Any = None) -> List[str]:
        return [item["symbol"] for item in self.sweep_pool(limit, cutoff=cutoff)]

    def company_actions(self, symbol: Any, *, cutoff: Any = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": False, "source": SOURCE_DUCKDB, "symbol": str(symbol or ""),
            "cutoff": None, "events": [], "pit_mode": "ex_date_only",
            "publication_time_available": False, "usable_for_strict_pit": False, "error": None,
        }
        from workbench.core import duckdb_feed
        thscode = duckdb_feed.to_thscode(symbol)
        if not thscode:
            payload["error"] = RepositoryError(
                "INVALID_SYMBOL", "无法把 %r 映射为 thscode（需要 6 位 A 股代码）" % (symbol,)
            ).payload()
            return payload
        cut: Optional[str] = None
        if cutoff is not None and str(cutoff).strip():
            try:
                cut = _parse_day(cutoff, "cutoff")
            except RepositoryError as exc:
                payload["error"] = exc.payload()
                return payload
        sql = ("SELECT ex_date, dividend_per_share, per_share_bonus, allotment_ratio, "
               "allotment_price, prev_close, factor, note FROM adj_events WHERE thscode = ?")
        params: List[Any] = [thscode]
        if cut:
            sql += " AND ex_date <= CAST(? AS DATE)"
            params.append(cut)
        sql += " ORDER BY ex_date"
        try:
            rows = self._con.execute(sql, params).fetchall()
        except Exception as exc:
            payload["error"] = RepositoryError(
                "DUCKDB_QUERY_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_DUCKDB
            ).payload()
            return payload
        events = [{
            "ex_date": _day_str(row[0]),
            "dividend_per_share": _float_or_none(row[1]),
            "per_share_bonus": _float_or_none(row[2]),
            "allotment_ratio": _float_or_none(row[3]),
            "allotment_price": _float_or_none(row[4]),
            "prev_close": _float_or_none(row[5]),
            "factor": _float_or_none(row[6]),
            "note": row[7],
        } for row in rows]
        payload.update({
            "ok": True,
            "symbol": thscode,
            "cutoff": cut,
            "events": events,
            "provenance": self.provenance(None, None),
            "note": "adj_events 只有 ex_date（除权日），没有公告时间；不可用于严格 PIT，切勿当日可得性假设",
        })
        return payload

    def metadata(self, symbol: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"ok": False, "source": SOURCE_DUCKDB, "symbol": str(symbol or ""), "error": None}
        from workbench.core import duckdb_feed
        thscode = duckdb_feed.to_thscode(symbol)
        if not thscode:
            payload["error"] = RepositoryError(
                "INVALID_SYMBOL", "无法把 %r 映射为 thscode（需要 6 位 A 股代码）" % (symbol,)
            ).payload()
            return payload
        try:
            span = self._con.execute(
                "SELECT MIN(trade_date), MAX(trade_date), COUNT(*) FROM daily_bars WHERE thscode = ?",
                [thscode],
            ).fetchone()
            meta = self._con.execute(
                "SELECT ticker, name, sector, volume_unit, volume_factor, source, updated_at "
                "FROM ticker_meta WHERE ticker = ? OR thscode = ? LIMIT 1",
                [_code6(symbol), thscode],
            ).fetchone()
            events = self._con.execute(
                "SELECT COUNT(*), MIN(ex_date), MAX(ex_date) FROM adj_events WHERE thscode = ?",
                [thscode],
            ).fetchone()
        except Exception as exc:
            payload["error"] = RepositoryError(
                "DUCKDB_QUERY_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_DUCKDB
            ).payload()
            return payload
        payload.update({
            "ok": True,
            "symbol": thscode,
            "ticker": meta[0] if meta else None,
            "name": (meta[1] if meta else None) or thscode,
            "sector": meta[2] if meta else None,
            "volume_unit": (meta[3] if meta and meta[3] else "shares"),
            "volume_factor": _float_or_none(meta[4]) if meta else 1.0,
            "span": {"first": _day_str(span[0]), "last": _day_str(span[1]), "rows": int(span[2] or 0)},
            "company_actions": {
                "events": int(events[0] or 0),
                "first_ex_date": _day_str(events[1]),
                "last_ex_date": _day_str(events[2]),
                "pit_mode": "ex_date_only",
            },
            "provenance": self.provenance(None, None),
        })
        return payload


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 仓储
# ---------------------------------------------------------------------------
class DataRepository:
    """显式行情仓储。核心逻辑，无 UI，只读。"""

    def __init__(self, db_path: Optional[Any] = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else None
        self._closed = False
        self.schema_version = SCHEMA_VERSION

    # -- 生命周期 ----------------------------------------------------------
    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "DataRepository":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- 能力 / 状态 -------------------------------------------------------
    def capabilities(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "core": "no_ui",
            "write_access": False,
            "no_implicit_fallback": True,
            "sources": {
                SOURCE_CSV: self._csv_status(),
                SOURCE_DUCKDB: self._duckdb_status(),
            },
            "adjusts": {src: list(values) for src, values in ADJUSTS.items()},
            "features": {
                "bars": {"csv": "pit_cache", "duckdb": "raw_or_adjusted_warehouse"},
                "batch_bars": "duckdb_only_raw",
                "pit_snapshot": "csv_only",
                "prepare_pit_ref": "csv_only",
                "metadata": "csv+duckdb",
                "historical_pool": "duckdb_only_reconstruct_v83",
                "sweep_pool": "duckdb_only_factor_engine_liquidity_pool_detail",
                "company_actions": "duckdb_only_ex_date",
                "quality": "csv+duckdb",
                "market_session": "duckdb_only_single_readonly_transaction",
                "market_snapshot_hash": "opt_in_full_file_sha256_requires_quiet_db",
            },
            "versions": {
                "csv": "meta.sha1（逐标的字节级内容版本，reliable=true）",
                "duckdb": "observed file stat + 随机事务作用域 session_id，reliable=false",
                "duckdb_snapshot": "market_snapshot_hash() 整文件 SHA；活库无 WAL 且停写时才可信",
            },
        }

    def source_status(self, source: Optional[str] = None) -> Dict[str, Any]:
        try:
            if source is None:
                return {"ok": True, "sources": {
                    SOURCE_CSV: self._csv_status(),
                    SOURCE_DUCKDB: self._duckdb_status(),
                }}
            src = _require_source(source)
            return {"ok": True, "source": src,
                    "status": self._csv_status() if src == SOURCE_CSV else self._duckdb_status()}
        except RepositoryError as exc:
            return {"ok": False, "source": source, "error": exc.payload()}

    def _csv_status(self) -> Dict[str, Any]:
        try:
            from workbench.core import data
            qm = data.qm
            cache_dir = Path(qm.CACHE_DIR)
            exists = cache_dir.is_dir()
            files = 0
            if exists:
                files = sum(1 for _ in cache_dir.glob("*.csv"))
            return {
                "available": bool(exists),
                "cache_dir": str(cache_dir),
                "csv_files": int(files),
                "notes": "CSV 源是 PIT 审计过的本地快照；每标的内容版本见 provenance.version（meta.sha1）",
            }
        except Exception as exc:
            return {"available": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    def _duckdb_status(self) -> Dict[str, Any]:
        path = self._duckdb_path()
        status: Dict[str, Any] = {
            "available": False, "db_path": str(path), "observed": None,
            "schema_version": None, "pinned": "read_only_transaction", "reason": None,
        }
        observed = _file_stat(path)
        status["observed"] = observed
        if not path.is_file() or (observed.get("size") or 0) <= 0:
            status["reason"] = "库文件不存在或为空"
            return status
        try:
            con = self._connect()
        except RepositoryError as exc:
            status["reason"] = exc.message
            status["code"] = exc.code
            return status
        try:
            try:
                row = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                status["schema_version"] = row[0] if row else None
            except Exception:
                status["schema_version"] = None
            try:
                status["probe"] = bool(con.execute("SELECT 1").fetchone())
            except Exception:
                status["probe"] = False
        finally:
            try:
                con.close()
            except Exception:
                pass
        status["available"] = True
        return status

    # -- 连接 --------------------------------------------------------------
    def _duckdb_path(self) -> Path:
        if self._db_path is not None:
            return Path(self._db_path)
        from workbench.core import market_dump
        return Path(market_dump.DB_PATH)

    def _connect(self) -> Any:
        path = self._duckdb_path()
        if not path.is_file():
            raise SourceUnavailableError(
                "DuckDB 仓库不存在：%s；不回到 CSV，也不伪造空库" % path,
                source=SOURCE_DUCKDB, db_path=str(path),
            )
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise SourceUnavailableError("DuckDB 库文件不可读：%s" % exc, source=SOURCE_DUCKDB, db_path=str(path)) from None
        if size <= 0:
            raise SourceUnavailableError(
                "DuckDB 库文件为空：%s" % path, source=SOURCE_DUCKDB, db_path=str(path)
            )
        try:
            import duckdb
        except Exception as exc:
            raise SourceUnavailableError("duckdb 不可用：%s" % exc, source=SOURCE_DUCKDB) from None
        is_default = False
        try:
            from workbench.core import market_dump
            is_default = Path(market_dump.DB_PATH) == path
        except Exception:
            is_default = False
        if is_default:
            try:
                from workbench.core import market_dump
                return market_dump.connect(read_only=True)
            except Exception as exc:
                raise SourceUnavailableError(
                    "DuckDB 打开失败：%s" % exc, source=SOURCE_DUCKDB, db_path=str(path)
                ) from None
        try:
            con = duckdb.connect(str(path), read_only=True)
        except Exception as exc:
            raise SourceUnavailableError(
                "DuckDB 打开失败：%s" % exc, source=SOURCE_DUCKDB, db_path=str(path)
            ) from None
        try:
            con.execute("SET TimeZone='Asia/Shanghai'")
        except Exception:
            pass
        return con

    def market_session(self, cutoff: Optional[Any] = None) -> MarketSession:
        cut: Optional[str] = None
        if cutoff is not None and str(cutoff).strip():
            cut = _parse_day(cutoff, "cutoff")
        before = _file_stat(self._duckdb_path())
        con = self._connect()
        return MarketSession(self, con, cut, before)

    # -- 参数校验 ----------------------------------------------------------
    def _require_adjust(self, source: str, adjust: Any) -> str:
        text = str(adjust if adjust is not None else "none").strip().lower()
        if text not in ADJUSTS[source]:
            raise RepositoryError(
                "INVALID_ADJUST",
                "source=%s 不支持 adjust=%r（可用：%s）" % (source, adjust, ", ".join(ADJUSTS[source])),
            )
        return text

    def _window(self, start: Any, end: Any, cutoff: Any) -> Dict[str, Any]:
        first = _parse_day(start, "start")
        last = _parse_day(end, "end")
        cut: Optional[str] = None
        if cutoff is not None and str(cutoff).strip():
            cut = _parse_day(cutoff, "cutoff")
        if first > last:
            raise RepositoryError("INVALID_WINDOW", "start=%s 晚于 end=%s" % (first, last))
        effective = last if cut is None else min(last, cut)
        if first > effective:
            raise RepositoryError(
                "INVALID_WINDOW", "cutoff=%s 早于 start=%s，窗口为空" % (cut, first)
            )
        return {"start": first, "end": last, "cutoff": cut, "effective_end": effective}

    # -- 版本 --------------------------------------------------------------
    def _csv_version(self, symbol: Any, adjust: str) -> Dict[str, Any]:
        from workbench.core import data
        qm = data.qm
        csv_path: Optional[Path] = None
        meta_path: Optional[Path] = None
        meta: Dict[str, Any] = {}
        try:
            csv_path, meta_path = qm._cache_paths(symbol, adjust)
            meta = qm._read_meta(meta_path) or {}
        except Exception:
            meta = {}
        sha1 = str(meta.get("sha1") or "")
        if sha1:
            return {
                "kind": "content", "reliable": True, "value": sha1, "algo": "sha1",
                "source": "meta", "path": str(meta_path) if meta_path else None,
                "updated_at": meta.get("updated_at"),
            }
        stat = _file_stat(csv_path)
        return {
            "kind": "observed", "reliable": False, "value": stat.get("size"),
            "source": "file_stat", "file_stat": stat,
            "note": "meta.json 缺失/损坏，只有文件 stat，不能当内容版本",
        }

    def _csv_provenance(self, symbol: Any, adjust: str, version: Dict[str, Any],
                        win: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "source": SOURCE_CSV,
            "adapter": "bar_reader.pit_snapshot",
            "adjust": adjust,
            "adjust_note": _adjust_note(adjust),
            "schema_version": SCHEMA_VERSION,
            "generated_at": _now_iso(),
            "window": win,
            "version": version,
            "checksum_scope": "raw_csv_window_sha1_10",
        }

    # -- CSV 读取 ----------------------------------------------------------
    def _csv_bars(self, symbol: Any, win: Dict[str, Any], adjust: str) -> Dict[str, Any]:
        from workbench.core import bar_reader
        try:
            frame = bar_reader.csv_bars(
                symbol, win["start"], win["end"], as_of=win["cutoff"], adjust=adjust
            )
        except RuntimeError as exc:
            text = str(exc)
            if "no local cache" in text:
                raise RepositoryError("CSV_CACHE_MISSING", text, source=SOURCE_CSV, symbol=str(symbol)) from None
            if "leaves no bar" in text or "no cached rows inside" in text:
                raise RepositoryError("PIT_EMPTY", text, source=SOURCE_CSV, symbol=str(symbol)) from None
            raise RepositoryError("CSV_READ_FAILED", text, source=SOURCE_CSV) from None
        except ValueError as exc:
            text = str(exc)
            if "start must be <= end" in text:
                raise RepositoryError("INVALID_WINDOW", text) from None
            if "leaves no bar" in text or "no cached rows inside" in text:
                raise RepositoryError("PIT_EMPTY", text, source=SOURCE_CSV, symbol=str(symbol)) from None
            raise RepositoryError("CSV_READ_FAILED", text, source=SOURCE_CSV) from None
        except Exception as exc:
            raise RepositoryError(
                "CSV_READ_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_CSV
            ) from None
        bars = _normalise_bars(frame)
        if len(bars) == 0:
            raise RepositoryError(
                "WINDOW_EMPTY",
                "CSV 在 %s..%s 没有 K 线（cutoff=%s）" % (win["start"], win["end"], win["cutoff"]),
                source=SOURCE_CSV, symbol=str(symbol),
            )
        return {
            "bars": bars,
            "coverage": self._coverage(bars, win, SOURCE_CSV),
            "provenance": self._csv_provenance(symbol, adjust, self._csv_version(symbol, adjust), win),
        }

    # -- DuckDB 读取 -------------------------------------------------------
    def _duckdb_bars(self, con: Any, symbol: Any, win: Dict[str, Any], adjust: str,
                     provenance: Dict[str, Any]) -> Dict[str, Any]:
        from workbench.core import bar_reader
        try:
            frame = bar_reader.market_bars(
                symbol, win["start"], win["end"], adjust=adjust, as_of=win["cutoff"], con=con
            )
        except Exception as exc:
            raise RepositoryError(
                "DUCKDB_QUERY_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_DUCKDB
            ) from None
        bars = _normalise_bars(frame)
        return {
            "provenance": provenance,
            "coverage": self._coverage(bars, win, SOURCE_DUCKDB),
            "bars": bars,
            "adjust_note": _adjust_note(adjust),
        }

    # -- 覆盖度 ------------------------------------------------------------
    def _coverage(self, frame: pd.DataFrame, win: Dict[str, Any], source: str) -> Dict[str, Any]:
        rows = int(len(frame)) if frame is not None else 0
        expected = _session_count(win["start"], win["effective_end"])
        if rows:
            days = pd.to_datetime(frame["date"]).sort_values().drop_duplicates()
            first = days.iloc[0].strftime("%Y-%m-%d")
            last = days.iloc[-1].strftime("%Y-%m-%d")
            ratio = round(float(rows) / float(expected), 4) if expected else None
            gap = _max_gap_days(frame)
            duplicate_dates = int(pd.to_datetime(frame["date"]).duplicated().sum())
        else:
            first = last = None
            ratio = 0.0 if expected else None
            gap = 0
            duplicate_dates = 0
        if rows == 0:
            status = "empty"
        elif rows < MIN_BARS:
            status = "short"
        elif ratio is not None and ratio < 0.9:
            status = "gaps"
        else:
            status = "ok"
        return {
            "status": status,
            "rows": rows,
            "first": first,
            "last": last,
            "expected_sessions": expected,
            "ratio": ratio,
            "max_calendar_gap_days": gap,
            "duplicate_dates": duplicate_dates,
            "min_bars": MIN_BARS,
            "source": source,
            "window": {"start": win["start"], "end": win["end"],
                       "cutoff": win["cutoff"], "effective_end": win["effective_end"]},
        }

    # -- bars --------------------------------------------------------------
    def bars(self, symbol: Any, start: Any, end: Any, *, source: Optional[str],
             adjust: str = "none", cutoff: Optional[Any] = None) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "ok": False, "source": source, "symbol": str(symbol or ""), "adjust": adjust,
            "window": None, "provenance": None, "coverage": None, "bars": _empty_bars(), "error": None,
        }
        try:
            src = _require_source(source)
            adj = self._require_adjust(src, adjust)
            win = self._window(start, end, cutoff)
        except RepositoryError as exc:
            base["error"] = exc.payload()
            return base
        base.update({"source": src, "adjust": adj, "window": win})
        if src == SOURCE_CSV:
            try:
                result = self._csv_bars(symbol, win, adj)
            except RepositoryError as exc:
                base["error"] = exc.payload()
                return base
            base.update(result)
            base["ok"] = True
            return base
        try:
            session = self.market_session(cutoff=win["cutoff"])
        except RepositoryError as exc:
            base["error"] = exc.payload()
            return base
        try:
            result = session.bars(symbol, win["start"], win["end"], cutoff=win["cutoff"], adjust=adj)
            observed = session.observed()
        finally:
            session.close()
        if not result.get("ok"):
            base["error"] = result.get("error")
            return base
        result["provenance"]["generation"]["observed_after"] = session.observed_after
        result["provenance"]["generation"]["observation_kind"] = observed["observation_kind"]
        base.update({
            "provenance": result["provenance"],
            "coverage": result["coverage"],
            "bars": result["bars"],
            "adjust_note": result.get("adjust_note"),
            "ok": True,
        })
        return base

    # -- batch -------------------------------------------------------------
    def batch_bars(self, symbols: Any, start: Any, end: Any, *, cutoff: Optional[Any] = None,
                   adjust: str = "none") -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "ok": False, "source": SOURCE_DUCKDB, "adjust": "none", "symbols": [],
            "window": None, "provenance": None, "coverage": None, "bars": None, "error": None,
        }
        try:
            adj = str(adjust if adjust is not None else "none").strip().lower()
            if adj not in ("none", ""):
                raise RepositoryError(
                    "UNSUPPORTED_BATCH_ADJUST",
                    "batch_bars 只支持原始价（adjust='none'）；复权请逐标的调 bars()，避免批量口径混淆",
                )
            codes = [str(item).strip() for item in (symbols or []) if str(item).strip()]
            if not codes:
                raise RepositoryError("INVALID_SYMBOLS", "symbols 不能为空")
            win = self._window(start, end, cutoff)
        except RepositoryError as exc:
            base["error"] = exc.payload()
            return base
        base.update({"adjust": "none", "symbols": codes, "window": win})
        try:
            session = self.market_session(cutoff=win["cutoff"])
        except RepositoryError as exc:
            base["error"] = exc.payload()
            return base
        from workbench.core import bar_reader
        try:
            frame = bar_reader.market_batch_bars(
                codes, win["start"], win["end"], as_of=win["cutoff"], con=session._con
            )
        except Exception as exc:
            session.close()
            base["error"] = RepositoryError(
                "DUCKDB_QUERY_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_DUCKDB
            ).payload()
            return base
        finally:
            if not session._closed:
                session.close()
        observed = session.observed()
        raw = frame.copy() if frame is not None else pd.DataFrame(columns=RAW_BATCH_COLUMNS)
        if len(raw) and "trade_date" in raw.columns:
            raw["trade_date"] = pd.to_datetime(raw["trade_date"])
        counts: Dict[str, Any] = {"rows": int(len(raw)), "ready": [], "short": [], "missing": []}
        per = {}
        if len(raw):
            grouped = raw.groupby("thscode")["trade_date"].agg(["count", "min", "max"])
            per = {str(idx): row for idx, row in grouped.iterrows()}
        from workbench.core import duckdb_feed
        for code in codes:
            thscode = duckdb_feed.to_thscode(code) or code
            row = per.get(thscode)
            if row is None:
                counts["missing"].append(code)
            elif int(row["count"]) < MIN_BARS:
                counts["short"].append(code)
            else:
                counts["ready"].append(code)
        base.update({
            "ok": True,
            "bars": raw,
            "coverage": {
                "status": "empty" if not len(raw) else ("short" if counts["short"] or counts["missing"] else "ok"),
                "requested": len(codes),
                "ready": len(counts["ready"]),
                "short": len(counts["short"]),
                "missing": len(counts["missing"]),
                "counts": counts,
                "per_symbol": {code: {"rows": int(per[duckdb_feed.to_thscode(code) or code]["count"]) if per.get(duckdb_feed.to_thscode(code) or code) is not None else 0} for code in codes},
            },
            "provenance": {
                "source": SOURCE_DUCKDB, "adapter": "bar_reader.market_batch_bars",
                "adjust": "none", "schema_version": SCHEMA_VERSION, "generated_at": _now_iso(),
                "window": win,
                "version": {"kind": "observed", "reliable": False, "value": None,
                            "db_stat": observed["observed_before"],
                            "note": "DuckDB 活库无内容版本；仅观测库文件 stat"},
                "generation": {"session_id": observed["session_id"], "scope": "transaction",
                               "pinned_transaction": observed["pinned_transaction"],
                               "observed_after": observed["observed_after"]},
            },
        })
        return base

    # -- PIT 引用 ----------------------------------------------------------
    def pit_snapshot(self, symbol: Any, start: Any, end: Any, *, cutoff: Optional[Any],
                     adjust: str = "none") -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "ok": False, "source": SOURCE_CSV, "symbol": str(symbol or ""), "adjust": adjust,
            "window": None, "error": None,
        }
        try:
            adj = self._require_adjust(SOURCE_CSV, adjust)
            win = self._window(start, end, cutoff)
            if win["cutoff"] is None:
                raise RepositoryError("INVALID_WINDOW", "pit_snapshot 需要明确 cutoff")
        except RepositoryError as exc:
            base["error"] = exc.payload()
            base["window"] = locals().get("win")
            return base
        from workbench.core import bar_reader
        try:
            snapshot = bar_reader.pit_snapshot(
                symbol, win["start"], win["end"], as_of=win["cutoff"], adjust=adj
            )
        except Exception as exc:
            base["error"] = RepositoryError(
                self._csv_error_code(exc), str(exc), source=SOURCE_CSV, symbol=str(symbol)
            ).payload()
            base["window"] = win
            return base
        out = dict(snapshot)
        out["provenance"] = self._csv_provenance(
            symbol, adj, self._csv_version(symbol, adj), win
        )
        out["repository"] = {"schema_version": SCHEMA_VERSION, "source": SOURCE_CSV, "window": win}
        return out

    def prepare_pit_ref(self, data_ref: Any) -> Dict[str, Any]:
        from workbench.core import bar_reader
        try:
            prepared = bar_reader.prepare_pit_ref(data_ref)
        except Exception as exc:
            return {
                "ok": False, "source": SOURCE_CSV, "data_ref": str(data_ref),
                "bars": _empty_bars(),
                "error": RepositoryError(self._ref_error_code(exc), str(exc)).payload(),
            }
        out = dict(prepared)
        try:
            from workbench.core import data
            symbol, adjust, ref_start, ref_end, sha = data.qm._parse_ref(data_ref)
        except Exception:
            symbol, adjust, ref_start, ref_end, sha = None, "none", None, None, None
        out["provenance"] = {
            "source": SOURCE_CSV,
            "adapter": "bar_reader.prepare_pit_ref",
            "adjust": adjust,
            "schema_version": SCHEMA_VERSION,
            "generated_at": _now_iso(),
            "window": {"start": ref_start, "end": ref_end, "cutoff": None, "effective_end": ref_end},
            "version": {
                "kind": "content", "reliable": True, "value": sha, "algo": "sha1",
                "source": "data_ref",
                "note": "data_ref 绑定的窗口内容校验（checksum mismatch 会拒绝返回 bars）",
            },
        }
        return out

    @staticmethod
    def _csv_error_code(exc: Exception) -> str:
        text = str(exc)
        if "no local cache" in text:
            return "CSV_CACHE_MISSING"
        if "leaves no bar" in text or "no cached rows inside" in text:
            return "PIT_EMPTY"
        if "start must be <= end" in text:
            return "INVALID_WINDOW"
        return "CSV_READ_FAILED"

    @staticmethod
    def _ref_error_code(exc: Exception) -> str:
        text = str(exc)
        if "checksum mismatch" in text:
            return "REF_CHECKSUM_MISMATCH"
        if "no local cache" in text:
            return "CSV_CACHE_MISSING"
        if "checksum" in text or "ref" in text.lower():
            return "INVALID_REF"
        return "REF_UNAVAILABLE"

    # -- 元数据 ------------------------------------------------------------
    def metadata(self, symbol: Any, *, source: Optional[str], adjust: str = "none") -> Dict[str, Any]:
        try:
            src = _require_source(source)
            adj = self._require_adjust(src, adjust)
        except RepositoryError as exc:
            return {"ok": False, "symbol": str(symbol or ""), "error": exc.payload()}
        if src == SOURCE_CSV:
            return self._csv_metadata(symbol, adj)
        try:
            session = self.market_session()
        except RepositoryError as exc:
            return {"ok": False, "source": SOURCE_DUCKDB, "error": exc.payload()}
        try:
            return session.metadata(symbol)
        finally:
            session.close()

    def _csv_metadata(self, symbol: Any, adjust: str) -> Dict[str, Any]:
        from workbench.core import data
        qm = data.qm
        payload: Dict[str, Any] = {"ok": True, "source": SOURCE_CSV, "symbol": str(symbol or ""),
                                   "adjust": adjust, "available": False, "error": None}
        try:
            csv_path, meta_path = qm._cache_paths(symbol, adjust)
            csv_path = Path(csv_path)
            meta_path = Path(meta_path)
            meta = qm._read_meta(meta_path) or {}
        except Exception as exc:
            payload.update({"ok": False, "error": RepositoryError("CSV_READ_FAILED", str(exc)).payload()})
            return payload
        payload["path"] = str(csv_path)
        payload["meta"] = meta
        payload["name"] = meta.get("name") or str(symbol)
        if csv_path.is_file():
            payload["available"] = True
            try:
                frame = qm._read_cache(csv_path)
                if frame is not None and len(frame):
                    days = pd.to_datetime(frame["date"])
                    payload["span"] = {
                        "first": days.min().strftime("%Y-%m-%d"),
                        "last": days.max().strftime("%Y-%m-%d"),
                        "rows": int(len(frame)),
                    }
            except Exception as exc:
                payload["span_error"] = str(exc)
        payload["provenance"] = {
            "source": SOURCE_CSV, "adapter": "quant_mcp.cache_meta",
            "schema_version": SCHEMA_VERSION, "generated_at": _now_iso(),
            "version": self._csv_version(symbol, adjust),
        }
        return payload

    # -- 公司行为 ----------------------------------------------------------
    def company_actions(self, symbol: Any, *, cutoff: Optional[Any] = None) -> Dict[str, Any]:
        try:
            session = self.market_session(cutoff=cutoff)
        except RepositoryError as exc:
            return {"ok": False, "source": SOURCE_DUCKDB, "symbol": str(symbol or ""),
                    "pit_mode": "ex_date_only", "publication_time_available": False,
                    "usable_for_strict_pit": False, "events": [], "error": exc.payload()}
        try:
            return session.company_actions(symbol, cutoff=cutoff)
        finally:
            session.close()

    # -- 历史池（V8.3 reconstruct） ----------------------------------------
    def historical_pool(self, start: Any, end: Any, *, cutoff: Optional[Any], limit: int = 300,
                        detail: str = "summary") -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": False, "source": SOURCE_DUCKDB, "detail": detail, "pool": None,
            "coverage": None, "provenance": None, "error": None,
        }
        try:
            win = self._window(start, end, cutoff)
            if win["cutoff"] is None:
                raise RepositoryError("INVALID_WINDOW", "historical_pool 需要明确 cutoff")
            if detail not in POOL_DETAILS:
                raise RepositoryError("INVALID_DETAIL", "detail 只接受 %s" % (", ".join(POOL_DETAILS),))
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise RepositoryError("INVALID_LIMIT", "limit 必须是正整数")
        except RepositoryError as exc:
            payload["error"] = exc.payload()
            return payload
        from workbench.core import historical_pool as pool_module
        try:
            session = self.market_session(cutoff=win["cutoff"])
        except RepositoryError as exc:
            payload["error"] = exc.payload()
            return payload
        try:
            pool = pool_module.reconstruct(
                win["start"], win["end"], as_of=win["cutoff"], limit=int(limit), con=session._con
            )
        except ValueError as exc:
            session.close()
            payload["error"] = RepositoryError("INVALID_POOL", str(exc)).payload()
            return payload
        except Exception as exc:
            session.close()
            payload["error"] = RepositoryError(
                "DUCKDB_QUERY_FAILED", "%s: %s" % (type(exc).__name__, exc), source=SOURCE_DUCKDB
            ).payload()
            return payload
        finally:
            if not session._closed:
                session.close()
        observed = session.observed()
        payload.update({
            "ok": True,
            "cutoff": win["cutoff"],
            "effective_end": pool.effective_end,
            "pool": self._pool_detail(pool, detail),
            "coverage": {
                "start": pool.start, "end": pool.end, "as_of": pool.as_of,
                "effective_end": pool.effective_end, "limit": pool.limit,
            },
            "provenance": {
                "source": SOURCE_DUCKDB, "adapter": "historical_pool.reconstruct",
                "schema_version": SCHEMA_VERSION, "generated_at": _now_iso(),
                "window": win,
                "version": {"kind": "observed", "reliable": False, "value": None,
                            "db_stat": observed["observed_before"],
                            "note": "DuckDB 活库无内容版本；仅观测库文件 stat"},
                "generation": {"session_id": observed["session_id"], "scope": "transaction",
                               "pinned_transaction": observed["pinned_transaction"]},
            },
        })
        return payload

    def _pool_detail(self, pool: Any, detail: str) -> Dict[str, Any]:
        days = pool.days
        members = pool.members
        day = str(pool.effective_end)[:10]

        def _day_mask(frame: Any) -> Any:
            if frame is None or len(frame) == 0 or "trade_date" not in frame:
                return None
            return pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d") == day

        records: List[Dict[str, Any]] = []
        mask = _day_mask(members)
        if mask is not None and bool(mask.any()):
            records = json.loads(members[mask].to_json(orient="records"))
        selected = 0
        day_mask = _day_mask(days)
        if day_mask is not None and bool(day_mask.any()):
            selected = int(days[day_mask]["selected"].iloc[0])
        out: Dict[str, Any] = {
            "member_count": len(records),
            "selected": selected,
            "days": int(len(days)) if days is not None else 0,
        }
        if detail == "codes":
            out["codes"] = [item.get("thscode") for item in records]
        elif detail == "full":
            out["members"] = records
        return out

    # -- 质量 --------------------------------------------------------------
    def quality(self, symbol: Any, start: Any, end: Any, *, source: Optional[str],
                adjust: str = "none", cutoff: Optional[Any] = None) -> Dict[str, Any]:
        try:
            src = _require_source(source)
            adj = self._require_adjust(src, adjust)
            win = self._window(start, end, cutoff)
        except RepositoryError as exc:
            return {"ok": False, "symbol": str(symbol or ""), "source": source,
                    "adjust": adjust, "error": exc.payload()}
        if src == SOURCE_CSV:
            from workbench.core import data
            try:
                snapshot = data.snapshot(symbol, win["start"], win["end"],
                                         as_of=win["cutoff"], adjust=adj)
            except Exception as exc:
                return {"ok": False, "source": SOURCE_CSV, "symbol": str(symbol or ""),
                        "adjust": adj, "window": win,
                        "error": RepositoryError(self._csv_error_code(exc), str(exc),
                                                 source=SOURCE_CSV).payload()}
            audit = snapshot.get("audit") or {}
            checks = self._csv_checks(audit, win, adj)
            return {
                "ok": True, "source": SOURCE_CSV, "symbol": str(symbol or ""), "adjust": adj,
                "window": win, "status": _overall(checks), "checks": checks, "audit": audit,
                "provenance": self._csv_provenance(symbol, adj, self._csv_version(symbol, adj), win),
            }
        result = self.bars(symbol, win["start"], win["end"], source=SOURCE_DUCKDB,
                           adjust=adj, cutoff=win["cutoff"])
        if not result.get("ok"):
            return result
        checks = self._duckdb_checks(result["bars"], win, adj)
        return {
            "ok": True, "source": SOURCE_DUCKDB, "symbol": str(symbol or ""), "adjust": adj,
            "window": win, "status": _overall(checks), "checks": checks,
            "coverage": result.get("coverage"), "provenance": result.get("provenance"),
        }

    def _csv_checks(self, audit: Dict[str, Any], win: Dict[str, Any], adjust: str) -> List[Dict[str, Any]]:
        rows = int(audit.get("rows_returned") or 0)
        zero_volume = int(audit.get("zero_volume_days") or 0)
        gap = int(audit.get("max_calendar_gap_days") or 0)
        amount_cov = float(audit.get("amount_coverage") or 0.0)
        lookahead = int(audit.get("lookahead_rows") or 0)
        pit_ok = bool(audit.get("pit_ok"))
        adj_lookahead = bool(audit.get("adjustment_lookahead"))
        return [
            {"name": "rows", "ok": rows >= MIN_BARS, "value": rows, "severity": "error",
             "note": "至少 %d 根日线才够 MA60" % MIN_BARS},
            {"name": "pit_ok", "ok": pit_ok, "value": pit_ok, "severity": "error",
             "note": "最后一根不得晚于 cutoff"},
            {"name": "lookahead_rows", "ok": lookahead == 0, "value": lookahead, "severity": "error"},
            {"name": "zero_volume_days",
             "ok": zero_volume <= max(1, int(rows * 0.02)), "value": zero_volume, "severity": "warning"},
            {"name": "max_calendar_gap_days", "ok": gap <= 20, "value": gap, "severity": "warning",
             "note": "超过 20 个日历日无 K 线需人工确认停牌"},
            {"name": "amount_coverage", "ok": amount_cov >= 0.9, "value": round(amount_cov, 4),
             "severity": "warning", "note": "成交额缺失会污染换手/冲击成本"},
            {"name": "adjustment_lookahead", "ok": not adj_lookahead, "value": adj_lookahead,
             "severity": "warning", "note": "qfq 因子来自未来分红，价格水平不是严格 PIT"},
        ]

    def _duckdb_checks(self, frame: pd.DataFrame, win: Dict[str, Any], adjust: str) -> List[Dict[str, Any]]:
        rows = int(len(frame)) if frame is not None else 0
        last = None
        duplicate = 0
        bad_ohlc = 0
        zero_volume = 0
        null_amount = 0
        gap = 0
        if rows:
            days = pd.to_datetime(frame["date"])
            last = days.max().strftime("%Y-%m-%d")
            duplicate = int(days.duplicated().sum())
            high = frame["high"]
            low = frame["low"]
            bad_ohlc = int(((high < frame[["open", "close"]].max(axis=1)) |
                            (low > frame[["open", "close"]].min(axis=1))).fillna(False).sum())
            zero_volume = int((frame["volume"].fillna(0) <= 0).sum())
            null_amount = int(frame["amount"].isna().sum())
            gap = _max_gap_days(frame)
        pit_ok = bool(last is None or last <= win["effective_end"])
        checks = [
            {"name": "rows", "ok": rows >= MIN_BARS, "value": rows, "severity": "error",
             "note": "至少 %d 根日线才够 MA60" % MIN_BARS},
            {"name": "pit_ok", "ok": pit_ok, "value": pit_ok, "severity": "error",
             "note": "最后一根不得晚于 effective_end=%s" % win["effective_end"]},
            {"name": "duplicate_dates", "ok": duplicate == 0, "value": duplicate, "severity": "error"},
            {"name": "bad_ohlc", "ok": bad_ohlc == 0, "value": bad_ohlc, "severity": "error"},
            {"name": "zero_volume", "ok": zero_volume <= max(1, int(rows * 0.02)), "value": zero_volume,
             "severity": "warning"},
            {"name": "null_amount", "ok": null_amount <= int(rows * 0.1), "value": null_amount,
             "severity": "warning", "note": "成交额缺失比例过高"},
            {"name": "max_calendar_gap_days", "ok": gap <= 20, "value": gap, "severity": "warning"},
        ]
        if adjust == "qfq":
            checks.append({"name": "adjust_vintage", "ok": False, "value": "current_snapshot",
                           "severity": "warning", "note": _adjust_note(adjust)})
        elif adjust == "qfq_as_of":
            checks.append({"name": "adjust_vintage", "ok": False, "value": "ex_date_only",
                           "severity": "warning", "note": _adjust_note(adjust)})
        return checks

    # -- 内容指纹（opt-in，整文件） ---------------------------------------
    def market_snapshot_hash(self) -> Dict[str, Any]:
        """整文件 SHA-256。仅当库文件静止（无 WAL）时可作内容指纹；否则拒绝。

        不标 aggregate 指纹为 content：聚合值不抗碰撞。活库的稳定版本应由 update/备份归档 manifest 提供。
        """
        payload: Dict[str, Any] = {
            "ok": False, "source": SOURCE_DUCKDB, "kind": "content_file",
            "method": "full_file_sha256", "value": None, "bytes": None,
            "db_stat": None, "guidance": "活库稳定版本应由 update/备份归档 manifest 提供；"
                                         "本方法只对静止文件做整文件 SHA，需停写且无 WAL",
            "error": None,
        }
        path = self._duckdb_path()
        if not path.is_file():
            payload["error"] = SourceUnavailableError(
                "DuckDB 仓库不存在：%s" % path, db_path=str(path)
            ).payload()
            return payload
        wal = Path(str(path) + ".wal")
        if wal.is_file() and wal.stat().st_size > 0:
            payload["error"] = RepositoryError(
                "SNAPSHOT_WAL_PRESENT",
                "存在未 checkpoint 的 WAL（%s，%d 字节），整文件 SHA 不稳定；"
                "停写并 checkpoint，或对归档文件取 SHA" % (wal, wal.stat().st_size),
                db_path=str(path), wal=str(wal),
            ).payload()
            return payload
        before = _file_stat(path)
        try:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            payload["error"] = RepositoryError("SNAPSHOT_READ_FAILED", str(exc)).payload()
            return payload
        after = _file_stat(path)
        stable = before.get("size") == after.get("size") and before.get("mtime_ns") == after.get("mtime_ns")
        payload["db_stat"] = {"before": before, "after": after}
        payload["bytes"] = after.get("size")
        if not stable:
            payload["error"] = RepositoryError(
                "SNAPSHOT_UNSTABLE",
                "文件在哈希过程中被改写（stat 前后不一致），结果作废；请停写后再取",
                before=before, after=after,
            ).payload()
            return payload
        payload.update({
            "ok": True,
            "value": "sha256:" + digest.hexdigest(),
            "reliable": True,
            "note": "对静止 DuckDB 文件的整文件 SHA；不是逐行审计，也不是历史归档版本",
        })
        return payload


__all__ = [
    "ADJUSTS",
    "BAR_COLUMNS",
    "DataRepository",
    "MarketSession",
    "MIN_BARS",
    "POOL_DETAILS",
    "RAW_BATCH_COLUMNS",
    "RepositoryError",
    "SCHEMA_VERSION",
    "SOURCES",
    "SOURCE_CSV",
    "SOURCE_DUCKDB",
    "SourceUnavailableError",
]
