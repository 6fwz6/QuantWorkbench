"""UI-free research coordination. Existing backtest and validation rules are authoritative.

This module accepts prepared data or an explicit bar reader and never accesses a
session. Persistence, source selection, and task ownership belong to the service.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Callable, Mapping

Progress = Callable[[int, int], None]


class ResearchError(ValueError):
    """Domain failure with a stable, serializable error code."""

    def __init__(self, code: str, message: str, *, details: tuple[str, ...] = ()):
        super().__init__(message)
        self.code = code
        self.details = details

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "details": list(self.details)}


@dataclass(frozen=True)
class ResearchWindow:
    start: str
    end: str
    as_of: str

    def __post_init__(self) -> None:
        try:
            days = tuple(date.fromisoformat(str(value).strip())
                         for value in (self.start, self.end, self.as_of))
        except ValueError as exc:
            raise ResearchError("invalid_window", "请用 YYYY-MM-DD 填写开始日期、结束日期和决策日。") from exc
        if days[0] > min(days[1:]):
            raise ResearchError("invalid_window", "开始日期晚于有效结束日；请修改结束日期或决策日。")
        for name, day in zip(("start", "end", "as_of"), days):
            object.__setattr__(self, name, day.isoformat())

    @property
    def effective_end(self) -> str:
        return min(self.end, self.as_of)

    def as_dict(self) -> dict[str, str]:
        return {**asdict(self), "effective_end": self.effective_end}


@dataclass(frozen=True)
class BacktestOptions:
    cost_bps: float = 10.0
    t_plus_1: bool = True
    limit_filter: bool = True
    initial_cash: float = 1_000_000.0
    position_pct: float = 1.0
    trailing_stop_pct: float = 0.0
    trailing_take_profit_pct: float = 0.0
    fee_model: Any = None

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class PreparedResearch:
    snapshot: dict[str, Any]
    prepared: dict[str, Any]
    gate: dict[str, Any]

    @property
    def data_ref(self) -> str:
        return self.snapshot["data_ref"]

    @property
    def bars(self) -> Any:
        return self.prepared["bars"]

    def require_valid(self) -> None:
        if not self.gate.get("ok"):
            raise ResearchError("data_gate", "数据体检不通过，已阻止研究计算。",
                                details=tuple(self.gate.get("blocking") or ()))


def gate_snapshot(snapshot: dict[str, Any], prepared: dict[str, Any], cutoff: str) -> PreparedResearch:
    from workbench.core import preflight

    if not (snapshot.get("audit") or {}).get("pit_ok"):
        raise ResearchError("pit_rejected", "PIT 审计不通过，拒绝研究计算。")
    if not prepared.get("ok") or prepared.get("data_ref") != snapshot.get("data_ref"):
        raise ResearchError("snapshot_mismatch", "行情快照和校验引用不一致。")
    return PreparedResearch(snapshot, prepared, preflight.check_bars(prepared["bars"], as_of=cutoff))


def backtest_prepared(inputs: PreparedResearch, strategy: Mapping[str, Any],
                      options: BacktestOptions) -> dict[str, Any]:
    from workbench.core import backtest

    inputs.require_valid()
    return backtest.run_backtest(inputs.data_ref, dict(strategy), prepared=inputs.prepared,
                                 **options.as_dict())


def run_validation(inputs: PreparedResearch, cfg: Any, *, progress: Progress | None = None,
                   persist: bool = False, evaluate_holdout: bool = False,
                   record_development: bool = False,
                   cancel_check: Callable[[], None] | None = None) -> dict[str, Any]:
    from workbench.core import validation_engine

    inputs.require_valid()
    return validation_engine.run_wfa(
        str(cfg.symbol), cfg, data_ref=inputs.data_ref, bars=inputs.bars, progress=progress,
        persist=persist, evaluate_holdout=evaluate_holdout,
        record_development=record_development, cancel_check=cancel_check,
    )


def pick_metric(result: Any, key: str, default: Any = None) -> Any:
    if not isinstance(result, dict):
        return default
    for source in (result.get("metrics"), result.get("report"), result, result.get("manifest")):
        if isinstance(source, dict) and source.get(key) is not None:
            return source[key]
    return default


def evaluate_sweep(symbols: list[str], window: ResearchWindow, strategy: dict[str, Any], *,
                   get_bars: Callable[[str], Any], cost_bps: float, min_bars: int,
                   batch: int, progress: Progress | None = None,
                   cancel_check: Callable[[], None] | None = None) -> dict[str, Any]:
    """Run the existing fixed-universe sweep with bounded, per-symbol error isolation."""
    import time
    from workbench.core import backtest, preflight

    if not symbols:
        raise ResearchError("empty_pool", "截止日前没有足够的本地 DuckDB 日线来构建流动性池。")
    funnel = {"requested": len(symbols), "missing": 0, "short": 0, "other": 0, "min_bars": min_bars}
    health: dict[str, Any] = {"checked": 0, "passed": 0, "blocked": 0, "warned": 0,
                              "blocked_samples": [], "warning_samples": []}
    rows, errors = [], []
    started = time.monotonic()
    stride = max(1, batch)
    for index, symbol in enumerate(symbols, start=1):
        if cancel_check:
            cancel_check()
        try:
            bars = get_bars(symbol)
            if len(bars) == 0:
                funnel["missing"] += 1
                errors.append({"symbol": symbol, "error": "DuckDB 无该区间日线"})
            elif len(bars) < min_bars:
                funnel["short"] += 1
                errors.append({"symbol": symbol, "error": "日线不足 %d 根" % min_bars})
            else:
                gate = preflight.check_bars(bars, as_of=window.effective_end)
                health["checked"] += 1
                if not gate.get("ok"):
                    health["blocked"] += 1
                    if len(health["blocked_samples"]) < 20:
                        health["blocked_samples"].append({"symbol": symbol, "blocking": list(gate.get("blocking") or [])[:3]})
                    funnel["other"] += 1
                    errors.append({"symbol": symbol, "error": "数据体检不通过：" + "；".join(gate.get("blocking") or [])[:300]})
                else:
                    health["passed"] += 1
                    if gate.get("warnings"):
                        health["warned"] += 1
                        if len(health["warning_samples"]) < 20:
                            health["warning_samples"].append({"symbol": symbol, "warnings": list(gate["warnings"])[:3]})
                    run = backtest.run_backtest_frame(
                        bars, strategy, cost_bps=cost_bps, t_plus_1=True, limit_filter=True,
                        initial_cash=1e6, position_pct=1.0, symbol=symbol,
                    )
                    rows.append({"symbol": symbol, **{key: pick_metric(run, key) for key in
                                ("total_return", "sharpe", "max_drawdown", "trades")}})
        except Exception as exc:  # keep V8.3's per-symbol failure accounting
            funnel["other"] += 1
            errors.append({"symbol": symbol, "error": str(exc)})
        # The cancellation/progress signal must never be reported as a symbol failure.
        if progress and (index % stride == 0 or index == len(symbols)):
            progress(index, len(symbols))
    funnel.update(ran=len(rows), dropped=len(errors), elapsed_seconds=round(time.monotonic() - started, 2),
                  data_gate_checked=health["checked"], data_gate_blocked=health["blocked"],
                  data_gate_warned=health["warned"])
    valid = sum(row.get("total_return") is not None and row.get("sharpe") is not None for row in rows)
    coverage = {"requested": len(symbols), "returned": len(rows), "valid": valid, "errors": len(errors),
                **{key: funnel[key] for key in ("missing", "short", "other")},
                "coverage_ratio": len(rows) / len(symbols), "valid_coverage_ratio": valid / len(symbols),
                "data_gate_blocked": health["blocked"], "no_failures": not errors}
    health["skipped_before_gate"] = funnel["missing"] + funnel["short"]
    return {"rows": rows, "errors": errors, "funnel": funnel, "coverage": coverage, "data_health": health}
