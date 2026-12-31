"""Built-in handlers for the local research queue. No user-provided executable hooks."""
from __future__ import annotations

import atexit
from dataclasses import asdict, fields, is_dataclass
from datetime import date, datetime
import math
from pathlib import Path
import re
from time import monotonic
from typing import Any, Callable

from workbench.core import research_engine as engine
from workbench.core import research_service as service

_HANDLERS_MODULE = "workbench.core.research_jobs"
_SYMBOL = re.compile(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?", re.ASCII | re.I)


def _fail(message: str) -> None:
    raise engine.ResearchError("invalid_request", message)


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(name + " 必须是 JSON 对象。")
    return dict(value)


def _allowed(request: dict[str, Any], *fields_: str) -> None:
    if set(request) - set(fields_):
        _fail("任务包含不支持的字段。")


def _symbol(value: Any) -> str:
    if not isinstance(value, str) or not _SYMBOL.fullmatch(value):
        _fail("任务标的必须是六位证券代码，可含交易所后缀。")
    return value.upper()


def _symbols(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        _fail("标的数量超出任务配额。")
    return list(dict.fromkeys(_symbol(key) for key in value))


def _window(value: Any) -> engine.ResearchWindow:
    data = _object(value, "window")
    if set(data) != {"start", "end", "as_of"}:
        _fail("窗口必须恰好包含 start、end、as_of。")
    window = engine.ResearchWindow(**data)
    if (date.fromisoformat(window.effective_end) - date.fromisoformat(window.start)).days > 12_000:
        _fail("窗口长度超出本地任务配额。")
    return window


def _strategy(value: Any) -> dict[str, Any]:
    options = _object(value, "strategy")
    if options.get("type") not in {"buy_and_hold", "bollinger_rsi", "momentum_breakout"}:
        _fail("后台仅接受内建研究策略；不接受外部信号路径或运行脚本。")
    return options


def _number(value: Any, *, name: str, lower: float, upper: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(name + " 必须为数字。")
    if not math.isfinite(value) or not lower <= value <= upper:
        _fail(name + " 超出允许范围。")
    return float(value)


def _integer(value: Any, *, name: str, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        _fail(name + " 必须是范围内的整数。")
    return value


def json_value(value: Any) -> Any:
    """Explicit wire encoding. Undefined numeric statistics are JSON null, never 0."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("研究服务只接受字符串对象键")
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if type(value).__module__.startswith("numpy"):
        if getattr(value, "ndim", 0) == 0:
            return json_value(value.item())
        return json_value(value.tolist())
    raise TypeError("研究结果包含未定义的序列化类型：%s" % type(value).__name__)


def _tick(ctx: Any, label: str, *, check: bool = True, rate_eta: bool = False) -> Callable[[int, int], None]:
    started_at = monotonic()

    def update(done: int, total: int) -> None:
        if check:
            ctx.check_cancel()
        message = "%s %d/%d" % (label, done, total)
        if rate_eta and done > 0:
            rate = done / max(monotonic() - started_at, 0.001)
            remaining = max(total - done, 0) / rate
            eta = "%d 秒" % math.ceil(remaining) if remaining < 60 else "约 %d 分钟" % math.ceil(remaining / 60)
            message += "｜%.1f 只/秒｜预计剩余 %s" % (rate, eta)
        ctx.report(0.08 + 0.82 * min(1.0, done / max(total, 1)), message)
    return update


def single(ctx, request: dict[str, Any]) -> dict[str, Any]:
    from workbench.core import backtest

    _allowed(request, "symbol", "window", "strategy", "options", "label")
    spec = _strategy(request.get("strategy"))
    window = _window(request.get("window"))
    options = _object(request.get("options", {}), "options")
    if set(options) - {field.name for field in fields(engine.BacktestOptions)}:
        _fail("回测包含未知选项。")
    for name, low, high in (("cost_bps", 0, 10000), ("initial_cash", 1, 1e12), ("position_pct", 0, 1),
                            ("trailing_stop_pct", 0, 1), ("trailing_take_profit_pct", 0, 10)):
        if name in options:
            options[name] = _number(options[name], name=name, lower=low, upper=high)
    for name in ("t_plus_1", "limit_filter"):
        if name in options and type(options[name]) is not bool:
            _fail(name + " 必须为布尔值。")
    label = request.get("label")
    if label is not None and (not isinstance(label, str) or len(label) > 100):
        _fail("报告标签必须为不超过 100 字的文本。")
    ctx.report(0.08, "核对未复权快照")
    data = service.ResearchService().prepare_csv(_symbol(request.get("symbol")), window)
    ctx.check_cancel()
    result = engine.backtest_prepared(data, spec, engine.BacktestOptions(**options))
    ctx.report(0.90, "成交与净值计算完成")
    ctx.check_cancel()
    if label is not None:
        with ctx.commit_boundary():
            result = backtest.save_run(result, data.snapshot, label=label, bars=data.bars)
    return {"result": result, "snapshot_caption": service.snapshot_caption(data.snapshot), "gate": data.gate}


def wfa(ctx, request: dict[str, Any]) -> dict[str, Any]:
    _allowed(request, "symbol", "window", "config")
    symbol, window = _symbol(request.get("symbol")), _window(request.get("window"))
    config = _object(request.get("config", {}), "config")
    for key, bounds in {"workers": (1, 4), "train_days": (1, 6000), "test_days": (1, 6000),
                        "step_days": (1, 6000), "gap_days": (0, 6000), "holdout_days": (0, 6000),
                        "overfit_cells": (1, 40)}.items():
        if key in config:
            _integer(config[key], name=key, lower=bounds[0], upper=bounds[1])
    if "wall_clock_budget_s" in config:
        _number(config["wall_clock_budget_s"], name="wall_clock_budget_s", lower=1, upper=900)
    runner = service.ResearchService()
    ctx.report(0.05, "验证行情；开始计算前先登记开发接触区间")
    inputs = runner.prepare_csv(symbol, window)
    ctx.check_cancel()
    result = runner.wfa_prepared(service.WfaRequest(symbol, window, config), inputs,
                                 progress=_tick(ctx, "开发窗", check=False), cancel_check=ctx.check_cancel)
    ctx.report(0.94, "写入本地 WFA 及重放归档")
    with ctx.commit_boundary():
        return runner.finalize_wfa(result, inputs)


def sweep(ctx, request: dict[str, Any]) -> dict[str, Any]:
    _allowed(request, "window", "strategy", "spec", "caption", "cost_bps", "limit", "batch")
    strategy = request.get("strategy")
    caption = request.get("caption")
    if not isinstance(strategy, str) or not isinstance(caption, str) or len(caption) > 140:
        _fail("海选策略或标题无效。")
    params = service.SweepRequest(
        _window(request.get("window")), strategy, _strategy(request.get("spec")), caption,
        _number(request.get("cost_bps", 10.0), name="cost_bps", lower=0, upper=10000),
        _integer(request.get("limit", 200), name="limit", lower=1, upper=6000),
        _integer(request.get("batch", 50), name="batch", lower=1, upper=256),
    )
    ctx.report(0.04, "锁定同一只读事务的流动性池")
    runner = service.ResearchService()
    result = runner.sweep(params, progress=_tick(ctx, "回测标的", rate_eta=True), cancel_check=ctx.check_cancel, persist=False)
    ctx.report(0.94, "归档海选及数据覆盖")
    with ctx.commit_boundary():
        return runner.finalize_sweep(result)


def scan(ctx, request: dict[str, Any]) -> dict[str, Any]:
    from workbench.core import param_scan

    _allowed(request, "symbol", "window", "options")
    params = _object(request.get("options", {}), "options")
    _allowed(params, "strategy", "periods", "multipliers", "rsi_window", "rsi_entry", "rsi_exit",
             "cost_bps", "t_plus_1", "limit_filter", "initial_cash", "position_pct", "breakout_windows",
             "adx_thresholds", "adx_window", "fast_ma", "slow_ma")
    strategy = params.get("strategy", param_scan.STRATEGY_BOLLINGER)
    if strategy not in {param_scan.STRATEGY_BOLLINGER, param_scan.STRATEGY_MOMENTUM}:
        _fail("只接受布林带或动量策略网格。")
    for key in ("periods", "multipliers", "breakout_windows", "adx_thresholds"):
        if key in params and (not isinstance(params[key], list) or not 1 <= len(params[key]) <= 20):
            _fail("每个网格轴最多 20 个值。")
    inputs = service.ResearchService().prepare_csv(_symbol(request.get("symbol")), _window(request.get("window")))
    inputs.require_valid()
    ctx.check_cancel()
    result = param_scan.run_scan(inputs.data_ref, **params, workers=1, prepared=inputs.prepared,
                                 progress=_tick(ctx, "参数格"))
    ctx.check_cancel()
    return {"result": result, "gate": inputs.gate, "snapshot_caption": service.snapshot_caption(inputs.snapshot)}


def portfolio(ctx, request: dict[str, Any]) -> dict[str, Any]:
    _allowed(request, "symbols", "window", "benchmark", "max_weight")
    benchmark = _symbol(request["benchmark"]) if request.get("benchmark") else None
    max_weight = (_number(request["max_weight"], name="max_weight", lower=0.001, upper=1)
                  if "max_weight" in request else None)
    ctx.report(0.08, "对齐组合日收益，无行情不填零")
    return service.ResearchService().portfolio_sample(
        _symbols(request.get("symbols"), limit=100), _window(request.get("window")),
        benchmark=benchmark, max_weight=max_weight, cancel_check=ctx.check_cancel)


def report(ctx, request: dict[str, Any]) -> dict[str, str]:
    _allowed(request, "run_id")
    ctx.report(0.12, "读取本地回测 ID")
    ctx.check_cancel()
    return service.ResearchService.report(request.get("run_id"))


def _update_args(request: dict[str, Any], *, live: bool = False):
    keys = ("allow_network",) if live else ()
    _allowed(request, "mode", "symbols", "target", *keys)
    if live and request.get("allow_network") is not True:
        _fail("真实行情更新须明确允许联网和写入本地缓存。")
    mode = request.get("mode", "watchlist")
    if mode not in {"watchlist", "symbols", "all"}:
        _fail("更新范围必须是自选、指定标的或全部现有缓存。")
    symbols = _symbols(request.get("symbols"), limit=100) if mode == "symbols" else None
    if mode != "symbols" and "symbols" in request:
        _fail("指定证券代码必须使用 symbols 模式。")
    target = request.get("target")
    if target is not None:
        target = date.fromisoformat(target).isoformat()
    return mode, symbols, target


def update_preview(ctx, request: dict[str, Any]) -> dict[str, Any]:
    from workbench.core import data_update_v84

    mode, symbols, target = _update_args(request)
    ctx.report(0.10, "检查更新范围；预演不联网、不改写行情")
    plan = data_update_v84.build_plan(data_update_v84.paths_for(), mode=mode, symbols=symbols, target=target)
    ctx.check_cancel()
    return {"result": plan.to_dict(), "operation": "preview"}


def update_apply(ctx, request: dict[str, Any]) -> dict[str, Any]:
    from workbench.core import data_update_v84

    mode, symbols, target = _update_args(request, live=True)
    ctx.check_cancel()
    paths = data_update_v84.paths_for()
    ctx.report(0.02, "确定目标交易日与待更新缓存")
    plan = data_update_v84.build_plan(paths, mode=mode, symbols=symbols, target=target)
    ctx.check_cancel()

    def progress(done, total, symbol, phase):
        ctx.report(0.05 + 0.90 * min(1.0, done / max(total, 1)), "%s · %s (%d/%d)" % (
            phase, symbol, done, total))

    report = data_update_v84.run_plan(
        paths, plan, source=data_update_v84.LiveSource(), allow_production=True,
        recover_on_start=False, cancel_check=lambda: ctx.cancelled,
        commit_context=lambda: ctx.commit_boundary("替换已校验的日线 CSV 缓存"), progress=progress,
    )
    ctx.log("更新批次 %s · %s" % (report["run_id"], report["status"]))
    if report["status"] == "cancelled" or (ctx.cancelled and not report["committed_views"]):
        ctx.check_cancel()
    # Preserve business-level partial/failure receipts. Queue completion means delivery, not update success.
    return {"result": report, "operation": "apply"}


def _wire(handler):
    def call(ctx, payload):
        try:
            value = json_value(handler(ctx, payload))
        except engine.ResearchError as exc:
            ctx.log(exc.code + ": " + str(exc), level="error")
            for detail in exc.details:
                ctx.log(detail, level="error")
            raise
        return {"schema": service.SCHEMA, **value}
    return call


HANDLERS = {name: _wire(fn) for name, fn in {
    "research.backtest": single, "research.wfa": wfa, "research.sweep": sweep, "research.scan": scan,
    "research.portfolio": portfolio, "research.report": report,
    "data.update-preview": update_preview, "data.update": update_apply,
}.items()}


def local_manager():
    from workbench.core import task_manager

    root = Path(__file__).resolve().parents[2] / "reports" / "tasks_v84"
    return task_manager.get_manager(root / "queue.sqlite3", root_dir=root / "runs",
                                    handler_modules=(_HANDLERS_MODULE,), max_concurrent=1)


@atexit.register
def _shutdown_local_queue() -> None:
    from workbench.core import task_manager
    task_manager.shutdown_managers()
