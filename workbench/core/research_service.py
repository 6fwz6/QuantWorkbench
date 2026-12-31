"""Local application service for research; no Streamlit, HTTP, or AI model calls."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import re
from typing import Any, Callable, Mapping
from uuid import uuid4

from workbench.core import research_engine as engine

SCHEMA = "quantworkbench-research/v1"


@dataclass(frozen=True)
class SingleRequest:
    symbol: str
    window: engine.ResearchWindow
    strategy: dict[str, Any]
    options: engine.BacktestOptions = field(default_factory=engine.BacktestOptions)


@dataclass(frozen=True)
class WfaRequest:
    symbol: str
    window: engine.ResearchWindow
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepRequest:
    window: engine.ResearchWindow
    strategy: str
    spec: dict[str, Any]
    caption: str
    cost_bps: float
    limit: int
    batch: int

    def __post_init__(self):
        if not 1 <= self.limit <= 6000 or not 1 <= self.batch <= 256:
            raise engine.ResearchError("invalid_quota", "海选上限为 6000 只，单批上限为 256 只。")
        if not math.isfinite(self.cost_bps) or self.cost_bps < 0:
            raise engine.ResearchError("invalid_cost", "成本必须为有限非负数。")


def snapshot_caption(snapshot: Mapping[str, Any]) -> str:
    audit = snapshot.get("audit") or {}
    return "本次使用不复权快照：%s → %s · %d 根日线 · 校验 %s" % (
        audit.get("first_bar") or "—", audit.get("last_bar") or "—",
        int(audit.get("rows_returned") or audit.get("rows") or 0), audit.get("frame_sha1_10") or "—",
    )


def _repo_error(result: Mapping[str, Any], fallback: str) -> None:
    issue = result.get("error") or {}
    if result.get("ok") is False:
        code = issue.get("code") if isinstance(issue, Mapping) else None
        message = issue.get("message") if isinstance(issue, Mapping) else None
        raise engine.ResearchError(str(code or result.get("code") or "data_unavailable"),
                                   str(message or fallback))


def _market_frame(market: Any, symbol: str, start: str, end: str) -> Any:
    result = market.bars(symbol, start, end, cutoff=end)
    _repo_error(result, "无法读取证券行情。")
    return result["bars"]


class ResearchService:
    def __init__(self, repository: Any = None):
        if repository is None:
            from workbench.core.data_repository import DataRepository
            repository = DataRepository()
        self.repository = repository

    def prepare_csv(self, symbol: str, window: engine.ResearchWindow) -> engine.PreparedResearch:
        if not isinstance(symbol, str) or not re.fullmatch(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?", symbol, re.I | re.ASCII):
            raise engine.ResearchError("invalid_symbol", "请输入 6 位证券代码或限定交易所的证券代码。")
        snapshot = self.repository.pit_snapshot(symbol, window.start, window.end, cutoff=window.as_of)
        _repo_error(snapshot, "无法生成行情快照。")
        if not (snapshot.get("audit") or {}).get("pit_ok") or not snapshot.get("data_ref"):
            raise engine.ResearchError("pit_rejected", "PIT 审计不通过，拒绝研究计算。")
        prepared = self.repository.prepare_pit_ref(snapshot["data_ref"])
        _repo_error(prepared, "无法验证行情快照。")
        return engine.gate_snapshot(snapshot, prepared, window.effective_end)

    def backtest(self, request: SingleRequest, *, label: str | None = None) -> dict[str, Any]:
        from workbench.core import backtest

        prepared = self.prepare_csv(request.symbol, request.window)
        result = engine.backtest_prepared(prepared, request.strategy, request.options)
        if label is not None:
            result = backtest.save_run(result, prepared.snapshot, label=label, bars=prepared.bars)
        return {"result": result, "snapshot": prepared.snapshot,
                "gate": prepared.gate, "snapshot_caption": snapshot_caption(prepared.snapshot)}

    def wfa(self, request: WfaRequest, *, evaluate_holdout: bool = False,
            progress: engine.Progress | None = None,
            cancel_check: Callable[[], None] | None = None) -> dict[str, Any]:
        inputs = self.prepare_csv(request.symbol, request.window)
        response = self.wfa_prepared(request, inputs, evaluate_holdout=evaluate_holdout,
                                     progress=progress, cancel_check=cancel_check, persist_report=True)
        return self.finalize_wfa(response, inputs, save_report=False)

    @staticmethod
    def wfa_prepared(request: WfaRequest, inputs: engine.PreparedResearch, *,
                     evaluate_holdout: bool = False, progress: engine.Progress | None = None,
                     cancel_check: Callable[[], None] | None = None,
                     persist_report: bool = False) -> dict[str, Any]:
        from workbench.core import validation_engine

        if evaluate_holdout and (not persist_report or cancel_check is not None):
            raise engine.ResearchError("holdout_requires_confirmation", "留出只允许显式同步请求并写入永久登记。")
        options = dict(request.config)
        if "as_of" in options and options["as_of"] != request.window.as_of:
            raise engine.ResearchError("window_mismatch", "WFA 参数截止日与数据截止日不一致。")
        if "symbol" in options and options["symbol"] != request.symbol:
            raise engine.ResearchError("symbol_mismatch", "WFA 参数标的与数据标的不一致。")
        options.update(symbol=request.symbol, as_of=request.window.as_of)
        try:
            cfg = validation_engine.WfaConfig(**options)
        except TypeError as exc:
            raise engine.ResearchError("invalid_config", "WFA 参数无法解析。") from exc
        payload = engine.run_validation(inputs, cfg, progress=progress, persist=persist_report,
                                        record_development=True, evaluate_holdout=evaluate_holdout,
                                        cancel_check=cancel_check)
        if cancel_check:
            cancel_check()
        return {"result": payload, "snapshot_caption": snapshot_caption(inputs.snapshot), "gate": inputs.gate}

    @staticmethod
    def finalize_wfa(response: dict[str, Any], inputs: engine.PreparedResearch, *,
                     save_report: bool = True) -> dict[str, Any]:
        from workbench.core import research_archive, validation_engine

        payload = response["result"]
        if save_report:
            try:
                payload["report_path"] = str(validation_engine.save_report(payload))
            except Exception as exc:
                payload["report_error"] = str(exc)
        payload["research_archive"] = research_archive.archive_wfa(payload, inputs.bars, inputs.snapshot)
        return response

    def sweep(self, request: SweepRequest, *, progress: engine.Progress | None = None,
              cancel_check: Callable[[], None] | None = None, persist: bool = True) -> dict[str, Any]:
        from workbench.core import duckdb_feed, lab_context

        window = request.window.as_dict()
        with self.repository.market_session(cutoff=request.window.effective_end) as market:
            observed = market.observed()
            if not observed.get("pinned_transaction"):
                raise engine.ResearchError("snapshot_not_pinned", "海选必须在同一个只读事务中读取流动性池及行情。")
            pool = market.sweep_pool(request.limit, cutoff=request.window.effective_end)
            symbols = [str(item["symbol"]).strip() for item in pool if str(item.get("symbol") or "").strip()]
            if cancel_check:
                cancel_check()
            run = engine.evaluate_sweep(
                symbols, request.window, request.spec,
                get_bars=lambda key: _market_frame(market, key, request.window.start, request.window.effective_end),
                cost_bps=request.cost_bps, min_bars=int(duckdb_feed.MIN_BARS), batch=request.batch,
                progress=progress, cancel_check=cancel_check,
            )
        if cancel_check:
            cancel_check()
        observed["observed_after"] = market.observed_after
        provenance = {
            "source": "duckdb_daily", "adjust": "none", "database": observed,
            "effective_end": request.window.effective_end,
            "window": window, "pool_as_of": request.window.effective_end,
            "pool_mode": "fixed_at_effective_end", "survivorship_bias": "not_ruled_out",
            "pool_last_day": max((str(item.get("last_day") or "") for item in pool), default=""),
            "pool_rule": "最近 20 个交易日平均成交额，至少 15 个观测；排除 ETF/基金；按成交额降序",
            "pool_requested": len(symbols), "coverage": run["coverage"],
        }
        result = {
            "symbol": "", "run_id": uuid4().hex,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "schema_version": lab_context.SCHEMA_VERSION,
            "archive_schema_version": lab_context.ARCHIVE_SCHEMA_VERSION,
            "source": "duckdb_daily", "window": window, "costs": {"cost_bps": request.cost_bps},
            "limit": request.limit, "requested": request.limit, "spec": dict(request.spec),
            "strategy": request.strategy, "caption": request.caption, **run,
            "robust_pool": lab_context.robust_pool(run), "data_provenance": provenance, "pool_snapshot": pool,
        }
        response = {"result": result, "warnings": []}
        return self.finalize_sweep(response) if persist else response

    @staticmethod
    def finalize_sweep(response: dict[str, Any]) -> dict[str, Any]:
        from workbench.core import lab_context, research_archive

        result, warnings = response["result"], response["warnings"]
        try:
            result["research_archive"] = research_archive.archive_sweep(result, warehouse_identity=result["data_provenance"])
            target = lab_context.sweep_archive_path(result["run_id"])
            result.update(archive_path=str(target), archive_created=not target.is_file())
            lab_context.archive_sweep(result)
        except Exception as exc:
            warnings.append("批次归档失败（当前结果仍保留）：%s" % exc)
        try:
            lab_context.save_sweep(result)
        except Exception as exc:
            warnings.append("海选缓存写入失败（不影响本次结果）：%s" % exc)
        return response

    def portfolio_sample(self, symbols: list[str], window: engine.ResearchWindow, *,
                         benchmark: str | None = None, max_weight: float | None = None,
                         cancel_check: Callable[[], None] | None = None) -> dict[str, Any]:
        from workbench.core import portfolio_research_data

        if not 1 <= len(symbols) <= 100:
            raise engine.ResearchError("invalid_quota", "组合研究要求 1–100 只证券。")
        with self.repository.market_session(cutoff=window.effective_end) as market:
            identity = market.observed()
            if not identity.get("pinned_transaction"):
                raise engine.ResearchError("snapshot_not_pinned", "组合研究需要同一只读事务内的行情。")
            sample = portfolio_research_data.load_sample(
                symbols, window.start, window.effective_end, benchmark=benchmark,
                get_bars=lambda key, start, end, *, as_of: _market_frame(market, key, start, min(end, as_of)),
            )
        identity["observed_after"] = market.observed_after
        if cancel_check:
            cancel_check()
        response = {"provenance": sample.provenance(), "warehouse": identity, "adv": sample.adv,
                    "returns": {"dates": [x.date().isoformat() for x in sample.returns.index],
                                "symbols": list(sample.returns.columns), "values": sample.returns.to_numpy().tolist()}}
        if max_weight is not None:
            effective = portfolio_research_data.effective_cap(max_weight, len(sample.symbols))
            response.update(max_weight=max_weight, effective_max_weight=effective,
                            allocation=portfolio_research_data.compare(sample, max_weight=effective))
        return response

    @staticmethod
    def report(run_id: str) -> dict[str, str]:
        from workbench.core import backtest

        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise engine.ResearchError("invalid_run_id", "仅接受本地回测 ID，不接受任意文件路径。")
        root = backtest.RUN_DIR.resolve()
        candidate = root / (run_id + ".json")
        if candidate.resolve().parent != root or not candidate.is_file():
            raise engine.ResearchError("run_not_found", "指定的本地回测报告不存在。")
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise engine.ResearchError("report_unreadable", "无法读取本地回测报告。") from exc
        return {"run_id": run_id, "html": backtest.build_html_report(payload)}
