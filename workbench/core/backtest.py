# -*- coding: utf-8 -*-
"""Backtest wrapper, run store and self-contained HTML report.

本模块为 backtest 引擎的薄封装，所有信号判定逻辑集中在 scripts/quant_mcp.py，
严禁在此添加旁路策略。
"""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_mcp as qm  # noqa: E402
from workbench.core import backtest_audit, bar_reader, data, research_archive  # noqa: E402

RUN_DIR = ROOT / "reports" / "workbench_runs"


def prepare_ref(data_ref: str) -> Dict[str, Any]:
    """Return the same checksum-verified bars used by the backtest engine."""
    return bar_reader.prepare_pit_ref(data_ref)


def run_backtest(
    data_ref: str,
    strategy_spec: Dict[str, Any],
    cost_bps: float = 10.0,
    t_plus_1: bool = True,
    limit_filter: bool = True,
    initial_cash: float = 1_000_000.0,
    position_pct: float = 1.0,
    trailing_stop_pct: float = 0.0,
    trailing_take_profit_pct: float = 0.0,
    fee_model: Any = None,
    *,
    prepared: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if prepared is not None:
        if not prepared.get("ok") or prepared.get("data_ref") != data_ref:
            raise ValueError("prepared engine bars do not match data_ref")
        bars = prepared["bars"]
        normalized_sha = research_archive.bars_sha256(bars)
        engine = qm.BacktestEngine(
            bars, cost_bps=cost_bps, t_plus_1=t_plus_1, limit_filter=limit_filter,
            initial_cash=initial_cash, position_pct=position_pct,
            trailing_stop_pct=trailing_stop_pct,
            trailing_take_profit_pct=trailing_take_profit_pct, fee_model=fee_model,
        )
        report = engine.run(strategy_spec)
        report.update({
            "data_ref": data_ref, "symbol": prepared.get("symbol"),
            "adjust": prepared.get("adjust"), "data_audit": prepared["data_audit"],
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_provenance": qm.data_fingerprint(bars),
            "normalized_bars_sha256": normalized_sha,
        })
        if engine.fee_model is not None:
            report["fee_model"] = report["constraints"]["fee_model"]
            report["model_label"] = report["constraints"]["model_label"]
            report["cost_mode"] = report["constraints"]["cost_mode"]
        report["audit"] = backtest_audit.audit_run(report, bars=bars, initial_cash=initial_cash)
        return report
    return qm.quant_backtest_run(
        strategy_spec,
        data_ref,
        cost_bps=cost_bps,
        t_plus_1=t_plus_1,
        limit_filter=limit_filter,
        initial_cash=initial_cash,
        position_pct=position_pct,
        trailing_stop_pct=trailing_stop_pct,
        trailing_take_profit_pct=trailing_take_profit_pct,
        fee_model=fee_model,
    )


def run_backtest_frame(
    bars: Any,
    strategy_spec: Dict[str, Any],
    *,
    cost_bps: float = 10.0,
    t_plus_1: bool = True,
    limit_filter: bool = True,
    initial_cash: float = 1_000_000.0,
    position_pct: float = 1.0,
    symbol: str = "",
    compact: bool = True,
) -> Dict[str, Any]:
    """Run the same engine on an in-memory frame (whole-market sweep path).

    The sweep reads bars via ``workbench.core.bar_reader.market_bars``:
    no CSV cache, no SHA fingerprint, no workbench run. Deep research uses
    :func:`run_backtest` with a checked ``data_ref``; walk-forward uses slices of
    a checksum-verified snapshot. Strategy logic lives in ``scripts/quant_mcp.py``.
    """
    engine = qm.BacktestEngine(
        bars,
        cost_bps=float(cost_bps),
        t_plus_1=bool(t_plus_1),
        limit_filter=bool(limit_filter),
        initial_cash=float(initial_cash),
        position_pct=float(position_pct),
    )
    report = engine.run(strategy_spec, compact=bool(compact))
    report["data_ref"] = "memory://%s" % (str(symbol or "unknown"))
    report["symbol"] = str(symbol or "")
    report["data_source"] = "market.duckdb"
    report["data_provenance"] = qm.data_fingerprint(bars)
    if report.get("fills"):
        report["audit"] = backtest_audit.audit_run(
            report, bars=bars, initial_cash=float(initial_cash))
    return report


def save_run(
    result: Dict[str, Any],
    snapshot: Dict[str, Any],
    label: str = "",
    extras: Optional[Dict[str, Any]] = None,
    *,
    bars: Any = None,
    archive_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Keep the report-page payload; freeze the actual engine bars separately."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    audit = snapshot.get("audit", {})
    sha = audit.get("frame_sha1_10", "unknown")
    run_id = uuid4().hex
    path = RUN_DIR / (run_id + ".json")
    archived = research_archive.archive_backtest(
        result, bars, snapshot,
        archive_root=archive_root if archive_root is not None else RUN_DIR / "archive",
    )
    params = {
        "strategy_spec": result.get("strategy"),
        "cost_bps": result.get("constraints", {}).get("cost_bps_per_side"),
        "t_plus_1": result.get("constraints", {}).get("t_plus_1"),
        "limit_filter": result.get("constraints", {}).get("limit_filter"),
        "initial_cash": result.get("constraints", {}).get("initial_cash"),
        "position_pct": result.get("constraints", {}).get("position_pct"),
        "lot": result.get("constraints", {}).get("lot"),
        "trailing_stop_pct": result.get("constraints", {}).get("trailing_stop_pct"),
        "trailing_take_profit_pct": result.get("constraints", {}).get("trailing_take_profit_pct"),
    }
    # Only present when a fee model drove the fills, so default manifests keep
    # exactly the historical parameter set.
    if "fee_model" in (result.get("constraints") or {}):
        params["fee_model"] = result["constraints"]["fee_model"]
        params["model_label"] = result["constraints"].get("model_label")
        params["cost_mode"] = result["constraints"].get("cost_mode")
    manifest = {
        "run_id": run_id,
        "label": label,
        "created_at": datetime.now().astimezone().isoformat(),
        "engine": "dsh-quant BacktestEngine (daily, signal close -> next open)",
        "symbol": snapshot.get("symbol"),
        "name": snapshot.get("name"),
        "period": result.get("period"),
        "data_ref": snapshot.get("data_ref"),
        "data_sha": sha,
        "data_source": snapshot.get("source"),
        "data_audit": audit,
        "parameters": params,
        "metrics": result.get("metrics"),
        "drawdown_attribution": result.get("drawdown_attribution"),
        "constraints": result.get("constraints"),
        "extras": extras or {},
        "reproducible": archived["integrity_ok"] and archived["replay_status"] == "ready",
        **archived,
    }
    payload = {"manifest": manifest, "result": result}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
    return payload


def list_runs() -> List[Dict[str, Any]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    for path in sorted(RUN_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            manifest = payload.get("manifest", {})
        except (OSError, json.JSONDecodeError):
            continue
        m = manifest.get("metrics", {}) or {}
        out.append(
            {
                "run_id": manifest.get("run_id", path.stem),
                "created_at": manifest.get("created_at"),
                "symbol": manifest.get("symbol"),
                "name": manifest.get("name"),
                "period": manifest.get("period"),
                "data_ref": manifest.get("data_ref"),
                "data_sha": manifest.get("data_sha"),
                "strategy": (manifest.get("parameters") or {}).get("strategy_spec"),
                "annual_return": m.get("annual_return"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "trades": m.get("trades"),
                "path": str(path),
            }
        )
    out.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return out


def load_run(run_id: str) -> Dict[str, Any]:
    path = RUN_DIR / (run_id + ".json")
    if not path.exists():
        path = Path(run_id)
    if not path.exists():
        raise FileNotFoundError("run not found: %s" % run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(payload: Dict[str, Any]) -> Dict[str, Any]:
    manifest = payload.get("manifest", {})
    ref = manifest.get("data_ref")
    if "integrity_ok" in manifest:
        path = manifest.get("manifest_path")
        if not path:
            return {"ok": False, "data_ref": ref, "reason": manifest.get("archive_error") or manifest.get("replay_reason")}
        check = research_archive.verify_archive(path, expected_sha256=manifest.get("manifest_sha256"))
        current = payload.get("result") or {}
        try:
            agrees = (check.get("expected_result_sha256") is not None
                      and research_archive.engine_result_sha256(current) == check["expected_result_sha256"])
        except (TypeError, ValueError):
            agrees = False
        return {**check, "ok": bool(check["integrity_ok"] and check["replay_status"] == "ready" and agrees),
                "data_ref": ref, "reason": check.get("archive_error") or check.get("replay_reason")
                or (None if agrees else "report does not match archived engine output")}
    if not ref:
        return {"ok": False, "reason": "manifest has no data_ref"}
    refs = [x.strip() for x in str(ref).split(";") if x.strip()]
    if len(refs) > 1:
        checks = []
        for part in refs:
            try:
                checks.append(data.verify_ref(part))
            except Exception as exc:
                checks.append({"ok": False, "data_ref": part, "reason": str(exc)})
        result_ref = (payload.get("result") or {}).get("data_ref")
        return {
            "ok": all(c.get("ok") for c in checks) and result_ref in (None, ref),
            "multi": True,
            "refs": checks,
            "expected_sha": "+".join(str(c.get("expected_sha")) for c in checks),
            "cache_sha": "+".join(str(c.get("cache_sha")) for c in checks),
            "rows": sum(int(c.get("rows") or 0) for c in checks),
            "data_ref": ref,
            "result_ref_matches": result_ref in (None, ref),
        }
    check = data.verify_ref(ref)
    if not check.get("ok"):
        return check
    result_ref = (payload.get("result") or {}).get("data_ref")
    return {
        "ok": check.get("ok") and (result_ref in (None, ref)),
        "expected_sha": check.get("expected_sha"),
        "cache_sha": check.get("cache_sha"),
        "rows": check.get("rows"),
        "data_ref": ref,
        "result_ref_matches": result_ref in (None, ref),
    }


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return "%.2f%%" % (float(value) * 100.0)
    except (TypeError, ValueError):
        return "-"


def _fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        return ("%%.%df" % digits) % float(value)
    except (TypeError, ValueError):
        return "-"


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _svg_equity(points: List[Dict[str, Any]]) -> str:
    values = [float(p["equity"]) for p in points if p.get("equity") is not None]
    if len(values) < 2:
        return "<p>权益曲线不足两个点</p>"
    width, height, pad = 960, 280, 34
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    coords = []
    n = len(values)
    for i, value in enumerate(values):
        x = pad + (width - 2 * pad) * i / max(n - 1, 1)
        y = height - pad - (value - lo) / span * (height - 2 * pad)
        coords.append((x, y))
    poly = " ".join("%.1f,%.1f" % xy for xy in coords)
    grid = []
    for k in range(5):
        y = pad + (height - 2 * pad) * k / 4
        grid.append(
            '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e7eb" stroke-width="1"/>'
            % (pad, y, width - pad, y)
        )
    first_date = _esc(points[0].get("date", ""))
    last_date = _esc(points[-1].get("date", ""))
    return (
        '<svg viewBox="0 0 %d %d" width="100%%" role="img" aria-label="equity curve">'
        '<rect x="0" y="0" width="%d" height="%d" fill="#ffffff"/>%s'
        '<polyline points="%s" fill="none" stroke="#2563eb" stroke-width="2.4"/>'
        '<text x="%d" y="%d" font-size="12" fill="#6b7280">%s</text>'
        '<text x="%d" y="%d" font-size="12" text-anchor="end" fill="#6b7280">%s</text>'
        '<text x="%d" y="%d" font-size="11" fill="#6b7280">%s</text>'
        '<text x="%d" y="%d" font-size="11" text-anchor="end" fill="#6b7280">%s</text>'
        "</svg>"
    ) % (
        width,
        height,
        width,
        height,
        "".join(grid),
        poly,
        pad,
        height - 10,
        first_date,
        width - pad,
        height - 10,
        last_date,
        pad,
        pad - 10,
        _fmt_num(hi, 2),
        width - pad,
        pad - 10,
        _fmt_num(lo, 2),
    )


def _table(headers: List[str], rows: List[List[Any]]) -> str:
    head = "".join("<th>%s</th>" % _esc(h) for h in headers)
    body = []
    for row in rows:
        body.append(
            "<tr>%s</tr>" % "".join("<td>%s</td>" % _esc(c) for c in row)
        )
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (
        head,
        "".join(body),
    )


def build_html_report(payload: Dict[str, Any]) -> str:
    manifest = payload.get("manifest", {})
    result = payload.get("result", {})
    metrics = result.get("metrics", {}) or {}
    audit = manifest.get("data_audit", {}) or {}
    params = manifest.get("parameters", {}) or {}
    equity = result.get("equity_curve") or []
    if not equity:
        equity = result.get("equity_curve_monthly") or []
        for p in equity:
            if "month" in p and "date" not in p:
                p["date"] = p["month"]

    metric_rows = [
        ["年化收益", _fmt_pct(metrics.get("annual_return"))],
        ["总收益", _fmt_pct(metrics.get("total_return"))],
        ["夏普", _fmt_num(metrics.get("sharpe"))],
        ["最大回撤", _fmt_pct(metrics.get("max_drawdown"))],
        ["交易次数", _fmt_num(metrics.get("trades"), 0)],
        ["回合数", _fmt_num(metrics.get("round_trips"), 0)],
        ["胜率", _fmt_pct(metrics.get("win_rate"))],
        ["在场时间", _fmt_pct(metrics.get("exposure"))],
        ["期末权益", _fmt_num(metrics.get("final_equity"), 2)],
        ["买入持有收益", _fmt_pct(metrics.get("buy_and_hold_return"))],
        ["移动止损出场", _fmt_num(metrics.get("trailing_stop_exits"), 0)],
    ]
    audit_rows = [
        ["data_ref", manifest.get("data_ref")],
        ["frame_sha1_10", audit.get("frame_sha1_10")],
        ["as_of", audit.get("as_of")],
        ["first_bar", audit.get("first_bar")],
        ["last_bar", audit.get("last_bar")],
        ["rows", audit.get("rows_returned")],
        ["lookahead_rows", audit.get("lookahead_rows")],
        ["pit_ok", audit.get("pit_ok")],
        ["window_coverage", audit.get("window_coverage")],
        ["max_calendar_gap_days", audit.get("max_calendar_gap_days")],
        ["zero_volume_days", audit.get("zero_volume_days")],
    ]
    fill_rows = []
    for f in result.get("fills", []) or []:
        fill_rows.append(
            [
                f.get("date"),
                f.get("side"),
                f.get("qty"),
                _fmt_num(f.get("fill_price"), 4),
                _fmt_num(f.get("realized_pnl"), 2),
            ]
        )

    params_json = _esc(json.dumps(params, ensure_ascii=False, indent=2))
    title = "Workbench Report - %s %s" % (
        manifest.get("symbol", ""),
        manifest.get("name", ""),
    )
    html_out = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>%s</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;margin:32px;color:#111827;background:#f9fafb}
main{max-width:1080px;margin:0 auto;background:#fff;padding:28px;border:1px solid #e5e7eb;border-radius:10px}
h1{font-size:24px;margin:0 0 6px} h2{font-size:18px;margin-top:28px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}
.muted{color:#6b7280;font-size:13px} .banner{background:#fff7ed;border:1px solid #fdba74;padding:10px 12px;border-radius:8px;margin:14px 0}
table{border-collapse:collapse;width:100%%;margin:10px 0;font-size:13px} th,td{border:1px solid #e5e7eb;padding:7px 8px;text-align:left}
th{background:#f3f4f6} pre{background:#111827;color:#e5e7eb;padding:14px;border-radius:8px;overflow:auto;font-size:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px} @media(max-width:720px){.grid{grid-template-columns:1fr}}
</style></head><body><main>
<h1>%s</h1>
<div class="muted">run_id: %s | created_at: %s | engine: %s</div>
<div class="banner"><b>DRY-RUN</b>：本报告由本地研究回测生成，不含任何实盘委托；实盘开关保持关闭。</div>
<h2>数据版本与 PIT 审计</h2>
%s
<p class="muted">数据源：%s；参数快照与数据 ref 一并保存，回测结果可按 run_id 复现。</p>
<h2>参数快照</h2><pre>%s</pre>
<h2>核心指标</h2>
<div class="grid">%s%s</div>
<h2>权益曲线</h2>
%s
<h2>交易明细（最多 200 笔）</h2>
%s
<h2>结论边界</h2>
<p class="muted">本报告是研究结果，不是收益承诺。样本内指标、成本假设与滑点假设都可能高估实盘表现；进入实盘前必须人工二次确认。</p>
</main></body></html>""" % (
        _esc(title),
        _esc(title),
        _esc(manifest.get("run_id")),
        _esc(manifest.get("created_at")),
        _esc(manifest.get("engine")),
        _table(["字段", "值"], audit_rows),
        _esc(manifest.get("data_source")),
        params_json,
        _table(["指标", "值"], metric_rows[:5]),
        _table(["指标", "值"], metric_rows[5:]),
        _svg_equity(equity),
        _table(["日期", "方向", "数量", "成交价", "已实现盈亏"], fill_rows),
    )

    extras = manifest.get("extras") or {}
    baseline = extras.get("trailing_baseline") or {}
    if baseline:
        base = baseline.get("metrics") or {}
        current = metrics

        def _delta_pct(key: str) -> str:
            a, b = current.get(key), base.get(key)
            if a is None or b is None:
                return "-"
            return "%+.2f pct" % ((float(a) - float(b)) * 100.0)

        def _delta_num(key: str) -> str:
            a, b = current.get(key), base.get(key)
            if a is None or b is None:
                return "-"
            return "%+.3f" % (float(a) - float(b))

        cmp_rows = [
            ["总收益", _fmt_pct(current.get("total_return")),
             _fmt_pct(base.get("total_return")), _delta_pct("total_return")],
            ["年化收益", _fmt_pct(current.get("annual_return")),
             _fmt_pct(base.get("annual_return")), _delta_pct("annual_return")],
            ["夏普", _fmt_num(current.get("sharpe")),
             _fmt_num(base.get("sharpe")), _delta_num("sharpe")],
            ["最大回撤", _fmt_pct(current.get("max_drawdown")),
             _fmt_pct(base.get("max_drawdown")), _delta_pct("max_drawdown")],
            ["交易次数", _fmt_num(current.get("trades"), 0),
             _fmt_num(base.get("trades"), 0), _delta_num("trades")],
            ["胜率", _fmt_pct(current.get("win_rate")),
             _fmt_pct(base.get("win_rate")), _delta_pct("win_rate")],
            ["移动止损出场", _fmt_num(current.get("trailing_stop_exits"), 0),
             _fmt_num(base.get("trailing_stop_exits"), 0), "-"],
        ]
        events = ((result.get("trailing_stop") or {}).get("events") or [])[:30]
        event_rows = [
            [e.get("entry_date"), e.get("exit_date"), _fmt_num(e.get("entry_price"), 4),
             _fmt_num(e.get("peak_price"), 4), _fmt_num(e.get("exit_price"), 4),
             _fmt_pct(e.get("return"))]
            for e in events
        ]
        event_html = ""
        if event_rows:
            event_html = (
                "<h3>移动止损出场明细（最多 30 笔）</h3>"
                + _table(["买入日", "卖出日", "买入价", "峰值", "卖出价", "收益"], event_rows)
            )
        trailing_params = extras.get("trailing_params") or {}
        section = (
            "<h2>移动止损对比</h2>"
            "<p class=\"muted\">参数：移动止损 %s，移动止盈激活阈值 %s。"
            "触发在收盘确认、下一根开盘成交；T+1、一字板与双边成本照常生效。</p>"
            "%s%s"
            "<p class=\"muted\">对比为同一 data_ref、同一成本与同一撮合口径，"
            "差异只来自移动止损。回撤下降通常以收益和胜率为代价，不能只看回撤。</p>"
        ) % (
            _esc(trailing_params.get("stop_pct", "-")),
            _esc(trailing_params.get("take_profit_pct", "-")),
            _table(["指标", "带移动止损", "关闭移动止损", "差值"], cmp_rows),
            event_html,
        )
        html_out = html_out.replace("</main>", section + "</main>")
    return html_out
