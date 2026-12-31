"""V7.4.0: explicit backtest conclusions for the AI Prompt.

The Prompt used to carry six tables and no sentence, so models wrote
"no backtest conclusion". This module derives one deterministic line per
evidence layer. It never invents a number: every value is copied from a
payload, and a missing payload yields an explicit "not computed" line
instead of silence.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "v7.3.0"

PRIORITY_NOTE = (
    "> 证据优先级：WFA 样本外拼接 > Hold-Out 留出 > 7:3 样本外 > 400 组参数面 > 单格全样本。"
    "低优先级不得推翻高优先级；样本外笔数 < 5（统计力不足）的格子不得作为选参依据。"
)

LEVEL_ICON = {"green": "✅", "yellow": "⚠️", "red": "❌", "grey": "⬜"}


def _num(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _first(item: Any, *keys: str) -> Any:
    """First non-empty value among aliases (payloads differ per scan version)."""
    if not isinstance(item, dict):
        return None
    for key in keys:
        value = item.get(key)
        if value is not None and value != "":
            return value
    return None


def _signed(value: Any, digits: int = 2) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%+." + str(int(digits)) + "f") % out


def _pct(value: Any, digits: int = 2) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%+." + str(int(digits)) + "f%%") % (out * 100.0)


def _plain_pct(value: Any, digits: int = 2) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return ("%." + str(int(digits)) + "f%%") % (out * 100.0)


def _int(value: Any) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    return "%d" % int(round(out))


def _raw(value: Any) -> str:
    out = _num(value)
    if out is None:
        return "缺失"
    if abs(out - round(out)) < 1e-9:
        return "%d" % int(round(out))
    return "%.2f" % out


def dual_conclusion(dual: Any) -> Dict[str, Any]:
    """Compare the two silently backtested strategies and say which won."""
    payload = dual if isinstance(dual, dict) else {}
    items = [item for item in (payload.get("strategies") or []) if isinstance(item, dict)]
    lines: List[str] = []
    alive: List[Dict[str, Any]] = []
    for item in items:
        label = str(item.get("label") or item.get("key") or "策略")
        metrics = item.get("metrics") or {}
        if not item.get("ok"):
            lines.append("- %s：回测未完成（%s），本节不得编造收益。" % (
                label, str(item.get("error") or "原因未知")))
            continue
        alive.append(item)
        # The scorecard table in Section 3 already carries every metric; only the
        # legs that failed need a line here, plus the comparison below.
        _ = metrics
    window = payload.get("window") or {}
    if window.get("first") and window.get("last"):
        lines.append(
            "- 区间 %s ~ %s（%s 根日线）；口径：单边成本 10 bps、T+1、一字板过滤、初始资金为账户本金。"
            % (str(window.get("first")), str(window.get("last")), _int(window.get("bars"))))
    winner: Optional[str] = None
    spread: Optional[float] = None
    if len(alive) >= 2:
        def _rank(item: Dict[str, Any]) -> float:
            value = _num((item.get("metrics") or {}).get("sharpe"))
            return -9.999 if value is None else value

        ranked = sorted(alive, key=_rank, reverse=True)
        best, worst = ranked[0], ranked[-1]
        best_label = str(best.get("label") or best.get("key") or "策略")
        worst_label = str(worst.get("label") or worst.get("key") or "策略")
        best_m = best.get("metrics") or {}
        worst_m = worst.get("metrics") or {}
        best_s = _num(best_m.get("sharpe"))
        worst_s = _num(worst_m.get("sharpe"))
        if best_s is not None and worst_s is not None:
            spread = best_s - worst_s
        best_ret = _num(best_m.get("total_return"))
        worst_ret = _num(worst_m.get("total_return"))
        ret_spread = (best_ret - worst_ret) if (best_ret is not None and worst_ret is not None) else None
        winner = best_label
        lines.append(
            "- 对比：%s 夏普 %s / 收益 %s；%s 夏普 %s / 收益 %s；夏普差 %s，收益差 %s。"
            % (best_label, _signed(best_m.get("sharpe"), 3), _pct(best_ret),
               worst_label, _signed(worst_m.get("sharpe"), 3), _pct(worst_ret),
               _signed(spread, 3), _pct(ret_spread)))
        lines.append(
            "- 结论：本区间更优的是【%s】；两者都是可复现的历史回测，"
            "是否可交易以下方 WFA 样本外判决为准，不得只凭总收益下结论。" % best_label)
        lines.append(
            "- 口径区分：第 3 节【回测表现】是风险体检用的单次回测（默认费用模型 + 分批止盈/ATR 管理出场），"
            "本节是冻结参数、单边 10 bps、不做移动止损的双策略对照；两处笔数与收益不同属正常口径差异，"
            "判断“能不能买”一律以本节 WFA 与【回测结论】为准，不得把两套数字混用。")
    if not items:
        lines.append("- 双策略回测未执行（无可用数据），不得编造任何收益、回撤或夏普。")
    return {"available": bool(alive), "lines": lines, "winner": winner, "spread": spread}


def wfa_conclusion(payload: Any, label: str = "策略") -> Dict[str, Any]:
    """One WFA line: verdict plus the four numbers the verdict was built from."""
    data = payload if isinstance(payload, dict) else {}
    if not data or str(data.get("status") or "") in ("", "error"):
        return {"available": False, "level": "grey", "result": None,
                "line": "- %s：本次未取得 WFA 报告（未检验不等于通过）。" % label}
    metrics = data.get("metrics") or {}
    try:
        from workbench.core import verdict as verdict_mod
        result = verdict_mod.verdict_from_wfa(data)
        decay_text = verdict_mod.decay_phrase(metrics.get("decay"))
    except Exception:  # noqa: BLE001 - a broken adapter must not break the prompt
        result = {}
        decay_text = _pct(metrics.get("decay"))
    level = str(result.get("level") or "grey")
    line = (
        "- %s：%s %s｜OOS 夏普 %s｜IS→OOS %s｜%s 窗｜覆盖率 %s｜OOS 收益 %s｜OOS 回撤 %s"
        % (label, LEVEL_ICON.get(level, "⬜"), str(result.get("label") or "数据不足，未判决"),
           _signed(metrics.get("oos_sharpe"), 3), decay_text,
           _int(metrics.get("windows")), _plain_pct(metrics.get("coverage")),
           _pct(metrics.get("oos_total_return")), _plain_pct(metrics.get("oos_max_dd")))
    )
    trades = _num(metrics.get("trades"))
    if trades is not None and trades <= 0.0 and level != "red":
        line += "；判定：样本外零交易，不构成评估证据，不得当作“稳健”或“通过”。"
    elif level == "red":
        line += "；判定：样本外不具备可交易性，技术面买点不得推翻该判决。"
    elif level == "yellow":
        line += "；判定：样本外较弱，只能观察，不得作为入场依据。"
    elif level == "green":
        line += "；判定：样本外指标达标，可作为入场前提之一（仍须服从三闸与风控）。"
    else:
        line += "；判定：数据不足，不得写成“通过”。"
    return {"available": True, "level": level, "line": line, "result": result,
            "oos_sharpe": metrics.get("oos_sharpe"), "decay": metrics.get("decay")}


def regime_conclusion(payload: Any) -> Dict[str, Any]:
    """Per-regime evidence: a strategy that only works in one regime is fragile."""
    data = payload if isinstance(payload, dict) else {}
    regimes = data.get("regimes") or {}
    if not regimes:
        return {"available": False,
                "line": "- 分环境：未计算（缺权益曲线或环境标签），不得据此断言“全天候”。"}
    parts: List[str] = []
    for name in ("牛市", "震荡市", "熊市"):
        block = regimes.get(name) or {}
        if not isinstance(block, dict) or int(block.get("bars") or 0) == 0:
            parts.append("%s 无样本" % name)
            continue
        if str(block.get("status")) != "ok":
            parts.append("%s 样本不足（%s 根）" % (name, _int(block.get("bars"))))
            continue
        parts.append("%s 夏普 %s（%s 根，回撤 %s）" % (
            name, _signed(block.get("sharpe"), 3), _int(block.get("bars")),
            _plain_pct(block.get("max_drawdown"))))
    tail = ""
    profitable = _num(data.get("profitable_regimes"))
    usable = _num(data.get("usable_regimes"))
    if profitable is not None and usable:
        tail = "；赚钱环境 %s/%s" % (_int(profitable), _int(usable))
        if profitable <= 1 and usable >= 2:
            tail += " → 只在单一环境赚钱，按“环境依赖”处理"
    return {"available": True, "line": "- 分环境：" + "｜".join(parts) + tail + "。"}


def sensitivity_conclusion(payload: Any) -> Dict[str, Any]:
    """Cost ladder: does the edge survive 50 percent higher fees?"""
    data = payload if isinstance(payload, dict) else {}
    rows = [row for row in (data.get("rows") or []) if isinstance(row, dict)]
    if not rows:
        return {"available": False, "collapse": None,
                "line": "- 敏感性：未计算（成本三档未跑），不得假设手续费上调后仍不亏。"}
    parts = []
    for row in rows:
        parts.append("×%s 成本 %s bps → 收益 %s" % (
            _raw(row.get("multiplier")), _int(row.get("cost_bps")),
            _pct(row.get("total_return"))))
    line = "- 敏感性：" + "；".join(parts)
    decay = _num(data.get("decay"))
    if decay is not None:
        line += "；×1.5 档收益缩水 %s" % _plain_pct(decay)
    collapse = bool(data.get("collapse"))
    if collapse:
        line += "；判定：成本略升即崩塌（首次崩塌于 ×%s），脆弱策略不得按当前收益下结论" % (
            _raw(data.get("collapse_at")))
    else:
        line += "；判定：成本上浮 50% 内未崩塌（不等于实盘安全）"
    breakeven = _num(data.get("breakeven_bps"))
    if breakeven is not None:
        line += "；盈亏平衡成本约 %s bps（线性外推）" % _signed(breakeven, 1)
    return {"available": True, "collapse": collapse, "line": line + "。"}


def sweep_conclusion(sweep: Any = None, symbol: Any = "") -> Dict[str, Any]:
    """Where this symbol sits inside the last frozen-parameter market sweep."""
    try:
        from workbench.core import lab_context
        info = lab_context.sweep_position(symbol, sweep)
    except Exception:  # noqa: BLE001 - sweep cache is optional evidence
        info = {}
    if not isinstance(info, dict) or not info.get("available"):
        return {"available": False,
                "line": "- 全市场定位：海选缓存缺失或该标的不在池内（未验证，不得当作通过或失败）。"}
    pct = _num(info.get("top_pct"))
    rank_txt = "%s/%s" % (_int(info.get("rank")), _int(info.get("total")))
    if pct is None:
        pos = "分位缺失"
    elif pct > 50.0:
        pos = "后 %.1f%%" % (100.0 - pct)
    else:
        pos = "前 %.1f%%" % pct
    line = (
        "- 全市场定位：%s 只冻结参数海选中排名 %s（%s），本股收益 %s；"
        "海选正收益占比 %s；稳健池 %s 只，本股%s。"
        % (_int(info.get("total")), rank_txt, pos, _pct(info.get("total_return")),
           _plain_pct(info.get("positive_ratio")), _int(info.get("robust_pool_size")),
           "在池内" if info.get("in_robust_pool") else "不在池内"))
    line = line.rstrip("。")
    if pct is not None and pct > 50.0:
        line += "；判定：落后于一半以上的同类，不构成“全市场前列”证据。"
    return {"available": True, "line": line}


def grid_conclusion(run: Any, scan: Any) -> List[str]:
    """Single-cell full-sample plus the 400-cell surface and the 7:3 top cell."""
    lines: List[str] = []
    report = run if isinstance(run, dict) else {}
    metrics = report.get("metrics") or {}
    params = (report.get("parameters") or {}).get("strategy_spec") or {}
    if metrics:
        window = params.get("bb_window") or params.get("breakout_window")
        gate = params.get("bb_k") if params.get("bb_k") is not None else params.get("adx_threshold")
        lines.append(
            "- 单格全样本（窗口 %s / 阈值 %s）：总收益 %s，年化 %s，最大回撤 %s，夏普 %s，胜率 %s，%s 笔。"
            % (_raw(window), _raw(gate), _pct(metrics.get("total_return")),
               _pct(metrics.get("annual_return")), _plain_pct(metrics.get("max_drawdown")),
               _signed(metrics.get("sharpe"), 3), _plain_pct(metrics.get("win_rate")),
               _int(metrics.get("trades"))))
    summary: Dict[str, Any] = {}
    if isinstance(scan, dict):
        summary = dict(scan.get("summary") or {})
        # The scan payload ships a light summary (counts/medians) without the
        # structure label; the canonical label/usable pair lives in
        # robustness_stats.  Without this merge the conclusion said
        # "structure unknown" while the table two sections below said
        # "partially effective" -- one prompt, two answers.
        if scan.get("rows") and ("structure" not in summary or "usable" not in summary):
            try:
                from workbench.core import param_scan
                rich = param_scan.robustness_stats(scan)
            except Exception:  # noqa: BLE001 - optional
                rich = {}
            if isinstance(rich, dict) and rich:
                summary.update(rich)
    if summary:
        ratio = _num(summary.get("positive_ratio"))
        median_sharpe = _num(summary.get("median_sharpe"))
        lines.append(
            "- 参数面：正收益 %s/%s（%s），中位夏普 %s，中位回撤 %s，结构判定“%s”，可用=%s。"
            % (_int(summary.get("positive_cells")), _int(summary.get("cells")),
               _plain_pct(ratio), _signed(median_sharpe, 3),
               _plain_pct(summary.get("median_max_drawdown")),
               str(summary.get("structure") or "未知"),
               "是" if summary.get("usable") else "否"))
        if median_sharpe is not None and median_sharpe < 0.20:
            lines.append("  ↳ 中位夏普低于 0.20：参数面整体不构成可交易证据，不得只引用最佳格。")
    walk = {}
    if isinstance(scan, dict):
        walk = scan.get("walk_forward") or {}
    items = [item for item in (walk.get("items") or []) if isinstance(item, dict)]
    if items:
        best = items[0]
        # param_scan writes in_sample_*/out_sample_*; older payloads used
        # is_*/oos_* and some nest them.  Read all shapes, never print 缺失
        # for a number that the Top3 table right below already shows.
        oos_sharpe = _first(best, "oos_sharpe", "out_sample_sharpe")
        oos_trades = _first(best, "oos_trades", "out_sample_trades")
        is_sharpe = _first(best, "is_sharpe", "in_sample_sharpe")
        nested = best.get("oos") if isinstance(best.get("oos"), dict) else {}
        inner = best.get("is") if isinstance(best.get("is"), dict) else {}
        if oos_sharpe is None:
            oos_sharpe = _first(nested, "sharpe")
        if oos_trades is None:
            oos_trades = _first(nested, "trades")
        if is_sharpe is None:
            is_sharpe = _first(inner, "sharpe")
        decay = _first(best, "decay")
        if decay is None and _num(oos_sharpe) is not None and _num(is_sharpe) is not None:
            decay = _num(oos_sharpe) - _num(is_sharpe)
        lines.append(
            "- 7:3 样本外最佳格（即下方【样本外 Top3】表第 1 行）：窗口 %s / 阈值 %s，"
            "样本内夏普 %s → 样本外夏普 %s（样本外−样本内 %s），样本外 %s 笔。"
            % (_raw(best.get("bb_window")), _raw(best.get("bb_k")),
               _signed(is_sharpe, 3), _signed(oos_sharpe, 3), _signed(decay, 3),
               _int(oos_trades)))
        if best.get("error"):
            lines.append("  ↳ 该格 7:3 切分执行失败：%s（所以“样本外缺失”是执行失败，不是没有数据）。"
                         % str(best.get("error"))[:160])
        elif _num(oos_sharpe) is None:
            lines.append("  ↳ 该格没有有效的样本外夏普（样本外可能零交易），不得当作通过。")
        elif _num(oos_trades) is not None and _num(oos_trades) < 5.0:
            lines.append("  ↳ 样本外仅 %d 笔（< 5），统计力不足，不得作为选参依据。"
                         % int(_num(oos_trades) or 0))
        # The 70:30 definition is printed once under 【7:3 样本外】; repeating it
        # here doubled the same paragraph in every prompt.
    if not lines:
        lines.append("- 单格与参数面均未计算。")
    return lines


def _day_text(value: Any) -> str:
    text = str(value or "").strip()
    return text[:10] if len(text) >= 10 else text


def _money(value: Any) -> str:
    amount = _num(value) or 0.0
    if abs(amount) < 0.5:
        return "0"
    return "%.0f" % amount


def _short_hash(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("sha256:"):
        body = text[7:]
        return "sha256:" + (body[:16] + "…" if len(body) > 16 else body)
    return text[:24]


def evidence_lines(item: Any) -> List[str]:
    """V7.4.0 engine-trust evidence: self-audit, fingerprint, fee drag, tail risk.

    Every line is a copy of a number the engine recorded. When a leg was not
    audited the line says so explicitly instead of going silent, because a
    silent audit reads like a passing one.
    """
    leg = item if isinstance(item, dict) else {}
    evidence = leg.get("evidence") if isinstance(leg.get("evidence"), dict) else {}
    audit = evidence.get("audit") or leg.get("audit") or {}
    provenance = evidence.get("data_provenance") or leg.get("data_provenance") or {}
    fee_drag = evidence.get("fee_drag") or leg.get("fee_drag") or {}
    tail = evidence.get("tail_risk") or leg.get("tail_risk") or {}
    out: List[str] = []
    passed = audit.get("passed") if isinstance(audit, dict) else None
    if passed is True:
        diff = _num(audit.get("equity_difference"))
        trades = _num(audit.get("executions"))
        out.append("- 【引擎自审】：✅ 通过（独立重放净值差 %s 元 / 成交 %s 笔）。"
                   % ("0.0000" if diff is None or abs(diff) < 1e-9 else "%.4f" % diff,
                      "n/a" if trades is None else "%d" % int(trades)))
    elif passed is False:
        diff = _num(audit.get("equity_difference"))
        trades = _num(audit.get("executions"))
        out.append("- 【引擎自审】：❌ 未通过（独立重放后净值差 %s 元 / 成交 %s 笔），"
                   "结果不可复现，不得作为实盘依据。"
                   % ("n/a" if diff is None else "%.4f" % diff,
                      "n/a" if trades is None else "%d" % int(trades)))
    else:
        out.append("- 【引擎自审】：未自审 = 未检验，不得作为实盘依据。")
    digest = _short_hash(provenance.get("content_hash") if isinstance(provenance, dict) else "")
    quality = provenance.get("quality") if isinstance(provenance, dict) else None
    quality_note = ""
    if isinstance(quality, dict) and quality:
        quality_note = "；体检：重复 %s / 零成交 %s 天 / 异常跳变 %s" % (
            _int(quality.get("duplicate_dates")),
            _int(quality.get("zero_volume_rows")),
            _int(quality.get("extreme_move_rows")))
    if digest:
        out.append("- 【数据指纹】：%s（%s..%s / %s 根，%s%s）。"
                   % (digest, str(provenance.get("first_bar") or "?"),
                      str(provenance.get("last_bar") or "?"),
                      _int(provenance.get("rows")), "OHLCV 内容哈希", quality_note))
    else:
        out.append("- 【数据指纹】：缺失（本次没有记录内容哈希，无法证明两次回测用的是同一份数据）。")
    if isinstance(fee_drag, dict) and fee_drag.get("status") == "ok":
        ratio = _num(fee_drag.get("cost_ratio_of_gross"))
        out.append("- 【费用拖累】：佣金 -%s 元 / 印花税 -%s 元 / 过户费 -%s 元 / 滑点 -%s 元，"
                   "合计吃掉毛收益 %s。"
                   % (_money(fee_drag.get("commission")),
                      _money(fee_drag.get("stamp_duty")),
                      _money(fee_drag.get("transfer_fee")),
                      _money(fee_drag.get("slippage_cost")),
                      "n/a" if ratio is None else "%.1f%%" % (ratio * 100.0)))
    else:
        out.append("- 【费用拖累】：未计算（本次没有可归因的成交明细）。")
    var_95 = _num(tail.get("var_95")) if isinstance(tail, dict) else None
    duration = None
    if isinstance(tail, dict):
        duration = _num(tail.get("max_drawdown_duration_days"))
    skew = _num(tail.get("skew")) if isinstance(tail, dict) else None
    if var_95 is None and duration is None and skew is None:
        out.append("- 【尾部风险】：未计算（样本不足 30 个净值点或没有净值曲线）。")
    else:
        cvar_95 = _num(tail.get("cvar_95"))
        sortino = _num(tail.get("sortino"))
        out.append("- 【尾部风险】：VaR95 %s | CVaR95 %s | 回撤持续 %s 天 | 偏度 %s | Sortino %s。"
                   % ("缺失" if var_95 is None else "%.2f%%" % (var_95 * 100.0),
                      "缺失" if cvar_95 is None else "%.2f%%" % (cvar_95 * 100.0),
                      "缺失" if duration is None else "%d" % int(duration),
                      "缺失" if skew is None else "%.2f" % skew,
                      "缺失" if sortino is None else "%.2f" % sortino))
    return out

def resolve_suite(context: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the suite evidence: a user pin wins, then the auto run, then nothing.

    A pin taken on a different decision day is stale evidence: it is reported
    as such and never used to justify today's call (PIT discipline).
    """
    ctx = context if isinstance(context, dict) else {}
    as_of = _day_text(ctx.get("as_of"))
    pin = ctx.get("lab_suite_pin") if isinstance(ctx.get("lab_suite_pin"), dict) else {}
    auto = ctx.get("lab_suite") if isinstance(ctx.get("lab_suite"), dict) else {}
    if pin and str(pin.get("kind") or "") == "lab_suite_pin":
        pin_day = _day_text(pin.get("as_of"))
        if as_of and pin_day and pin_day != as_of:
            fallback = {"data": auto, "source": "auto", "stale": True,
                        "label": ("⚠️ 已导入快照的决策日是 %s，与本次 as_of %s 不一致，"
                                  "该快照按“过期证据”处理。" % (pin_day, as_of))}
            if auto.get("strategies"):
                fallback["label"] += " 本次改用自动运行结果。"
            else:
                fallback["label"] += " 本次无自动结果，按“未验证”呈现。"
            return fallback
        return {"data": pin, "source": "manual_import", "stale": False,
                "label": "用户手动导入（%s，as_of %s）" % (
                    str(pin.get("imported_at") or "时间未知"), pin_day or "未知")}
    if auto.get("strategies"):
        return {"data": auto, "source": "auto", "stale": False,
                "label": "AI 诊断时自动运行（用时 %s 秒）" % (
                    _raw(auto.get("elapsed_s")) if auto.get("elapsed_s") is not None else "未知")}
    return {"data": {}, "source": "none", "stale": False,
            "label": "本次既没有手动导入，也没有自动运行结果"}


def suite_lines(suite: Any) -> List[str]:
    """WFA, regime and sensitivity evidence for each strategy in the auto suite."""
    data = suite if isinstance(suite, dict) else {}
    lines: List[str] = []
    strategies = [item for item in (data.get("strategies") or []) if isinstance(item, dict)]
    if not data or not strategies:
        lines.append("- 鲁棒性套件：本次未运行（点击 AI 诊断应自动运行两套策略的 WFA；未运行不等于通过）。")
        return lines
    for item in strategies:
        label = str(item.get("label") or item.get("key") or "策略")
        if item.get("error"):
            lines.append("- %s：鲁棒性套件失败（%s），未取得证据。" % (label, str(item.get("error"))))
            continue
        lines.append(wfa_conclusion(item.get("wfa"), label)["line"])
        lines.append(regime_conclusion(item.get("regime"))["line"])
        lines.append(sensitivity_conclusion(item.get("sensitivity"))["line"])
        lines.extend(evidence_lines(item))
    elapsed = _num(data.get("elapsed_s"))
    if elapsed is not None:
        lines.append("- 套件耗时 %s 秒；结果已缓存，同标的同决策日重复点击不再重跑。" % _raw(elapsed))
    return lines


def overall_line(dual: Dict[str, Any], suite: Any) -> str:
    """One mechanical aggregate verdict the model must not soften."""
    levels = []
    collapse = False
    strategies = [item for item in ((suite or {}).get("strategies") or []) if isinstance(item, dict)]
    for item in strategies:
        conclusion = wfa_conclusion(item.get("wfa"), str(item.get("label") or "策略"))
        if conclusion.get("available"):
            levels.append(str(conclusion.get("level")))
        sensitivity = item.get("sensitivity") or {}
        if sensitivity.get("collapse"):
            collapse = True
    reds = sum(1 for level in levels if level == "red")
    greens = sum(1 for level in levels if level == "green")
    if collapse:
        return "- 机械结论：成本上浮 50% 即崩塌，策略层面先判“不可交易”，个股再看技术面也只能给出“观战/放弃”。"
    if levels and reds == len(levels):
        return "- 机械结论：两套策略的样本外判决均为 ❌，按“严重过拟合，废弃”处理，不得因技术面超卖改为买入。"
    if reds:
        return "- 机械结论：至少一套策略样本外不通过，只能按通过的策略评估，且不得给出“强烈买入”。"
    if greens == len(levels) and levels:
        return "- 机械结论：两套策略样本外均达标，允许按技术面正常评估（仍须服从三闸、仓位与目标价约束）。"
    return "- 机械结论：样本外证据不足或为⚠️，只能“观望”，不得写成“策略已验证”。"


def prompt_block(context: Any) -> List[str]:
    """Assemble the whole conclusion section for Section 3 of the Prompt."""
    ctx = context if isinstance(context, dict) else {}
    dual = dual_conclusion(ctx.get("dual_strategy"))
    resolved = resolve_suite(ctx)
    suite = resolved.get("data") or {}
    sweep = sweep_conclusion(None, ctx.get("symbol") or "")
    lines: List[str] = ["### 【回测结论（自动生成，数字为唯一口径，不得改写）】", ""]
    lines.extend(dual.get("lines") or [])
    lines.extend(grid_conclusion(ctx.get("run"), ctx.get("scan")))
    lines.append("- 鲁棒性套件来源：%s。" % str(resolved.get("label") or "未验证"))
    lines.extend(suite_lines(suite))
    lines.append(sweep.get("line") or "")
    lines.append(overall_line(dual, suite))
    lines.append("")
    lines.append(PRIORITY_NOTE)
    lines.append("")
    lines.append("> 以上全部为历史统计（含样本内与样本外），不构成未来收益承诺；AI 必须引用本节结论，不得再写“缺少回测结论”。")
    lines.append("")
    return lines
