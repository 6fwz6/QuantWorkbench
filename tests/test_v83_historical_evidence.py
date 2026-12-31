"""V8.3 PIT regressions; entirely synthetic and offline."""
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from workbench.core import ai_prompt_builder as builder, capital_flow, financial_deep, holographic, hsgt, market_intel, prompt_evidence
from workbench.core.research_clock import CHINA, research_clock


class _Statements:
    def __init__(self, rows):
        self.rows = rows

    def income_statements(self, symbol, period, limit):
        return self.rows


def test_missing_and_future_publication_do_not_replace_disclosed_period():
    earlier = {"period_end_ms": "2023-12-31", "report_date_ms": "2024-03-30", "parent_holder_net_profit": 1}
    missing = {"period_end_ms": "2024-03-31", "parent_holder_net_profit": 900}
    future = dict(missing, report_date_ms="2024-04-25")
    for leaked in (missing, future, dict(future, report_date_ms="2024-04-10T20:00:00Z")):
        api = _Statements([leaked, earlier])
        deep = financial_deep._official_bundle("600000", "2024-04-10", api, [])
        assert deep["periods"][0]["income"]["parent_net_profit"] == 1
        shallow = market_intel._statement_tuple("600000", "2024-04-10", api, [])
        assert shallow["income"] == earlier
        assert shallow["income_date"] == "2024-03-30"
    api = _Statements([earlier, dict(future, report_date_ms="2024-04-10")])
    assert financial_deep._official_bundle("600000", "2024-04-10", api, [])["periods"][0]["period_end"] == "2024-03-31"
    assert market_intel._statement_tuple("600000", "2024-04-10", api, [])["income_date"] == "2024-04-10"


def test_live_statement_keeps_unverified_row_but_does_not_invent_publication():
    clock = research_clock("2024-04-10", now=datetime(2024, 4, 10, 12, tzinfo=CHINA))
    row = {"period_end_ms": "2024-03-31", "parent_holder_net_profit": 99}
    deep = financial_deep._pick_periods([row], "income", "2024-04-10", clock=clock)
    assert deep[0]["pub_date"] is None
    assert deep[0]["publication_verified"] is False
    assert deep[0]["parent_net_profit"] == 99


def test_external_notice_and_injected_periods_cannot_bypass_pit():
    result = financial_deep.analyze(
        "600000", "2024-04-10", allow_network=False,
        official_provider=lambda *_: {"ok": True, "periods": [
            {"period_end": "2024-03-31", "pub_date": "2024-03-31", "pub_date_inferred": True, "income": {"parent_net_profit": 999}},
            {"period_end": "2023-12-31", "pub_date": "2024-04-11", "income": {"parent_net_profit": 776}},
            {"period_end": "2023-09-30", "pub_date": "2023-10-30", "income": {"parent_net_profit": 1}},
        ]},
    )
    assert [p["period_end"] for p in result["periods"]] == ["2023-09-30"]
    rows = [
        {"REPORT_DATE": "2024-03-31", "TOTAL_ASSETS": 900},
        {"REPORT_DATE": "2024-03-31", "NOTICE_DATE": "2024-04-11", "TOTAL_ASSETS": 901},
        {"REPORT_DATE": "2024-03-31", "NOTICE_DATE": "2024-04-10", "TOTAL_ASSETS": 1},
    ]
    assert financial_deep._eligible_external(rows, research_clock("2024-04-10")) == rows[2:]


def test_macro_risk_circuit_and_prompt_only_use_proven_historical_data():
    macro = {"available": True, "date": "2024-04-10", "risk_level": "高",
             "generated_at": "2024-04-10T22:30:00+08:00",
             "external_markets": {"a50": {"label": "CUT_OFF_MACRO_SENTINEL", "chg_pct": -0.10}}}
    base = {"as_of": "2024-04-10", "indicators": {"close": 5, "ma200": 10, "ma200_slope_pct": -1}}
    positive = builder.market_environment_state(dict(base, macro=macro))
    assert positive["forced_abandon"] and positive["circuit_breaker"]
    assert "CUT_OFF_MACRO_SENTINEL" in builder.build_prompt(dict(base, macro=macro))
    for bad in (
        dict(macro, generated_at=None, report_date="2024-04-10"),
        dict(macro, generated_at="2024-04-10T17:30:00Z"),
        dict(macro, date="2024-04-11"),
        dict(macro, auto_external={"fetched_at": "2024-04-17T08:00:00+08:00"}),
    ):
        ctx = dict(base, macro=bad)
        state = builder.market_environment_state(ctx)
        assert not state["forced_abandon"] and not state["circuit_breaker"]
        assert state["macro_risk"] == "数据缺失"
        text = builder.build_prompt(ctx)
        assert "CUT_OFF_MACRO_SENTINEL" not in text
        assert "历史宏观数据暂缺" in text


def test_historical_saved_evidence_filters_before_selecting_and_at_render():
    day = "2024-04-10"
    rows = [
        {"as_of": day, "saved_at": "2024-04-10T12:00:00Z", "note": "ELIGIBLE_NOTE"},
        {"as_of": day, "saved_at": "2024-04-10T18:00:00Z", "note": "TZ_FUTURE_NOTE"},
        {"as_of": day, "saved_at": "2024-04-17T10:00:00+08:00", "note": "FUTURE_NOTE"},
        {"as_of": "2024-04-09", "saved_at": "2024-04-10T23:45:00+08:00", "note": "OTHER_DAY_NOTE"},
        {"as_of": day, "saved_at": day, "note": "MISSING_TIME_NOTE"},
    ]
    rows = [dict(row, kind="capacity", symbol="600000", payload={}) for row in rows]
    observed = datetime(2024, 4, 18, 12, tzinfo=CHINA)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, row in enumerate(rows):
            (root / ("capacity__%s.json" % i)).write_text(json.dumps(row), encoding="utf-8")
        bundle = prompt_evidence.load_for("600000", as_of=day, root=root, now=observed)
        assert [r["note"] for r in bundle["records"]] == ["ELIGIBLE_NOTE"]
        assert bundle["records"][0]["age_days"] == 0.17
        live = prompt_evidence.load_for("600000", as_of=day, root=root, now=observed, historical=False)
        assert [r["note"] for r in live["records"]] == ["FUTURE_NOTE"]
    text = "\n".join(builder._evidence_block({"as_of": day, "prompt_evidence": {"records": rows}}))
    assert "2024-04-10T12:00:00Z" in text
    assert all(row["saved_at"] not in text for row in rows[1:-1])
    assert len([line for line in text.splitlines() if line.startswith("| 容量与冲击 |")]) == 1


def test_historical_prompt_filters_unverified_finance_and_disables_live_retrieval():
    day = "2024-04-10"
    stock = {
        "financial": {"report_date": "2024-03-31", "roe": 991234567},
        "absolute_financial": {"income_period_end": "2024-03-31", "income_published_at": None,
                               "parent_net_profit": 991234568},
        "news": [{"title": "LATER_NEWS_SENTINEL", "date": "2024-04-11"}],
    }
    text = builder.build_prompt({"symbol": "600000", "as_of": day, "stock": stock, "financial_deep": {
        "latest": {"period_end": "2024-03-31", "pub_date": "2024-04-20", "income": {"parent_net_profit": 991234569}},
        "target_price": {"status": "ok", "consensus_price": 991234570},
    }})
    assert "99123456" not in text and "991234570" not in text
    assert "LATER_NEWS_SENTINEL" not in text
    assert "历史复盘不联网" in text and "已授权你联网检索" not in text
    assert "你检索到的地缘事件" not in text and "不得联网补齐" in text
    assert "2024-04-17" not in text


def test_historical_artifact_selects_before_cutoff_and_keeps_live_fallback():
    day = "2024-04-10"
    clock = research_clock(day)
    ref = "600000/none/2023-01-03/2024-04-10/a123456789"
    run = {"symbol": "600000", "run_id": "PIT_RUN_SENTINEL", "data_ref": ref,
           "created_at": "2024-04-10T14:00:00Z", "period": {"first": "2023-01-03", "last": day},
           "metrics": {"max_drawdown": 0.23456}}
    future = dict(run, run_id="FUTURE_RUN_SENTINEL", created_at="2024-04-10T16:00:00Z")
    late_window = dict(run, run_id="LATE_WINDOW_SENTINEL", period={"first": "2023-01-03", "last": "2024-04-11"})
    records = {item["run_id"]: item for item in (run, future, late_window)}
    with mock.patch.object(builder.backtest, "list_runs", return_value=[future, late_window, run]),          mock.patch.object(builder.backtest, "load_run", side_effect=lambda run_id: {"manifest": records[run_id]}):
        assert builder.latest_run_manifest("600000", clock=clock) == run
        assert builder.latest_run_manifest("600000") == future
    scan = {"ok": True, "data_ref": ref, "created_at": run["created_at"], "rows": [{"bb_window": 20, "bb_k": 2.0}]}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "one.json").write_text(json.dumps(scan), encoding="utf-8")
        (root / "two.json").write_text(json.dumps(dict(scan, created_at=future["created_at"])), encoding="utf-8")
        (root / "three.json").write_text(json.dumps(dict(scan, scan_window=[day, "2024-04-11"])), encoding="utf-8")
        assert Path(builder.latest_scan("600000", directory=root, clock=clock)["path"]).name == "one.json"
    def context(artifact, scan_item):
        return builder.make_context(
            "600000", name="测试", as_of=day, capital=100000, price_info={"price": 10, "date": day},
            decision={"verdict": "PASS", "suggestions": ["FUTURE_ADVICE_SENTINEL"], "checks": [
                {"gate": "dd_x_exposure_le_10pct", "passed": True, "exposure": 0.20,
                 "detail": "FUTURE_CHECK_SENTINEL", "projected_loss_pct": 0.00001}]},
            max_qty=2000, strategy_dd=0.99654, auto_dd=0.99654, auto_run="FUTURE_LABEL_SENTINEL",
            run=artifact, scan=scan_item, robustness={"median_sharpe": 987654},
        )
    bad = context(future, dict(scan, created_at=future["created_at"]))
    assert bad["backtest"] is None and bad["scan"] is None and not bad["robustness"]
    assert bad["gate3"]["max_dd"] is None and bad["gate3"]["projected"] is None
    assert bad["risk"]["verdict"] == "BLOCK" and not bad["gate3"]["passed"]
    full = builder.build_prompt(dict(bad, backtest=future, scan=dict(scan, created_at=future["created_at"])))
    assert "历史可用回撤证据缺失" in full
    assert all(tag not in full for tag in ["FUTURE_RUN_SENTINEL", "FUTURE_ADVICE_SENTINEL", "FUTURE_CHECK_SENTINEL", "FUTURE_LABEL_SENTINEL", "99.6540%"])
    good = context(run, scan)
    assert good["backtest"] == run and good["scan"] == scan
    assert good["gate3"]["max_dd"] == 0.23456 and good["gate3"]["passed"]
    assert "23.4560%" in builder.build_prompt(good)


def test_market_snapshot_requires_timely_source_and_renders_no_late_projection():
    day = "2024-04-10"
    good = {"complete": True, "trade_date": day, "generated_at": day + "T15:30:00+08:00",
            "temperature": {"score": 88, "label": "TIMELY_MARKET_SENTINEL"}, "sectors": []}
    late = dict(good, generated_at="2024-04-17T18:20:00+08:00",
                temperature={"score": 99, "label": "FUTURE_MARKET_SENTINEL"})
    undated = {key: value for key, value in late.items() if key != "generated_at"}
    mismatched_child = dict(good, temperature=dict(late["temperature"], generated_at=late["generated_at"]))
    utc_next_day = dict(late, generated_at=day + "T16:30:00Z")

    def context(snapshot):
        return builder.make_context(
            "600000", name="测试", as_of=day, capital=100000, price_info={"price": 10, "date": day},
            decision={}, max_qty=100, strategy_dd=0.1, snapshot=snapshot,
        )

    assert builder.market_environment_state(context(good))["circuit_breaker"]
    assert "TIMELY_MARKET_SENTINEL" in builder.build_prompt(context(good))
    for snapshot in (late, undated, mismatched_child, utc_next_day):
        ctx = context(snapshot)
        assert ctx["market"] is None and ctx["market_missing"]
        injected = dict(ctx, market=snapshot, sector={"matched": {"name": "FUTURE_SECTOR_SENTINEL"}},
                        position={"market_label": "FUTURE_POS_SENTINEL", "market_temperature": 99,
                                  "sector_name": "FUTURE_SECTOR_SENTINEL"})
        assert not builder.market_environment_state(injected)["circuit_breaker"]
        prompt = builder.build_prompt(injected)
        for tag in ("FUTURE_MARKET_SENTINEL", "FUTURE_POS_SENTINEL", "FUTURE_SECTOR_SENTINEL"):
            assert tag not in prompt
        assert "当日无本地大盘快照" in prompt
    with TemporaryDirectory() as temp:
        path = Path(temp) / (day + ".json")
        for snapshot, eligible in ((late, False), (mismatched_child, False), (undated, False), (good, True)):
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            assert bool(builder.market_snapshot_for(day, directory=Path(temp))) is eligible
    today = datetime.now(CHINA).date().isoformat()
    assert builder._eligible_market_snapshot(dict(undated, trade_date=today), research_clock(today))


def test_capital_cache_and_prompt_require_historical_availability():
    day = "2024-04-10"
    good = {"schema_version": capital_flow.SCHEMA_VERSION, "symbol": "600000", "ok": True,
            "as_of": day, "generated_at": day + "T15:35:00+08:00",
            "margin": {"ok": True, "source": "TIMELY_CAPITAL_SENTINEL", "net_5d": 98765432,
                       "rows": [{"date": day}]},
            "lhb": {"ok": True, "on_board": False, "checked_days": [day]}}
    late = dict(good, generated_at="2024-04-17T15:30:00+08:00", margin=dict(
        good["margin"], source="FUTURE_CAPITAL_SENTINEL"))
    undated = {key: value for key, value in late.items() if key != "generated_at"}
    late_child = dict(good, margin=dict(late["margin"], rows=[{"date": "2024-04-11"}]))

    def context(bundle):
        return builder.make_context("600000", name="测试", as_of=day, capital=100000,
                                    price_info={"price": 10, "date": day}, decision={}, max_qty=100,
                                    intel={"stock": {"code": "600000"}}, capital_flow=bundle)

    assert "TIMELY_CAPITAL_SENTINEL" in builder.build_prompt(context(good))
    with TemporaryDirectory() as temp:
        path = Path(temp) / ("600000_" + day + ".json")
        for payload in (good, late, undated, late_child):
            path.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.object(capital_flow, "fetch_margin", side_effect=AssertionError("offline")),                  mock.patch.object(capital_flow, "fetch_lhb", side_effect=AssertionError("offline")):
                out = capital_flow.build("600000", day, network=False, cache_dir=temp)
            assert bool(out["ok"]) is (payload is good)
            if payload is not good:
                assert not context(payload)["capital_flow"]
                assert "FUTURE_CAPITAL_SENTINEL" not in builder.build_prompt(dict(context(out), capital_flow=payload))
                assert "FUTURE_CAPITAL_SENTINEL" not in "\n".join(builder._intel_block(dict(context(out), capital_flow=payload)))
    today = datetime.now(CHINA).date().isoformat()
    assert builder._eligible_capital(dict(undated, as_of=today), research_clock(today))["ok"]


def test_connect_preserves_source_timestamp_and_gates_both_injection_paths():
    day = "2024-04-10"
    raw = {"trade_date": day, "generated_at": day + "T15:35:00+08:00",
           "north": {"deal_amt_yi": 123.45}, "top3": [{"name": "TIMELY_CONNECT_SENTINEL"}]}
    good = hsgt.prompt_payload(raw)
    assert good["generated_at"] == raw["generated_at"]
    late = dict(good, generated_at="2024-04-17T15:30:00+08:00", north_deal_yi=955.32,
                top3=[{"name": "FUTURE_CONNECT_SENTINEL"}])
    undated = {key: value for key, value in late.items() if key != "generated_at"}
    late_child = dict(good, top3=[{"name": "FUTURE_CONNECT_SENTINEL", "trade_date": "2024-04-11"}])
    wrong_day = dict(late, trade_date="2024-04-09", generated_at=good["generated_at"])

    def context(payload):
        return builder.make_context("600000", name="测试", as_of=day, capital=100000,
                                    price_info={"price": 10, "date": day}, decision={}, max_qty=100,
                                    capital_flow={"hsgt": payload})

    assert "TIMELY_CONNECT_SENTINEL" in builder.build_prompt(context(good))
    for payload in (late, undated, late_child, wrong_day):
        ctx = context(payload)
        assert not ctx["capital_flow"]["hsgt"]["available"]
        for injected in (ctx, dict(ctx, hsgt=payload), dict(ctx, capital_flow={"hsgt": payload})):
            prompt = builder.build_prompt(injected)
            assert "FUTURE_CONNECT_SENTINEL" not in prompt and "955.32" not in prompt
            assert "沪深港通数据暂缺" in prompt
    today = datetime.now(CHINA).date().isoformat()
    live = dict(context({}), as_of=today, hsgt=dict(undated, trade_date=today))
    assert "955.32" in "\n".join(builder._hsgt_intel_lines(live))


def test_historical_prompt_excludes_mutable_local_alert_state():
    day = "2024-04-10"
    context = {"symbol": "600000", "as_of": day, "alerts": {
        "rules": [{"symbol": "600000", "kind": "price_above", "threshold": 10,
                   "note": "CURRENT_RULE_SENTINEL"}],
        "history": [{"symbol": "600000", "at": day + "T15:35:00+08:00",
                     "message": "TIMELY_ALERT_SENTINEL"},
                    {"symbol": "600000", "at": "2024-04-17T15:35:00+08:00",
                     "message": "FUTURE_ALERT_SENTINEL"}],
    }}
    assert builder._alerts_block(context) == []
    prompt = builder.build_prompt(context)
    assert "本地预警规则与触发记录" not in prompt
    assert all(tag not in prompt for tag in ("CURRENT_RULE_SENTINEL", "TIMELY_ALERT_SENTINEL",
                                             "FUTURE_ALERT_SENTINEL"))
    live = dict(context, as_of=datetime.now(CHINA).date().isoformat())
    text = "\n".join(builder._alerts_block(live))
    assert all(tag in text for tag in ("CURRENT_RULE_SENTINEL", "TIMELY_ALERT_SENTINEL",
                                       "FUTURE_ALERT_SENTINEL"))


def test_historical_holographic_vintage_and_current_sector_are_isolated():
    day = "2024-04-10"
    symbol = "600000"
    historical_now = datetime(2024, 4, 17, 16, tzinfo=CHINA)
    live_now = datetime(2024, 4, 10, 16, tzinfo=CHINA)
    sector = {"available": True, "sector": "CURRENT_SECTOR_SENTINEL", "member_count": 4,
              "industry_return_pct": 150.67, "stock_return_pct": 1.0}
    early_stamp = day + "T04:00:00Z"
    late_stamp = day + "T18:00:00Z"
    external = {"fetched_at": early_stamp, "chips": {"available": True, "shareholder": {
        "available": True, "holder_num": 783456, "latest_date": day, "notice_date": day,
    }}}
    date_end = date.fromisoformat(day)
    raw = [{"date": (date_end - timedelta(days=index)).isoformat(), "close": 80 - index}
           for index in reversed(range(46))] + [{"date": "2024-04-11", "close": 999999}]
    archive = {"trade_date": day, "generated_at": early_stamp, "temperature": {"score": 65},
               "sectors": [{"name": "CURRENT_SECTOR_SENTINEL", "pct": 99.87}]}

    with TemporaryDirectory() as temp, mock.patch.object(holographic, "_load_bars", return_value=raw) as load, \
            mock.patch.object(holographic, "industry_context", return_value=sector) as industry, \
            mock.patch.object(holographic, "_fetch_external", side_effect=AssertionError("offline")):
        base = Path(temp)
        holographic._write_cache(symbol, day, external, base)
        good = holographic.build(symbol, day, sector="CURRENT_SECTOR_SENTINEL", network=True,
                                 cache_dir=base, now=historical_now)
        assert good["long_term"]["adjust"] == "none" and good["long_term"]["price"] == 80
        assert good["long_term"]["year1"]["end"] == day
        assert good["chips"]["shareholder"]["available"] and good["cache_hit"]
        assert not good["industry"]["available"] and not good["sector"]
        industry.assert_not_called()
        load.assert_called_once_with(symbol, day, "none")

        holographic._write_cache(symbol, day, dict(external, fetched_at=late_stamp), base)
        late = holographic.build(symbol, day, network=True, cache_dir=base, now=historical_now)
        assert late["long_term"]["available"] and not late["chips"]["available"] and not late["cache_hit"]
        industry.assert_not_called()

        holographic._write_cache(symbol, day, external, base)
        live = holographic.build(symbol, day, cache_dir=base, now=live_now)
        assert live["industry"]["available"] and live["long_term"]["adjust"] == "qfq"
        industry.assert_called_once_with(symbol, day, None)

    malicious = dict(good, industry=sector, sector="CURRENT_SECTOR_SENTINEL")
    with mock.patch.object(builder, "load_sector_membership", side_effect=AssertionError("current config")), \
            mock.patch.object(builder, "_offline_sector", side_effect=AssertionError("current metadata")):
        context = builder.make_context(symbol, name="测试", as_of=day, capital=100000,
                                       price_info={"price": 10, "date": day}, decision={}, max_qty=100,
                                       holographic=malicious, snapshot=archive)
        assert context["sector"]["sector_pct"] is None
        assert not context["holographic"]["industry"]["available"]
        assert "783,456" in builder.build_prompt(context)
        direct = dict(context, holographic=dict(malicious, fetched_at=late_stamp),
                      sector={"sector_pct": 150.67, "industry": "CURRENT_SECTOR_SENTINEL",
                              "sector_pct_source": "industry_divergence"})
        rendered = builder.build_prompt(direct)
        assert "783,456" not in rendered and "150.67%" not in rendered
        # The archived market group may still appear as a market-wide row;
        # it must not be called this stock's own membership or drive its score.
        assert "| 所属板块（展示口径） | 综合行业 |" in rendered
        assert "历史行业成分未留档" in rendered
        assert "## 【Section 2：历史证据边界】" in rendered
    today = datetime.now(CHINA).date().isoformat()
    assert builder._eligible_holographic(malicious, symbol, research_clock(today))["industry"]["available"]


def test_historical_dual_strategy_requires_both_real_backtest_generation_times():
    day, symbol = "2024-04-10", "600000"
    ref = "600000/none/2024-01-01/2024-04-10/abcdef"
    timely_stamp = day + "T04:00:00Z"
    late_stamp = day + "T18:00:00Z"
    result = {"generated_at": timely_stamp, "metrics": {"total_return": 0.8123},
              "period": {"first": "2024-01-01", "last": day, "bars": 50}}
    with mock.patch.object(builder.backtest, "run_backtest", side_effect=[result, result]):
        valid = builder.dual_strategy_backtest(symbol, as_of=day, data_ref=ref)
    assert valid["leg_created_at"] == [timely_stamp, timely_stamp]
    context = {"symbol": symbol, "as_of": day}
    assert "+81.23%" in builder.build_prompt(dict(context, dual_strategy=valid))
    for rejected in (dict(valid, leg_created_at=[timely_stamp, late_stamp]),
                     dict(valid, created_at=None), dict(valid, data_ref=ref.replace("600000", "600001")),
                     dict(valid, window=dict(valid["window"], last="2024-04-11"))):
        assert "+81.23%" not in builder.build_prompt(dict(context, dual_strategy=rejected))
        assert "双策略回测：数据缺失。" in builder.build_prompt(dict(context, dual_strategy=rejected))
    today = datetime.now(CHINA).date().isoformat()
    assert "+81.23%" in builder.build_prompt(dict(context, as_of=today, dual_strategy=dict(valid, created_at=None)))


def load_tests(loader, tests, pattern):
    """Include these unchanged synthetic assertions in standard unittest discovery."""
    from unittest import FunctionTestCase

    tests.addTests(FunctionTestCase(fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn))
    return tests
