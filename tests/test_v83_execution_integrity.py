# -*- coding: utf-8 -*-
"""Offline acceptance cases for RI-03/04/05; no market files or network."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts import quant_mcp as q
from workbench.core import backtest_audit, signal_backtest as sb


def bars(rows):
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], dtype=float)
    frame.insert(0, "date", pd.bdate_range("2024-03-04", periods=len(frame)))
    return frame


class OpeningProxyTests(unittest.TestCase):
    def test_opening_buy_limit_is_independent_of_later_ohlc(self):
        a = bars([(10, 10, 10, 10, 10_000), (11, 11, 11, 11, 10_000),
                  (10, 10, 10, 10, 10_000)])
        b = a.copy()
        b.loc[1, ["high", "low", "close"]] = [11, 10.2, 10.3]
        result = [q.BacktestEngine(frame, initial_cash=10_000).run(
            {"type": "external", "signals": [1, 0, 0]}) for frame in (a, b)]
        self.assertEqual(result[0]["fills"], result[1]["fills"])
        self.assertEqual(result[0]["rejected_orders"], result[1]["rejected_orders"])
        order = result[0]["rejected_orders"][0]
        self.assertEqual((order["reason_code"], order["signal_bar_index"],
                          order["fill_bar_index"]), ("opening_limit_up", 0, 1))

    def test_opening_sell_limit_is_independent_of_later_ohlc(self):
        a = bars([(10, 10, 10, 10, 10_000), (10, 10, 10, 10, 10_000),
                  (9, 9, 9, 9, 10_000)])
        b = a.copy()
        b.loc[2, ["high", "low", "close"]] = [9.5, 9, 9.4]
        result = [q.BacktestEngine(frame, initial_cash=10_000).run(
            {"type": "external", "signals": [1, -1, 0]}) for frame in (a, b)]
        self.assertEqual(result[0]["fills"], result[1]["fills"])
        self.assertEqual(result[0]["rejected_orders"], result[1]["rejected_orders"])
        self.assertEqual(result[0]["rejected_orders"][0]["reason_code"], "opening_limit_down")
        # Later closing marks are allowed to differ; the opening fill is not.
        self.assertNotEqual(result[0]["metrics"]["final_equity"],
                            result[1]["metrics"]["final_equity"])

    def test_admitted_opening_fill_is_independent_of_later_ohlc(self):
        a = bars([(10, 10, 10, 10, 10_000)] * 4)
        b = a.copy()
        b.loc[1, ["high", "low", "close"]] = [10.9, 9.3, 10.8]
        b.loc[2:, ["open", "high", "low", "close"]] = [8.2, 8.3, 8.1, 8.2]
        results = [q.BacktestEngine(frame, initial_cash=10_000, cost_bps=0).run(
            {"type": "external", "signals": [1, 0, 0, 0]}) for frame in (a, b)]
        self.assertEqual(results[0]["fills"], results[1]["fills"])
        self.assertEqual(results[0]["fills"][0]["execution_price"], 10.0)
        self.assertNotEqual(results[0]["metrics"]["final_equity"],
                            results[1]["metrics"]["final_equity"])

    def test_configured_limit_tiers_and_tick_boundaries(self):
        cases = [(0.05, 5.28, 4.78), (0.10, 5.53, 4.53),
                 (0.20, 6.04, 4.02), (0.30, 6.54, 3.52),
                 # Exact half-cent boundaries round away from zero, not to even.
                 (0.10, 5.56, 4.55)]
        for ix, (pct, upper, lower) in enumerate(cases):
            prev = 5.05 if ix == 4 else 5.03
            with self.subTest(pct=pct, prev=prev):
                self.assertEqual(q.opening_limit_gate(upper, prev, pct), "limit_up_locked")
                self.assertEqual(q.opening_limit_gate(lower, prev, pct), "limit_down_locked")
                self.assertIsNone(q.opening_limit_gate(round(upper - 0.01, 2), prev, pct))
                self.assertIsNone(q.opening_limit_gate(round(lower + 0.01, 2), prev, pct))

    def test_final_daily_volume_changes_only_diagnostics_not_fills_or_cash(self):
        def run(volume, policy="opening_proxy", opening_volume=None):
            frame = bars([(10, 10, 10, 10, 10_000), (10, 10, 10, 10, volume),
                          (10, 10, 10, 10, 10_000)])
            if opening_volume is not None:
                frame["opening_volume"] = [10_000, opening_volume, 10_000]
            return q.BacktestEngine(frame, initial_cash=9_000, cost_bps=0, volume_policy=policy).run(
                {"type": "external", "signals": [1, 0, 0]})

        ref = run(900)
        self.assertEqual(ref["fills"][0]["qty"], 900)
        self.assertEqual(ref["volume_diagnostics"], [])
        for volume, reason in [(0, "daily_volume_zero"), (float("nan"), "daily_volume_unavailable"),
                               (500, "daily_volume_bound"), (899, "daily_volume_bound")]:
            with self.subTest(volume=volume):
                report = run(volume)
                for field in ("fills", "rejected_orders", "equity_curve", "metrics"):
                    self.assertEqual(report[field], ref[field])
                self.assertEqual(report["volume_diagnostics"][0]["reason_code"], reason)
                self.assertIn("ex_post", report["execution_assumptions"]["volume_rule"])

        for opening, reason in [(None, "missing_opening_volume"), (float("nan"), "missing_opening_volume"),
                                (0, "opening_volume_bound"), (500, "opening_volume_bound")]:
            with self.subTest(opening=opening):
                strict = run(50_000, "strict_open", opening)
                self.assertEqual(strict["fills"], [])
                self.assertEqual(strict["metrics"]["final_cash"], 9_000)
                self.assertEqual(strict["rejected_orders"][0]["reason_code"], reason)
        self.assertEqual(run(500, "strict_open", 900)["fills"], ref["fills"])

    def test_strict_open_volume_counts_all_prints_and_preserves_book(self):
        frame = bars([(1, 1, 1, 1, 10_000)] * 3)
        frame["opening_volume"] = [10_000, 500, 500]
        engine = q.BacktestEngine(frame, initial_cash=2_000, cost_bps=0, t_plus_1=False,
                                  volume_policy="strict_open")
        self.assertTrue(engine.buy(1, 400))
        self.assertFalse(engine.sell(1, 200))
        self.assertEqual(engine.rejected[-1]["reason_code"], "opening_volume_bound")
        self.assertEqual((engine.cash, engine.total_shares()), (1600, 400))
        self.assertTrue(engine.sell(1, 100))
        self.assertTrue(engine.sell(2, 300))


class GoldenCashLedgerTests(unittest.TestCase):
    def test_low_price_commission_and_sell_tax_have_independent_cash_replay(self):
        frame = bars([(1, 1, 1, 1, 10_000)] * 4)
        engine = q.BacktestEngine(frame, initial_cash=200, fee_model={})
        report = engine.run({"type": "external", "signals": [1, -1, 0, 0]})
        a, b = report["fills"]
        # Manual: buy 100 @ 1.00 gross, commission 5 + transfer .001;
        # sell 100 @ 1.00 gross, commission 5 + stamp .05 + transfer .001.
        expected = [("buy", 100, 1.0, 1.05001, 5.001, 94.999, 0, 1, None),
                    ("sell", 100, 1.0, 0.94949, 5.051, 189.948, 1, 2, -10.052)]
        keys = ("side", "qty", "execution_price", "fill_price", "cost_amount", "cash_after",
                "signal_bar_index", "fill_bar_index", "realized_pnl")
        self.assertEqual([tuple(f[k] for k in keys) for f in (a, b)], expected)
        self.assertEqual([f["order_id"] for f in (a, b)], ["O000001", "O000002"])
        for fill, stamp in [(a, 0.0), (b, 0.05)]:
            fees = fill["fee_breakdown"]
            self.assertEqual((fees["notional"], fees["commission"], fees["stamp_duty"],
                              fees["transfer_fee"]), (100.0, 5.0, stamp, 0.001))
        self.assertEqual([row["equity"] for row in report["equity_curve"]],
                         [200.0, 194.999, 189.948, 189.948])
        audit = backtest_audit.audit_run(report, bars=frame)
        self.assertTrue(audit["passed"], audit["reasons"])
        self.assertEqual(audit["price_band_violations"], [])
        self.assertEqual([r["cash_after"] for r in audit["cash_ledger"]], [94.999, 189.948])
        self.assertEqual(audit["final_cash"], 189.948)
        self.assertEqual(audit["cash_difference"], 0.0)
        tampered_total = copy.deepcopy(report)
        tampered_total["metrics"]["final_cash"] += 0.01
        total_audit = backtest_audit.audit_run(tampered_total, bars=frame)
        self.assertFalse(total_audit["passed"])
        self.assertAlmostEqual(total_audit["cash_difference"], 0.01)
        legacy = copy.deepcopy(report)
        for fill in legacy["fills"]:
            del fill["execution_price"]
        self.assertTrue(backtest_audit.audit_run(legacy, bars=frame)["passed"])
        for key, value, violations in [("fill_price", 1.3, "fill_mismatch_indexes"),
                                        ("cash_after", 95.999, "fill_mismatch_indexes"),
                                        ("execution_price", 1.3, "price_band_violations"),
                                        ("cost_amount", 4.0, "fee_mismatch_indexes")]:
            with self.subTest(key=key):
                tampered = copy.deepcopy(report)
                tampered["fills"][0][key] = value
                outcome = backtest_audit.audit_run(tampered, bars=frame)
                self.assertFalse(outcome["passed"])
                self.assertEqual(outcome[violations], [1])

    def test_share_size_does_not_amplify_display_rounding_into_cash_mismatch(self):
        frame = bars([(3.14159265, 3.15, 3.13, 3.14, 1_000_000)] * 4)
        engine = q.BacktestEngine(frame, initial_cash=1_000_000, cost_bps=17.75)
        report = engine.run({"type": "external", "signals": [1, -1, 0, 0]})
        self.assertGreater(report["fills"][0]["qty"], 100_000)
        audit = backtest_audit.audit_run(report, bars=frame)
        self.assertTrue(audit["passed"], audit["reasons"])


class ExternalSignalTests(unittest.TestCase):
    def test_portfolio_uses_same_opening_and_volume_rules(self):
        base = bars([(10, 10.1, 9.9, 10, 10_000)] * 15)
        sym = "600000"
        signal_day = base["date"].iloc[13]
        for opening, high, low, close, volume, wanted in (
                (11, 11, 11, 11, 10_000, "opening_limit_up"),
                (11, 11, 10.2, 10.3, 10_000, "opening_limit_up"),
                (10, 10.1, 9.9, 10, 199, None),
                (10, 10.1, 9.9, 10, 200, None)):
            with self.subTest(opening=opening, low=low, volume=volume):
                frame = base.copy()
                frame.loc[14, ["open", "high", "low", "close", "volume"]] = [opening, high, low, close, volume]
                engine = sb.PortfolioSignalEngine({sym: frame}, {signal_day: {sym}},
                                                  cost_bps=0, initial_cash=10_000)
                report = engine.run()
                if wanted:
                    self.assertEqual(report["rejected_orders"][0]["reason_code"], wanted)
                    self.assertEqual(report["fills"], [])
                else:
                    first = report["fills"][0]
                    self.assertEqual((first["qty"], first["execution_price"], first["cash_after"]),
                                     (200, 10.0, 8000.0))
                    self.assertEqual([x["reason_code"] for x in report["volume_diagnostics"]],
                                     ["daily_volume_bound"] if volume < 200 else [])
                self.assertIn("ex_post", report["execution_assumptions"]["volume_rule"])

    def test_csv_public_entry_orders_and_flat_reports(self):
        frame = bars([(10, 10.1, 9.9, 10, 10_000)] * 16)
        sig_dates = frame["date"].iloc[13:].dt.strftime("%Y-%m-%d")
        symbol = "600000"
        sha = sb.qm._frame_sha(frame)
        day0, day1 = frame["date"].iloc[[0, -1]].dt.strftime("%Y-%m-%d")
        snapshot = {"audit": {"pit_ok": True},
                    "data_ref": f"{symbol}/none/{day0}/{day1}/{sha}"}
        with tempfile.TemporaryDirectory() as root:
            csv_path = Path(root) / "synthetic-signals.csv"
            for actions, wanted in [([1, 0, 0], [("buy", 13, 14), ("sell", 14, 15)]),
                                    ([0, 0, 0], [])]:
                with self.subTest(actions=actions):
                    pd.DataFrame({"date": sig_dates, "symbol": symbol, "signal": actions}).to_csv(
                        csv_path, index=False)
                    with mock.patch.object(sb.data, "snapshot", return_value=snapshot), \
                         mock.patch.object(sb.data, "load_bars", return_value=frame), \
                         mock.patch.object(sb.preflight, "check_bars", return_value={"ok": True}):
                        report, _ = sb.run_single_signal(symbol, day0, day1, day1, str(csv_path),
                                                         initial_cash=10_000)
                    self.assertEqual([(f["side"], f["signal_bar_index"], f["fill_bar_index"])
                                      for f in report["fills"]], wanted)
                    self.assertEqual(report["fills_total"], len(wanted))
                    if wanted:
                        self.assertEqual(report["fills"][-1]["holding_days"], 1.0)
                        self.assertEqual(report["risk_preflight"]["passed"], 1)
        compact = sb.RiskAwareBacktestEngine(frame, symbol=symbol).run(
            {"type": "external", "signals": [0] * len(frame)}, compact=True)
        self.assertNotIn("fills", compact)
        self.assertEqual(compact["fills_total"], 0)
