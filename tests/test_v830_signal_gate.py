# -*- coding: utf-8 -*-
"""V8.3.0 external-signal data gate tests.

The gate must run after the checksum check but before the CSV is read and
before any engine is constructed, so a bad price series cannot produce a
backtest result that merely carries a warning.
"""
from __future__ import annotations

import unittest
from unittest import mock

import pandas as pd

from workbench.core import preflight, signal_backtest as sb


def _bars():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
    return pd.DataFrame({"date": dates, "close": [10.0, 10.1, 10.0, 10.2, 10.3]})


def _snap(symbol, start, end, as_of=None):
    return {
        "symbol": symbol,
        "name": symbol,
        "data_ref": "%s|none|2024-01-01|2024-12-31|sha" % symbol,
        "audit": {"pit_ok": True},
    }


class _FakeEngine:
    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.specs = []
        _FakeEngine.instances.append(self)

    def run(self, spec=None):
        self.specs.append(spec)
        return {"metrics": {"total_return": 0.0}, "trades": []}


class SignalDataGateTests(unittest.TestCase):
    def setUp(self):
        _FakeEngine.instances = []

    def _start(self, stack, obj, attr, *args, **kwargs):
        patcher = mock.patch.object(obj, attr, *args, **kwargs)
        stack.append(patcher)
        return patcher.start()

    def _wire(self, gates, load_symbols=("600000",), engine_cls=_FakeEngine):
        stack = []
        self.addCleanup(lambda: [p.stop() for p in reversed(stack)])
        mocks = {}
        mocks["snapshot"] = self._start(stack, sb.data, "snapshot", side_effect=_snap)
        mocks["parse"] = self._start(
            stack, sb.qm, "_parse_ref",
            return_value=("600000", "none", "2024-01-01", "2024-12-31", "sha"),
        )
        mocks["sha"] = self._start(stack, sb.qm, "_frame_sha", return_value="sha")

        def _load(symbol, start, end, as_of=None):
            bars = _bars()
            bars.attrs["symbol"] = symbol
            return bars

        mocks["bars"] = self._start(stack, sb.data, "load_bars", side_effect=_load)

        def _check(bars, as_of=None):
            return gates[bars.attrs["symbol"]]

        mocks["check"] = self._start(stack, sb.preflight, "check_bars", side_effect=_check)
        rows = []
        for symbol in load_symbols:
            for date in _bars()["date"]:
                rows.append({"date": date, "symbol": symbol, "score": 0.6})
        mocks["csv"] = self._start(stack, sb, "load_signal_csv", return_value=pd.DataFrame(rows))
        mocks["meta"] = self._start(
            stack, sb, "signal_file_meta",
            return_value={"signal_column": "score", "signal_kind": "score"},
        )
        mocks["actions"] = self._start(
            stack, sb, "_signal_actions_single",
            return_value=pd.Series([1, 0, 0, 1, 0]),
        )
        mocks["kind"] = self._start(stack, sb, "_signal_kind", return_value="score")
        mocks["attach"] = self._start(stack, sb, "_attach_signal_meta", return_value=None)
        mocks["targets"] = self._start(stack, sb, "_signal_targets", return_value={})
        mocks["engine"] = self._start(stack, sb, "RiskAwareBacktestEngine", engine_cls)
        mocks["portfolio_engine"] = self._start(stack, sb, "PortfolioSignalEngine", engine_cls)
        return mocks

    def test_single_gate_blocks_before_engine_and_csv(self):
        gate = {"ok": False, "blocking": ["日线不足 60 根"], "warnings": []}
        mocks = self._wire({"600000": gate})
        with self.assertRaises(preflight.DataGateError) as ctx:
            sb.run_single_signal("600000", "2024-01-01", "2024-12-31", "2024-12-31", "x_signals.csv")
        self.assertIn("数据体检不通过", str(ctx.exception))
        self.assertIn("日线不足", str(ctx.exception))
        mocks["csv"].assert_not_called()
        self.assertEqual(_FakeEngine.instances, [])

    def test_single_gate_passes_and_attaches_evidence(self):
        gate = {"ok": True, "blocking": [], "warnings": ["样本偏短"]}
        mocks = self._wire({"600000": gate})
        result, snap = sb.run_single_signal(
            "600000", "2024-01-01", "2024-12-31", "2024-12-31", "x_signals.csv"
        )
        self.assertEqual(result["data_gate"], gate)
        self.assertEqual(result["data_gate"]["warnings"], ["样本偏短"])
        self.assertEqual(len(_FakeEngine.instances), 1)
        self.assertEqual(len(_FakeEngine.instances[0].specs[0]["signals"]), 5)
        self.assertEqual(snap["symbol"], "600000")

    def test_portfolio_gate_blocks_first_symbol(self):
        gates = {
            "AAA": {"ok": False, "blocking": ["停牌日过多"], "warnings": []},
            "BBB": {"ok": True, "blocking": [], "warnings": []},
        }
        mocks = self._wire(gates, load_symbols=("AAA", "BBB"))
        with self.assertRaises(preflight.DataGateError) as ctx:
            sb.run_portfolio_signal(
                ["AAA", "BBB"], "2024-01-01", "2024-12-31", "2024-12-31", "x_signals.csv"
            )
        self.assertIn("AAA", str(ctx.exception))
        self.assertIn("停牌日过多", str(ctx.exception))
        self.assertEqual(_FakeEngine.instances, [])

    def test_portfolio_gate_passes_and_flattens_warnings(self):
        gates = {
            "AAA": {"ok": True, "blocking": [], "warnings": ["前复权缺口"]},
            "BBB": {"ok": True, "blocking": [], "warnings": ["成交量为零"]},
        }
        mocks = self._wire(gates, load_symbols=("AAA", "BBB"))
        result, snap = sb.run_portfolio_signal(
            ["AAA", "BBB"], "2024-01-01", "2024-12-31", "2024-12-31", "x_signals.csv",
            top_n=2,
        )
        self.assertEqual(sorted(result["data_gate"]["symbols"]), ["AAA", "BBB"])
        self.assertIn("AAA：前复权缺口", result["data_gate"]["warnings"])
        self.assertIn("BBB：成交量为零", result["data_gate"]["warnings"])
        self.assertEqual(len(_FakeEngine.instances), 1)
        self.assertEqual(snap["symbol"], "PORTFOLIO")


if __name__ == "__main__":
    unittest.main()
