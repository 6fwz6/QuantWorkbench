"""Regression checks for the community build. No online calls or live caches."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from workbench.core import add_symbol as cache


class HistorySafety(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.symbol = '600519'
        def paths(symbol, view):
            self.assertEqual(symbol, self.symbol)
            return self.root / (view + '.csv'), self.root / (view + '.json')
        self.enterContext(patch.object(cache.qm, '_cache_paths', side_effect=paths))
        self.csv, self.meta = paths(self.symbol, 'none')
        self.csv.write_bytes(b'original data')
        self.meta.write_bytes(b'original metadata')

    def test_merge_preserves_existing_dates(self):
        def source(n, v):
            return pd.DataFrame(dict(date=pd.bdate_range('2024-01-02', periods=n),
                                     open=v, close=v, high=v, low=v, volume=100., amount=100.*v))
        for n in (12, 31, 63, 252, 2400):
            merged = cache._merge_history(source(n, 10.), source(n+2, 11.))
            self.assertTrue(merged.date.is_unique and merged.date.is_monotonic_increasing)
            self.assertEqual(merged.close.tolist(), [10.]*n + [11., 11.])
            self.assertEqual(merged.amount.tolist(), [1000.]*n + [1100., 1100.])

    def test_failure_rolls_back_before_unlock(self):
        seen = []
        @contextmanager
        def lock(*args, **kwargs):
            try:
                yield
            finally:
                seen.append((self.csv.read_bytes(), self.meta.read_bytes()))
        with patch.object(cache.cache_guard, 'symbol_lock', lock):
            with self.assertRaisesRegex(ValueError, 'audit'):
                initial = cache._before_fetch(self.symbol)
                with cache._write_pair(self.symbol, initial, list(initial)):
                    self.csv.write_bytes(b'pending')
                    self.meta.write_bytes(b'pending')
                    raise ValueError('audit')
        self.assertEqual(seen, [(b'original data', b'original metadata')])

    def test_other_writer_is_not_rolled_back(self):
        state = cache._before_fetch(self.symbol)
        self.csv.write_bytes(b'new owner')
        with self.assertRaises(cache.CacheConflict):
            with cache._write_pair(self.symbol, state, list(state)):
                self.fail('must not publish')
        self.assertEqual(self.csv.read_bytes(), b'new owner')

    def test_damaged_pair_is_not_an_empty_view(self):
        self.meta.unlink()
        with self.assertRaises(cache.CacheConflict):
            cache._before_fetch(self.symbol)
        self.assertEqual(self.csv.read_bytes(), b'original data')

    def test_read_failure_cannot_be_mistaken_for_missing(self):
        with patch.object(Path, 'read_bytes', side_effect=PermissionError):
            with self.assertRaises(cache.AddSymbolError):
                cache._before_fetch(self.symbol)
        self.assertEqual(self.csv.read_bytes(), b'original data')
