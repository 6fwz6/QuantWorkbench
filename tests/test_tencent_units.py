"""Price adapters must convert provider units exactly once."""
import unittest
from unittest.mock import patch

from workbench.core import realtime_board as rt, update_data as updater
from workbench.core.fetchers.normalize import to_cache_frame
from workbench.core.fetchers.sources import tencent as tx
from scripts import import_watchlist as imp


class ProviderUnits(unittest.TestCase):
    def _fetch(self,symbol,quantity,adjust):
        key=tx.market_prefix(symbol)+symbol
        raw=["2026-09-21","10","10","11","9",str(quantity)]
        field='day' if adjust=='none' else 'qfqday'
        with patch.object(tx,'_get_json',return_value={'data':{key:{field:[raw]}}}):
            bars=tx.TencentFetcher().fetch_daily(symbol,'2026-09-21','2026-09-21',adjust)
        self.assertAlmostEqual(float(bars.volume.iloc[0]),1234.56)
        self.assertAlmostEqual(float(to_cache_frame(bars).volume.iloc[0]),123456.)
        self.assertEqual(float(updater._parse_price_rows([raw],'2026-09-21','2026-09-21',symbol).volume.iloc[0]),123456.)
        with patch.object(imp,"START","2026-09-21"),patch.object(imp,"END","2026-09-21"):
            cache,_=imp._parse_tencent_price_rows([raw],symbol,field,"")
            self.assertEqual(float(cache.volume.iloc[0]),123456.)

    def test_tencent_daily_raw_and_adjusted_keep_canonical_lots_in_pool(self):
        for adjust in ('none','qfq'):
            for symbol,quantity in (('688111',123456),('689009',123456),('600519',1234.56),
                                    ('300750',1234.56),('510300',1234.56),('000333',1234.56)):
                with self.subTest(adjust=adjust,symbol=symbol):self._fetch(symbol,quantity,adjust)

    def test_tencent_snapshot_converts_exactly_once_and_keeps_amount_in_yuan(self):
        for symbol,quantity in (('sh688111',321000),('sh689009',321000),('sh600519',3210),('sh510300',3210)):
            fields=['']*88
            fields[2]=symbol[-6:]
            fields[3]='10'
            fields[6]=str(quantity)
            fields[30]='20260921151201'
            fields[33]='11'
            fields[34]='9'
            fields[37]='321'
            body='v_'+symbol+'="'+'~'.join(fields)+'";'
            item=rt._parse_tencent(body.encode('gbk'))[symbol]
            self.assertEqual(item["volume"],321000.)
            self.assertEqual(item["amount"],3210000.)
