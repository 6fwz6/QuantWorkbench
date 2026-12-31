"""Read-only entry point for research daily bars, with explicit source contracts.

CSV/PIT and market DuckDB are not interchangeable. A CSV snapshot/ref keeps
its audit and raw-window checksum; a market query keeps its empty-frame and
connection semantics. No operation changes source, refreshes, or writes data.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import pandas as pd


def csv_bars(
    symbol: str, start: str = "1990-01-01", end: str = "2100-01-01",
    as_of: Optional[str] = None, adjust: str = "none",
) -> pd.DataFrame:
    """Use the local CSV/PIT cache. Missing data raises, as in the CSV backend."""
    from workbench.core import data

    return data.load_bars(symbol, start=start, end=end, as_of=as_of, adjust=adjust)


def pit_snapshot(
    symbol: str, start: str, end: str, as_of: Optional[str] = None, adjust: str = "none",
) -> Dict[str, Any]:
    """Use the CSV backend's PIT audit and data_ref, including qfq warnings."""
    from workbench.core import data

    return data.snapshot(symbol, start, end, as_of=as_of, adjust=adjust)


def prepare_pit_ref(data_ref: str) -> Dict[str, Any]:
    """Reopen a CSV ref with the engine's existing checksum/volume policy."""
    from workbench.core import data

    return data.qm.quant_prepare_ref(data_ref)


def market_bars(
    symbol: Any, start: str, end: str, *, adjust: str = "none",
    as_of: Optional[str] = None, con: Any = None,
) -> pd.DataFrame:
    """Use DuckDB for one symbol; do not fill missing bars from CSV.

    The default is raw bars. qfq is a current-vintage display view;
    qfq_as_of limits stored factors by ex-date, not by their publication.
    """
    from workbench.core import duckdb_feed

    return duckdb_feed.get_bars_from_duckdb(
        symbol, start, end, adjust=adjust, as_of=as_of, con=con,
    )


def market_batch_bars(
    symbols: Iterable[str], start: str, end: str, *,
    as_of: Optional[str] = None, con: Any = None,
) -> pd.DataFrame:
    """Read raw DuckDB bars for exchange-qualified codes through the cutoff."""
    from workbench.core import market_dump

    return market_dump.load_bars(symbols, start, end, as_of=as_of, con=con)
