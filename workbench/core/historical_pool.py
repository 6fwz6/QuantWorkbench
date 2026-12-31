"""Daily liquidity universes reconstructed from the current local warehouse.

Selection uses only local unadjusted stock bars through each session close.
Local bar dates stand in for exchange sessions; absent sessions are not
reconstructed. The warehouse has no dated listing/delisting/suspension roster
or publication/revision vintages: omitted and later backfilled observations
can change membership or ranks. This is not a historically investable universe,
an execution signal, or a historical portfolio backtest.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

LOOKBACK_SESSIONS = 20
MIN_OBSERVATIONS = 15
MAX_CALENDAR_DAYS = 366
MAX_MEMBERS_PER_DAY = 1000

# Recognize mainland stock code families, not funds, indices or other assets.
# This code filter is not an exchange membership record.
_STOCK = (
    "regexp_full_match(b.thscode, '(60|68)[0-9]{4}[.]SH|(00|30)[0-9]{4}[.]SZ|"
    "(4[0-9]|8[0-9])[0-9]{4}[.]BJ|920[0-9]{3}[.]BJ') AND NOT starts_with(b.thscode, '899')"
)
_RAW_STOCK = f"{_STOCK} AND b.adjusted = 'none'"

_QUERY = f"""
WITH request AS (
    SELECT CAST(? AS DATE) AS first_day, CAST(? AS DATE) AS last_day, CAST(? AS INTEGER) AS top_n
), warmup AS (
    SELECT DISTINCT b.trade_date FROM daily_bars b, request r
    WHERE b.trade_date < r.first_day AND {_RAW_STOCK}
    ORDER BY b.trade_date DESC LIMIT {LOOKBACK_SESSIONS - 1}
), local_days AS (
    SELECT trade_date FROM warmup
    UNION ALL
    SELECT DISTINCT b.trade_date FROM daily_bars b, request r
    WHERE b.trade_date BETWEEN r.first_day AND r.last_day AND {_RAW_STOCK}
), calendar AS (
    SELECT trade_date, ROW_NUMBER() OVER (ORDER BY trade_date) AS session_id FROM local_days
), observed AS (
    SELECT c.trade_date, c.session_id, b.thscode,
           CASE WHEN COUNT(*) = 1 THEN
               MAX(CASE WHEN isfinite(b.turnover) AND b.turnover > 0 THEN b.turnover END)
           END AS turnover
    FROM daily_bars b JOIN calendar c ON b.trade_date = c.trade_date
    WHERE {_RAW_STOCK}
    GROUP BY c.trade_date, c.session_id, b.thscode
), rolling AS (
    SELECT *, AVG(turnover) OVER liquidity_window AS avg_turnover,
           COUNT(turnover) OVER liquidity_window AS valid_days,
           MIN(CASE WHEN turnover IS NOT NULL THEN trade_date END) OVER liquidity_window AS first_observation
    FROM observed
    WINDOW liquidity_window AS (PARTITION BY thscode ORDER BY session_id
                                RANGE BETWEEN {LOOKBACK_SESSIONS - 1} PRECEDING AND CURRENT ROW)
), scored AS (
    SELECT *, session_id >= {LOOKBACK_SESSIONS} AND turnover IS NOT NULL
              AND valid_days >= {MIN_OBSERVATIONS} AS eligible
    FROM rolling, request r WHERE trade_date >= r.first_day
), daily AS (
    SELECT trade_date, LEAST(MAX(session_id), {LOOKBACK_SESSIONS}) AS lookback_sessions,
           COUNT(*) AS observed, COUNT(turnover) AS usable, COUNT(*) FILTER (WHERE eligible) AS eligible
    FROM scored GROUP BY trade_date
), ranked AS (
    SELECT trade_date, thscode, avg_turnover, valid_days, first_observation,
           ROW_NUMBER() OVER (PARTITION BY trade_date ORDER BY avg_turnover DESC, thscode) AS pool_rank
    FROM scored WHERE eligible
)
SELECT d.*, LEAST(d.eligible, r.top_n) AS selected,
       m.pool_rank, m.thscode, m.avg_turnover, m.valid_days, m.first_observation
FROM daily d CROSS JOIN request r
LEFT JOIN ranked m ON m.trade_date = d.trade_date AND m.pool_rank <= r.top_n
ORDER BY d.trade_date, m.pool_rank
"""
_DAY_COLUMNS = ["trade_date", "lookback_sessions", "observed", "usable", "eligible", "selected"]
_MEMBER_COLUMNS = ["trade_date", "pool_rank", "thscode", "avg_turnover", "valid_days", "first_observation"]


@dataclass(frozen=True)
class HistoricalPool:
    start: str
    end: str
    as_of: str
    effective_end: str
    limit: int
    days: pd.DataFrame
    members: pd.DataFrame


def reconstruct(start: str, end: str, *, as_of: str, limit: int, con: Any = None) -> HistoricalPool:
    """Rank each local trading day using only that day and earlier observations.

    A name must have a unique, positive, finite turnover observation on the
    rank day and on at least 15 of the 20 local sessions (rank day included).
    Missing, invalid and duplicate stock-days do not count as observations.
    There is no fallback to a later pool or to current ticker metadata.
    """
    try:
        first, last, decision = (date.fromisoformat(str(v).strip()) for v in (start, end, as_of))
    except ValueError as exc:
        raise ValueError("请用 YYYY-MM-DD 填写组池开始日、结束日和决策日。") from exc
    cutoff = min(last, decision)
    if first > cutoff:
        raise ValueError("组池开始日不能晚于有效截止日。")
    if (cutoff - first).days >= MAX_CALENDAR_DAYS:
        raise ValueError("单次最多重建 %d 个日历日，请缩短有效区间。" % MAX_CALENDAR_DAYS)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_MEMBERS_PER_DAY:
        raise ValueError("流动性前 N 必须是 1 到 %d 之间的整数。" % MAX_MEMBERS_PER_DAY)
    own = con is None
    if own:
        from workbench.core import market_dump

        con = market_dump.connect(read_only=True)
    try:
        rows = con.execute(_QUERY, [first, cutoff, limit]).fetchdf()
    finally:
        if own:
            con.close()
    days = rows.loc[:, _DAY_COLUMNS].drop_duplicates("trade_date").reset_index(drop=True)
    members = rows.loc[rows["pool_rank"].notna(), _MEMBER_COLUMNS].reset_index(drop=True)
    for frame in (days, members):
        frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d")
    members["first_observation"] = pd.to_datetime(members["first_observation"]).dt.strftime("%Y-%m-%d")
    members[["pool_rank", "valid_days"]] = members[["pool_rank", "valid_days"]].astype("int64")
    return HistoricalPool(str(first), str(last), str(decision), str(cutoff), limit, days, members)
