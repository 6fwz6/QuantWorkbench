# -*- coding: utf-8 -*-
"""V7.5.0: broker fill reconciliation and execution quality.

Compares a broker CSV (or pasted rows) against the simulated fills of one
backtest, then reports adverse slippage in bps, fee differences and the
orders that only exist on one side. Local only: nothing is uploaded.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "date": ("成交日期", "日期", "成交时间", "date", "trade_date", "time"),
    "symbol": ("证券代码", "代码", "股票代码", "symbol", "code"),
    "side": ("买卖标志", "买卖方向", "操作", "方向", "side", "bs"),
    "price": ("成交价格", "成交均价", "价格", "price"),
    "qty": ("成交数量", "数量", "成交量", "qty", "shares", "volume"),
    "fee": ("手续费", "费用", "佣金", "fee", "commission"),
    "amount": ("成交金额", "金额", "amount"),
}

BUY_WORDS = {"b", "buy", "买入", "买", "买进", "证券买入"}
SELL_WORDS = {"s", "sell", "卖出", "卖", "卖出平仓", "证券卖出"}


def _pick_column(frame: pd.DataFrame, field: str) -> Optional[str]:
    lookup = {str(col).strip().lower(): col for col in frame.columns}
    for alias in COLUMN_ALIASES[field]:
        hit = lookup.get(alias.strip().lower())
        if hit is not None:
            return hit
    return None


def normalise_side(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in BUY_WORDS:
        return "buy"
    if text in SELL_WORDS:
        return "sell"
    if "买" in text:
        return "buy"
    if "卖" in text:
        return "sell"
    raise ValueError("无法识别买卖方向：%s" % value)


def read_broker_csv(path: Path, *, encoding: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a broker export with Chinese or English headers."""
    target = Path(path)
    frame = None
    for codec in ([encoding] if encoding else ["utf-8-sig", "gbk"]):
        try:
            frame = pd.read_csv(target, encoding=codec)
            break
        except UnicodeDecodeError:
            continue
    if frame is None:
        raise ValueError("无法解码 CSV，请另存为 UTF-8 或 GBK")
    return normalise_broker(frame)


def normalise_broker(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    if frame is None or len(frame) == 0:
        return []
    columns = {field: _pick_column(frame, field) for field in COLUMN_ALIASES}
    missing = [field for field in ("date", "symbol", "side", "price", "qty") if columns[field] is None]
    if missing:
        raise ValueError("缺少必要列：%s" % "、".join(missing))
    records: List[Dict[str, Any]] = []
    for _, row in frame.iterrows():
        try:
            price = float(str(row[columns["price"]]).replace(",", ""))
            qty = float(str(row[columns["qty"]]).replace(",", ""))
        except (TypeError, ValueError):
            continue
        if price <= 0 or qty <= 0:
            continue
        fee = 0.0
        if columns["fee"] is not None:
            try:
                fee = float(str(row[columns["fee"]]).replace(",", "") or 0)
            except (TypeError, ValueError):
                fee = 0.0
        date_text = str(row[columns["date"]]).strip()[:10]
        records.append({
            "date": date_text,
            "symbol": str(row[columns["symbol"]]).strip().split(".")[0].zfill(6),
            "side": normalise_side(row[columns["side"]]),
            "price": price,
            "qty": qty,
            "fee": fee,
            "amount": price * qty,
        })
    return records


def normalise_simulated(fills: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for fill in fills or []:
        try:
            price = float(fill.get("price") or fill.get("fill_price") or 0)
            qty = float(fill.get("qty") or fill.get("shares") or fill.get("quantity") or 0)
        except (TypeError, ValueError):
            continue
        if price <= 0 or qty <= 0:
            continue
        date_text = str(fill.get("date") or fill.get("fill_date") or "")[:10]
        try:
            side = normalise_side(fill.get("side"))
        except ValueError:
            continue
        records.append({
            "date": date_text,
            "symbol": str(fill.get("symbol") or "").strip().split(".")[0].zfill(6),
            "side": side,
            "price": price,
            "qty": qty,
            "fee": float(fill.get("fee") or fill.get("commission") or 0.0),
            "amount": price * qty,
            "order_id": str(fill.get("order_id") or ""),
        })
    return records


def _adverse_bps(side: str, broker_price: float, sim_price: float) -> float:
    """Positive means worse than the simulation, for either side."""
    if sim_price <= 0:
        return 0.0
    diff = (broker_price - sim_price) / sim_price * 10000.0
    return diff if side == "buy" else -diff


def reconcile(
    broker: Sequence[Dict[str, Any]],
    simulated: Sequence[Dict[str, Any]],
    *,
    qty_tolerance: float = 0.01,
) -> Dict[str, Any]:
    """Greedy match on symbol + side + date, nearest quantity first."""
    remaining = list(simulated or [])
    matches: List[Dict[str, Any]] = []
    unmatched_broker: List[Dict[str, Any]] = []
    for fill in broker or []:
        candidates = [
            (idx, item) for idx, item in enumerate(remaining)
            if item.get("symbol") == fill.get("symbol")
            and item.get("side") == fill.get("side")
            and item.get("date") == fill.get("date")
        ]
        chosen = None
        if candidates:
            candidates.sort(
                key=lambda pair: abs(float(pair[1].get("qty") or 0) - float(fill.get("qty") or 0)),
            )
            idx, item = candidates[0]
            allowed = max(1.0, float(fill.get("qty") or 0) * qty_tolerance)
            if abs(float(item.get("qty") or 0) - float(fill.get("qty") or 0)) <= allowed:
                chosen = (idx, item)
        if chosen is None:
            unmatched_broker.append(dict(fill))
            continue
        idx, item = chosen
        remaining.pop(idx)
        adverse = _adverse_bps(str(fill.get("side")), float(fill["price"]), float(item["price"]))
        matches.append({
            "date": fill.get("date"),
            "symbol": fill.get("symbol"),
            "side": fill.get("side"),
            "broker_price": float(fill["price"]),
            "sim_price": float(item["price"]),
            "broker_qty": float(fill["qty"]),
            "sim_qty": float(item["qty"]),
            "adverse_bps": round(adverse, 2),
            "slippage_amount": round(adverse / 10000.0 * float(fill["price"]) * float(fill["qty"]), 2),
            "broker_fee": float(fill.get("fee") or 0),
            "sim_fee": float(item.get("fee") or 0),
            "order_id": item.get("order_id") or "",
        })
    matched_qty = sum(item["broker_qty"] for item in matches)
    broker_qty = sum(float(item.get("qty") or 0) for item in broker or [])
    total_amount = sum(item["broker_price"] * item["broker_qty"] for item in matches)
    weighted = (
        sum(item["adverse_bps"] * item["broker_price"] * item["broker_qty"] for item in matches) / total_amount
        if total_amount > 0 else 0.0
    )
    stats = {
        "broker_count": len(broker or []),
        "simulated_count": len(simulated or []),
        "matched_count": len(matches),
        "unmatched_broker": len(unmatched_broker),
        "unmatched_simulated": len(remaining),
        "qty_match_pct": round(matched_qty / broker_qty * 100.0, 2) if broker_qty > 0 else None,
        "avg_adverse_bps": round(sum(item["adverse_bps"] for item in matches) / len(matches), 2) if matches else None,
        "weighted_adverse_bps": round(weighted, 2) if matches else None,
        "total_slippage_amount": round(sum(item["slippage_amount"] for item in matches), 2),
        "broker_fee": round(sum(item["broker_fee"] for item in matches), 2),
        "sim_fee": round(sum(item["sim_fee"] for item in matches), 2),
    }
    stats["fee_diff"] = round(stats["broker_fee"] - stats["sim_fee"], 2)
    return {
        "matches": matches,
        "unmatched_broker": unmatched_broker,
        "unmatched_simulated": remaining,
        "stats": stats,
    }


def summary_lines(result: Dict[str, Any]) -> List[str]:
    stats = result.get("stats") or {}
    lines = [
        "成交匹配 %d / %d 笔，数量匹配率 %s%%。" % (
            stats.get("matched_count", 0), stats.get("broker_count", 0),
            stats.get("qty_match_pct") if stats.get("qty_match_pct") is not None else "—"),
    ]
    if stats.get("weighted_adverse_bps") is not None:
        lines.append(
            "加权不利滑点 %.2f bp（正=比模拟差），金额约 %.2f 元。" % (
                stats["weighted_adverse_bps"], stats["total_slippage_amount"]))
    if stats.get("unmatched_broker"):
        lines.append("有 %d 笔券商成交在模拟里找不到。" % stats["unmatched_broker"])
    if stats.get("unmatched_simulated"):
        lines.append("有 %d 笔模拟成交在券商流水里找不到。" % stats["unmatched_simulated"])
    lines.append("费用差（券商−模拟）%.2f 元。" % stats.get("fee_diff", 0.0))
    return lines


def to_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in result.get("matches") or []:
        rows.append({
            "日期": item.get("date"),
            "代码": item.get("symbol"),
            "方向": "买入" if item.get("side") == "buy" else "卖出",
            "券商价": item.get("broker_price"),
            "模拟价": item.get("sim_price"),
            "数量": item.get("broker_qty"),
            "不利滑点(bp)": item.get("adverse_bps"),
            "滑点金额": item.get("slippage_amount"),
            "券商费用": item.get("broker_fee"),
            "模拟费用": item.get("sim_fee"),
        })
    return pd.DataFrame(rows, columns=[
        "日期", "代码", "方向", "券商价", "模拟价", "数量",
        "不利滑点(bp)", "滑点金额", "券商费用", "模拟费用",
    ])


__all__ = [
    "COLUMN_ALIASES",
    "normalise_broker",
    "normalise_side",
    "normalise_simulated",
    "read_broker_csv",
    "reconcile",
    "summary_lines",
    "to_frame",
]
