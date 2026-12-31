# -*- coding: utf-8 -*-
"""V7.5.0: parameter plateau scoring.

A single best grid cell is often noise. This module looks at each cell
and its immediate neighbours (one step in every parameter direction), then
ranks cells by how good the surrounding region is. Isolated spikes are
flagged instead of recommended.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

DEFAULT_DIMS = ("bb_window", "bb_k")
DEFAULT_METRIC = "sharpe"
SPIKE_GAP = 0.75
MIN_NEIGHBOURS = 2


def _value(row: Dict[str, Any], key: str) -> Optional[float]:
    try:
        value = row.get(key)
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _axis(values: Iterable[float]) -> Dict[float, int]:
    unique = sorted({round(float(item), 6) for item in values})
    return {value: index for index, value in enumerate(unique)}


def analyse(
    rows: Sequence[Dict[str, Any]],
    *,
    dims: Sequence[str] = DEFAULT_DIMS,
    metric: str = DEFAULT_METRIC,
    min_trades: int = 0,
    trades_key: str = "trades",
) -> Dict[str, Any]:
    """Score every grid cell by its own metric and its adjacent neighbours."""
    keys = tuple(dims)
    usable: List[Dict[str, Any]] = []
    for row in rows or []:
        score = _value(row, metric)
        if score is None:
            continue
        if min_trades and (_value(row, trades_key) or 0) < min_trades:
            continue
        point = {}
        for dim in keys:
            value = _value(row, dim)
            if value is None:
                break
            point[dim] = value
        else:
            usable.append({"row": row, "point": point, "metric": score})
    if not usable:
        return {
            "cells": [], "recommended": None, "spikes": [],
            "dims": list(keys), "metric": metric, "note": "没有可用的网格。",
        }
    axes = {dim: _axis([cell["point"][dim] for cell in usable]) for dim in keys}
    lookup = {
        tuple(axes[dim][cell["point"][dim]] for dim in keys): cell
        for cell in usable
    }
    cells: List[Dict[str, Any]] = []
    for cell in usable:
        coords = tuple(axes[dim][cell["point"][dim]] for dim in keys)
        neighbour_values: List[float] = []
        for delta in _delta_vectors(len(keys)):
            other = tuple(coords[i] + delta[i] for i in range(len(keys)))
            if other == coords:
                continue
            found = lookup.get(other)
            if found is not None:
                neighbour_values.append(float(found["metric"]))
        count = len(neighbour_values)
        mean = sum(neighbour_values) / count if count else None
        variance = (
            sum((value - mean) ** 2 for value in neighbour_values) / count
            if count and mean is not None else None
        )
        std = variance ** 0.5 if variance is not None else None
        own = float(cell["metric"])
        if count:
            score = own * 0.4 + float(mean) * 0.6
            gap = own - float(mean)
        else:
            score = own * 0.4
            gap = 0.0
        spike = bool(count >= MIN_NEIGHBOURS and gap > SPIKE_GAP)
        if spike:
            # An isolated peak is not a plateau: rank it by its surroundings only.
            score = float(mean)
        cells.append({
            "params": dict(cell["point"]),
            "metric": round(own, 6),
            "neighbours": count,
            "neighbour_mean": round(float(mean), 6) if mean is not None else None,
            "neighbour_std": round(float(std), 6) if std is not None else None,
            "plateau_score": round(float(score), 6),
            "gap": round(float(gap), 6),
            "spike": spike,
        })
    ranked = sorted(cells, key=lambda item: item["plateau_score"], reverse=True)
    spikes = [item for item in ranked if item["spike"]]
    recommended = next((item for item in ranked if not item["spike"]), ranked[0])
    best_metric = max(cells, key=lambda item: item["metric"])
    note = ""
    if recommended is not best_metric:
        note = "按单点最好的是 %s（%.3f），但它不在平台上；推荐选择邻域更好的格子。" % (
            _format_params(best_metric["params"]), best_metric["metric"])
    return {
        "cells": ranked,
        "recommended": recommended,
        "spikes": spikes,
        "best_metric": best_metric,
        "dims": list(keys),
        "metric": metric,
        "note": note,
    }


def _delta_vectors(n: int) -> List[Tuple[int, ...]]:
    vectors: List[Tuple[int, ...]] = [()]
    for _ in range(n):
        grown: List[Tuple[int, ...]] = []
        for vector in vectors:
            for step in (-1, 0, 1):
                grown.append(vector + (step,))
        vectors = grown
    return [vector for vector in vectors if any(vector)]


def _format_params(params: Dict[str, Any]) -> str:
    return " · ".join("%s=%s" % (key, ("%g" % value)) for key, value in params.items())


def summary_lines(result: Dict[str, Any]) -> List[str]:
    recommended = result.get("recommended")
    if not recommended:
        return ["没有可评估的网格。"]
    lines = [
        "推荐：%s，平台分 %.3f，自身 %.3f，邻域均值 %s（%d 个邻格）。" % (
            _format_params(recommended["params"]), recommended["plateau_score"],
            recommended["metric"],
            "—" if recommended["neighbour_mean"] is None else "%.3f" % recommended["neighbour_mean"],
            recommended["neighbours"]),
    ]
    spikes = result.get("spikes") or []
    if spikes:
        lines.append("发现 %d 个孤立尖峰（自身明显高于四周），不推荐直接采用：" % len(spikes))
        for item in spikes[:5]:
            lines.append("  · %s（%.3f，邻域 %s）" % (
                _format_params(item["params"]), item["metric"],
                "—" if item["neighbour_mean"] is None else "%.3f" % item["neighbour_mean"]))
    if result.get("note"):
        lines.append(result["note"])
    return lines


def to_frame(result: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in result.get("cells") or []:
        row = dict(item["params"])
        row.update({
            "平台分": item["plateau_score"],
            "自身": item["metric"],
            "邻域均值": item["neighbour_mean"],
            "邻域标准差": item["neighbour_std"],
            "邻格数": item["neighbours"],
            "尖峰": "是" if item["spike"] else "否",
        })
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "DEFAULT_DIMS",
    "DEFAULT_METRIC",
    "MIN_NEIGHBOURS",
    "SPIKE_GAP",
    "analyse",
    "summary_lines",
    "to_frame",
]
