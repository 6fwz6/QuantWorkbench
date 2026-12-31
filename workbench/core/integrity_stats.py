"""Evidence limits for the adaptive walk-forward protocol (no p-value gate)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from workbench.core import overfit

MIN_OBSERVATIONS = 60
MIN_FILLS = 5
MIN_BLOCKS = 8


def assess(return_blocks: Sequence[Sequence[float]], *, fills: int,
           complete: bool, run_bootstrap: bool) -> dict[str, Any]:
    """Qualify a descriptive time-block simulation; never infer market alpha.

    Thresholds are practical evidence floors, not a proof of independence.
    Contiguous fragments are drawn within each OOS window, never through a
    reset, missing window, or sample-end wrap. Distinct folds can still share
    training history and market regimes.
    """
    blocks = [np.asarray(values, dtype=float) for values in return_blocks if len(values)]
    sizes = [int(len(values)) for values in blocks]
    n = sum(sizes)
    length = max(2, int(round(n ** (1.0 / 3.0))))
    finite = all(np.isfinite(a).all() and (a > -1.0).all() for a in blocks)
    # Apply the same bounded, newest-first observation cap before qualification.
    capped = []
    remaining = overfit.MAX_BOOT_OBS
    for a in reversed(blocks):
        if not remaining:
            break
        kept = a[-remaining:]
        capped.append(kept)
        remaining -= len(kept)
    eligible = [a for a in reversed(capped) if len(a) >= length]
    used = sum(len(a) for a in eligible)
    non_overlapping_blocks = sum(len(a) // length for a in eligible)
    reasons = []
    if not finite:
        reasons.append("存在无效回报或全部亏损观测；不跨越或隐藏该观测。")
    if not complete:
        reasons.append("测试窗未全部完成；不对部分样本推断。")
    if used < MIN_OBSERVATIONS:
        reasons.append("可进入完整时间块的回报不足 %d 条。" % MIN_OBSERVATIONS)
    if int(fills) < MIN_FILLS:
        reasons.append("成交不足 %d 笔；空仓的恒定回报不提供稳健性证据。" % MIN_FILLS)
    if non_overlapping_blocks < MIN_BLOCKS:
        reasons.append("不重叠时间块不足 %d 个。" % MIN_BLOCKS)
    if eligible and float(np.std(np.concatenate(eligible))) <= 1e-12:
        reasons.append("收益近乎恒定；无法估计有信息量的波动。")
    dsr = {
        "status": "insufficient", "observations": n, "dsr": None,
        "note": "WFA 是逐窗选参序列：诊断格数不等于预先登记的完整试次族，"
                "且未校准自相关与试次相关；不据此报 DSR 显著性。",
    }
    fdr = {
        "status": "not_applicable", "q_value": None,
        "note": "成本档与 WFA 窗不是独立假设族。只有预设假设族、有效的依赖校正 p 值才用 FDR；"
                "BH 需独立或合适正依赖，否则用可辩护的依赖控制（如 BY）。",
    }
    if reasons:
        bootstrap = {"status": "insufficient", "note": " ".join(reasons)}
    elif not run_bootstrap:
        bootstrap = {"status": "not_requested", "note": "未开启分块情景模拟。"}
    else:
        bootstrap = overfit.block_bootstrap(np.concatenate(eligible), block=length, segments=eligible)
        if bootstrap.get("status") == "ok":
            bootstrap["note"] = "窗口内移动块情景：仅描述当前样本假设下的路径；不是显著性或未来破产概率。"
    bootstrap.update(block=length, observations=used, non_overlapping_blocks=non_overlapping_blocks,
                     dropped_observations=n-used)
    return {
        "status": "insufficient" if reasons else "descriptive",
        "observations": n,
        "window_observations": sizes,
        "fills": int(fills),
        "minimums": {"observations": MIN_OBSERVATIONS, "fills": MIN_FILLS, "blocks": MIN_BLOCKS},
        "warnings": reasons,
        "bootstrap": bootstrap, "dsr": dsr, "fdr": fdr,
    }
