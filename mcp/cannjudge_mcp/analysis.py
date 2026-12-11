"""优化分析.

计分公式：score = 2 * Σ(50) min(1, tbest_i / time_i) ** 1.8   满分 100

由此推出的几个可在提交间直接使用的量：

  contribution_i = 2 * min(1, b/t)^1.8          该点已拿到的分
  headroom_i     = 2 - contribution_i           该点还能拿的分
  gap_pct_i      = (t - b)/b * 100              落后百分比

  d(score_i)/dt  = -3.6 * b^1.8 / t^2.8         每慢 1µs 损失多少分
                  （t=b 时 = -3.6/b ≈ -1.0 分/µs，极其陡）

注意 min() 的钳位：t <= b 时该项恒为 1，**再快也不加分**。
所以优化目标是「把每个点压到 tbest 以内」，而不是无限提速。
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

from .models import PER_CASE_MAX, SCORE_EXP, TOTAL_MAX, CaseResult, SubmissionResult


# ---------------------------------------------------------------- 单次分析


def analyze(res: SubmissionResult) -> dict[str, Any]:
    """对一次提交做完整优化分析."""
    vis = [c for c in res.visible if c.time and c.best_time]
    hid = res.hidden

    rows = []
    for c in vis:
        assert c.time and c.best_time
        d = c.to_dict(include_msg=False)
        d["sensitivity_pt_per_us"] = round(_sensitivity(c.time, c.best_time), 4)
        d["us_to_max"] = round(max(0.0, c.time - c.best_time), 4)
        rows.append(d)

    rows_by_headroom = sorted(rows, key=lambda x: x["headroom"] or 0, reverse=True)
    rows_by_sensitivity = sorted(
        rows, key=lambda x: abs(x["sensitivity_pt_per_us"] or 0), reverse=True
    )

    vis_head = sum((c.headroom or 0.0) for c in vis)
    score = res.score
    total_head = (TOTAL_MAX - score) if score is not None else None

    # 目标规划
    plans: dict[str, Any] = {}
    if score is not None:
        for target in _targets(score):
            plans[f"to_{target:g}"] = _plan(score, target, vis, len(hid))

    return {
        "ok": True,
        "sid": res.sid,
        "status": res.status,
        "score": score,
        "score_max": TOTAL_MAX,
        "score_pct": round(score / TOTAL_MAX * 100, 2) if score is not None else None,
        "counts": res.status_counts(),
        "n_visible": len(vis),
        "n_hidden": len(hid),
        "aggregate": {
            "visible_term_sum": _r(res.visible_term_sum()),
            "visible_headroom_sum": round(vis_head, 4),
            "hidden_term_sum_derived": _r(res.derived_hidden_term_sum()),
            "hidden_mean_term_derived": _r(res.derived_hidden_mean_term()),
            "hidden_implied_ratio_derived": _r(res.derived_hidden_implied_ratio()),
            "total_headroom": _r(total_head),
            "explain": (
                "score = 2*(Σvisible term + Σhidden term)。平台不下发隐藏点 time，"
                "但总分含它们：Σhidden = score/2 - Σvisible。"
                "hidden_implied_ratio 是隐藏点平均 time/tbest 的反解值。"
            ),
        },
        "visible_cases": rows,
        "bottlenecks_by_headroom": rows_by_headroom[:10],
        "bottlenecks_by_sensitivity": rows_by_sensitivity[:10],
        "plans": plans,
        "notes": _notes(res, vis, hid),
    }


def _targets(score: float) -> list[float]:
    out = []
    for t in (60, 70, 75, 80, 85, 90, 95, 100):
        if t > score + 0.5:
            out.append(float(t))
    return out[:4]


def _plan(score: float, target: float, vis: list[CaseResult], n_hidden: int) -> dict[str, Any]:
    """给出「达到 target 分」的两种路径."""
    need = target - score
    # 路径 A：可见点全部压到 tbest
    vis_gain = sum((c.headroom or 0.0) for c in vis)
    rest = need - vis_gain
    # 路径 B：均匀提速系数
    uniform = None
    if score > 0:
        # 假设所有项按同一比例提升 -> 近似需要 term 提升 factor
        cur = score / PER_CASE_MAX
        tgt = target / PER_CASE_MAX
        if tgt > cur > 0:
            # (b/t) 提升 k 倍 => term * k^1.8
            k = (tgt / cur) ** (1.0 / SCORE_EXP)
            uniform = round(1.0 / k, 4)  # time 需要缩小的比例
    return {
        "target": target,
        "need_points": round(need, 2),
        "path_a_max_visible_to_tbest": round(vis_gain, 2),
        "path_a_remaining_from_hidden": round(max(0.0, rest), 2),
        "path_a_feasible": rest <= 0.01,
        "path_b_uniform_time_factor": uniform,
        "path_b_explain": (
            "若所有点 time 同比缩小到 factor 倍（1.0=不变），"
            "则 total term 放大 factor^-1.8" if uniform else None
        ),
    }


def _sensitivity(t: float, b: float) -> float:
    """d(score_i)/dt，单位 分/µs. t<=b 时为 0（已被 min 钳位）."""
    if t <= b:
        return 0.0
    return -3.6 * (b ** SCORE_EXP) / (t ** (SCORE_EXP + 1.0))


def _notes(res: SubmissionResult, vis: list[CaseResult], hid: list[CaseResult]) -> list[str]:
    out: list[str] = []
    if res.status != "Pass":
        out.append(f"本次状态 {res.status} —— 非 Pass，先修正确性再谈性能。")
    fast = [c for c in vis if c.ratio is not None and c.ratio <= 1.0]
    if fast:
        out.append(
            f"{len(fast)}/{len(vis)} 个可见点已达/超过 tbest（term 已钳位到 1），"
            "继续优化这些点**不会加分**。"
        )
    slow = [c for c in vis if c.ratio is not None and c.ratio > 1.2]
    if slow:
        out.append(f"{len(slow)} 个可见点慢于 tbest 20% 以上，是主要可回收空间。")
    if res.score is None:
        out.append("未取到榜单分：可能本次提交未入榜（非 Pass）或榜单接口暂不可用。")
    mt = res.derived_hidden_mean_term()
    if mt is not None and mt < 0.7:
        out.append(
            f"隐藏点平均 term 仅 {mt:.3f} —— 隐藏 shape 上的性能明显差于可见点，"
            "优先检查大 shape / 非常规 dtype 的分块策略。"
        )
    return out


# ---------------------------------------------------------------- 对比


def compare(a: SubmissionResult, b: SubmissionResult) -> dict[str, Any]:
    """逐点比较两次提交（a=旧, b=新）."""
    n = max(len(a.cases), len(b.cases))
    rows = []
    win = loss = tie = 0
    d_terms = 0.0

    for i in range(n):
        ca = a.cases[i] if i < len(a.cases) else None
        cb = b.cases[i] if i < len(b.cases) else None
        if ca is None or cb is None:
            continue
        ta, tb = ca.time, cb.time
        d_t = (tb - ta) if (ta and tb) else None
        d_term = None
        if ca.term is not None and cb.term is not None:
            d_term = cb.term - ca.term
            d_terms += d_term
        if d_t is not None:
            if d_t < -0.01:
                win += 1
            elif d_t > 0.01:
                loss += 1
            else:
                tie += 1
        rows.append({
            "i": i,
            "status_a": ca.testcase_status,
            "status_b": cb.testcase_status,
            "time_a": _r(ta),
            "time_b": _r(tb),
            "delta_us": _r(d_t),
            "delta_pct": _r((d_t / ta * 100) if (d_t is not None and ta) else None, 2),
            "term_a": _r(ca.term),
            "term_b": _r(cb.term),
            "delta_term": _r(d_term),
            "hidden": ca.is_hidden,
        })

    d_score_obs = None
    if a.score is not None and b.score is not None:
        d_score_obs = b.score - a.score

    return {
        "ok": True,
        "a": {"sid": a.sid, "status": a.status, "score": a.score},
        "b": {"sid": b.sid, "status": b.status, "score": b.score},
        "summary": {
            "faster": win,
            "slower": loss,
            "same": tie,
            "delta_total_term_visible": _r(d_terms),
            "delta_score_predicted": _r(d_terms * PER_CASE_MAX, 2),
            "delta_score_observed": _r(d_score_obs, 2),
            "prediction_error": _r(
                (d_terms * PER_CASE_MAX - d_score_obs) if d_score_obs is not None else None, 2
            ),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------- 稳定性


def stability(results: list[SubmissionResult]) -> dict[str, Any]:
    """同一 payload 多次提交的耗时稳定性 —— 判断噪声地板."""
    if not results:
        return {"ok": False, "reason": "no results"}
    n = min(len(r.cases) for r in results)
    per_case = []
    for i in range(n):
        ts = [r.cases[i].time for r in results if i < len(r.cases) and r.cases[i].time]
        if len(ts) < 2:
            continue
        mean = statistics.fmean(ts)
        sd = statistics.pstdev(ts)
        per_case.append({
            "i": i,
            "n": len(ts),
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "cv_pct": round(sd / mean * 100, 2) if mean else None,
            "min": round(min(ts), 4),
            "max": round(max(ts), 4),
            "spread": round(max(ts) - min(ts), 4),
        })
    cvs = [c["cv_pct"] for c in per_case if c["cv_pct"] is not None]
    scores = [r.score for r in results if r.score is not None]
    return {
        "ok": True,
        "n_runs": len(results),
        "cases": per_case,
        "mean_cv_pct": round(statistics.fmean(cvs), 2) if cvs else None,
        "max_cv_pct": round(max(cvs), 2) if cvs else None,
        "score_mean": round(statistics.fmean(scores), 2) if scores else None,
        "score_sd": round(statistics.pstdev(scores), 2) if len(scores) > 1 else None,
        "interpretation": (
            "cv_pct 是同一 payload 的耗时变异系数。"
            "改进幅度若小于 1 个 cv，视为噪声内，不可信。"
        ),
    }


# ---------------------------------------------------------------- 工具


def _r(x: float | None, nd: int = 4) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def to_csv(res: SubmissionResult) -> str:
    """导出 CSV，供 pandas/notebook 离线分析."""
    head = ("index,status,hidden,time_us,best_time_us,precision_ratio,"
            "ratio,term,contribution,headroom,gap_pct,type,testcase_id")
    lines = [head]
    for c in res.cases:
        lines.append(",".join(str(x) for x in (
            c.index,
            c.testcase_status,
            int(c.is_hidden),
            "" if c.time is None else round(c.time, 6),
            "" if c.best_time is None else round(c.best_time, 6),
            "" if c.precision_ratio is None else c.precision_ratio,
            "" if c.ratio is None else round(c.ratio, 6),
            "" if c.term is None else round(c.term, 6),
            "" if c.contribution is None else round(c.contribution, 6),
            "" if c.headroom is None else round(c.headroom, 6),
            "" if c.gap_pct is None else round(c.gap_pct, 3),
            c.type, c.testcase_id,
        )))
    return "\n".join(lines)
