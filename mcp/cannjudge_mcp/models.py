"""结果模型 —— 「详细参数」的核心.

平台原始字段（实测，逐项保留）：
  提交级  _id/ID/user_id/problem_id/create_time/status/score/judge_revision/
          public_only/judge_missing_cases/valid/theory_score/total_testcase_count/
          __v/problem/contest/group/user/can_view_code/files/tiling_*
  测点级  testcase_id/time/precision_ratio/testcase_status/score/type/msg/best_time

本模块把原始字段**全部保留**，另外派生一批优化用指标：
  ratio        = time / best_time            （1.0 = 已达平台最优）
  term         = min(1, best/time) ** 1.8    （该点对总分的贡献项）
  contribution = 2 * term                    （该点贡献的分数）
  headroom     = 2 - contribution            （该点还能再拿多少分）
  gap_pct      = (time - best) / best * 100  （落后百分比）

计分公式（cannjudge 实测）：
  score = 2 * Σ(50) min(1, tbest_i / time_i) ** 1.8     满分 100
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- 常量

SCORE_EXP = 1.8
PER_CASE_MAX = 2.0
TOTAL_MAX = 100.0

TERMINAL = {
    "Pass",
    "Wrong Answer",
    "Compile Error",
    "Runtime Error",
    "Time Limit Exceeded",
    "Fail",
    "SHUTDOWN",
    "Skipped",
}

PENDING = {
    "Pending", "Queued", "Waiting", "Compiling", "Judging", "Running",
}

HIDDEN = "Hidden"


# ---------------------------------------------------------------- 测点


@dataclass
class CaseResult:
    """单个测点的完整信息."""

    index: int
    testcase_id: str = ""
    testcase_status: str = ""
    # ---- 平台原始 ----
    time: float | None = None            # 平台下发的 device 耗时
    best_time: float | None = None       # 平台侧 tbest（全场最优）
    precision_ratio: float | None = None
    score: float | None = None           # 平台测点分（ICT 恒 0，透过仅参考）
    type: str = ""                       # default / hidden / ...
    msg: str = ""
    msg_len: int = 0
    msg_truncated: bool = False

    # ---- 派生 ----
    ratio: float | None = None           # time / best_time
    term: float | None = None            # min(1,best/time)^1.8
    contribution: float | None = None    # 2*term
    headroom: float | None = None        # 2-contribution
    gap_pct: float | None = None         # (time-best)/best*100
    is_hidden: bool = False
    is_visible: bool = False

    def compute(self) -> None:
        self.is_hidden = (self.testcase_status == HIDDEN)
        self.is_visible = not self.is_hidden
        if self.time is None or not self.time:
            return
        if self.best_time is None or not self.best_time:
            # 无 tbest 时只能报 time，不能算 ratio
            return
        self.ratio = self.time / self.best_time
        r = min(1.0, self.best_time / self.time)
        self.term = r ** SCORE_EXP
        self.contribution = PER_CASE_MAX * self.term
        self.headroom = PER_CASE_MAX - self.contribution
        self.gap_pct = (self.time - self.best_time) / self.best_time * 100.0

    @property
    def verdict(self) -> str:
        """人类可读判定."""
        if self.is_hidden:
            return "hidden(未下发)"
        if self.testcase_status == "Pass":
            if self.ratio is None:
                return "pass"
            if self.ratio <= 1.0:
                return "pass@tbest"
            if self.ratio <= 1.05:
                return "pass~tbest(≤5%)"
            if self.ratio <= 1.20:
                return "pass+20%内"
            if self.ratio <= 1.50:
                return "pass+50%内"
            return "pass-慢(>50%)"
        return self.testcase_status.lower().replace(" ", "_")

    def to_dict(self, *, include_msg: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "i": self.index,
            "status": self.testcase_status,
            "verdict": self.verdict,
            "time": _r(self.time),
            "best_time": _r(self.best_time),
            "precision_ratio": _r(self.precision_ratio),
            "ratio": _r(self.ratio, 4),
            "term": _r(self.term, 4),
            "contribution": _r(self.contribution, 3),
            "headroom": _r(self.headroom, 3),
            "gap_pct": _r(self.gap_pct, 2),
            "us_to_max": (round(max(0.0, self.time - self.best_time), 4)
                          if (self.time and self.best_time) else None),
            "sensitivity_pt_per_us": _sensitivity(self.time, self.best_time),
            "at_tbest": (self.time is not None and self.best_time is not None
                         and self.time <= self.best_time),
            "hidden": self.is_hidden,
            "testcase_id": self.testcase_id,
            "type": self.type,
            "platform_score": self.score,
        }
        if include_msg and self.msg:
            d["msg"] = self.msg
            d["msg_len"] = self.msg_len
            if self.msg_truncated:
                d["msg_truncated"] = True
        return d


# ---------------------------------------------------------------- 提交


@dataclass
class SubmissionResult:
    """一次提交的完整结果."""

    # ---- 标识 ----
    sid: str = ""                       # 平台 _id
    numeric_id: int | None = None       # 平台 ID（自增）
    user_id: str = ""
    problem_id: str = ""
    problem_numeric: int | None = None
    problem_name: str = ""
    contest_id: str = ""
    contest_name: str = ""

    # ---- 状态 ----
    status: str = "Unknown"
    is_terminal: bool = False
    create_time: str = ""
    judge_revision: int | None = None
    public_only: bool | None = None
    judge_missing_cases: bool | None = None
    valid: bool | None = None
    theory_score: float | None = None
    total_testcase_count: int | None = None

    # ---- 分数 ----
    score: float | None = None          # 排行榜分（提交详情不一定有）
    score_source: str = ""              # "detail" | "ranking"

    # ---- 测点 ----
    cases: list[CaseResult] = field(default_factory=list)

    # ---- 客户端计时（非平台）----
    submit_at: float | None = None      # unix
    poll_started_at: float | None = None
    result_at: float | None = None
    poll_rounds: int = 0
    http_attempts: int = 0
    wall_seconds: float | None = None
    judge_seconds: float | None = None  # create_time -> result_at

    # ---- 本地提示 ----
    guard_warning: str = ""       # 榜分覆盖风险
    warnings: list[str] = field(default_factory=list)

    # ---- 本地上下文 ----
    lane: str = ""
    account_uid: str = ""
    payload_sha256: str = ""
    n_files: int = 0
    n_bytes: int = 0
    quota_used_before: int | None = None
    quota_limit: int | None = None
    cooldown_waited: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    # ---- 派生汇总 ----
    def compute(self) -> None:
        for c in self.cases:
            c.compute()
        self.is_terminal = self.status in TERMINAL

    @property
    def visible(self) -> list[CaseResult]:
        return [c for c in self.cases if c.is_visible]

    @property
    def hidden(self) -> list[CaseResult]:
        return [c for c in self.cases if c.is_hidden]

    @property
    def passed(self) -> list[CaseResult]:
        return [c for c in self.cases if c.testcase_status == "Pass"]

    @property
    def failed(self) -> list[CaseResult]:
        return [c for c in self.cases
                if c.is_visible and c.testcase_status not in ("Pass", HIDDEN)]

    # ---- 聚合指标 ----

    def status_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.cases:
            out[c.testcase_status or "?"] = out.get(c.testcase_status or "?", 0) + 1
        return out

    def visible_term_sum(self) -> float | None:
        """可见点的 sum(term)."""
        vs = [c for c in self.visible if c.term is not None]
        if not vs:
            return None
        return sum(c.term for c in vs)  # type: ignore[arg-type]

    def visible_times(self) -> list[float]:
        return [c.time for c in self.visible if c.time]  # type: ignore[misc]

    def visible_bests(self) -> list[float]:
        return [c.best_time for c in self.visible if c.best_time]  # type: ignore[misc]

    def mean_ratio_visible(self) -> float | None:
        rs = [c.ratio for c in self.visible if c.ratio is not None]
        return sum(rs) / len(rs) if rs else None  # type: ignore[arg-type]

    def derived_hidden_term_sum(self) -> float | None:
        """用排行榜总分反推隐藏 45 点的 sum(term)。

        score = 2 * (Σvisible term + Σhidden term)
        =>  Σhidden term = score/2 - Σvisible term

        这是一个**聚合优化信号**：平台不下发隐藏点 time，
        但总分里含它们，减去已知的可见部分即可得到隐藏部分之和。
        """
        if self.score is None:
            return None
        if not self.cases:
            return None
        # 总分是按 total_testcase_count 算的；若 cases 数量少于总数，不反推
        tot = self.total_testcase_count or len(self.cases)
        if len(self.cases) < tot:
            return None
        vs = self.visible_term_sum()
        if vs is None:
            return None
        return self.score / PER_CASE_MAX - vs

    def derived_hidden_mean_term(self) -> float | None:
        hs = self.derived_hidden_term_sum()
        if hs is None:
            return None
        n = len(self.hidden)
        if n == 0:
            return None
        return hs / n

    def derived_hidden_implied_ratio(self) -> float | None:
        """隐藏点平均 term 反解出的平均 time/tbest 比。

        term = (best/time)^1.8  =>  best/time = term^(1/1.8)
        ratio = time/best = term^(-1/1.8)
        """
        mt = self.derived_hidden_mean_term()
        if mt is None or mt <= 0:
            return None
        return mt ** (-1.0 / SCORE_EXP)

    def msg_summary(self, limit: int = 1200) -> str:
        """把失败测点的 msg 汇总（编译错误/运行时错误都在这）.

        平台对可见点的 msg 不遮蔽；隐藏点 msg 恒空。
        Compile Error 时通常只有 cases[0] 带 msg，必须带出来。
        """
        parts: list[str] = []
        for c in self.cases:
            if c.is_hidden or not c.msg:
                continue
            if c.testcase_status == "Pass":
                continue
            head = f"[case {c.index} {c.testcase_status}] "
            parts.append(head + c.msg.strip())
        if not parts:
            return ""
        txt = "\n".join(parts)
        return txt[:limit] + ("…(truncated)" if len(txt) > limit else "")

    # ---- 瓶颈 ----

    def bottlenecks(self, top: int = 10) -> list[dict[str, Any]]:
        """按 headroom 降序 —— 最该优化的点."""
        rows = [c for c in self.visible if c.headroom is not None]
        rows.sort(key=lambda c: c.headroom or 0.0, reverse=True)
        return [c.to_dict(include_msg=False) for c in rows[:top]]

    def to_dict(self, *, include_cases: bool = True, include_msg: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ok": True,
            "sid": self.sid,
            "id": self.numeric_id,
            "status": self.status,
            "terminal": self.is_terminal,
            "lane": self.lane,
            "problem": {
                "id": self.problem_id,
                "num": self.problem_numeric,
                "name": self.problem_name,
            },
            "contest": {"id": self.contest_id, "name": self.contest_name},
            "create_time": self.create_time,
            "counts": self.status_counts(),
            "total_testcase_count": self.total_testcase_count,
            "score": self.score,
            "score_source": self.score_source or None,
            "score_max": TOTAL_MAX,
            "score_gap_to_max": (TOTAL_MAX - self.score) if self.score is not None else None,
            "judge_revision": self.judge_revision,
            "valid": self.valid,
            "public_only": self.public_only,
            "judge_missing_cases": self.judge_missing_cases,
            "theory_score": self.theory_score,
            "aggregate": {
                "n_total": len(self.cases),
                "n_pass": len(self.passed),
                "n_fail": len(self.failed),
                "n_hidden": len(self.hidden),
                "visible_term_sum": _r(self.visible_term_sum(), 4),
                "visible_mean_ratio": _r(self.mean_ratio_visible(), 4),
                "hidden_term_sum_derived": _r(self.derived_hidden_term_sum(), 4),
                "hidden_mean_term_derived": _r(self.derived_hidden_mean_term(), 4),
                "hidden_implied_ratio_derived": _r(self.derived_hidden_implied_ratio(), 4),
            },
            "client": {
                "submit_at": self.submit_at,
                "result_at": self.result_at,
                "wall_seconds": _r(self.wall_seconds, 2),
                "judge_seconds": _r(self.judge_seconds, 2),
                "poll_rounds": self.poll_rounds,
                "http_attempts": self.http_attempts,
                "cooldown_waited": _r(self.cooldown_waited, 1),
                "quota_used_before": self.quota_used_before,
                "quota_limit": self.quota_limit,
                "payload_sha256": self.payload_sha256,
                "n_files": self.n_files,
                "n_bytes": self.n_bytes,
            },
            "bottlenecks": self.bottlenecks(10),
        }
        if self.guard_warning:
            d["guard_warning"] = self.guard_warning
        if self.warnings:
            d["warnings"] = self.warnings
        if self.msg_summary():
            d["msg_summary"] = self.msg_summary()
        if include_cases:
            d["cases"] = [c.to_dict(include_msg=include_msg) for c in self.cases]
        return d


# ---------------------------------------------------------------- 配额


@dataclass
class QuotaState:
    ledger: str = ""            # open / contest
    unit: str = ""              # user / team
    used: int = 0
    limit: int = 0
    reset_at: str = ""

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def can_submit(self) -> bool:
        # ledger=null 表示不可提交，不是"无限"
        if self.ledger in ("", "null", None):
            return False
        return self.remaining > 0

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        import time as _t

        secs: float | None = None
        if self.reset_at:
            try:
                from datetime import datetime, timezone

                s = self.reset_at.replace("Z", "+00:00")
                dt = datetime.fromisoformat(s)
                secs = max(0.0, dt.timestamp() - (_t.time() if now is None else now))
            except Exception:  # noqa: BLE001
                secs = None
        return {
            "ledger": self.ledger,
            "unit": self.unit,
            "used": self.used,
            "limit": self.limit,
            "remaining": self.remaining,
            "can_submit": self.can_submit,
            "reset_at": self.reset_at,
            "seconds_to_reset": round(secs, 1) if secs is not None else None,
        }


# ---------------------------------------------------------------- 工具


def _sensitivity(t: float | None, b: float | None) -> float | None:
    """d(score_i)/dt，单位 分/µs。t<=b 时为 0（min 已钳位）."""
    if t is None or b is None or t <= b or b <= 0:
        return 0.0 if (t and b and t <= b) else None
    return round(-3.6 * (b ** SCORE_EXP) / (t ** (SCORE_EXP + 1.0)), 4)


def _r(x: float | None, nd: int = 4) -> float | None:
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return round(float(x), nd)
