"""真实数据回归测试 —— 用平台上抓下来的真实响应验证解析与分析.

数据源: /home/meipo/cann/runs/**/*.res.json 与 ranking 快照
跑法:   PYTHONPATH=. python3 tests/test_real_data.py
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from cannjudge_mcp.analysis import analyze, compare, to_csv
from cannjudge_mcp.client import CJClient, validate_files
from cannjudge_mcp.config import Config, Lane, Account
from cannjudge_mcp.models import SubmissionResult

RUNS = "/home/meipo/cann/runs"
PID_ICT = "6ad9878b3ff2fef7e8fe31c1"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, note: str = "") -> None:
    RESULTS.append((name, cond, note))
    mark = "\033[32m✓\033[0m" if cond else "\033[31m✗\033[0m"
    print(f"  {mark} {name}" + (f"  [{note}]" if note else ""))


# ---------------------------------------------------------------- 加载


def load_real(path: str) -> SubmissionResult | None:
    """把真实响应塞进 SubmissionResult（复用 client._fill 的解析逻辑）."""
    with open(path, encoding="utf-8") as f:
        body = json.load(f)
    if isinstance(body.get("data"), dict) and "status" in body["data"]:
        body = body["data"]
    if not isinstance(body.get("result"), list) or not body["result"]:
        return None

    cfg = Config()
    c = CJClient.__new__(CJClient)   # 不连网，只用 _fill
    res = SubmissionResult(sid=str(body.get("_id") or path))
    c._fill(res, body)               # noqa: SLF001
    return res


def find_ict_pass(limit: int = 3) -> list[tuple[str, SubmissionResult]]:
    out = []
    for f in sorted(glob.glob(f"{RUNS}/**/*.res.json", recursive=True)):
        try:
            r = load_real(f)
        except Exception:  # noqa: BLE001
            continue
        if r is None:
            continue
        if r.problem_numeric != 2323:
            continue
        vis = [c for c in r.visible if c.time and c.best_time]
        if len(vis) < 5:
            continue
        out.append((f, r))
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- 用例


def run() -> int:
    print("[1] 真实 ICT 2323 响应解析")
    found = find_ict_pass()
    check("找到真实样本", len(found) > 0, f"{len(found)} 个")
    if not found:
        return 1

    path, r = found[0]
    print(f"     源: {os.path.basename(path)}")
    check("problem=2323", r.problem_numeric == 2323, str(r.problem_numeric))
    check("total=50", r.total_testcase_count == 50, str(r.total_testcase_count))
    check("cases=50", len(r.cases) == 50, str(len(r.cases)))
    check("可见=5", len(r.visible) == 5)
    check("隐藏=45", len(r.hidden) == 45)
    check("状态=Pass", r.status == "Pass", r.status)
    check("is_terminal", r.is_terminal)

    # best_time 实测值校验（此前人工核对过）
    bests = r.visible_bests()
    expect = [3.5833, 3.3767, 3.3967, 3.4667, 3.3933]
    ok = len(bests) == 5 and all(abs(a - b) < 5e-4 for a, b in zip(bests, expect))
    check("best_time 与实测一致", ok, str([round(x, 4) for x in bests]))

    # 隐藏点字段必须全空
    h = r.hidden[0]
    check("隐藏 time=None", h.time is None)
    check("隐藏 best=None", h.best_time is None)
    check("隐藏 is_hidden", h.is_hidden)
    check("隐藏 term=None", h.term is None)

    # 派生
    c0 = r.cases[0]
    check("case0 ratio 合理", c0.ratio is not None and 1.0 < c0.ratio < 2.0,
          f"{c0.ratio:.4f}")
    check("case0 term ∈ (0,1]", c0.term is not None and 0 < c0.term <= 1,
          f"{c0.term:.4f}")
    check("背身公式自洽",
          abs(c0.term - min(1, c0.best_time / c0.time) ** 1.8) < 1e-9)

    print("\n[2] 分析层")
    a = analyze(r)
    check("analyze.ok", a["ok"])
    check("n_visible=5", a["n_visible"] == 5)
    check("n_hidden=45", a["n_hidden"] == 45)
    check("有瓶颈", len(a["bottlenecks_by_headroom"]) >= 5)
    check("瓶颈按 headroom 降序",
          all(a["bottlenecks_by_headroom"][i]["headroom"]
              >= a["bottlenecks_by_headroom"][i + 1]["headroom"]
              for i in range(len(a["bottlenecks_by_headroom"]) - 1)))
    check("敏感度为负", all(x["sensitivity_pt_per_us"] <= 0
                          for x in a["visible_cases"] if x["time"] > x["best_time"]))

    # 分数为 None 时不应崩
    check("score=None 时不崩", a["score"] is None or isinstance(a["score"], (int, float)))
    if r.score is None:
        check("plans 为空（无分）", len(a["plans"]) == 0)
        check("hidden 反推为 None", a["aggregate"]["hidden_term_sum_derived"] is None)

    print("\n[3] 注入榜单分后反推隐藏聚合")
    # 用真实榜首数据：score=85.77，可见 time 已知，best_time 用同一组
    RANK_TOP = [3.8901666666666666, 3.5766666666666667, 3.6166666666666667,
                3.4133333333333336, 3.4701666666666666]
    r2 = load_real(found[0][0])
    assert r2 is not None
    for i, c in enumerate(r2.cases[:5]):
        c.time = RANK_TOP[i]
        c.compute()
    r2.score = 85.77
    r2.score_source = "ranking_test"
    r2.total_testcase_count = 50

    vs = r2.visible_term_sum()
    hs = r2.derived_hidden_term_sum()
    hm = r2.derived_hidden_mean_term()
    ir = r2.derived_hidden_implied_ratio()
    check("visible_term_sum 有值", vs is not None, f"{vs:.4f}" if vs else "")
    check("hidden_term_sum 有值", hs is not None, f"{hs:.4f}" if hs else "")
    check("hidden 均值 ∈ (0,1)", hm is not None and 0 < hm < 1,
          f"{hm:.4f}" if hm else "")
    check("implied ratio > 1", ir is not None and ir > 1.0,
          f"{ir:.4f}" if ir else "")
    if vs is not None and hs is not None:
        check("总分自洽", abs((vs + hs) * 2 - 85.77) < 1e-9,
              f"{(vs+hs)*2:.2f}")
        # 正确性：40 < Σhidden < 45 是合理区间（85.77 分的选手）
        check("Σhidden 量级合理", 30 < hs < 45, f"{hs:.2f}")

    print("\n[4] 对比")
    if len(found) >= 2:
        _, r3 = found[1]
        cm = compare(r3, r)
        check("compare.ok", cm["ok"])
        check("有逐点行", len(cm["rows"]) == 50)
        check("有 delta", any(x["delta_us"] is not None for x in cm["rows"]))
    else:
        cm = compare(r, r)
        check("compare 同源", cm["summary"]["faster"] == 0
              and cm["summary"]["slower"] == 0)

    print("\n[5] CSV 导出")
    csv = to_csv(r)
    lines = csv.strip().splitlines()
    check("51 行", len(lines) == 51, str(len(lines)))
    check("表头含 term", "term" in lines[0])
    check("隐藏行无 time", all(
        ln.split(",")[3] == "" for ln in lines[1:] if ln.split(",")[2] == "1"))

    print("\n[6] 白名单校验（真实模板）")
    cfg = Config()
    real = [
        {"path": "op_host/confusion_transpose_d_tiling.cpp", "content": "x" * 100},
        {"path": "op_kernel/confusion_transpose_d.cpp", "content": "y" * 100},
        {"path": "op_kernel/confusion_transpose_d.h", "content": "z" * 100},
    ]
    m = validate_files(real, cfg)
    check("真实模板通过", m["n_files"] == 3)
    check("无警告", len(m["warnings"]) == 0, str(m["warnings"]))

    # 超 20 文件
    many = [{"path": f"op_kernel/f{i}.cpp", "content": ""} for i in range(21)]
    try:
        validate_files(many, cfg)
        check("超 20 文件应拒绝", False)
    except Exception:  # noqa: BLE001
        check("超 20 文件拒绝", True)

    # 超 512KB
    big = [{"path": "op_kernel/big.cpp", "content": "x" * (512 * 1024 + 1)}]
    try:
        validate_files(big, cfg)
        check("超 512KB 应拒绝", False)
    except Exception:  # noqa: BLE001
        check("超 512KB 拒绝", True)

    ok = sum(1 for _, c, _ in RESULTS if c)
    print(f"\n{'='*60}\n通过 {ok}/{len(RESULTS)}")
    if ok != len(RESULTS):
        print("失败项:")
        for n, c, note in RESULTS:
            if not c:
                print(f"  - {n} [{note}]")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(run())
