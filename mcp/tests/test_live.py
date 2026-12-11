"""真实提交验证 —— 配额重置后跑这个.

它是**唯一**能验证提交侧真实行为的测试。跑之前先确认：
  1. 配额可用（cj_quota 的 can_submit == true）
  2. 冷却已过
  3. 你现在提交不会覆盖一个好分数（cj_my_rank）

用法:
  PYTHONPATH=. python3 tests/test_live.py                  # 用 lane 默认题目
  PYTHONPATH=. python3 tests/test_live.py --lane agy --yes # 跳过确认

它会：提交一个**必然失败**的最小 payload（不消耗正确性），拿回结果，
校验解析链路。失败型提交也能验证：白名单、userId、轮询、状态解析、msg 回传。
"""

from __future__ import annotations

import argparse
import json
import sys

from cannjudge_mcp.analysis import analyze
from cannjudge_mcp.client import CJClient
from cannjudge_mcp.config import load_config
from cannjudge_mcp.errors import CJError

# 故意写坏的 kernel：语法/语义错误，编译会失败，但文件格式合法。
# 这样不占用"一次正确提交"的机会，同时能验证整条链路。
BAD_FILES = [
    {
        "path": "op_host/ct_tiling.cpp",
        "content": (
            "#include <string>\n"
            "namespace optiling {\n"
            "static ge::graphStatus TilingForMCP(gert::TilingContext* context) {\n"
            "    return ge::GRAPH_SUCCESS;\n"
            "}\n"
            "}  // namespace optiling\n"
        ),
    },
    {
        "path": "op_kernel/ct.cpp",
        "content": (
            "#include \"kernel_operator.h\"\n"
            "// 故意引用不存在的符号，确保编译失败\n"
            "extern void cannjudge_mcp_intentional_missing_symbol_zzz();\n"
            "__aicore__ void k() { cannjudge_mcp_intentional_missing_symbol_zzz(); }\n"
        ),
    },
]

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, note: str = "") -> None:
    RESULTS.append((name, cond, note))
    mark = "\033[32m✓\033[0m" if cond else "\033[31m✗\033[0m"
    print(f"  {mark} {name}" + (f"  [{note}]" if note else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", default="")
    ap.add_argument("--problem", default="")
    ap.add_argument("--yes", action="store_true", help="跳过交互确认")
    ap.add_argument("--keep-score", action="store_true",
                    help="当前榜分 > 0 时中止（保护已有成绩）")
    a = ap.parse_args()

    cfg = load_config()
    c = CJClient(cfg)
    lane = a.lane or cfg.default_lane
    pid = a.problem or cfg.lane(lane).problem_id

    print(f"lane={lane}  problem={pid}\n")

    # ---- 前置 ----
    print("[0] 前置检查")
    try:
        who = c.whoami(lane)
        check("cookie 有效", True, f"{who.get('nickname')} (ID {who.get('ID')})")
    except CJError as e:
        check("cookie 有效", False, e.message)
        return 1

    q = c.quota(pid, lane)
    check("配额可提交", q.can_submit, f"{q.used}/{q.limit} reset={q.reset_at}")
    if not q.can_submit:
        print(f"\n  配额不可用，等待 {q.to_dict().get('seconds_to_reset')}s 后重试")
        return 2

    rank = c.my_ranking(pid, lane)
    if rank.get("ok"):
        print(f"  当前榜分 {rank.get('score')}  status={rank.get('status')}  rank={rank.get('rank')}")
        if a.keep_score and (rank.get("score") or 0) > 0:
            print("\n  --keep-score 且当前有分，中止（这会覆盖掉它）")
            return 3

    cool = c.cooldown_remaining(lane)
    check("冷却已过", cool <= 0, f"剩余 {cool:.0f}s")

    if not a.yes:
        print("\n将提交一个**故意编译失败**的 payload 用于验证链路。")
        print("这会消耗 1 次配额，并覆盖当前榜分（若为 0 则无影响）。")
        if input("继续? [y/N] ").strip().lower() != "y":
            print("已取消")
            return 0

    # ---- 提交 ----
    print("\n[1] 提交（预期 Compile Error）")
    try:
        res = c.submit(BAD_FILES, problem_id=pid, lane_name=lane,
                       wait=True, wait_cooldown=True, guard_score=True,
                       deadline=300)
    except CJError as e:
        d = e.to_dict()["error"]
        check("提交未抛网络错误", False, f"{d['code']}: {d['message'][:80]}")
        if d["code"] in ("QUOTA", "COOLDOWN"):
            print("  → 可重试类错误，等一会儿再来")
        return 1

    check("拿到 sid", bool(res.sid), res.sid)
    check("拿到终态", res.is_terminal, res.status)
    check("平台确实判题了", res.status != "TIMEOUT", res.status)

    # 关键：证明 payload 被接受（不是 400/403/429）
    check("未被白名单拒", res.status != "VALIDATION")
    check("未被资格拒", res.status != "ELIGIBILITY")

    # ---- 解析 ----
    print("\n[2] 解析")
    check("有 cases", len(res.cases) > 0, f"{len(res.cases)} 点")
    if res.cases:
        check("有 testcase_id", bool(res.cases[0].testcase_id))
        check("有 testcase_status", bool(res.cases[0].testcase_status))

    print("\n[3] 状态与消息")
    print(f"  status = {res.status}")
    print(f"  counts = {res.status_counts()}")
    ms = res.msg_summary()
    if ms:
        print(f"  msg    = {ms.splitlines()[0][:100]}")
        check("msg 回传成功", True)
    else:
        check("msg 回传", res.status == "Pass", "（Pass 时无 msg 是正常的）")

    print("\n[4] 分析")
    an = analyze(res)
    check("analyze 不崩", an["ok"])
    print(f"  可见点 term 和 = {an['aggregate']['visible_term_sum']}")
    print(f"  隐藏反推       = {an['aggregate']['hidden_term_sum_derived']}")

    print("\n[5] 落库")
    rec = c.store.get_submission(res.sid)
    check("已入库", rec is not None)
    hist = c.store.recent(lane, pid, 3)
    check("历史可查", len(hist) >= 1, f"{len(hist)} 条")

    ok = sum(1 for _, x, _ in RESULTS if x)
    print(f"\n{'='*60}\n通过 {ok}/{len(RESULTS)}")
    print(f"\n完整结果: {json.dumps(res.to_dict(include_cases=False), ensure_ascii=False, indent=1)}")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
