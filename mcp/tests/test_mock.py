"""Mock 服务端测试 —— 不碰真平台，验证提交/轮询/重试/429/配额全链路.

跑法: PYTHONPATH=. python3 tests/test_mock.py
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cannjudge_mcp.config import Account, Config, Lane
from cannjudge_mcp.client import CJClient
from cannjudge_mcp.errors import (
    CooldownError,
    QuotaError,
    ValidationError,
)
from cannjudge_mcp.models import SubmissionResult

# ---------------------------------------------------------------- 场景

STATE: dict[str, Any] = {
    "mode": "ok",           # ok | cooldown | quota | 500
    "cooldown_left": 0,     # 还剩几次返回 429
    "used": 10,
    "limit": 50,
    "polls": 0,
    "poll_needed": 3,       # 几次轮询后进入终态
    "final_status": "Pass", # 终态状态
    "final_msg": "",        # 失败测点的 msg
    "submits": 0,
    "last_payload": None,
    "path_hits": [],
}

SID = "6b1bff0585ad43bbe08ba4ef"
PID = "6ad9878b3ff2fef7e8fe31c1"
UID = "6a1ee55a05b7e333410f769f"


def _cases(n: int = 50) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        if i < 5:
            st = STATE["final_status"]
            out.append({
                "testcase_id": f"tc{i}",
                "testcase_status": st,
                "time": 3.6 + i * 0.07,
                "best_time": 3.58,
                "precision_ratio": 1,
                "score": 0,
                "type": "default",
                "msg": (STATE["final_msg"] if i == 0 and st != "Pass" else ""),
            })
        else:
            out.append({
                "testcase_id": f"tc{i}",
                "testcase_status": "Hidden",
                "time": None,
                "best_time": None,
                "precision_ratio": None,
                "score": None,
                "type": "hidden",
                "msg": "",
            })
    return out


def _detail() -> dict[str, Any]:
    return {
        "_id": SID, "ID": 1898072, "user_id": UID, "problem_id": PID,
        "status": STATE["final_status"],
        "create_time": "2026-12-11T13:47:49.378Z",
        "judge_revision": 0, "public_only": False, "judge_missing_cases": False,
        "valid": True, "theory_score": 0, "total_testcase_count": 50,
        "result": _cases(),
        "problem": {"_id": PID, "ID": 2323, "title": "ConfusionTransposeD",
                    "name": "confusiontransposed"},
        "contest": {"_id": "6a9e2d04bf41025d60f21804",
                    "title": "第十一届华为ICT大赛"},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # 静音
        pass

    def _send(self, code: int, body: Any, headers: dict[str, str] | None = None):
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        STATE["path_hits"].append(("GET", self.path))
        p = self.path

        if p.startswith("/api/me/overview"):
            return self._send(200, {"profile": {"_id": UID, "ID": 891,
                                               "nickname": "meipork"},
                                    "stats": {"submissionCount": 1}})

        if "/submission-quota" in p:
            if STATE["mode"] == "quota":
                return self._send(200, {"ledger": "open", "unit": "user",
                                        "used": STATE["limit"], "limit": STATE["limit"],
                                        "reset_at": "2026-12-11T16:00:00.000Z"})
            return self._send(200, {"ledger": "open", "unit": "user",
                                    "used": STATE["used"], "limit": STATE["limit"],
                                    "reset_at": "2026-12-11T16:00:00.000Z"})

        if "/ranking" in p:
            return self._send(200, {
                "total": 1, "pages": 1, "current": 1, "size": 20,
                "rows": [{
                    "rank": 12, "user_id": UID,
                    "user": {"_id": UID, "nickname": "meipork", "ID": 891},
                    "team": {"team_name": "深圳职业技术大学代表队"},
                    "submission_id": SID, "status": "Pass",
                    "create_time": "2026-12-11T13:47:49.378Z",
                    "score": 74.32, "result": _cases(),
                }],
            })

        if p.startswith("/api/submissions/"):
            STATE["polls"] += 1
            if STATE["polls"] < STATE["poll_needed"]:
                d = _detail()
                d["status"] = "Running"
                d["result"] = []
                return self._send(200, d)
            return self._send(200, _detail())

        if p.startswith("/api/announcements"):
            return self._send(200, [])

        return self._send(404, {"message": "not found"})

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        STATE["path_hits"].append(("POST", self.path))

        if self.path.startswith("/api/submissions/submit"):
            STATE["submits"] += 1
            STATE["last_payload"] = body
            if STATE["mode"] == "cooldown" and STATE["cooldown_left"] > 0:
                STATE["cooldown_left"] -= 1
                return self._send(429, {"code": 429,
                                        "message": "提交过于频繁，请稍后再试",
                                        "data": {"retry_after_seconds": 1}})
            if STATE["mode"] == "cooldown_long":
                return self._send(429, {"code": 429,
                                        "message": "提交过于频繁，请稍后再试",
                                        "data": {"retry_after_seconds": 180}})
            if STATE["mode"] == "quota":
                return self._send(429, {"code": 429,
                                        "message": "今日提交次数已达上限",
                                        "data": {"reason": "daily_limit",
                                                 "used": 50, "limit": 50}})
            if STATE["mode"] == "500":
                return self._send(500, {"message": "internal error"})
            STATE["polls"] = 0
            return self._send(200, {"code": 0, "data": {"submissionId": SID}})

        if self.path.startswith("/api/users/login"):
            return self._send(200, {"code": 0, "data": {"token": "x.y"}},
                              {"Set-Cookie": f"cannjudge_auth=fake.cookie; Path=/"})

        return self._send(404, {"message": "not found"})


# ---------------------------------------------------------------- 用例

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, note: str = "") -> None:
    RESULTS.append((name, cond, note))
    mark = "\033[32m✓\033[0m" if cond else "\033[31m✗\033[0m"
    print(f"  {mark} {name}" + (f"  [{note}]" if note else ""))


FILES = [
    {"path": "op_host/ct_tiling.cpp",
     "content": "// tiling\nstatic ge::graphStatus T(gert::TilingContext* c){return ge::GRAPH_SUCCESS;}\n"},
    {"path": "op_kernel/ct.cpp", "content": "// kernel\n__aicore__ void k(){}\n"},
    {"path": "op_kernel/ct.h", "content": "#pragma once\n"},
]


_MADE = {"n": 0}


def make_client(port: int, *, shared: bool = False) -> CJClient:
    """shared=True 复用第一个 client 的状态目录（用于持久化断言）."""
    cfg = Config(base_url=f"http://127.0.0.1:{port}")
    if shared:
        state = __import__("pathlib").Path(_MADE["first"])
    else:
        _MADE["n"] += 1
        state = __import__("pathlib").Path(f"/tmp/cj_mock_state_{_MADE['n']}")
        _MADE.setdefault("first", str(state))
    cfg.state_dir = state
    cfg.precheck_quota = True
    cfg.cooldown_seconds = 0.5
    cfg.cooldown_margin = 0.2
    cfg.poll_initial = 0.05
    cfg.poll_max = 0.1
    cfg.poll_deadline = 10
    cfg.max_retries = 2
    cfg.idempotency_window = 0.0
    lane = Lane(
        name="agy",
        account=Account(cookie="fake.cookie", uid=UID, nickname="meipork"),
        problem_id=PID,
    )
    cfg.lanes = {"agy": lane}
    cfg.default_lane = "agy"
    import shutil

    if not shared:
        shutil.rmtree(cfg.state_dir, ignore_errors=True)
    return CJClient(cfg)


def run() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"mock server on :{port}\n")

    try:
        # ---- 1. 正常提交全链路 ----
        print("[1] 正常提交 → 轮询 → 结果")
        STATE.update(mode="ok", polls=0, submits=0, poll_needed=3)
        c = make_client(port)
        r = c.submit(FILES, problem_id=PID, wait_cooldown=False)
        check("status=Pass", r.status == "Pass", r.status)
        check("cases=50", len(r.cases) == 50, str(len(r.cases)))
        check("可见点=5", len(r.visible) == 5)
        check("隐藏点=45", len(r.hidden) == 45)
        check("轮询生效", r.poll_rounds >= 2, f"rounds={r.poll_rounds}")
        check("payload.userId 正确", STATE["last_payload"]["userId"] == UID)
        check("payload.files=3", len(STATE["last_payload"]["files"]) == 3)
        check("榜单分回填", r.score == 74.32, str(r.score))
        check("score_source=ranking", r.score_source == "ranking")

        # 派生指标
        c0 = r.cases[0]
        check("case0 有 best_time", c0.best_time == 3.58)
        check("case0 ratio 已算", c0.ratio is not None and c0.ratio > 1.0,
              f"ratio={c0.ratio:.4f}")
        check("case0 term 已算", c0.term is not None and 0 < c0.term <= 1)
        check("case0 headroom 已算", c0.headroom is not None)

        # 隐藏聚合反推
        vt = r.visible_term_sum()
        check("visible_term_sum 有值", vt is not None, f"{vt}")
        hs = r.derived_hidden_term_sum()
        check("hidden_term_sum 反推", hs is not None,
              f"{hs:.4f}" if hs else "None")
        # score/2 - Σvisible = 37.16 - Σvis
        expect = 74.32 / 2 - vt
        check("反推值自洽", hs is not None and abs(hs - expect) < 1e-6)

        # ---- 2. 幂等 ----
        print("\n[2] 幂等：相同 payload 短窗口内重复")
        c.cfg.idempotency_window = 300
        from cannjudge_mcp.errors import BusyError

        try:
            c.submit(FILES, problem_id=PID, wait_cooldown=False)
            check("应拒绝重复", False)
        except BusyError as e:
            check("拒绝重复提交", True, str(e)[:40])
        # force 绕过
        STATE.update(polls=0)
        r2 = c.submit(FILES, problem_id=PID, wait_cooldown=True, force=True)
        check("force 可绕过", r2.status == "Pass")

        # ---- 3. 白名单 ----
        print("\n[3] 白名单本地拦截（不发请求）")
        before = STATE["submits"]
        bad = [{"path": "op_kernel/x.cpp", "content": "int main(){return 0;}"}]
        try:
            c.submit(bad, problem_id=PID, wait_cooldown=False)
            check("应拒绝", False)
        except ValidationError:
            check("拦住 main()", True)
        check("未发提交请求", STATE["submits"] == before)

        # ---- 4. 配额耗尽 ----
        print("\n[4] 配额耗尽")
        STATE.update(mode="quota", submits=0)
        before4 = STATE["submits"]
        c2 = make_client(port)
        try:
            c2.submit(FILES, problem_id=PID, wait_cooldown=False)
            check("应拒绝", False)
        except QuotaError as e:
            check("QuotaError", True, f"used={e.used}/{e.limit}")
        check("未发提交请求", STATE["submits"] == before4)

        # ---- 5. 冷却 429 ----
        print("\n[5] 平台冷却 429（应自动等待重试）")
        STATE.update(mode="cooldown", cooldown_left=1, polls=0, submits=0)
        c3 = make_client(port)
        t0 = time.time()
        r3 = c3.submit(FILES, problem_id=PID, wait_cooldown=False)
        dt = time.time() - t0
        check("429 后成功", r3.status == "Pass")
        check("确实等待了", dt >= 1.0, f"{dt:.1f}s")
        check("至少打了 2 次提交", STATE["submits"] >= 2, f"{STATE['submits']}")

        # ---- 6. 5xx 重试 ----
        print("\n[6] 5xx 重试")
        STATE.update(mode="500", submits=0)
        c4 = make_client(port)
        from cannjudge_mcp.errors import ServerError

        try:
            c4.submit(FILES, problem_id=PID, wait_cooldown=False)
            check("应失败", False)
        except ServerError:
            check("ServerError 上报", True, f"重试 {STATE['submits']} 次")
        check("有重试", STATE["submits"] >= 2, str(STATE["submits"]))

        # ---- 7. 分析 ----
        print("\n[7] 分析 / 对比 / 稳定性 / 导出")
        from cannjudge_mcp.analysis import analyze, compare, stability, to_csv

        a = analyze(r)
        check("analyze.ok", a["ok"])
        check("有瓶颈列表", len(a["bottlenecks_by_headroom"]) > 0)
        check("有规划", len(a["plans"]) > 0, f"{list(a['plans'])}")
        check("聚合字段齐全", all(k in a["aggregate"] for k in (
            "visible_term_sum", "hidden_term_sum_derived", "total_headroom")))

        cmpr = compare(r, r2)
        check("compare.ok", cmpr["ok"])
        check("delta=0（同数据）", abs(cmpr["summary"]["delta_total_term_visible"] or 0) < 1e-9)

        st = stability([r, r2])
        check("stability.ok", st["ok"])
        check("cv 有值", st["mean_cv_pct"] is not None)

        csv = to_csv(r)
        check("csv 行数 51", len(csv.strip().splitlines()) == 51,
              str(len(csv.strip().splitlines())))
        check("csv 含 headroom 列", "headroom" in csv.splitlines()[0])

        # ---- 8. 持久化 ----
        print("\n[8] 持久化（复用 [1] 的库）")
        c8 = make_client(port, shared=True)
        rec = c8.store.get_submission(SID)
        check("入库", rec is not None)
        check("记录状态", rec and rec["status"] == "Pass")
        hist = c8.store.recent("agy", None, 10)
        check("历史可查", len(hist) >= 1, f"{len(hist)} 条")
        cool = c8.cooldown_remaining("agy")
        check("冷却已记账", cool >= 0)

        # ---- 9. 长冷却不静默等待 ----
        print("\n[9] 平台 180s 冷却：应立即抛出而非静默阻塞")
        STATE.update(mode="cooldown_long", submits=0)
        c9 = make_client(port)
        t0 = time.time()
        try:
            c9.submit(FILES, problem_id=PID, wait_cooldown=False)
            check("应抛 CooldownError", False)
        except CooldownError as e:
            dt = time.time() - t0
            check("抛出 CooldownError", True, f"retry_after={e.retry_after}")
            check("未阻塞（<20s）", dt < 20, f"{dt:.1f}s")
            check("retry_after≈180", abs(e.retry_after - 180) < 1, str(e.retry_after))
        check("只打 1 次", STATE["submits"] == 1, str(STATE["submits"]))

        # ---- 10. 编译错误消息回传 ----
        print("\n[10] 失败测点 msg 回传")
        STATE.update(mode="ok", polls=0, submits=0, poll_needed=1,
                     final_status="Compile Error",
                     final_msg="error: 'x' was not declared in this scope\n  line 42")
        c10 = make_client(port)
        r10 = c10.submit(FILES, problem_id=PID, wait_cooldown=False)
        check("状态=Compile Error", r10.status == "Compile Error", r10.status)
        ms = r10.msg_summary()
        check("msg_summary 有内容", bool(ms), ms.splitlines()[0][:40] if ms else "")
        check("含原始报错", "was not declared" in (ms or ""))
        d10 = r10.to_dict(include_cases=True, include_msg=False)
        check("to_dict 带 msg_summary", "msg_summary" in d10)
        STATE.update(final_status="Pass", final_msg="")

    finally:
        srv.shutdown()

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
