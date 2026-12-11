"""MCP 服务 —— 对 agy / pi 暴露提交与接返能力.

传输方式：
  * stdio           —— 标准 MCP，给 Claude Code / Cursor / 任何 MCP 客户端
  * streamable-http —— 给不能起子进程的 agent
  * sse             —— 兼容老客户端

所有工具都接受可选 `lane` 参数，不传则用 default_lane。
agy 与 pi 各自配置一个 lane，互不干扰冷却与配额账面。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import __version__
from .analysis import analyze, compare, stability, to_csv
from .client import CJClient, validate_files
from .config import Config, load_config, template_config
from .errors import CJError
from .lanes import LaneManager
from .models import SubmissionResult

INSTRUCTIONS = """\
CANNJudge 提交与结果接收服务。

典型流程：
  1. cj_health           —— 确认 cookie/配额/冷却/时间同步都正常
  2. cj_submit           —— 提交代码，返回 50 个测点的完整参数与派生指标
  3. cj_analyze          —— 对结果做瓶颈排序，给出到目标分的路径
  4. 修改代码 → cj_submit → cj_compare 看逐点 delta
  5. cj_stability        —— 同 payload 多次提交，确认改进幅度超过噪声

关键约束（平台实测）：
  * 冷却 180s，全局共享（跨题目、跨提交）
  * 配额 50/天/账号，UTC 16:00 重置
  * ranking_submission_mode = latest —— 新提交覆盖榜单记录，
    失败的提交会把好分数清零（cj_submit 会自动提示）

性能指标的读法：
  time       平台下发的 device 耗时（µs）
  best_time  平台侧 tbest，全场最优
  ratio      time/best_time，>1 就是落后
  term       min(1, best/time)^1.8，该点得分系数
  headroom   2 - 2*term，该点还能拿的分
  time <= best 时 term 被钳位到 1，**再快也不加分**
"""


class Server:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lm = LaneManager(cfg)
        self.mcp = MCPServer(
            name="cannjudge",
            title="CANNJudge 提交/接返",
            description="CANNJudge 平台提交、轮询、结果解析与优化分析",
            instructions=INSTRUCTIONS,
            version=__version__,
        )
        self._register()

    @property
    def client(self) -> CJClient:
        return self.lm.client

    # ------------------------------------------------------------ 注册

    def _register(self) -> None:
        mcp = self.mcp

        # ---------------- 诊断 ----------------

        @mcp.tool(description="健康自检：连通性、cookie 有效性、配额、冷却、服务器时间偏移。上线前先跑这个。")
        def cj_health(lane: str = "") -> dict[str, Any]:
            out: dict[str, Any] = {"ok": True, "version": __version__, "lanes": {}}
            t0 = time.time()
            for name in self.lm.names():
                info: dict[str, Any] = {"ok": False}
                ln = self.cfg.lane(name)
                if not ln.account.cookie:
                    info["error"] = {
                        "code": "NO_COOKIE",
                        "message": "lane 未配置 cookie（可配 email+password 让 cj_login 续期）",
                        "can_auto_login": bool(ln.account.email and ln.account.password),
                    }
                    out["lanes"][name] = info
                    continue
                try:
                    ck = self.client.cookie(ln)
                    who = self.client.whoami(name)
                    rtt = (time.time() - t0) * 1000
                    info.update({
                        "ok": True,
                        "uid": who.get("uid"),
                        "nickname": who.get("nickname"),
                        "ID": who.get("ID"),
                        "cookie": who.get("cookie"),
                        "rtt_ms": round(rtt, 0),
                        "cooldown_remaining_s": round(
                            self.client.cooldown_remaining(name), 1
                        ),
                    })
                    pid = self.cfg.lane(name).problem_id
                    if pid:
                        q = self.client.quota(pid, name)
                        info["quota"] = q.to_dict()
                except CJError as e:
                    info["error"] = e.to_dict()["error"]
                out["lanes"][name] = info
            out["server"] = self._server_probe()
            return out

        # ---------------- 账号 / lane ----------------

        @mcp.tool(description="查看当前账号身份与 cookie 剩余有效期。")
        def cj_whoami(lane: str = "") -> dict[str, Any]:
            return self.client.whoami(lane or None)

        @mcp.tool(description="列出所有 lane（agy/pi）的状态：inflight、冷却、cookie、上次错误。")
        def cj_lanes() -> dict[str, Any]:
            return self.lm.status()

        @mcp.tool(description=(
            "尝试用邮箱+密码登录。**注意**：平台实测 /api/users/login 返回 200 但不签发 "
            "cannjudge_auth cookie，所以本工具多数情况下会报错并提示改用 cj_set_cookie。"
        ))
        def cj_login(lane: str = "") -> dict[str, Any]:
            ln = self.cfg.lane(lane or None)
            try:
                ck = self.client.auth.login(ln.account.email, ln.account.password)
                self.client._cookie_cache[ln.name] = ck  # noqa: SLF001
                ln.account.cookie = ck
                who = self.client.whoami(ln.name)
                self.client.store.event(ln.name, "login_manual", {"uid": who.get("uid")})
                return {"ok": True, "lane": ln.name, **who}
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description=(
            "运行时注入 cookie（cookie 过期时用这个，不用改配置文件）。"
            "会自动解析 uid/exp，并在注入后验证；验证失败自动回滚。"
        ))
        def cj_set_cookie(cookie: str, lane: str = "", verify: bool = True) -> dict[str, Any]:
            try:
                return self.client.set_cookie(lane or None, cookie, verify=verify)
            except CJError as e:
                return e.to_dict()

        # ---------------- 配额 / 冷却 ----------------

        @mcp.tool(description="查配额：ledger/used/limit/remaining/reset_at/seconds_to_reset。")
        def cj_quota(problem_id: str = "", lane: str = "") -> dict[str, Any]:
            try:
                q = self.client.quota(problem_id, lane or None)
                return {"ok": True, "lane": lane or self.cfg.default_lane, **q.to_dict()}
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="查本地记录的冷却剩余秒数（不发请求）。")
        def cj_cooldown(lane: str = "") -> dict[str, Any]:
            ln = lane or self.cfg.default_lane
            rem = self.client.cooldown_remaining(ln)
            return {
                "ok": True,
                "lane": ln,
                "remaining_s": round(rem, 1),
                "can_submit_now": rem <= 0,
                "cooldown_seconds": self.cfg.cooldown_seconds,
                "margin": self.cfg.cooldown_margin,
            }

        # ---------------- 提交 ----------------

        @mcp.tool(description=(
            "提交算子代码并等待完整结果。files 是 [{path, content}]，"
            "path 必须落在 op_host/ op_kernel/ op_api/ 下且为 .h/.cpp。"
            "返回 50 个测点的 time/best_time/ratio/term/headroom 等全部参数。"
        ))
        def cj_submit(
            files: list[dict[str, Any]],
            problem_id: str = "",
            lane: str = "",
            force: bool = False,
            wait_cooldown: bool = True,
            guard_score: bool = True,
            deadline: float = 0.0,
        ) -> dict[str, Any]:
            st = None
            try:
                st = self.lm.acquire(lane or None)
                res = self.client.submit(
                    files,
                    problem_id=problem_id,
                    lane_name=lane or None,
                    wait=True,
                    force=force,
                    wait_cooldown=wait_cooldown,
                    guard_score=guard_score,
                    deadline=deadline or None,
                )
                ok = res.status == "Pass"
                self.lm.release(st, ok=ok, err="" if ok else res.status)
                st = None
                out = res.to_dict(include_cases=True, include_msg=False)
                if res.msg_summary():
                    out["msg"] = res.msg_summary()
                return out
            except CJError as e:
                return e.to_dict()
            finally:
                if st is not None:          # 兜底：任何异常都释放 lane 锁
                    self.lm.release(st, ok=False, err="exception")

        @mcp.tool(description="提交但不等待结果，立即返回 sid。之后用 cj_poll 取回。")
        def cj_submit_async(
            files: list[dict[str, Any]],
            problem_id: str = "",
            lane: str = "",
            force: bool = False,
            wait_cooldown: bool = True,
            guard_score: bool = True,
        ) -> dict[str, Any]:
            try:
                res = self.client.submit(
                    files, problem_id=problem_id, lane_name=lane or None,
                    wait=False, force=force, wait_cooldown=wait_cooldown,
                    guard_score=guard_score,
                )
                return {
                    "ok": True,
                    "sid": res.sid,
                    "lane": res.lane,
                    "problem_id": res.problem_id,
                    "submit_at": res.submit_at,
                    "cooldown_waited": res.cooldown_waited,
                    "quota_used_before": res.quota_used_before,
                    "next": f"cj_poll(sid='{res.sid}')",
                }
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="轮询指定 sid 直到终态或超时，返回完整结果。")
        def cj_poll(sid: str, lane: str = "", deadline: float = 0.0) -> dict[str, Any]:
            try:
                ln = self.cfg.lane(lane or None)
                ck = self.client.cookie(ln)
                res = SubmissionResult(sid=sid, lane=ln.name, submit_at=time.time())
                self.client.poll_into(res, ck, deadline=deadline or None)
                out = res.to_dict(include_cases=True, include_msg=False)
                if res.msg_summary():
                    out["msg"] = res.msg_summary()
                return out
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="取指定 sid 的完整结果（不轮询，一次请求）。")
        def cj_get(sid: str, lane: str = "", with_score: bool = True) -> dict[str, Any]:
            try:
                res = self.client.get(sid, lane or None, with_score=with_score)
                out = res.to_dict(include_cases=True, include_msg=False)
                if res.msg_summary():
                    out["msg"] = res.msg_summary()
                return out
            except CJError as e:
                return e.to_dict()

        # ---------------- 分析 ----------------

        @mcp.tool(description=(
            "对一次提交做优化分析：可见点逐项 time/best/ratio/term/headroom、"
            "按可回收分排序的瓶颈、隐藏 45 点的聚合反推、到目标分的两条路径。"
        ))
        def cj_analyze(sid: str = "", lane: str = "") -> dict[str, Any]:
            try:
                res = self._load(sid, lane)
                return analyze(res)
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="比较两次提交（a=旧 b=新），给出逐点 time/term delta 与预测分差 vs 实际分差。")
        def cj_compare(sid_a: str, sid_b: str, lane: str = "") -> dict[str, Any]:
            try:
                a = self._load(sid_a, lane)
                b = self._load(sid_b, lane)
                return compare(a, b)
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="同一 payload 多次提交的耗时稳定性（cv_pct）。判断改进是否超出噪声地板。")
        def cj_stability(sids: list[str], lane: str = "") -> dict[str, Any]:
            try:
                rs = [self._load(s, lane) for s in sids]
                return stability(rs)
            except CJError as e:
                return e.to_dict()

        # ---------------- 榜单 ----------------

        @mcp.tool(description="题目排行榜。score 是本平台唯一的逐题总分来源（提交详情不含 score）。")
        def cj_leaderboard(problem_id: str = "", size: int = 20, page: int = 1,
                           q: str = "", lane: str = "") -> dict[str, Any]:
            try:
                return self.client.leaderboard(
                    problem_id, size=size, page=page, q=q, lane_name=lane or None
                )
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="我在该题榜单上的当前记录：rank/score/status/可见点 time。用于提交前确认会不会覆盖好分。")
        def cj_my_rank(problem_id: str = "", lane: str = "") -> dict[str, Any]:
            try:
                lane_name = lane or self.cfg.default_lane
                pid = problem_id or self.cfg.lane(lane_name).problem_id
                return self.client.my_ranking(pid, lane_name)
            except CJError as e:
                return e.to_dict()

        @mcp.tool(description="我的提交历史（本地库）。")
        def cj_history(lane: str = "", problem_id: str = "", limit: int = 20) -> dict[str, Any]:
            rows = self.client.store.recent(
                lane or None, problem_id or None, limit
            )
            return {"ok": True, "count": len(rows), "rows": rows}

        # ---------------- 导出 ----------------

        @mcp.tool(description="导出某次提交的完整结果：JSON（全参数）或 CSV（逐点表格）。返回落盘路径。")
        def cj_export(sid: str, fmt: str = "json", lane: str = "") -> dict[str, Any]:
            try:
                res = self._load(sid, lane)
            except CJError as e:
                return e.to_dict()
            out = self.cfg.out_dir() / f"{sid}.{fmt}"
            if fmt == "csv":
                out.write_text(to_csv(res), encoding="utf-8")
            else:
                out.write_text(
                    json.dumps(res.to_dict(include_cases=True, include_msg=True),
                               ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
            return {"ok": True, "path": str(out), "bytes": out.stat().st_size}

    # ------------------------------------------------------------ 内部

    def _load(self, sid: str = "", lane: str = "") -> SubmissionResult:
        if sid:
            rec = self.client.store.get_submission(sid)
            if rec and rec.get("result_json"):
                try:
                    return _from_stored(rec)
                except Exception:  # noqa: BLE001
                    pass
            return self.client.get(sid, lane or None)
        # 无 sid 时取本 lane 最近一次
        rows = self.client.store.recent(lane or None, None, 1)
        if not rows:
            from .errors import NotFoundError

            raise NotFoundError("本地没有提交记录，请先 cj_submit 或显式传 sid")
        return self._load(rows[0]["sid"], lane)

    def _server_probe(self) -> dict[str, Any]:
        t0 = time.time()
        try:
            r = self.client.http.get("/api/announcements", retries=1, timeout=20)
            dt = (time.time() - t0) * 1000
            return {"reachable": True, "rtt_ms": round(dt, 0),
                    "http": r.status, "attempts": r.attempts}
        except CJError as e:
            return {"reachable": False, "error": e.to_dict()["error"]}


def _from_stored(rec: dict[str, Any]) -> SubmissionResult:
    d = json.loads(rec["result_json"])
    res = SubmissionResult(
        sid=d.get("sid") or rec["sid"],
        lane=d.get("lane") or rec.get("lane") or "",
        problem_id=d.get("problem", {}).get("id") or rec.get("problem_id") or "",
        status=d.get("status") or rec.get("status") or "",
        score=d.get("score"),
        score_source=d.get("score_source") or "",
        submit_at=rec.get("submit_at"),
        result_at=rec.get("result_at"),
    )
    prob = d.get("problem") or {}
    res.problem_numeric = prob.get("num")
    res.problem_name = prob.get("name") or ""
    cont = d.get("contest") or {}
    res.contest_id = cont.get("id") or ""
    res.contest_name = cont.get("name") or ""
    res.total_testcase_count = d.get("total_testcase_count")
    cl = d.get("client") or {}
    res.wall_seconds = cl.get("wall_seconds")
    res.poll_rounds = cl.get("poll_rounds") or 0
    from .models import CaseResult

    for c in d.get("cases") or []:
        res.cases.append(CaseResult(
            index=c.get("i", 0),
            testcase_id=c.get("testcase_id") or "",
            testcase_status=c.get("status") or "",
            time=c.get("time"),
            best_time=c.get("best_time"),
            precision_ratio=c.get("precision_ratio"),
            score=c.get("platform_score"),
            type=c.get("type") or "",
        ))
    res.compute()
    return res


# ---------------------------------------------------------------- 入口


def build(cfg_path: str | None = None) -> Server:
    return Server(load_config(cfg_path))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="cannjudge-mcp")
    ap.add_argument("--config", default=os.environ.get("CJ_CONFIG", ""))
    ap.add_argument("--transport", default="stdio",
                    choices=["stdio", "streamable-http", "sse"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--init-config", action="store_true",
                    help="生成配置模板到 ~/.cannjudge_mcp/config.json 后退出")
    a = ap.parse_args()

    if a.init_config:
        p = Path.home() / ".cannjudge_mcp" / "config.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            print(f"已存在，未覆盖: {p}")
        else:
            p.write_text(json.dumps(template_config(), ensure_ascii=False, indent=2),
                         encoding="utf-8")
            print(f"已生成模板: {p}\n请填入各 lane 的 cookie / uid / problem_id")
        return

    srv = build(a.config or None)
    if a.transport == "stdio":
        srv.mcp.run("stdio")
    else:
        # host/port 是 transport 的 kwargs，不是 settings 字段
        srv.mcp.run(a.transport, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
