"""高层客户端：提交、轮询、取分、排行榜.

比裸脚本多出四层保障：
  1. **前置校验** —— 白名单/大小/main() 检查，本地拦掉必扣配额的错误
  2. **冷却账本** —— 本地记录上次提交，绝不盲撞 429
  3. **配额双账** —— 平台核对 + 本地预留，重启不丢
  4. **榜分保护** —— ICT 是 ranking_submission_mode=latest，
     一次失败的提交会把榜单上的好分数**清零**，所以提交前先看当前分
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .auth import Authenticator, CookieInfo, parse_cookie
from .config import Config, Lane
from .errors import (
    AuthError,
    BusyError,
    CJError,
    ConfigError,
    CooldownError,
    EligibilityError,
    QuotaError,
    ValidationError,
)
from .http import HttpClient
from .models import CaseResult, QuotaState, SubmissionResult, TERMINAL, PENDING
from .store import Store


# ---------------------------------------------------------------- 校验


MAIN_PATTERNS = ("int main(", "int main (", "int main(int", "void main(")


def validate_files(files: list[dict[str, Any]], cfg: Config) -> dict[str, Any]:
    """白名单校验 —— 全部本地完成，不发请求（不扣配额）."""
    errs: list[str] = []
    warns: list[str] = []

    if not files:
        raise ValidationError("files 为空")
    if len(files) > cfg.max_files:
        errs.append(f"文件数 {len(files)} 超过上限 {cfg.max_files}")

    total = 0
    seen: set[str] = set()
    for f in files:
        path = str(f.get("path") or "").strip().lstrip("/")
        content = f.get("content")
        if not path:
            errs.append("存在空 path")
            continue
        if path in seen:
            errs.append(f"重复路径: {path}")
        seen.add(path)
        if not path.startswith(cfg.allowed_prefixes):
            errs.append(f"路径不在白名单 {cfg.allowed_prefixes}: {path}")
        if not path.endswith(cfg.allowed_exts):
            errs.append(f"扩展名不在白名单 {cfg.allowed_exts}: {path}")
        if not isinstance(content, str):
            errs.append(f"{path} 的 content 不是字符串")
            continue
        n = len(content.encode("utf-8"))
        total += n
        if n > cfg.max_file_bytes:
            errs.append(f"{path} 大小 {n} 超过 {cfg.max_file_bytes}")
        for p in MAIN_PATTERNS:
            if p in content:
                errs.append(f"{path} 含入口函数 '{p.strip()}' —— kernel 由平台包入口，禁止自带 main")

    # 软提示：本轮实测该题需要 kernel 实现
    if not any(p.startswith("op_kernel/") for p in seen):
        warns.append("缺少 op_kernel/ 下的实现文件")
    if not any("tiling" in p for p in seen):
        warns.append("缺少 *tiling*.cpp —— tiling 逻辑可能为空")

    if errs:
        raise ValidationError("; ".join(errs[:8]), detail={"errors": errs, "warnings": warns})
    return {"n_files": len(files), "n_bytes": total, "warnings": warns}


def payload_sha256(problem_id: str, files: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(problem_id.encode())
    for f in sorted(files, key=lambda x: str(x.get("path"))):
        h.update(str(f.get("path")).encode())
        h.update(b"\0")
        h.update(str(f.get("content")).encode())
        h.update(b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------- 客户端


class CJClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.http = HttpClient(
            cfg.base_url,
            timeout=cfg.timeout,
            connect_timeout=cfg.connect_timeout,
            max_retries=cfg.max_retries,
            verify_tls=cfg.verify_tls,
            user_agent=cfg.user_agent,
        )
        self.auth = Authenticator(self.http, cfg.base_url)
        self.store = Store(cfg.db_path())
        self._cookie_cache: dict[str, str] = {}

    # ------------------------------------------------------- 账号

    def cookie(self, lane: Lane, *, refresh: bool = True) -> str:
        """取该 lane 的可用 cookie，必要时自动续期."""
        name = lane.name
        cached = self._cookie_cache.get(name)
        ck = cached or lane.account.cookie
        if not ck:
            if lane.account.email and lane.account.password and lane.auto_login:
                ck = self._login(lane)
            else:
                raise ConfigError(
                    f"lane '{name}' 未配置 cookie，也未配置 email+password 供自动登录"
                )

        info = parse_cookie(ck)
        if refresh and info.is_expired(margin=120):
            if lane.account.email and lane.account.password and lane.auto_login:
                ck = self._login(lane)
            else:
                raise AuthError(
                    f"lane '{name}' 的 cookie 已过期（剩 {info.seconds_left():.0f}s），"
                    "且未配置密码无法续期"
                )
        self._cookie_cache[name] = ck
        lane.account.cookie = ck
        if info.uid and not lane.account.uid:
            lane.account.uid = info.uid
        return ck

    def _login(self, lane: Lane) -> str:
        ck = self.auth.login(lane.account.email, lane.account.password)
        self._cookie_cache[lane.name] = ck
        lane.account.cookie = ck
        info = parse_cookie(ck)
        if info.uid:
            lane.account.uid = info.uid
        self.store.event(lane.name, "login_ok", {"uid": info.uid})
        return ck

    def set_cookie(self, lane_name: str | None, cookie: str,
                   *, verify: bool = True) -> dict[str, Any]:
        """运行时注入/更新 cookie。cookie 过期时用这个，不必改配置文件。"""
        lane = self.cfg.lane(lane_name)
        ck = (cookie or "").strip()
        if ck.lower().startswith("cannjudge_auth="):
            ck = ck.split("=", 1)[1]
        info = parse_cookie(ck)
        if not info.valid_structure:
            raise AuthError("cookie 结构不合法（应为 base64url(payload).base64url(sig)）")

        out: dict[str, Any] = {"ok": True, "lane": lane.name, "cookie": info.to_dict()}
        old = lane.account.cookie
        self._cookie_cache[lane.name] = ck
        lane.account.cookie = ck
        if info.uid:
            lane.account.uid = info.uid

        if verify:
            try:
                prof = self.auth.verify(ck)
                out["verified"] = True
                out["nickname"] = prof.get("nickname")
                out["ID"] = prof.get("ID")
                if prof.get("nickname"):
                    lane.account.nickname = str(prof["nickname"])
            except CJError as e:
                # 验证失败则回滚，避免把可用 cookie 冲掉
                lane.account.cookie = old
                if old:
                    self._cookie_cache[lane.name] = old
                return {
                    "ok": False,
                    "lane": lane.name,
                    "rolled_back": True,
                    "error": e.to_dict()["error"],
                }
        self.store.event(lane.name, "set_cookie", {"uid": info.uid, "verified": verify})
        return out

    def whoami(self, lane_name: str | None = None) -> dict[str, Any]:
        lane = self.cfg.lane(lane_name)
        ck = self.cookie(lane)
        info = parse_cookie(ck)
        prof = self.auth.verify(ck)
        return {
            "ok": True,
            "lane": lane.name,
            "uid": prof.get("uid") or info.uid,
            "ID": prof.get("ID"),
            "nickname": prof.get("nickname"),
            "cookie": info.to_dict(),
            "stats": prof.get("stats"),
        }

    # ------------------------------------------------------- 配额

    def quota(self, problem_id: str, lane_name: str | None = None,
              contest_id: str = "") -> QuotaState:
        lane = self.cfg.lane(lane_name)
        ck = self.cookie(lane)
        pid = problem_id or lane.problem_id
        if not pid:
            raise ConfigError("需要 problem_id")

        path = f"/api/problems/{pid}/submission-quota"
        if contest_id:
            path = f"/api/contests/{contest_id}/my-submission-quota"
        r = self.http.get(path, cookie=ck, retries=1)
        b = r.body if isinstance(r.body, dict) else {}
        q = QuotaState(
            ledger=str(b.get("ledger")),
            unit=str(b.get("unit") or ""),
            used=int(b.get("used") or 0),
            limit=int(b.get("limit") or 0),
            reset_at=str(b.get("reset_at") or ""),
        )
        self.store.quota_set(
            lane.name, ledger=q.ledger, used=q.used, limit=q.limit, reset_at=q.reset_at
        )
        return q

    # ------------------------------------------------------- 冷却

    def cooldown_remaining(self, lane_name: str) -> float:
        last, _ = self.store.last_submit(lane_name)
        if not last:
            return 0.0
        elapsed = time.time() - last
        need = self.cfg.cooldown_seconds + self.cfg.cooldown_margin
        return max(0.0, need - elapsed)

    # ------------------------------------------------------- 榜分

    def my_ranking(self, problem_id: str, lane_name: str | None = None) -> dict[str, Any]:
        """查本 lane 在该题榜单上的当前记录（score/status/result）.

        平台按昵称过滤：`?q=<nickname>` 实测有效，total=1。
        """
        lane = self.cfg.lane(lane_name)
        row = self._ranking_row(problem_id, lane)
        if not row:
            return {"ok": False, "reason": "榜单无本账号记录（可能从未提交过）"}
        res = row.get("result") or []
        return {
            "ok": True,
            "rank": row.get("rank"),
            "score": row.get("score"),
            "status": row.get("status"),
            "create_time": row.get("create_time"),
            "submission_id": row.get("submission_id"),
            "team": (row.get("team") or {}).get("team_name"),
            "n_result": len(res),
            "visible_times": [x.get("time") for x in res[:5] if x.get("time")],
        }

    def _ranking_row(self, problem_id: str, lane: Lane) -> dict[str, Any] | None:
        ck = self.cookie(lane)
        nick = lane.account.nickname
        if not nick:
            try:
                nick = str(self.whoami(lane.name).get("nickname") or "")
                lane.account.nickname = nick
            except CJError:
                return None
        if not nick:
            return None
        try:
            r = self.http.get(
                f"/api/problems/{problem_id}/ranking?q={_q(nick)}",
                cookie=ck,
                retries=1,
            )
        except CJError:
            return None
        b = r.body
        rows = (b.get("rows") if isinstance(b, dict) else None) or []
        for row in rows:
            u = row.get("user") or row.get("submitter") or {}
            if u.get("nickname") == nick:
                return row
        return rows[0] if len(rows) == 1 else None

    def leaderboard(self, problem_id: str, *, size: int = 20, page: int = 1,
                    q: str = "", lane_name: str | None = None) -> dict[str, Any]:
        lane = self.cfg.lane(lane_name)
        ck = self.cookie(lane)
        path = f"/api/problems/{problem_id}/ranking?size={size}&page={page}"
        if q:
            path += f"&q={_q(q)}"
        r = self.http.get(path, cookie=ck)
        b = r.body if isinstance(r.body, dict) else {}
        rows = b.get("rows") or []
        out = []
        for row in rows:
            res = row.get("result") or []
            vis = [x for x in res[:5] if x.get("time")]
            out.append({
                "rank": row.get("rank"),
                "nickname": (row.get("user") or {}).get("nickname"),
                "ID": (row.get("user") or {}).get("ID"),
                "team": (row.get("team") or {}).get("team_name"),
                "score": row.get("score"),
                "status": row.get("status"),
                "create_time": row.get("create_time"),
                "submission_id": row.get("submission_id"),
                "visible_times": [x.get("time") for x in vis],
                "n_result": len(res),
            })
        return {
            "ok": True,
            "total": b.get("total"),
            "pages": b.get("pages"),
            "page": b.get("current") or page,
            "size": b.get("size") or size,
            "rows": out,
        }

    # ------------------------------------------------------- 提交

    def submit(
        self,
        files: list[dict[str, Any]],
        *,
        problem_id: str = "",
        lane_name: str | None = None,
        wait: bool = True,
        force: bool = False,
        wait_cooldown: bool = True,
        guard_score: bool = True,
        deadline: float | None = None,
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> SubmissionResult:
        lane = self.cfg.lane(lane_name)
        pid = problem_id or lane.problem_id
        if not pid:
            raise ConfigError("需要 problem_id（lane 里也没配）")

        # ---- 1. 本地校验（不扣配额）----
        meta = validate_files(files, self.cfg)
        sha = payload_sha256(pid, files)

        # ---- 2. 幂等 ----
        if not force:
            dup = self.store.find_recent_by_hash(sha, self.cfg.idempotency_window, lane.name)
            if dup:
                raise BusyError(
                    f"相同 payload 在 {self.cfg.idempotency_window:.0f}s 内已提交过"
                    f"（sid={dup['sid']} status={dup['status']}）；确认要重发请传 force=true",
                    detail=dup,
                )

        ck = self.cookie(lane)
        info = parse_cookie(ck)
        uid = lane.account.uid or info.uid
        if not uid:
            uid = str(self.whoami(lane.name).get("uid") or "")
        if not uid:
            raise AuthError("无法确定 uid")

        # ---- 3. 配额预检 ----
        q: QuotaState | None = None
        if self.cfg.precheck_quota:
            q = self.quota(pid, lane.name)
            if not q.can_submit:
                raise QuotaError(
                    f"配额不可用: ledger={q.ledger} used={q.used}/{q.limit} "
                    f"reset_at={q.reset_at}",
                    used=q.used, limit=q.limit, reset_at=q.reset_at,
                )

        # ---- 4. 冷却 ----
        cool = self.cooldown_remaining(lane.name)
        waited = 0.0
        if cool > 0:
            if not wait_cooldown:
                raise CooldownError(
                    f"本地冷却剩余 {cool:.1f}s（设 wait_cooldown=true 可自动等）",
                    retry_after=cool,
                )
            if on_progress:
                on_progress("cooldown", {"wait_seconds": round(cool, 1)})
            t0 = time.time()
            time.sleep(cool)
            waited = time.time() - t0

        # ---- 5. 榜分保护 ----
        guard_warning = ""
        if guard_score:
            row = self._ranking_row(pid, lane)
            if row:
                cur = row.get("score")
                if isinstance(cur, (int, float)) and cur > 0:
                    guard_warning = (
                        f"当前榜单分 {cur}（status={row.get('status')}）。"
                        "本平台 ranking_submission_mode=latest，"
                        "新提交会**覆盖**榜单记录；若新提交失败，分数将归零。"
                    )

        # ---- 6. 发提交 ----
        payload = {
            "problemId": pid,
            "userId": uid,
            "files": [{"path": str(f["path"]), "content": str(f["content"])} for f in files],
        }
        self.store.event(lane.name, "submit_begin", {
            "problem_id": pid, "sha": sha, "n_files": meta["n_files"],
            "n_bytes": meta["n_bytes"], "quota_used": q.used if q else None,
            "cooldown_waited": round(waited, 1),
        })

        t_submit = time.time()
        resp = self.http.post("/api/submissions/submit", cookie=ck, json_body=payload)
        body = resp.body or {}
        data = body.get("data") or {}
        sid = str(data.get("submissionId") or data.get("_id") or "")
        if not sid:
            raise CJError(f"提交未返回 submissionId: {str(body)[:300]}", detail=body)

        # 成功即计一次冷却
        self.store.touch_cooldown(lane.name, sid)
        if q:
            self.store.quota_set(
                lane.name, ledger=q.ledger, used=q.used + 1,
                limit=q.limit, reset_at=q.reset_at,
            )

        res = SubmissionResult(
            sid=sid, user_id=uid, problem_id=pid,
            submit_at=t_submit, quota_used_before=q.used if q else None,
            quota_limit=q.limit if q else None, cooldown_waited=waited,
            lane=lane.name, account_uid=uid, payload_sha256=sha,
            n_files=meta["n_files"], n_bytes=meta["n_bytes"],
            http_attempts=resp.attempts,
        )
        res.guard_warning = guard_warning
        res.warnings = list(meta.get("warnings") or [])

        if not wait:
            return res

        # ---- 7. 轮询 ----
        self.poll_into(res, ck, deadline=deadline, on_progress=on_progress)
        return res

    # ------------------------------------------------------- 轮询

    def poll_into(
        self,
        res: SubmissionResult,
        cookie: str,
        *,
        deadline: float | None = None,
        on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> SubmissionResult:
        t0 = res.poll_started_at or time.time()
        res.poll_started_at = t0
        limit = deadline or self.cfg.poll_deadline
        interval = self.cfg.poll_initial
        last_status = ""

        while True:
            elapsed = time.time() - t0
            if elapsed > limit:
                if not res.status or res.status in PENDING:
                    res.status = "TIMEOUT"
                break
            time.sleep(interval)
            interval = min(self.cfg.poll_max, interval * 1.4)
            res.poll_rounds += 1
            try:
                r = self.http.get(
                    f"/api/submissions/{res.sid}", cookie=cookie, retries=2, timeout=45
                )
            except CJError as e:
                # 轮询期错误不致命：记录继续
                res.raw.setdefault("_poll_errors", []).append(str(e)[:200])
                continue
            body = r.body or {}
            self._fill(res, body)
            if res.status != last_status:
                last_status = res.status
                if on_progress:
                    on_progress("status", {
                        "status": res.status,
                        "rounds": res.poll_rounds,
                        "counts": res.status_counts(),
                    })
            if res.is_terminal:
                break
        res.result_at = time.time()
        res.wall_seconds = res.result_at - (res.submit_at or res.result_at)
        if res.create_time:
            try:
                from datetime import datetime

                dt = datetime.fromisoformat(res.create_time.replace("Z", "+00:00"))
                res.judge_seconds = max(0.0, res.result_at - dt.timestamp())
            except Exception:  # noqa: BLE001
                pass
        self._post_process(res, cookie)
        self._persist(res)
        return res

    def get(self, sid: str, lane_name: str | None = None,
            *, with_score: bool = True) -> SubmissionResult:
        lane = self.cfg.lane(lane_name)
        ck = self.cookie(lane)
        r = self.http.get(f"/api/submissions/{sid}", cookie=ck)
        res = SubmissionResult(sid=sid, lane=lane.name)
        self._fill(res, r.body or {})
        if with_score:
            self._post_process(res, ck)
        return res

    # ------------------------------------------------------- 内部

    def _fill(self, res: SubmissionResult, body: dict[str, Any]) -> None:
        b = body
        if isinstance(b.get("data"), dict) and "status" in b["data"]:
            b = b["data"]
        res.raw = b
        res.sid = str(b.get("_id") or res.sid)
        res.numeric_id = b.get("ID") or res.numeric_id
        res.user_id = str(b.get("user_id") or res.user_id)
        res.problem_id = str(b.get("problem_id") or res.problem_id)
        res.status = str(b.get("status") or res.status)
        res.create_time = str(b.get("create_time") or res.create_time)
        res.judge_revision = b.get("judge_revision", res.judge_revision)
        res.public_only = b.get("public_only", res.public_only)
        res.judge_missing_cases = b.get("judge_missing_cases", res.judge_missing_cases)
        res.valid = b.get("valid", res.valid)
        res.theory_score = b.get("theory_score", res.theory_score)
        res.total_testcase_count = b.get("total_testcase_count", res.total_testcase_count)
        if b.get("score") is not None:
            res.score = b.get("score")
            res.score_source = "detail"

        prob = b.get("problem") or {}
        if prob:
            res.problem_numeric = prob.get("ID") or res.problem_numeric
            res.problem_name = prob.get("title") or prob.get("name") or res.problem_name
        cont = b.get("contest") or {}
        if cont:
            res.contest_id = str(cont.get("_id") or res.contest_id)
            res.contest_name = str(cont.get("title") or res.contest_name)

        cases = b.get("result")
        if isinstance(cases, list):
            res.cases = []
            for i, x in enumerate(cases):
                if not isinstance(x, dict):
                    continue
                msg = x.get("msg") or ""
                c = CaseResult(
                    index=i,
                    testcase_id=str(x.get("testcase_id") or ""),
                    testcase_status=str(x.get("testcase_status") or ""),
                    time=_num(x.get("time")),
                    best_time=_num(x.get("best_time")),
                    precision_ratio=_num(x.get("precision_ratio")),
                    score=_num(x.get("score")),
                    type=str(x.get("type") or ""),
                    msg=msg if isinstance(msg, str) else str(msg),
                    msg_len=len(msg) if isinstance(msg, str) else 0,
                )
                res.cases.append(c)
        res.compute()

    def _post_process(self, res: SubmissionResult, cookie: str) -> None:
        """补分：提交详情不给 score，从榜单取."""
        if res.score is not None and res.score > 0:
            return
        if not res.problem_id:
            return
        lane = self._lane_by_cookie(cookie)
        if lane is None:
            return
        try:
            row = self._ranking_row(res.problem_id, lane)
        except CJError:
            return
        if not row:
            return
        # 只接受"这就是本次提交"的榜单记录
        if str(row.get("submission_id") or "") == res.sid:
            sc = row.get("score")
            if isinstance(sc, (int, float)):
                res.score = float(sc)
                res.score_source = "ranking"

    def _lane_by_cookie(self, cookie: str) -> Lane | None:
        for lane in self.cfg.lanes.values():
            if lane.account.cookie == cookie:
                return lane
        return None

    def _persist(self, res: SubmissionResult) -> None:
        try:
            self.store.upsert_submission({
                "sid": res.sid,
                "lane": res.lane,
                "account_uid": res.account_uid,
                "problem_id": res.problem_id,
                "payload_sha": res.payload_sha256,
                "status": res.status,
                "score": res.score,
                "submit_at": res.submit_at,
                "result_at": res.result_at,
                "n_cases": len(res.cases),
                "n_pass": len(res.passed),
                "result_json": json.dumps(
                    res.to_dict(include_cases=True, include_msg=False),
                    ensure_ascii=False, default=str,
                )[:900_000],
            })
        except Exception as e:  # noqa: BLE001
            self.store.event(res.lane, "persist_err", str(e)[:300])


# ---------------------------------------------------------------- helper


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _q(s: str) -> str:
    from urllib.parse import quote

    return quote(s, safe="")
