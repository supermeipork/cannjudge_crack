"""持久化状态.

三个作用：
  1. 冷却账本 —— 重启后仍知道上次提交时间，不会盲撞 429
  2. 配额账本 —— 本地乐观计数 + 平台核对，防止超额
  3. 幂等键 —— 同 payload 短窗口内重复提交直接拒绝（防 agent 误触烧配额）

用 SQLite，WAL 模式，单文件，可跨进程共享（agy 和 pi 两个 MCP 进程同时跑）。
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    sid          TEXT PRIMARY KEY,
    lane         TEXT,
    account_uid  TEXT,
    problem_id   TEXT,
    payload_sha  TEXT,
    status       TEXT,
    score        REAL,
    submit_at    REAL,
    result_at    REAL,
    n_cases      INTEGER,
    n_pass       INTEGER,
    result_json  TEXT,
    created      REAL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_sub_lane   ON submissions(lane, submit_at DESC);
CREATE INDEX IF NOT EXISTS idx_sub_sha    ON submissions(payload_sha, submit_at DESC);
CREATE INDEX IF NOT EXISTS idx_sub_problem ON submissions(problem_id, submit_at DESC);

CREATE TABLE IF NOT EXISTS cooldowns (
    lane        TEXT PRIMARY KEY,
    last_submit REAL,
    last_sid    TEXT,
    updated     REAL
);

CREATE TABLE IF NOT EXISTS quota (
    lane        TEXT PRIMARY KEY,
    ledger      TEXT,
    used        INTEGER,
    "limit"     INTEGER,
    reset_at    TEXT,
    fetched_at  REAL,
    reserved    INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL,
    lane    TEXT,
    kind    TEXT,
    detail  TEXT
);
CREATE INDEX IF NOT EXISTS idx_ev_ts ON events(ts DESC);
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=15.0)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=15000")
            yield c
            c.commit()
        finally:
            c.close()

    # -------------------------------------------------------- 冷却

    def last_submit(self, lane: str) -> tuple[float, str]:
        with self._conn() as c:
            r = c.execute(
                "SELECT last_submit,last_sid FROM cooldowns WHERE lane=?", (lane,)
            ).fetchone()
        if not r:
            return 0.0, ""
        return float(r["last_submit"] or 0.0), (r["last_sid"] or "")

    def touch_cooldown(self, lane: str, sid: str) -> None:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "INSERT INTO cooldowns(lane,last_submit,last_sid,updated) VALUES(?,?,?,?) "
                "ON CONFLICT(lane) DO UPDATE SET last_submit=excluded.last_submit,"
                "last_sid=excluded.last_sid,updated=excluded.updated",
                (lane, now, sid, now),
            )

    # -------------------------------------------------------- 配额

    def quota_get(self, lane: str) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute('SELECT * FROM quota WHERE lane=?', (lane,)).fetchone()
        return dict(r) if r else None

    def quota_set(self, lane: str, *, ledger: str, used: int, limit: int,
                  reset_at: str, reserved: int = 0) -> None:
        with self._conn() as c:
            c.execute(
                'INSERT INTO quota(lane,ledger,used,"limit",reset_at,fetched_at,reserved) '
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(lane) DO UPDATE SET "
                'ledger=excluded.ledger,used=excluded.used,"limit"=excluded."limit",'
                "reset_at=excluded.reset_at,fetched_at=excluded.fetched_at,"
                "reserved=excluded.reserved",
                (lane, ledger, used, limit, reset_at, time.time(), reserved),
            )

    def quota_reserve(self, lane: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE quota SET reserved=reserved+1 WHERE lane=?", (lane,))

    def quota_release(self, lane: str) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE quota SET reserved=MAX(0,reserved-1) WHERE lane=?", (lane,)
            )

    # -------------------------------------------------------- 提交记录

    def upsert_submission(self, rec: dict[str, Any]) -> None:
        cols = ("sid", "lane", "account_uid", "problem_id", "payload_sha",
                "status", "score", "submit_at", "result_at", "n_cases", "n_pass",
                "result_json")
        vals = tuple(rec.get(k) for k in cols)
        with self._conn() as c:
            c.execute(
                f"INSERT INTO submissions({','.join(cols)}) VALUES({','.join('?'*len(cols))}) "
                "ON CONFLICT(sid) DO UPDATE SET "
                + ",".join(f"{k}=excluded.{k}" for k in cols if k != "sid"),
                vals,
            )

    def get_submission(self, sid: str) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM submissions WHERE sid=?", (sid,)).fetchone()
        return dict(r) if r else None

    def recent(self, lane: str | None = None, problem_id: str | None = None,
               limit: int = 20) -> list[dict[str, Any]]:
        q = "SELECT sid,lane,problem_id,status,score,submit_at,result_at,n_cases,n_pass FROM submissions WHERE 1=1"
        args: list[Any] = []
        if lane:
            q += " AND lane=?"
            args.append(lane)
        if problem_id:
            q += " AND problem_id=?"
            args.append(problem_id)
        q += " ORDER BY submit_at DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def find_recent_by_hash(self, payload_sha: str, window: float,
                            lane: str) -> dict[str, Any] | None:
        since = time.time() - window
        with self._conn() as c:
            r = c.execute(
                "SELECT sid,status,submit_at,score FROM submissions "
                "WHERE payload_sha=? AND lane=? AND submit_at>=? "
                "ORDER BY submit_at DESC LIMIT 1",
                (payload_sha, lane, since),
            ).fetchone()
        return dict(r) if r else None

    # -------------------------------------------------------- 事件

    def event(self, lane: str, kind: str, detail: Any = None) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO events(ts,lane,kind,detail) VALUES(?,?,?,?)",
                (time.time(), lane, kind,
                 json.dumps(detail, ensure_ascii=False, default=str)[:8000]
                 if detail is not None else None),
            )

    def events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()]
