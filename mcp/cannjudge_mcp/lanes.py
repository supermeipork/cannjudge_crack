"""Lane 管理 —— agy / pi 两个 agent 通道的隔离.

为什么需要 lane：
  * 平台的冷却（180s）和配额（50/天）是**按账号**算的
  * 两个 agent 共用一个账号 → 互相抢冷却，提交会莫名 429
  * 所以每个 agent 分配一个 lane，lane 内串行、lane 间独立

lane 内再加一把**进程内锁**，防止同一 agent 并发调用 submit 把自己撞死。
跨进程用 SQLite 的 cooldowns 表兜底（last_submit 时间戳）。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .client import CJClient
from .config import Config, Lane
from .errors import BusyError, ConfigError


@dataclass
class LaneState:
    lane: Lane
    lock: threading.Lock = field(default_factory=threading.Lock)
    inflight: int = 0
    total_submits: int = 0
    last_error: str = ""
    last_ok_at: float = 0.0


class LaneManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._client: CJClient | None = None
        self._states: dict[str, LaneState] = {}
        self._global_lock = threading.Lock()
        for name, lane in cfg.lanes.items():
            self._states[name] = LaneState(lane=lane)

    # ---------------------------------------------------- 基本

    @property
    def client(self) -> CJClient:
        with self._global_lock:
            if self._client is None:
                self._client = CJClient(self.cfg)
            return self._client

    def names(self) -> list[str]:
        return sorted(self._states)

    def state(self, name: str | None = None) -> LaneState:
        n = name or self.cfg.default_lane
        if not n or n not in self._states:
            raise ConfigError(f"未知 lane '{n}'；可用: {self.names()}")
        return self._states[n]

    # ---------------------------------------------------- 串行化

    def acquire(self, name: str | None, timeout: float = 0.0) -> LaneState:
        """获取 lane 执行权。非阻塞，拿不到就抛 BusyError."""
        st = self.state(name)
        ok = st.lock.acquire(blocking=False) if timeout <= 0 else st.lock.acquire(timeout=timeout)
        if not ok:
            raise BusyError(
                f"lane '{st.lane.name}' 正在处理另一个提交（inflight={st.inflight}），"
                "同一 lane 不允许并发提交"
            )
        st.inflight += 1
        return st

    def release(self, st: LaneState, *, ok: bool, err: str = "") -> None:
        st.inflight = max(0, st.inflight - 1)
        if ok:
            st.total_submits += 1
            st.last_ok_at = time.time()
            st.last_error = ""
        elif err:
            st.last_error = err[:400]
        try:
            st.lock.release()
        except RuntimeError:
            pass

    # ---------------------------------------------------- 状态汇总

    def status(self) -> dict[str, Any]:
        out = []
        for name in self.names():
            st = self._states[name]
            lane = st.lane
            cool = self.client.cooldown_remaining(name)
            out.append({
                "lane": name,
                "note": lane.note,
                "problem_id": lane.problem_id,
                "uid": lane.account.uid,
                "nickname": lane.account.nickname,
                "has_cookie": bool(lane.account.cookie),
                "can_auto_login": bool(lane.account.email and lane.account.password),
                "inflight": st.inflight,
                "total_submits": st.total_submits,
                "cooldown_remaining_s": round(cool, 1),
                "last_ok_at": st.last_ok_at or None,
                "last_error": st.last_error,
            })
        return {"ok": True, "default_lane": self.cfg.default_lane, "lanes": out}
