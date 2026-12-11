"""配置与 lane 定义.

一个 lane = 一个独立 agent 身份 = 一个独立账号 cookie + 独立本地状态。
agy 和 pi 各占一个 lane，互不干扰冷却/配额账面。

配置来源优先级：
  1. 环境变量 CJ_CONFIG 指向的 JSON
  2. ~/.cannjudge_mcp/config.json
  3. 纯环境变量（单 lane 场景）

配置文件里**只放 cookie，不放明文密码**（密码可选，仅当需要自动续期时填）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError

DEFAULT_BASE = "https://cannjudge.cn"
DEFAULT_STATE_DIR = Path.home() / ".cannjudge_mcp"


@dataclass
class Account:
    """一个账号的凭据与身份."""

    cookie: str = ""
    uid: str = ""
    nickname: str = ""
    email: str = ""
    password: str = ""
    problem_id: str = ""
    contest_id: str = ""

    def is_configured(self) -> bool:
        return bool(self.cookie) or bool(self.email and self.password)


@dataclass
class Lane:
    """一个 agent 通道."""

    name: str
    account: Account = field(default_factory=Account)
    # 该 lane 的默认题目
    problem_id: str = ""
    # 单个 lane 的在途提交上限（防止 agent 并发打爆冷却）
    max_inflight: int = 1
    # 是否允许自动登录续期
    auto_login: bool = True
    note: str = ""

    def key(self) -> str:
        return f"lane:{self.name}"


@dataclass
class Config:
    base_url: str = DEFAULT_BASE
    state_dir: Path = DEFAULT_STATE_DIR
    lanes: dict[str, Lane] = field(default_factory=dict)
    default_lane: str = ""

    # ---- 网络 ----
    timeout: float = 60.0
    connect_timeout: float = 15.0
    max_retries: int = 3
    verify_tls: bool = True
    user_agent: str = "cannjudge-mcp/1.0 (+agent)"

    # ---- 提交策略 ----
    # 平台全局冷却实测 180s，留 12s 安全余量
    cooldown_seconds: float = 180.0
    cooldown_margin: float = 12.0
    # 配额耗尽时不自动跨日等待，直接报错交给上层决策
    wait_on_quota: bool = False
    # 同一 payload 在 N 秒内重复提交视为误触，拒绝
    idempotency_window: float = 120.0
    # 提交前是否强制查一次配额（多一次 GET，但避免盲打）
    precheck_quota: bool = True

    # ---- 轮询 ----
    poll_initial: float = 2.0
    poll_max: float = 15.0
    poll_deadline: float = 600.0

    # ---- 文件白名单（ICT 实测）----
    allowed_prefixes: tuple[str, ...] = ("op_host/", "op_kernel/", "op_api/")
    allowed_exts: tuple[str, ...] = (".h", ".cpp")
    max_files: int = 20
    max_file_bytes: int = 512 * 1024

    def lane(self, name: str | None = None) -> Lane:
        n = name or self.default_lane
        if not n:
            if len(self.lanes) == 1:
                return next(iter(self.lanes.values()))
            raise ConfigError(
                f"未指定 lane，且 default_lane 为空；可用 lane: {sorted(self.lanes)}"
            )
        if n not in self.lanes:
            raise ConfigError(f"未知 lane '{n}'；可用: {sorted(self.lanes)}")
        return self.lanes[n]

    def db_path(self) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        return self.state_dir / "state.db"

    def out_dir(self) -> Path:
        d = self.state_dir / "runs"
        d.mkdir(parents=True, exist_ok=True)
        return d


# ------------------------------------------------------------------ 加载


def _account(d: dict[str, Any]) -> Account:
    a = Account()
    for k in ("cookie", "uid", "nickname", "email", "password",
              "problem_id", "contest_id"):
        v = d.get(k)
        if isinstance(v, str):
            setattr(a, k, v.strip())
    return a


def load_config(path: str | Path | None = None) -> Config:
    raw: dict[str, Any] = {}

    p = Path(path or os.environ.get("CJ_CONFIG") or (DEFAULT_STATE_DIR / "config.json"))
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            raise ConfigError(f"配置文件解析失败 {p}: {e}") from e
    elif path:
        raise ConfigError(f"配置文件不存在: {p}")

    cfg = Config()
    cfg.base_url = (raw.get("base_url") or DEFAULT_BASE).rstrip("/")
    if raw.get("state_dir"):
        cfg.state_dir = Path(raw["state_dir"]).expanduser()

    for k, typ, attr in (
        ("timeout", float, "timeout"),
        ("connect_timeout", float, "connect_timeout"),
        ("max_retries", int, "max_retries"),
        ("cooldown_seconds", float, "cooldown_seconds"),
        ("cooldown_margin", float, "cooldown_margin"),
        ("idempotency_window", float, "idempotency_window"),
        ("poll_initial", float, "poll_initial"),
        ("poll_max", float, "poll_max"),
        ("poll_deadline", float, "poll_deadline"),
        ("max_files", int, "max_files"),
        ("max_file_bytes", int, "max_file_bytes"),
    ):
        if k in raw and raw[k] is not None:
            try:
                setattr(cfg, attr, typ(raw[k]))
            except (TypeError, ValueError):
                pass

    for k in ("verify_tls", "wait_on_quota", "precheck_quota"):
        if k in raw and raw[k] is not None:
            setattr(cfg, k, bool(raw[k]))

    if raw.get("user_agent"):
        cfg.user_agent = str(raw["user_agent"])

    lanes_raw = raw.get("lanes") or {}
    if isinstance(lanes_raw, dict):
        for name, spec in lanes_raw.items():
            if not isinstance(spec, dict):
                continue
            acc = _account(spec.get("account") or {})
            # 也允许把账号字段平铺在 lane 上
            for k in ("cookie", "uid", "email", "password"):
                if spec.get(k) and not getattr(acc, k):
                    setattr(acc, k, str(spec[k]).strip())
            lane = Lane(
                name=name,
                account=acc,
                problem_id=spec.get("problem_id") or acc.problem_id,
                max_inflight=int(spec.get("max_inflight") or 1),
                auto_login=bool(spec.get("auto_login", True)),
                note=spec.get("note") or "",
            )
            cfg.lanes[name] = lane

    # 纯环境变量模式（单 lane）
    if not cfg.lanes:
        env_cookie = os.environ.get("CJ_COOKIE", "").strip()
        env_email = os.environ.get("CJ_EMAIL", "").strip()
        env_pass = os.environ.get("CJ_PASSWORD", "").strip()
        if env_cookie or (env_email and env_pass):
            cfg.lanes["default"] = Lane(
                name="default",
                account=Account(
                    cookie=env_cookie,
                    email=env_email,
                    password=env_pass,
                    uid=os.environ.get("CJ_UID", "").strip(),
                ),
                problem_id=os.environ.get("CJ_PROBLEM", "").strip(),
            )

    cfg.default_lane = (
        raw.get("default_lane")
        or os.environ.get("CJ_LANE")
        or (next(iter(cfg.lanes)) if cfg.lanes else "")
    )
    return cfg


def template_config() -> dict[str, Any]:
    """生成一份不含真实凭据的配置模板."""
    return {
        "_说明": "cookie 从浏览器 devtools 复制 cannjudge_auth 的值（不含前缀）。"
                 "密码仅用于自动续期，可留空。",
        "base_url": DEFAULT_BASE,
        "state_dir": str(DEFAULT_STATE_DIR),
        "default_lane": "agy",
        "cooldown_seconds": 180,
        "cooldown_margin": 12,
        "precheck_quota": True,
        "lanes": {
            "agy": {
                "note": "agent A 通道",
                "problem_id": "",
                "account": {"cookie": "", "uid": "", "email": "", "password": ""},
            },
            "pi": {
                "note": "agent B 通道",
                "problem_id": "",
                "account": {"cookie": "", "uid": "", "email": "", "password": ""},
            },
        },
    }
