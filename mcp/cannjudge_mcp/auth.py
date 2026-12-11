"""Cookie 生命周期与自动登录.

cookie 结构（实测）：
    base64url({"uid":"<ObjectId>","exp":<毫秒时间戳>}) + "." + base64url(HMAC-SHA256)

所以**不用请求就能知道 uid 和过期时间** —— 这是做"提前续期"的关键。
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from .errors import AuthError, ConfigError
from .http import HttpClient


# ---------------------------------------------------------------- 解析


@dataclass
class CookieInfo:
    raw: str
    uid: str = ""
    exp_ms: int = 0
    valid_structure: bool = False

    @property
    def exp_unix(self) -> float:
        return self.exp_ms / 1000.0 if self.exp_ms else 0.0

    def seconds_left(self) -> float:
        if not self.exp_unix:
            return -1.0
        return self.exp_unix - time.time()

    def is_expired(self, margin: float = 60.0) -> bool:
        s = self.seconds_left()
        if s < 0:
            return False  # 结构里没 exp，无法判断，交给服务端
        return s <= margin

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "exp_ms": self.exp_ms,
            "exp_iso": (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.exp_unix))
                        if self.exp_unix else ""),
            "seconds_left": round(self.seconds_left(), 0) if self.exp_unix else None,
            "valid_structure": self.valid_structure,
        }


def parse_cookie(raw: str) -> CookieInfo:
    ck = (raw or "").strip()
    if ck.lower().startswith("cannjudge_auth="):
        ck = ck.split("=", 1)[1]
    info = CookieInfo(raw=ck)
    if "." not in ck:
        return info
    head = ck.split(".", 1)[0]
    try:
        pad = "=" * (-len(head) % 4)
        payload = json.loads(base64.urlsafe_b64decode(head + pad))
        info.uid = str(payload.get("uid") or "")
        info.exp_ms = int(payload.get("exp") or 0)
        info.valid_structure = bool(info.uid)
    except Exception:  # noqa: BLE001
        info.valid_structure = False
    return info


# ---------------------------------------------------------------- 验证码


def _solve_captcha(svg: str) -> str:
    """平台验证码是 SVG，字符直接写在 <text> 里 —— 不需要 OCR.

    两种标签形态都要覆盖（历史踩坑点）：
        <text ...>A</text>
        <text>B</text>
    """
    chars = re.findall(r"<text[^>]*>([^<]*)</text>", svg or "")
    return "".join(chars).strip()


# ---------------------------------------------------------------- 登录


class Authenticator:
    def __init__(self, http: HttpClient, base_url: str):
        self.http = http
        self.base_url = base_url.rstrip("/")

    def fetch_captcha(self) -> tuple[str, str]:
        r = self.http.get("/api/users/captcha", retries=2)
        b = r.body or {}
        cid = b.get("captchaId") or b.get("id") or ""
        svg = b.get("image") or b.get("svg") or ""
        if not cid or not svg:
            raise AuthError(f"验证码接口异常: {str(b)[:200]}")
        return str(cid), _solve_captcha(svg)

    def login(self, email: str, password: str) -> str:
        """返回新的 cookie 值（不含前缀）."""
        if not email or not password:
            raise ConfigError("自动登录需要 email + password")

        last: Exception | None = None
        for attempt in range(4):
            try:
                cid, code = self.fetch_captcha()
                if not code:
                    time.sleep(1.5)
                    continue
                r = self.http.post(
                    "/api/users/login",
                    json_body={
                        "email": email,
                        "password": password,
                        "captchaId": cid,
                        "captchaCode": code,
                    },
                    retries=1,
                )
                body = r.body or {}
                ck = _extract_cookie(r.headers) or _cookie_from_body(body)
                if ck:
                    return ck
                token = ((body.get("data") or {}) if isinstance(body, dict) else {}).get("token")
                if isinstance(token, str) and token.count(".") >= 1:
                    return token
                raise AuthError(
                    "登录接口返回 200 但**未签发 cannjudge_auth cookie**"
                    "（实测：只回了 user 对象 + 一条清空 /api/submissions 路径的 Set-Cookie）。"
                    "平台不支持用密码换 cookie，请从浏览器 devtools 复制 cookie 后用 cj_set_cookie。",
                    detail={"body_keys": sorted(body.keys()) if isinstance(body, dict) else None},
                )
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(1.5 + attempt)
        raise AuthError(f"登录失败: {last}")

    def verify(self, cookie: str) -> dict[str, Any]:
        """用 /api/me/overview 验证 cookie 是否有效."""
        try:
            r = self.http.get("/api/me/overview", cookie=cookie, retries=1)
        except AuthError:
            raise
        except Exception as e:  # noqa: BLE001
            raise AuthError(f"cookie 验证失败: {e}") from e
        b = r.body or {}
        prof = b.get("profile") or {}
        if not prof.get("_id"):
            raise AuthError("cookie 无效（无 profile）", detail=str(b)[:200])
        return {
            "uid": prof.get("_id"),
            "ID": prof.get("ID"),
            "nickname": prof.get("nickname"),
            "stats": b.get("stats") or {},
        }


def _extract_cookie(headers: dict[str, str]) -> str:
    for k, v in (headers or {}).items():
        if k.lower() == "set-cookie" and "cannjudge_auth=" in v:
            for part in v.split(";"):
                part = part.strip()
                if part.startswith("cannjudge_auth="):
                    return part.split("=", 1)[1]
    return ""


def _cookie_from_body(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    data = body.get("data")
    if isinstance(data, dict):
        for k in ("cookie", "cannjudge_auth", "token", "auth"):
            v = data.get(k)
            if isinstance(v, str) and "." in v:
                return v
    for k in ("cookie", "token"):
        v = body.get(k)
        if isinstance(v, str) and "." in v:
            return v
    return ""
