"""错误分类.

设计原则：每个错误都带 `billable` 标记 —— 是否消耗配额。
平台实测：白名单 400 / 资格 403 / 冷却 429 / 404 都不计配额（免费）。
其它任何错误都按"可能已扣"处理，宁可重复登录也不静默丢配额。
"""

from __future__ import annotations

from typing import Any


class CJError(Exception):
    """所有错误的基类."""

    code: str = "CJ_ERROR"
    billable: bool = True
    retryable: bool = False

    def __init__(self, message: str, *, detail: Any = None, http_status: int | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.http_status = http_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {
                "code": self.code,
                "message": self.message,
                "billable": self.billable,
                "retryable": self.retryable,
                "http_status": self.http_status,
                "detail": self.detail,
            },
        }


class AuthError(CJError):
    """cookie 失效 / 未登录 / userId 不匹配."""

    code = "AUTH"
    billable = False
    retryable = True


class ValidationError(CJError):
    """文件白名单 / 大小 / 扩展名不合规 —— 免费."""

    code = "VALIDATION"
    billable = False
    retryable = False


class EligibilityError(CJError):
    """无参赛资格（403）—— 免费."""

    code = "ELIGIBILITY"
    billable = False
    retryable = False


class CooldownError(CJError):
    """冷却期内（429 cooldown）—— 免费，按 retry_after 等待即可."""

    code = "COOLDOWN"
    billable = False
    retryable = True

    def __init__(self, message: str, *, retry_after: float = 180.0, **kw):
        super().__init__(message, **kw)
        self.retry_after = float(retry_after)


class QuotaError(CJError):
    """当日配额耗尽（429 daily_limit）—— 未扣，但要等 reset."""

    code = "QUOTA"
    billable = False
    retryable = False

    def __init__(self, message: str, *, used: int | None = None,
                 limit: int | None = None, reset_at: str | None = None, **kw):
        super().__init__(message, **kw)
        self.used = used
        self.limit = limit
        self.reset_at = reset_at


class ThrottleError(CJError):
    """网关层限流（非平台业务 429），等待后重试."""

    code = "THROTTLE"
    billable = False
    retryable = True

    def __init__(self, message: str, *, retry_after: float = 5.0, **kw):
        super().__init__(message, **kw)
        self.retry_after = float(retry_after)


class NetworkError(CJError):
    """连接失败 / 超时 / 非 JSON 响应. 结果未知 —— 按可能已扣处理."""

    code = "NETWORK"
    billable = True
    retryable = True


class ServerError(CJError):
    """平台 5xx. 结果未知."""

    code = "SERVER"
    billable = True
    retryable = True


class NotFoundError(CJError):
    """404 —— 免费."""

    code = "NOT_FOUND"
    billable = False
    retryable = False


class BusyError(CJError):
    """本地状态机拒绝（冷却未到 / 已有在途提交 / lane 锁占用）."""

    code = "BUSY"
    billable = False
    retryable = True


class ConfigError(CJError):
    code = "CONFIG"
    billable = False
    retryable = False


def classify(status: int, body: Any) -> CJError | None:
    """把 HTTP 响应归类错误。返回 None 表示成功。

    平台的错误体有两种形态：
      {"code": 429, "message": "...", "data": {"retry_after_seconds": 180}}
      {"error": {"code": "...", "message": "..."}}
    """
    if status == 200 or status == 201:
        if isinstance(body, dict) and body.get("code") not in (None, 0):
            c = body["code"]
            if c == 429:
                return _429(body)
            return CJError(str(body.get("message") or body), detail=body, http_status=status)
        return None

    if status == 401 or status == 403:
        msg = _msg(body)
        # 403 分两种：资格问题 vs 权限问题
        if "HUAWEI_TEAM" in msg or "eligib" in msg.lower() or "资格" in msg:
            return EligibilityError(msg, detail=body, http_status=status)
        if status == 401:
            return AuthError(msg, detail=body, http_status=status)
        return EligibilityError(msg, detail=body, http_status=status)

    if status == 400 or status == 422:
        return ValidationError(_msg(body), detail=body, http_status=status)

    if status == 404:
        return NotFoundError(_msg(body), detail=body, http_status=status)

    if status == 429:
        return _429(body)

    if 500 <= status < 600:
        return ServerError(_msg(body), detail=body, http_status=status)

    return CJError(_msg(body), detail=body, http_status=status)


def _msg(body: Any) -> str:
    if isinstance(body, dict):
        for k in ("message", "msg", "error", "detail"):
            v = body.get(k)
            if isinstance(v, str) and v:
                return v
            if isinstance(v, dict):
                inner = v.get("message") or v.get("code")
                if inner:
                    return str(inner)
    return str(body)[:400] if body is not None else "(empty body)"


def _429(body: Any) -> CJError:
    """区分业务冷却 / 配额耗尽 / 网关限流."""
    data = {}
    if isinstance(body, dict):
        d = body.get("data")
        if isinstance(d, dict):
            data = d
        elif isinstance(d, (int, float)):
            data = {"retry_after_seconds": d}

    reason = str(body.get("message") or body.get("error") or "").lower()
    ra = data.get("retry_after_seconds")

    if "daily" in reason or "quota" in reason or data.get("reason") == "daily_limit":
        return QuotaError(
            _msg(body),
            used=data.get("used"),
            limit=data.get("limit"),
            reset_at=data.get("reset_at"),
            detail=body,
            http_status=429,
        )
    if ra is not None:
        return CooldownError(_msg(body), retry_after=float(ra), detail=body, http_status=429)
    return ThrottleError(_msg(body), retry_after=5.0, detail=body, http_status=429)
