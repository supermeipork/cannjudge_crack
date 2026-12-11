"""HTTP 层：统一超时、重试、错误归类.

关键原则：
  * 4xx 不重试（除 429）
  * 429 按 retry_after 精确等待
  * 5xx / 网络错误指数退避重试
  * 每次尝试计数，回传给上层做观测
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any

import urllib.error
import urllib.request

from .errors import (
    CJError,
    NetworkError,
    ServerError,
    ThrottleError,
    CooldownError,
    classify,
)


@dataclass
class Response:
    status: int
    body: Any
    headers: dict[str, str]
    elapsed: float
    attempts: int


class HttpClient:
    """urllib 实现（不引入第三方依赖，便于在任何 agent 环境里跑）."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        connect_timeout: float = 15.0,
        max_retries: int = 3,
        verify_tls: bool = True,
        user_agent: str = "cannjudge-mcp/1.0",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.max_retries = max_retries
        self.user_agent = user_agent
        self._ssl_ctx = _ssl_ctx(verify_tls)

    # ---------------------------------------------------------- 主入口

    def request(
        self,
        method: str,
        path: str,
        *,
        cookie: str | None = None,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retries: int | None = None,
        allow_429_retry: bool = True,
        max_429_waits: int = 1,
        max_429_wait_seconds: float = 8.0,
    ) -> Response:
        url = path if path.startswith("http") else self.base_url + path
        n_retry = self.max_retries if retries is None else retries
        tmo = timeout or self.timeout

        data = None
        hdrs = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            hdrs["Content-Type"] = "application/json;charset=UTF-8"
        if cookie:
            hdrs["Cookie"] = f"cannjudge_auth={cookie}"
        if headers:
            hdrs.update(headers)

        attempt = 0
        waits_429 = 0
        last_err: CJError | None = None

        while attempt <= n_retry:
            attempt += 1
            t0 = time.time()
            req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
            try:
                with urllib.request.urlopen(req, timeout=tmo, context=self._ssl_ctx) as resp:
                    raw = resp.read()
                    elapsed = time.time() - t0
                    body = _parse(raw)
                    err = classify(resp.status, body)
                    if err is None:
                        return Response(resp.status, body, dict(resp.headers), elapsed, attempt)
                    last_err = err
            except urllib.error.HTTPError as e:
                elapsed = time.time() - t0
                raw = b""
                try:
                    raw = e.read()
                except Exception:  # noqa: BLE001
                    pass
                body = _parse(raw)
                last_err = classify(e.code, body)
                hdrs_out = dict(e.headers or {})
                if last_err is None:
                    return Response(e.code, body, hdrs_out, elapsed, attempt)
                # 429：只对"短冷却"自动重试。
                # 平台冷却实测 180s —— 在这里沉睡会让调用方超时，
                # 不如立刻把 retry_after 抛给上层由它决定。
                if isinstance(last_err, (CooldownError, ThrottleError)) and allow_429_retry:
                    w = float(getattr(last_err, "retry_after", 5.0))
                    if w <= max_429_wait_seconds and waits_429 < max_429_waits:
                        waits_429 += 1
                        time.sleep(max(0.2, w))
                        continue
                if isinstance(last_err, ServerError) and attempt <= n_retry:
                    time.sleep(_backoff(attempt))
                    continue
                raise last_err
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                elapsed = time.time() - t0
                last_err = NetworkError(f"{type(e).__name__}: {e}")
                if attempt <= n_retry:
                    time.sleep(_backoff(attempt))
                    continue
                raise last_err from e

            # 走到这里说明 get 到了但 classify 报错
            assert last_err is not None
            if last_err.retryable and attempt <= n_retry:
                if isinstance(last_err, (CooldownError, ThrottleError)):
                    w = float(getattr(last_err, "retry_after", 5.0))
                    if allow_429_retry and w <= max_429_wait_seconds and waits_429 < max_429_waits:
                        waits_429 += 1
                        time.sleep(max(0.2, w))
                        continue
                else:
                    time.sleep(_backoff(attempt))
                    continue
            raise last_err

        raise last_err or CJError("request failed")

    # ---------------------------------------------------------- 便捷方法

    def get(self, path: str, *, cookie: str | None = None, **kw) -> Response:
        return self.request("GET", path, cookie=cookie, **kw)

    def post(self, path: str, *, cookie: str | None = None, json_body: Any = None, **kw) -> Response:
        return self.request("POST", path, cookie=cookie, json_body=json_body, **kw)


# ---------------------------------------------------------------- helper


def _parse(raw: bytes) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        txt = raw.decode("utf-8", "replace")
        return {"_raw": txt[:4000], "_len": len(raw)}


def _backoff(attempt: int) -> float:
    base = min(30.0, 1.5 ** attempt)
    return base + random.uniform(0, 0.7)


def _ssl_ctx(verify: bool):
    import ssl

    if verify:
        return ssl.create_default_context()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx
