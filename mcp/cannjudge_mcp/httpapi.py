"""HTTP 接口 —— 给不跑 MCP stdio 的 agent 用.

同时提供两种协议：
  * `/mcp`      —— 标准 MCP streamable-http（真正的 MCP，agy/pi 用 MCP 客户端连）
  * `/rpc`      —— JSON-RPC 2.0 薄封装（工具名/参数与 MCP 完全一致）
  * `/tools`    —— 列工具
  * `/tools/{name}` —— 直接 REST 调用，body 就是参数 JSON
  * `/health`   —— 存活探针

这样 agy 和 pi 用哪种方式都能接：
  能起 MCP 客户端的 → 连 /mcp
  只会发 HTTP 的     → 打 /rpc 或 /tools/{name}

启动:
  python -m cannjudge_mcp.httpapi --port 8766
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from . import __version__
from .config import load_config
from .errors import CJError
from .server import Server


class Bridge:
    def __init__(self, cfg_path: str | None = None):
        self.srv = Server(load_config(cfg_path))
        self.mcp = self.srv.mcp
        self._tools: dict[str, Any] = {}
        self.started = time.time()

    async def refresh_tools(self) -> None:
        tools = await self.mcp.list_tools()
        self._tools = {t.name: t for t in tools}

    async def call(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        if not self._tools:
            await self.refresh_tools()
        if name not in self._tools:
            return {"ok": False, "error": {"code": "NO_TOOL",
                                           "message": f"未知工具 {name}",
                                           "available": sorted(self._tools)}}
        try:
            r = await self.mcp.call_tool(name, args or {})
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": {"code": "CALL_FAILED",
                                           "message": f"{type(e).__name__}: {e}"}}
        sc = getattr(r, "structured_content", None)
        if sc is not None:
            return sc
        txt = []
        for c in getattr(r, "content", []) or []:
            t = getattr(c, "text", None)
            if t:
                txt.append(t)
        joined = "\n".join(txt)
        try:
            return json.loads(joined)
        except Exception:  # noqa: BLE001
            return {"ok": True, "text": joined}


# ---------------------------------------------------------------- 路由


def build_app(cfg_path: str | None = None) -> Starlette:
    bridge = Bridge(cfg_path)

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "service": "cannjudge-mcp",
            "version": __version__,
            "uptime_s": round(time.time() - bridge.started, 1),
            "lanes": bridge.srv.lm.names(),
            "default_lane": bridge.srv.cfg.default_lane,
        })

    async def tools(_: Request) -> JSONResponse:
        if not bridge._tools:  # noqa: SLF001
            await bridge.refresh_tools()
        out = []
        for t in bridge._tools.values():  # noqa: SLF001
            out.append({
                "name": t.name,
                "description": t.description or "",
                "input_schema": getattr(t, "inputSchema", None)
                or getattr(t, "input_schema", None),
            })
        return JSONResponse({"ok": True, "count": len(out), "tools": out})

    async def rpc(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(_err(None, -32700, "parse error"), status_code=400)

        if isinstance(body, list):
            out = [await _one(b) for b in body]
            return JSONResponse(out)

        return JSONResponse(await _one(body))

    async def _one(req: dict[str, Any]) -> dict[str, Any]:
        rid = req.get("id")
        method = req.get("method") or ""
        params = req.get("params") or {}
        if method in ("tools/list", "rpc.discover", "list_tools"):
            if not bridge._tools:  # noqa: SLF001
                await bridge.refresh_tools()
            return {
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [
                    {"name": t.name, "description": t.description or ""}
                    for t in bridge._tools.values()  # noqa: SLF001
                ]},
            }
        if method in ("tools/call", "call"):
            name = params.get("name") or params.get("tool") or ""
            args = params.get("arguments") or params.get("args") or {}
            res = await bridge.call(name, args)
            return {"jsonrpc": "2.0", "id": rid, "result": res}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}
        return _err(rid, -32601, f"unknown method '{method}'")

    async def tool_direct(request: Request) -> Response:
        name = request.path_params["name"]
        try:
            args = await request.json() if await _has_body(request) else {}
        except Exception:  # noqa: BLE001
            args = {}
        args.update(dict(request.query_params))
        return JSONResponse(await bridge.call(name, args))

    async def index(_: Request) -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "service": "cannjudge-mcp",
            "version": __version__,
            "endpoints": {
                "/mcp": "MCP streamable-http（标准 MCP 客户端）",
                "/rpc": "JSON-RPC 2.0（method: tools/list | tools/call | ping）",
                "/tools": "列出工具",
                "/tools/{name}": "直接调用，body=参数 JSON",
                "/health": "存活探针",
            },
            "lanes": bridge.srv.lm.names(),
        })

    mcp_app = bridge.mcp.streamable_http_app(streamable_http_path="/mcp")

    routes = [
        Route("/", index),
        Route("/health", health),
        Route("/tools", tools),
        Route("/tools/{name}", tool_direct, methods=["POST", "GET"]),
        Route("/rpc", rpc, methods=["POST"]),
        # 标准 MCP 端点放最后：前面精确路由先匹配，其余落到 MCP app
        Mount("/", app=mcp_app),
    ]

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        """必须把 MCP app 的 lifespan 一起跑起来，否则 session_manager 的
        task group 未初始化，/mcp 会抛 'Task group is not initialized'."""
        await bridge.refresh_tools()
        async with mcp_app.router.lifespan_context(mcp_app):
            yield

    return Starlette(routes=routes, lifespan=lifespan)


def _err(rid: Any, code: int, msg: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}


async def _has_body(request: Request) -> bool:
    try:
        n = int(request.headers.get("content-length") or 0)
    except (TypeError, ValueError):
        n = 0
    return n > 0


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="cannjudge-http")
    ap.add_argument("--config", default=os.environ.get("CJ_CONFIG", ""))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--log-level", default="info")
    a = ap.parse_args()

    app = build_app(a.config or None)
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)


if __name__ == "__main__":
    main()
