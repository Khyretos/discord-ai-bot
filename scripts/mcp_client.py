"""Minimal MCP client over streamable HTTP (JSON-RPC), for read-only tools.

Only what the bot needs: initialize, tools/list, tools/call. One session per
server; the session is re-created when the server forgets it.
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-03-26"


class MCPError(Exception):
    pass


class MCPClient:
    def __init__(self, name: str, url: str, token: str = "", timeout: float = 30):
        self.name = name
        self.url = url
        self.token = token
        self.timeout = timeout
        self._session_id: Optional[str] = None
        self._http: Optional[aiohttp.ClientSession] = None
        self._ids = 0
        self._lock = asyncio.Lock()

    async def _client(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    async def close(self):
        if self._http and not self._http.closed:
            await self._http.close()

    def _headers(self) -> Dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if self._session_id:
            h["Mcp-Session-Id"] = self._session_id
        return h

    async def _post(self, payload: dict, timeout: float) -> Optional[dict]:
        http = await self._client()
        async with http.post(
            self.url,
            json=payload,
            headers=self._headers(),
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status == 404 and self._session_id:
                raise _SessionExpired()
            if resp.status >= 400:
                text = (await resp.text())[:300]
                raise MCPError(f"{self.name}: HTTP {resp.status} {text}")
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
            raw = await resp.text()
        if not raw.strip():
            return None
        if "data:" in raw and not raw.lstrip().startswith("{"):
            # SSE: keep the last JSON-RPC message
            datas = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
            raw = datas[-1] if datas else "{}"
        msg = json.loads(raw)
        if isinstance(msg, dict) and msg.get("error"):
            raise MCPError(f"{self.name}: {msg['error'].get('message', msg['error'])}")
        return msg

    async def _request(self, method: str, params: dict, timeout: float) -> dict:
        self._ids += 1
        msg = await self._post(
            {"jsonrpc": "2.0", "id": self._ids, "method": method, "params": params},
            timeout,
        )
        return (msg or {}).get("result", {})

    async def _initialize(self):
        self._session_id = None
        await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "loquendo-ai", "version": "1"},
            },
            15,
        )
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, 15)

    async def _call(self, method: str, params: dict, timeout: float) -> dict:
        async with self._lock:
            for attempt in range(2):
                try:
                    if self._session_id is None:
                        await self._initialize()
                    return await self._request(method, params, timeout)
                except _SessionExpired:
                    self._session_id = None
            raise MCPError(f"{self.name}: session could not be re-created")

    async def list_tools(self) -> List[dict]:
        result = await self._call("tools/list", {}, 20)
        return result.get("tools", [])

    async def call_tool(self, name: str, arguments: Dict[str, Any], timeout: float) -> dict:
        """Returns {"text": str, "images": [(mime, base64)], "is_error": bool}."""
        result = await self._call(
            "tools/call", {"name": name, "arguments": arguments}, timeout
        )
        texts, images = [], []
        for part in result.get("content", []) or []:
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image" and part.get("data"):
                images.append((part.get("mimeType", "image/png"), part["data"]))
        if not texts and result.get("structuredContent") is not None:
            texts.append(json.dumps(result["structuredContent"])[:20000])
        return {
            "text": "\n".join(texts),
            "images": images,
            "is_error": bool(result.get("isError")),
        }


class _SessionExpired(Exception):
    pass
