"""Tools for the general chat: web search plus allowlisted read-only MCP tools.

Configuration (env):
  MCP_SERVERS         name=url|TOKEN_ENV;name=url|TOKEN_ENV
  MCP_TOOL_ALLOWLIST  comma-separated exact tool names offered to the model
  BLENDER_PER_USER_PER_HOUR (3)

Every tool is read-only. A tool that is not on the allowlist is never offered,
so a server that later adds a write tool changes nothing here.
"""

import asyncio
import base64
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from mcp_client import MCPClient, MCPError

logger = logging.getLogger(__name__)

RESULT_MAX_CHARS = 6000

# Offline wikis on kiwix-mcp, by source and language.
WIKI_FILES = {
    ("wikipedia", "en"): "/data/wikipedia_en_all_nopic_2026-06.zim",
    ("wikipedia", "es"): "/data/wikipedia_es_all_nopic_2026-08.zim",
    ("wikipedia", "nl"): "/data/wikipedia_nl_all_nopic_2026-04.zim",
    ("wikibooks", "en"): "/data/wikibooks_en_all_nopic_2026-04.zim",
    ("wikibooks", "es"): "/data/wikibooks_es_all_nopic_2025-10.zim",
    ("archwiki", "en"): "/data/archlinux_en_all_maxi_2026-07.zim",
    ("gentoo", "en"): "/data/gentoo_en_all_maxi_2026-07.zim",
}

TIMEOUTS = {"web_search": 15, "wiki_search": 30, "blender_scene": 300}
WIKI_TOTAL_SECONDS = 75
DEFAULT_TIMEOUT = 20

FRIENDLY = {
    "web_search": "web search",
    "wiki_search": "offline Wikipedia",
    "code_search": "Stack Overflow & docs",
    "search_stackoverflow": "Stack Overflow",
    "get_post": "Stack Overflow",
    "search_stackexchange": "Stack Exchange",
    "get_stackexchange_post": "Stack Exchange",
    "search_docs": "developer docs",
    "get_doc": "developer docs",
    "list_docs": "developer docs",
    "blender_scene": "Blender",
}

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the internet. Use it for news, recent events, prices, releases, "
            "people, anything that may have changed since 2025, or when unsure."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "search terms"}},
            "required": ["query"],
        },
    },
}

WIKI_SCHEMA = {
    "type": "function",
    "function": {
        "name": "wiki_search",
        "description": (
            "Look something up in the offline encyclopedias: Wikipedia (en, es, nl), "
            "Wikibooks (en, es), ArchWiki and Gentoo Wiki (Linux). Good for facts, "
            "history, science, definitions and how-tos that do not change often."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "the article title, e.g. 'Alan Turing' or 'Photosynthesis'",
                },
                "source": {
                    "type": "string",
                    "enum": ["wikipedia", "wikibooks", "archwiki", "gentoo"],
                },
                "language": {"type": "string", "enum": ["en", "es", "nl"]},
            },
            "required": ["query"],
        },
    },
}


CODE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "code_search",
        "description": (
            "Search programming knowledge: Stack Overflow answers and official "
            "developer documentation (Python, JavaScript, Rust, Java, C++, Linux "
            "commands, game engines and more). Use it for any coding or tech question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "the problem or API in a few words"},
                "where": {"type": "string", "enum": ["both", "stackoverflow", "docs"]},
            },
            "required": ["query"],
        },
    },
}


class ChatTools:
    def __init__(self, web_search=None):
        self.web_search = web_search
        self.clients: Dict[str, MCPClient] = {}
        self.tool_server: Dict[str, str] = {}  # tool name -> server name
        self.schemas: List[dict] = []
        self.allow = {
            t.strip()
            for t in os.getenv("MCP_TOOL_ALLOWLIST", "").split(",")
            if t.strip()
        }
        self.blender_lock = asyncio.Lock()
        self.blender_per_hour = int(os.getenv("BLENDER_PER_USER_PER_HOUR", "3"))
        self._blender_use: Dict[int, List[float]] = {}

    async def setup(self):
        if self.web_search:
            self.schemas.append(WEB_SEARCH_SCHEMA)
        for entry in os.getenv("MCP_SERVERS", "").split(";"):
            entry = entry.strip()
            if not entry or "=" not in entry:
                continue
            name, rest = entry.split("=", 1)
            url, _, token_env = rest.partition("|")
            client = MCPClient(name.strip(), url.strip(), os.getenv(token_env.strip(), ""))
            try:
                tools = await client.list_tools()
            except Exception as e:
                logger.warning(f"MCP server {name} unavailable: {e}")
                continue
            self.clients[name.strip()] = client
            for t in tools:
                tname = t.get("name")
                # Small models pick simple tools more reliably, so Stack Overflow
                # and the docs are offered as one 'code_search' tool.
                if tname in ("search_stackoverflow", "search_docs") and tname in self.allow:
                    self.tool_server[tname] = name.strip()
                    if not any(s["function"]["name"] == "code_search" for s in self.schemas):
                        self.schemas.append(CODE_SCHEMA)
                    continue
                if name.strip() == "kiwix" and tname == "zim_query" and "zim_query" in self.allow:
                    self.tool_server["wiki_search"] = "kiwix"
                    self.schemas.append(WIKI_SCHEMA)
                    continue
                if tname not in self.allow:
                    continue
                # Other allowlisted tools are callable but not offered by default:
                # a 9B model picks far better from three simple tools.
                self.tool_server[tname] = name.strip()
                if os.getenv("CHAT_TOOLS_OFFER_RAW", "false").lower() != "true":
                    continue
                self.schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tname,
                            "description": (t.get("description") or "")[:1500],
                            "parameters": t.get("inputSchema")
                            or {"type": "object", "properties": {}},
                        },
                    }
                )
        logger.info(
            "Chat tools: " + ", ".join(s["function"]["name"] for s in self.schemas)
        )

    def offered(self) -> List[str]:
        return [s["function"]["name"] for s in self.schemas]

    def friendly(self, name: str) -> str:
        return FRIENDLY.get(name, name)

    def _blender_allowed(self, user_id: int) -> bool:
        now = time.time()
        uses = [t for t in self._blender_use.get(user_id, []) if now - t < 3600]
        self._blender_use[user_id] = uses
        if len(uses) >= self.blender_per_hour:
            return False
        uses.append(now)
        return True

    async def run(
        self, name: str, args: Dict[str, Any], user_id: int, notify=None
    ) -> Tuple[str, List[Tuple[str, bytes]], List[dict]]:
        """Run one tool. Returns (text for the model, image files, web results)."""
        timeout = TIMEOUTS.get(name, DEFAULT_TIMEOUT)
        try:
            if name == "web_search":
                if not self.web_search:
                    return "web search is not available", [], []
                results = await asyncio.wait_for(
                    self.web_search.search(str(args.get("query", ""))[:200], num_results=6),
                    timeout,
                )
                text = "\n".join(
                    f"[{i}] {r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})"
                    for i, r in enumerate(results, 1)
                ) or "no results"
                return text, [], results

            server = self.tool_server.get(name)
            if not server:
                return f"unknown tool {name}", [], []
            client = self.clients[server]

            if name == "code_search":
                q = str(args.get("query", ""))[:200]
                where = args.get("where") or "both"
                parts = []
                if where in ("both", "stackoverflow") and "search_stackoverflow" in self.tool_server:
                    c = self.clients[self.tool_server["search_stackoverflow"]]
                    r = await c.call_tool("search_stackoverflow", {"query": q, "limit": 3}, timeout)
                    parts.append("## Stack Overflow\n" + r["text"][:3500])
                if where in ("both", "docs") and "search_docs" in self.tool_server:
                    c = self.clients[self.tool_server["search_docs"]]
                    r = await c.call_tool("search_docs", {"query": q, "limit": 3}, timeout)
                    parts.append("## Developer docs\n" + r["text"][:3500])
                return _cut("\n\n".join(parts) or "code search is not available"), [], []

            if name == "wiki_search":
                source = args.get("source") or "wikipedia"
                lang = args.get("language") or "en"
                path = WIKI_FILES.get((source, lang)) or WIKI_FILES.get((source, "en")) or WIKI_FILES[("wikipedia", "en")]
                topic = " ".join(str(args.get("query", "")).split())[:120]
                return await asyncio.wait_for(
                    self._wiki(client, path, topic, timeout), WIKI_TOTAL_SECONDS
                ), [], []

            if name == "blender_scene":
                if not self._blender_allowed(user_id):
                    return (f"Blender limit reached: {self.blender_per_hour} renders per "
                            "person per hour. Tell the user to try later."), [], []
                if self.blender_lock.locked() and notify:
                    await notify("Another render is running; yours is queued.")
                async with self.blender_lock:
                    if notify:
                        await notify("🎨 Rendering in Blender, this can take a few minutes…")
                    res = await client.call_tool(name, args, timeout)
            else:
                res = await client.call_tool(name, args, timeout)
            files = []
            for i, (mime, data) in enumerate(res["images"][:2]):
                ext = "png" if "png" in mime else "jpg"
                files.append((f"render_{i + 1}.{ext}", base64.b64decode(data)))
            prefix = "TOOL ERROR: " if res["is_error"] else ""
            return _cut(prefix + res["text"]), files, []
        except asyncio.TimeoutError:
            return f"{self.friendly(name)} took too long and was stopped", [], []
        except (MCPError, Exception) as e:
            logger.warning(f"Tool {name} failed: {e}")
            return f"{self.friendly(name)} failed: {str(e)[:200]}", [], []

    async def _wiki(self, client, path, topic, timeout) -> str:
        """The article named by the topic; if there is none, search and read the best hit."""
        async def article(title):
            res = await client.call_tool(
                "zim_query",
                {"query": f"get article {title.replace(' ', '_')}", "zim_file_path": path,
                 "max_content_length": 5000, "synthesize": False},
                timeout,
            )
            text = res["text"]
            found = not res["is_error"] and "not found" not in text[:600].lower()
            return text if found else None

        if topic[:1].islower():
            topic = topic[:1].upper() + topic[1:]
        # A miss costs kiwix ~20 s, so only try a direct read for title-like topics.
        if len(topic.split()) <= 4:
            text = await article(topic)
            if text:
                return _cut(text)
        res = await client.call_tool(
            "zim_query",
            {"query": f"search for {topic}", "zim_file_path": path, "limit": 5,
             "synthesize": False},
            timeout,
        )
        best = _best_title(res["text"], topic)
        if best:
            text = await article(best)
            if text:
                return _cut(text)
        return _cut(res["text"])

    async def close(self):
        for c in self.clients.values():
            await c.close()


def _cut(text: str) -> str:
    text = text or ""
    return text if len(text) <= RESULT_MAX_CHARS else text[:RESULT_MAX_CHARS] + "\n…(cut)"


def _best_title(search_text: str, topic: str) -> Optional[str]:
    """The search hit whose title shares the most words with the topic."""
    want = {w.lower().strip(",.()") for w in topic.split()}
    best, score = None, -1.0
    titles = []
    for line in (search_text or "").splitlines():
        line = line.strip()
        if line.startswith("Path:"):
            titles.append(line.split(":", 1)[1].strip().strip("`"))
    for rank, t in enumerate(titles):
        words = {w.lower().strip(",.()") for w in t.replace("_", " ").split()}
        sc = len(words & want) - 0.3 * len(words - want) - 0.1 * rank
        if sc > score:
            best, score = t, sc
    return best


def _first_title(search_text: str) -> Optional[str]:
    """Pick the first article path/title from a zim search listing."""
    for line in (search_text or "").splitlines():
        line = line.strip()
        for key in ("Path:", "path:", "**Path**:"):
            if key in line:
                return line.split(key, 1)[1].strip().strip("`")
    return None
