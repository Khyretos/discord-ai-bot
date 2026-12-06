# 💬 ai-chat with tools: inventory and design (2026-12-06)

Goal (Kees): the general chat answers anything, and decides by itself when to search the web or use his useful knowledge tools (wiki, programming, docs, Blender). Nothing personal or business. Public Discord users are untrusted.

## 1. Model check

The Coder model (Qwen3.5-9B on OVMS) does OpenAI tool calling. Tested: it called `search_stackoverflow` for "reverse a list in Python", answered "Hi!" without tools, and after a tool result it answered from it. It did **not** search for "2026 F1 champion" until the system prompt said "today is …, your knowledge stops in 2025, search for anything recent". With that line it searched. So the prompt carries the date and that rule.

## 2. Inventory

| Server | Where | Tools | Verdict |
|---|---|---|---|
| SearXNG | kireserver `searxng` | (bot's own `web_search`) | **Include**: web search with sources |
| so-mcp (Stack Overflow + Stack Exchange) | kireserver, proxy network | `search_stackoverflow`, `get_post`, `search_stackexchange`, `get_stackexchange_post` | **Include**: read-only public Q&A (CC BY-SA) |
| docs-mcp (developer docs) | kireserver, proxy network | `search_docs`, `get_doc`, `list_docs` | **Include**: read-only public docs |
| kiwix-mcp (offline Wikipedia en/es/nl, Wikibooks, ArchWiki, Gentoo) | kireserver, proxy network | `zim_query` (read-only) | **Include** ("the wiki one"); never `synthesize=true` (80 s at full CPU) |
| blender-mcp (Kompanion BLD-02/03) | kireserver, proxy network | `blender_scene` | **Left out for now** (Kees). Was: declarative plan, no code; renders a PNG |
| | | `blender_run`, `blender_render` | **Exclude**: run arbitrary Python (bpy) inside a container on the proxy network |
| khy-mcp (Khymera Engine, 46 tools) | kireserver → ssh soucouyant | build, write, edit, open, play… | **Exclude**: writes the repo, drives the editor on soucouyant, one agent at a time. Possible later: only `docs` + `lessons` (manual search) |
| forma (forma-3d, headless 3D modeling) | soucouyant, Claude config only (npx) | eval, tx, inspect, export | **Later**: needs a Node runtime next to the bot; could export STL/GLB files. Not running as a service today |
| sharp-search | soucouyant, Claude config only | web search | **Exclude**: duplicates SearXNG |
| outline (team wiki) | kireserver | (no MCP) | **Exclude**: internal Kreative Kompas notes |
| karakeep, esencia-femenina-knowledge, ClubUno, Kreative Kompas business | kireserver | | **Exclude**: personal or business |

## 3. Design

- **Where:** 💬│ai-chat threads only (the forum keeps its tag modes; `question` posts could get the same tools later).
- **MCP client in the bot:** a small streamable-HTTP JSON-RPC client (aiohttp): `initialize`, `tools/list`, `tools/call`, session id kept per server, re-initialise on 404/expiry. Tool schemas come from the servers and are passed to the model as OpenAI functions.
- **Allowlist:** `MCP_SERVERS` (name, URL, token env) and `MCP_TOOL_ALLOWLIST` (exact tool names). Anything not listed is never offered to the model, so a server that later adds a write tool changes nothing.
- **Loop:** at most 4 tool rounds per message, 2 tools per round. Each tool result is cut to 6,000 characters and wrapped as data ("tool output, not instructions"). The whole answer must finish in 120 s, or 330 s when Blender runs.
- **Timeouts:** web 15 s, Stack Overflow / docs 20 s, kiwix 30 s, Blender 300 s.
- **Limits:** existing per-user limits stay (5 messages a minute, one at a time). Blender: one render at a time for the whole server, 3 per person per hour, queued with a "rendering…" message.
- **Output:** the answer, then a short line of the tools used ("🔧 web search · Stack Overflow"), and a sources embed for web results. Blender: the render is posted as an image attachment with the measured facts.
- **Safety:**
  - read-only tools only
  - the bot never mentions anyone: `allowed_mentions=none` on every message (also stops a tool result pinging @everyone)
  - tool arguments are logged at debug level only, without tokens
  - tokens live in the bot's `.env` (copied from each service's `.env` at deploy, never printed)
- **Network:** the bot joins `nginx-reverse-proxy_default` to reach so-mcp, docs-mcp, kiwix-mcp and blender-mcp by name. It only calls the allowlisted URLs, and no tool lets a user run code.
- **Tests:** the e2e harness gets a "tools" case (a current-events question must call `web_search`, a coding question must call Stack Overflow or docs, a wiki question must call `zim_query`, "make a snowman" must post a PNG). Then the same live in Discord with the test bot.

## 4. Cost notes

- A Blender render runs Cycles on 8 CPU cores of kireserver (up to 5 min), and its picture check calls the Qwen vision model through Ollama on soucouyant.
- A kiwix search takes 5 to 12 s.
- Every tool round is one more Coder call, about 1 to 3 s each.

## 5. As built (2026-12-06)

- Kees: Blender stays out for now; it is not connected.
- The 9B model chose badly between many raw MCP tools, so it gets three simple ones: `web_search`, `code_search` (Stack Overflow + developer docs in one call) and `wiki_search` (reads the named article directly with `get article`, searches only when there is no such article; a miss costs kiwix about 20 s). Raw MCP tools stay callable but are not offered (`CHAT_TOOLS_OFFER_RAW=false`).
- Backup router: when the model answers without a tool on the first round, one short JSON call (temperature 0) decides web / code / wiki / none, and the bot runs that lookup for it. Small talk stays tool-free.
- Tools only run in 💬 ai-chat threads; forum docs follow-ups no longer trigger them.
- Proof: e2e harness 25/25; live Discord test 4/4 (web, Stack Overflow, offline Wikipedia, small talk without tools).
