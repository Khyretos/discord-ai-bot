# Loquendo AI (discord-ai-bot)

"OpenWebUI inside Discord": chat, character roleplay, web search with sources and document summaries for the Kreative Kompas server, running on Kees's local models (OpenAI-compatible API, OVMS "Coder" by default).

The plan and channel spec are in [docs/ai-chat-plan.md](docs/ai-chat-plan.md).

## Features

| Feature | Where | Flag (default) |
|---|---|---|
| Chat: each message opens a thread, the thread is the conversation | `AI_CHAT_CHANNEL_ID` text channel | `FEATURE_CHAT=true` |
| Chat tools: web search, Stack Overflow + developer docs, offline Wikipedia (read-only MCP, allowlisted) | ai-chat threads only | `FEATURE_CHAT_TOOLS=true`, `MCP_SERVERS`, `MCP_TOOL_ALLOWLIST` |
| `!ask <question>` and `/ask`: opens a ❓ thread and answers with the chat tools; follow-ups continue. Not in admin categories or voice chats. Bot needs View, Send, Read History, Create Public Threads, Send in Threads, Embed, Add Reactions in the channel | any normal text channel | `FEATURE_ASK=true`, `ASK_BLOCKED_CATEGORY_WORDS=admin`, `ASK_BLOCKED_IDS` |
| `/gamefaq question:` or `!gamefaq <question>` (or `!game-faq`): opens a 🎮 thread with paged embeds from the Gaming Bible MCP (IGDB info and cover, guide excerpts with images, cheat codes) plus a web search for gaps, and a written answer with numbered sources. When the game is not in the bible (not in IGDB, or the question names a year or remake the bible doesn't have, like a 2026 remake), it answers from the web instead: it reads the top guide pages, adds pictures from an image search (each credited to its page), says plainly that the game isn't in the bible yet, and lists every page with its published date and fetch date. When the bible has no guide for a game (new or modern games), it searches from several angles: general guides, the game's fan wiki, and sources in the developer's home language (Japanese for Capcom, Chinese for TiMi, ...). It translates those and marks facts from them with the language's flag (🇯🇵 roughly translated). Every page gets the game's cover top right; when IGDB is slow the cover is added to the embed afterwards. In a 🎮 thread, plain follow-ups continue like an `!ask` thread from the stored answer and its sources (the bot elaborates or asks back); `!gamefaq ...` in the thread does a new full lookup; messages that tag other people (and not the bot) or reply to someone else are left alone. Every page shows its credit and dates. Shows a "still working" status while it gathers | any normal text channel (same rules as `!ask`) | `GAMING_BIBLE_URL`, `GAMING_BIBLE_TOKEN`, `FEATURE_GAMEFAQ=true`, `GAMEFAQ_ALLOWED_IDS` |
| Web search with numbered sources (SearXNG or DuckDuckGo); follow-ups keep the topic | forum post tagged `search` | `FEATURE_SEARCH=true` + `SEARCH_PROVIDER` |
| Documents (PDF, DOCX, TXT, MD up to 10 MB) and images to a summary, then questions in the post | forum post tagged `docs` | `FEATURE_DOCS=true`, `FEATURE_VISION=true` |
| Roleplay with PNG character cards; also `conversation` and `question` posts | forum post tagged `role-play` (`FORUM_CHANNEL_ID`) | `FEATURE_ROLEPLAY=true` |
| Image generation (A1111 API, forum tag `image`) | forum | `FEATURE_IMAGE=false` |
| TTS | | `FEATURE_TTS=false` |
| RAG memory, reranker, classifier, emotion and action detectors | needs `WITH_ML=1` image | all `false` |
| Narrator and self-review (extra model calls per reply) | roleplay | `false` |

Limits: one reply in flight per user, `USER_RATE_LIMIT_PER_MIN=5`, `LLM_MAX_CONCURRENT=2` for the whole bot, history trimmed to `LLM_MAX_INPUT_TOKENS=32000`. `AI_ALLOWED_ROLE_IDS` (comma-separated) limits who can use it. Thinking is turned off for Qwen-style models (`LLM_DISABLE_THINKING=true`).

## Discord application

The bot needs its own application (never share a token with another bot, slash commands clash).

1. Developer Portal, Bot tab: Public Bot off, **Message Content Intent on**.
2. Invite with scopes `bot applications.commands` and permissions `326417632320` (view, send, send in threads, create public threads, manage threads, embed links, attach files, read history, add reactions). No Administrator.
3. Give the bot role **Manage Webhooks** on the AI threads forum only (characters post with their own name and avatar).

## Run with Docker (kireserver)

```sh
mkdir -p ~/Docker/Bots/discord-ai-bot/data && cd ~/Docker/Bots/discord-ai-bot
sudo chown 10001:10001 data
# repo in ./src, compose from src/docker-compose.example.yml, secrets in .env (chmod 600)
nice -n 19 docker compose up -d --build
docker compose logs -f discord-ai-bot
```

The container runs as uid 10001 with a read-only root, no capabilities, no host ports, 1 CPU and 1 GB. Data (SQLite, document texts) lives in `./data`. Logs go to stdout. The healthcheck follows a heartbeat the bot writes while it is connected.

Build the optional ML extras with `--build-arg WITH_ML=1` and raise `mem_limit` to 4g.

## Run locally

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example scripts/.env   # fill in DISCORD_TOKEN, OPENAI_API_KEY, OPENAI_API_BASE, OPENAI_MODEL
cd scripts && ../.venv/bin/python bot.py
```

## Live test

`tests/e2e_live.py` drives the real handlers against the real model and search with fake Discord objects (nothing is posted). Run it inside the image; see the file header. `tests/last-e2e-run.log` holds the last run.
