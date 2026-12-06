# Loquendo AI (discord-ai-bot)

"OpenWebUI inside Discord": chat, character roleplay, web search with sources and document summaries for the Kreative Kompas server, running on Kees's local models (OpenAI-compatible API, OVMS "Coder" by default).

The plan and channel spec are in [docs/ai-chat-plan.md](docs/ai-chat-plan.md).

## Features

| Feature | Where | Flag (default) |
|---|---|---|
| Chat: each message opens a thread, the thread is the conversation | `AI_CHAT_CHANNEL_ID` text channel | `FEATURE_CHAT=true` |
| Web search with numbered sources (SearXNG or DuckDuckGo) | `AI_SEARCH_CHANNEL_ID` text channel | `FEATURE_SEARCH=true` + `SEARCH_PROVIDER` |
| Document drop (PDF, DOCX, TXT, MD up to 10 MB) to bullet summary, then questions in the thread | `AI_DOCS_CHANNEL_ID` text channel | `FEATURE_DOCS=true` |
| Roleplay forum with PNG character cards; tags `conversation`, `role-play`, `question` | `FORUM_CHANNEL_ID` forum | `FEATURE_ROLEPLAY=true` |
| Image generation (A1111 API, forum tag `image`) | forum | `FEATURE_IMAGE=false` |
| TTS | | `FEATURE_TTS=false` |
| RAG memory, reranker, classifier, emotion and action detectors | needs `WITH_ML=1` image | all `false` |
| Narrator and self-review (extra model calls per reply) | roleplay | `false` |

Limits: one reply in flight per user, `USER_RATE_LIMIT_PER_MIN=5`, `LLM_MAX_CONCURRENT=2` for the whole bot, history trimmed to `LLM_MAX_INPUT_TOKENS=32000`. `AI_ALLOWED_ROLE_IDS` (comma-separated) limits who can use it. Thinking is turned off for Qwen-style models (`LLM_DISABLE_THINKING=true`).

## Discord application

The bot needs its own application (never share a token with another bot, slash commands clash).

1. Developer Portal, Bot tab: Public Bot off, **Message Content Intent on**.
2. Invite with scopes `bot applications.commands` and permissions `326417632320` (view, send, send in threads, create public threads, manage threads, embed links, attach files, read history, add reactions). No Administrator.
3. Give the bot role **Manage Webhooks** on the roleplay forum only (characters post with their own name and avatar).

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
