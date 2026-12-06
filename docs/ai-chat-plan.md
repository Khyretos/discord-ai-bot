# Loquendo AI bot: AI CHAT plan (2026-12-06)

Goal: "OpenWebUI inside Discord" for Kees's friends. Ship what works today (chat, roleplay, web search, document summaries). Everything else stays in the code behind flags that default to **off**.

Nothing in this plan has been committed or deployed. It waits on three answers from Kees: commit his WIP, a Discord app of its own, image generation.

## 1. What I found in the code

| # | Finding | Where | Fix |
|---|---|---|---|
| 1 | Dockerfile copies only `bot.py` and `pagination.py`, runs as root on python:3.9, and `ENV X = ${X}` bakes the literal text into the image | `Dockerfile` | New hardened Dockerfile (section 4) |
| 2 | `requirements.txt` lists `tempfile` (stdlib, not a pip package) and `docx` (an old package that breaks `python-docx`) | `requirements.txt` | Drop both; split core vs ML extras |
| 3 | Heavy ML stack (torch, transformers, sentence-transformers, chromadb, gradio) is always installed, even when its flags are off | `requirements.txt` | `requirements-ml.txt`, only with build arg `WITH_ML=1` |
| 4 | No `chat_template_kwargs: {"enable_thinking": false}`, so Qwen3.5 on OVMS spends tokens thinking | `openai_client.py` | Send it by default (env `LLM_DISABLE_THINKING=true`) |
| 5 | No token budget on history; the OVMS size guard answers 413 above ~98k tokens | `process_conversation_message`, `answer_question_in_thread` | Trim history to `LLM_MAX_INPUT_TOKENS` (default 32000), oldest first, keep system prompt |
| 6 | Document download uses blocking `requests.get` inside the event loop, with no size limit; PyPDF2 is deprecated; `.doc` is claimed but python-docx can't read it | `extract_text_from_attachment` | `attachment.read()` (async), 10 MB cap, `pypdf`, drop `.doc`, add `.md` |
| 7 | Only one channel is routed (`FORUM_CHANNEL_ID`, by forum tag). New text channels need routing by channel id | `on_message`, `on_thread_create` | Env ids per channel (section 3) |
| 8 | Gradio settings UI listens on `0.0.0.0:7861` with no login | `settings_ui.py` | Off by default; if on, bind 127.0.0.1 behind NPM + auth |
| 9 | Self-review and narrator default on: each adds an extra model call per reply | flags in `bot.py` | Default off; roleplay can turn the narrator on |
| 10 | Untracked junk in the tree: `bot.log`, `conversations.db`, card PNGs, `all_changes.txt`, `test.txt` | repo root | Add to `.gitignore`, never commit |
| 11 | Legacy files: `main.py`, `launcher.py`, `discusion.py`, `test.py`, `ai_requester.py` (text-generation-webui stub) | `scripts/` | Leave untouched until Kees says; not copied into the image |

## 2. Features and flags

| Feature | Backend | Flag (default) |
|---|---|---|
| Chat | OVMS "Coder" (`https://ovms.kreative-kompas.com/v3`) | `FEATURE_CHAT=true` |
| Roleplay forum (PNG character cards, webhooks with character avatar) | OVMS | `FEATURE_ROLEPLAY=true` |
| Web search with sources | SearXNG `http://searxng:8080` (local) | `FEATURE_SEARCH=true`, `SEARCH_PROVIDER=searxng` |
| Document drop to summary | OVMS + pypdf / python-docx | `FEATURE_DOCS=true` |
| Image generation | A1111 API (ComfyUI is stopped, speaks another API) | `FEATURE_IMAGE=false` |
| TTS | none found | `FEATURE_TTS=false` |
| RAG memory (chromadb + embedder) | CPU torch | `ENABLE_EMBEDDER=false` |
| Reranker, emotion, action detector, classifier | CPU models | all `false` |
| Self-review, narrator | extra OVMS calls | `false` |
| Settings UI (gradio) | | `SETTINGS_UI=false` |

Abuse limits (new, small): one reply in flight per user, at most 2 generations at once for the whole bot (the A770 is shared), 5 requests per user per minute, optional `AI_ALLOWED_ROLE_IDS`.

## 3. 🤖 AI CHAT channels (spec for the restructure thread)

Category **🤖 AI CHAT**, placed after 💬 KOMUNIDAD.

| Channel | Type | How it works | Env |
|---|---|---|---|
| 💬│ai-chat | text | Each new message opens a thread "💬 <first words>"; the thread is the chat history, like an OpenWebUI chat. Replies only inside threads | `AI_CHAT_CHANNEL_ID` |
| 🔎│ai-search | text | Each message opens a thread; bot searches SearXNG, answers with numbered citations and a sources embed. Follow-ups in the thread search again | `AI_SEARCH_CHANNEL_ID` |
| 📄│ai-docs | text | Drop PDF / DOCX / TXT / MD (≤10 MB). Bot opens a thread with bullet points; questions in the thread are answered from the document | `AI_DOCS_CHANNEL_ID` |
| 🎭│ai-roleplay | forum | The existing forum `🤖│ai-chat` (id 1477673647689699408), **moved and renamed, not recreated**, so its threads stay. Tags: `conversation`, `role-play`, `question`; `image` kept but hidden in the guidelines while image gen is off | `FORUM_CHANNEL_ID` |

- Header image: `kk-discord/assets/03_cabeceras_canales/ai-chat` pinned as the first message of 💬│ai-chat.
- Channel topics (short, bilingual):
  - ai-chat: "Habla con la IA. Cada mensaje abre un hilo. / Talk to the AI. Each message opens a thread."
  - ai-search: "Pregunta y la IA busca en la web, con fuentes. / Ask, and the AI searches the web with sources."
  - ai-docs: "Suelta un PDF/DOCX/TXT y recibe un resumen. / Drop a PDF/DOCX/TXT and get a summary."
  - ai-roleplay: "Roleplay con personajes (tarjeta PNG). / Character roleplay (PNG card)."
- Slowmode 5 s on the three text channels (thread replies are not slowed).
- Everyone: view, send, create public threads, send in threads, attach files (ai-docs, ai-roleplay), read history.
- Bot role (own app, no Administrator): view, send, send in threads, create public threads, manage threads, embed links, attach files, read history, add reactions; **manage webhooks only on 🎭│ai-roleplay** (character avatars).
- Bot intents: guilds, guild messages, **message content** (privileged, toggle in the developer portal). No members or presence.
- `🤖│bot-testing` in 💻 Admin stays the test channel.

## 4. Hardened container

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm@sha256:<pin at build time> AS build
ARG WITH_ML=0
WORKDIR /src
COPY requirements.txt requirements-ml.txt ./
RUN python -m venv /venv \
 && /venv/bin/pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then /venv/bin/pip install --no-cache-dir -r requirements-ml.txt; fi
# tiktoken downloads its encoding on first use; fetch it now, the runtime is read-only
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN /venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM python:3.13-slim-bookworm@sha256:<same pin>
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin bot
COPY --from=build /venv /venv
COPY --from=build /opt/tiktoken /opt/tiktoken
COPY scripts/bot.py scripts/pagination.py scripts/prompts.py scripts/openai_client.py \
     scripts/web_search.py scripts/character_parser.py scripts/conversation_store.py \
     scripts/model_styles.py scripts/chat_logger.py scripts/image_gen.py \
     scripts/rag_engine.py scripts/reranker.py scripts/classifier.py \
     scripts/memory_manager.py scripts/emotion_detector.py scripts/action_detector.py \
     scripts/tts_client.py /app/
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken HOME=/tmp
WORKDIR /app
USER 10001
HEALTHCHECK --interval=60s --timeout=5s --start-period=60s \
  CMD python -c "import os,time,sys; sys.exit(0 if time.time()-os.path.getmtime('/tmp/heartbeat')<120 else 1)"
CMD ["python", "bot.py"]
```

(The bot touches `/tmp/heartbeat` every 30 s from a task that also checks `bot.is_ready()`.)

`requirements.txt` (core): discord.py, aiohttp, python-dotenv, tiktoken, Pillow, pypdf, python-docx, ddgs, colorlog, all pinned with `==`.
`requirements-ml.txt`: chromadb, sentence-transformers, transformers, torch (CPU index), nltk, sentencepiece, protobuf, gradio.
The ML modules are imported lazily, only when their flag is on.

Compose, on kireserver at `~/Docker/Bots/discord-ai-bot/` with its README:

```yaml
services:
  discord-ai-bot:
    build: ./src
    image: kompas/discord-ai-bot:local
    container_name: discord-ai-bot
    restart: unless-stopped
    env_file: .env            # DISCORD_TOKEN, OPENAI_API_KEY; mode 600, never committed
    environment:
      OPENAI_API_BASE: https://ovms.kreative-kompas.com/v3
      OPENAI_MODEL: Coder
      SEARCH_PROVIDER: searxng
      SEARCH_API_BASE: http://searxng:8080
      CONVERSATION_DB_PATH: /data/conversations.db
      CHROMA_PERSIST_DIR: /data/chroma
      MEMORY_PERSIST_DIR: /data/memory
      FEATURE_IMAGE: "false"
      FEATURE_TTS: "false"
      ENABLE_EMBEDDER: "false"
      SETTINGS_UI: "false"
    user: "10001:10001"
    read_only: true
    tmpfs: ["/tmp:size=64m,mode=1777"]
    volumes: ["./data:/data"]
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    mem_limit: 1g             # 4g if WITH_ML=1
    cpus: 1.0
    pids_limit: 128
    logging: {driver: json-file, options: {max-size: 10m, max-file: "3"}}
    networks: [default, searxng]
networks:
  searxng:
    external: true
    name: searxng-docker_searxng
```

- No host ports. `default` gives egress to Discord and the OVMS endpoint.
- Option to check later: join `ovms-backend` and call `ovms-queue` directly instead of going out through NPM (port to be verified).
- Build goes through `kk-build submit --name "discord-ai-bot: image" -- ...`.
- Deploy: back up `~/Docker/Bots/discord-ai-bot`, git bundle to `~/Docker/_scratch`, fast-forward, `nice -n 19 docker compose up -d --build --no-deps discord-ai-bot`.

## 5. Order of work after Kees answers

1. Kees says commit: commit his WIP as-is on `main` locally (no rewrite), create Forgejo `khyretos/discord-ai-bot`, push, set GitHub as push mirror.
2. Branch `claude/ai-chat-hardening`: fixes 1 to 10, flags, channel routing, Dockerfile, compose example, README. PR on Forgejo.
3. Kees makes the Discord app (or says I should guide him): token goes straight into kireserver `.env`, never into chat.
4. Restructure thread creates the 🤖 AI CHAT channels from section 3 and sends me the ids.
5. Build via kk-build, deploy on kireserver, test each feature in 🤖│bot-testing then in the real channels, with screenshots.
