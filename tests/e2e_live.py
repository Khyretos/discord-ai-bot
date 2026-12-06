"""End-to-end test of the bot's real handlers against the real backends.

Runs inside the bot image (code in /app) with the live OVMS and SearXNG,
but with fake Discord objects that record what the bot would send, and a
throwaway database. Nothing is posted to Discord.

    docker run --rm --env-file .env -e ... -v ./tests:/e2e:ro \
        --network ... kompas/discord-ai-bot:<tag> python /e2e/e2e_live.py /e2e/fixtures
"""

import asyncio
import itertools
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

FIXTURES = sys.argv[1] if len(sys.argv) > 1 else "/e2e/fixtures"
os.environ.setdefault("CONVERSATION_DB_PATH", tempfile.mkdtemp() + "/conv.db")
os.environ["DOCS_DIR"] = tempfile.mkdtemp()
os.environ["AI_CHAT_CHANNEL_ID"] = "9001"
os.environ["FORUM_CHANNEL_ID"] = "9004"
os.environ["USER_RATE_LIMIT_PER_MIN"] = "100"
sys.path.insert(0, "/app")

import discord  # noqa: E402

import bot  # noqa: E402
from conversation_store import ConversationStore  # noqa: E402
from openai_client import OpenAIClient  # noqa: E402
from web_search import WebSearch  # noqa: E402

_ids = itertools.count(1_000_000)
SENT = []  # (where, text) for every message the bot would post


def embed_text(e):
    if not e:
        return ""
    parts = [e.title or "", e.description or ""]
    parts += [f"{f.name}: {f.value}" for f in e.fields]
    return " | ".join(p for p in parts if p)


class Avatar:
    url = "https://cdn.example/avatar.png"


class User:
    def __init__(self, name):
        self.id = next(_ids)
        self.display_name = name
        self.name = name
        self.bot = False
        self.roles = []
        self.display_avatar = Avatar()
        self.mention = f"<@{self.id}>"


class Attachment:
    def __init__(self, path):
        self.id = next(_ids)
        self.filename = os.path.basename(path)
        with open(path, "rb") as f:
            self._data = f.read()
        self.size = len(self._data)
        self.url = f"https://cdn.example/{self.filename}"

    async def read(self):
        return self._data


class Typing:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class Sender:
    label = "?"

    async def send(self, content=None, *, embed=None, embeds=None, files=None, **kw):
        text = content or ""
        for e in ([embed] if embed else []) + list(embeds or []):
            text += ("\n" if text else "") + "[embed] " + embed_text(e)
        SENT.append((self.label, text))
        return Message(self, User("bot"), text)

    def typing(self):
        return Typing()


class Webhook:
    def __init__(self, label):
        self.label = label

    async def send(self, content=None, *, username=None, embed=None, embeds=None, **kw):
        text = content or ""
        for e in ([embed] if embed else []) + list(embeds or []):
            text += ("\n" if text else "") + "[embed] " + embed_text(e)
        SENT.append((f"{self.label} as {username}", text))


class Channel(Sender):
    def __init__(self, cid, name):
        self.id = cid
        self.name = name
        self.label = name

    async def webhooks(self):
        return []  # no webhook of ours yet: the bot creates one

    async def create_webhook(self, name=None, **kw):
        return Webhook(self.label)


class TextChan(discord.TextChannel, Sender):
    """A normal text channel (isinstance TextChannel) in a category."""

    def __init__(self, cid, name, category):
        self.id = cid
        self.name = name
        self.label = name
        self._cat = type("Cat", (), {"name": category, "id": cid + 1})()

    @property
    def category(self):
        return self._cat

    @property
    def category_id(self):
        return self._cat.id


class Thread(discord.Thread, Sender):
    """A discord.Thread subclass so isinstance checks in the bot pass."""

    def __init__(self, parent, name, tags=()):
        self.id = next(_ids)
        self.name = name
        self.parent_id = parent.id
        self._parent = parent
        self._tags = [type("Tag", (), {"name": t})() for t in tags]
        self.label = f"{parent.name} > {name}"
        self._starter = None
        self.owner_id = BOT_ID

    @property
    def parent(self):
        return self._parent

    @property
    def applied_tags(self):
        return self._tags

    async def fetch_message(self, mid):
        return self._starter

    def typing(self):
        return Typing()

    async def send(self, *a, **kw):
        return await Sender.send(self, *a, **kw)


class Message:
    def __init__(self, channel, author, content="", attachments=()):
        self.id = next(_ids)
        self.channel = channel
        self.author = author
        self.content = content
        self.attachments = list(attachments)
        self.created_at = datetime.now(timezone.utc)
        self.type = discord.MessageType.default
        self.webhook_id = None
        self.thread = None

    async def reply(self, content=None, *, embed=None, **kw):
        SENT.append((f"{self.channel.label} (reply)", (content or "") + embed_text(embed)))

    async def add_reaction(self, emoji):
        SENT.append((self.channel.label, f"(reaction {emoji})"))

    async def create_thread(self, name, **kw):
        self.thread = Thread(self.channel, name)
        return self.thread


BOT_ID = 4242


def since(n):
    return SENT[n:]


def show(title, items):
    print(f"\n----- {title}")
    for where, text in items:
        t = text.replace("\n", " ⏎ ")
        print(f"  [{where}] {t[:700]}{'…' if len(t) > 700 else ''}")


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(f"  {'PASS' if ok else 'FAIL'}: {name} {detail}")


def joined(items):
    return "\n".join(t for _, t in items).lower()


async def setup():
    bot.openai_client = OpenAIClient(
        os.environ["OPENAI_API_BASE"], os.environ["OPENAI_API_KEY"],
        os.environ.get("OPENAI_MODEL", "Coder"), timeout=180,
    )
    bot.web_search = WebSearch("searxng", None, os.environ["SEARCH_API_BASE"])
    bot.conv_store = ConversationStore(db_path=os.environ["CONVERSATION_DB_PATH"])
    bot.conv_store.ensure_default_topic_params()
    bot.conv_store.set_generation_params(
        "global", None, {"temperature": 0.7, "top_p": 0.9, "max_tokens": 1024}
    )
    bot.load_prompts()
    bot.build_channel_modes()
    if os.getenv("MCP_SERVERS"):
        from chat_tools import ChatTools

        bot.chat_tools = ChatTools(bot.web_search)
        await bot.chat_tools.setup()


async def test_chat(kees):
    chan = Channel(9001, "💬│ai-chat")
    n = len(SENT)
    t0 = time.time()
    m1 = Message(chan, kees, "Hola! Me llamo Kees y mi juego favorito es Valheim. Recuérdalo, por favor.")
    await bot.route_ai_channel_message(m1)
    thread = m1.thread
    m2 = Message(thread, kees, "¿Cómo me llamo y cuál es mi juego favorito? Responde en una frase.")
    await bot.route_ai_channel_message(m2)
    m3 = Message(thread, kees, "Now answer in English: name three things to build first in that game.")
    await bot.route_ai_channel_message(m3)
    out = since(n)
    show(f"CHAT ({time.time() - t0:.1f}s)", out)
    check("chat opens a thread", thread is not None and all(w.startswith("💬│ai-chat >") for w, _ in out))
    second = joined(out[1:2]) if len(out) > 1 else ""
    check("chat remembers name and game across turns", "kees" in second and "valheim" in second)
    check("chat follows language switch", any(w in joined(out[2:]) for w in ("workbench", "build", "shelter", "house")))


FORUM = Channel(9004, "🧵│ai-threads")


async def forum_post(kees, title, tag, content, files=()):
    """Create a forum post the way Discord does: a thread whose first
    message has the thread's id, then fire on_message and on_thread_create."""
    th = Thread(FORUM, title, tags=(tag,))
    starter = Message(th, kees, content, [Attachment(f"{FIXTURES}/{f}") for f in files])
    starter.id = th.id
    th._starter = starter
    await bot.on_message(starter)  # must be ignored (no double answer)
    await bot.on_thread_create(th)
    return th


async def test_chat_tools(kees):
    if not bot.chat_tools:
        print("\n(chat tools not configured, skipped)")
        return
    chan = Channel(9001, "💬│ai-chat")
    cases = [
        ("Hi! How are you today?", None, None),
        ("What is the newest Godot release candidate right now, and when did it come out?", "web search", "godot"),
        ("In Python, how do I sort a list of dicts by one key? Check Stack Overflow or the docs.", ("Stack Overflow",), "sort"),
        ("Look it up in the encyclopedia: where and when was Alan Turing born?", "offline Wikipedia", "1912"),
        ("What is the best early-game food in Valheim?", "web search", "valheim"),
    ]
    for prompt, want_tool, want_word in cases:
        n = len(SENT)
        t0 = time.time()
        m = Message(chan, kees, prompt)
        await bot.route_ai_channel_message(m)
        out = since(n)
        show(f"CHAT TOOLS ({time.time() - t0:.1f}s): {prompt[:50]}", out)
        text = joined(out)
        footer = next((t for _, t in out if "🔧" in t), "")
        if want_tool is None:
            check("small talk uses no tools", "🔧" not in text)
            continue
        tools = want_tool if isinstance(want_tool, tuple) else (want_tool,)
        check(f"uses {' or '.join(tools)}", any(t.lower() in footer.lower() for t in tools))
        check(f"answer mentions '{want_word}'", want_word in text)


async def test_search(kees):
    n = len(SENT)
    t0 = time.time()
    th = await forum_post(kees, "Godot release", "search",
                          "What is the latest stable release of the Godot game engine and what are its headline features?")
    first = len(since(n))
    await bot.on_message(Message(th, kees, "And when is the next version expected? Use the sources."))
    out = since(n)
    show(f"SEARCH ({time.time() - t0:.1f}s)", out)
    text = joined(out)
    check("search answer cites sources inline", "[1]" in text)
    check("search sends a sources embed with real links", "[embed]" in text and "http" in text)
    check("search answer is on topic", "godot" in text)
    follow = joined(out[first:])
    check("search follow-up keeps the topic (sources about Godot)", "godot" in follow and "[embed]" in follow)
    first_reply = next((t for _, t in out[first:] if "[embed]" not in t), "").lower()
    check("search follow-up answers the new question (next version)", any(w in first_reply[:400] for w in ("4.8", "next", "expected", "upcoming")))
    check("search post answered once (starter not doubled)", sum(1 for w, t in out[:first] if "[embed]" not in t and t.strip()) >= 1 and first <= 4)


async def test_docs(kees):
    # PDF + follow-up
    n = len(SENT)
    t0 = time.time()
    th = await forum_post(kees, "Server handbook", "docs", "", ["handbook.pdf"])
    q = Message(th, kees, "What time does the Valheim server restart, and what is the 2027 donation goal?")
    await bot.on_message(q)
    out = since(n)
    show(f"DOCS PDF ({time.time() - t0:.1f}s)", out)
    text = joined(out)
    check("pdf summary mentions its content", "valheim" in text and "palworld" in text)
    ans = joined(out[-1:])
    check("pdf follow-up answers from the document", "05:30" in ans and "600" in ans)

    # DOCX in Spanish
    n = len(SENT)
    t0 = time.time()
    th = await forum_post(kees, "Meeting notes", "docs", "Resúmelo en español, por favor.", ["meeting.docx"])
    q = Message(th, kees, "Who buys the SSD, by when, and for how much?")
    await bot.on_message(q)
    out = since(n)
    show(f"DOCS DOCX ({time.time() - t0:.1f}s)", out)
    ans = joined(out[-1:])
    check("docx summary in Spanish", any(w in joined(out[:2]) for w in ("reunión", "decisión", "presupuesto")))
    check("docx follow-up facts (Diego, 15 Dec, 129)", "diego" in ans and "15" in ans and "129" in ans)

    # Image
    n = len(SENT)
    t0 = time.time()
    th = await forum_post(kees, "Receipt", "docs", "How much did I pay in total and for what?", ["receipt.png"])
    q = Message(th, kees, "How many cappuccinos were on it?")
    await bot.on_message(q)
    out = since(n)
    show(f"DOCS IMAGE ({time.time() - t0:.1f}s)", out)
    check("image text read (total 13.70)", "13.70" in joined(out) or "13,70" in joined(out))
    check("image follow-up (2 cappuccinos)", any(w in joined(out[-1:]) for w in ("2", "two")))


async def test_roleplay(kees):
    n = len(SENT)
    t0 = time.time()
    th = await forum_post(kees, "Rainy café", "role-play",
                          "*I shake the rain off my coat and sit down across from you.* Detective, you wanted to see me?",
                          ["card.png"])
    char = bot.thread_character_data.get(th.id, {})
    data = char.get("data", {})
    print(f"\n  card parsed: name={char.get('name')!r} desc={len(data.get('description', ''))} chars "
          f"first_mes={len(data.get('first_mes', ''))} chars")
    follow = Message(th, kees, "What case are you working on right now? Keep it short.")
    await bot.on_message(follow)
    out = since(n)
    show(f"ROLEPLAY ({time.time() - t0:.1f}s)", out)
    check("card parsed (name, description, greeting)", bool(char.get("name")) and len(data.get("description", "")) > 100 and len(data.get("first_mes", "")) > 50)
    check("replies posted as the character", any(" as " in w and char.get("name", "§") in w for w, _ in out))
    check("two in-character replies", sum(1 for w, _ in out if " as " in w) >= 2)


async def test_ask(kees):
    bot.bot._connection.user = type("Me", (), {"id": BOT_ID, "bot": True})()

    async def no_commands(message):  # fake messages can't go through discord.ext.commands
        return None

    bot.bot.process_commands = no_commands
    general = TextChan(9101, "💬│general", "💬 KOMUNIDAD")
    admin = TextChan(9201, "🔧│staff", "💻 Admin")
    n = len(SENT)
    await bot.on_message(Message(general, kees, "just chatting, no command"))
    await bot.on_message(Message(admin, kees, "!ask what is 2+2?"))
    check("!ask ignores plain messages and admin channels", len(SENT) == n)
    t0 = time.time()
    m = Message(general, kees, "!ask What is the newest stable Godot release?")
    await bot.on_message(m)
    out = since(n)
    show(f"ASK ({time.time() - t0:.1f}s)", out)
    th = m.thread
    check("!ask opens a ❓ thread", th is not None and th.name.startswith("❓") and "!ask" not in th.name)
    check("!ask answers in the thread with web search", any("🔧" in t and "web search" in t for _, t in out)
          and all(w.startswith("💬│general >") for w, _ in out))
    n2 = len(SENT)
    await bot.on_message(Message(th, kees, "Thanks! And what is my question about, in three words?"))
    out2 = since(n2)
    show("ASK follow-up", out2)
    check("!ask follow-up continues in the thread", "godot" in joined(out2))
    n3 = len(SENT)
    await bot.on_message(Message(general, kees, "!ask"))
    check("empty !ask explains usage", any("!ask" in t for _, t in since(n3)))


async def main():
    await setup()
    kees = User("Kees")
    only = set(filter(None, os.getenv("E2E_ONLY", "").split(",")))
    tests = (test_chat, test_chat_tools, test_ask, test_search, test_docs, test_roleplay)
    for test in [t for t in tests if not only or t.__name__ in only]:
        try:
            await test(kees)
        except Exception as e:
            import traceback

            traceback.print_exc()
            check(f"{test.__name__} ran without crashing", False, repr(e))
    await bot.openai_client.close()
    print("\n===== SUMMARY")
    for name, ok in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(ok for _, ok in RESULTS) else 1)


asyncio.run(main())
