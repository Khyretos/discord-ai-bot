"""!gamefaq: answers game questions from the Gaming Bible (our own MCP server), fills
gaps with a web search, and shows the result as paged embeds in a thread.

Every page credits its source and shows dates: game release dates (IGDB), guide written
and last-edit dates (StrategyWiki), cheat database revision (libretro), fetch dates.

Settings:
  FEATURE_GAMEFAQ      true/false (default true when GAMING_BIBLE_URL is set)
  GAMING_BIBLE_URL     http://gaming-bible:8000/mcp
  GAMING_BIBLE_TOKEN   bearer token (from .env, never logged)
  GAMEFAQ_ALLOWED_IDS  extra channel ids where !gamefaq works even inside admin categories
                       (e.g. a bot-testing channel), comma-separated
"""

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

import discord

from mcp_client import MCPClient

logger = logging.getLogger(__name__)

PREFIXES = ("!gamefaq", "!game-faq")
THREAD_PREFIX = "🎮"
ORANGE = 0xF3941F
GREY = 0x5C5470
DESC_MAX = 3500

ALLOWED_IDS = {
    int(x) for x in os.getenv("GAMEFAQ_ALLOWED_IDS", "").replace(" ", "").split(",") if x.isdigit()
}

_client: Optional[MCPClient] = None


def enabled() -> bool:
    if not os.getenv("GAMING_BIBLE_URL"):
        return False
    return os.getenv("FEATURE_GAMEFAQ", "true").lower() == "true"


def client() -> MCPClient:
    global _client
    if _client is None:
        _client = MCPClient("gaming-bible", os.environ["GAMING_BIBLE_URL"], os.getenv("GAMING_BIBLE_TOKEN", ""), timeout=120)
    return _client


def strip_prefix(text: str) -> Optional[str]:
    """The question after the command, or None when the text is not a !gamefaq command."""
    t = (text or "").strip()
    low = t.lower()
    for p in PREFIXES:
        if low == p or low.startswith(p + " ") or low.startswith(p + "\n"):
            return t[len(p):].strip()
    return None


async def bible(tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    res = await client().call_tool(tool, args, timeout=120)
    if res["is_error"]:
        raise RuntimeError(res["text"][:300])
    return json.loads(res["text"]) if res["text"].strip().startswith("{") else {}


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- understanding

EXTRACT_PROMPT = """You read a question about a video game and return JSON only:
{"game": "<game title as people write it>", "platform": "<console or system if named, else empty>", "topic": "<what they want, in a few words>", "wants_cheats": true|false, "wants_images": true|false}
Examples:
Q: how do you get 99 lives in contra?  -> {"game": "Contra", "platform": "", "topic": "99 lives", "wants_cheats": true, "wants_images": false}
Q: ultimate digimon in digimon world 1 ps1 -> {"game": "Digimon World", "platform": "PlayStation", "topic": "how to get an ultimate digimon", "wants_cheats": false, "wants_images": false}
Q: pictures of every gold skulltula in ocarina of time -> {"game": "The Legend of Zelda: Ocarina of Time", "platform": "", "topic": "gold skulltula locations", "wants_cheats": false, "wants_images": true}"""


async def understand(question: str, chat: Callable[..., Awaitable[dict]]) -> Dict[str, Any]:
    try:
        r = await chat(
            [{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": "Q: " + question}],
            max_tokens=150, temperature=0,
        )
        text = r["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            d = json.loads(m.group(0))
            if d.get("game"):
                d.setdefault("topic", question)
                return d
    except Exception as e:
        logger.warning(f"gamefaq: question parse failed: {e}")
    return {"game": question, "platform": "", "topic": question, "wants_cheats": True, "wants_images": False}


# Short keys so "NES" never matches "Genesis" and "PS1" meets "PlayStation".
_PLATFORM_RULES = [
    ("snes", ["super nintendo", "snes", "super famicom", "sfc"]),
    ("nes", ["nintendo entertainment system", "nes", "famicom", "family computer"]),
    ("n64", ["nintendo 64", "n64"]),
    ("gbc", ["game boy color", "gbc"]),
    ("gba", ["game boy advance", "gba"]),
    ("gb", ["game boy", "gb"]),
    ("nds", ["nintendo ds", "nds", "ds"]),
    ("gc", ["gamecube", "gcn", "gc"]),
    ("md", ["mega drive", "genesis", "megadrive", "md"]),
    ("sms", ["master system", "sms"]),
    ("gg", ["game gear"]),
    ("psp", ["playstation portable", "psp"]),
    ("ps2", ["playstation 2", "ps2"]),
    ("ps3", ["playstation 3", "ps3"]),
    ("ps4", ["playstation 4", "ps4"]),
    ("ps5", ["playstation 5", "ps5"]),
    ("ps1", ["playstation", "ps1", "psx", "psone"]),
    ("pc", ["pc", "windows", "dos", "microsoft windows"]),
    ("switch", ["switch"]),
    ("xbox", ["xbox"]),
]


def platform_key(name: str) -> str:
    low = " " + re.sub(r"[^a-z0-9]+", " ", (name or "").lower()) + " "
    for key, words in _PLATFORM_RULES:
        if any(f" {w} " in low for w in words):
            return key
    return ""


def _words(text: str) -> set:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 1}


def set_score(cs: dict, question: str) -> float:
    """Best code match first; USA/World sets win ties (most players have those)."""
    qw = _words(question)
    best = max((len(qw & _words(c.get("desc", ""))) for c in cs.get("codes") or []), default=0)
    f = cs.get("file", "")
    region = 0.5 if re.search(r"\((USA|World)[,)]", f) else 0
    return best + region


def pick_game(games: List[dict], platform: str, question: str = "") -> Optional[dict]:
    if not games:
        return None
    years = {int(y) for y in re.findall(r"\b(19[7-9]\d|20[0-4]\d)\b", question)}
    if years:
        for g in games:
            if g.get("year") in years:
                return g
    if platform:
        want = platform_key(platform)
        for g in games:
            if want and any(platform_key(x) == want for x in g.get("platforms") or []):
                return g
    return games[0]


# ---------------------------------------------------------------- pages

def clip(text: str, n: int) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    cut = text[:n]
    nl = cut.rfind("\n")
    if nl > n * 0.6:
        cut = cut[:nl]
    return cut.rstrip() + "\n…"


def overview_page(info: dict) -> discord.Embed:
    year = (info.get("first_release") or "")[:4]
    title = info["title"] + (f" ({year})" if year else "")
    e = discord.Embed(title=title, url=info.get("source", {}).get("url") or None,
                      description=clip(info.get("summary", ""), 900), color=ORANGE)
    if info.get("cover"):
        e.set_thumbnail(url=info["cover"])
    rel = info.get("releases") or []
    if rel:
        lines = []
        for r in rel[:8]:
            region = f" ({r['region'].replace('_', ' ').title()})" if r.get("region") else ""
            lines.append(f"{r['date']} · {r['platform']}{region}")
        e.add_field(name="Released", value="\n".join(lines)[:1024], inline=False)
    if info.get("platforms"):
        e.add_field(name="Platforms", value=", ".join(info["platforms"])[:1024], inline=False)
    if info.get("genres"):
        e.add_field(name="Genres", value=", ".join(info["genres"])[:1024], inline=True)
    devs = ", ".join(info.get("developers") or [])
    pubs = ", ".join(x for x in (info.get("publishers") or []) if x not in (info.get("developers") or []))
    if devs:
        e.add_field(name="Developer", value=devs[:1024], inline=True)
    if pubs:
        e.add_field(name="Publisher", value=pubs[:1024], inline=True)
    if info.get("rating"):
        e.add_field(name="Rating", value=f"{info['rating']}/100 (IGDB)", inline=True)
    src = info.get("source", {})
    e.set_footer(text=f"Game info and cover: IGDB · fetched {src.get('fetched', today())}")
    return e


def answer_page(info: dict, answer: str) -> discord.Embed:
    year = (info.get("first_release") or "")[:4]
    e = discord.Embed(title=info["title"] + (f" ({year})" if year else ""), description=clip(answer, DESC_MAX), color=ORANGE)
    if info.get("cover"):
        e.set_thumbnail(url=info["cover"])
    e.set_footer(text="Answer by Loquendo AI · 📜 Sources lists where it comes from · check codes on your own copy")
    return e


def working_page(info: dict) -> discord.Embed:
    e = discord.Embed(title=info["title"], description="✍️ Working on the answer… the guide and cheat pages are already here (▶).", color=GREY)
    if info.get("cover"):
        e.set_thumbnail(url=info["cover"])
    return e


def sources_pages(info: dict, refs: List[str]) -> List[discord.Embed]:
    src = info.get("source", {})
    lines = list(refs) + [f"• Game info and cover: [IGDB]({src.get('url') or 'https://www.igdb.com'}) · fetched {src.get('fetched', today())}"]
    pages, cur = [], ""
    for l in lines:
        if cur and len(cur) + len(l) + 1 > 3000:
            pages.append(cur)
            cur = ""
        cur += l + "\n"
    if cur:
        pages.append(cur)
    out = []
    for p in pages:
        e = discord.Embed(title=f"📜 Sources · {info['title']}", description=p.strip(), color=GREY)
        e.set_footer(text=f"Guides and codes stay their authors' work · looked up {today()}")
        out.append(e)
    return out

def cheat_pages(info: dict, cheats: dict) -> List[discord.Embed]:
    sets = cheats.get("sets") or []
    if not sets:
        return []
    src = cheats.get("source", {})
    footer = (f"Codes: {src.get('name')} by {src.get('author')} · {src.get('licence')} · "
              f"revision {src.get('version') or '?'} · imported {src.get('fetched')}")
    pages, cur, size = [], None, 0
    for s in sets[:12]:
        lines = [f"{c['desc'] or 'code'}: {c['code']}" for c in s["codes"][:10]]
        value = "```\n" + clip("\n".join(lines), 950) + "\n```"
        name = f"{s['file']} · {s['device']}"[:256]
        if cur is None or len(cur.fields) >= 4 or size + len(value) > 4500:
            cur = discord.Embed(title=f"Cheat codes · {info['title']}", url=src.get("url"), color=ORANGE)
            cur.set_footer(text=footer[:2048])
            pages.append(cur)
            size = 0
        cur.add_field(name=name, value=value, inline=False)
        size += len(value) + len(name)
    return pages


def guide_pages(info: dict, guides: dict) -> List[discord.Embed]:
    out = []
    for x in guides.get("excerpts") or []:
        src = x["source"]
        head = x["page"] + (f" › {x['heading']}" if x.get("heading") else "")
        e = discord.Embed(title=head[:256], url=src.get("url"), description=clip(x["text"], DESC_MAX), color=ORANGE)
        imgs = x.get("images") or []
        if imgs:
            e.set_image(url=imgs[0])
        e.set_footer(text=(f"Guide: {src.get('author')} ({src.get('name')}) · {src.get('licence')} · "
                           f"written {src.get('written') or '?'} · {src.get('version', '')} · fetched {src.get('fetched')}")[:2048])
        out.append(e)
    return out


def web_page(info: dict, results: List[dict]) -> Optional[discord.Embed]:
    if not results:
        return None
    lines = [f"**[{i}] [{r['title'][:90]}]({r['link']})**\n{clip(r.get('snippet', ''), 220)}" for i, r in enumerate(results, 1)]
    e = discord.Embed(title=f"From the web · {info['title']}", description=clip("\n\n".join(lines), DESC_MAX), color=GREY)
    e.set_footer(text=f"Web search (SearXNG) · fetched {today()} · each link credits its own author")
    return e


class Pager(discord.ui.View):
    """Three tabs: 💬 Answer (open by default), 🎮 Game info, 📜 Sources. The active tab
    is highlighted. ◀ n/N ▶ show under the tabs only when the active tab has more than
    one page, and page through that tab alone."""

    TABS = (("answer", "Answer", "💬"), ("info", "Game info", "🎮"), ("sources", "Sources", "📜"))

    def __init__(self, info_page: discord.Embed):
        super().__init__(timeout=3600)
        self.tabs: Dict[str, List[discord.Embed]] = {"answer": [], "info": [info_page], "sources": []}
        self.pos: Dict[str, int] = {"answer": 0, "info": 0, "sources": 0}
        self.tab = "answer"
        self.working = True
        self.message: Optional[discord.Message] = None

    @property
    def pages(self) -> List[discord.Embed]:
        return self.tabs["answer"]

    @pages.setter
    def pages(self, v: List[discord.Embed]):
        self.tabs["answer"] = v

    def _button(self, label, style, row, disabled=False, emoji=None, cb=None) -> discord.ui.Button:
        b = discord.ui.Button(label=label, style=style, row=row, disabled=disabled, emoji=emoji)
        if cb:
            b.callback = cb
        self.add_item(b)
        return b

    def render(self) -> discord.Embed:
        pages = self.tabs[self.tab] or self.tabs["answer"]
        i = min(self.pos[self.tab], len(pages) - 1)
        n = len(pages)
        e = pages[i].copy()
        if self.tab == "answer" and self.working:
            e.set_footer(text=f"Page {i + 1} of {n}+, still working · {e.footer.text or ''}"[:2048])
        elif n > 1:
            e.set_footer(text=f"Page {i + 1} of {n} · {e.footer.text or ''}"[:2048])

        self.clear_items()
        for key, label, emoji in self.TABS:
            style = discord.ButtonStyle.primary if key == self.tab else discord.ButtonStyle.secondary
            self._button(label, style, 0, disabled=not self.tabs[key], emoji=emoji, cb=self._tab_cb(key))
        if n > 1:
            self._button("◀", discord.ButtonStyle.secondary, 1, disabled=i == 0, cb=self._move_cb(-1))
            self._button(f"{i + 1}/{n}", discord.ButtonStyle.secondary, 1, disabled=True)
            self._button("▶", discord.ButtonStyle.secondary, 1, disabled=i >= n - 1, cb=self._move_cb(1))
        return e

    def _tab_cb(self, key):
        async def cb(interaction: discord.Interaction):
            self.tab = key
            await interaction.response.edit_message(embed=self.render(), view=self)
        return cb

    def _move_cb(self, step):
        async def cb(interaction: discord.Interaction):
            n = len(self.tabs[self.tab])
            self.pos[self.tab] = max(0, min(n - 1, self.pos[self.tab] + step))
            await interaction.response.edit_message(embed=self.render(), view=self)
        return cb

    async def refresh(self):
        if self.message:
            try:
                await self.message.edit(embed=self.render(), view=self)
            except discord.HTTPException as ex:
                logger.warning(f"gamefaq: edit failed: {ex}")

    async def on_timeout(self):
        if self.message:
            try:
                await self.message.edit(view=None)
            except discord.HTTPException:
                pass


# ---------------------------------------------------------------- the flow

ANSWER_PROMPT = """You answer a video game question for a Discord server. Use ONLY the numbered sources below.
Cite sources inline like [1]. Be concrete: give the button inputs, codes, steps or locations the sources give.
Cheat device codes (Game Genie, Action Replay, GameShark, raw RAM codes) ARE cheat codes: when the question asks for a cheat
and such codes are in the sources, give them with the device and the game region they are for.
Prefer the code whose description matches the question best, and the USA/World version unless another region is named.
Never claim a code does more than its description says.
If the sources don't answer it, say so plainly in one line. No more than 220 words. Plain text, short paragraphs or a short list.
Answer in the language of the question."""


async def run(thread: discord.Thread, question: str, chat: Callable[..., Awaitable[dict]], web) -> None:
    status = await thread.send(embed=discord.Embed(
        description="🔎 Looking it up in the Gaming Bible… (1/4 finding the game)", color=GREY))

    async def step(text: str):
        try:
            await status.edit(embed=discord.Embed(description=text, color=GREY))
        except discord.HTTPException:
            pass

    q = await understand(question, chat)
    found = await bible("search_game", {"query": q["game"]})
    game = pick_game(found.get("games") or [], q.get("platform", ""), question)
    if not game:
        await step(f"I couldn't find a game called **{q['game']}** in IGDB. Try the exact title.")
        return
    await step(f"📖 Found **{game['title']}** ({game.get('year', '?')}). Reading the bible… (2/4 info, cheats, guides)")
    info = await bible("game_info", {"id": game["id"]})
    cheats_args = {"id": game["id"], "query": q.get("topic", "")}
    if q.get("platform"):
        cheats_args["system"] = q["platform"]
    results = await asyncio.gather(
        bible("cheats", cheats_args),
        bible("guides", {"id": game["id"], "query": q.get("topic", "")}),
        return_exceptions=True,
    )
    cheats = results[0] if isinstance(results[0], dict) else {}
    if not cheats.get("sets") and q.get("platform"):
        # Platform names vary; try all platforms of the game.
        try:
            cheats = await bible("cheats", {"id": game["id"], "query": q.get("topic", "")})
        except Exception:
            pass
    if cheats.get("sets"):
        cheats["sets"].sort(key=lambda cs: -set_score(cs, question + " " + q.get("topic", "")))
    guides = results[1] if isinstance(results[1], dict) else {}
    for r in results:
        if isinstance(r, Exception):
            logger.warning(f"gamefaq: bible call failed: {r}")

    pager = Pager(overview_page(info))
    pager.pages = [working_page(info)] + guide_pages(info, guides) + cheat_pages(info, cheats)
    pager.message = await thread.send(embed=pager.render(), view=pager)
    await step(f"🌐 Bible pages are up. Searching the web for what's missing… (3/4)")

    web_results: List[dict] = []
    if web is not None:
        try:
            web_results = await web.search(f"{info['title']} {q.get('topic', '')}".strip(), num_results=5)
        except Exception as e:
            logger.warning(f"gamefaq: web search failed: {e}")

    # Numbered sources for the written answer.
    refs, ctx = [], []
    n = 0
    for x in (guides.get("excerpts") or []):
        n += 1
        s = x["source"]
        refs.append(f"[{n}] [{x['page']}]({s['url']}) · {s['author']} · {s.get('licence', '')} · written {s.get('written') or '?'} · {s.get('version', '')}")
        ctx.append(f"[{n}] Guide {x['page']} / {x.get('heading', '')}:\n{x['text'][:1800]}")
    if cheats.get("sets"):
        n += 1
        s = cheats["source"]
        refs.append(f"[{n}] [libretro cheat database]({s['url']}) · {s['author']} · {s['licence']} · revision {s.get('version') or '?'}")
        lines = []
        for cs in cheats["sets"][:6]:
            lines += [f"{cs['file']} ({cs['device']}): {c['desc']} = {c['code']}" for c in cs["codes"][:6]]
        ctx.append(f"[{n}] Cheat codes:\n" + "\n".join(lines))
    for r in web_results:
        n += 1
        refs.append(f"[{n}] [{r['title'][:80]}]({r['link']}) · web, fetched {today()}")
        ctx.append(f"[{n}] Web: {r['title']}\n{r.get('snippet', '')}")

    await step("✍️ Writing the answer… (4/4)")
    answer = ""
    if ctx:
        try:
            r = await chat([
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": f"Game: {info['title']} ({(info.get('first_release') or '')[:4]})\n"
                                             f"Question: {question}\n\nSources:\n" + "\n\n".join(ctx)},
            ], max_tokens=600, temperature=0.3)
            answer = r["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"gamefaq: answer failed: {e}")
    if not answer:
        answer = "I couldn't write an answer this time, but the pages below hold what the bible and the web have."

    pager.pages[0] = answer_page(info, answer)
    wp = web_page(info, web_results)
    pager.tabs["sources"] = sources_pages(info, refs) + ([wp] if wp else [])
    pager.working = False
    pager.tab = "answer"
    pager.pos["answer"] = 0  # always open on the answer
    await pager.refresh()
    try:
        await status.delete()
    except discord.HTTPException:
        pass
