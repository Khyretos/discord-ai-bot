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

import html as htmlmod
from urllib.parse import urlparse

import aiohttp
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


def asked_years(question: str) -> set:
    return {int(y) for y in re.findall(r"\b(19[7-9]\d|20[0-4]\d)\b", question)}


def asks_remake(question: str) -> bool:
    return bool(re.search(r"\b(remake|remaster(ed)?|reimagin\w*)\b", question, re.I))


def web_only_reason(game: Optional[dict], question: str, name: str) -> str:
    """Why the bible can't answer this game (empty when it can). A year or "remake" in the
    question that the picked game doesn't match means the game isn't in the bible yet:
    answering about the 1998 original would be wrong."""
    if not game:
        return f"**{name}** isn't in the Gaming Bible (IGDB) yet"
    years = asked_years(question)
    if years and game.get("year") not in years:
        y = ", ".join(str(x) for x in sorted(years))
        return f"the Gaming Bible only knows **{game['title']}** ({game.get('year', '?')}), not the {y} version"
    if asks_remake(question) and not re.search(r"remake|remaster|reimagin", game.get("title", ""), re.I):
        return f"the Gaming Bible only knows the original **{game['title']}** ({game.get('year', '?')}), not the remake"
    return ""


def pick_game(games: List[dict], platform: str, question: str = "") -> Optional[dict]:
    if not games:
        return None
    years = asked_years(question)
    if asks_remake(question):
        for g in games:
            if re.search(r"remake|remaster|reimagin", g.get("title", ""), re.I) and (not years or g.get("year") in years):
                return g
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


def sources_pages(info: dict, refs: List[str], igdb: bool = True) -> List[discord.Embed]:
    src = info.get("source", {})
    lines = list(refs)
    if igdb:
        lines.append(f"• Game info and cover: [IGDB]({src.get('url') or 'https://www.igdb.com'}) · fetched {src.get('fetched', today())}")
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
    lines = [f"**[{i}] [{r['title'][:90]}]({r['link']})**{lang_note(r)}\n{clip(r.get('snippet', ''), 220)}" for i, r in enumerate(results, 1)]
    e = discord.Embed(title=f"From the web · {info['title']}", description=clip("\n\n".join(lines), DESC_MAX), color=GREY)
    e.set_footer(text=f"Web search (SearXNG) · fetched {today()} · each link credits its own author")
    return e


# ---------------------------------------------------------------- web fallback

UA = "Mozilla/5.0 (compatible; GamingBibleBot/1.0)"
_BLOCK_IMG = ("pinimg.com", "pinterest.", "ytimg.com", "fbcdn.", "instagram.")
_DATE_RES = [
    re.compile(r'(?:article:published_time|datePublished|article:modified_time|dateModified)["\']?\s*(?:content=|:)\s*["\'](\d{4}-\d{2}-\d{2})'),
    re.compile(r'<time[^>]+datetime=["\'](\d{4}-\d{2}-\d{2})'),
]


def domain(url: str) -> str:
    try:
        return urlparse(url).netloc.removeprefix("www.")
    except Exception:
        return ""


def _page_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|aside|form)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>", "\n", raw)
    raw = re.sub(r"(?i)<h[1-6][^>]*>", "\n## ", raw)
    raw = re.sub(r"(?i)<li[^>]*>", "\n- ", raw)
    text = htmlmod.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [re.sub(r"[ \t\xa0]+", " ", l).strip() for l in text.split("\n")]
    return "\n".join(l for l in lines if len(l) > 2)


def _relevant(text: str, topic: str, limit: int = 2200) -> str:
    terms = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > 2]
    lines = text.split("\n")
    keep, size = [], 0
    for i, l in enumerate(lines):
        low = l.lower()
        if l.startswith("## ") or any(t in low for t in terms):
            chunk = l if l.startswith("## ") else " ".join(lines[i:i + 2])
            if keep and keep[-1] == chunk:
                continue
            keep.append(chunk)
            size += len(chunk)
            if size > limit:
                break
    out = "\n".join(keep)
    return out if len(out) > 200 else text[:limit]


async def fetch_pages(results: List[dict], topic: str, n: int = 3) -> None:
    """Read the top pages (generic user agent, short timeout): adds "text" and, when the
    page states it, "date" (published or updated) to each result."""
    timeout = aiohttp.ClientTimeout(total=10)

    async def one(session, r):
        try:
            async with session.get(r["link"], headers={"User-Agent": UA}, allow_redirects=True) as resp:
                if resp.status != 200 or "html" not in resp.headers.get("Content-Type", ""):
                    return
                buf = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    buf += chunk
                    if len(buf) > 2_000_000:
                        break
                raw = buf.decode("utf-8", "replace")
        except Exception as e:
            logger.info(f"gamefaq: page fetch failed for {domain(r['link'])}: {e}")
            return
        if not r.get("date"):
            for rx in _DATE_RES:
                m = rx.search(raw)
                if m:
                    r["date"] = m.group(1)
                    break
        r["text"] = _relevant(_page_text(raw), topic)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        await asyncio.gather(*(one(session, r) for r in results[:n]))


async def web_images(web, query: str, must: str = "", n: int = 6) -> List[dict]:
    """Pictures for the Answer tab, each kept with the page it came from (the credit)."""
    if web is None or not hasattr(web, "search_images"):
        return []
    try:
        rows = await web.search_images(query, num_results=40)
    except Exception as e:
        logger.warning(f"gamefaq: image search failed: {e}")
        return []
    out, seen, per_site = [], set(), {}
    for r in rows:
        img, page = r.get("img", ""), r.get("link", "")
        if not img.startswith("https://") or any(b in img for b in _BLOCK_IMG) or img in seen:
            continue
        if must and not re.search(must, r.get("title", "") + " " + page + " " + img, re.I):
            continue
        d = domain(page)
        if per_site.get(d, 0) >= 3:
            continue
        per_site[d] = per_site.get(d, 0) + 1
        seen.add(img)
        out.append(r)
        if len(out) >= n:
            break
    return out


_NO_PICS = re.compile(r"[^\n.]*\b(?:do(?:es)? not|don't|doesn't|no)\b[^\n.]*\b(?:pictures?|images?|screenshots?)\b[^\n.]*\.\s*(?:However,\s*)?", re.I)


def apply_cover(pager, url: str) -> None:
    """Put the game's cover top right on every page that has no thumbnail yet."""
    if not url:
        return
    for pages in pager.tabs.values():
        for e in pages:
            if not (e.thumbnail and e.thumbnail.url):
                e.set_thumbnail(url=url)


async def fill_cover(pager, info: dict, web, game_id) -> None:
    """Best effort, in the background: the cover can come after the first pages. Asks the
    bible again (IGDB can be slow), then an image search for the box art."""
    if info.get("cover"):
        apply_cover(pager, info["cover"])
        return
    url = ""
    if game_id:
        for wait in (2, 6):
            await asyncio.sleep(wait)
            try:
                url = (await bible("game_info", {"id": game_id})).get("cover") or ""
            except Exception:
                url = ""
            if url:
                break
    if not url and web is not None:
        year = (info.get("first_release") or "")[:4]
        found = await web_images(web, f"{info['title']} {year} video game cover art".replace("  ", " "), n=1)
        url = found[0]["img"] if found else ""
    if url:
        info["cover"] = url
        apply_cover(pager, url)
        await pager.refresh()


async def finish_cover(pager, info: dict, job) -> None:
    """Final render: wait a little for the cover job, then show the pages with the cover."""
    try:
        await asyncio.wait_for(asyncio.shield(job), timeout=12)
    except Exception:
        pass  # it keeps running and refreshes the message when it lands
    apply_cover(pager, info.get("cover", ""))
    await pager.refresh()


def image_pages(title: str, images: List[dict]) -> List[discord.Embed]:
    out = []
    for i, r in enumerate(images, 1):
        e = discord.Embed(title=f"🖼️ {title} · picture {i}/{len(images)}", url=r["link"],
                          description=f"From [{clip(r.get('title', ''), 120)}]({r['link']})", color=ORANGE)
        e.set_image(url=r["img"])
        e.set_footer(text=f"Picture: {domain(r['link'])} (their work, linked above) · found {today()}")
        out.append(e)
    return out


def web_ref(n: int, r: dict) -> str:
    dated = f"published/updated {r['date']}" if r.get("date") else "date not stated"
    return f"[{n}] [{r['title'][:80]}]({r['link']}) · {domain(r['link'])} · {dated} · fetched {today()}{lang_note(r)}"

FLAGS = {"ja": ("🇯🇵", "Japanese"), "zh": ("🇨🇳", "Chinese"), "ko": ("🇰🇷", "Korean"), "fr": ("🇫🇷", "French"),
         "de": ("🇩🇪", "German"), "es": ("🇪🇸", "Spanish"), "it": ("🇮🇹", "Italian"), "pt": ("🇧🇷", "Portuguese"),
         "ru": ("🇷🇺", "Russian"), "pl": ("🇵🇱", "Polish"), "nl": ("🇳🇱", "Dutch"), "sv": ("🇸🇪", "Swedish")}

ANGLE_PROMPT = """You plan web searches about a video game question. Return JSON only:
{"lang": "<ISO 639-1 code of the developer's home country language>",
 "native_topic": "<the topic translated into that language, a few words as fans there search it; empty when lang is en>",
 "wiki_query": "<an English query aimed at the game's fan wiki: '<title> wiki <topic>'>"}
Developer home languages: Capcom, Nintendo, Sega, Square Enix, Bandai Namco, FromSoftware, Konami, Koei Tecmo, Atlus, Level-5, Game Freak, PlatinumGames, Arc System Works -> ja.
TiMi, Tencent, NetEase, miHoYo/HoYoverse, Game Science, Papergames, Kuro Games, Hypergryph -> zh. Nexon, NCSoft, Krafton, Pearl Abyss, Shift Up, Netmarble -> ko.
CD Projekt, Techland -> pl. Ubisoft, Quantic Dream, Arkane Lyon -> fr. Crytek, Piranha Bytes -> de. 4A Games -> ru. US, UK, Canadian, Australian studios -> en.
When two developers are listed and one is Japanese, Chinese or Korean, use that one's language.
Example: Monster Hunter Wilds by Capcom, topic best early weapons -> {"lang": "ja", "native_topic": "序盤 おすすめ武器", "wiki_query": "Monster Hunter Wilds wiki best early weapons"}"""

_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def result_lang(r: dict) -> str:
    if r.get("lang"):
        return r["lang"]
    text = r.get("title", "") + " " + (r.get("text") or r.get("snippet", ""))[:400]
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if _CJK.search(text):
        return "zh"
    return "en"


async def research(web, chat, title: str, topic: str, developers: str = "", must: str = "") -> List[dict]:
    """Search from several angles when the bible has nothing: plain, the game's fan wiki,
    and its home language (a Japanese game gets Japanese sources). Then read the best
    pages. Each result keeps the language it is in, so the answer can mark translations."""
    if web is None:
        return []
    plan = {"lang": "en", "native_topic": "", "wiki_query": f"{title} wiki {topic}"}
    try:
        r = await chat([{"role": "system", "content": ANGLE_PROMPT},
                        {"role": "user", "content": f"Game: {title}\nDeveloper: {developers or 'unknown'}\nTopic: {topic}"}],
                       max_tokens=200, temperature=0)
        m = re.search(r"\{.*\}", r["choices"][0]["message"]["content"], re.S)
        if m:
            plan.update({k: v for k, v in json.loads(m.group(0)).items() if isinstance(v, str) and v})
    except Exception as e:
        logger.warning(f"gamefaq: search plan failed: {e}")
    lang = plan["lang"].lower()[:2]
    if "wiki" not in plan["wiki_query"].lower():
        plan["wiki_query"] = f"{title} wiki {topic}"
    jobs = [web.search(f"{title} {topic}".strip(), num_results=8), web.search(plan["wiki_query"], num_results=6)]
    # The English title, not a guessed local one: a small model mixes up series titles.
    if lang != "en" and plan.get("native_topic") and hasattr(web, "search_lang"):
        jobs.append(web.search_lang(f"{title} {plan['native_topic']}", 8, lang))
    got = await asyncio.gather(*jobs, return_exceptions=True)
    lists = [g if isinstance(g, list) else [] for g in got]
    native = lists[2] if len(lists) > 2 else []
    for r in native:
        r["lang"] = lang
    logger.info(f"gamefaq: research {title!r} lang={lang} results={[len(l) for l in lists]}")
    # Interleave the angles so each gets read, drop duplicates.
    merged, seen = [], set()
    for i in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if i < len(l) and l[i].get("link") and l[i]["link"] not in seen:
                seen.add(l[i]["link"])
                merged.append(l[i])
    if must:
        keep = [r for r in merged if re.search(must, r["title"] + " " + r["link"], re.I) or r.get("lang", "en") != "en"]
        merged = keep or merged
    # Keep up to 3 home-language pages even when the English angles fill the list.
    top = merged[:10]
    extra = [r for r in native if r not in top and result_lang(r) == lang][:max(0, 3 - sum(1 for r in top if r.get("lang") == lang))]
    merged = top[:10 - len(extra)] + extra
    await fetch_pages(merged, topic, n=8)
    for r in merged:
        r["lang"] = result_lang(r)
    return merged


def lang_note(r: dict) -> str:
    flag, name = FLAGS.get(r.get("lang", "en"), ("🌐", r.get("lang", "")))
    return "" if r.get("lang", "en") == "en" else f" · {flag} {name}, roughly translated"


def web_ctx(n: int, r: dict) -> str:
    lang = r.get("lang", "en")
    tag = "" if lang == "en" else f" [in {FLAGS.get(lang, ('', lang))[1] or lang}: translate it, and mark facts from it with {FLAGS.get(lang, ('🌐',))[0]}]"
    body = r.get("text") or r.get("snippet", "")
    return f"[{n}] {r['title']} ({domain(r['link'])}, {r.get('date') or 'undated'}){tag}:\n{body[:2000]}"



INFO_PROMPT = """From the web snippets below, return JSON only about the game named, or empty strings when the snippets don't say:
{"title": "<official title>", "release": "<release date as written>", "platforms": "<comma list>", "developer": "", "publisher": "", "summary": "<two sentences>"}"""


async def web_info(name: str, web, chat) -> dict:
    info = {"title": name, "summary": "", "releases": [], "platforms": [], "web": True}
    if web is None:
        return info
    try:
        rows = await web.search(f"{name} release date platforms developer", num_results=6)
    except Exception:
        rows = []
    if not rows:
        return info
    try:
        r = await chat([
            {"role": "system", "content": INFO_PROMPT},
            {"role": "user", "content": f"Game: {name}\n\n" + "\n".join(f"- {x['title']}: {x.get('snippet', '')}" for x in rows)},
        ], max_tokens=300, temperature=0)
        m = re.search(r"\{.*\}", r["choices"][0]["message"]["content"], re.S)
        d = json.loads(m.group(0)) if m else {}
    except Exception as e:
        logger.warning(f"gamefaq: web info failed: {e}")
        d = {}
    info.update({k: v for k, v in d.items() if isinstance(v, str) and v})
    info["title"] = d.get("title") or name
    info["web_rows"] = rows
    return info


def web_overview_page(info: dict, reason: str, cover: str = "") -> discord.Embed:
    e = discord.Embed(title=info["title"], description=(f"⚠️ Not in the Gaming Bible yet: {reason}. "
                                                         "This card is from the web and unverified.\n\n" + clip(info.get("summary", ""), 700)),
                      color=GREY)
    if cover:
        e.set_thumbnail(url=cover)
    for key, label in (("release", "Released"), ("platforms", "Platforms"), ("developer", "Developer"), ("publisher", "Publisher")):
        if info.get(key):
            e.add_field(name=label, value=str(info[key])[:1024], inline=key in ("developer", "publisher"))
    rows = info.get("web_rows") or []
    if rows:
        e.add_field(name="From", value="\n".join(f"[{clip(x['title'], 60)}]({x['link']})" for x in rows[:3])[:1024], inline=False)
    e.set_footer(text=f"Web search (SearXNG) · fetched {today()} · not checked against IGDB")
    return e


async def run_web(thread, status, step, question: str, q: dict, reason: str, chat, web) -> Optional[dict]:
    name = q["game"]
    years = asked_years(question)
    if years and not any(str(y) in name for y in years):
        name += " " + " ".join(str(y) for y in sorted(years))
    if asks_remake(question) and "remake" not in name.lower():
        name += " remake"
    topic = q.get("topic", "")
    await step(f"🌐 {reason[0].upper() + reason[1:]}. Searching the web instead… (2/4)")

    async def nothing():
        return []

    must = ""
    if years or asks_remake(question):
        must = "|".join([str(y) for y in years] + (["remake", "remaster"] if asks_remake(question) else []))
    tasks = [nothing(), web_info(name, web, chat)]
    tasks.append(web_images(web, f"{name} {topic}".strip(), must=must, n=6))
    tasks.append(web_images(web, f"{name} box art cover", must=must, n=1))
    res = await asyncio.gather(*tasks, return_exceptions=True)
    results = res[0] if isinstance(res[0], list) else []
    info = res[1] if isinstance(res[1], dict) else {"title": name}
    images = res[2] if isinstance(res[2], list) else []
    covers = res[3] if isinstance(res[3], list) else []
    tag = " ".join([str(y) for y in sorted(years) if str(y) not in info["title"]]
                   + (["remake"] if asks_remake(question) and "remake" not in info["title"].lower() else []))
    if tag:
        info["title"] = f"{info['title']} ({tag})"
    cover = (covers or images or [{}])[0].get("img", "")

    pager = Pager(web_overview_page(info, reason, cover))
    pager.pages = [working_page({"title": info["title"], "cover": cover})] + image_pages(info["title"], images)
    pager.message = await thread.send(embed=pager.render(), view=pager)
    info["cover"] = cover
    cover_job = asyncio.create_task(fill_cover(pager, info, web, None))
    await step("📰 Searching from several angles (guides, the game's wiki, sources in its home language) and reading them… (3/4)")
    results = await research(web, chat, name, topic, info.get("developer", ""), must=must)

    refs, ctx = [], []
    for n, r in enumerate(results, 1):
        refs.append(web_ref(n, r))
        ctx.append(web_ctx(n, r))

    await step("✍️ Writing the answer… (4/4)")
    answer = ""
    if ctx:
        try:
            r = await chat([
                {"role": "system", "content": WEB_ANSWER_PROMPT},
                {"role": "user", "content": f"Game: {info['title']}\nQuestion: {question}\n"
                                             f"({len(images)} pictures are already shown on the next pages.)\n\nSources:\n" + "\n\n".join(ctx)},
            ], max_tokens=700, temperature=0.3)
            answer = r["choices"][0]["message"]["content"].strip()
            if images:
                answer = _NO_PICS.sub("", answer).strip()
                answer = re.sub(r"(^|\n)([a-z])", lambda m: m.group(1) + m.group(2).upper(), answer)
                answer += f"\n\n🖼️ {len(images)} pictures from the guides are on the next pages (▶)."
        except Exception as e:
            logger.warning(f"gamefaq: web answer failed: {e}")
    if not answer:
        answer = ("I couldn't find this game in the bible or get a good answer from the web this time."
                  if not results else "I couldn't write an answer this time; the 📜 Sources tab lists the web guides I found.")

    e = discord.Embed(title=f"🌐 {info['title']}", description=clip(answer, DESC_MAX), color=ORANGE)
    if cover:
        e.set_thumbnail(url=cover)
    e.set_footer(text="Answer by Loquendo AI from the web (not in the bible yet) · 📜 Sources credits every page · ▶ pictures")
    pager.pages[0] = e
    img_refs = [f"🖼️ Picture {i}: [{clip(r.get('title', ''), 70)}]({r['link']}) · {domain(r['link'])} · found {today()}"
                for i, r in enumerate(images, 1)]
    src_info = {"title": info["title"], "source": {"url": "", "fetched": today()}}
    pager.tabs["sources"] = sources_pages(src_info, refs + img_refs, igdb=False)
    pager.working = False
    pager.tab = "answer"
    pager.pos["answer"] = 0
    await finish_cover(pager, info, cover_job)
    try:
        await status.delete()
    except discord.HTTPException:
        pass
    return memory(info["title"], question, answer, refs, ctx, web_only=True)


def memory(title: str, question: str, answer: str, refs: List[str], ctx: List[str], web_only: bool = False) -> dict:
    """What a 🎮 thread keeps for follow-ups: the answer, its numbered sources and the
    source passages it was written from (trimmed), so the bot can elaborate later."""
    passages = clip("\n\n".join(ctx), 6000)
    note = "not in the Gaming Bible, answered from the web" if web_only else "from the Gaming Bible"
    return {
        "title": title,
        "question": question,
        "answer": answer,
        "assistant": (f"[Gaming Bible answer about {title}, {note}]\n{answer}\n\nSources:\n" + "\n".join(refs)
                      + f"\n\nSource passages:\n{passages}"),
    }


FOLLOWUP_SYSTEM = """This is a 🎮 Gaming Bible thread about {title}. Your first answer in it (with its numbered sources and
the guide passages it came from) is earlier in this conversation. For follow-ups: elaborate from that answer and those
passages first and keep their [n] citations; use tools for anything they don't cover. If the message is unclear, ask
one short question back. When the user wants a brand new full lookup, tell them to start the message with !gamefaq."""


def addressed_to_others(message: discord.Message, bot_user) -> bool:
    """True when a thread message is meant for someone else: it tags people or roles but
    not the bot, or replies to another person's message."""
    if bot_user is None:
        return False
    tags_bot = any(u.id == bot_user.id for u in message.mentions)
    if tags_bot:
        return False
    if message.mention_everyone or message.role_mentions or any(u.id != bot_user.id for u in message.mentions):
        return True
    ref = message.reference.resolved if message.reference else None
    if isinstance(ref, discord.Message) and ref.author.id != bot_user.id:
        return True
    return False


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
Sources in another language: translate what you use and put that language's flag (e.g. 🇯🇵) after each fact taken from them.
If the sources don't answer it, say so plainly in one line. No more than 220 words. Plain text, short paragraphs or a short list.
Answer in the language of the question."""

WEB_ANSWER_PROMPT = ANSWER_PROMPT + """
This game is NOT in our own bible: everything comes from the web sources. Start with one short line saying so.
Only use sources about the exact version asked for (e.g. the 2026 remake, not the 1998 original) and say when they disagree.
Some sources are in another language: translate what you use, and put that language's flag (e.g. 🇯🇵) after each fact taken from them.
Pictures from an image search are already shown on the next pages (▶): never say there are no pictures, point to them instead."""


async def run(thread: discord.Thread, question: str, chat: Callable[..., Awaitable[dict]], web) -> Optional[dict]:
    """Answers in the thread. Returns what the thread should remember (see memory)."""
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
    reason = web_only_reason(game, question, q["game"])
    if reason:
        return await run_web(thread, status, step, question, q, reason, chat, web)
    await step(f"📖 Found **{game['title']}** ({game.get('year', '?')}). Reading the bible… (2/4 info, cheats, guides)")
    try:
        info = await bible("game_info", {"id": game["id"]})
    except Exception as e:
        logger.warning(f"gamefaq: game_info failed: {e}")
        info = {"title": game["title"], "first_release": str(game.get("year") or ""), "platforms": game.get("platforms") or []}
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
    cover_job = asyncio.create_task(fill_cover(pager, info, web, game["id"]))
    await step(f"🌐 Bible pages are up. Searching the web for what's missing… (3/4)")

    web_results: List[dict] = []
    images: List[dict] = []
    if web is not None:
        query = f"{info['title']} {q.get('topic', '')}".strip()
        thin = not (guides.get("excerpts") or cheats.get("sets"))
        if thin:
            await step("🌐 The bible has no guide for this yet. Searching from several angles "
                       "(guides, the game's wiki, sources in its home language)… (3/4)")
        search = (research(web, chat, info["title"], q.get("topic", ""), ", ".join(info.get("developers") or []))
                  if thin else web.search(query, num_results=5))
        got = await asyncio.gather(search,
                                   web_images(web, query, n=6) if q.get("wants_images") else asyncio.sleep(0, []),
                                   return_exceptions=True)
        if isinstance(got[0], list):
            web_results = got[0]
        else:
            logger.warning(f"gamefaq: web search failed: {got[0]}")
        images = got[1] if isinstance(got[1], list) else []
        if images:
            pager.pages += image_pages(info["title"], images)
            await pager.refresh()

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
        refs.append(web_ref(n, r))
        ctx.append(web_ctx(n, r))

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
    refs += [f"🖼️ Picture {i}: [{clip(r.get('title', ''), 70)}]({r['link']}) · {domain(r['link'])} · found {today()}"
             for i, r in enumerate(images, 1)]
    pager.tabs["sources"] = sources_pages(info, refs) + ([wp] if wp else [])
    pager.working = False
    pager.tab = "answer"
    pager.pos["answer"] = 0  # always open on the answer
    await finish_cover(pager, info, cover_job)
    try:
        await status.delete()
    except discord.HTTPException:
        pass
    year = (info.get("first_release") or "")[:4]
    return memory(info["title"] + (f" ({year})" if year else ""), question, answer, refs, ctx)
