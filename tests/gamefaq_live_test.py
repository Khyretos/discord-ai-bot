"""Live !gamefaq test in Discord: a test bot (YAGPDB "Loquendo") posts the questions in
one channel, one at a time; the AI bot must open a 🎮 thread and finish a paged answer.
Run on kireserver with TEST_ALLOWED_BOT_IDS set on the AI bot. The token is read from
stdin, never printed.

    docker inspect yagpdb-bot --format '{{range .Config.Env}}{{println .}}{{end}}' \
      | grep ^YAGPDB_BOTTOKEN= | cut -d= -f2- | python3 gamefaq_live_test.py <channel id> [only-index,...]
"""

import json
import sys
import time
import urllib.error
import urllib.request

API = "https://discord.com/api/v10"
GUILD = "155575978536468480"
AI_BOT = "1579128257008247096"

QUESTIONS = [
    ("NES", "!gamefaq How do I get 99 lives in Contra on the NES?"),
    ("SNES", "!gamefaq Donkey Kong Country cheat code for infinite lives"),
    ("N64", "!gamefaq Cheat code for infinite health in Donkey Kong 64"),
    ("PS2", "!gamefaq GTA San Andreas cheat for full health and armor on PS2"),
    ("PS1", "!gamefaq How do I get an ultimate Digimon in Digimon World 1 on PS1?"),
    ("Genesis", "!gamefaq Sonic the Hedgehog 2 level select code"),
    ("Game Boy", "!gamefaq How do I catch Mew in Pokemon Red?"),
    ("PC", "!gamefaq God mode cheat in Doom 1993 on PC"),
    ("GameCube", "!gamefaq How do I unlock Mewtwo in Super Smash Bros. Melee?"),
    ("GBA", "!gamefaq Where do I catch Rayquaza in Pokemon Emerald?"),
    ("Switch 2 web", "!game-faq Show me pictures of the Gold Skulltula locations in the Ocarina of Time remake (2026)"),
]

TOKEN = sys.stdin.read().strip()
if not TOKEN.lower().startswith("bot "):
    TOKEN = "Bot " + TOKEN
CHANNEL = sys.argv[1]
ONLY = {int(x) for x in sys.argv[2].split(",")} if len(sys.argv) > 2 else None


def call(method, path, body=None):
    headers = {"Authorization": TOKEN, "User-Agent": "DiscordBot (kk-live-test, 1.0)"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    for _ in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(float(json.loads(e.read() or b"{}").get("retry_after", 2)) + 0.5)
                continue
            raise RuntimeError(f"{method} {path}: HTTP {e.code} {e.read()[:200]!r}")
    raise RuntimeError("rate limited")


def wait_thread(msg_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        m = call("GET", f"/channels/{CHANNEL}/messages/{msg_id}")
        if m.get("thread"):
            return m["thread"]["id"]
        time.sleep(3)
    return None


def wait_done(thread_id, timeout=480):
    """Wait until the pager message (the one with buttons) has its answer."""
    end = time.time() + timeout
    last = None
    while time.time() < end:
        msgs = call("GET", f"/channels/{thread_id}/messages?limit=20")
        for m in msgs:
            if m["author"]["id"] != AI_BOT:
                continue
            for e in m.get("embeds") or []:
                if m.get("components"):
                    last = (m, e)
                    foot = (e.get("footer") or {}).get("text", "")
                    if "still working" not in foot and not (e.get("description") or "").startswith("✍️"):
                        return m, e, msgs
                if "went wrong" in (m.get("content") or "") or "couldn't find" in (e.get("description") or ""):
                    return m, e, msgs
        time.sleep(5)
    return (last or (None, None)) + (None,)


def buttons(m):
    return [c.get("label") for row in m.get("components") or [] for c in row.get("components") or []]


results = []
for i, (platform, q) in enumerate(QUESTIONS):
    if ONLY and i not in ONLY:
        continue
    t0 = time.time()
    posted = call("POST", f"/channels/{CHANNEL}/messages", {"content": q})
    tid = wait_thread(posted["id"])
    if not tid:
        results.append((platform, q, "FAIL no thread", None, 0))
        print(f"[{i}] {platform}: FAIL no thread", flush=True)
        continue
    m, e, _ = wait_done(tid)
    secs = int(time.time() - t0)
    link = f"https://discord.com/channels/{GUILD}/{tid}"
    if not e:
        verdict = "FAIL no answer"
    else:
        foot = (e.get("footer") or {}).get("text", "")
        btn = buttons(m)
        ok = m.get("components") and "still working" not in foot and "Game info" in btn and "Sources" in btn
        verdict = "PASS" if ok else "FAIL " + foot[:80]
        thumb = bool((e.get("thumbnail") or {}).get("url"))
        print(f"[{i}] {platform}: {verdict} {secs}s {link}\n    title: {e.get('title')} cover={thumb} buttons={btn}\n    footer: {foot[:160]}\n    text: {(e.get('description') or '')[:300]!r}", flush=True)
    results.append((platform, q, verdict, link, secs))

print("\nSUMMARY")
for platform, q, verdict, link, secs in results:
    print(f"{verdict:6} {platform:10} {secs:4}s {link}  {q}")
print(f"{sum(1 for r in results if r[2] == 'PASS')}/{len(results)} pass")
