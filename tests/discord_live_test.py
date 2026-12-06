"""Live test in Discord: a test bot (YAGPDB "Loquendo") posts real messages
and forum posts; the AI bot must answer them. Run on kireserver.

The token is read from stdin (piped from `docker inspect`), never printed.
    docker inspect yagpdb-bot --format '{{range .Config.Env}}{{println .}}{{end}}' \
      | grep ^YAGPDB_BOTTOKEN= | cut -d= -f2- | python3 discord_live_test.py <cmd> <fixtures>
cmd: whoami | run
"""

import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

API = "https://discord.com/api/v10"
GUILD = "155575978536468480"
AI_CHAT = "1579141888945164421"
FORUM = "1477673647689699408"
AI_BOT = "1579128257008247096"
GENERAL = "155575978536468480"   # 💬│general
VALHEIM = "1236055768260939807"   # ⛏│valheim

TOKEN = sys.stdin.read().strip()
if not TOKEN.lower().startswith("bot "):
    TOKEN = "Bot " + TOKEN
CMD = sys.argv[1]
FIX = sys.argv[2] if len(sys.argv) > 2 else "."
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else {"chat", "tools", "ask", "search", "pdf", "image", "roleplay"}


def call(method, path, body=None, files=None):
    headers = {"Authorization": TOKEN, "User-Agent": "DiscordBot (kk-live-test, 1.0)"}
    data = None
    if files:
        boundary = uuid.uuid4().hex
        parts = []
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
            f"Content-Type: application/json\r\n\r\n{json.dumps(body)}\r\n".encode()
        )
        for i, path_ in enumerate(files):
            name = os.path.basename(path_)
            ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
            with open(path_, "rb") as f:
                content = f.read()
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="files[{i}]"; '
                f'filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
                + content
                + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode())
        data = b"".join(parts)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    for attempt in range(5):
        req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(float(json.loads(e.read()).get("retry_after", 2)) + 0.5)
                continue
            raise RuntimeError(f"{method} {path}: {e.code} {e.read()[:300]!r}")
    raise RuntimeError("rate limited")


def link(channel_id, message_id=None):
    return f"https://discord.com/channels/{GUILD}/{channel_id}" + (f"/{message_id}" if message_id else "")


def wait_for_ai(channel_id, after_id, want=1, timeout=180):
    """Wait until the AI (bot user or its webhooks) has posted `want` messages
    after `after_id`, and has been quiet for 8 s."""
    seen, last_new, start = [], time.time(), time.time()
    while time.time() - start < timeout:
        msgs = call("GET", f"/channels/{channel_id}/messages?after={after_id}&limit=50") or []
        ai = [m for m in msgs if (m["author"]["id"] == AI_BOT or m.get("webhook_id"))
              and m.get("type", 0) in (0, 19)]  # skip the thread-starter system message
        if len(ai) > len(seen):
            seen, last_new = ai, time.time()
        if len(seen) >= want and time.time() - last_new > 8:
            break
        time.sleep(3)
    return sorted(seen, key=lambda m: int(m["id"]))


def text_of(m):
    t = m.get("content") or ""
    for e in m.get("embeds", []):
        t += " [embed] " + " | ".join(
            x for x in [e.get("title"), e.get("description")]
            + [f"{f['name']}: {f['value']}" for f in e.get("fields", [])] if x
        )
    return " ".join(t.split())


def show(label, msgs):
    print(f"  {label}: {len(msgs)} AI message(s)")
    for m in msgs:
        who = m["author"].get("username")
        print(f"    - {who}: {text_of(m)[:400]}")


def find_thread_for(message_id):
    # a thread started from a message has the same id as the message
    return message_id


def main():
    me = call("GET", "/users/@me")
    if CMD == "whoami":
        print("test bot:", me["username"], me["id"])
        forum = call("GET", f"/channels/{FORUM}")
        print("forum:", forum["name"], {t["name"]: t["id"] for t in forum.get("available_tags", [])})
        return
    forum = call("GET", f"/channels/{FORUM}")
    tags = {t["name"]: t["id"] for t in forum.get("available_tags", [])}
    results = []

    def check(name, ok):
        results.append((name, ok))
        print(f"  {'PASS' if ok else 'FAIL'}: {name}")

    # 1. ai-chat
    if "chat" in ONLY:
        print("\n== 💬 ai-chat")
        m = call("POST", f"/channels/{AI_CHAT}/messages",
                 {"content": "[live test] Hola! Me llamo Kees y mi juego favorito es Valheim. ¿Qué debería construir primero?"})
        thread_id = find_thread_for(m["id"])
        time.sleep(4)
        replies = wait_for_ai(thread_id, m["id"])
        show("first reply", replies)
        follow = call("POST", f"/channels/{thread_id}/messages", {"content": "¿Cómo me llamo y cuál es mi juego favorito?"})
        r2 = wait_for_ai(thread_id, follow["id"])
        show("follow-up", r2)
        print("  thread:", link(thread_id))
        check("chat answers in its own thread", bool(replies))
        check("chat remembers name and game", any("kees" in text_of(x).lower() and "valheim" in text_of(x).lower() for x in r2))

    # 1b. ai-chat tools
    if "tools" in ONLY:
        print("\n== 💬 ai-chat tools")
        cases = [
            ("[live test] What is the newest Godot release right now?", "web search", "godot"),
            ("[live test] In Python, how do I sort a list of dicts by one key?", "Stack Overflow", "sort"),
            ("[live test] Where and when was Alan Turing born?", "offline Wikipedia", "1912"),
            ("[live test] Hey, how are you doing today?", None, ""),
        ]
        for q, tool, word in cases:
            m = call("POST", f"/channels/{AI_CHAT}/messages", {"content": q})
            time.sleep(4)
            r = wait_for_ai(m["id"], m["id"], timeout=200)
            show(q[12:50], r)
            print("  thread:", link(m["id"]))
            a = " ".join(text_of(x) for x in r)
            if tool:
                check(f"{q[12:40]}… uses {tool}", tool in a and word in a.lower())
            else:
                check("small talk: no tools line", bool(r) and "🔧" not in a)

    # 1c. !ask in normal channels
    if "ask" in ONLY:
        for chan, label, q, word in (
            (GENERAL, "💬│general", "What is the newest stable Godot release?", "godot"),
            (VALHEIM, "⛏│valheim", "What is the best early-game food in Valheim?", "valheim"),
        ):
            print(f"\n== !ask in {label}")
            m = call("POST", f"/channels/{chan}/messages", {"content": f"!ask [live test] {q}"})
            time.sleep(5)
            r = wait_for_ai(m["id"], m["id"], timeout=200)
            show("answer", r)
            follow = call("POST", f"/channels/{m['id']}/messages",
                          {"content": "In one sentence: what is my question about?"})
            r2 = wait_for_ai(m["id"], follow["id"], timeout=200)
            show("follow-up", r2)
            print("  thread:", link(m["id"]))
            check(f"!ask in {label} opens a thread and answers", word in " ".join(text_of(x) for x in r).lower())
            check(f"!ask in {label} follow-up continues", word in " ".join(text_of(x) for x in r2).lower())

    # 2. search
    if "search" in ONLY:
        print("\n== 🧵 search")
        t = call("POST", f"/channels/{FORUM}/threads", {
            "name": "[live test] Latest Godot release",
            "applied_tags": [tags["search"]],
            "message": {"content": "What is the latest stable release of the Godot engine and what are its headline features?"},
        })
        r = wait_for_ai(t["id"], t["id"], want=2)
        show("answer", r)
        follow = call("POST", f"/channels/{t['id']}/messages", {"content": "And when is the next version expected?"})
        r2 = wait_for_ai(t["id"], follow["id"], want=2)
        show("follow-up", r2)
        print("  thread:", link(t["id"]))
        allt = " ".join(text_of(x) for x in r).lower()
        check("search cites sources and links", "[1]" in allt and "http" in allt)
        f2 = " ".join(text_of(x) for x in r2).lower()
        lead = text_of(r2[0]).lower()[:400] if r2 else ""
        print("  follow-up opening:", lead[:200])
        check("search follow-up answers the new question (next version)", any(w in lead for w in ("4.8", "next", "expected", "upcoming")))

    # 3. docs: PDF
    if "pdf" in ONLY:
        print("\n== 🧵 docs (PDF)")
        t = call("POST", f"/channels/{FORUM}/threads", {
            "name": "[live test] Game server handbook (PDF)",
            "applied_tags": [tags["docs"]],
            "message": {"content": "Summarize this handbook."},
        }, files=[f"{FIX}/handbook.pdf"])
        r = wait_for_ai(t["id"], t["id"], want=1)
        show("summary", r)
        follow = call("POST", f"/channels/{t['id']}/messages", {"content": "What time does the Valheim server restart, and what is the 2027 donation goal?"})
        r2 = wait_for_ai(t["id"], follow["id"])
        show("follow-up", r2)
        print("  thread:", link(t["id"]))
        a = " ".join(text_of(x) for x in r2).lower()
        check("pdf summary posted", any("valheim" in text_of(x).lower() for x in r))
        check("pdf follow-up facts (05:30, 600)", "05:30" in a and "600" in a)

    # 4. docs: image
    if "image" in ONLY:
        print("\n== 🧵 docs (image)")
        t = call("POST", f"/channels/{FORUM}/threads", {
            "name": "[live test] Café receipt (image)",
            "applied_tags": [tags["docs"]],
            "message": {"content": "How much did I pay in total and for what?"},
        }, files=[f"{FIX}/receipt.png"])
        r = wait_for_ai(t["id"], t["id"], want=1)
        show("reading", r)
        print("  thread:", link(t["id"]))
        a = " ".join(text_of(x) for x in r)
        check("image read (13.70)", "13.70" in a or "13,70" in a)

    # 5. role-play
    if "roleplay" in ONLY:
        print("\n== 🧵 role-play")
        t = call("POST", f"/channels/{FORUM}/threads", {
            "name": "[live test] Whispered Lies",
            "applied_tags": [tags["role-play"]],
            "message": {"content": "*I shake the rain off my coat and sit down across from you.* Detective, you wanted to see me?"},
        }, files=[f"{FIX}/card.png"])
        r = wait_for_ai(t["id"], t["id"], want=2, timeout=300)
        show("opening", r)
        follow = call("POST", f"/channels/{t['id']}/messages", {"content": "What case are you working on right now? Keep it short."})
        r2 = wait_for_ai(t["id"], follow["id"], want=1, timeout=240)
        show("follow-up", r2)
        print("  thread:", link(t["id"]))
        names = {x["author"].get("username") for x in r + r2 if x.get("webhook_id")}
        check("role-play replies as the character (webhook)", any("eleanor" in (n or "").lower() for n in names))
        check("role-play answers the follow-up", bool(r2))

    print("\n===== SUMMARY")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")


main()
