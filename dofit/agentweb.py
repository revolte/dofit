"""The agent's page: a chat that works on the computer and on a phone's browser.

`dofit agent` serves it on this computer only. `dofit agent --lan` also serves the home
network, so a phone on the same Wi-Fi can open it: the terminal shows the address and a
6-digit pairing code that the phone asks for once. A paired browser keeps a long random key
in a cookie. Every request needs that key (or the pairing), and actions that send mail or
change files wait for the Approve button on the page.

The connection on the home network is plain HTTP, like the model server's own page: fine at
home, not on a public Wi-Fi. `--forget-devices` makes every paired browser pair again.

Other programs can use the agent too: POST /api/ask with {"text": "..."} and the header
"Authorization: Bearer KEY" (the key is `web_token` in ~/.config/dofit/agent.json). The
answer comes back as JSON; anything that needs a yes shows up on the page for approval.
"""
import hmac
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .agent import APPROVAL_WAIT, ModelError, save_config

COOKIE = "dofit_agent"


def data_dir():
    if os.environ.get("DOFIT_AGENT_DATA"):
        return os.path.abspath(os.path.expanduser(os.environ["DOFIT_AGENT_DATA"]))
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "dofit", "agent")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                        "dofit", "agent")


def lan_ip():
    """This computer's address on the home network (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Chat:
    def __init__(self, cid, title="New chat", history=None, log=None, updated=None):
        self.id, self.title = cid, title
        self.history = history or []         # what the model sees
        self.log = log or []                 # what the page shows
        self.updated = updated or time.time()
        self.events, self.seq = [], 0        # live events of the current answer
        self.cond = threading.Condition()
        self.running = False
        self.stop = False
        self.live = ""
        self.status = ""
        self.pending = {}                    # action id -> [threading.Event, answer]

    def to_json(self):
        return {"id": self.id, "title": self.title, "history": self.history, "log": self.log,
                "updated": self.updated}

    def push(self, ev):
        with self.cond:
            self.seq += 1
            ev["seq"] = self.seq
            self.events.append(ev)
            del self.events[:-2000]
            self.cond.notify_all()

    def add_log(self, item):
        self.log.append(item)
        self.push({"type": "log", "index": len(self.log) - 1, "item": item})

    def set_log(self, index, item):
        self.log[index] = item
        self.push({"type": "log", "index": index, "item": item})

    def wait_events(self, after, timeout=25):
        with self.cond:
            if self.seq <= after:
                self.cond.wait(timeout)
            return [e for e in self.events if e["seq"] > after], self.seq


class Hub:
    """All chats, their answers and the approvals they wait for."""

    def __init__(self, agent, folder=None):
        self.agent = agent
        self.folder = folder or os.path.join(data_dir(), "chats")
        os.makedirs(self.folder, exist_ok=True)
        self.chats = {}
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()     # one answer at a time: the model has one slot
        for name in os.listdir(self.folder):
            if name.endswith(".json"):
                try:
                    with open(os.path.join(self.folder, name), encoding="utf-8") as f:
                        d = json.load(f)
                    c = Chat(d["id"], d.get("title", "Chat"), d.get("history"), d.get("log"), d.get("updated"))
                    for item in c.log:            # answers cut off when the server stopped
                        if item.get("type") == "confirm" and item.get("state") == "pending":
                            item["state"] = "expired"
                    self.chats[c.id] = c
                except (OSError, ValueError, KeyError):
                    continue

    def save(self, chat):
        path = os.path.join(self.folder, f"{chat.id}.json")
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(chat.to_json(), f, ensure_ascii=False)
        os.replace(tmp, path)

    def new(self):
        c = Chat(secrets.token_hex(6))
        with self.lock:
            self.chats[c.id] = c
        return c

    def delete(self, cid):
        with self.lock:
            c = self.chats.pop(cid, None)
        if c:
            c.stop = True
            for ev in c.pending.values():
                ev[0].set()
            try:
                os.unlink(os.path.join(self.folder, f"{cid}.json"))
            except OSError:
                pass
        return c is not None

    def listing(self):
        return sorted(({"id": c.id, "title": c.title, "updated": c.updated, "running": c.running}
                       for c in self.chats.values()), key=lambda x: -x["updated"])

    # ---------------------------------------------------------------- answers --
    def start(self, chat, text):
        with chat.cond:
            if chat.running:
                return False
            chat.running, chat.stop = True, False
        if not chat.history:
            chat.title = " ".join(text.split())[:60]
        chat.history.append({"role": "user", "content": text})
        chat.add_log({"type": "user", "text": text})
        chat.updated = time.time()
        threading.Thread(target=self._run, args=(chat,), daemon=True).start()
        return True

    def _status(self, chat, text):
        chat.status = text
        chat.push({"type": "status", "text": text})

    def _flush_live(self, chat):
        if chat.live.strip():
            chat.add_log({"type": "answer", "text": chat.live.strip(), "partial": True})
        chat.live = ""
        chat.push({"type": "live_reset"})

    def _emit(self, chat, ev):
        t = ev["type"]
        if t == "delta":
            chat.live += ev["text"]
            if chat.status:
                self._status(chat, "")
            chat.push({"type": "delta", "text": ev["text"]})
        elif t == "think":
            if chat.status != "Thinking":
                self._status(chat, "Thinking")
        elif t == "retract":
            chat.live = ""
            chat.push({"type": "live_reset"})
        elif t == "confirm":
            self._flush_live(chat)
            chat.pending[ev["id"]] = [threading.Event(), False]    # before the card shows: a click can come at once
            chat.add_log({"type": "confirm", "id": ev["id"], "title": ev["title"],
                          "detail": ev["detail"], "state": "pending"})
            self._status(chat, "Waiting for your answer")
            self.save(chat)
        elif t == "decided":
            for i, item in enumerate(chat.log):
                if item.get("type") == "confirm" and item.get("id") == ev["id"]:
                    chat.set_log(i, dict(item, state="approved" if ev["ok"] else "declined"))
            self.save(chat)
        elif t == "tool":
            self._flush_live(chat)
            chat.add_log({"type": "tool", "id": ev["id"], "title": ev["title"], "state": "running"})
            self._status(chat, "")
        elif t == "tool_done":
            for i, item in enumerate(chat.log):
                if item.get("type") == "tool" and item.get("id") == ev["id"]:
                    chat.set_log(i, dict(item, state="error" if ev["error"] else "done",
                                         summary=ev["summary"] if ev["error"] else ""))
            self._status(chat, "Thinking")
        elif t == "answer":
            chat.live = ""
            chat.push({"type": "live_reset"})
            if ev["text"].strip():
                chat.add_log({"type": "answer", "text": ev["text"].strip()})

    def _approve(self, chat, action):
        ev = chat.pending.setdefault(action["id"], [threading.Event(), False])[0]
        deadline = time.time() + APPROVAL_WAIT
        while not ev.wait(1):
            if chat.stop or time.time() > deadline:
                break
        return chat.pending.pop(action["id"], [None, False])[1]

    def answer_action(self, chat, action_id, ok):
        slot = chat.pending.get(action_id)
        if not slot:
            return False
        slot[1] = bool(ok)
        slot[0].set()
        return True

    def _run(self, chat):
        try:
            if self.model_lock.locked():
                self._status(chat, "Waiting for another answer to finish")
            with self.model_lock:
                self._status(chat, "Thinking")
                new = self.agent.answer(chat.history, lambda e: self._emit(chat, e),
                                        lambda a: self._approve(chat, a), stop=lambda: chat.stop)
                chat.history += new
                if chat.stop:
                    self._flush_live(chat)
                    chat.add_log({"type": "error", "text": "Stopped."})
        except ModelError as e:
            self._flush_live(chat)
            chat.history.pop()                     # the question can be asked again
            chat.add_log({"type": "error", "text": str(e)})
        except Exception as e:                     # noqa: BLE001 - shown on the page, not lost
            self._flush_live(chat)
            chat.add_log({"type": "error", "text": f"{type(e).__name__}: {e}"})
        finally:
            chat.running = False
            chat.updated = time.time()
            self._status(chat, "")
            chat.push({"type": "done"})
            self.save(chat)

    def ask(self, text, cid=None, timeout=900):
        """For programs: one answer, waited for. Returns (chat, answer text or None)."""
        chat = self.chats.get(cid) if cid else None
        chat = chat or self.new()
        if not self.start(chat, text):
            return chat, None
        end = time.time() + timeout
        while chat.running and time.time() < end:
            time.sleep(0.2)
        answers = [i["text"] for i in chat.log if i["type"] == "answer"]
        return chat, (answers[-1] if answers and not chat.running else None)


class Pairing:
    """A 6-digit code a new device types once. Five wrong codes make a new one and pause
    pairing for a minute, so guessing would take months."""
    PAUSE = 60

    def __init__(self, announce=print):
        self.announce = announce
        self.lock = threading.Lock()
        self.fails = 0
        self.code = ""
        self.paused_until = 0.0
        self.renew()

    def renew(self):
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self.fails = 0

    def check(self, code):
        with self.lock:
            if time.time() < self.paused_until:
                return False
            if hmac.compare_digest(str(code).strip(), self.code):
                self.renew()
                self.announce(f"A device paired. Code for the next one: {self.code}")
                return True
            self.fails += 1
            if self.fails >= 5:
                self.renew()
                self.paused_until = time.time() + self.PAUSE
                self.announce(f"Five wrong pairing codes: pairing paused for a minute, "
                              f"then the code is {self.code}")
            return False


def make_handler(hub, token, pairing):
    def entry_page(msg):
        # without --lan there is no code to type: say where the way in is instead
        return (PAIR_PAGE if pairing else OPEN_PAGE).replace("{msg}", msg)

    class H(BaseHTTPRequestHandler):
        server_version = f"dofit-agent/{__version__}"

        def log_message(self, fmt, *a):
            pass

        # ------------------------------------------------------------ helpers --
        def _send(self, code, body, ctype="application/json", headers=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _cookie_header(self):
            return (f"{COOKIE}={token}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict")

        def _authed(self):
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), token):
                return "bearer"
            for part in self.headers.get("Cookie", "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE and hmac.compare_digest(v, token):
                    return "cookie"
            return None

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 2_000_000:
                raise ValueError("too large")
            raw = self.rfile.read(n) if n else b"{}"
            d = json.loads(raw or b"{}")
            if not isinstance(d, dict):
                raise ValueError("expected an object")
            return d

        # -------------------------------------------------------------- routes --
        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path in ("/manifest.webmanifest", "/icon.svg"):
                return self._send(200, MANIFEST if u.path.endswith("manifest") else ICON,
                                  "application/manifest+json" if u.path.endswith("manifest") else "image/svg+xml")
            if u.path == "/" and "token" in q:
                if hmac.compare_digest(q["token"][0], token):
                    return self._send(303, b"", "text/plain",
                                      {"Location": "/", "Set-Cookie": self._cookie_header()})
                return self._send(403, entry_page("That link's key is not right."), "text/html")
            who = self._authed()
            if u.path == "/":
                if not who:
                    return self._send(200, entry_page(""), "text/html")
                return self._send(200, PAGE, "text/html",
                                  {"Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; "
                                   "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'"})
            if not who:
                return self._send(401, {"error": "not paired"})
            if u.path == "/api/chats":
                return self._send(200, {"chats": hub.listing(), "tools": list(hub.agent.toolbox.tools),
                                        "accounts": list(hub.agent.toolbox.mailboxes)})
            m = re.fullmatch(r"/api/chats/([0-9a-f]+)(/events)?", u.path)
            if m and m.group(1) in hub.chats:
                c = hub.chats[m.group(1)]
                if m.group(2):
                    after = int((q.get("after") or ["0"])[0])
                    evs, seq = c.wait_events(after)
                    return self._send(200, {"events": evs, "seq": seq, "running": c.running})
                return self._send(200, {"id": c.id, "title": c.title, "log": c.log, "seq": c.seq,
                                        "running": c.running, "live": c.live, "status": c.status})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            try:
                d = self._body()
            except (ValueError, OSError):
                return self._send(400, {"error": "bad request"})
            if u.path == "/api/pair":
                if self.headers.get("X-Dofit") != "1":
                    return self._send(403, {"error": "forbidden"})
                if pairing and pairing.check(d.get("code", "")):
                    return self._send(200, {"ok": True}, headers={"Set-Cookie": self._cookie_header()})
                return self._send(403, {"error": "wrong code"})
            who = self._authed()
            if not who:
                return self._send(401, {"error": "not paired"})
            if who == "cookie" and self.headers.get("X-Dofit") != "1":
                return self._send(403, {"error": "forbidden"})      # forms from other sites
            if u.path == "/api/ask":
                text = str(d.get("text", "")).strip()
                if not text:
                    return self._send(400, {"error": "no text"})
                chat, ans = hub.ask(text, d.get("chat"))
                if ans is None:
                    return self._send(409 if chat.running else 502,
                                      {"chat": chat.id, "error": "busy" if chat.running else
                                       next((i["text"] for i in reversed(chat.log) if i["type"] == "error"), "no answer")})
                return self._send(200, {"chat": chat.id, "answer": ans})
            if u.path == "/api/chats":
                c = hub.new()
                return self._send(200, {"id": c.id})
            m = re.fullmatch(r"/api/chats/([0-9a-f]+)/(send|approve|stop)", u.path)
            if not m or m.group(1) not in hub.chats:
                return self._send(404, {"error": "not found"})
            c = hub.chats[m.group(1)]
            if m.group(2) == "send":
                text = str(d.get("text", "")).strip()
                if not text:
                    return self._send(400, {"error": "no text"})
                if not hub.start(c, text):
                    return self._send(409, {"error": "busy"})
                return self._send(200, {"ok": True})
            if m.group(2) == "approve":
                if not hub.answer_action(c, str(d.get("id", "")), d.get("ok") is True):
                    return self._send(409, {"error": "this action is no longer waiting"})
                return self._send(200, {"ok": True})
            c.stop = True
            return self._send(200, {"ok": True})

        def do_DELETE(self):
            who = self._authed()
            if not who:
                return self._send(401, {"error": "not paired"})
            if who == "cookie" and self.headers.get("X-Dofit") != "1":
                return self._send(403, {"error": "forbidden"})
            m = re.fullmatch(r"/api/chats/([0-9a-f]+)", urllib.parse.urlparse(self.path).path)
            if m and hub.delete(m.group(1)):
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})

    return H


def get_token(cfg, forget=False):
    if forget or not cfg.get("web_token"):
        cfg["web_token"] = secrets.token_urlsafe(24)
        save_config(cfg)
    return cfg["web_token"]


def make_server(agent, cfg, lan=False, port=8090, announce=print, folder=None, forget=False):
    token = get_token(cfg, forget)
    hub = Hub(agent, folder)
    pairing = Pairing(announce) if lan else None
    srv = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port), make_handler(hub, token, pairing))
    srv.daemon_threads = True
    srv.hub, srv.token, srv.pairing = hub, token, pairing
    return srv


def serve(agent, cfg, lan=False, port=8090, browser=True, forget=False):
    try:
        srv = make_server(agent, cfg, lan, port, forget=forget)
    except OSError as e:
        print(f"cannot use port {port}: {e}. Try --port {port + 1}.", file=sys.stderr)
        return 1
    local = f"http://127.0.0.1:{port}/?token={srv.token}"
    print(f"dofit agent: open {local}", flush=True)
    if lan:
        ip = lan_ip()
        print(f"On your phone (same Wi-Fi): open http://{ip}:{port} and enter the code {srv.pairing.code}")
        print("Then use the browser menu's 'Add to Home screen' to get an icon.")
    print(f"Model: {agent.server}. Tools: {', '.join(agent.toolbox.tools)}. Ctrl-C stops.", flush=True)
    if browser:
        try:
            webbrowser.open(local)
        except webbrowser.Error:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        srv.server_close()
    return 0


ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96"><rect width="96" height="96" rx="22"
fill="#1f6f5c"/><circle cx="48" cy="44" r="22" fill="none" stroke="#fff" stroke-width="7"/>
<circle cx="40" cy="42" r="4" fill="#fff"/><circle cx="56" cy="42" r="4" fill="#fff"/>
<path d="M30 72h36" stroke="#fff" stroke-width="7" stroke-linecap="round"/></svg>"""

MANIFEST = json.dumps({"name": "Dofit agent", "short_name": "Agent", "start_url": "/", "display": "standalone",
                       "background_color": "#111", "theme_color": "#1f6f5c",
                       "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}]})

HEAD = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#1f6f5c"><link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg"><title>Dofit agent</title>
<style>
:root{--bg:#f6f6f4;--fg:#1b1b1b;--muted:#6b6b6b;--card:#fff;--line:#ddd;--accent:#1f6f5c;--me:#dff0ea;--warn:#a35b00}
@media (prefers-color-scheme:dark){:root{--bg:#131414;--fg:#ececec;--muted:#9a9a9a;--card:#1e2020;--line:#333;--me:#1d3a32;--warn:#e0a050}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
button,select,textarea,input{font:inherit;color:inherit}
button{border:1px solid var(--line);background:var(--card);border-radius:10px;padding:.45em .9em;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
</style>"""

OPEN_PAGE = HEAD + """</head><body><main style="max-width:420px;margin:auto;padding:24px">
<h2>Dofit agent</h2><p style="color:var(--warn)">{msg}</p>
<p>This browser has no key for the agent yet. Open the link that <code>dofit agent</code> printed in
the terminal (it ends in <code>?token=...</code>), or stop the agent and start <code>dofit agent</code>
again: it opens this page with the key.</p>
<p style="color:var(--muted)">For a phone or another computer, start <code>dofit agent --lan</code>:
it shows a 6-digit code to type here.</p></main></body></html>"""

PAIR_PAGE = HEAD + """</head><body><main style="max-width:420px;margin:auto;padding:24px">
<h2>Dofit agent</h2><p>Type the 6-digit code shown in the terminal on the computer.</p>
<p style="color:var(--warn)">{msg}</p><p style="color:var(--muted)">After five wrong codes, wait a minute and use the new code.</p>
<form id="f"><input id="c" inputmode="numeric" autocomplete="one-time-code" maxlength="6"
 style="font-size:28px;letter-spacing:8px;width:9em;padding:.3em;border:1px solid var(--line);border-radius:10px;background:var(--card)">
<p><button class="primary">Pair this device</button></p></form><p id="m" style="color:var(--warn)"></p>
<script>
document.getElementById('f').onsubmit=async e=>{e.preventDefault();
 const r=await fetch('/api/pair',{method:'POST',headers:{'Content-Type':'application/json','X-Dofit':'1'},
  body:JSON.stringify({code:document.getElementById('c').value})});
 if(r.ok)location.href='/';else document.getElementById('m').textContent='That code is not right. Check the terminal.';};
</script></main></body></html>"""

PAGE = HEAD + """<style>
header{display:flex;gap:8px;align-items:center;padding:8px 10px;padding-top:max(8px,env(safe-area-inset-top));border-bottom:1px solid var(--line);background:var(--card)}
header select{flex:1;min-width:0;padding:.4em;border:1px solid var(--line);border-radius:10px;background:var(--bg)}
#log{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:92%;padding:.6em .85em;border-radius:14px;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere}
.user{align-self:flex-end;background:var(--me)}
.answer{align-self:flex-start;background:var(--card);border:1px solid var(--line)}
.answer.partial{color:var(--muted);font-size:.93em}
.tool{align-self:flex-start;color:var(--muted);font-size:.88em;padding:0 .3em}
.tool.error{color:var(--warn)}
.error{align-self:stretch;color:var(--warn);font-size:.92em}
.confirm{align-self:stretch;background:var(--card);border:2px solid var(--accent);border-radius:14px;padding:.7em}
.confirm pre{white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere;background:var(--bg);padding:.6em;border-radius:8px;max-height:50vh;overflow:auto;font:14px/1.4 ui-monospace,Menlo,monospace}
.confirm .state{font-weight:600}
.confirm .row{display:flex;gap:8px}.confirm .row button{flex:1;padding:.7em}
pre.code{background:var(--bg);padding:.5em;border-radius:8px;overflow-x:auto;white-space:pre}
a{color:var(--accent)}
#status{color:var(--muted);font-size:.88em;padding:0 14px;min-height:1.3em}
form{display:flex;gap:8px;padding:8px 10px;padding-bottom:max(8px,env(safe-area-inset-bottom));border-top:1px solid var(--line);background:var(--card)}
textarea{flex:1;resize:none;border:1px solid var(--line);border-radius:12px;padding:.55em .7em;background:var(--bg);max-height:40vh}
.empty{color:var(--muted);margin:auto;text-align:center;max-width:24em}
</style></head><body>
<header><select id="chats" aria-label="Chats"></select><button id="new" title="New chat">New</button>
<button id="del" title="Delete this chat">Delete</button></header>
<div id="log"></div><div id="status"></div>
<form id="f"><textarea id="q" rows="1" placeholder="Ask, or tell the agent what to do"></textarea>
<button class="primary" id="go">Send</button></form>
<script>
const $=id=>document.getElementById(id);
const H={'Content-Type':'application/json','X-Dofit':'1'};
let cur=null,seq=0,running=false,live=null,info={tools:[],accounts:[]},gen=0;
async function api(path,opt){const r=await fetch(path,Object.assign({headers:H},opt||{}));
 if(r.status==401){location.href='/';throw new Error('not paired');}return r;}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function md(t){let parts=String(t).split(/```[\\w-]*\\n?/),out='';
 parts.forEach((p,i)=>{if(i%2){out+='<pre class="code">'+esc(p.replace(/\\n$/,''))+'</pre>';return;}
  let h=esc(p).replace(/`([^`\\n]+)`/g,'<code>$1</code>').replace(/\\*\\*([^*\\n]+)\\*\\*/g,'<b>$1</b>')
   .replace(/(https?:\\/\\/[^\\s<>"')\\]]+)/g,'<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>');
  out+=h;});return out;}
function node(item,i){const d=document.createElement('div');d.dataset.i=i;
 if(item.type=='user'){d.className='msg user';d.textContent=item.text;}
 else if(item.type=='answer'){d.className='msg answer'+(item.partial?' partial':'');d.innerHTML=md(item.text);}
 else if(item.type=='tool'){d.className='tool'+(item.state=='error'?' error':'');
  d.textContent=(item.state=='running'?'\\u2026 ':item.state=='error'?'\\u26a0 ':'\\u2713 ')+item.title+(item.summary?' - '+item.summary:'');}
 else if(item.type=='confirm'){d.className='confirm';
  const st={pending:'',approved:'Approved',declined:'Declined',expired:'No longer waiting'}[item.state]||item.state;
  d.innerHTML='<div><b>'+esc(item.title)+'</b>. The agent asks your yes for this:</div><pre>'+esc(item.detail)+'</pre>'
   +(item.state=='pending'?'<div class="row"><button class="no">Decline</button><button class="primary yes">Approve</button></div>'
     :'<div class="state">'+esc(st)+'</div>');
  if(item.state=='pending'){d.querySelector('.yes').onclick=()=>decide(item.id,true,d);d.querySelector('.no').onclick=()=>decide(item.id,false,d);}}
 else{d.className='error';d.textContent=item.text;}
 return d;}
async function decide(id,ok,d){d.querySelectorAll('button').forEach(b=>b.disabled=true);
 const r=await api('/api/chats/'+cur+'/approve',{method:'POST',body:JSON.stringify({id:id,ok:ok})});
 if(!r.ok){d.querySelectorAll('button').forEach(b=>b.disabled=false);alert('This action is no longer waiting.');}}
function atBottom(){const l=$('log');return l.scrollHeight-l.scrollTop-l.clientHeight<80;}
function down(){const l=$('log');l.scrollTop=l.scrollHeight;}
function setItem(i,item){const l=$('log');const old=l.querySelector('[data-i="'+i+'"]');const n=node(item,i);
 const e=l.querySelector('.empty');if(e)e.remove();
 if(old)old.replaceWith(n);else{if(live)l.insertBefore(n,live);else l.appendChild(n);}}
function liveAdd(t){if(!live){live=document.createElement('div');live.className='msg answer';live.dataset.raw='';$('log').appendChild(live);}
 live.dataset.raw+=t;live.innerHTML=md(live.dataset.raw);}
function liveReset(){if(live){live.remove();live=null;}}
function setRunning(r){running=r;$('go').textContent=r?'Stop':'Send';$('go').classList.toggle('primary',!r);}
function empty(){const l=$('log');if(!l.children.length){l.innerHTML='<div class="empty">Ask about your mail, the web, your files'
 +(info.tools.includes('knowledge_search')?' or your knowledge packs':'')+'. Anything that sends or changes something waits for your Approve.'
 +(info.accounts.length?'<br><br>Mail: '+esc(info.accounts.join(', ')):'<br><br>No mail account yet: <code>dofit agent mail add</code> on the computer.')+'</div>';}}
async function load(id){cur=id;const my=++gen;localStorage.setItem('chat',id);
 const r=await api('/api/chats/'+id);const c=await r.json();if(my!=gen)return;
 const l=$('log');l.innerHTML='';live=null;c.log.forEach((it,i)=>setItem(i,it));if(c.live)liveAdd(c.live);
 $('status').textContent=c.status||'';seq=c.seq;setRunning(c.running);empty();down();poll(my);}
async function poll(my){while(my==gen){let r;
 try{r=await api('/api/chats/'+cur+'/events?after='+seq);}catch(e){await new Promise(s=>setTimeout(s,3000));continue;}
 if(my!=gen)return;if(r.status==404)return;const d=await r.json();const b=atBottom();
 for(const ev of d.events){seq=Math.max(seq,ev.seq);
  if(ev.type=='log')setItem(ev.index,ev.item);else if(ev.type=='delta')liveAdd(ev.text);
  else if(ev.type=='live_reset')liveReset();else if(ev.type=='status')$('status').textContent=ev.text;
  else if(ev.type=='done'){setRunning(false);$('status').textContent='';refreshList();}}
 if(d.running&&!running)setRunning(true);if(b)down();}}
async function refreshList(){const r=await api('/api/chats');const d=await r.json();info=d;const s=$('chats');s.innerHTML='';
 d.chats.forEach(c=>{const o=document.createElement('option');o.value=c.id;o.textContent=c.title||'Chat';s.appendChild(o);});
 if(cur)s.value=cur;return d.chats;}
async function newChat(){const r=await api('/api/chats',{method:'POST',body:'{}'});const d=await r.json();
 await refreshList();const s=$('chats');if(![...s.options].some(o=>o.value==d.id)){const o=document.createElement('option');o.value=d.id;o.textContent='New chat';s.prepend(o);}
 s.value=d.id;load(d.id);}
$('new').onclick=newChat;
$('del').onclick=async()=>{if(!cur||!confirm('Delete this chat?'))return;await api('/api/chats/'+cur,{method:'DELETE'});
 const list=await refreshList();if(list.length)load(list[0].id);else newChat();};
$('chats').onchange=e=>load(e.target.value);
$('f').onsubmit=async e=>{e.preventDefault();if(running){await api('/api/chats/'+cur+'/stop',{method:'POST',body:'{}'});return;}
 const t=$('q').value.trim();if(!t)return;$('q').value='';$('q').style.height='';
 const r=await api('/api/chats/'+cur+'/send',{method:'POST',body:JSON.stringify({text:t})});
 if(r.ok){setRunning(true);refreshList();}else{$('q').value=t;alert('The agent is still answering.');}};
$('q').addEventListener('keydown',e=>{if(e.key=='Enter'&&!e.shiftKey&&!('ontouchstart' in window)){e.preventDefault();$('f').requestSubmit();}});
$('q').addEventListener('input',e=>{e.target.style.height='auto';e.target.style.height=e.target.scrollHeight+'px';});
(async()=>{const list=await refreshList();const want=localStorage.getItem('chat');
 if(list.some(c=>c.id==want))load(want);else if(list.length)load(list[0].id);else newChat();})();
</script></body></html>"""
