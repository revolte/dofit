"""The tools `dofit agent` gives the local model: mail, the web, files and knowledge packs.

Each tool has a JSON schema the model fills in, and `needs_ok`: True for anything that sends
mail or changes something. The agent never runs those without the user's yes, and shows the
user exactly what would happen (`describe`). Everything a tool brings back from mail, the
web or a file is marked as data, never instructions, before the model sees it.

Web pages: only http and https, and never addresses inside the home network or this
computer (the router's page, the model server), also after a redirect, unless the settings
allow it. Files: only inside the folders listed in the settings.
"""
import datetime
import fnmatch
import html
import ipaddress
import json
import os
import re
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request

RESULT_MAX = 12000           # characters of one tool result given to the model
PAGE_BYTES = 4 * 1024 * 1024
UA = "Mozilla/5.0 (X11; Linux x86_64) dofit-agent"


class ToolError(Exception):
    pass


class Tool:
    def __init__(self, name, description, params, run, needs_ok=False, describe=None,
                 required=(), label=None):
        self.name, self.description, self.params = name, description, params
        self.run, self.needs_ok, self.describe = run, needs_ok, describe
        self.required = list(required)
        self.label = label or (lambda a: name)

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params,
                           "required": self.required}}}


def S(desc, kind="string", **more):
    d = {"type": kind, "description": desc}
    d.update(more)
    return d


# ---------------------------------------------------------------------- web --
NAT64 = ipaddress.ip_network("64:ff9b::/96")      # the well-known NAT64 prefix (RFC 6052)


def _blocked_ip(ip):
    a = ipaddress.ip_address(ip)
    if getattr(a, "ipv4_mapped", None):
        a = a.ipv4_mapped
    elif a in NAT64:
        # DNS64 networks (IPv6-only Wi-Fi, phone carriers) give every IPv4 site an address
        # here, which Python counts as reserved: judge the IPv4 address inside instead
        a = ipaddress.IPv4Address(int(a) & 0xFFFFFFFF)
    return (a.is_private or a.is_loopback or a.is_link_local or a.is_multicast
            or a.is_reserved or a.is_unspecified)


def check_url(url, allow_private=False, resolve=socket.getaddrinfo):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ToolError("only http:// and https:// addresses can be opened")
    if allow_private:
        return
    try:
        infos = resolve(p.hostname, p.port or (443 if p.scheme == "https" else 80),
                        proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as e:
        raise ToolError(f"cannot find {p.hostname}: {e}") from None
    for info in infos:
        if _blocked_ip(info[4][0]):
            raise ToolError(f"{p.hostname} is an address on this computer or the home network; "
                            "the agent does not open those (allow_private_web in the settings)")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, allow_private=False, data=None, headers=None, limit=PAGE_BYTES, timeout=30):
    """(final url, content type, bytes) of a page, with the address checks above."""
    check_url(url, allow_private)
    h = {"User-Agent": UA, "Accept-Language": "fr,en;q=0.8,ar;q=0.5"}
    h.update(headers or {})
    opener = urllib.request.build_opener(_Redirects(allow_private))
    req = urllib.request.Request(url, data=data, headers=h)
    try:
        with opener.open(req, timeout=timeout) as r:
            raw = r.read(limit + 1)
            return r.geturl(), r.headers.get("Content-Type", ""), raw[:limit]
    except urllib.error.HTTPError as e:
        raise ToolError(f"{url} answered HTTP {e.code}") from None
    except (urllib.error.URLError, OSError) as e:
        raise ToolError(f"cannot open {url}: {getattr(e, 'reason', e)}") from None


def page_text(url, ctype, raw):
    """Title, text and links of a fetched page or document."""
    ct = ctype.split(";")[0].strip().lower()
    try:
        from . import kbtext
    except ImportError:
        kbtext = None
    if ct in ("text/html", "application/xhtml+xml") or (not ct and b"<html" in raw[:2000].lower()):
        if kbtext:
            enc = re.search(r"charset=([\w-]+)", ctype)
            doc = kbtext.from_html(raw, enc.group(1) if enc else None)
            links = []
            for link in doc.links:
                full = urllib.parse.urljoin(url, link)
                if full.startswith(("http://", "https://")) and full not in links:
                    links.append(full)
            return doc.title, doc.text, links
        from .agentmail import html_text
        return "", html_text(raw.decode("utf-8", "replace")), []
    if ct.startswith("text/") or ct in ("application/json", "application/xml"):
        return "", raw.decode("utf-8", "replace"), []
    if kbtext:
        ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()
        fd, tmp = tempfile.mkstemp(suffix=ext or ".bin")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            doc = kbtext.read_file(tmp, ct)
            return doc.title, doc.text, []
        except (kbtext.NoTextError, OSError, ValueError) as e:
            raise ToolError(f"cannot read this file: {e}") from None
        finally:
            os.unlink(tmp)
    raise ToolError(f"this is a {ct or 'binary'} file, which the agent cannot read")


def ddg_results(raw):
    """Results of DuckDuckGo's HTML search page: [(title, url, snippet)]."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    out = []
    for m in re.finditer(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
                         r'(.*?)(?=<a[^>]+class="[^"]*result__a|$)', text, re.S):
        href, title, rest = html.unescape(m.group(1)), m.group(2), m.group(3)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if "uddg" in q:
            href = q["uddg"][0]
        if href.startswith("//"):
            href = "https:" + href
        if "duckduckgo.com/y.js" in href or not href.startswith("http"):
            continue                                     # ads
        sn = re.search(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', rest, re.S)
        clean = lambda s: " ".join(html.unescape(re.sub(r"<[^>]+>", "", s)).split())
        out.append((clean(title), href, clean(sn.group(1)) if sn else ""))
    return out


# -------------------------------------------------------------------- files --
def default_folders():
    home = os.path.expanduser("~")
    found = [os.path.join(home, d) for d in ("Documents", "Downloads", "Desktop")
             if os.path.isdir(os.path.join(home, d))]
    return found


def inside(path, roots):
    """The real path if it is inside one of the allowed folders, else an error."""
    real = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    for r in roots:
        rr = os.path.realpath(os.path.abspath(os.path.expanduser(r)))
        if real == rr or real.startswith(rr.rstrip(os.sep) + os.sep):
            return real
    raise ToolError("that is outside the folders the agent may use: "
                    + (", ".join(roots) or "none set (dofit agent folders add PATH)"))


def _size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


# --------------------------------------------------------------- the toolbox --
class Toolbox:
    """The tools for one agent, built from its settings. `mailboxes` maps an address to an
    agentmail.Mailbox; `fetcher` replaces `fetch` in tests."""

    def __init__(self, cfg, mailboxes=None, fetcher=None):
        self.cfg = cfg
        self.allow_private = bool(cfg.get("allow_private_web"))
        self.folders = [f for f in cfg.get("folders", default_folders()) if f]
        self.fetcher = fetcher or (lambda url, **kw: fetch(url, self.allow_private, **kw))
        if mailboxes is None:
            from . import agentmail
            mailboxes = {a["address"]: agentmail.Mailbox(a) for a in cfg.get("mail", [])
                         if a.get("address")}
        self.mailboxes = mailboxes
        self._kb = {}
        self.tools = {t.name: t for t in self._build()}

    def close(self):
        for mb in self.mailboxes.values():
            mb.close()
        for s in self._kb.values():
            s.close()
        self._kb = {}

    def schemas(self):
        return [t.schema() for t in self.tools.values()]

    # -------------------------------------------------------------------- mail --
    def _box(self, account=None):
        if not self.mailboxes:
            raise ToolError("no mail account is set up (dofit agent mail add)")
        if account:
            for addr, mb in self.mailboxes.items():
                if addr.lower() == str(account).lower():
                    return mb
            raise ToolError(f"no mail account {account}; set up: {', '.join(self.mailboxes)}")
        return next(iter(self.mailboxes.values()))

    def _mail_call(self, fn):
        from .agentmail import MailError
        try:
            return fn()
        except MailError as e:
            raise ToolError(str(e)) from None

    @staticmethod
    def _rows(rows):
        if not rows:
            return "No messages."
        return "\n".join(f"- id {r['id']} | {r['date']} | from {r['from']} | {r['subject']}"
                         + (" | unread" if r.get("unread") else "") for r in rows)

    def mail_list(self, a):
        mb = self._box(a.get("account"))
        rows = self._mail_call(lambda: mb.list(a.get("folder") or "INBOX",
                                               bool(a.get("unread_only")), a.get("limit") or 15))
        return f"Newest messages in {a.get('folder') or 'INBOX'} of {mb.address}:\n" + self._rows(rows)

    def mail_search(self, a):
        mb = self._box(a.get("account"))
        rows = self._mail_call(lambda: mb.search(a.get("query", ""), a.get("folder"),
                                                 a.get("limit") or 15))
        return f"Messages matching {a.get('query', '')!r} in {mb.address}:\n" + self._rows(rows)

    def mail_read(self, a):
        mb = self._box(a.get("account"))
        m = self._mail_call(lambda: mb.read(a.get("id", "")))
        head = [f"From: {m['from']}", f"To: {m['to']}"] + ([f"Cc: {m['cc']}"] if m["cc"] else [])
        if m["reply_to"]:
            head.append(f"Reply-To: {m['reply_to']}")
        head += [f"Date: {m['date']}", f"Subject: {m['subject']}"]
        if m["attachments"]:
            head.append("Attachments: " + ", ".join(m["attachments"]))
        return "\n".join(head) + "\n\n" + m["text"]

    def _outgoing(self, a):
        from .agentmail import check_recipients
        mb = self._box(a.get("account"))
        self._mail_call(lambda: check_recipients(a.get("to", ""), a.get("cc", "")))
        return mb

    def _mail_describe(self, verb, a):
        mb = self._box(a.get("account"))
        lines = [f"{verb} from {mb.address}", f"To: {a.get('to', '')}"]
        if a.get("cc"):
            lines.append(f"Cc: {a['cc']}")
        if a.get("reply_to_id"):
            lines.append(f"In reply to message {a['reply_to_id']}")
        subject = a.get("subject")
        if not subject and a.get("reply_to_id"):
            try:
                orig = mb.read(a["reply_to_id"]).get("subject", "")
                subject = orig if orig.lower().startswith("re:") else f"Re: {orig}"
            except Exception:                 # noqa: BLE001 - only for the card
                subject = "Re: ..."
        lines.append(f"Subject: {subject or '(none)'}")
        return "\n".join(lines) + "\n\n" + a.get("body", "")

    def mail_draft(self, a):
        mb = self._outgoing(a)
        msg = self._mail_call(lambda: mb.build(a["to"], a.get("subject", ""), a.get("body", ""),
                                               a.get("cc", ""), a.get("reply_to_id")))
        folder = self._mail_call(lambda: mb.save_draft(msg))
        return f"Draft saved in {folder} of {mb.address}, not sent. Subject: {msg['Subject']}"

    def mail_send(self, a):
        mb = self._outgoing(a)
        msg = self._mail_call(lambda: mb.build(a["to"], a.get("subject", ""), a.get("body", ""),
                                               a.get("cc", ""), a.get("reply_to_id")))
        self._mail_call(lambda: mb.send(msg))
        return f"Sent from {mb.address} to {msg['To']}" + (f", cc {msg['Cc']}" if msg["Cc"] else "") \
            + f". Subject: {msg['Subject']}"

    # --------------------------------------------------------------------- web --
    def web_search(self, a):
        q = " ".join(str(a.get("query", "")).split())
        if not q:
            raise ToolError("give some search words")
        n = max(1, min(int(a.get("limit") or 8), 15))
        searx = self.cfg.get("search_url")
        if searx:                                  # a SearXNG server of your own
            url = searx.rstrip("/") + "/search?" + urllib.parse.urlencode({"q": q, "format": "json"})
            _, _, raw = self.fetcher(url)
            try:
                res = [(r.get("title", ""), r.get("url", ""), r.get("content", ""))
                       for r in json.loads(raw).get("results", [])]
            except ValueError:
                raise ToolError("the search server did not answer with JSON") from None
        else:
            _, _, raw = self.fetcher("https://html.duckduckgo.com/html/",
                                     data=urllib.parse.urlencode({"q": q}).encode(),
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
            res = ddg_results(raw)
            if not res and re.search(rb"anomaly|captcha|challenge", raw[:20000], re.I):
                raise ToolError("DuckDuckGo asked to prove this is a person, so no results now. "
                                "Try again later, or set search_url in the settings to a SearXNG server.")
        if not res:
            return f"No results for {q!r}."
        return f"Search results for {q!r}:\n" + "\n".join(
            f"{i}. {t}\n   {u}\n   {s}" for i, (t, u, s) in enumerate(res[:n], 1))

    def web_read(self, a):
        url = str(a.get("url", "")).strip()
        if url and "://" not in url:
            url = "https://" + url
        final, ctype, raw = self.fetcher(url)
        title, text, links = page_text(final, ctype, raw)
        start = max(0, int(a.get("start") or 0))
        part = text[start:start + RESULT_MAX]
        out = [f"Page: {final}"] + ([f"Title: {title}"] if title else []) + ["", part]
        if start + RESULT_MAX < len(text):
            out.append(f"\n[... {len(text) - start - RESULT_MAX} more characters: "
                       f"web_read with start={start + RESULT_MAX}]")
        if links and not start:
            out.append("\nLinks on the page:\n" + "\n".join(links[:30]))
        return "\n".join(out)

    # ------------------------------------------------------------------- files --
    def file_list(self, a):
        if not a.get("path"):
            return "Folders the agent may use:\n" + "\n".join(f"- {f}" for f in self.folders)
        path = inside(a["path"], self.folders)
        if not os.path.isdir(path):
            raise ToolError(f"{a['path']} is not a folder")
        pat = a.get("pattern") or "*"
        rows = []
        walk = os.walk(path) if a.get("recursive") else [(path, *next(os.walk(path))[1:])]
        for d, dirs, files in walk:
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for name in sorted(dirs if not a.get("recursive") else []):
                rows.append(f"- {os.path.join(d, name)}/")
            for name in sorted(files):
                if name.startswith(".") or not fnmatch.fnmatch(name.lower(), pat.lower()):
                    continue
                full = os.path.join(d, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                when = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
                rows.append(f"- {full} ({_size(st.st_size)}, {when})")
            if len(rows) > 300:
                rows.append("[... more files: give a pattern or a narrower folder]")
                break
        return "\n".join(rows) or "Nothing matches."

    def file_read(self, a):
        path = inside(a.get("path", ""), self.folders)
        if not os.path.isfile(path):
            raise ToolError(f"no file {a.get('path')}")
        try:
            from . import kbtext
        except ImportError:
            kbtext = None
        ext = os.path.splitext(path)[1].lower()
        if kbtext and ext in (".pdf", ".docx", ".xlsx", ".csv", ".html", ".htm"):
            try:
                text = kbtext.read_file(path).text
            except (kbtext.NoTextError, OSError, ValueError) as e:
                raise ToolError(f"cannot read {path}: {e}") from None
        else:
            with open(path, "rb") as f:
                raw = f.read(2 * 1024 * 1024)
            if b"\0" in raw[:4096]:
                raise ToolError(f"{path} is not a text file")
            text = raw.decode("utf-8", "replace")
        start = max(0, int(a.get("start") or 0))
        part = text[start:start + RESULT_MAX]
        more = len(text) - start - RESULT_MAX
        return f"File: {path}\n\n{part}" + (
            f"\n[... {more} more characters: file_read with start={start + RESULT_MAX}]" if more > 0 else "")

    def _write_target(self, a):
        path = inside(a.get("path", ""), self.folders)
        if os.path.isdir(path):
            raise ToolError(f"{path} is a folder")
        if os.path.exists(path) and not a.get("overwrite"):
            raise ToolError(f"{path} already exists; set overwrite to replace it")
        return path

    def file_write(self, a):
        path = self._write_target(a)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".dofit-tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(a.get("content", ""))
        os.replace(tmp, path)
        return f"Wrote {path} ({_size(os.path.getsize(path))})."

    def _file_describe(self, a):
        path = self._write_target(a)
        verb = "Replace" if os.path.exists(path) else "Create"
        return f"{verb} the file {path}\n\n{a.get('content', '')}"

    # ---------------------------------------------------------- knowledge packs --
    def knowledge_search(self, a):
        try:
            from . import kb
        except ImportError:
            raise ToolError("knowledge packs are not installed in this Dofit") from None
        packs = kb.list_packs()
        name = a.get("pack") or (packs[0] if len(packs) == 1 else "")
        if not name:
            raise ToolError("say which pack: " + (", ".join(packs) or "none yet (dofit kb add)"))
        if name not in packs:
            raise ToolError(f"no knowledge pack {name}; packs: {', '.join(packs) or 'none'}")
        if name not in self._kb:
            self._kb[name] = kb.Session(name)
        hits = self._kb[name].passages(a.get("question", ""), n=int(a.get("limit") or 6))
        if not hits:
            return f"Nothing in the pack {name} matches."
        return "\n\n".join(f"[{i}] {h.label()} ({h.where()})" + (f" - {h.heading}" if h.heading else "")
                           + f"\n{h.text}" for i, h in enumerate(hits, 1))

    # ------------------------------------------------------------------- build --
    def _build(self):
        acc = S("which mail account (an address); leave out for the first one")
        tools = []
        if self.mailboxes:
            tools += [
                Tool("mail_list", "List the newest messages in a mail folder (INBOX by default).",
                     {"folder": S("folder name, e.g. INBOX"), "unread_only": S("only unread", "boolean"),
                      "limit": S("how many, at most 50", "integer"), "account": acc}, self.mail_list,
                     label=lambda a: "Looking at the inbox"),
                Tool("mail_search", "Search mail. Gmail accounts take Gmail search words "
                     "(from:name subject:word newer_than:7d has:attachment); others search the text.",
                     {"query": S("what to look for"), "folder": S("folder, optional"),
                      "limit": S("how many, at most 50", "integer"), "account": acc},
                     self.mail_search, required=["query"],
                     label=lambda a: f"Searching mail for {a.get('query', '')}"),
                Tool("mail_read", "Read one message, by the id that mail_list or mail_search gave.",
                     {"id": S("message id like INBOX|1234"), "account": acc}, self.mail_read,
                     required=["id"], label=lambda a: "Reading a message"),
                Tool("mail_draft", "Save an email as a draft in the user's mailbox, without sending. "
                     "Write it in the first person, as the user. The user approves it first.",
                     {"to": S("recipients, comma separated"), "cc": S("copy to, optional"),
                      "subject": S("subject; leave out in a reply to keep Re: ..."),
                      "body": S("the whole text"), "reply_to_id": S("id of the message this answers"),
                      "account": acc}, self.mail_draft, needs_ok=True, required=["to", "body"],
                     describe=lambda a: self._mail_describe("Save this draft", a),
                     label=lambda a: "Saving a draft"),
                Tool("mail_send", "Send an email now. Only when the user asked for it to be sent. "
                     "The user approves it first.",
                     {"to": S("recipients, comma separated"), "cc": S("copy to, optional"),
                      "subject": S("subject; leave out in a reply to keep Re: ..."),
                      "body": S("the whole text"), "reply_to_id": S("id of the message this answers"),
                      "account": acc}, self.mail_send, needs_ok=True, required=["to", "body"],
                     describe=lambda a: self._mail_describe("Send this email", a),
                     label=lambda a: "Sending an email"),
            ]
        tools += [
            Tool("web_search", "Search the web. Gives titles, addresses and short extracts.",
                 {"query": S("search words"), "limit": S("how many results, at most 15", "integer")},
                 self.web_search, required=["query"], label=lambda a: f"Searching the web for {a.get('query', '')}"),
            Tool("web_read", "Open a web page or an online PDF/Word/Excel file and read its text.",
                 {"url": S("the address"), "start": S("character to start from, for long pages", "integer")},
                 self.web_read, required=["url"], label=lambda a: f"Reading {a.get('url', '')}"),
        ]
        if self.folders:
            tools += [
                Tool("file_list", "List files in one of the user's folders. Without a path: the folders "
                     "the agent may use.",
                     {"path": S("folder"), "pattern": S("e.g. *.pdf"), "recursive": S("look in subfolders", "boolean")},
                     self.file_list, label=lambda a: f"Looking in {a.get('path') or 'your folders'}"),
                Tool("file_read", "Read a file (text, PDF, Word, Excel, CSV).",
                     {"path": S("the file"), "start": S("character to start from, for long files", "integer")},
                     self.file_read, required=["path"], label=lambda a: f"Reading {os.path.basename(str(a.get('path', '')))}"),
                Tool("file_write", "Write a text file in one of the user's folders. The user approves it first.",
                     {"path": S("the file"), "content": S("the whole text"),
                      "overwrite": S("replace an existing file", "boolean")},
                     self.file_write, needs_ok=True, required=["path", "content"],
                     describe=self._file_describe, label=lambda a: "Writing a file"),
            ]
        try:
            from . import kb
            packs = kb.list_packs()
        except ImportError:
            packs = []
        if packs:
            tools.append(Tool(
                "knowledge_search", "Search the user's knowledge packs (their suppliers' catalogues, "
                "manuals, price and parts lists) and get the matching passages. Packs: " + ", ".join(packs),
                {"question": S("what to look for, with any part number"), "pack": S("pack name"),
                 "limit": S("how many passages", "integer")},
                self.knowledge_search, required=["question"],
                label=lambda a: f"Searching the knowledge pack {a.get('pack') or ''}".strip()))
        return tools
