"""Mail for `dofit agent`: read, search and draft over IMAP, send over SMTP.

Works with Gmail and Google Workspace (an app password, IMAP turned on), Outlook.com and
any mail host with IMAP and SMTP. Only the standard library is used. Reading never marks a
message as read (BODY.PEEK). The agent asks the user before it saves a draft or sends.

A message is named "folder|uid" so the model can come back to it in a later step.
"""
import email
import email.errors
import email.header
import email.policy
import email.utils
import imaplib
import re
import smtplib
import ssl
import time
from email.message import EmailMessage

PRESETS = {          # domain -> (imap host, smtp host, smtp port, security)
    "gmail.com": ("imap.gmail.com", "smtp.gmail.com", 465, "ssl"),
    "googlemail.com": ("imap.gmail.com", "smtp.gmail.com", 465, "ssl"),
    "outlook.com": ("outlook.office365.com", "smtp.office365.com", 587, "starttls"),
    "hotmail.com": ("outlook.office365.com", "smtp.office365.com", 587, "starttls"),
    "live.com": ("outlook.office365.com", "smtp.office365.com", 587, "starttls"),
    "yahoo.com": ("imap.mail.yahoo.com", "smtp.mail.yahoo.com", 465, "ssl"),
    "yahoo.fr": ("imap.mail.yahoo.com", "smtp.mail.yahoo.com", 465, "ssl"),
}
BODY_MAX = 12000      # characters of one message given to the model
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class MailError(Exception):
    pass


def preset_for(address):
    """(imap, smtp, port, security) for an address; Google Workspace domains use Gmail."""
    dom = address.rsplit("@", 1)[-1].lower()
    return PRESETS.get(dom)


def _decode(value):
    if not value:
        return ""
    try:
        return str(email.header.make_header(email.header.decode_header(value)))
    except (UnicodeError, LookupError, email.errors.HeaderParseError):
        return str(value)


def html_text(raw):
    try:
        from . import kbtext
        return kbtext.from_html(raw).text
    except ImportError:          # Dofit without knowledge packs: a rough version
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</li>", "\n", text)
        text = re.sub(r"<[^>]+>", " ", text)
        import html
        return re.sub(r"[ \t]+", " ", html.unescape(text)).strip()


def body_text(msg):
    """The readable text of a message (plain text part, else the HTML part as text) and
    the names of its attachments."""
    plain, html_part, files = None, None, []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disp = (part.get_content_disposition() or "").lower()
        name = part.get_filename()
        if disp == "attachment" or (name and disp != "inline"):
            files.append(_decode(name) or "(no name)")
            continue
        ctype = part.get_content_type()
        try:
            content = part.get_content()
        except (LookupError, KeyError, ValueError):
            content = part.get_payload(decode=True) or b""
            content = content.decode("utf-8", "replace")
        if not isinstance(content, str):
            continue
        if ctype == "text/plain" and plain is None:
            plain = content
        elif ctype == "text/html" and html_part is None:
            html_part = content
    text = plain if plain and plain.strip() else (html_text(html_part) if html_part else "")
    return text.strip(), files


def _quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Mailbox:
    """One mail account. `account`: a dict from the agent's settings with address, password,
    imap_host, imap_port, smtp_host, smtp_port, smtp_security ("ssl", "starttls" or "none",
    the last only for a server on this computer). `imap_factory` is for tests."""

    def __init__(self, account, imap_factory=None, smtp_factory=None):
        self.acc = dict(account)
        pre = preset_for(self.acc.get("address", "")) or ()
        self.acc.setdefault("imap_host", pre[0] if pre else "")
        self.acc.setdefault("smtp_host", pre[1] if pre else "")
        self.acc.setdefault("smtp_port", pre[2] if pre else 465)
        self.acc.setdefault("smtp_security", pre[3] if pre else "ssl")
        self.acc.setdefault("imap_port", 993)
        self.imap_factory = imap_factory
        self.smtp_factory = smtp_factory
        self._imap = None
        self._special = None

    @property
    def address(self):
        return self.acc.get("address", "")

    @property
    def is_gmail(self):
        return "gmail" in self.acc.get("imap_host", "")

    # ------------------------------------------------------------- connection --
    def imap(self):
        if self._imap is not None:
            try:
                self._imap.noop()
                return self._imap
            except (imaplib.IMAP4.error, OSError):
                self._imap = None
        if not self.acc.get("imap_host"):
            raise MailError("no IMAP server set for this account (dofit agent mail --help)")
        try:
            if self.imap_factory:
                m = self.imap_factory(self.acc["imap_host"], self.acc["imap_port"])
            else:
                m = imaplib.IMAP4_SSL(self.acc["imap_host"], int(self.acc["imap_port"]),
                                      ssl_context=ssl.create_default_context(), timeout=30)
            m.login(self.acc["address"], self.acc.get("password", ""))
        except imaplib.IMAP4.error as e:
            hint = (" Gmail needs an app password (Google account > Security > App passwords)"
                    " and IMAP turned on." if self.is_gmail else "")
            raise MailError(f"the mail server refused the login: {_text(e)}.{hint}") from None
        except OSError as e:
            raise MailError(f"cannot reach {self.acc['imap_host']}: {e}") from None
        self._imap = m
        return m

    def close(self):
        if self._imap is not None:
            try:
                self._imap.logout()
            except (imaplib.IMAP4.error, OSError):
                pass
            self._imap = None

    def special_folders(self):
        """{"\\Drafts": name, "\\Sent": name, ...} from the server's folder list."""
        if self._special is None:
            self._special = {}
            typ, data = self.imap().list()
            for line in data or []:
                if not isinstance(line, bytes):
                    continue
                m = re.match(rb'\((?P<flags>[^)]*)\) (?:"[^"]*"|NIL) (?P<name>.+)$', line)
                if not m:
                    continue
                name = m.group("name").decode("utf-8", "replace").strip().strip('"')
                for flag in m.group("flags").decode().split():
                    if flag in ("\\Drafts", "\\Sent", "\\Trash", "\\Junk", "\\All"):
                        self._special.setdefault(flag, name)
        return self._special

    def _select(self, folder):
        typ, data = self.imap().select(_quote(folder), readonly=True)
        if typ != "OK":
            raise MailError(f"no folder named {folder}")

    # ---------------------------------------------------------------- reading --
    def _headers(self, folder, uids):
        if not uids:
            return []
        typ, data = self.imap().uid(
            "FETCH", b",".join(uids).decode(),
            "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM TO CC SUBJECT DATE)])")
        out, items = [], list(data or [])
        for i, item in enumerate(items):
            if not isinstance(item, tuple):
                continue
            meta, raw = item
            nxt = items[i + 1] if i + 1 < len(items) else b""
            meta += nxt if isinstance(nxt, bytes) else b""    # Gmail puts FLAGS after the headers
            m = re.search(rb"UID (\d+)", meta)
            if not m:
                continue
            h = email.message_from_bytes(raw, policy=email.policy.compat32)
            out.append({"id": f"{folder}|{m.group(1).decode()}",
                        "from": _decode(h.get("From")), "to": _decode(h.get("To")),
                        "subject": _decode(h.get("Subject")), "date": _decode(h.get("Date")),
                        "unread": b"\\Seen" not in meta})
        out.sort(key=lambda x: int(x["id"].rsplit("|", 1)[1]), reverse=True)
        return out

    def _search(self, folder, criteria, limit, key="TEXT"):
        self._select(folder)
        m = self.imap()
        if isinstance(criteria, bytes):          # non-ASCII words go as a literal after the key
            m.literal = criteria
            typ, data = m.uid("SEARCH", "CHARSET", "UTF-8", key)
        else:
            typ, data = m.uid("SEARCH", criteria)
        if typ != "OK":
            raise MailError(f"the server refused the search: {data}")
        uids = (data[0] or b"").split() if data else []
        return self._headers(folder, uids[-limit:])

    def list(self, folder="INBOX", unread_only=False, limit=15):
        return self._search(folder, "UNSEEN" if unread_only else "ALL", max(1, min(int(limit), 50)))

    def search(self, query, folder=None, limit=15):
        """Gmail: the same search words as in Gmail (from:, subject:, newer_than:2d ...), over
        all mail. Other servers: the words anywhere in the message."""
        limit = max(1, min(int(limit), 50))
        if self.is_gmail:
            folder = folder or self.special_folders().get("\\All", "INBOX")
            return self._search(folder, _criteria("X-GM-RAW", query), limit, "X-GM-RAW")
        return self._search(folder or "INBOX", _criteria("TEXT", query), limit, "TEXT")

    def read(self, msg_id):
        folder, uid = split_id(msg_id)
        self._select(folder)
        typ, data = self.imap().uid("FETCH", uid, "(BODY.PEEK[])")
        raw = next((it[1] for it in data or [] if isinstance(it, tuple)), None)
        if typ != "OK" or raw is None:
            raise MailError(f"no message {msg_id}")
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        text, files = body_text(msg)
        cut = len(text) > BODY_MAX
        return {"id": msg_id, "from": _decode(msg.get("From")), "to": _decode(msg.get("To")),
                "cc": _decode(msg.get("Cc")), "reply_to": _decode(msg.get("Reply-To")),
                "subject": _decode(msg.get("Subject")), "date": _decode(msg.get("Date")),
                "message_id": msg.get("Message-ID", ""), "references": msg.get("References", ""),
                "attachments": files,
                "text": text[:BODY_MAX] + ("\n[... cut, the message is longer]" if cut else "")}

    # --------------------------------------------------------------- writing --
    def build(self, to, subject, body, cc="", reply_to_id=None):
        """The message the user approves, ready to save or send."""
        msg = EmailMessage()
        msg["From"] = self.acc.get("name") and email.utils.formataddr(
            (self.acc["name"], self.address)) or self.address
        msg["To"] = to
        if cc:
            msg["Cc"] = cc
        if reply_to_id:
            orig = self.read(reply_to_id)
            if orig.get("message_id"):
                msg["In-Reply-To"] = orig["message_id"]
                msg["References"] = (orig.get("references", "") + " " + orig["message_id"]).strip()
            if not subject:
                s = orig.get("subject", "")
                subject = s if s.lower().startswith("re:") else f"Re: {s}"
        msg["Subject"] = subject or ""
        msg["Date"] = email.utils.formatdate(localtime=True)
        msg["Message-ID"] = email.utils.make_msgid(domain=self.address.rsplit("@", 1)[-1] or None)
        msg.set_content(body)
        return msg

    def save_draft(self, msg):
        folder = self.special_folders().get("\\Drafts") or "Drafts"
        typ, data = self.imap().append(_quote(folder), "(\\Draft)",
                                       imaplib.Time2Internaldate(time.time()), msg.as_bytes())
        if typ != "OK":
            raise MailError(f"the server refused the draft: {data}")
        return folder

    def send(self, msg):
        host, port = self.acc.get("smtp_host"), int(self.acc.get("smtp_port", 465))
        sec = self.acc.get("smtp_security", "ssl")
        if not host:
            raise MailError("no SMTP server set for this account")
        if sec == "none" and host not in LOCAL_HOSTS:
            raise MailError("sending without encryption is only allowed to this computer")
        try:
            if self.smtp_factory:
                s = self.smtp_factory(host, port)
            elif sec == "ssl":
                s = smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=60)
            else:
                s = smtplib.SMTP(host, port, timeout=60)
                if sec == "starttls":
                    s.starttls(context=ssl.create_default_context())
            with s:
                if sec != "none":
                    s.login(self.address, self.acc.get("password", ""))
                refused = s.send_message(msg)
        except smtplib.SMTPAuthenticationError as e:
            raise MailError(f"the mail server refused the login: {_text(e.smtp_error)}") from None
        except (smtplib.SMTPException, OSError) as e:
            raise MailError(f"sending failed: {e}") from None
        if refused:
            raise MailError(f"the server refused these recipients: {', '.join(refused)}")
        if not self.is_gmail and self.acc.get("save_sent", True):   # Gmail keeps its own copy
            try:
                folder = self.special_folders().get("\\Sent")
                if folder:
                    self.imap().append(_quote(folder), "(\\Seen)",
                                       imaplib.Time2Internaldate(time.time()), msg.as_bytes())
            except (imaplib.IMAP4.error, OSError, MailError):
                pass


def _text(e):
    return e.decode("utf-8", "replace") if isinstance(e, bytes) else str(e)


def _criteria(key, query):
    query = " ".join(str(query).split())
    if not query:
        return "ALL"
    try:
        query.encode("ascii")
    except UnicodeEncodeError:
        return query.encode("utf-8")
    return f"{key} {_quote(query)}"


def split_id(msg_id):
    folder, sep, uid = str(msg_id).rpartition("|")
    if not sep or not uid.isdigit():
        raise MailError(f"not a message id: {msg_id!r} (use an id from mail_list or mail_search)")
    return folder or "INBOX", uid


def recipients(field):
    """The bare addresses in a To/Cc value."""
    return [a for _, a in email.utils.getaddresses([field or ""]) if a]


def check_recipients(*fields):
    bad = [a for f in fields for _, a in email.utils.getaddresses([f or ""])
           if a and not re.fullmatch(r"[^@\s<>,]+@[^@\s<>,]+\.[^@\s<>,]+", a)]
    if bad:
        raise MailError(f"not an email address: {', '.join(bad)}")
    if not any(recipients(f) for f in fields[:1]):
        raise MailError("the message needs at least one address in To")
