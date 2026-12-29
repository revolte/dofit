"""Download a website's pages and documents for a knowledge pack.

Starts at the address given, reads the site's sitemaps, and follows links that stay on the
same site. Documents (PDF, Word, Excel, CSV, text) are downloaded wherever they are linked
from, since suppliers often keep their catalogues on another server; web pages only from
the site itself. robots.txt is obeyed, one page is fetched at a time with a pause between
requests, and shop pages that change nothing (cart, account, search, sorting) are skipped.

Every file is kept in the pack's files/ folder. Running the same crawl again only downloads
what the server says has changed.
"""
import hashlib
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from xml.etree import ElementTree

from .kbtext import DOC_EXT

UA = "dofit-knowledge (+https://github.com/revolte/dofit)"
PAGE_LIMIT = 10 * 1024 ** 2          # a web page larger than this is skipped
DOC_LIMIT = 300 * 1024 ** 2          # a document larger than this is skipped
DOC_TYPES = {"application/pdf": ".pdf", "text/csv": ".csv", "text/plain": ".txt",
             "text/markdown": ".md",
             "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx"}
PAGE_TYPES = {"text/html", "application/xhtml+xml"}
SKIP_PATHS = re.compile(r"/(cart|panier|checkout|commande|my-account|mon-compte|wp-login\.php|wp-admin|"
                        r"wp-json|feed|xmlrpc\.php|login|logout|register|wishlist|compare)(/|$)", re.I)
SKIP_QUERY = {"add-to-cart", "add_to_wishlist", "orderby", "order", "replytocom", "s", "search",
              "filter", "min_price", "max_price", "rating_filter", "share", "print", "lang_switch",
              "action", "redirect_to", "removed_item", "undo_item", "wc-ajax", "ical", "outlook-ical"}
SKIP_EXT = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".css", ".js", ".mp4",
            ".mp3", ".zip", ".rar", ".7z", ".exe", ".dmg", ".woff", ".woff2", ".ttf", ".eot",
            ".avi", ".mov", ".wmv", ".xml", ".json", ".rss"}


def start_url(source):
    """"instrumar.co" -> "https://instrumar.co/"."""
    s = source.strip()
    if not re.match(r"https?://", s, re.I):
        s = "https://" + s
    u = urllib.parse.urlsplit(s)
    return urllib.parse.urlunsplit((u.scheme.lower(), u.netloc.lower(), u.path or "/", u.query, ""))


def looks_like_site(source):
    """A web address rather than a folder or file on this computer."""
    if re.match(r"https?://", source, re.I):
        return True
    if os.path.exists(source):
        return False
    return bool(re.match(r"[\w-]+(\.[\w-]+)+(:\d+)?(/.*)?$", source))


def _twin(host):
    return host[4:] if host.startswith("www.") else "www." + host


def normalize(url, base=None):
    """An absolute address without its #fragment and tracking parameters, or None for
    addresses not worth fetching."""
    try:
        url = urllib.parse.urljoin(base, url.strip()) if base else url.strip()
        u = urllib.parse.urlsplit(url)
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or not u.netloc:
        return None
    q = [(k, v) for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=True)
         if not k.lower().startswith(("utm_", "fbclid", "gclid", "mc_"))]
    if any(k.lower() in SKIP_QUERY for k, _ in q):
        return None
    # links written with spaces or other raw characters (seen on llg-labware.com, 2026-12-28)
    # must be sent %-encoded; what is already encoded stays as it is
    path = urllib.parse.quote(u.path or "/", safe="/%:@!$&'()*+,;=~")
    return urllib.parse.urlunsplit((u.scheme, u.netloc.lower(), path, urllib.parse.urlencode(q), ""))


def ext_of(url):
    return os.path.splitext(urllib.parse.urlsplit(url).path)[1].lower()


def local_name(url, content_type, root):
    """Where a download is kept: files/<host>/<path>, with a short hash for queries."""
    u = urllib.parse.urlsplit(url)
    path = urllib.parse.unquote(u.path)
    parts = [re.sub(r'[<>:"\\|?*\x00-\x1f]', "_", p)[:120] for p in path.split("/")
             if p not in ("", ".", "..")]
    ext = DOC_TYPES.get(content_type) or (".html" if content_type in PAGE_TYPES else "")
    if not parts or path.endswith("/"):
        parts.append("index")
    name = parts[-1]
    if u.query:
        name += "-" + hashlib.sha1(u.query.encode()).hexdigest()[:8]
    if ext and not name.lower().endswith(ext):
        name += ext
    parts[-1] = name
    host = re.sub(r"[^\w.-]", "_", u.netloc)
    return os.path.join(root, host, *parts)


class Fetched:
    def __init__(self, url, path, content_type, changed, size):
        self.url, self.path, self.content_type = url, path, content_type
        self.changed, self.size = changed, size


class Crawler:
    """One crawl. `known` maps url -> {"etag", "modified", "path", "type"} from the last crawl;
    `opener` is replaceable for tests."""

    def __init__(self, start, root, max_pages=1000, delay=0.5, docs_anywhere=True,
                 known=None, log=print, opener=None, timeout=60):
        self.start = start_url(start)
        self.root, self.max_pages, self.delay = root, max_pages, delay
        self.docs_anywhere, self.known, self.log = docs_anywhere, dict(known or {}), log
        self.opener = opener or urllib.request.build_opener()
        self.timeout = timeout
        host = urllib.parse.urlsplit(self.start).netloc
        self.hosts = {host, _twin(host)}
        self.robots = {}
        self.last = {}
        self.skipped = []          # (url, why)
        self.state = dict(self.known)

    # ------------------------------------------------------------------ HTTP --
    def _wait(self, host):
        gap = self.delay - (time.time() - self.last.get(host, 0))
        if gap > 0:
            time.sleep(gap)
        self.last[host] = time.time()

    def _open(self, url, headers=None):
        self._wait(urllib.parse.urlsplit(url).netloc)
        req = urllib.request.Request(url, headers=dict({"User-Agent": UA}, **(headers or {})))
        return self.opener.open(req, timeout=self.timeout)

    def allowed(self, url):
        u = urllib.parse.urlsplit(url)
        base = f"{u.scheme}://{u.netloc}"
        rp = self.robots.get(base)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser()
            rp.sitemaps_found = []
            try:
                with self._open(base + "/robots.txt") as r:
                    text = r.read(512 * 1024).decode("utf-8", "replace")
                rp.parse(text.splitlines())
                rp.sitemaps_found = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", text)
            except urllib.error.HTTPError as e:
                # as Python's own robots reader: 401/403 mean "keep out", other errors "no rules"
                rp.parse(["User-agent: *", "Disallow: /"] if e.code in (401, 403) else [])
            except (OSError, ValueError):
                rp.parse([])
            self.robots[base] = rp
            d = rp.crawl_delay(UA)
            if d:
                self.delay = max(self.delay, min(float(d), 10.0))
        return rp.can_fetch(UA, url)

    def fetch(self, url, want_page):
        """Fetched or None. Uses the last crawl's copy when the server says nothing changed."""
        old = self.known.get(url) or {}
        headers = {}
        if old.get("path") and os.path.exists(old["path"]):
            if old.get("etag"):
                headers["If-None-Match"] = old["etag"]
            if old.get("modified"):
                headers["If-Modified-Since"] = old["modified"]
        try:
            r = self._open(url, headers)
        except urllib.error.HTTPError as e:
            if e.code == 304:
                self.state[url] = old
                return Fetched(url, old["path"], old.get("type", ""), False, os.path.getsize(old["path"]))
            self.skipped.append((url, f"HTTP {e.code}"))
            return None
        except (OSError, ValueError, http.client.HTTPException) as e:
            self.skipped.append((url, str(getattr(e, "reason", e))))
            return None
        with r:
            final = normalize(r.geturl()) or url
            ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not ctype or ctype == "application/octet-stream":
                ext = ext_of(final)
                ctype = next((t for t, e in DOC_TYPES.items() if e == ext), ctype)
            is_page = ctype in PAGE_TYPES
            if not is_page and ctype not in DOC_TYPES:
                self.skipped.append((url, f"not a page or document ({ctype or 'unknown type'})"))
                return None
            if is_page and not want_page:
                return None
            limit = PAGE_LIMIT if is_page else DOC_LIMIT
            size = int(r.headers.get("Content-Length") or 0)
            if size > limit:
                self.skipped.append((url, f"too large ({size / 1e6:.0f} MB)"))
                return None
            path = local_name(final, ctype, self.root)
            tmp = path + ".part"
            h, got = hashlib.sha256(), 0
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(tmp, "wb") as f:
                    while True:
                        block = r.read(1 << 20)
                        if not block:
                            break
                        got += len(block)
                        if got > limit:
                            break
                        h.update(block)
                        f.write(block)
            except (OSError, http.client.HTTPException) as e:   # cut off, or a name clash on disk
                self.skipped.append((url, f"download failed: {e}"))
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return None
            if got > limit:
                os.remove(tmp)
                self.skipped.append((url, f"too large (over {limit / 1e6:.0f} MB)"))
                return None
            changed = h.hexdigest() != old.get("sha256")
            os.replace(tmp, path)
            self.state[url] = {"etag": r.headers.get("ETag"), "modified": r.headers.get("Last-Modified"),
                               "path": path, "type": ctype, "sha256": h.hexdigest()}
            if final != url:
                self.state[final] = self.state[url]
            return Fetched(final, path, ctype, changed, got)

    # -------------------------------------------------------------- sitemaps --
    def sitemap_urls(self):
        base = "{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(self.start))
        self.allowed(self.start)
        rp = self.robots.get(base)
        todo = [urllib.parse.urljoin(base + "/", u) for u in getattr(rp, "sitemaps_found", []) or []] or [
            base + "/sitemap.xml", base + "/sitemap_index.xml", base + "/wp-sitemap.xml"]
        seen, found = set(), []
        while todo and len(seen) < 200:
            sm = todo.pop(0)
            if sm in seen:
                continue
            seen.add(sm)
            try:
                with self._open(sm) as r:
                    data = r.read(20 * 1024 ** 2)
                root = ElementTree.fromstring(data)
            except (OSError, ValueError, ElementTree.ParseError):
                continue
            for loc in root.iter():
                if not loc.tag.endswith("loc") or not loc.text:
                    continue
                u = urllib.parse.urljoin(sm, loc.text.strip())
                if root.tag.endswith("sitemapindex"):
                    todo.append(u)
                else:
                    found.append(u)
            if found and not todo:
                break
        return found

    # ----------------------------------------------------------------- crawl --
    def _on_site(self, url):
        return urllib.parse.urlsplit(url).netloc in self.hosts

    def _worth(self, url):
        ext = ext_of(url)
        if ext in SKIP_EXT:
            return False
        if SKIP_PATHS.search(urllib.parse.urlsplit(url).path):
            return False
        return True

    def run(self, on_file):
        """Crawl, calling on_file(Fetched, links) for each page or document; on_file returns
        the page's links (for pages). Returns the number of files fetched."""
        from .kbtext import from_html
        queue, seen, n = [self.start], {self.start}, 0
        for u in self.sitemap_urls():
            u = normalize(u)
            if u and u not in seen and self._on_site(u) and self._worth(u):
                seen.add(u)
                queue.append(u)
        while queue and n < self.max_pages:
            url = queue.pop(0)
            on_site = self._on_site(url)
            is_doc = ext_of(url) in DOC_EXT
            if not on_site and not (is_doc and self.docs_anywhere):
                continue
            if not self.allowed(url):
                self.skipped.append((url, "robots.txt asks robots not to fetch it"))
                continue
            f = self.fetch(url, want_page=on_site)
            if f is None:
                continue
            n += 1
            links = []
            if f.content_type in PAGE_TYPES:
                with open(f.path, "rb") as fh:
                    links = from_html(fh.read()).links
            on_file(f)
            for link in links:
                u = normalize(link, f.url)
                if not u or u in seen or not self._worth(u):
                    continue
                if self._on_site(u) or (self.docs_anywhere and ext_of(u) in DOC_EXT):
                    seen.add(u)
                    queue.append(u)
        if queue:
            self.skipped.append((self.start, f"stopped after {self.max_pages} files "
                                             f"({len(queue)} more links not followed; use --max-pages)"))
        return n
