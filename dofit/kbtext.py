"""Turn documents into text a knowledge pack can search, and cut that text into passages.

Web pages, PDFs, Word (.docx), Excel (.xlsx), CSV and plain text. Tables stay tables: each
row becomes one line, "| cell | cell |", and a long table is cut between rows, never inside
one, with its header row repeated at the top of every piece. That keeps a spare part's number,
name and price on the same line, which is what a question about that part needs.

Only the standard library is used. PDFs need `pdftotext` (poppler-utils), which keeps the
columns of a table lined up; the Python package pypdf is used when it is installed and
pdftotext is not.
"""
import csv
import html
import io
import os
import re
import shutil
import subprocess
import unicodedata
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree

TARGET = 1200        # characters a passage aims for
MAX = 2000           # a paragraph longer than this is cut
DOC_EXT = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"}
PAGE_EXT = {".html", ".htm"}


class Doc:
    """A document's text, page by page. `pages` is [(page number or 0, text)]."""

    def __init__(self, title, pages, kind, links=()):
        self.title, self.pages, self.kind, self.links = title, pages, kind, list(links)

    @property
    def text(self):
        return "\n\n".join(t for _, t in self.pages)


class NoTextError(ValueError):
    """The file has no text Dofit can read (a scanned PDF, a missing PDF tool, ...)."""


# ------------------------------------------------------------------ web pages --
SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg",
        "template", "iframe", "button", "select"}
BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "dl", "dt", "dd",
         "br", "hr", "table", "tbody", "thead", "blockquote", "pre", "figure", "figcaption"}
HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
VOID = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source",
        "track", "wbr", "param"}


class _Html(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines, self.main_lines = [], []
        self.buf, self.cells, self.cell = [], None, None
        self.skip = 0                     # depth inside tags whose text is not content
        self.main = 0                     # depth inside <main> / role=main
        self.stack = []
        self.skipping = []                # per open tag: whether it started a skipped part
        self.title, self.in_title, self.heading = "", False, 0
        self.links = []
        self.canonical = None

    def _flush(self):
        text = " ".join("".join(self.buf).split())
        self.buf = []
        if not text:
            return
        if self.heading:
            text = "#" * self.heading + " " + text
        self.lines.append(text)
        if self.main:
            self.main_lines.append(text)

    def _line(self, text):
        self.lines.append(text)
        if self.main:
            self.main_lines.append(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag == "link" and "canonical" in (a.get("rel") or "").split() and a.get("href"):
            self.canonical = a["href"]
        if tag == "title":
            self.in_title = True
        if tag in VOID:
            if tag == "br" and not self.skip:
                if self.cell is not None:
                    self.cell.append(" ")
                else:
                    self._flush()
            return
        self.stack.append(tag)
        is_main = tag == "main" or a.get("role") == "main"
        if is_main:
            self.main += 1
        # aria-hidden and hidden count too, so _close needs to know which tag started a skip
        skipped = tag in SKIP or (a.get("aria-hidden") == "true") or "hidden" in a
        self.skipping.append(skipped)
        if skipped:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "tr":
            self._flush()
            self.cells = []
        elif tag in ("td", "th") and self.cells is not None:
            self.cell = []
        elif tag in HEADINGS:
            self._flush()
            self.heading = HEADINGS[tag]
        elif tag in BLOCK:
            self._flush()
            if tag == "li":
                self.buf.append("- ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in VOID or tag not in self.stack:
            return
        # close everything opened after `tag` too (pages often leave <p> or <td> open)
        while self.stack:
            t = self.stack.pop()
            self._close(t, self.skipping.pop())
            if t == tag:
                break

    def _close(self, tag, skipped):
        if tag == "main" and self.main:
            self.main -= 1
        if skipped:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag in ("td", "th") and self.cell is not None and self.cells is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.cells is not None:
            if any(self.cells):
                self._line("| " + " | ".join(self.cells) + " |")
            self.cells = None
        elif tag in HEADINGS:
            self._flush()
            self.heading = 0
        elif tag in BLOCK:
            self._flush()

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        else:
            self.buf.append(data)

    def close(self):
        super().close()
        while self.stack:
            self._close(self.stack.pop(), self.skipping.pop())
        self._flush()


def from_html(raw, encoding=None):
    """A web page's main text, its title and every link on it."""
    if isinstance(raw, bytes):
        enc = encoding
        if not enc:
            m = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", raw[:4096], re.I)
            enc = m.group(1).decode() if m else "utf-8"
        try:
            raw = raw.decode(enc, errors="replace")
        except LookupError:
            raw = raw.decode("utf-8", errors="replace")
    p = _Html()
    p.feed(raw)
    p.close()
    # the page's own content when it marks it (<main>), else everything but menus and footers
    lines = p.main_lines if sum(map(len, p.main_lines)) >= 200 else p.lines
    title = " ".join(html.unescape(p.title).split())
    return Doc(title, [(0, "\n".join(lines))], "page", p.links + ([p.canonical] if p.canonical else []))


# ------------------------------------------------------------------------ PDF --
_POPPLER = {}


def is_poppler(exe):
    """Poppler's pdftotext, not the older xpdf one (shipped with some Windows tools), whose
    -layout output mixed up the rows of a table in the tests on Windows."""
    if exe not in _POPPLER:
        try:
            r = subprocess.run([exe, "-v"], capture_output=True, timeout=20)
            _POPPLER[exe] = b"poppler" in (r.stdout + r.stderr).lower()
        except (OSError, subprocess.TimeoutExpired):
            _POPPLER[exe] = False
    return _POPPLER[exe]


def pdf_tool():
    """'pdftotext' (Poppler's), 'pypdf', 'pdftotext' (another one), or None."""
    exe = shutil.which("pdftotext")
    if exe and is_poppler(exe):
        return "pdftotext"
    try:
        import pypdf  # noqa: F401  (optional)
        return "pypdf"
    except ImportError:
        return "pdftotext" if exe else None


PDF_HINT = ("PDFs need pdftotext: install poppler-utils (Linux: sudo apt install poppler-utils; "
            "macOS: brew install poppler; Windows: winget install oschwartz10612.Poppler), "
            "or `pip install pypdf`")


def from_pdf(path):
    tool = pdf_tool()
    if tool == "pdftotext":
        try:
            out = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", path, "-"],
                                 capture_output=True, timeout=600).stdout.decode("utf-8", "replace")
        except (OSError, subprocess.TimeoutExpired) as e:
            raise NoTextError(f"pdftotext failed: {e}")
        pages = out.split("\f")
    elif tool == "pypdf":
        import pypdf
        try:
            reader = pypdf.PdfReader(path)
            pages = [(pg.extract_text(extraction_mode="layout") or "") for pg in reader.pages]
        except Exception as e:          # pypdf raises many kinds on damaged files
            raise NoTextError(f"cannot read this PDF: {e}")
    else:
        raise NoTextError(PDF_HINT)
    pages = [(i + 1, _tidy_layout(t)) for i, t in enumerate(pages)]
    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise NoTextError("no text in this PDF (a scan? Dofit does not read text in images)")
    title = ""
    for line in pages[0][1].splitlines():
        if len(line.strip()) > 3:
            title = " ".join(line.split())[:120]
            break
    return Doc(title, pages, "pdf")


def _tidy_layout(text):
    """pdftotext -layout output: trailing spaces and runs of empty lines gone, columns kept."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    out, blank = [], 0
    for ln in lines:
        blank = blank + 1 if not ln else 0
        if blank <= 1:
            out.append(ln)
    return "\n".join(out).strip("\n")


# --------------------------------------------------------- Word, Excel, CSV --
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _wtext(el):
    parts = []
    for node in el.iter():
        if node.tag == W + "t" and node.text:
            parts.append(node.text)
        elif node.tag in (W + "tab",):
            parts.append(" ")
        elif node.tag in (W + "br", W + "cr"):
            parts.append(" ")
    return " ".join("".join(parts).split())


def from_docx(path):
    try:
        with zipfile.ZipFile(path) as z:
            root = ElementTree.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
        raise NoTextError(f"not a Word file Dofit can read: {e}")
    body = root.find(W + "body")
    lines = []
    for el in (body if body is not None else []):
        if el.tag == W + "p":
            t = _wtext(el)
            style = el.find(f"{W}pPr/{W}pStyle")
            level = 0
            if style is not None:
                m = re.match(r"(?i)(heading|titre)\s*(\d)", style.get(W + "val", ""))
                level = int(m.group(2)) if m else 0
            if t:
                lines.append(("#" * level + " " if level else "") + t)
            elif lines and lines[-1]:
                lines.append("")
        elif el.tag == W + "tbl":
            lines.append("")
            for tr in el.iter(W + "tr"):
                cells = [_wtext(tc) for tc in tr.findall(W + "tc")]
                if any(cells):
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    title = next((ln.lstrip("# ") for ln in lines if ln.strip()), "")[:120]
    return Doc(title, [(0, "\n".join(lines).strip())], "docx")


def _col(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def from_xlsx(path):
    """Each sheet becomes one table; its first non-empty row is the header."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise NoTextError(f"not an Excel file Dofit can read: {e}")
    with z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(S + "si"):
                shared.append("".join(t.text or "" for t in si.iter(S + "t")))
        names = {}
        try:
            wb = ElementTree.fromstring(z.read("xl/workbook.xml"))
            rels = ElementTree.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            targets = {r.get("Id"): r.get("Target") for r in rels}
            rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            for sh in wb.iter(S + "sheet"):
                t = targets.get(sh.get(rid), "")
                t = t.lstrip("/")
                names["xl/" + t if not t.startswith("xl/") else t] = sh.get("name")
        except (KeyError, ElementTree.ParseError):
            pass
        sheets = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        sheets.sort(key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
        pages = []
        for i, name in enumerate(sheets):
            root = ElementTree.fromstring(z.read(name))
            rows = []
            for row in root.iter(S + "row"):
                cells = {}
                for c in row.findall(S + "c"):
                    v = c.find(S + "v")
                    t = c.get("t")
                    if t == "inlineStr":
                        text = "".join(x.text or "" for x in c.iter(S + "t"))
                    elif v is None or v.text is None:
                        continue
                    elif t == "s":
                        try:
                            text = shared[int(v.text)]
                        except (ValueError, IndexError):
                            text = ""
                    else:
                        text = v.text
                        if re.fullmatch(r"-?\d+\.0", text):
                            text = text[:-2]
                    if c.get("r"):
                        cells[_col(c.get("r"))] = " ".join(text.split())
                    else:
                        cells[len(cells)] = " ".join(text.split())
                if any(cells.values()):
                    width = max(cells) + 1
                    rows.append("| " + " | ".join(cells.get(k, "") for k in range(width)) + " |")
            if rows:
                # page 0: a sheet is named by its heading, not a page number
                pages.append((0, f"# {names.get(name, f'Sheet {i + 1}')}\n" + "\n".join(rows)))
    if not pages:
        raise NoTextError("the workbook is empty")
    return Doc(os.path.splitext(os.path.basename(path))[0], pages, "xlsx")


def from_csv(path):
    with open(path, "rb") as f:
        raw = f.read()
    text = _decode(raw)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = ["| " + " | ".join(" ".join(c.split()) for c in r) + " |"
            for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    return Doc(os.path.splitext(os.path.basename(path))[0], [(0, "\n".join(rows))], "csv")


def _decode(raw):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def from_text(path):
    with open(path, "rb") as f:
        text = _decode(f.read())
    title = next((ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), "")[:120]
    return Doc(title, [(0, text.strip())], "text")


def read_file(path, content_type=""):
    """A Doc for any supported file, chosen by its extension or (for downloads) content type."""
    ext = os.path.splitext(path)[1].lower()
    ct = (content_type or "").split(";")[0].strip().lower()
    if ext == ".pdf" or ct == "application/pdf":
        return from_pdf(path)
    if ext == ".docx" or "wordprocessingml" in ct:
        return from_docx(path)
    if ext == ".xlsx" or "spreadsheetml" in ct:
        return from_xlsx(path)
    if ext == ".csv" or ct == "text/csv":
        return from_csv(path)
    if ext in PAGE_EXT or ct in ("text/html", "application/xhtml+xml"):
        with open(path, "rb") as f:
            return from_html(f.read())
    if ext in (".txt", ".md") or ct.startswith("text/"):
        return from_text(path)
    raise NoTextError(f"Dofit does not read {ext or ct or 'this kind of'} files")


def supported(path):
    return os.path.splitext(path)[1].lower() in DOC_EXT | PAGE_EXT


# --------------------------------------------------------------- boilerplate --
def drop_repeated(docs, share=0.3, at_least=5):
    """Lines that appear on many pages of one site (menus, cookie notices, contact blocks)
    are left out of every page. `docs` is a list of Doc; changed in place."""
    pages = [d for d in docs if d.kind == "page"]
    if len(pages) < at_least:
        return set()
    count = {}
    for d in pages:
        for ln in set(d.text.splitlines()):
            if ln.strip():
                count[ln] = count.get(ln, 0) + 1
    limit = max(at_least, share * len(pages))
    common = {ln for ln, n in count.items() if n >= limit}
    for d in pages:
        d.pages = [(n, "\n".join(ln for ln in t.splitlines() if ln not in common)) for n, t in d.pages]
    return common


# -------------------------------------------------------------------- passages --
_GAP = re.compile(r"\S {2,}\S")


def is_table_line(line):
    s = line.strip()
    return (s.startswith("|") and s.endswith("|")) or len(_GAP.findall(line)) >= 2


def _blocks(text):
    """Split text into ("table" | "text" | "heading", lines) blocks."""
    blocks, cur, kind = [], [], None
    for ln in text.splitlines():
        if not ln.strip():
            if cur:
                blocks.append((kind, cur))
            cur, kind = [], None
            continue
        if re.match(r"#{1,6} ", ln.strip()):
            if cur:
                blocks.append((kind, cur))
            blocks.append(("heading", [ln.strip()]))
            cur, kind = [], None
            continue
        k = "table" if is_table_line(ln) else "text"
        if kind == "table" and k == "text" and re.match(r" {4,}\S", ln):
            k = "table"                    # a wrapped cell of a PDF table, on its own line
        if cur and k != kind:
            # a table keeps the short title line just above it (e.g. "Spare parts")
            if k == "table" and kind == "text" and len(cur) == 1 and len(cur[0]) < 80:
                kind = "table"
            else:
                blocks.append((kind, cur))
                cur = []
        if not cur:
            kind = k
        cur.append(ln)
    if cur:
        blocks.append((kind, cur))
    # one table line alone is just text with gaps
    return [("text" if k == "table" and len(ls) < 2 else k, ls) for k, ls in blocks]


def _sentences(text, limit):
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?;:])\s+", text):
        while len(s) > limit:              # no full stop for a long stretch
            cut = s.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(s[:cut])
            s = s[cut:].lstrip()
        if cur and len(cur) + 1 + len(s) > limit:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        parts.append(cur)
    return parts


def _pieces(kind, lines):
    """A block as one or more strings of at most MAX characters."""
    text = "\n".join(lines)
    if len(text) <= MAX:
        return [text]
    if kind == "table":
        # header: the first row(s) up to and including a markdown rule or the first row
        head = lines[:1]
        if len(lines) > 2 and set(lines[1].replace("|", "").strip()) <= set("-: "):
            head = lines[:2]
        if len("\n".join(head)) > MAX // 2:
            head = []
        out, cur = [], list(head)
        for ln in lines[len(head):]:
            if len(ln) > MAX:
                ln = ln[:MAX]
            if len("\n".join(cur + [ln])) > MAX and len(cur) > len(head):
                out.append("\n".join(cur))
                cur = list(head)
            cur.append(ln)
        if len(cur) > len(head):
            out.append("\n".join(cur))
        return out
    out = []
    for ln in lines:
        out.extend(_sentences(ln, MAX) if len(ln) > MAX else [ln])
    merged, cur = [], ""
    for p in out:
        if cur and len(cur) + 1 + len(p) > MAX:
            merged.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        merged.append(cur)
    return merged


class Passage:
    def __init__(self, page, heading, text):
        self.page, self.heading, self.text = page, heading, text

    def __repr__(self):
        return f"Passage(p{self.page}, {self.heading!r}, {self.text[:40]!r})"


def passages(doc):
    """Cut a Doc into passages of about TARGET characters. A passage never mixes pages,
    never cuts a table row, and knows the last heading above it."""
    out = []
    for page, text in doc.pages:
        heading, cur, cur_heading = "", [], ""
        for kind, lines in _blocks(text):
            if kind == "heading":
                if cur:
                    out.append(Passage(page, cur_heading, "\n\n".join(cur)))
                    cur = []
                heading = lines[0].lstrip("#").strip()
                cur_heading = heading
                continue
            for piece in _pieces(kind, lines):
                size = sum(len(c) + 2 for c in cur)
                if cur and size + len(piece) > TARGET:
                    out.append(Passage(page, cur_heading, "\n\n".join(cur)))
                    cur, cur_heading = [], heading
                cur.append(piece)
        if cur:
            out.append(Passage(page, cur_heading, "\n\n".join(cur)))
    return [p for p in out if len(p.text.strip()) >= 20 or re.search(r"\d", p.text)]


# ------------------------------------------------------------------- search terms --
_WORD = re.compile(r"\w+(?:[-./]\w+)*")


def fold(word):
    """Lowercase without accents: "Débit" and "debit" match."""
    w = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in w if not unicodedata.combining(c))


def terms(text):
    """Search terms of a text. A code like "LLG-6.263.500" gives the whole code, the code
    without its separators ("llg6263500") and each part, so "6.263.500", "6263500" and
    "LLG-6.263.500" all find it."""
    out = []
    for m in _WORD.finditer(text):
        w = fold(m.group()).strip("_")
        if not w:
            continue
        parts = [p for p in re.split(r"[-./_]", w) if p]
        if len(parts) > 1:
            out.extend(code_forms(w))
            out.extend(parts)
        else:
            out.append(w)
    return out


def code_forms(w):
    """A code as written, without separators, and its endings: "llg-6.263.500" gives
    "llg-6.263.500", "llg6263500", "6.263.500", "6263500", "263.500", "263500"."""
    pieces = re.split(r"([-./_])", w)            # parts and the separators between them
    forms = []
    for i in range(0, len(pieces) - 2, 2):       # every ending of at least two parts
        tail = "".join(pieces[i:]).strip("-./_")
        if not tail:
            continue
        forms.append(tail)
        forms.append(re.sub(r"[-./_]", "", tail))
    return list(dict.fromkeys(forms))


def is_code(term):
    """A part number or model code: letters and digits mixed, or a long number."""
    return bool(re.search(r"\d", term)) and (len(term) >= 4 or bool(re.search(r"[a-z]", term)))
