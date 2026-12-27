"""Test material for knowledge packs: a small supplier website with a PDF catalogue, a Word
manual and an Excel parts list, all made here (no binary files in the repository), and fake
embedding and chat servers that answer like llama-server."""
import hashlib
import json
import math
import os
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_pdf(path, pages):
    """A PDF with Helvetica text. pages: [[(x, y, text), ...], ...] (points from bottom left)."""
    objs = []

    def add(body):
        objs.append(body if isinstance(body, bytes) else body.encode("latin-1"))
        return len(objs)

    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    pages_id = len(objs) + 1 + 2 * len(pages)
    kids = []
    for items in pages:
        ops = []
        for x, y, text in items:
            t = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 10 Tf {x} {y} Td ({t}) Tj ET")
        stream = "\n".join(ops).encode("cp1252")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        kids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
                        f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"))
    assert add("<< /Type /Pages /Kids [" + " ".join(f"{k} 0 R" for k in kids)
               + f"] /Count {len(kids)} >>") == pages_id
    catalog = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, catalog, xref)
    with open(path, "wb") as f:
        f.write(out)


def catalogue_pdf(path):
    """Two pages: an introduction, then a spare parts table in columns."""
    p1 = [(72, 780, "Centrifuge CF-200 Service Catalogue"),
          (72, 750, "The CF-200 benchtop centrifuge reaches 15000 rpm with the angle rotor."),
          (72, 735, "Clean the rotor chamber every month with a neutral detergent.")]
    rows = [("Part number", "Description", "Price EUR"),
            ("LLG-6.263.500", "Angle rotor 24 x 2 ml", "412.00"),
            ("CF2-0047", "Lid gasket, silicone", "18.50"),
            ("CF2-0112", "Drive belt for motor", "36.90"),
            ("9.407 301", "Imbalance sensor", "88.00")]
    p2 = [(72, 780, "Spare parts")]
    y = 750
    for a, b, c in rows:
        p2 += [(72, y, a), (220, y, b), (460, y, c)]
        y -= 16
    make_pdf(path, [p1, p2])


def make_docx(path, paragraphs, table=None):
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    body = []
    for style, text in paragraphs:
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        body.append(f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>")
    if table:
        rows = "".join("<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{c}</w:t></w:r></w:p></w:tc>" for c in r)
                       + "</w:tr>" for r in table)
        body.append(f"<w:tbl>{rows}</w:tbl>")
    doc = f'<?xml version="1.0" encoding="UTF-8"?><w:document {w}><w:body>{"".join(body)}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", doc)


def make_xlsx(path, sheet_name, rows):
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    strings, idx = [], {}

    def s(v):
        if v not in idx:
            idx[v] = len(strings)
            strings.append(v)
        return idx[v]
    xml_rows = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            ref = chr(65 + c) + str(r)
            if isinstance(v, (int, float)):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="s"><v>{s(v)}</v></c>')
        xml_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    sheet = f'<worksheet {ns}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
    sst = f'<sst {ns}>' + "".join(f"<si><t>{x}</t></si>" for x in strings) + "</sst>"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    wb = (f'<workbook {ns} xmlns:r="{rel}"><sheets><sheet name="{sheet_name}" sheetId="1" '
          f'r:id="rId1"/></sheets></workbook>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            '</Relationships>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", sst)


NAV = """<header><div class="logo">Labco Instruments</div></header>
<nav><ul><li><a href="/">Home</a></li><li><a href="/products/">Products</a></li>
<li><a href="/cart/">Cart</a></li><li><a href="/?add-to-cart=12">Buy</a></li></ul></nav>"""
FOOT = """<footer><p>Labco Instruments, 12 rue des Labos, Casablanca. Tel +212 5 00 00 00 00</p></footer>
<div class="cookie">We use cookies to improve this site.</div>"""


def page(title, main, extra=""):
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>"
            f"<body>{NAV}<main>{main}</main>{extra}{FOOT}</body></html>")


def make_site(root, other_host=None):
    """A supplier site. `other_host` ("127.0.0.1:PORT"): a manufacturer server the site links
    a document on."""
    def w(rel, data):
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
    w("robots.txt", "User-agent: *\nDisallow: /private/\nSitemap: /sitemap.xml\n")
    w("sitemap.xml", '<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
      "<url><loc>/products/cf-200.html</loc></url><url><loc>/products/orphan.html</loc></url></urlset>")
    ext = f'<a href="http://{other_host}/manuals/oven-manual.docx">Oven manual</a>' if other_host else ""
    w("index.html", page("Labco Instruments - laboratory equipment",
                         "<h1>Laboratory equipment for Morocco</h1><p>We distribute centrifuges, "
                         "ovens and balances from European makers, with local service and spare parts.</p>"
                         '<p><a href="/products/">Our products</a> | <a href="/docs/cf-200-catalogue.pdf">'
                         'CF-200 catalogue (PDF)</a> | <a href="/private/prices.html">Prices</a> | '
                         f'<a href="/docs/parts.xlsx">Parts list</a> {ext}</p>'))
    w("products/index.html", page("Products", '<h1>Products</h1><ul><li><a href="cf-200.html">'
                                  "Centrifuge CF-200</a></li><li><a href=\"oven-ov50.html\">Oven OV-50</a>"
                                  "</li></ul><p>Every product comes with installation and training.</p>"))
    w("products/cf-200.html", page("Centrifuge CF-200", """
<h1>Centrifuge CF-200</h1>
<p>Benchtop centrifuge for clinical and research labs, 15000 rpm maximum speed, 24 tube angle rotor.</p>
<h2>Spare parts</h2>
<table><tr><th>Part number</th><th>Description</th><th>Price EUR</th></tr>
<tr><td>LLG-6.263.500</td><td>Angle rotor 24 x 2 ml</td><td>412.00</td></tr>
<tr><td>CF2-0047</td><td>Lid gasket, silicone</td><td>18.50</td></tr>
<tr><td>CF2-0112</td><td>Drive belt for motor</td><td>36.90</td></tr></table>
<h2>Warranty</h2><p>Two years on parts and labour, five years on the motor.</p>"""))
    w("products/oven-ov50.html", page("Oven OV-50", "<h1>Drying oven OV-50</h1><p>Forced air drying oven, "
                                      "50 litres, from ambient +10 to 250 degrees Celsius. Temperature "
                                      "uniformity plus or minus 1.5 degrees at 150 degrees.</p>"))
    w("products/orphan.html", page("Balance BX-3", "<h1>Analytical balance BX-3</h1><p>Readability 0.1 mg, "
                                   "capacity 220 g, internal calibration. Only listed in the sitemap.</p>"))
    w("private/prices.html", page("Prices", "<p>Secret dealer prices. Robots must not read this.</p>"))
    w("cart/index.html", page("Cart", "<p>Your cart is empty.</p>"))
    os.makedirs(os.path.join(root, "docs"), exist_ok=True)
    catalogue_pdf(os.path.join(root, "docs", "cf-200-catalogue.pdf"))
    make_xlsx(os.path.join(root, "docs", "parts.xlsx"), "Spare parts",
              [["Ref", "Designation", "Fits"], ["OV5-221", "Door seal 50 l", "OV-50"],
               ["OV5-310", "Heating element 1200 W", "OV-50"], ["BX3-009", "Draft shield glass", "BX-3"]])


def make_manufacturer(root):
    os.makedirs(os.path.join(root, "manuals"), exist_ok=True)
    make_docx(os.path.join(root, "manuals", "oven-manual.docx"),
              [("Heading1", "OV-50 user manual"),
               ("", "Before first use, heat the empty oven to 200 degrees for two hours."),
               ("Heading2", "Error codes")],
              table=[["Code", "Meaning", "What to do"], ["E07", "Door open too long", "Close the door"],
                     ["E12", "Heating element fault", "Replace element OV5-310"]])


class _Static(BaseHTTPRequestHandler):
    root = None
    hits = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        self.hits.append(self.path)
        full = os.path.join(self.root, *[p for p in path.split("/") if p])
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if not os.path.isfile(full):
            self.send_response(404)
            self.end_headers()
            return
        with open(full, "rb") as f:
            data = f.read()
        if path == "/sitemap.xml":             # absolute addresses, as real sitemaps have
            host = self.headers.get("Host")
            data = data.replace(b"<loc>/", f"<loc>http://{host}/".encode())
        etag = '"' + hashlib.md5(data).hexdigest() + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.end_headers()
            return
        ext = os.path.splitext(full)[1]
        ctype = {".html": "text/html; charset=utf-8", ".pdf": "application/pdf", ".txt": "text/plain",
                 ".xml": "application/xml",
                 ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                 ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}.get(ext)
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", etag)
        self.end_headers()
        self.wfile.write(data)


def serve_dir(root):
    """(server, "127.0.0.1:port", hits) serving a folder like a web server."""
    handler = type("H", (_Static,), {"root": root, "hits": []})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"127.0.0.1:{srv.server_address[1]}", handler.hits


def stop(srv):
    srv.shutdown()
    srv.server_close()


# ------------------------------------------------------------ fake servers --
SYNONYMS = {"seal": "gasket", "joint": "gasket", "rotor": "rotor", "belt": "belt", "courroie": "belt",
            "heater": "element", "resistance": "element", "chauffage": "element"}


def fake_vector(text, dims=64):
    """Words hashed into a vector, with a few synonyms mapped together: enough for 'meaning'
    tests to tell a related passage from an unrelated one."""
    v = [0.0] * dims
    for w in re.findall(r"[a-z]+", text.lower()):
        w = SYNONYMS.get(w, w)
        if len(w) < 3:
            continue
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dims] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _Embed(BaseHTTPRequestHandler):
    seen = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.extend(body["input"])
        data = json.dumps({"data": [{"index": i, "embedding": fake_vector(t)}
                                    for i, t in enumerate(body["input"])]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def embed_server():
    """(server, url, inputs seen)."""
    h = type("E", (_Embed,), {"seen": []})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", h.seen


class _Chat(BaseHTTPRequestHandler):
    requests = None
    answer = "The lid gasket is CF2-0047 [1]."

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = b"<html>chat page</html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = re.findall(r"\S+\s*", self.answer)
            for w in words:
                ev = {"choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
            ev = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        data = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant",
                                                                "content": self.answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def chat_server(answer=None):
    """(server, base url, requests received)."""
    h = type("C", (_Chat,), {"requests": [], **({"answer": answer} if answer else {})})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", h.requests


FAKE_LLAMA_SERVER = r'''#!/usr/bin/env python3
# Answers like `llama-server --embedding`: /health and /v1/embeddings.
import sys, os
sys.path.insert(0, %r)
if "--help" in sys.argv:
    print("--embedding --pooling")
    sys.exit(0)
from http.server import ThreadingHTTPServer
import kb_fixtures
port = int(sys.argv[sys.argv.index("--port") + 1])
with open(os.environ["FAKE_ARGS"], "w") as f:
    f.write(" ".join(sys.argv[1:]))
srv = ThreadingHTTPServer(("127.0.0.1", port), type("E", (kb_fixtures._Embed,), {"seen": []}))
srv.serve_forever()
'''
