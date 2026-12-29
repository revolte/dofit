"""Knowledge packs: reading documents, keeping tables whole, crawling a site politely, hybrid
search, answering with sources, the chat address, and sharing a pack as one file.
Everything runs against local test servers: no network, GPU or model files."""
import gc
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from contextlib import redirect_stdout

from dofit import kb, kbcrawl, kbtext
from tests import kb_fixtures as F

HAS_PDF = kbtext.pdf_tool() is not None


class Tmp(unittest.TestCase):
    def setUp(self):
        # windows left by the window tests are freed here, on the main thread: freed by chance
        # on a test server's thread, Tcl ends the whole process (seen on Windows, Python 3.9)
        gc.collect()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old_kb = os.environ.get("DOFIT_KB_DIR")
        os.environ["DOFIT_KB_DIR"] = os.path.join(self.tmp, "packs")
        self.addCleanup(self._restore)

    def _restore(self):
        if self.old_kb is None:
            os.environ.pop("DOFIT_KB_DIR", None)
        else:
            os.environ["DOFIT_KB_DIR"] = self.old_kb

    def run_kb(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = kb.main(list(args))
        return code, out.getvalue()


class TestText(unittest.TestCase):
    def test_html_keeps_main_content_and_table_rows(self):
        html = F.page("Centrifuge CF-200", "<h2>Spare parts</h2><table><tr><th>Part</th><th>Name</th></tr>"
                      "<tr><td>CF2-0047</td><td>Lid gasket</td></tr></table>" + "<p>x</p>" * 3
                      + "<p>" + "Benchtop centrifuge. " * 12 + "</p>")
        d = kbtext.from_html(html.encode())
        self.assertEqual(d.title, "Centrifuge CF-200")
        self.assertIn("| CF2-0047 | Lid gasket |", d.text)
        self.assertIn("## Spare parts", d.text)
        self.assertNotIn("Cart", d.text)                 # the menu
        self.assertNotIn("rue des Labos", d.text)        # the footer
        self.assertIn("/cart/", d.links)

    def test_text_after_a_hidden_element_is_kept(self):
        # GitHub's pages: an aria-hidden <span> near the top hid the rest of the page
        page = ('<html><body><a href="/"><span aria-hidden="true">*</span> Home</a>'
                '<div hidden>secret menu</div><p>Release b13759 is the newest.</p>'
                '<header><span aria-hidden="true">x</span>site menu</header>'
                '<p>Second paragraph stays.</p></body></html>')
        t = kbtext.from_html(page.encode()).text
        self.assertIn("Release b13759 is the newest.", t)
        self.assertIn("Second paragraph stays.", t)
        for gone in ("secret menu", "site menu", "*"):
            self.assertNotIn(gone, t)

    def test_long_table_is_cut_between_rows_with_its_header_repeated(self):
        rows = ["| Part | Description | Price |"] + [f"| P-{i:04d} | Part number {i} of the pump | {i}.00 |"
                                                    for i in range(200)]
        doc = kbtext.Doc("Pump", [(3, "Spare parts\n" + "\n".join(rows))], "pdf")
        ps = kbtext.passages(doc)
        self.assertGreater(len(ps), 3)
        for p in ps:
            self.assertTrue(p.text.splitlines()[0].startswith("| Part |") or "Spare parts" in p.text, p)
            self.assertLessEqual(len(p.text), kbtext.MAX + 100)
            self.assertEqual(p.page, 3)
            for ln in p.text.splitlines():
                if ln.startswith("| P-"):
                    self.assertTrue(ln.endswith("|"), ln)   # no row cut in two
        found = [r for p in ps for r in p.text.splitlines() if r.startswith("| P-")]
        self.assertEqual(len(found), 200)                    # every row once

    def test_layout_table_from_a_pdf_stays_one_block(self):
        text = ("Spare parts\n\nPart number     Description             Price EUR\n"
                "LLG-6.263.500   Angle rotor 24 x 2 ml   412.00\n"
                "CF2-0047        Lid gasket, silicone    18.50\n")
        blocks = kbtext._blocks(text)
        self.assertEqual([k for k, _ in blocks], ["text", "table"])

    def test_passages_remember_their_heading(self):
        doc = kbtext.Doc("Manual", [(0, "# Cleaning\nWipe the rotor every week.\n\n# Error codes\n"
                                       "| E12 | Heating element fault |\n| E07 | Door open |")], "docx")
        ps = kbtext.passages(doc)
        self.assertEqual([p.heading for p in ps], ["Cleaning", "Error codes"])

    def test_codes_are_found_with_or_without_separators(self):
        t = set(kbtext.terms("Rotor LLG-6.263.500 and sensor 9.407 301"))
        for form in ("llg-6.263.500", "llg6263500", "6.263.500", "6263500"):
            self.assertIn(form, t)
        self.assertTrue(kbtext.is_code("cf20047"))
        self.assertFalse(kbtext.is_code("rotor"))
        self.assertEqual(kbtext.fold("Débit Électrique"), "debit electrique")

    def test_word_excel_and_csv(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        F.make_manufacturer(tmp)
        d = kbtext.read_file(os.path.join(tmp, "manuals", "oven-manual.docx"))
        self.assertEqual(d.title, "OV-50 user manual")
        self.assertIn("# OV-50 user manual", d.text)
        self.assertIn("| E12 | Heating element fault | Replace element OV5-310 |", d.text)
        x = os.path.join(tmp, "p.xlsx")
        F.make_xlsx(x, "Pièces", [["Ref", "Qty"], ["OV5-221", 4], ["OV5-310", 2.0]])
        d = kbtext.read_file(x)
        self.assertIn("# Pièces", d.text)
        self.assertIn("| OV5-310 | 2 |", d.text)
        c = os.path.join(tmp, "p.csv")
        with open(c, "w", encoding="cp1252") as f:
            f.write("Réf;Désignation\nA-1;Joint de porte\n")
        self.assertIn("| A-1 | Joint de porte |", kbtext.read_file(c).text)

    @unittest.skipUnless(HAS_PDF, "needs pdftotext or pypdf")
    def test_pdf_pages_and_columns(self):
        p = os.path.join(tempfile.mkdtemp(), "cat.pdf")
        self.addCleanup(shutil.rmtree, os.path.dirname(p))
        F.catalogue_pdf(p)
        d = kbtext.read_file(p)
        self.assertEqual(d.title, "Centrifuge CF-200 Service Catalogue")
        self.assertEqual([n for n, _ in d.pages], [1, 2])
        self.assertTrue(all(p.page == 2 for p in kbtext.passages(d) if "CF2-0047" in p.text))
        exe = shutil.which("pdftotext")
        if exe and kbtext.is_poppler(exe):     # columns: Poppler only (xpdf's mixes rows up)
            row = next(ln for ln in d.pages[1][1].splitlines() if "CF2-0047" in ln)
            self.assertIn("Lid gasket", row)              # the row's cells stay on one line
            self.assertIn("18.50", row)

    def test_repeated_site_text_is_dropped(self):
        docs = [kbtext.Doc(f"p{i}", [(0, f"Call us: +212 5 00\nProduct {i} details")], "page")
                for i in range(6)]
        kbtext.drop_repeated(docs)
        self.assertTrue(all("Call us" not in d.text and "details" in d.text for d in docs))


class TestQuestions(unittest.TestCase):
    def test_price_questions(self):
        for q in ("for CFA do you have any prices", "Quel est le prix ?", "how much is it",
                  "Combien coûte le San++", "ICP-OES rental", "le devis OCP"):
            self.assertTrue(kb.asks_price(q), q)
        for q in ("Quantima specifications", "wavelength range of the Integra"):
            self.assertFalse(kb.asks_price(q), q)

    def test_amounts(self):
        for t in ("673 312,00 MAD", "Total HT : 95.677,35 DHS", "71,40 EUR", "€ 1.250", "$12,500",
                  "| P.U HT (MAD) |", "Prix unitaire"):
            self.assertTrue(kb.MONEY.search(t), t)
        for t in ("Zn 213 nm | (9.4 V) € 4+", "Height 44\n10\n$\ns", "40.68 MHz", "1500 W"):
            self.assertFalse(kb.MONEY.search(t), t)

    def test_a_follow_up_is_searched_with_the_question_before(self):
        first = "What is the price of the ICP-OES?"
        self.assertEqual(kb.search_question([first, "are the prices listed in other document"]),
                         first + "\nare the prices listed in other document")
        self.assertEqual(kb.search_question([first, "and the San++?"]), first + "\nand the San++?")
        self.assertEqual(kb.search_question([first, "for CFA do you have any prices"]),
                         "for CFA do you have any prices")
        self.assertEqual(kb.search_question(["only one"]), "only one")
        self.assertEqual(kb.search_question([]), "")

    def test_file_name_words(self):
        self.assertEqual(kb.file_name_words("/d/Devis_OCP Safi.docx"), "Devis OCP Safi")
        self.assertEqual(kb.file_name_words("https://x.example/a.pdf"), "")


class TestCrawl(unittest.TestCase):
    def test_addresses(self):
        self.assertEqual(kbcrawl.start_url("instrumar.co"), "https://instrumar.co/")
        self.assertTrue(kbcrawl.looks_like_site("instrumar.co"))
        self.assertTrue(kbcrawl.looks_like_site("https://x.ma/catalogue"))
        self.assertFalse(kbcrawl.looks_like_site(tempfile.gettempdir()))
        n = kbcrawl.normalize
        self.assertEqual(n("/p?utm_source=x&id=3#top", "https://a.ma/"), "https://a.ma/p?id=3")
        self.assertIsNone(n("/?add-to-cart=12", "https://a.ma/"))
        self.assertIsNone(n("mailto:x@a.ma", "https://a.ma/"))
        # a link written with spaces is sent encoded; one already encoded is left alone
        self.assertEqual(n("/f/LLG uniROLLER 6_UK.pdf", "https://a.ma/"),
                         "https://a.ma/f/LLG%20uniROLLER%206_UK.pdf")
        self.assertEqual(n("/f/a%20b.pdf", "https://a.ma/"), "https://a.ma/f/a%20b.pdf")
        root = os.path.join("r")
        self.assertEqual(kbcrawl.local_name("https://a.ma/docs/", "text/html", root),
                         os.path.join("r", "a.ma", "docs", "index.html"))
        self.assertTrue(kbcrawl.local_name("https://a.ma/f.php?id=1", "application/pdf", root)
                        .endswith(".pdf"))
        self.assertNotIn("..", kbcrawl.local_name("https://a.ma/../../etc/passwd", "text/html", root))


class TestPack(Tmp):
    def site(self):
        man = os.path.join(self.tmp, "man")
        F.make_manufacturer(man)
        ms, mhost, self.mhits = F.serve_dir(man)
        self.addCleanup(F.stop, ms)
        site = os.path.join(self.tmp, "site")
        F.make_site(site, other_host=mhost)
        ss, host, self.hits = F.serve_dir(site)
        self.addCleanup(F.stop, ss)
        es, self.eurl, self.seen = F.embed_server()
        self.addCleanup(F.stop, es)
        return f"http://{host}/", site

    def test_site_crawl_search_update_and_remove(self):
        url, site = self.site()
        code, out = self.run_kb("add", "labco", url, "--delay", "0", "--embed-url", self.eurl)
        self.assertEqual(code, 0, out)
        paths = set(h.split("?")[0] for h in self.hits)
        self.assertIn("/products/orphan.html", paths)             # found through the sitemap
        self.assertIn("/sitemap.xml", paths)
        self.assertNotIn("/private/prices.html", paths)           # robots.txt says no
        self.assertNotIn("/cart/", paths)                          # shop pages are skipped
        self.assertNotIn("/", [h for h in self.hits if "add-to-cart" in h])
        self.assertIn("/manuals/oven-manual.docx", self.mhits)     # a document on another site
        self.assertIn("robots.txt", out)
        pack = kb.Pack(kb.pack_path("labco"))
        self.addCleanup(pack.close)
        st = pack.stats()
        self.assertEqual(st["passages"], st["with_vectors"])
        self.assertFalse(any(t.startswith("Instruct:") for t in self.seen))   # passages: no query prefix
        # exact part number, written three ways
        for q in ("LLG-6.263.500", "6263500", "price of rotor 6.263.500"):
            hits = pack.search(q, n=3)
            self.assertIn("LLG-6.263.500", hits[0].text, q)
        # the downloaded originals are in the pack
        self.assertTrue(os.path.isdir(os.path.join(pack.path, "files")))
        # nothing changed: nothing read again
        code, out = self.run_kb("update", "labco", "--delay", "0", "--embed-url", self.eurl)
        self.assertIn("0 new, 0 changed", out)
        # a page changes: only it is read again
        with open(os.path.join(site, "products", "oven-ov50.html"), "a") as f:
            f.write("<main><p>New: digital timer up to 99 hours on the OV-50.</p></main>")
        n_seen = len(self.seen)
        code, out = self.run_kb("update", "labco", "--delay", "0", "--embed-url", self.eurl)
        self.assertIn("0 new, 1 changed", out)
        self.assertLess(len(self.seen) - n_seen, 5)
        pack2 = kb.Pack(kb.pack_path("labco"))
        self.addCleanup(pack2.close)
        self.assertIn("timer", pack2.search("digital timer hours", n=1)[0].text)
        code, out = self.run_kb("remove", "labco", url)
        self.assertEqual(code, 0, out)
        self.assertEqual(pack2.stats()["docs"], 0)

    def test_meaning_search_finds_other_words(self):
        url, _ = self.site()
        self.run_kb("add", "labco", url, "--delay", "0", "--embed-url", self.eurl)
        pack = kb.Pack(kb.pack_path("labco"))
        self.addCleanup(pack.close)
        emb = kb.Embedder(url=self.eurl)
        # "courroie" (French for belt) is not in any document; the fake model maps it to "belt"
        self.assertEqual(pack.search("courroie", n=3), [])
        hits = pack.search("courroie", n=3, embedder=emb)
        self.assertTrue(any("Drive belt" in h.text for h in hits))
        # a question with nothing in the pack adds no passages to a chat
        self.assertEqual(pack.search("hello there", embedder=emb, relevant_only=True), [])

    def test_folder_source_and_deleted_files(self):
        folder = os.path.join(self.tmp, "docs")
        F.make_manufacturer(folder)
        with open(os.path.join(folder, "notes.txt"), "w") as f:
            f.write("Service contract with OCP: visit every 6 months.\n")
        with open(os.path.join(folder, "photo.jpg"), "wb") as f:
            f.write(b"\xff\xd8")
        code, out = self.run_kb("add", os.path.join(self.tmp, "mypack"), folder, "--embed", "none")
        self.assertEqual(code, 0, out)
        pack = kb.Pack(os.path.join(self.tmp, "mypack"))      # a pack in a folder of one's choice
        self.addCleanup(pack.close)
        self.assertEqual(pack.stats()["docs"], 2)
        self.assertIn("E12", pack.search("E12", n=1)[0].text)
        os.remove(os.path.join(folder, "notes.txt"))
        code, out = self.run_kb("update", os.path.join(self.tmp, "mypack"), "--embed", "none")
        self.assertIn("1 removed", out)

    def test_the_same_passage_from_page_copies_is_shown_once(self):
        folder = os.path.join(self.tmp, "copies")
        os.makedirs(folder)
        for i in range(4):          # a site serving one page under several addresses
            with open(os.path.join(folder, f"copy{i}.txt"), "w") as f:
                f.write("Quantima ICP-OES accessories for every analysis.\n")
        with open(os.path.join(folder, "brochure.txt"), "w") as f:
            f.write("Quantima specifications: RF generator 40.68 MHz.\n")
        code, out = self.run_kb("add", os.path.join(self.tmp, "cp"), folder, "--embed", "none")
        self.assertEqual(code, 0, out)
        pack = kb.Pack(os.path.join(self.tmp, "cp"))
        self.addCleanup(pack.close)
        texts = [h.text for h in pack.search("Quantima", n=3)]
        self.assertEqual(len(texts), 2, texts)
        self.assertTrue(any("40.68" in t for t in texts))

    def _pack_with(self, docs):
        pack = kb.Pack(os.path.join(self.tmp, "own"), create=True)
        self.addCleanup(pack.close)
        for i, (source, title, text) in enumerate(docs):
            pack.index_doc("o", source, source, kbtext.Doc(title, [(0, text)], "txt"), str(i))
        pack.db.commit()
        return pack

    def test_a_price_question_finds_the_quote_not_the_brochures(self):
        web = [(f"https://maker.example/icp{i}", "ICP-OES",
                "ICP-OES spectrometer. The ICP-OES torch, ICP-OES optics, ICP-OES software.")
               for i in range(40)]
        quote = ("/home/me/Devis OCP - Location ICP-OES 3 ans.docx", "Devis",
                 "| N° | Désignation | Qté | P.U HT (MAD) |\n| 1 | Spectromètre EXPEC 6500 | 1 | 673 312,00 |")
        pack = self._pack_with(web + [quote])
        hits = pack.search("price of the ICP-OES", n=3, relevant_only=True)
        self.assertEqual(hits[0].source, quote[0], [h.source for h in hits])
        # a question that is not about prices keeps its order
        self.assertTrue(pack.search("ICP-OES torch", n=1)[0].source.startswith("https://"))

    def test_the_own_files_are_ranked_among_themselves_too(self):
        web = [(f"https://shop.example/p{i}", "Skalar", f"Skalar SAN++ analyzer SAN++ SAN++ news {i}")
               for i in range(80)]
        mine = ("/home/me/Offres/maintenance SAN++.pdf", "Offre", "Maintenance of the SAN++ analyzer.")
        pack = self._pack_with(web + [mine])
        self.assertIn(mine[0], [h.source for h in pack.search("SAN++", n=6)])

    def test_a_word_finds_its_cousin_in_another_language(self):
        pack = self._pack_with([("https://a.example/1", "Data sheet", "Spectrometer with a simultaneous detector."),
                                ("https://a.example/2", "Data sheet", "Drying oven with a steel chamber.")])
        hits = pack.search("Quel spectromètre a un détecteur simultané ?", relevant_only=True)
        self.assertEqual([h.source for h in hits], ["https://a.example/1"])
        self.assertIsNone(kb.family("fcu20"))       # a code is never widened
        self.assertIsNone(kb.family("four"))

    def test_long_passages_do_not_fill_a_small_context(self):
        long = [(f"https://a.example/{i}", "Manual", f"pump {i} " + "maintenance of the pump " * 78) for i in range(12)]
        short = [(f"https://b.example/{i}", "Manual", f"The valve number {i} is closed.") for i in range(12)]
        pack = self._pack_with(long + short)
        hits = pack.search("pump maintenance")
        self.assertGreaterEqual(len(hits), 6)
        self.assertLess(sum(len(h.text) for h in hits), kb.FULL + 2000)
        self.assertEqual(len(pack.search("valve number")), kb.SEARCH_N)

    def test_a_file_name_is_searched(self):
        pack = self._pack_with([("/home/me/Devis OCP Safi - Location ICP-OES.docx", "Devis",
                                 "Durée : 36 mois. Loyer mensuel.")])
        self.assertEqual(len(pack.search("Safi", n=3)), 1)
        # a pack made before file names were searched learns them when opened
        pack.db.execute("DELETE FROM postings WHERE term='safi'")
        pack.db.commit()
        pack.meta.pop("file_names_searched")
        pack.save_meta()
        pack.close()
        again = kb.Pack(os.path.join(self.tmp, "own"))
        self.addCleanup(again.close)
        self.assertEqual(len(again.search("Safi", n=3)), 1)
        self.assertTrue(again.meta["file_names_searched"])

    def test_ask_answers_with_its_sources(self):
        url, _ = self.site()
        self.run_kb("add", "labco", url, "--delay", "0", "--embed", "none")
        cs, curl, reqs = F.chat_server()
        self.addCleanup(F.stop, cs)
        code, out = self.run_kb("ask", "labco", "Part number of the lid gasket?", "--server", curl)
        self.assertEqual(code, 0, out)
        self.assertIn("CF2-0047 [1]", out)
        self.assertIn("Sources:\n[1] ", out)
        system = reqs[-1]["messages"][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("| CF2-0047 | Lid gasket, silicone | 18.50 |", system["content"])
        # no model running: says what to do
        code, out = self.run_kb("ask", "labco", "lid gasket", "--server", "http://127.0.0.1:9")
        self.assertEqual(code, 1)
        self.assertIn("dofit run", out)

    def test_serve_adds_passages_and_sources(self):
        url, _ = self.site()
        self.run_kb("add", "labco", url, "--delay", "0", "--embed", "none")
        cs, curl, reqs = F.chat_server()
        self.addCleanup(F.stop, cs)
        pack = kb.Pack(kb.pack_path("labco"))
        self.addCleanup(pack.close)
        srv = kb.make_server(pack, curl, None, port=0, log=lambda s: None)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(F.stop, srv)
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def post(body):
            req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return r.read().decode()
        out = post({"messages": [{"role": "system", "content": "Be brief."},
                                 {"role": "user", "content": "lid gasket of the CF-200"}], "stream": True})
        sent = reqs[-1]["messages"]
        self.assertTrue(sent[0]["content"].startswith("Be brief.\n\n"))
        self.assertIn("CF2-0047", sent[0]["content"])
        self.assertIn("Sources:", out)
        self.assertLess(out.index("Sources:"), out.index('"finish_reason": "stop"'))
        out = json.loads(post({"messages": [{"role": "user", "content": "lid gasket"}]}))
        self.assertIn("Sources:\n[1]", out["choices"][0]["message"]["content"])
        post({"messages": [{"role": "user", "content": "hello there"}]})
        self.assertEqual(reqs[-1]["messages"], [{"role": "user", "content": "hello there"}])
        with urllib.request.urlopen(base + "/") as r:           # the model's own chat page
            self.assertIn(b"chat page", r.read())

    def test_export_and_import(self):
        folder = os.path.join(self.tmp, "docs")
        F.make_manufacturer(folder)
        url, _ = self.site()
        self.run_kb("add", "labco", url, folder, "--delay", "0", "--embed-url", self.eurl)
        dest = os.path.join(self.tmp, "labco.zip")
        code, out = self.run_kb("export", "labco", dest)
        self.assertEqual(code, 0, out)
        self.assertIn("Everything in these", out)
        with zipfile.ZipFile(dest) as z:
            names = z.namelist()
            self.assertEqual(sorted(names), ["index.sqlite", "pack.json"])    # no originals asked
            db = os.path.join(self.tmp, "check.sqlite")
            with open(db, "wb") as f:
                f.write(z.read("index.sqlite"))
        con = sqlite3.connect(db)
        sources = [r[0] for r in con.execute("SELECT source FROM docs")]
        con.close()
        self.assertNotIn(self.tmp, " ".join(sources))     # this computer's folders stay here
        self.assertIn("oven-manual.docx", sources)
        code, out = self.run_kb("import", dest, "shared")
        self.assertEqual(code, 0, out)
        p = kb.Pack(kb.pack_path("shared"))
        self.addCleanup(p.close)
        self.assertEqual(p.name, "shared")
        self.assertGreater(p.stats()["with_vectors"], 0)
        self.assertIn("CF2-0047", p.search("CF2-0047", n=1)[0].text)
        code, out = self.run_kb("import", dest, "shared")
        self.assertEqual(code, 1)
        self.assertIn("--replace", out)
        dest2 = os.path.join(self.tmp, "full.zip")
        self.run_kb("export", "labco", dest2, "--with-files")
        with zipfile.ZipFile(dest2) as z:
            self.assertTrue(any(n.startswith("files/") and n.endswith(".pdf") for n in z.namelist()))

    def test_import_refuses_unsafe_names(self):
        bad = os.path.join(self.tmp, "bad.zip")
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("pack.json", "{}")
            z.writestr("index.sqlite", "")
            z.writestr("../../evil.txt", "x")
        code, out = self.run_kb("import", bad, "x")
        self.assertEqual(code, 1)
        self.assertIn("unsafe", out)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "evil.txt")))

    def test_list_and_delete(self):
        folder = os.path.join(self.tmp, "docs")
        F.make_manufacturer(folder)
        self.run_kb("add", "a", folder, "--embed", "none")
        code, out = self.run_kb("list")
        self.assertIn("a ", out)
        code, out = self.run_kb("delete", "a", "--yes")
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(kb.pack_path("a")))


@unittest.skipIf(os.name == "nt", "the fake llama-server is a Python script")
class TestEmbeddingServer(Tmp):
    def test_starts_llama_server_with_the_embedding_model(self):
        script = os.path.join(self.tmp, "llama-server")
        tests = os.path.dirname(os.path.abspath(F.__file__))
        with open(script, "w") as f:
            f.write(F.FAKE_LLAMA_SERVER.replace("#!/usr/bin/env python3", "#!" + sys.executable) % tests)
        os.chmod(script, 0o755)
        model = os.path.join(self.tmp, "Qwen3-Embedding-0.6B-Q8_0.gguf")
        open(model, "wb").close()
        args_file = os.path.join(self.tmp, "args")
        env = {"DOFIT_LLAMA_SERVER": script, "FAKE_ARGS": args_file, "PATH": self.tmp}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with kb.Embedder(model, gpu="off", log=lambda s: None) as e:
                v = e.embed(["lid gasket", "drive belt"])
            with open(args_file) as f:
                args = f.read()
        finally:
            for k, val in old.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
        self.assertEqual(len(v), 2)
        self.assertAlmostEqual(sum(x * x for x in v[0]), 1.0, places=5)
        self.assertIn("--embedding", args)
        self.assertIn("--pooling last", args)
        self.assertIn("-ngl 0", args)
        self.assertTrue(kb.prefixes(model)[0].startswith("Instruct:"))


if __name__ == "__main__":
    unittest.main()
