"""Knowledge packs: answer from your own documents, on this computer.

  dofit kb add <pack> <site | folder | file>...   download/read documents into a pack
  dofit kb update <pack>                          read every source of the pack again
  dofit kb list                                   your packs
  dofit kb info <pack>                            what is in a pack
  dofit kb search <pack> "question"               the passages that match best
  dofit kb ask <pack> "question"                  answer with the running model, naming sources
  dofit kb serve <pack>                           a chat address that uses the pack (web page + API)
  dofit kb export <pack> [file]                   one file to give to someone
  dofit kb import <file> [pack]                   use a pack someone gave you
  dofit kb remove <pack> <source>                 take a site, folder or file out of a pack
  dofit kb delete <pack>                          delete a pack

A pack is a folder: pack.json (what it holds), index.sqlite (the text, cut into passages,
with a word index and, when an embedding model is available, the passages' meaning vectors)
and files/ (what was downloaded). The model file is never changed: any model can use any pack.

Search is hybrid. Exact words find part numbers, model codes and catalogue references
("LLG-6.263.500", "6263500"); the embedding model (a small GGUF run by llama-server, on the
GPU when there is room, else the CPU) finds passages that say the same thing in other words,
in other languages too. The two lists are merged, and a passage holding an exact code from
the question comes first.

Nothing leaves the computer: the documents, the index, the embedding model and the chat model
all stay on it. `kb serve` listens on 127.0.0.1 only unless told otherwise.
"""
import argparse
import array
import datetime
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from . import kbtext
from .kbtext import terms, is_code

FORMAT = 1
DEFAULT_EMBED = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0"
MIN_COS = 0.45          # a meaning match weaker than this alone does not count as relevant
EMBED_CHARS = 3000      # what of a passage the embedding model reads
SEARCH_N = 10           # passages given to the model; they are short (about 600 characters)
FULL = 12000            # characters: past this, and past 6 passages, the default stops adding
RANK_K = 10             # how fast a place in a ranking loses value (small: the first ones count most)
STOP = set("""a an and are as at be but by can could do does for from has have how i in is it its
me my of on or our should so than that the their them then there these they this to was we were
what when where which who why will with would you your
au aux avec ce ces comment dans de des du elle en est et il ils je la le les leur lui ma mais me
mes mon ne nous on ou où par pas pour qu que quel quelle quels qui sa se ses son sont sur ta te
tes ton tu un une vos votre vous y quoi est-ce combien""".split())


def kb_root():
    d = os.environ.get("DOFIT_KB_DIR")
    if d:
        return os.path.abspath(os.path.expanduser(d))
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "dofit", "knowledge")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                        "dofit", "knowledge")


def pack_path(name):
    """A pack by name (in the knowledge folder) or by path (any folder you choose)."""
    if os.sep in name or "/" in name or name.startswith((".", "~")):
        return os.path.abspath(os.path.expanduser(name))
    return os.path.join(kb_root(), name)


def list_packs():
    root = kb_root()
    if not os.path.isdir(root):
        return []
    return sorted(n for n in os.listdir(root) if os.path.isfile(os.path.join(root, n, "pack.json")))


def _now():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, origin TEXT, source TEXT UNIQUE, path TEXT,
    title TEXT, kind TEXT, sha256 TEXT, added TEXT);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc INTEGER, page INTEGER, heading TEXT,
    text TEXT, len INTEGER, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
CREATE TABLE IF NOT EXISTS postings(term TEXT, chunk INTEGER, tf INTEGER);
CREATE INDEX IF NOT EXISTS postings_term ON postings(term);
CREATE INDEX IF NOT EXISTS postings_chunk ON postings(chunk);
CREATE TABLE IF NOT EXISTS fetched(url TEXT PRIMARY KEY, origin TEXT, etag TEXT, modified TEXT,
    path TEXT, type TEXT, sha256 TEXT);
"""


class Hit:
    def __init__(self, chunk, doc, source, title, page, heading, text, score, kw, cos):
        self.chunk, self.doc, self.source, self.title = chunk, doc, source, title
        self.page, self.heading, self.text = page, heading, text
        self.score, self.kw, self.cos = score, kw, cos

    def label(self):
        name = self.title or os.path.basename(self.source.rstrip("/")) or self.source
        return name + (f", p. {self.page}" if self.page else "")

    def where(self):
        return self.source + (f"#page={self.page}" if self.page and self.source.lower().endswith(".pdf")
                              and self.source.startswith("http") else "")


class Pack:
    def __init__(self, path, create=False):
        self.path = path
        self.meta_path = os.path.join(path, "pack.json")
        if not os.path.isfile(self.meta_path):
            if not create:
                raise FileNotFoundError(f"no knowledge pack at {path} (see `dofit kb list`)")
            os.makedirs(path, exist_ok=True)
            self.meta = {"format": FORMAT, "name": os.path.basename(path.rstrip(os.sep)),
                         "created": _now(), "sources": {}, "embed": None}
            self.save_meta()
        with open(self.meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta.get("format", 1) > FORMAT:
            raise ValueError("this pack was made by a newer Dofit: update Dofit to use it")
        self.db = sqlite3.connect(os.path.join(path, "index.sqlite"), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self._vecs = None
        self._own = None
        if not self.meta.get("file_names_searched"):
            self._search_file_names()

    def _search_file_names(self):
        """Packs made before 0.1.39 did not search a file's name: a quote whose title is only
        "Devis" was not found by the "ICP-OES rental" of its name. Its words are added once."""
        with self.lock:
            docs = self.db.execute("SELECT id, source, title FROM docs").fetchall()
            for doc_id, source, title in docs:
                name = file_name_words(source)
                if not name:
                    continue
                for c, heading, text in self.db.execute(
                        "SELECT id, heading, text FROM chunks WHERE doc=?", (doc_id,)).fetchall():
                    words = terms(" ".join(filter(None, [title, name, heading, text])))
                    tf = {}
                    for w in words:
                        tf[w] = tf.get(w, 0) + 1
                    self.db.execute("DELETE FROM postings WHERE chunk=?", (c,))
                    self.db.executemany("INSERT INTO postings(term, chunk, tf) VALUES(?,?,?)",
                                        [(w, c, n) for w, n in tf.items()])
                    self.db.execute("UPDATE chunks SET len=? WHERE id=?", (len(words), c))
            self.db.commit()
        self.meta["file_names_searched"] = True
        try:
            self.save_meta()
        except OSError:
            pass

    def own_chunks(self):
        """Passages of the user's own files, not of web pages."""
        with self.lock:
            key = self.db.execute("SELECT COUNT(*), MAX(id) FROM chunks").fetchone()
            if self._own is None or self._own[0] != key:
                ids = {r[0] for r in self.db.execute(
                    "SELECT c.id FROM chunks c JOIN docs d ON d.id=c.doc "
                    "WHERE d.source NOT LIKE 'http://%' AND d.source NOT LIKE 'https://%'")}
                self._own = (key, ids)
            return self._own[1]

    @property
    def name(self):
        return self.meta.get("name") or os.path.basename(self.path)

    def save_meta(self):
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.meta_path)

    def close(self):
        self.db.close()

    # ------------------------------------------------------------- paths --
    def rel(self, p):
        """Paths inside the pack are kept relative, so a copied pack still finds its files."""
        if p and os.path.abspath(p).startswith(os.path.abspath(self.path) + os.sep):
            return os.path.relpath(p, self.path)
        return p

    def abs(self, p):
        return p if not p or os.path.isabs(p) else os.path.join(self.path, p)

    # ------------------------------------------------------------- adding --
    def index_doc(self, origin, source, path, doc, sha):
        """Add or replace one document. Returns the number of passages, or None if unchanged."""
        with self.lock:
            row = self.db.execute("SELECT id, sha256 FROM docs WHERE source=?", (source,)).fetchone()
            if row and row[1] == sha:
                self.db.execute("UPDATE docs SET origin=? WHERE id=?", (origin, row[0]))
                return None
            if row:
                self._drop_doc(row[0])
            cur = self.db.execute(
                "INSERT INTO docs(origin, source, path, title, kind, sha256, added) VALUES(?,?,?,?,?,?,?)",
                (origin, source, self.rel(path), doc.title, doc.kind, sha, _now()))
            doc_id = cur.lastrowid
            parts = kbtext.passages(doc)
            name = file_name_words(source)
            for p in parts:
                words = terms(" ".join(filter(None, [doc.title, name, p.heading, p.text])))
                c = self.db.execute("INSERT INTO chunks(doc, page, heading, text, len) VALUES(?,?,?,?,?)",
                                    (doc_id, p.page, p.heading, p.text, len(words)))
                tf = {}
                for w in words:
                    tf[w] = tf.get(w, 0) + 1
                self.db.executemany("INSERT INTO postings(term, chunk, tf) VALUES(?,?,?)",
                                    [(w, c.lastrowid, n) for w, n in tf.items()])
            self._vecs = None
            return len(parts)

    def _drop_doc(self, doc_id):
        ids = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE doc=?", (doc_id,))]
        self.db.executemany("DELETE FROM postings WHERE chunk=?", [(i,) for i in ids])
        self.db.execute("DELETE FROM chunks WHERE doc=?", (doc_id,))
        self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        self._vecs = None

    def remove_origin(self, origin):
        with self.lock:
            ids = [r[0] for r in self.db.execute("SELECT id FROM docs WHERE origin=?", (origin,))]
            for i in ids:
                self._drop_doc(i)
            for (p,) in self.db.execute("SELECT path FROM fetched WHERE origin=?", (origin,)).fetchall():
                full = self.abs(p)
                if full and full.startswith(os.path.join(self.path, "files") + os.sep):
                    try:
                        os.remove(full)
                    except OSError:
                        pass
            self.db.execute("DELETE FROM fetched WHERE origin=?", (origin,))
            self.db.commit()
            self.meta["sources"].pop(origin, None)
            self.save_meta()
            return len(ids)

    def stale_docs(self, origin, keep):
        """Documents of `origin` that its latest read did not see (deleted from the site or folder)."""
        with self.lock:
            gone = [(i, s) for i, s in self.db.execute("SELECT id, source FROM docs WHERE origin=?", (origin,))
                    if s not in keep]
            for i, _ in gone:
                self._drop_doc(i)
            return [s for _, s in gone]

    def commit(self):
        with self.lock:
            self.db.commit()

    # ------------------------------------------------------------- vectors --
    def missing_vectors(self):
        return self.db.execute("SELECT c.id, d.title, c.heading, c.text FROM chunks c JOIN docs d "
                               "ON d.id=c.doc WHERE c.vec IS NULL").fetchall()

    def set_vectors(self, rows):
        with self.lock:
            self.db.executemany("UPDATE chunks SET vec=? WHERE id=?",
                                [(array.array("f", v).tobytes(), i) for i, v in rows])
            self._vecs = None

    def clear_vectors(self):
        with self.lock:
            self.db.execute("UPDATE chunks SET vec=NULL")
            self.db.commit()
            self._vecs = None

    def _vectors(self):
        if self._vecs is None:
            ids, vecs = [], []
            for i, blob in self.db.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL"):
                a = array.array("f")
                a.frombytes(blob)
                ids.append(i)
                vecs.append(a)
            try:
                import numpy as np          # optional: much faster on big packs
                mat = np.array(vecs, dtype="float32") if vecs else None
            except (ImportError, ValueError):
                mat = None
            self._vecs = (ids, vecs, mat)
        return self._vecs

    def has_vectors(self):
        return self.db.execute("SELECT 1 FROM chunks WHERE vec IS NOT NULL LIMIT 1").fetchone() is not None

    # ------------------------------------------------------------- search --
    def stats(self):
        q = self.db.execute
        return {"docs": q("SELECT COUNT(*) FROM docs").fetchone()[0],
                "passages": q("SELECT COUNT(*) FROM chunks").fetchone()[0],
                "with_vectors": q("SELECT COUNT(*) FROM chunks WHERE vec IS NOT NULL").fetchone()[0]}

    def chunk_count(self):
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def keyword_scores(self, query):
        """BM25 over the word index; a code from the question counts double, and a plain word
        also finds its other endings and its cousin in another language (see `family`)."""
        weights = query_terms(query)
        if not weights:
            return {}, set()
        with self.lock:
            n, avg = self.db.execute("SELECT COUNT(*), AVG(len) FROM chunks").fetchone()
            if not n:
                return {}, set()
            k1, b = 1.2, 0.75
            scores, code_hits = {}, set()
            for t, w in weights.items():
                start = family(t)
                if start:
                    rows = self.db.execute(
                        "SELECT p.chunk, SUM(p.tf), c.len FROM postings p JOIN chunks c ON c.id=p.chunk "
                        "WHERE p.term>=? AND p.term<? AND length(p.term)<=? AND p.term NOT GLOB '*[^a-z]*' "
                        "GROUP BY p.chunk", (start, start + "\uffff", len(t) + 4)).fetchall()
                else:
                    rows = self.db.execute("SELECT p.chunk, p.tf, c.len FROM postings p JOIN chunks c "
                                           "ON c.id=p.chunk WHERE p.term=?", (t,)).fetchall()
                if not rows:
                    continue
                idf = math.log(1 + (n - len(rows) + 0.5) / (len(rows) + 0.5))
                for chunk, tf, length in rows:
                    s = idf * w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / (avg or 1)))
                    scores[chunk] = scores.get(chunk, 0.0) + s
                    if w >= 1 and is_code(t):
                        code_hits.add(chunk)
        return scores, code_hits

    def vector_scores(self, qvec, top=50, only=None):
        """The `top` passages closest in meaning, each with its own best `top` of `only` (a set
        of passage ids) when given: ({id: cos}, {id: cos})."""
        ids, vecs, mat = self._vectors()
        if not ids:
            return {}, {}
        if mat is not None and len(qvec) == mat.shape[1]:
            import numpy as np
            sims = mat @ np.asarray(qvec, dtype="float32")
            order = sims.argsort()[::-1]
            best = {ids[i]: float(sims[i]) for i in order[:top]}
            mine = {}
            if only:
                for i in order:
                    if ids[i] in only:
                        mine[ids[i]] = float(sims[i])
                        if len(mine) >= top:
                            break
            return best, mine
        import operator
        sims = [(sum(map(operator.mul, v, qvec)), i) for i, v in zip(ids, vecs) if len(v) == len(qvec)]
        sims.sort(reverse=True)
        mine = [(s, i) for s, i in sims if i in only][:top] if only else []
        return {i: s for s, i in sims[:top]}, {i: s for s, i in mine}

    def search(self, query, n=SEARCH_N, embedder=None, relevant_only=False):
        price = asks_price(query)
        # "price" finds "prix" and "P.U HT" in a French quote, and the reverse
        kw, code_hits = self.keyword_scores(query)
        own = self.own_chunks()
        cos, own_cos = {}, {}
        if embedder is not None and self.has_vectors():
            prefix = (self.meta.get("embed") or {}).get("query_prefix", "")
            cos, own_cos = self.vector_scores(embedder.embed([prefix + query])[0], only=own)
        # Thousands of web pages outranked the user's own quotes and files (2026-12-29): their
        # own passages are ranked among themselves too, so the best of them always count.
        own_kw = {c: s for c, s in kw.items() if c in own} if own and len(own) < self.chunk_count() else {}
        # One site often serves a page under several addresses (?direction=rtl, /shop/...):
        # hundreds of copies of one passage filled all 50 places of a ranking, and the
        # brochure that answered was never seen (2026-12-29). Each text counts once.
        rows, seen_text = {}, {}

        def row(c):
            if c not in rows:
                rows[c] = self.db.execute(
                    "SELECT c.doc, d.source, d.title, c.page, c.heading, c.text FROM chunks c "
                    "JOIN docs d ON d.id=c.doc WHERE c.id=?", (c,)).fetchone()
            return rows[c]

        def distinct(ranking, k=50):
            out, texts = [], set()
            for c in sorted(ranking, key=ranking.get, reverse=True):
                r = row(c)
                if not r:
                    continue
                t = " ".join(r[5].split()).lower()
                if t in texts:
                    continue
                texts.add(t)
                seen_text.setdefault(t, c)       # copies all stand for the first one seen
                out.append(seen_text[t])
                if len(out) >= k:
                    break
            return out

        fused, priced = {}, set()
        with self.lock:
            if not own_kw:
                own_cos = {}
            for ranking, own_ranking in ((kw, own_kw), (cos, own_cos)):
                score = {}
                for rank, c in enumerate(distinct(ranking)):
                    score[c] = 1.0 / (RANK_K + rank)
                # an own passage counts at its place among the user's files, just below the
                # same place among all: it gets in, it does not push out a better web page
                for rank, c in enumerate(distinct(own_ranking)):
                    score[c] = max(score.get(c, 0.0), 1.0 / (RANK_K + 2 + rank))
                for c, v in score.items():
                    fused[c] = fused.get(c, 0.0) + v
            for c in distinct({c: 1 for c in code_hits}, k=len(code_hits)):
                fused[c] = fused.get(c, 0.0) + 1.0 / 12   # the part number asked about first
            if price:
                # a question about prices is answered by a passage that shows an amount
                pool = set(fused) | set(cos) | set(own_cos)
                for ranking in (kw, own_kw):
                    pool.update(sorted(ranking, key=ranking.get, reverse=True)[:300])
                priced = {c for c in pool if row(c) and MONEY.search(row(c)[5])}
                for ranking in (kw, cos, own_cos):
                    some = {c: ranking[c] for c in priced if c in ranking}
                    for rank, c in enumerate(distinct(some, k=20)):
                        fused[c] = fused.get(c, 0.0) + 1.0 / (7 + rank)
        def meaning(c):
            return max(cos.get(c, 0.0), own_cos.get(c, 0.0)) or None

        def relevant(c):
            return c in kw or (meaning(c) or 0) >= MIN_COS

        if relevant_only:
            fused = {c: s for c, s in fused.items() if relevant(c)}
        order = sorted(fused, key=fused.get, reverse=True)
        if price:
            # brochures that name the product ten times outranked the one quote with its price:
            # passages with an amount come first, two places are kept for the best others
            first = [c for c in order if c in priced and relevant(c)][:max(1, n - 2)]
            order = first + [c for c in order if c not in first]
        hits = []
        size = 0
        for c in order[:n]:
            size += len(rows[c][5])
            if n == SEARCH_N and len(hits) >= 6 and size > FULL:
                break           # long passages: ten of them would not fit a small context
            hits.append(Hit(c, *rows[c], score=fused[c], kw=kw.get(c, 0.0), cos=meaning(c)))
        return hits


_PRICE_ASK = re.compile(r"\b(?:price[sd]?|pricing|costs?|quot(?:e|es|ation|ations)|prix|tarifs?|"
                        r"couts?|devis|montants?|combien|how much|precios?|preis(?:e)?|loyers?|"
                        r"rent(?:al)?|budget)\b")
MONEY = re.compile(r"\d[\d\u00a0\u202f .,']*\d[ \u00a0]?(?:MAD|DH|DHS|EUR|USD|GBP|CHF|€|\$|£)(?!\w)"
                   r"|(?:MAD|EUR|USD|€|\$|£)[ \u00a0]?\d[\d.,]*\d"
                   r"|\bP\.\s?U\.?\b|\bprix unitaire\b|\bunit price\b|\btotal\s+(?:HT|TTC)\b",
                   re.IGNORECASE)
FOLLOW_UP = set("""it its this that these those them they other others same also above
ce cet cette ces celui celle ceux autre autres meme aussi ca""".split())


def asks_price(question):
    return bool(_PRICE_ASK.search(kbtext.fold(question)))


def search_question(questions):
    """What to search for the last of a chat's questions: one that is short or points back
    ("and its price?", "are the prices in another document?") is searched with the one before."""
    questions = [q for q in questions if q and q.strip()]
    if not questions:
        return ""
    q = questions[-1]
    words = [kbtext.fold(w) for w in re.findall(r"\w+", q)]
    if len(questions) > 1 and (len(words) < 4 or FOLLOW_UP & set(words)):
        q = questions[-2] + "\n" + q
    return q


def file_name_words(source):
    """The words of a file's name ("Devis OCP Safi - Location ICP-OES 3 ans"); none for a web page."""
    if not source or re.match(r"https?://", source):
        return ""
    return os.path.splitext(os.path.basename(source))[0].replace("_", " ")


def family(word):
    """How the words close to a plain word start, or None for a short word or a code:
    "spectrometre" also finds "spectrometer" and "spectrometres". A French question shared
    hardly a word with the English data sheet that answered it (2026-12-29)."""
    if len(word) < 5 or not re.fullmatch(r"[a-z]+", word):
        return None
    return word[:-4] if len(word) >= 9 else word[:max(5, len(word) - 3)]


def query_terms(text):
    """{term: weight} for a question: common words left out, the parts of a code count less
    than the code itself."""
    out = {}
    for m in kbtext._WORD.finditer(text):
        w = kbtext.fold(m.group()).strip("_")
        parts = [p for p in re.split(r"[-./_]", w) if p]
        if len(parts) > 1:
            for t, wt in [(w, 2.0), ("".join(parts), 2.0)] + [(p, 0.3) for p in parts]:
                if t not in STOP:
                    out[t] = max(out.get(t, 0), wt)
        elif w and w not in STOP and (len(w) > 1 or w.isdigit()):
            out[w] = max(out.get(w, 0), 2.0 if is_code(w) else 1.0)
    return out


# --------------------------------------------------------------- embeddings --
def prefixes(model):
    """(query prefix, passage prefix) the embedding model was trained with."""
    m = (model or "").lower()
    if "qwen3-embedding" in m or "qwen3_embedding" in m:
        return ("Instruct: Given a question, retrieve passages from technical and product "
                "documents that answer it\nQuery: "), ""
    if "e5" in m and "mistral" not in m:
        return "query: ", "passage: "
    if "nomic-embed" in m:
        return "search_query: ", "search_document: "
    if "embeddinggemma" in m:
        return "task: search result | query: ", "title: none | text: "
    return "", ""


class Embedder:
    """Meaning vectors from a small embedding model run by llama-server (started here and
    stopped on close), or from a server already running (`url`)."""

    def __init__(self, model=None, url=None, gpu="auto", log=None):
        self.model, self.url, self.gpu = model, url, gpu
        self.log = log or (lambda s: print(s, file=sys.stderr, flush=True))
        self.proc = None

    def model_path(self):
        m = self.model
        if m.startswith("hf:"):
            from . import hf
            variant = hf.find_variant(m[3:])
            have = all(hf._existing_copy(variant.repo, f, size) for f, size in variant.files)
            if not have:
                self.log(f"Downloading the embedding model {variant.name} "
                         f"({variant.size / 1e9:.2f} GB, once) ...")
            return hf.download(variant, out=sys.stderr)
        p = os.path.expanduser(m)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"embedding model not found: {m}")
        return p

    def start(self):
        if self.url or self.proc:
            return self
        from . import engines, hardware
        from .run import launch, LOG_DIR
        found = [e for e in engines.find_engines() if e[0] == "llama.cpp"] or engines.find_engines()
        if not found:
            raise FileNotFoundError("llama-server not found (see `dofit run --help`)")
        path = self.model_path()
        ngl = "0"
        if self.gpu == "on":
            ngl = "99"
        elif self.gpu == "auto":
            try:
                hw = hardware.detect()
                if any(g.vram_free > 2.5e9 for g in hw.gpus):
                    ngl = "99"
            except Exception:        # hardware detection must never stop a search
                pass
        port = free_port()
        cmd = [found[0][1], "-m", path, "--embedding", "--host", "127.0.0.1", "--port", str(port),
               "-c", "4096", "-b", "4096", "-ub", "4096", "-np", "1", "-ngl", ngl]
        if "qwen3" in os.path.basename(path).lower():
            cmd += ["--pooling", "last"]
        env = None
        if ngl == "0":
            # -ngl 0 still makes a GPU build set up the GPU, which fails when the chat model has
            # filled it (CUDA out of memory, 2026-12-28): keep the GPU out of it altogether
            if "--device" in engines.server_help(found[0][1]):
                cmd += ["--device", "none"]
            else:
                env = {"CUDA_VISIBLE_DEVICES": ""}
        os.makedirs(LOG_DIR, exist_ok=True)
        where = "GPU" if ngl != "0" else "CPU"
        self.log(f"Starting the embedding model on the {where} ...")
        proc, err = launch(cmd, os.path.join(LOG_DIR, "embedding-server.log"), port, "127.0.0.1",
                           timeout=300, env=env)
        if err:
            proc.kill()
            # the log ends in a crash trace: its first error line says more than its tail
            first = next((ln.strip() for ln in err.splitlines()
                          if re.search(r"\berror\b|out of memory|failed", ln, re.I)), "")
            raise OSError(f"the embedding model did not start: {first or err.strip()[-500:]}")
        self.proc, self.url = proc, f"http://127.0.0.1:{port}"
        return self

    def embed(self, texts):
        """Normalized vectors, one per text."""
        self.start()
        body = json.dumps({"input": list(texts), "model": "embedding"}).encode()
        req = urllib.request.Request(self.url.rstrip("/") + "/v1/embeddings", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)["data"]
        data.sort(key=lambda d: d.get("index", 0))
        out = []
        for d in data:
            v = d["embedding"]
            if v and isinstance(v[0], list):      # a server without pooling: one per token
                v = v[-1]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def embed_missing(pack, embedder, log=print, batch=16):
    """Vectors for every passage that has none. Returns how many were made."""
    rows = pack.missing_vectors()
    if not rows:
        return 0
    _, doc_prefix = prefixes((pack.meta.get("embed") or {}).get("model"))
    done, t0 = 0, time.time()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        texts = [doc_prefix + "\n".join(filter(None, [t, h, x]))[:EMBED_CHARS] for _, t, h, x in part]
        try:
            vecs = embedder.embed(texts)
        except (OSError, ValueError, KeyError) as e:
            # one passage the server refuses must not lose the others: try them one by one
            vecs = []
            for t in texts:
                try:
                    vecs.append(embedder.embed([t[:EMBED_CHARS // 2]])[0])
                except (OSError, ValueError, KeyError):
                    vecs.append(None)
            if not any(vecs):
                raise OSError(f"the embedding model failed: {e}")
        pack.set_vectors([(r[0], v) for r, v in zip(part, vecs) if v])
        dims = next((len(v) for v in vecs if v), None)
        if dims:
            pack.meta.setdefault("embed", {})["dims"] = dims
        done += len(part)
        if done % (batch * 8) == 0 or done == len(rows):
            pack.commit()
            log(f"  meaning vectors: {done}/{len(rows)} passages ({time.time() - t0:.0f} s)")
    pack.save_meta()
    pack.commit()
    return done


def open_embedder(pack, url=None, gpu="auto", log=None):
    """The pack's embedding model, or None (keyword search only) with the reason logged."""
    e = pack.meta.get("embed") or {}
    if not e.get("model") and not url:
        return None
    if not pack.has_vectors():
        return None
    return Embedder(e.get("model"), url=url, gpu=gpu, log=log)


# ----------------------------------------------------------------- reading --
class Report:
    def __init__(self):
        self.new = self.updated = self.same = self.passages = 0
        self.failed = []        # (source, why)

    def line(self):
        parts = [f"{self.new} new", f"{self.updated} changed", f"{self.same} unchanged"]
        return (", ".join(parts) + f" documents, {self.passages} new passages"
                + (f", {len(self.failed)} could not be read" if self.failed else ""))


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _index_one(pack, origin, source, path, doc, rep, log):
    try:
        sha = _sha(path)
        existed = pack.db.execute("SELECT 1 FROM docs WHERE source=?", (source,)).fetchone()
        n = pack.index_doc(origin, source, path, doc, sha)
    except (OSError, sqlite3.Error, ValueError) as e:
        rep.failed.append((source, str(e)))
        return
    if n is None:
        rep.same += 1
    else:
        rep.passages += n
        if existed:
            rep.updated += 1
        else:
            rep.new += 1
        log(f"  {source}  ({n} passages)")


def add_folder(pack, origin, log=print):
    rep = Report()
    root = os.path.abspath(os.path.expanduser(origin))
    files = [root] if os.path.isfile(root) else sorted(
        os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
        if kbtext.supported(f) and not f.startswith((".", "~$")))
    seen = set()
    for path in files:
        seen.add(path)
        try:
            doc = kbtext.read_file(path)
        except (kbtext.NoTextError, OSError, ValueError) as e:
            rep.failed.append((path, str(e)))
            continue
        _index_one(pack, origin, path, path, doc, rep, log)
    pack.commit()
    gone = pack.stale_docs(origin, seen)
    return rep, gone


def add_site(pack, origin, max_pages=1000, delay=0.5, docs_anywhere=True, log=print, opener=None):
    from .kbcrawl import Crawler, PAGE_TYPES
    known = {}
    for url, o, etag, mod, path, ctype, sha in pack.db.execute("SELECT * FROM fetched"):
        known[url] = {"etag": etag, "modified": mod, "path": pack.abs(path), "type": ctype, "sha256": sha}
    files = os.path.join(pack.path, "files")
    c = Crawler(origin, files, max_pages=max_pages, delay=delay, docs_anywhere=docs_anywhere,
                known=known, log=log, opener=opener)
    log(f"Reading {c.start} (robots.txt obeyed, {c.delay:g} s between requests, "
        f"at most {max_pages} files) ...")
    got = []

    def on_file(f):
        got.append(f)
        if len(got) % 25 == 0:
            log(f"  {len(got)} files so far ...")

    c.run(on_file)
    with pack.lock:
        pack.db.executemany(
            "INSERT OR REPLACE INTO fetched(url, origin, etag, modified, path, type, sha256) "
            "VALUES(?,?,?,?,?,?,?)",
            [(u, origin, s.get("etag"), s.get("modified"), pack.rel(s.get("path")), s.get("type"),
              s.get("sha256")) for u, s in c.state.items() if s.get("path")])
    rep = Report()
    pages, docs = [], []
    for f in got:
        try:
            doc = kbtext.read_file(f.path, f.content_type)
        except (kbtext.NoTextError, OSError, ValueError) as e:
            rep.failed.append((f.url, str(e)))
            continue
        (pages if f.content_type in PAGE_TYPES else docs).append((f, doc))
    kbtext.drop_repeated([d for _, d in pages])
    seen = set()
    for f, doc in pages + docs:
        if f.url in seen:
            continue
        seen.add(f.url)
        if doc.kind == "page" and len(doc.text.strip()) < 40:
            continue                     # menus only: nothing to search
        _index_one(pack, origin, f.url, f.path, doc, rep, log)
    pack.commit()
    stopped = any(why.startswith("stopped after") for _, why in c.skipped)
    gone = pack.stale_docs(origin, seen) if got and not stopped else []
    for url, why in c.skipped:
        rep.failed.append((url, why))
    return rep, gone


def add_source(pack, source, args, log=print, opener=None):
    from .kbcrawl import looks_like_site, start_url
    if looks_like_site(source):
        origin = start_url(source)
        kind = "site"
        rep, gone = add_site(pack, origin, max_pages=args.max_pages, delay=args.delay,
                             docs_anywhere=not args.same_site, log=log, opener=opener)
    else:
        origin = os.path.abspath(os.path.expanduser(source))
        if not os.path.exists(origin):
            raise FileNotFoundError(f"no such folder or file: {source}")
        kind = "folder" if os.path.isdir(origin) else "file"
        rep, gone = add_folder(pack, origin, log=log)
    src = pack.meta["sources"].setdefault(origin, {"kind": kind, "added": _now()})
    src["updated"] = _now()
    if kind == "site":
        src["max_pages"], src["same_site"] = args.max_pages, args.same_site
    pack.save_meta()
    return origin, rep, gone


# --------------------------------------------------------------- answering --
SYSTEM = ("You answer questions using passages from the user's own documents (supplier "
          "catalogues, manuals, spare parts lists, data sheets), given below with numbers. "
          "Use them as your main source and cite each passage you use like [1] or [2]. "
          "Copy part numbers, model codes, figures and units exactly as written. "
          "If the passages do not answer the question, say that the documents don't cover it; "
          "add what you know in general only if useful, and say clearly that it is not from "
          "the documents. Answer in the language of the question. Passages marked "
          "\"own file\" are the user's own records (their quotes, invoices, orders, offers): "
          "their prices and terms are the user's own, so give them, with the document and date, "
          "rather than sending the user to a supplier or distributor.")


def context_text(hits):
    blocks = []
    for i, h in enumerate(hits, 1):
        own = "" if re.match(r"https?://", h.source or "") else "own file: "
        head = f"[{i}] {h.label()} ({own}{h.where()})" + (f" - {h.heading}" if h.heading else "")
        blocks.append(f"{head}\n{h.text}")
    return SYSTEM + "\n\nPassages:\n\n" + "\n\n".join(blocks)


def cited(answer, hits):
    nums = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}
    return [(i, h) for i, h in enumerate(hits, 1) if i in nums]


def sources_text(answer, hits):
    used = cited(answer, hits)
    if not used:
        return ""
    return "\n\nSources:\n" + "\n".join(f"[{i}] {h.label()} - {h.where()}" for i, h in used)


def ask(pack, question, base, key="", n=SEARCH_N, embedder=None, out=None):
    from . import cloud
    out = out or sys.stdout
    hits = pack.search(question, n=n, embedder=embedder)
    if not hits:
        out.write("Nothing in this pack matches the question.\n")
        return 1
    messages = [{"role": "user", "content": question}]
    answer, thinking = [], False
    try:
        for what, piece in cloud.stream_chat("openai", base, key, "local", messages,
                                             system=context_text(hits)):
            if what == "think":
                if not thinking:
                    out.write("(thinking ...)\n")
                    out.flush()
                    thinking = True
                continue
            answer.append(piece)
            out.write(piece)
            out.flush()
    except (cloud.CloudError, OSError) as e:
        if isinstance(e, cloud.CloudError) and not str(e).startswith("cannot reach"):
            out.write(f"\nthe model at {base} answered with an error: {e}\n")
        else:
            out.write(f"\nno model answered at {base} ({getattr(e, 'reason', e)}). Start one first, "
                      f"e.g. `dofit run <model>`, or give its address with --server.\n")
        return 1
    text = "".join(answer)
    src = sources_text(text, hits)
    if not src:
        src = "\n\nPassages given to the model:\n" + "\n".join(
            f"[{i}] {h.label()} - {h.where()}" for i, h in enumerate(hits, 1))
    out.write(src + "\n")
    return 0


class Session:
    """A pack kept open for a chat window: the embedding model starts with the first question
    and runs until close(). If it cannot start, keyword search is used and `problem` says why."""

    def __init__(self, name, log=None):
        self.name = name
        self.pack = Pack(pack_path(name))
        self.emb = open_embedder(self.pack, log=log or (lambda s: None))
        self.problem = None

    def passages(self, question, n=SEARCH_N):
        if self.emb is not None:
            try:
                return self.pack.search(question, n=n, embedder=self.emb, relevant_only=True)
            except (OSError, ValueError) as e:
                self.problem = f"meaning search unavailable ({e}); using keyword search"
                self.emb.close()
                self.emb = None
        return self.pack.search(question, n=n, relevant_only=True)

    def close(self):
        if self.emb is not None:
            self.emb.close()
        self.pack.close()


# ------------------------------------------------------------------ serving --
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "host", "accept-encoding"}
CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def augment(body, pack, embedder, n=SEARCH_N):
    """The chat request with the passages that match its last question; (body, hits)."""
    msgs = body.get("messages") or []
    users = [message_text(m.get("content")) for m in msgs if m.get("role") == "user"]
    if not users or not users[-1].strip():
        return body, []
    q = search_question(users)
    hits = pack.search(q, n=n, embedder=embedder, relevant_only=True)
    if not hits:
        return body, []
    ctx = context_text(hits)
    msgs = [dict(m) for m in msgs]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = message_text(msgs[0].get("content")) + "\n\n" + ctx
    else:
        msgs.insert(0, {"role": "system", "content": ctx})
    return dict(body, messages=msgs), hits


def make_server(pack, upstream, embedder, host="127.0.0.1", port=8081, n=SEARCH_N, log=print):
    """An HTTP server that passes everything to the model's server at `upstream`, and adds the
    pack's matching passages to each chat request: the model's own chat page, opened through
    this address, answers from the pack. A list of the sources it cited is added to each answer."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    upstream = upstream.rstrip("/")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *a):
            pass

        def _forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            hits = []
            path = urllib.parse.urlsplit(self.path).path
            if self.command == "POST" and path in CHAT_PATHS and body:
                try:
                    data = json.loads(body)
                    with lock:          # one search at a time: the embedder is one process
                        data, hits = augment(data, pack, embedder, n)
                    body = json.dumps(data).encode()
                    q = message_text((data.get("messages") or [{}])[-1].get("content"))
                    log(f"  {len(hits)} passages for: {q[:70]}")
                except (ValueError, AttributeError, OSError) as e:
                    log(f"  passages not added: {e}")
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            req = urllib.request.Request(upstream + self.path, data=body, headers=headers,
                                         method=self.command)
            try:
                r = urllib.request.urlopen(req, timeout=3600)
            except urllib.error.HTTPError as e:
                r = e
            except OSError as e:
                msg = json.dumps({"error": {"message": f"no model answers at {upstream}: "
                                            f"{getattr(e, 'reason', e)}"}}).encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            with r:
                self.send_response(r.status if hasattr(r, "status") else r.code)
                ctype = r.headers.get("Content-Type", "")
                for k, v in r.headers.items():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                if not hits:
                    data = r.read() if "text/event-stream" not in ctype else None
                    if data is not None:
                        self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    if data is not None:
                        self.wfile.write(data)
                    else:
                        self._pipe(r)
                    return
                if "text/event-stream" in ctype:
                    self.end_headers()
                    self._stream_with_sources(r, hits)
                else:
                    data = r.read()
                    try:
                        j = json.loads(data)
                        msg = j["choices"][0]["message"]
                        msg["content"] = (msg.get("content") or "") + sources_text(msg.get("content") or "", hits)
                        data = json.dumps(j).encode()
                    except (ValueError, KeyError, IndexError, TypeError):
                        pass
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        def _pipe(self, r):
            while True:
                line = r.readline()
                if not line:
                    break
                self.wfile.write(line)
                self.wfile.flush()

        def _stream_with_sources(self, r, hits):
            answer, sent = [], False

            def sources_event():
                src = sources_text("".join(answer), hits)
                if not src:
                    return b""
                ev = {"object": "chat.completion.chunk",
                      "choices": [{"index": 0, "delta": {"content": src}, "finish_reason": None}]}
                return ("data: " + json.dumps(ev) + "\n\n").encode()

            while True:
                line = r.readline()
                if not line:
                    break
                s = line.decode("utf-8", "replace").strip()
                if s.startswith("data:") and not sent:
                    data = s[5:].strip()
                    if data == "[DONE]":
                        self.wfile.write(sources_event())
                        sent = True
                    else:
                        try:
                            ev = json.loads(data)
                            ch = (ev.get("choices") or [{}])[0]
                            answer.append((ch.get("delta") or {}).get("content") or "")
                            if ch.get("finish_reason"):
                                self.wfile.write(sources_event())
                                sent = True
                        except ValueError:
                            pass
                self.wfile.write(line)
                self.wfile.flush()

        do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = _forward

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


# ------------------------------------------------------------ export, import --
def export_pack(pack, dest, with_files=False):
    """One zip file: pack.json, the index and (with_files) the downloaded originals."""
    pack.commit()
    tmp = dest + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        meta = dict(pack.meta)
        meta["exported"] = _now()
        z.writestr("pack.json", json.dumps(meta, indent=1, ensure_ascii=False))
        # a consistent copy of the database, even while it is in use
        copy = os.path.join(pack.path, ".export.sqlite")
        if os.path.exists(copy):
            os.remove(copy)
        dst = sqlite3.connect(copy)
        with dst:
            pack.db.backup(dst)
        if not with_files:
            dst.execute("UPDATE docs SET path=NULL WHERE path NOT LIKE '/%' AND path NOT LIKE '_:%'")
            dst.execute("UPDATE fetched SET path=NULL")
        # local paths of this computer are not shared: only file names are kept
        for i, src in dst.execute("SELECT id, source FROM docs WHERE source NOT LIKE 'http%'").fetchall():
            dst.execute("UPDATE docs SET source=?, path=NULL WHERE id=?", (os.path.basename(src), i))
        dst.commit()
        dst.execute("VACUUM")
        dst.close()
        z.write(copy, "index.sqlite")
        os.remove(copy)
        if with_files:
            files = os.path.join(pack.path, "files")
            for d, _, fs in os.walk(files):
                for f in fs:
                    full = os.path.join(d, f)
                    z.write(full, os.path.relpath(full, pack.path).replace(os.sep, "/"))
    os.replace(tmp, dest)
    return dest


def import_pack(src, dest_dir, replace=False):
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        if "pack.json" not in names or "index.sqlite" not in names:
            raise ValueError(f"{src} is not a Dofit knowledge pack")
        for n in names:          # nothing may be written outside the pack's folder
            if n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/") or ":" in n:
                raise ValueError(f"unsafe file name in {src}: {n}")
        meta = json.loads(z.read("pack.json"))
        if meta.get("format", 1) > FORMAT:
            raise ValueError("this pack was made by a newer Dofit: update Dofit to use it")
        if os.path.exists(dest_dir):
            if not replace:
                raise FileExistsError(f"{dest_dir} already exists (add --replace, or give another name)")
            shutil.rmtree(dest_dir)
        tmp = dest_dir + ".importing"
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        for n in names:
            if n.endswith("/"):
                continue
            target = os.path.join(tmp, *n.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(n) as fsrc, open(target, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
    meta["name"] = os.path.basename(dest_dir)
    meta.pop("exported", None)
    with open(os.path.join(tmp, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    os.replace(tmp, dest_dir)
    return Pack(dest_dir)


# --------------------------------------------------------------------- CLI --
def _size(path):
    total = 0
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total


def _print_failed(rep, limit=8):
    if not rep.failed:
        return
    print(f"Not added ({len(rep.failed)}):")
    for src, why in rep.failed[:limit]:
        print(f"  {src}: {why}")
    if len(rep.failed) > limit:
        print(f"  ... and {len(rep.failed) - limit} more")
    if any(kbtext.PDF_HINT in why for _, why in rep.failed):
        print(f"To read PDFs: {kbtext.PDF_HINT}.")


def _embed_step(pack, a):
    """Vectors for new passages with the pack's embedding model; keyword search works without."""
    if a.embed == "none":
        if pack.meta.get("embed"):
            print("Meaning search off for this pack (keyword search only).")
        pack.meta["embed"] = None
        pack.clear_vectors()
        pack.save_meta()
        return
    current = (pack.meta.get("embed") or {}).get("model")
    wanted = a.embed or current or DEFAULT_EMBED
    if current and wanted != current:
        print(f"New embedding model: {wanted} (was {current}); every passage is read again.")
        pack.clear_vectors()
    q, d = prefixes(wanted)
    pack.meta["embed"] = dict(pack.meta.get("embed") or {}, model=wanted, query_prefix=q, doc_prefix=d)
    pack.save_meta()
    if not pack.missing_vectors():
        return
    try:
        with Embedder(wanted, url=a.embed_url, gpu=a.gpu) as emb:
            n = embed_missing(pack, emb)
        print(f"Meaning search ready ({n} passages).")
    except (OSError, ValueError) as e:
        print(f"Meaning search not ready: {e}\n  Keyword search works now; run `dofit kb update "
              f"{pack.name}` to add it once that is solved (llama-server installed, or GPU "
              f"memory free).")
    except SystemExit as e:              # hf errors end with sys.exit(message)
        print(f"Meaning search not ready: {e}")


def cmd_add(a, sources=None):
    pack = Pack(pack_path(a.pack), create=True)
    sources = sources if sources is not None else a.sources
    for s in sources:
        try:
            origin, rep, gone = add_source(pack, s, a)
        except (OSError, ValueError) as e:
            print(f"{s}: {e}")
            continue
        print(f"{origin}: {rep.line()}" + (f", {len(gone)} removed (no longer there)" if gone else ""))
        _print_failed(rep)
    _embed_step(pack, a)
    st = pack.stats()
    print(f"Pack '{pack.name}': {st['docs']} documents, {st['passages']} passages, at {pack.path}")
    print(f"Try: dofit kb search {a.pack} \"your question\"   or start a model and "
          f"`dofit kb ask {a.pack} \"...\"`")
    pack.close()
    return 0


def cmd_update(a):
    pack = Pack(pack_path(a.pack))
    sources = list(pack.meta.get("sources", {}))
    for o, s in pack.meta["sources"].items():
        if s.get("kind") == "site":
            a.max_pages = a.max_pages or s.get("max_pages", 1000)
            a.same_site = a.same_site or s.get("same_site", False)
    pack.close()
    if not sources:
        print("this pack has no sources yet: use `dofit kb add`")
        return 1
    a.max_pages = a.max_pages or 1000
    return cmd_add(a, sources)


def cmd_list(a):
    names = list_packs()
    print(f"Knowledge packs in {kb_root()}:" if names else
          f"No knowledge packs yet in {kb_root()}. Make one: dofit kb add <name> <site or folder>")
    for n in names:
        try:
            p = Pack(pack_path(n))
            st = p.stats()
            vec = "keyword + meaning search" if st["with_vectors"] else "keyword search"
            print(f"  {n:<20} {st['docs']:>5} documents {st['passages']:>6} passages  "
                  f"{_size(p.path) / 1e6:7.1f} MB  {vec}")
            p.close()
        except (OSError, ValueError, sqlite3.Error) as e:
            print(f"  {n}: {e}")
    return 0


def cmd_info(a):
    p = Pack(pack_path(a.pack))
    st = p.stats()
    e = p.meta.get("embed") or {}
    print(f"Pack '{p.name}' at {p.path}  ({_size(p.path) / 1e6:.1f} MB)")
    print(f"  {st['docs']} documents, {st['passages']} passages, {st['with_vectors']} with meaning vectors")
    print(f"  embedding model: {e.get('model') or 'none (keyword search only)'}")
    for o, s in p.meta.get("sources", {}).items():
        n = p.db.execute("SELECT COUNT(*) FROM docs WHERE origin=?", (o,)).fetchone()[0]
        print(f"  source: {o}  ({s.get('kind')}, {n} documents, updated {s.get('updated', '?')})")
    kinds = p.db.execute("SELECT kind, COUNT(*) FROM docs GROUP BY kind ORDER BY 2 DESC").fetchall()
    print("  kinds: " + ", ".join(f"{n} {k}" for k, n in kinds))
    if a.docs:
        for src, title, kind in p.db.execute("SELECT source, title, kind FROM docs ORDER BY source"):
            print(f"    [{kind}] {title[:60]}  {src}")
    p.close()
    return 0


def _searcher(a):
    pack = Pack(pack_path(a.pack))
    emb = None
    if not a.keywords_only:
        emb = open_embedder(pack, url=a.embed_url, gpu=a.gpu)
    return pack, emb


def cmd_search(a):
    pack, emb = _searcher(a)
    try:
        hits = pack.search(a.question, n=a.n, embedder=emb)
    except OSError as e:
        print(f"meaning search unavailable ({e}); keyword search only")
        hits = pack.search(a.question, n=a.n)
    finally:
        if emb:
            emb.close()
    if not hits:
        print("Nothing matches.")
        return 1
    for i, h in enumerate(hits, 1):
        how = [f"words {h.kw:.1f}" if h.kw else "", f"meaning {h.cos:.2f}" if h.cos is not None else ""]
        print(f"\n[{i}] {h.label()}  ({', '.join(x for x in how if x)})\n    {h.where()}")
        if h.heading:
            print(f"    {h.heading}")
        text = h.text if a.full else h.text[:600] + (" ..." if len(h.text) > 600 else "")
        print("    " + text.replace("\n", "\n    "))
    pack.close()
    return 0


def cmd_ask(a):
    pack, emb = _searcher(a)
    try:
        return ask(pack, a.question, a.server.rstrip("/") + "/v1", key=a.api_key or "",
                   n=a.n, embedder=emb)
    except OSError as e:
        print(f"meaning search unavailable ({e}); keyword search only")
        return ask(pack, a.question, a.server.rstrip("/") + "/v1", key=a.api_key or "", n=a.n)
    finally:
        if emb:
            emb.close()
        pack.close()


def cmd_serve(a):
    pack, emb = _searcher(a)
    if emb:
        try:
            emb.start()
        except (OSError, ValueError) as e:
            print(f"meaning search unavailable ({e}); keyword search only")
            emb = None
    srv = make_server(pack, a.server, emb, host=a.host, port=a.port, n=a.n)
    st = pack.stats()
    print(f"Knowledge pack '{pack.name}' ({st['docs']} documents) added to the model at {a.server}.")
    print(f"Chat with it: http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}"
          f"   (OpenAI-compatible API at /v1). Ctrl+C stops.")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print("Other devices on your network can reach this address and read the pack's documents.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()
        if emb:
            emb.close()
        pack.close()
    return 0


def cmd_export(a):
    pack = Pack(pack_path(a.pack))
    dest = a.file or f"{pack.name}.dofit-pack.zip"
    st = pack.stats()
    print(f"Everything in these {st['docs']} documents goes into the file. Sources:")
    for o in pack.meta.get("sources", {}):
        n = pack.db.execute("SELECT COUNT(*) FROM docs WHERE origin=?", (o,)).fetchone()[0]
        print(f"  {o}  ({n} documents)")
    export_pack(pack, dest, with_files=a.with_files)
    pack.close()
    print(f"Wrote {dest} ({os.path.getsize(dest) / 1e6:.1f} MB). The other person runs: "
          f"dofit kb import {os.path.basename(dest)}")
    return 0


def cmd_import(a):
    name = a.pack
    if not name:
        with zipfile.ZipFile(a.file) as z:
            try:
                name = json.loads(z.read("pack.json")).get("name")
            except (KeyError, ValueError):
                name = None
        name = name or os.path.basename(a.file).split(".")[0]
    try:
        p = import_pack(a.file, pack_path(name), replace=a.replace)
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        print(f"cannot import {a.file}: {e}")
        return 1
    st = p.stats()
    e = (p.meta.get("embed") or {}).get("model")
    print(f"Imported '{p.name}': {st['docs']} documents, {st['passages']} passages, at {p.path}")
    if e and st["with_vectors"]:
        print(f"Meaning search uses {e} (downloaded on first use).")
    p.close()
    return 0


def cmd_remove(a):
    p = Pack(pack_path(a.pack))
    from .kbcrawl import looks_like_site, start_url
    origin = start_url(a.source) if looks_like_site(a.source) else os.path.abspath(os.path.expanduser(a.source))
    if origin not in p.meta.get("sources", {}):
        print(f"{a.source} is not a source of this pack; its sources:\n  "
              + "\n  ".join(p.meta.get("sources", {}) or ["(none)"]))
        return 1
    n = p.remove_origin(origin)
    print(f"Removed {origin} ({n} documents).")
    p.close()
    return 0


def cmd_delete(a):
    path = pack_path(a.pack)
    if not os.path.isfile(os.path.join(path, "pack.json")):
        print(f"no knowledge pack at {path}")
        return 1
    if not a.yes:
        try:
            ok = input(f"Delete the pack at {path} and its downloaded files? [y/N] ").strip().lower()
        except EOFError:
            ok = ""
        if ok not in ("y", "yes", "o", "oui"):
            print("Kept.")
            return 1
    shutil.rmtree(path)
    print(f"Deleted {path}.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit kb", description="Knowledge packs: answer from your own "
                                 "documents, on this computer.",
                                 epilog="A pack is a name (kept in the knowledge folder, see "
                                        "`dofit kb list`) or a folder path of your choice.")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def emb_opts(sp, choose=False):
        if choose:
            sp.add_argument("--embed", metavar="MODEL",
                            help=f"embedding model: hf:<repo>:<quant> or a .gguf file "
                                 f"(default {DEFAULT_EMBED}); 'none' for keyword search only")
        sp.add_argument("--embed-url", metavar="URL",
                        help="use an embedding server already running (llama-server --embedding)")
        sp.add_argument("--gpu", choices=["auto", "on", "off"], default="auto",
                        help="run the embedding model on the GPU (auto: when 2.5 GB are free)")

    for name, hlp in (("add", "add websites, folders or files to a pack (made if new)"),
                      ("update", "read every source of a pack again; only changes are re-indexed")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("pack", help="pack name or folder")
        if name == "add":
            sp.add_argument("sources", nargs="+", metavar="source",
                            help="a website (instrumar.co, https://...), a folder or a file")
        sp.add_argument("--max-pages", type=int, default=None if name == "update" else 1000,
                        help="most files to download from a site (default 1000)")
        sp.add_argument("--delay", type=float, default=0.5, help="seconds between requests (default 0.5)")
        sp.add_argument("--same-site", action="store_true",
                        help="only documents on the site itself (default: also documents it links "
                             "to elsewhere, such as a manufacturer's catalogue)")
        emb_opts(sp, choose=True)
    sub.add_parser("list", help="your knowledge packs")
    sp = sub.add_parser("info", help="what is in a pack")
    sp.add_argument("pack")
    sp.add_argument("--docs", action="store_true", help="list every document")
    for name, hlp in (("search", "the passages that match a question best"),
                      ("ask", "answer a question with the running model, from the pack, with sources")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("pack")
        sp.add_argument("question")
        sp.add_argument("-n", type=int, default=SEARCH_N, help=f"passages (default {SEARCH_N})")
        sp.add_argument("--keywords-only", action="store_true", help="no meaning search (faster start)")
        if name == "search":
            sp.add_argument("--full", action="store_true", help="show whole passages")
        else:
            sp.add_argument("--server", default="http://127.0.0.1:8080",
                            help="the model's server (default: `dofit run`'s address)")
            sp.add_argument("--api-key", default=os.environ.get("DOFIT_API_KEY"),
                            help="if the server was started with --api-key")
        emb_opts(sp)
    sp = sub.add_parser("serve", help="a chat address whose answers use the pack (web page and API)")
    sp.add_argument("pack")
    sp.add_argument("--server", default="http://127.0.0.1:8080",
                    help="the model's server to pass chats to (default: `dofit run`'s address)")
    sp.add_argument("--port", type=int, default=8081)
    sp.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 lets other devices on your network use it (and read the documents)")
    sp.add_argument("-n", type=int, default=SEARCH_N, help=f"passages per question (default {SEARCH_N})")
    sp.add_argument("--keywords-only", action="store_true", help="no meaning search")
    emb_opts(sp)
    sp = sub.add_parser("export", help="the pack as one file, to give to someone")
    sp.add_argument("pack")
    sp.add_argument("file", nargs="?", help="default: <pack>.dofit-pack.zip")
    sp.add_argument("--with-files", action="store_true",
                    help="include the downloaded originals (PDFs, pages); larger")
    sp = sub.add_parser("import", help="add a pack from a file someone gave you")
    sp.add_argument("file")
    sp.add_argument("pack", nargs="?", help="name or folder for it (default: its own name)")
    sp.add_argument("--replace", action="store_true", help="replace a pack of the same name")
    sp = sub.add_parser("remove", help="take one source (site, folder, file) out of a pack")
    sp.add_argument("pack")
    sp.add_argument("source")
    sp = sub.add_parser("delete", help="delete a pack and its downloaded files")
    sp.add_argument("pack")
    sp.add_argument("--yes", action="store_true", help="do not ask")
    a = ap.parse_args(argv)
    cmd = {"add": cmd_add, "update": cmd_update, "list": cmd_list, "info": cmd_info,
           "search": cmd_search, "ask": cmd_ask, "serve": cmd_serve, "export": cmd_export,
           "import": cmd_import, "remove": cmd_remove, "delete": cmd_delete}[a.cmd]
    try:
        return cmd(a)
    except FileNotFoundError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
