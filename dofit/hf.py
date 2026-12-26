"""Read GGUF model headers straight from Hugging Face without downloading models.

Only the first few MB of each file (metadata + tensor table) are fetched with HTTP
range requests; parsed profiles are cached in ~/.cache/dofit/hf.

Gated models (Llama, Gemma, ...) and private ones work with the user's Hugging Face token:
HF_TOKEN, or the one `hf auth login` (huggingface-cli login) saved.
"""
import dataclasses
import functools
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from . import planner
from .gguf_reader import read_gguf_stream

HF = "https://huggingface.co"
CACHE = os.path.normpath(os.path.expanduser("~/.cache/dofit/hf"))
UA = {"User-Agent": "dofit"}  # no version or user details
MODELS = os.path.expanduser(os.path.join("~", ".cache", "dofit", "models"))
BLOCK = 2 << 20  # fetch headers in 2 MiB ranges

QUANT_RE = re.compile(
    r"(UD-)?(IQ\d_[A-Z]+(?:_[A-Z]+)?|Q\d_K(?:_[A-Z]+)?|Q\d_\d|TQ\d_\d|MXFP4(?:_MOE)?|BF16|F16|F32)",
    re.IGNORECASE)
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def hf_token():
    """The user's Hugging Face token, or "": HF_TOKEN, else the file that `hf auth login`
    (huggingface-cli login) writes."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var, "").strip():
            return os.environ[var].strip()
    path = os.environ.get("HF_TOKEN_PATH") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser(os.path.join("~", ".cache", "huggingface")),
        "token")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def _headers(**more):
    h = dict(UA, **more)
    tok = hf_token()
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


class _KeepTokenHome(urllib.request.HTTPRedirectHandler):
    """Hugging Face sends file downloads on to its storage hosts with a signed address.
    The token goes only to the host it was meant for, never along a redirect to another."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (urllib.parse.urlsplit(newurl).netloc
                                != urllib.parse.urlsplit(req.full_url).netloc):
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_KeepTokenHome)


def _open(req, timeout):
    if req.has_header("Authorization"):
        return _OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


class AccessError(OSError):
    """Hugging Face refused the files: a gated or private model, and no token or no access."""


def access_error(e, repo):
    """A plain message for Hugging Face's 401/403 on `repo`'s files, or None for other errors."""
    if e.code not in (401, 403):
        return None
    page = f"{HF}/{repo}"
    if not hf_token():
        return AccessError(
            f"{repo} needs a Hugging Face account: it is gated (accept its license at {page}) or "
            f"private. Then log in once with `hf auth login`, or set HF_TOKEN to a token from "
            f"{HF}/settings/tokens")
    return AccessError(
        f"your Hugging Face token has no access to {repo}: accept the model's license at {page} "
        f"(approval can take a while), and check that the token can read gated repos")


def _get_json(path, params=None):
    url = f"{HF}{path}" + (f"?{urllib.parse.urlencode(params, doseq=True)}" if params else "")
    with _open(urllib.request.Request(url, headers=_headers()), timeout=30) as r:
        return json.load(r)


# Licenses that let anyone use, change and share the model; anything else (Llama, Gemma, "other",
# research-only, ...) has terms the user should read before using it.
OPEN_LICENSES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0",
                 "openrail", "openrail++", "bigscience-openrail-m", "creativeml-openrail-m"}
LICENSE_PAGES = {"gemma": "https://ai.google.dev/gemma/terms",
                 "llama2": "https://ai.meta.com/llama/license/",
                 "llama3": "https://www.llama.com/llama3/license/",
                 "llama3.1": "https://www.llama.com/llama3_1/license/",
                 "llama3.2": "https://www.llama.com/llama3_2/license/",
                 "llama3.3": "https://www.llama.com/llama3_3/license/",
                 "llama4": "https://www.llama.com/llama4/license/"}


@functools.lru_cache(maxsize=256)
def model_license(repo):
    """(license name, page to read it, open?) from the repo's model card; (None, repo page,
    False) when the card names none or Hugging Face cannot be reached."""
    page = f"{HF}/{repo}"
    try:
        d = _get_json(f"/api/models/{repo}")
    except (OSError, ValueError, urllib.error.URLError):
        return None, page, False
    card = d.get("cardData") or {}
    name = card.get("license") or next((t.split(":", 1)[1] for t in d.get("tags", [])
                                        if t.startswith("license:")), None)
    if isinstance(name, list):
        name = name[0] if name else None
    if name == "other" and card.get("license_name"):
        name = card["license_name"]
    link = card.get("license_link") or LICENSE_PAGES.get(name) or page
    if link.startswith("LICENSE") or link.startswith("./"):
        link = f"{page}/blob/main/{link.lstrip('./')}"
    return name, link, (name or "").lower() in OPEN_LICENSES


def license_line(repo):
    """'license: apache-2.0' or 'license: llama3.2, which has terms: read <link> before using it'."""
    name, link, is_open = model_license(repo)
    if is_open:
        return f"license: {name}"
    if name:
        return f"license: {name}, which has its own terms: read {link} before using it"
    return f"license: not stated on the model card; check {link} before using it"


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched lazily in blocks."""

    def __init__(self, url, size, repo=""):
        self.url, self.size, self.pos, self.repo = url, size, 0, repo
        self.blocks = {}
        self.fetched = 0

    def _block(self, i):
        if i not in self.blocks:
            start = i * BLOCK
            end = min(self.size, start + BLOCK) - 1
            req = urllib.request.Request(self.url, headers=_headers(Range=f"bytes={start}-{end}"))
            try:
                with _open(req, timeout=60) as r:
                    if r.status != 206:
                        raise OSError(f"server ignored range request ({r.status}) for {self.url}")
                    self.blocks[i] = r.read()
            except urllib.error.HTTPError as e:
                raise access_error(e, self.repo) or e from None
            self.fetched += len(self.blocks[i])
        return self.blocks[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            blk = self._block(self.pos // BLOCK)
            off = self.pos % BLOCK
            chunk = blk[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off,
                    io.SEEK_END: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True


@dataclasses.dataclass
class Variant:
    repo: str
    quant: str          # e.g. Q4_K_M, UD-Q3_K_XL, IQ2_XXS
    files: list         # [(path, size)], shards in order
    size: int
    stem: str = ""      # file name without quant/shard parts (model family)

    @property
    def name(self):
        return f"{self.repo}:{self.quant}"


# Files that ship next to a model but are not "the model": speculative-decoding
# drafters, vision projectors, tokenizer-only files, steering vectors, ...
HELPER_WORDS = ("mmproj", "draft", "dflash", "eagle", "refusal", "vocab", "imatrix",
                "lora", "adapter", "projector")


def _stem(path, quant_match):
    name = SHARD_RE.sub(".gguf", os.path.basename(path))[:-5]
    if quant_match:
        name = name[:quant_match.start()] + name[quant_match.end():]
    return re.sub(r"[-_.]+$", "", re.sub(r"[-_.]{2,}", "-", name)).lower()


def list_variants(repo, all_families=False):
    """GGUF quantization variants of a repo's main model, smallest first.
    Helper files are skipped; when a repo holds several model families (e.g. a
    'noMTP' build next to the normal one), the family with the most
    quantizations (then the plainest name) is the main one."""
    tree = _get_json(f"/api/models/{repo}/tree/main", {"recursive": "true"})
    groups = {}
    for f in tree:
        path = f["path"]
        if not path.endswith(".gguf"):
            continue
        if any(w in path.lower() for w in HELPER_WORDS):
            continue
        size = (f.get("lfs") or {}).get("size", f.get("size", 0))
        base = os.path.basename(path)
        matches = list(QUANT_RE.finditer(base))
        m = matches[-1] if matches else None
        quant = m.group(0).upper() if m else base[:-5]
        stem = _stem(path, m)
        groups.setdefault((stem, quant), []).append((path, size))
    variants = [Variant(repo, q, sorted(files), sum(sz for _, sz in files), stem)
                for (stem, q), files in groups.items()]
    if not all_families and variants:
        fam = {}
        for v in variants:
            fam.setdefault(v.stem, []).append(v)
        if max(len(vs) for vs in fam.values()) > 1:
            main = max(fam, key=lambda st: (len(fam[st]), -len(st)))
            variants = fam[main]
        # else: one file per family (e.g. "-L"/"-M"/"-S" builds) = sizes of one model
    return sorted(variants, key=lambda v: v.size)


def _url(repo, path):
    return f"{HF}/{repo}/resolve/main/{urllib.parse.quote(path)}"


def _cache_path(variant):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{variant.repo}__{variant.stem}__{variant.quant}")
    return os.path.join(CACHE, safe + ".json")


def local_path(variant):
    """Where the variant's (first) file is, or will be once downloaded."""
    return (_existing_copy(variant.repo, *variant.files[0])
            or os.path.join(MODELS, *variant.repo.split("/"), *variant.files[0][0].split("/")))


def fetch_profile(variant, need_vocab=False):
    """Exact ModelProfile of a variant, read from its remote header(s). Cached; with
    `need_vocab`, a cached profile from before 0.1.15 (no vocab_id) is read again."""
    cp = _cache_path(variant)
    if os.path.exists(cp):
        with open(cp, encoding="utf-8") as f:
            d = json.load(f)
        if (d.get("_size") == variant.size and "cpu_extra_bytes" in d   # else: older cache
                and (d.get("vocab_id") or not need_vocab)
                and ("nextn_bytes" in d or not d.get("n_nextn"))
                # before 0.1.30 a big lookup table (Qwen4) was counted in the output layer
                and ("lazy_bytes" in d or d.get("output_bytes", 0) <= planner.LAZY_MIN)):
            d.pop("_size")
            d["name"] = planner.model_name(variant.files[0][0], d.get("name"))   # older caches
            return planner.ModelProfile(**d), 0
    fetched, model = 0, None
    for path, size in variant.files:
        rf = RangeFile(_url(variant.repo, path), size, variant.repo)
        m = read_gguf_stream(rf, size, f"{variant.repo}/{path}")
        fetched += rf.fetched
        if model is None:
            model = m
        else:  # later shards: add their tensors (sizes already per-shard)
            model.tensors.extend(m.tensors)
    prof = planner.profile(model)
    prof.name = planner.model_name(variant.files[0][0], model.metadata.get("general.name"))
    os.makedirs(CACHE, exist_ok=True)
    with open(cp, "w", encoding="utf-8") as f:
        json.dump({**dataclasses.asdict(prof), "_size": variant.size}, f)
    return prof, fetched


def scaled_profile(ref, ref_variant, variant):
    """Estimate another quantization of the same model by scaling weight sizes.
    Architecture (layers, KV cache, experts) is identical; only weight bytes change."""
    f = variant.size / max(1, ref_variant.size)
    lazy = 0
    if ref.lazy_bytes:
        # smaller files keep the same lookup table (Qwen4: 11.5 GB from 1 to 4 bits), bigger ones
        # have a bigger one; the rest of the file shrinks or grows by more than the whole
        lazy = int(ref.lazy_bytes * max(1, f))
        rest = (variant.size - lazy) / max(1, ref_variant.size - ref.lazy_bytes)
        if rest > 0.2:
            f = rest
        else:
            lazy = int(ref.lazy_bytes * f)
    slow = planner.file_type_cost(variant.quant) - 1
    return dataclasses.replace(
        ref, quant=variant.quant,
        cpu_extra_bytes=[int((b - e) * f * slow)
                         for b, e in zip(ref.layer_bytes, ref.layer_expert_bytes)],
        layer_bytes=[int(b * f) for b in ref.layer_bytes],
        layer_expert_bytes=[int(b * f) for b in ref.layer_expert_bytes],
        embd_bytes=int(ref.embd_bytes * f), output_bytes=int(ref.output_bytes * f),
        max_expert_tensor=int(ref.max_expert_tensor * f), lazy_bytes=lazy)


# Hugging Face labels of models that chat. Newer ones that also read images (Qwen3.5, Qwen3.6,
# Gemma 4) are not labelled text-generation; some (Granite, Ministral) have no label at all.
CHAT_TAGS = ("text-generation", "image-text-to-text", "any-to-any")


def search_repos(search=None, limit=20):
    """Most downloaded GGUF repos of chat models; with a search text also unlabelled ones."""
    # filtered here, not by the server: it takes one label per request. Ask for more, as
    # embedding, speech and image models are dropped.
    params = {"filter": "gguf", "sort": "downloads", "direction": "-1",
              "limit": str(min(1000, 5 * limit))}
    if search:
        params["search"] = search
    ok = CHAT_TAGS + ((None,) if search else ())
    return [m["id"] for m in _get_json("/api/models", params)
            if m.get("pipeline_tag") in ok][:limit]


def resolve_repo(name):
    """'Qwen3-4B-GGUF' (no uploader) -> 'Qwen/Qwen3-4B-GGUF': the repo with exactly that name
    from the best-known source (the model's maker, then known quantizers, then the most
    downloaded). Says which one it took."""
    from .recommend import source               # recommend imports hf: import here
    found = search_repos(name, 50)
    exact = [r for r in found if r.split("/")[-1].lower() == name.lower()]
    if not exact:
        close = [r for r in found if name.lower() in r.lower()][:5]
        raise ValueError(f"no repo called {name} on Hugging Face; give it with its uploader, "
                         f"e.g. hf:Qwen/Qwen3-4B-GGUF:Q4_K_M"
                         + (f". Similar: {', '.join(close)}" if close else ""))
    tier = {"official": 0, "trusted": 1, "other": 2, "modified": 3}
    exact.sort(key=lambda r: tier[source(r)])            # stable: keeps download order
    others = [r for r in exact[1:4]]
    print(f"{name} -> {exact[0]}" + (f" (also: {', '.join(others)})" if others else ""),
          file=sys.stderr)
    return exact[0]


def find_variant(spec):
    """'user/repo:QUANT' (or 'user/repo' -> Q4_K_M or the closest) to a Variant. Without the
    uploader ('repo:QUANT') the best-known repo of that name is used."""
    repo, _, quant = spec.partition(":")
    if "/" not in repo:
        repo = resolve_repo(repo)
    try:
        variants = list_variants(repo)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):    # Hugging Face answers 401 for a repo that does not exist
            raise ValueError(f"no model {repo} on Hugging Face (check the name"
                             + ("" if hf_token() else "; for a private model, log in with "
                                "`hf auth login` or set HF_TOKEN") + ")") from None
        raise
    if not variants:
        raise ValueError(f"no GGUF model files in {repo}")
    if not quant:
        quant = "Q4_K_M"
    for v in variants:
        if v.quant.upper() == quant.upper():
            return v
    raise ValueError(f"{repo} has no {quant}; available: "
                     + ", ".join(v.quant for v in variants))


# ------------------------------------------------------------------ download --
# dofit downloads models itself (llama-server's own -hf download writes only to its log:
# on the Windows test PC the terminal showed nothing for 27 minutes and looked frozen).

def _existing_copy(repo, path, size):
    """A complete copy already on disk: dofit's own folder, the Hugging Face cache
    (huggingface-cli, llama-server -hf on most builds) or llama.cpp's own cache."""
    name = os.path.basename(path)
    cands = [os.path.join(MODELS, *repo.split("/"), *path.split("/"))]
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser(os.path.join("~", ".cache", "huggingface")), "hub")
    snaps = os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots")
    if os.path.isdir(snaps):
        cands += [os.path.join(snaps, rev, *path.split("/")) for rev in os.listdir(snaps)]
    lc = os.environ.get("LLAMA_CACHE") or (
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "llama.cpp") if os.name == "nt"
        else os.path.expanduser(os.path.join("~", ".cache", "llama.cpp")))
    cands.append(os.path.join(lc, repo.replace("/", "_") + "_" + name))
    for c in cands:
        try:
            if os.path.getsize(c) == size:
                return c
        except OSError:
            pass
    return None


def term_width(out):
    """Columns of the terminal `out` writes to, or None when it is not a terminal (a pipe:
    the window reads the full progress lines from there)."""
    try:
        if out.isatty():
            return os.get_terminal_size(out.fileno()).columns
    except (AttributeError, OSError, ValueError):
        pass
    return None


def fit_line(out, line, short):
    """`line`, or `short` when the terminal is too narrow for it (a phone in Termux): "\r"
    only rewrites the last screen row, so a wrapped progress line leaves a trail of copies."""
    cols = term_width(out)
    return short if cols is not None and len(line) >= cols else line


def _fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


RETRIES = 5        # in a row without progress; any progress resets the count
STALL_WINDOW = 60  # seconds
SLOW_BYTES_S = 200e3


def download(variant, out=None, chunk=1 << 20):
    """Download every file of a variant (resuming a partial download) with progress;
    returns the local path of the first file. Files already on disk are reused."""
    out = out or sys.stderr
    total = variant.size
    done = 0
    first = None
    headers = _headers()
    t0, last = time.time(), 0.0
    fetched = 0                      # bytes fetched by this run: the speed shown
    for path, size in variant.files:
        have = _existing_copy(variant.repo, path, size)
        if have:
            done += size
            first = first or have
            continue
        dest = os.path.join(MODELS, *variant.repo.split("/"), *path.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + ".part"
        got, tries, best_rate = 0, 0, 0.0
        while True:
            pos = os.path.getsize(part) if os.path.exists(part) else 0
            if pos > size:
                pos = 0
            before = pos
            try:
                req = urllib.request.Request(
                    _url(variant.repo, path),
                    headers={**headers, "Range": f"bytes={pos}-"} if pos else headers)
                with _open(req, timeout=60) as r:
                    if pos and r.status != 206:
                        pos = 0              # server sent the whole file: start over
                    with open(part, "ab" if pos else "wb") as f:
                        got = pos
                        win_t, win_got = time.time(), got
                        while True:
                            buf = r.read(chunk)
                            if not buf:
                                break
                            f.write(buf)
                            got += len(buf)
                            fetched += len(buf)
                            now = time.time()
                            if now - win_t >= STALL_WINDOW:
                                # A connection can get stuck on a slow route while a new one
                                # is fast (seen: 50 KB/s vs 2 MB/s): reconnect when the last
                                # minute ran at a tenth of this run's best minute.
                                rate_now = (got - win_got) / (now - win_t)
                                best_rate = max(best_rate, rate_now)
                                win_t, win_got = now, got
                                if rate_now < min(SLOW_BYTES_S, best_rate / 10):
                                    raise TimeoutError(f"slowed to {rate_now / 1e3:.0f} KB/s")
                            if now - last >= 0.5 or got == size:
                                last = now
                                cur = done + got
                                rate = fetched / max(0.1, now - t0)
                                left = (total - cur) / rate if rate > 0 else 0
                                pct = cur * 100 // max(1, total)
                                line = (f"  downloading {cur / 1e9:.2f} / {total / 1e9:.2f} GB "
                                        f"({pct}%), {rate / 1e6:.0f} MB/s, {_fmt_time(left)} left   ")
                                short = f" {cur / 1e9:.2f}/{total / 1e9:.2f} GB {pct}% {_fmt_time(left)} "
                                out.write("\r" + fit_line(out, line, short))
                                out.flush()
                err = None
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 429:   # 401/403/404: retrying will not help
                    raise access_error(e, variant.repo) or e from None
                err = f"server error {e.code}"
            except OSError as e:             # dropped connection, timeout, network down
                err = str(e) or type(e).__name__
                got = os.path.getsize(part) if os.path.exists(part) else 0
            if got == size:
                break
            # A connection that made progress gets a fresh set of retries.
            tries = 0 if got > before else tries + 1
            if tries > RETRIES:
                raise OSError(f"download of {path} stopped at {got} of {size} bytes"
                              + (f" ({err})" if err else "")
                              + "; run the same command again to resume")
            wait = min(60, 5 * 2 ** tries)
            out.write(f"\r  connection lost at {(done + got) / 1e9:.2f} GB"
                      + (f" ({err[:60]})" if err else "") + f"; resuming in {wait} s ...   ")
            out.flush()
            time.sleep(wait)
        os.replace(part, dest)
        done += size
        first = first or dest
    if time.time() - t0 > 1:
        out.write("\n")
    return first
