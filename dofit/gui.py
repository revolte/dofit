"""Dofit window: run a model on this PC, or chat with a cloud AI.

  dofit gui            (or `dofit-gui`, which opens without a terminal window on Windows)
  dofit gui --shortcut         add Dofit to the app menu (Linux) or Start menu (Windows)
  dofit gui --remove-shortcut  take it away again

Left, two tabs:
  - Local AI: a model from Hugging Face, one already downloaded (Ollama, LM Studio,
    Hugging Face and dofit's own folders), or your own .gguf file. "Check fit" shows
    dofit's plan, "Start" downloads it if needed and starts llama-server with that plan.
  - Cloud AI: Claude, ChatGPT, Gemini, Mistral, DeepSeek, Grok, Groq, OpenRouter, or any
    OpenAI-compatible server, with your API key.
Right, a chat with whichever of the two tabs is open. "Knowledge" there picks a knowledge pack
(`dofit kb`): the local model then answers from your documents, naming its sources.

Only the Python standard library (tkinter) is used, so it runs wherever Python runs:
Windows, Linux and macOS. On Linux tkinter may be a separate package (python3-tk).
"""
import os
import re
import queue
import signal
import subprocess
import sys
import threading
import webbrowser

from . import __version__, cloud
from .gguf_reader import missing_parts, shard_paths

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
except ImportError:          # Debian/Ubuntu ship tkinter separately
    tk = None

IS_WINDOWS = os.name == "nt"
AUTHOR = "revolte"
HOMEPAGE = "https://github.com/revolte/dofit"


def machine_summary(hw=None):
    """One line about this computer for a feedback form: versions, RAM, GPUs and CPU. No names,
    paths or files: the user sees it in the form before sending anything."""
    import platform
    from . import hardware
    try:
        hw = hw or hardware.detect()
        gpus = ", ".join(f"{g.name} {g.vram_total / 2**30:.0f} GB" for g in hw.gpus) or "no GPU found"
        parts = [f"{hw.ram_total / 2**30:.0f} GB RAM", gpus, hardware.cpu_name() or f"{hw.cpu_threads} threads"]
    except Exception:                       # the form still opens without the details
        parts = []
    osname = f"{platform.system()} {platform.release()}".strip()
    return ", ".join([f"Dofit {__version__}", osname, f"Python {platform.python_version()}"] + parts)


def feedback_url(kind, hw=None):
    """The GitHub page for kind "problem", "idea" or "talk", with the machine filled in for a problem."""
    from urllib.parse import urlencode
    if kind == "talk":
        return HOMEPAGE + "/discussions"
    if kind == "idea":
        return HOMEPAGE + "/issues/new?" + urlencode({"template": "idea.yml"})
    return HOMEPAGE + "/issues/new?" + urlencode({"template": "bug.yml", "machine": machine_summary(hw)})
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CONTEXTS = ["auto", "4096", "8192", "16384", "32768", "65536", "131072"]
AUTO_GROW_MAX = 32768       # the window raises the context by itself up to this; larger: by hand


def next_context(n):
    """The next context in the menu after n, for a model that ran out of room (None: no more)."""
    for c in CONTEXTS[1:]:
        if n < int(c) <= AUTO_GROW_MAX:
            return int(c)
    return None


def context_args(choice, grown=None):
    """`--ctx` for `dofit plan/run`: the number the user chose is used as is; with "auto", the
    larger context the window switched to after this model ran out of room, if any."""
    c = (choice or "").strip()
    if c.isdigit():
        return ["--ctx", c]
    return ["--ctx", str(grown)] if grown else []
SOURCES = [("hf", "Hugging Face"), ("local", "Downloaded"), ("file", "My own file")]
BG, ACCENT, ACCENT_DARK = "#f5f6f8", "#5b4ef0", "#4537d6"     # the icon's blue-violet
OWN_FILE_HINT = ("A GGUF file you downloaded or made yourself (a fine-tune, a merge, ...). "
                 "A model in another format (safetensors) must be converted first with "
                 "llama.cpp's convert_hf_to_gguf.py.")


def autowrap(label):
    """Wrap a label's text to its current width (a fixed wraplength breaks lines too early
    or too late as the window is resized)."""
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(120, e.width - 4)))
    return label


def listbox(parent, height):
    return tk.Listbox(parent, height=height, exportselection=False, relief="flat",
                      highlightthickness=1, highlightbackground="#c9ccd3",
                      highlightcolor=ACCENT, selectbackground=ACCENT, selectforeground="white",
                      activestyle="none", background="white", borderwidth=0)


def gb(n):
    return f"{n / 1e9:.1f} GB"


def model_label(spec):
    """Short name of a model for the chat header: 'Qwen3-8B-GGUF Q4_K_M', 'my-model'."""
    if spec.startswith("hf:"):
        repo, _, quant = spec[3:].rpartition(":")
        return f"{repo.split('/')[-1]} {quant}"
    name = os.path.basename(spec)
    name = name[:-5] if name.lower().endswith(".gguf") else name
    return re.sub(r"-\d{5}-of-\d{5}$", "", name)      # a split model: its name, not the part's


CHAT_HINT = ("To chat here: on the left, choose your knowledge if the AI should answer from "
             "your own documents (optional), then start a model (Local AI) or choose a service "
             "(Cloud AI). Then type your message in the box below and press Enter.")
INPUT_PLACEHOLDER = "Type your message here and press Enter"
NO_PACK = "None"                   # no knowledge pack chosen
KB_LOCAL_ONLY = ("The knowledge pack is used with Local AI only, so your documents stay on "
                 "this computer. This answer does not use it.")
KB_NONE_NOTE = ("Choose a knowledge module to have the AI answer from your own documents "
                "(offers, manuals, catalogues, websites ...). New ... makes one.")
PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")

# The model advised for answering from a knowledge pack, best first:
# (least RAM + graphics memory, least RAM, Hugging Face repo, size, why)
KB_MODELS = [
    (24e9, 16e9, "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "Q4_K_M",
     "strong in English and French, keeps to your documents, and quick: it uses 3B of its "
     "30B parameters for each word"),
    (6e9, 0, "unsloth/Qwen3-4B-Instruct-2507-GGUF", "Q4_K_M",
     "small and quick, good with documents in English and French"),
    (0, 0, "unsloth/Qwen3-1.7B-GGUF", "Q4_K_M",
     "the smallest that still answers from documents; ask short, precise questions"),
]


def knowledge_model(ram, vram):
    """(repo, quant, why) of the model advised with a knowledge pack on this much memory."""
    for total, least_ram, repo, quant, why in KB_MODELS:
        if ram + vram >= total and ram >= least_ram:
            return repo, quant, why
    return KB_MODELS[-1][2:]


def kbtext_ext():
    from .kbtext import DOC_EXT
    return DOC_EXT


def model_file_stem(repo, quant):
    """'unsloth/Qwen3-4B-Instruct-2507-GGUF', 'Q4_K_M' -> 'qwen3-4b-instruct-2507-q4_k_m'."""
    name = repo.split("/")[-1]
    name = name[:-5] if name.lower().endswith("-gguf") else name
    return f"{name}-{quant}".lower()


def find_downloaded(repo, quant, models):
    """The index in `models` [(label, path)] of that model's file, or None."""
    stem = model_file_stem(repo, quant)
    for i, (_, path) in enumerate(models):
        base = os.path.basename(path).lower()
        base = re.sub(r"-\d{5}-of-\d{5}", "", base[:-5] if base.endswith(".gguf") else base)
        if base == stem:
            return i
    return None


KB_HELP = """Knowledge modules let the local AI answer from your own documents: offers, \
invoices, manuals, catalogues, supplier websites ...

Make one: New ..., give it a name, add folders, files or websites, then Create. Dofit reads \
PDF, Word (.docx), Excel (.xlsx), CSV and text files, and web pages with their PDF files.

Add to one: choose it in the Knowledge list, then Add ... . Files already in it are \
skipped; changed files are read again.

Use it: choose it in the Knowledge list, start the advised model under Local AI, and ask \
in the chat. Each answer names the documents it comes from. Ask precise questions: \
"Quantima specifications" works better than "ICP spec".

Everything stays on this computer, in {root}. Cloud AI never uses it.

In a terminal: dofit kb add NAME FOLDER-OR-WEBSITE ..., dofit kb update NAME (read changed \
files again), dofit kb list, dofit kb info NAME."""


NO_HELPER = "none (or a small model of the same family)"
HELPER_MAX = 3.5e9


def helper_choices(models):
    """The downloaded models [(label, path)] small enough to guess for a bigger one."""
    out = []
    for label, path in models:
        try:
            if os.path.getsize(path) <= HELPER_MAX and not missing_parts(path):
                out.append((label, path))
        except OSError:
            pass
    return out


def helper_args(text, choices):
    """`dofit run` options for what is in the Helper box: a listed model, or a typed path or
    hf:<repo>:<quant>."""
    text = text.strip()
    if not text or text == NO_HELPER or text.lower() == "none":
        return []
    return ["--helper", dict(choices).get(text, text)]


def downloaded_models():
    """(label, path) of GGUF models on this PC: Ollama, the Hugging Face and llama.cpp caches,
    dofit's own downloads and LM Studio. The same file found twice is listed once."""
    from . import cli, hf, lmstudio
    found = []          # these first: their names say which repo a file is from
    for folder in (hf.MODELS, lmstudio.models_folder(lmstudio.lmstudio_home())):
        if os.path.isdir(folder):
            found += [(rel[:-5], path) for rel, path in lmstudio.lms_models(folder)]
    found += cli.local_models()
    seen, out = set(), []
    for name, path in found:
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            size = os.path.getsize(real)
        except OSError:
            continue
        out.append((f"{name}   ({gb(size)})", path))
    return sorted(out, key=lambda x: x[0].lower())


def dofit_command(*args):
    """Run dofit itself in a child process: its output lands in the log as in a terminal."""
    exe = sys.executable
    if IS_WINDOWS and exe.lower().endswith("pythonw.exe"):
        exe = exe[:-len("pythonw.exe")] + "python.exe"      # pythonw has no stdout to read
        if not os.path.isfile(exe):
            exe = sys.executable
    return [exe, "-u", "-m", "dofit", *args]


DOWNLOAD_RE = re.compile(r"downloading ([\d.]+) / ([\d.]+) GB \((\d+)%\), (\d+) MB/s, (\S+) left")
LOAD_RE = re.compile(r"loading the model(?:: (\d+)% \(([\d.]+) of ([\d.]+) GB\))?(?: \.\.\.)?,? (\d+) s")


DISK_RE = re.compile(r"^  disk +: (.+)$", re.M)


def disk_label(out):
    """The text for a model that runs partly from disk, from `dofit plan`/`run` output, or ""."""
    m = DISK_RE.search(out.replace("\r", "\n"))
    return m.group(1).strip() if m else ""


def progress_step(out):
    """(title, percent or None, detail) from the latest progress line of `dofit run`."""
    last = out.replace("\r", "\n").rstrip().rsplit("\n", 1)[-1]
    m = DOWNLOAD_RE.search(last)
    if m:
        done, total, pct, rate, left = m.groups()
        return (f"Downloading the model: {pct}%", int(pct),
                f"{done} of {total} GB at {rate} MB/s, {left} left")
    m = LOAD_RE.search(last)
    if m:
        pct, done, total, secs = m.groups()
        if pct is None:
            return ("Loading the model into memory ...", None, f"{secs} s so far")
        if int(pct) >= 99:
            return ("Getting the model ready ...", 99, f"{total} GB read, {secs} s so far")
        return (f"Loading the model into memory: {pct}%", int(pct),
                f"{done} of {total} GB read, {secs} s so far")
    if "Starting " in last and "llama-server" in last:
        return ("Loading the model into memory ...", None, "")
    return None


class Proc:
    """A dofit child process whose output is read on a thread and passed to the window."""

    def __init__(self, args, on_output, on_exit):
        # DOFIT_GUI: `dofit run` then points to this window's chat, not to the browser
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", DOFIT_GUI="1")
        kw = {"creationflags": NO_WINDOW} if IS_WINDOWS else {"start_new_session": True}
        self.p = subprocess.Popen(dofit_command(*args), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env=env, **kw)
        threading.Thread(target=self._read, args=(on_output, on_exit), daemon=True).start()

    def _read(self, on_output, on_exit):
        while True:
            chunk = self.p.stdout.read1(4096)
            if not chunk:
                break
            on_output(chunk.decode("utf-8", "replace"))
        on_exit(self.p.wait())

    def running(self):
        return self.p.poll() is None

    def stop(self):
        """Stop dofit and the llama-server it started (it would otherwise hold the GPU)."""
        if not self.running():
            return
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.p.pid)],
                           capture_output=True, creationflags=NO_WINDOW)
        else:
            try:     # dofit run stops llama-server on SIGTERM; the group gets it too
                os.killpg(self.p.pid, signal.SIGTERM)
            except OSError:
                self.p.terminate()


class App:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()            # callables from worker threads, run on the UI thread
        self.cfg = cloud.load_config()
        self.keys = dict(self.cfg.get("keys", {}))
        self.server = None                # `dofit run` process
        self.task = None                  # `dofit plan` / `dofit recommend` process
        self.ready_port = None
        self.running_ctx = None           # context of the running model, from `dofit run`
        self.running_spec = None          # the model `dofit run` was started with
        self.grown_ctx = None             # (model, context) after a restart with more room
        self._after_ready = None          # what to do when the restarted model is ready
        self.variants = []
        self.local_list = []
        self.helper_list = []
        self.history = []                 # [{"role", "content"}]
        self.kb_session = None            # the open knowledge pack (kb.Session)
        self.answering = False
        self.stop_answer = False
        self.stopping = False
        self.server_gen = 0
        self.local_name = ""
        self._hint = False
        self._placeholder = False
        self._out_tail = ""
        self._log_cr = False

        root.title(f"Dofit {__version__}")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1320, sw - 60)}x{min(900, sh - 120)}")
        root.minsize(900, 620)
        self._style()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self._pump)
        self._bg(self._detect_hw)
        self.refresh_local()

    # ------------------------------------------------------------ plumbing --
    def _style(self):
        style = ttk.Style(self.root)
        if not IS_WINDOWS and "clam" in style.theme_names():
            style.theme_use("clam")
        if style.theme_use() == "clam":           # Windows keeps its native look
            self.root.configure(background=BG)
            style.configure(".", background=BG)
            style.configure("TNotebook", background=BG, borderwidth=0)
            style.configure("TNotebook.Tab", padding=(12, 5))
            style.map("TNotebook.Tab", background=[("selected", "white"), ("!selected", "#e3e5ea")])
            style.configure("TButton", padding=(10, 4))
        style.configure("Accent.TButton", foreground="white", background=ACCENT,
                        bordercolor=ACCENT_DARK, padding=(14, 4))
        style.map("Accent.TButton", background=[("disabled", "#b9b4f0"), ("pressed", ACCENT_DARK),
                                                ("active", ACCENT_DARK)])
        style.configure("Hint.TLabel", foreground="#666")
        style.configure("Disk.TLabel", foreground="#a15c00")
        style.configure("Status.TLabel", font=("TkDefaultFont", 10, "bold"))
        style.configure("Load.Horizontal.TProgressbar", background=ACCENT, troughcolor="#e3e5ea",
                        thickness=14)

    def ui(self, fn, *a):
        self.q.put(lambda: fn(*a))

    def _pump(self):
        try:
            while True:
                self.q.get_nowait()()
        except queue.Empty:
            pass
        self.root.after(50, self._pump)

    def _bg(self, fn, *a):
        threading.Thread(target=fn, args=a, daemon=True).start()

    # --------------------------------------------------------------- layout --
    def _build(self):
        pw = ttk.PanedWindow(self.root, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=8)
        left = ttk.Frame(pw)
        right = ttk.Frame(pw)
        pw.add(left, weight=2)
        pw.add(right, weight=3)
        # start with the chat a bit wider than the controls (Tk splits by requested size)
        self.root.after(150, lambda: pw.sashpos(0, int(pw.winfo_width() * 0.46)))

        # 1. the knowledge (optional), 2. the AI: the knowledge decides which model is advised
        kf = ttk.LabelFrame(left, text="1. Your knowledge (optional)", padding=6)
        kf.pack(fill="x", pady=(0, 6))
        ttk.Label(left, text="2. The AI that answers", style="Status.TLabel").pack(anchor="w")
        self.nb = ttk.Notebook(left)
        self.nb.pack(fill="both", expand=True)
        self.local_tab = ttk.Frame(self.nb, padding=8)
        self.cloud_tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(self.local_tab, text="  Local AI (this PC)  ")
        self.nb.add(self.cloud_tab, text="  Cloud AI  ")
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self.update_target())
        self._build_local(self.local_tab)
        self._build_cloud(self.cloud_tab)
        self._build_chat(right)
        self._build_knowledge(kf)
        last = self.cfg.get("last", {})
        if last.get("tab") == "cloud":
            self.nb.select(self.cloud_tab)
        self.update_target()

    def _build_local(self, f):
        self.hw_var = tk.StringVar(value="Looking at this computer ...")
        autowrap(ttk.Label(f, textvariable=self.hw_var, style="Hint.TLabel",
                           justify="left")).grid(row=0, column=0, sticky="ew")
        # Rows: model choice, options, helper, buttons, status, log. Only the model choice and the
        # log have weight, so on a small screen they shrink and the buttons always show.
        f.columnconfigure(0, weight=1)
        f.rowconfigure(1, weight=3, minsize=150)
        f.rowconfigure(6, weight=2, minsize=60)
        lf = ttk.Frame(f)
        lf.grid(row=6, column=0, sticky="nsew")
        self.log = tk.Text(lf, height=6, wrap="word", font=("TkFixedFont", 9),
                           state="disabled", relief="flat", background="#1e1e2e",
                           foreground="#dde", insertbackground="#dde", padx=6, pady=4,
                           highlightthickness=0, borderwidth=0)
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)

        st = ttk.Frame(f)
        st.grid(row=5, column=0, sticky="ew", pady=(2, 6))
        self.status_var = tk.StringVar(value="No model running")
        ttk.Label(st, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w")
        # what a starting model is doing: downloading, loading into memory (shown only then)
        self.progress = ttk.Progressbar(st, maximum=100, style="Load.Horizontal.TProgressbar")
        self.progress_var = tk.StringVar()
        self.progress_text = ttk.Label(st, textvariable=self.progress_var, style="Hint.TLabel")
        # bigger than the memory: said here, not only in the log (shown only then)
        self.disk_var = tk.StringVar()
        self.disk_note = autowrap(ttk.Label(st, textvariable=self.disk_var, style="Disk.TLabel",
                                            justify="left"))

        btns = ttk.Frame(f)
        btns.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.plan_btn = ttk.Button(btns, text="Check fit", command=self.plan)
        self.plan_btn.pack(side="left")
        self.start_btn = ttk.Button(btns, text="Start", command=self.start, style="Accent.TButton")
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop_server, state="disabled")
        self.stop_btn.pack(side="left")

        opts = ttk.Frame(f)
        opts.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(opts, text="Context (tokens):").pack(side="left")
        # "auto" starts at 8192; a model the window started is restarted with more when a
        # chat or Test & fix runs out of room (up to AUTO_GROW_MAX), for that model only, and
        # the menu stays at "auto". A number chosen here is used as is.
        self.ctx_var = tk.StringVar(value="auto")
        ttk.Combobox(opts, textvariable=self.ctx_var, values=CONTEXTS, width=8).pack(
            side="left", padx=(4, 12))
        ttk.Label(opts, text="Port:").pack(side="left")
        self.port_var = tk.StringVar(value=str(self.cfg.get("last", {}).get("port", 8080)))
        ttk.Spinbox(opts, from_=1024, to=65535, textvariable=self.port_var, width=7).pack(
            side="left", padx=4)

        more = ttk.Frame(f)
        more.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(more, text="Helper model:").pack(side="left")
        self.helper_var = tk.StringVar(value=NO_HELPER)
        self.helper_box = ttk.Combobox(more, textvariable=self.helper_var, values=[NO_HELPER])
        self.helper_box.pack(side="left", fill="x", expand=True, padx=(4, 0))

        box = ttk.LabelFrame(f, text="Where does the model come from?", padding=6)
        box.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.source = tk.StringVar(value=self.cfg.get("last", {}).get("source", "hf"))
        row = ttk.Frame(box)
        row.pack(fill="x")
        for key, text in SOURCES:
            ttk.Radiobutton(row, text=text, value=key, variable=self.source,
                            command=self.show_source).pack(side="left", padx=(0, 12))

        self.src_frames = {}
        holder = ttk.Frame(box)
        holder.pack(fill="both", expand=True, pady=(6, 0))

        # Hugging Face
        hf_f = ttk.Frame(holder)
        r = ttk.Frame(hf_f)
        r.pack(fill="x")
        self.search_var = tk.StringVar()
        ttk.Button(r, text="Best for my PC", command=self.recommend).pack(side="right", padx=(4, 0))
        ttk.Button(r, text="Search", command=self.search_hf).pack(side="right", padx=(4, 0))
        e = ttk.Entry(r, textvariable=self.search_var)
        e.pack(side="left", fill="x", expand=True)
        e.bind("<Return>", lambda ev: self.search_hf())
        autowrap(ttk.Label(hf_f, text="Smaller files run faster and need less memory; Q4_K_M "
                                      "is a good balance. Only the file's header is read until "
                                      "you press Start.", style="Hint.TLabel",
                           justify="left")).pack(side="bottom", anchor="w", fill="x", pady=(4, 0))
        r = ttk.Frame(hf_f)
        r.pack(side="bottom", fill="x")
        ttk.Label(r, text="Size / quality:").pack(side="left")
        self.quant_var = tk.StringVar()
        self.quant_box = ttk.Combobox(r, textvariable=self.quant_var, state="readonly")
        self.quant_box.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.repo_list = listbox(hf_f, height=5)
        self.repo_list.pack(fill="both", expand=True, pady=4)
        self.repo_list.bind("<<ListboxSelect>>", lambda ev: self.load_variants())
        self.src_frames["hf"] = hf_f

        # Already downloaded
        loc_f = ttk.Frame(holder)
        r = ttk.Frame(loc_f)
        r.pack(side="bottom", fill="x", pady=(4, 0))
        ttk.Button(r, text="Refresh", command=self.refresh_local).pack(side="right")
        autowrap(ttk.Label(r, text="From Ollama, LM Studio, Hugging Face and dofit's folders.",
                           style="Hint.TLabel")).pack(side="left", fill="x", expand=True)
        self.local_box = listbox(loc_f, height=6)
        self.local_box.pack(fill="both", expand=True)
        self.src_frames["local"] = loc_f

        # Own file
        file_f = ttk.Frame(holder)
        r = ttk.Frame(file_f)
        r.pack(fill="x")
        self.file_var = tk.StringVar(value=self.cfg.get("last", {}).get("file", ""))
        ttk.Button(r, text="Browse ...", command=self.browse).pack(side="right", padx=(4, 0))
        ttk.Entry(r, textvariable=self.file_var).pack(side="left", fill="x", expand=True)
        autowrap(ttk.Label(file_f, text=OWN_FILE_HINT, style="Hint.TLabel",
                           justify="left")).pack(anchor="w", fill="x", pady=(6, 0))
        self.src_frames["file"] = file_f
        self.show_source()

    def _build_cloud(self, f):
        last = self.cfg.get("last", {})
        ttk.Label(f, text="Service:").grid(row=0, column=0, sticky="w")
        self.provider_var = tk.StringVar(value=last.get("provider", next(iter(cloud.PROVIDERS))))
        if self.provider_var.get() not in cloud.PROVIDERS:
            self.provider_var.set(next(iter(cloud.PROVIDERS)))
        pb = ttk.Combobox(f, textvariable=self.provider_var, values=list(cloud.PROVIDERS),
                          state="readonly")
        pb.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        pb.bind("<<ComboboxSelected>>", lambda e: self.provider_changed())

        ttk.Label(f, text="API key:").grid(row=1, column=0, sticky="w")
        self.key_var = tk.StringVar()
        self.key_entry = ttk.Entry(f, textvariable=self.key_var, show="•")
        self.key_entry.grid(row=1, column=1, sticky="ew", pady=2)
        self.key_link = ttk.Button(f, text="Get a key", command=self.open_key_page)
        self.key_link.grid(row=1, column=2, padx=(4, 0))
        r = ttk.Frame(f)
        r.grid(row=2, column=1, columnspan=2, sticky="w")
        self.show_key = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="Show", variable=self.show_key,
                        command=lambda: self.key_entry.configure(
                            show="" if self.show_key.get() else "•")).pack(side="left")
        self.remember_key = tk.BooleanVar(value=bool(self.keys))
        ttk.Checkbutton(r, text="Remember on this PC", variable=self.remember_key).pack(
            side="left", padx=8)

        ttk.Label(f, text="Address:").grid(row=3, column=0, sticky="w")
        self.base_var = tk.StringVar()
        self.base_entry = ttk.Entry(f, textvariable=self.base_var)
        self.base_entry.grid(row=3, column=1, columnspan=2, sticky="ew", pady=2)

        ttk.Label(f, text="Model:").grid(row=4, column=0, sticky="w")
        self.model_var = tk.StringVar()
        self.model_box = ttk.Combobox(f, textvariable=self.model_var)
        self.model_box.grid(row=4, column=1, sticky="ew", pady=2)
        self.model_box.bind("<<ComboboxSelected>>", lambda e: self.update_target())
        ttk.Button(f, text="Refresh list", command=self.refresh_models).grid(
            row=4, column=2, padx=(4, 0))

        self.cloud_note = tk.StringVar()
        autowrap(ttk.Label(f, textvariable=self.cloud_note, style="Hint.TLabel",
                           justify="left")).grid(row=5, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        f.columnconfigure(1, weight=1)
        self.provider_changed(initial=True)

    def _build_chat(self, f):
        top = ttk.Frame(f)
        top.pack(fill="x")
        self.target_var = tk.StringVar()
        # buttons first: when the window is narrow the label is cut, not the buttons
        ttk.Button(top, text="About", command=self.about).pack(side="right", padx=(4, 0))
        self.feedback_btn = ttk.Button(top, text="Feedback", command=self.feedback)
        self.feedback_btn.pack(side="right", padx=(4, 0))
        ttk.Button(top, text="New chat", command=self.new_chat).pack(side="right")
        autowrap(ttk.Label(top, textvariable=self.target_var, style="Status.TLabel")).pack(
            side="left", fill="x", expand=True)

        r = ttk.Frame(f)
        r.pack(fill="x", pady=(6, 0))
        ttk.Label(r, text="Instructions for the AI (optional):").pack(side="left")
        self.system_var = tk.StringVar(value=self.cfg.get("last", {}).get("system", ""))
        ttk.Entry(r, textvariable=self.system_var, width=10).pack(side="left", fill="x",
                                                                  expand=True, padx=(4, 0))

        # The message box is packed before the chat text, from the bottom up, so it always
        # shows; the chat text gets what is left (it pushed the box off small windows).
        ttk.Label(f, text="Enter sends, Shift+Enter starts a new line.",
                  style="Hint.TLabel").pack(side="bottom", anchor="w")
        bottom = ttk.Frame(f)
        bottom.pack(side="bottom", fill="x")
        self.input = tk.Text(bottom, height=4, wrap="word", font=("TkDefaultFont", 11),
                             relief="flat", background="white", padx=8, pady=6, borderwidth=0,
                             highlightthickness=1, highlightbackground="#c9ccd3",
                             highlightcolor=ACCENT)
        col = ttk.Frame(bottom)                     # buttons first: the box takes the rest
        col.pack(side="right", padx=(6, 0), fill="y")
        self.send_btn = ttk.Button(col, text="Send", command=self.send, style="Accent.TButton")
        self.send_btn.pack(fill="x")
        self.halt_btn = ttk.Button(col, text="Stop", command=self.halt, state="disabled")
        self.halt_btn.pack(fill="x", pady=(4, 0))
        # the message is a coding task: the AI writes code and tests, Dofit runs them
        self.test_btn = ttk.Button(col, text="Test & fix", command=self.test_fix)
        self.test_btn.pack(fill="x", pady=(4, 0))
        self.lang_var = tk.StringVar(value=self.cfg.get("last", {}).get("code_lang", "Auto"))
        ttk.Combobox(col, textvariable=self.lang_var, state="readonly", width=10,
                     values=["Auto", "Python", "JavaScript", "C", "C++"]).pack(fill="x", pady=(2, 0))
        # Test & fix compares 3 answers first: fewer wrong PASSED results, about twice the time
        self.answers_var = tk.BooleanVar(value=self.cfg.get("last", {}).get("code_answers", 3) > 1)
        ttk.Checkbutton(col, text="3 answers", variable=self.answers_var).pack(anchor="w", pady=(2, 0))
        self.input.pack(side="left", fill="x", expand=True)
        self.input.bind("<Return>", self._enter)
        self.input.tag_configure("placeholder", foreground="#999")
        self.input.bind("<FocusIn>", lambda e: self._placeholder_off())
        self.input.bind("<FocusOut>", lambda e: self._placeholder_on())

        cf = ttk.Frame(f)
        cf.pack(fill="both", expand=True, pady=6)
        self.chat = tk.Text(cf, wrap="word", state="disabled", padx=12, pady=8, height=8,
                            font=("TkDefaultFont", 11), relief="flat", background="white",
                            highlightthickness=1, highlightbackground="#c9ccd3",
                            highlightcolor="#c9ccd3", borderwidth=0)
        sb = ttk.Scrollbar(cf, command=self.chat.yview)
        self.chat.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.chat.pack(side="left", fill="both", expand=True)
        self.chat.tag_configure("who", font=("TkDefaultFont", 10, "bold"), spacing1=10)
        self.chat.tag_configure("you", foreground="#1a5fb4")
        self.chat.tag_configure("think", foreground="#888", font=("TkDefaultFont", 10, "italic"))
        self.chat.tag_configure("error", foreground="#c01c28")
        self.chat.tag_configure("hint", foreground="#777", spacing1=6)
        self.chat.tag_configure("ready", foreground="#1b7f4b", font=("TkDefaultFont", 11, "bold"),
                                spacing1=6)
        self._placeholder_on()
        self.show_hint()

    # ------------------------------------------------------------ knowledge --
    def _build_knowledge(self, f):
        """The knowledge pack, chosen before the model: on the main page, with the model advised
        for it and the way to make one or add to it (a user asked for all three, 2026-12-29)."""
        r = ttk.Frame(f)
        r.pack(fill="x")
        ttk.Label(r, text="Knowledge:").pack(side="left")
        self.kb_var = tk.StringVar(value=self.cfg.get("last", {}).get("knowledge") or NO_PACK)
        self.kb_box = ttk.Combobox(r, textvariable=self.kb_var, state="readonly", width=18,
                                   postcommand=self._list_packs)
        self.kb_box.pack(side="left", padx=(4, 6))
        self.kb_box.bind("<<ComboboxSelected>>", lambda e: self.knowledge_changed(pick=True))
        ttk.Button(r, text="Help", command=self.kb_help).pack(side="right")
        self.kb_add_btn = ttk.Button(r, text="Add ...", command=self.kb_add)
        self.kb_add_btn.pack(side="right", padx=(4, 4))
        self.kb_new_btn = ttk.Button(r, text="New ...", command=self.kb_new)
        self.kb_new_btn.pack(side="right")
        self.kb_note = tk.StringVar()
        autowrap(ttk.Label(f, textvariable=self.kb_note, style="Hint.TLabel",
                           justify="left")).pack(fill="x", pady=(4, 0))
        self.kb_use_btn = ttk.Button(f, text="Choose the advised model", command=self.use_advised)
        self.kb_task = None               # `dofit kb add` process
        self.kb_info = {}                 # pack name -> number of documents
        self.hw = None
        self._want = None                 # (repo, quant) to select when the search shows it
        self._list_packs()
        self.knowledge_changed()

    def pack_name(self):
        name = self.kb_var.get()
        return "" if name == NO_PACK else name

    def advice(self):
        """(repo, quant, why, downloaded index or None), or None before the hardware is read."""
        if not self.hw:
            return None
        vram = sum(g.vram_total for g in self.hw.gpus or [])
        repo, quant, why = knowledge_model(self.hw.ram_total, vram)
        return repo, quant, why, find_downloaded(repo, quant, self.local_list)

    def knowledge_changed(self, pick=False):
        name = self.pack_name()
        if self.kb_task and self.kb_task.running():
            return
        if not name:
            self.kb_note.set(KB_NONE_NOTE)
            self.kb_use_btn.pack_forget()
            return
        if pick:
            self.nb.select(self.local_tab)          # a knowledge pack works with Local AI only
        docs = self.kb_info.get(name)
        if docs is None:
            self._bg(self._count_docs, name)
        text = (f"{name}: {docs}. " if docs is not None else f"{name}: ") + \
            "Used with Local AI only, so your documents stay on this computer."
        a = self.advice()
        if a:
            repo, quant, why, idx = a
            text += (f"\nAdvised model for this PC: {model_label(f'hf:{repo}:{quant}')}, {why}."
                     + (" It is already downloaded." if idx is not None else
                        " Dofit downloads it when you press Start."))
            self.kb_use_btn.pack(anchor="w", pady=(4, 0))
        self.kb_note.set(text)

    def _count_docs(self, name):
        from . import kb
        try:
            p = kb.Pack(kb.pack_path(name))
            try:
                n = p.stats()["docs"]
            finally:
                p.close()
        except Exception:
            return
        self.kb_info[name] = f"{n:,} document" + ("" if n == 1 else "s")
        self.ui(self.knowledge_changed)

    def use_advised(self):
        a = self.advice()
        if not a:
            return
        repo, quant, _, idx = a
        self.nb.select(self.local_tab)
        if idx is not None:
            self.source.set("local")
            self.show_source()
            self.local_box.selection_clear(0, "end")
            self.local_box.selection_set(idx)
            self.local_box.see(idx)
        else:
            self.source.set("hf")
            self.show_source()
            self.search_var.set(repo)
            self._want = (repo, quant)
            self.search_hf()
        self.log_line(f"Advised model chosen: {model_label(f'hf:{repo}:{quant}')}. Press Start.")

    def kb_help(self):
        from . import kb
        messagebox.showinfo("Dofit: knowledge", KB_HELP.format(root=kb.kb_root()))

    def kb_new(self):
        self.kb_dialog(None)

    def kb_add(self):
        name = self.pack_name()
        if not name:
            messagebox.showinfo("Dofit", "Choose the knowledge module to add to in the Knowledge "
                                         "list, or make a new one with New ... .")
            return
        self.kb_dialog(name)

    def kb_dialog(self, pack):
        """Make a knowledge pack, or add to `pack`: a name, then folders, files and websites."""
        from . import kb, kbcrawl
        if self.kb_task and self.kb_task.running():
            messagebox.showinfo("Dofit", "Dofit is still reading documents; wait until it is done.")
            return
        win = tk.Toplevel(self.root)
        win.title("New knowledge module" if pack is None else f"Add to {pack}")
        win.transient(self.root)
        f = ttk.Frame(win, padding=12)
        f.pack(fill="both", expand=True)
        name_var = tk.StringVar(value=pack or "")
        if pack is None:
            r = ttk.Frame(f)
            r.pack(fill="x")
            ttk.Label(r, text="Name:").pack(side="left")
            e = ttk.Entry(r, textvariable=name_var, width=28)
            e.pack(side="left", padx=(4, 0))
            e.focus_set()
            ttk.Label(f, text="Letters, digits, - and _, for example: suppliers",
                      style="Hint.TLabel").pack(anchor="w", pady=(2, 8))
        ttk.Label(f, text="What should it read?").pack(anchor="w")
        r = ttk.Frame(f)
        r.pack(fill="both", expand=True, pady=(4, 0))
        box = listbox(r, height=7)
        box.configure(width=60)
        box.pack(side="left", fill="both", expand=True)
        col = ttk.Frame(r)
        col.pack(side="left", fill="y", padx=(6, 0))
        sources = []

        def put(src):
            if src and src not in sources:
                sources.append(src)
                box.insert("end", src)

        def folder():
            put(filedialog.askdirectory(parent=win, title="Choose a folder of documents"))

        def files():
            for p in filedialog.askopenfilenames(
                    parent=win, title="Choose documents",
                    filetypes=[("Documents", " ".join("*" + x for x in sorted(kbtext_ext()))),
                               ("All files", "*.*")]) or ():
                put(p)

        def site():
            url = simpledialog.askstring("Website", "Address of the website (for example "
                                         "www.supplier.com):", parent=win)
            url = (url or "").strip()
            if url and not kbcrawl.looks_like_site(url):
                messagebox.showinfo("Dofit", f"{url} does not look like a website address.",
                                    parent=win)
                return
            put(url)

        def drop():
            for i in reversed(box.curselection()):
                box.delete(i)
                del sources[i]
        for text, fn in (("Folder ...", folder), ("Files ...", files), ("Website ...", site),
                         ("Remove", drop)):
            ttk.Button(col, text=text, command=fn).pack(fill="x", pady=(0, 4))
        autowrap(ttk.Label(f, text="A folder includes its sub-folders. A website: its pages "
                                   "and documents (PDF ...) are read once, at most 1000 files, "
                                   "keeping to its robots.txt. What Dofit reads stays on this "
                                   "computer. Big folders and websites can take an hour.",
                           style="Hint.TLabel", justify="left")).pack(fill="x", pady=(8, 0))

        def ok():
            name = name_var.get().strip()
            if not PACK_NAME_RE.match(name):
                messagebox.showinfo("Dofit", "Give it a name: letters, digits, - and _.",
                                    parent=win)
                return
            if pack is None and name in kb.list_packs() and not messagebox.askyesno(
                    "Dofit", f"There is already a knowledge module called {name}. Add these "
                             "to it?", parent=win):
                return
            if not sources:
                messagebox.showinfo("Dofit", "Add a folder, files or a website first.", parent=win)
                return
            win.destroy()
            self.kb_build(name, sources)
        b = ttk.Frame(f)
        b.pack(fill="x", pady=(10, 0))
        ttk.Button(b, text="Create" if pack is None else "Add", style="Accent.TButton",
                   command=ok).pack(side="right")
        ttk.Button(b, text="Cancel", command=win.destroy).pack(side="right", padx=(0, 6))

    def kb_build(self, name, sources):
        """`dofit kb add name sources`, its output in the log; the pack is chosen when done."""
        if self.kb_session and self.kb_session.name == name:
            self.kb_session.close()
            self.kb_session = None
        self.kb_info.pop(name, None)
        self.nb.select(self.local_tab)              # the log is there
        self.kb_new_btn.configure(state="disabled")
        self.kb_add_btn.configure(state="disabled")
        self.kb_use_btn.pack_forget()
        self.kb_note.set(f"Reading the documents for {name} ... You can follow it in the log "
                         "below; the window stays usable meanwhile.")
        self.log_line(f"> dofit kb add {name} " + " ".join(
            f'"{s}"' if " " in s else s for s in sources))
        self.kb_task = Proc(["kb", "add", name, *sources],
                            lambda t: self.ui(self.write_log, t),
                            lambda code: self.ui(self._kb_done, name, code))

    def _kb_done(self, name, code):
        self.kb_new_btn.configure(state="normal")
        self.kb_add_btn.configure(state="normal")
        self._list_packs()
        if code == 0 and name in self.kb_box.cget("values"):
            self.kb_var.set(name)
            self.knowledge_changed()
            messagebox.showinfo("Dofit", f"{name} is ready. Start the advised model under Local "
                                         "AI and ask your question in the chat.")
        else:
            self.knowledge_changed()
            self.kb_note.set(f"Reading the documents for {name} stopped (code {code}): the log "
                             "below says why.")

    def _list_packs(self):
        from . import kb
        try:
            names = kb.list_packs()
        except OSError:
            names = []
        self.kb_box.configure(values=[NO_PACK] + names)
        if self.kb_var.get() not in names:
            self.kb_var.set(NO_PACK)

    def knowledge(self, name):
        """The open knowledge pack `name` (opened on first use, in a worker thread)."""
        from . import kb
        if self.kb_session and self.kb_session.name != name:
            self.kb_session.close()
            self.kb_session = None
        if self.kb_session is None:
            self.kb_session = kb.Session(name)
        return self.kb_session

    # ------------------------------------------------------------- local AI --
    def _detect_hw(self):
        try:
            from . import hardware
            hw = hardware.detect()
            self.hw = hw
            text = f"This PC: {gb(hw.ram_total)} RAM ({gb(hw.ram_available)} free), " \
                   f"{hw.cpu_threads} CPU threads"
            for g in hw.gpus or []:
                text += f"\nGPU: {g.name}, {gb(g.vram_total)} ({gb(g.vram_free)} free)"
            if not hw.gpus:
                text += "\nNo graphics card found (NVIDIA, or AMD on Linux): models run on the CPU."
        except Exception as e:                       # never block the window on this
            text = f"Could not read the hardware: {e}"
        self.ui(self.hw_var.set, text)
        self.ui(self.knowledge_changed)

    def show_source(self):
        for key, fr in self.src_frames.items():
            fr.pack_forget()
        self.src_frames[self.source.get()].pack(fill="both", expand=True)

    def search_hf(self):
        text = self.search_var.get().strip()
        self.repo_list.delete(0, "end")
        self.repo_list.insert("end", "Searching Hugging Face ...")

        def work():
            from . import hf
            try:
                repos = hf.search_repos(text or None, 40)
                err = None
            except Exception as e:
                repos, err = [], e
            self.ui(self._show_repos, repos, err)
        self._bg(work)

    def _show_repos(self, repos, err):
        want = self._want and self._want[0]
        if want and not err and want not in repos:
            repos = [want] + list(repos)
        self.repo_list.delete(0, "end")
        if err:
            self.repo_list.insert("end", f"Search failed: {err}")
        elif not repos:
            self.repo_list.insert("end", "No GGUF chat models found; try another word.")
        for r in repos:
            self.repo_list.insert("end", r)
        if want in repos:
            i = list(repos).index(want)
            self.repo_list.selection_set(i)
            self.repo_list.see(i)
            self.load_variants()

    def selected_repo(self):
        sel = self.repo_list.curselection()
        if not sel:
            return None
        repo = self.repo_list.get(sel[0])
        return repo if "/" in repo and " " not in repo else None

    def load_variants(self):
        repo = self.selected_repo()
        if not repo:
            return
        self.quant_box.configure(values=["loading ..."])
        self.quant_var.set("loading ...")

        def work():
            from . import hf
            try:
                vs = hf.list_variants(repo)
                err = None
            except Exception as e:
                vs, err = [], e
            self.ui(self._show_variants, repo, vs, err)
        self._bg(work)

    def _show_variants(self, repo, vs, err):
        if repo != self.selected_repo():
            return
        self.variants = vs
        labels = [f"{v.quant}   ({gb(v.size)})" for v in vs]
        self.quant_box.configure(values=labels)
        if err or not vs:
            self.quant_var.set(f"error: {err}" if err else "no GGUF files in this repo")
            return
        quant = self._want[1] if self._want and self._want[0] == repo else "Q4_K_M"
        self._want = None
        pick = next((i for i, v in enumerate(vs) if v.quant.upper() == quant.upper()), len(vs) // 2)
        self.quant_var.set(labels[pick])

    def refresh_local(self):
        self.local_box.delete(0, "end")
        self.local_box.insert("end", "Looking for models ...")

        def work():
            try:
                found, err = downloaded_models(), None
            except Exception as e:
                found, err = [], e
            self.ui(self._show_local, found, err)
        self._bg(work)

    def _show_local(self, found, err):
        self.local_list = found
        self.helper_list = helper_choices(found)
        self.helper_box.configure(values=[NO_HELPER] + [label for label, _ in self.helper_list])
        self.local_box.delete(0, "end")
        if err:
            self.local_box.insert("end", f"Error: {err}")
        elif not found:
            self.local_box.insert("end", "No models found. Pick one on Hugging Face instead.")
        for label, _ in found:
            self.local_box.insert("end", label)
        if hasattr(self, "kb_note"):
            self.knowledge_changed()

    def browse(self):
        path = filedialog.askopenfilename(
            title="Choose a GGUF model file",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")])
        if path:
            self.file_var.set(path)

    def model_spec(self):
        """What to pass to `dofit plan/run`, or None after telling the user what is missing."""
        src = self.source.get()
        if src == "hf":
            repo = self.selected_repo()
            label = self.quant_var.get()
            v = next((v for v in self.variants
                      if v.repo == repo and label.startswith(v.quant + " ")), None)
            if not v:
                messagebox.showinfo("Dofit", "Search Hugging Face, then choose a model and a size.")
                return None
            return f"hf:{v.repo}:{v.quant}"
        if src == "local":
            sel = self.local_box.curselection()
            if not sel or sel[0] >= len(self.local_list):
                messagebox.showinfo("Dofit", "Choose one of the downloaded models.")
                return None
            return self.local_list[sel[0]][1]
        path = self.file_var.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showinfo("Dofit", "Choose a .gguf file.")
            return None
        if not path.lower().endswith(".gguf"):
            if not messagebox.askyesno("Dofit", "This file does not end in .gguf. Dofit only "
                                       "runs GGUF models. Try anyway?"):
                return None
        missing = missing_parts(path)
        if missing:
            folder = os.path.dirname(path)
            busy = [f for f in os.listdir(folder)
                    if f.endswith((".crdownload", ".part", ".download", ".partial"))]
            messagebox.showinfo("Dofit", (
                f"This model is split into {len(shard_paths(path))} files, and "
                f"{len(missing)} of them are not in the folder yet:\n\n"
                + "\n".join(os.path.basename(m) for m in missing)
                + f"\n\nPut every part in {folder}."
                + ("\n\nA download is still running there; wait until it finishes, and check "
                   "that the finished file keeps its .gguf name." if busy else "")))
            return None
        return path

    def _ctx_args(self, spec=None):
        grown = self.grown_ctx[1] if self.grown_ctx and self.grown_ctx[0] == spec else None
        return context_args(self.ctx_var.get(), grown)

    def write_log(self, text):
        """Append dofit's output; a carriage return (download progress) rewrites the line."""
        self.log.configure(state="normal")
        for i, piece in enumerate(text.replace("\r\n", "\n").split("\r")):
            if i > 0:
                self._log_cr = True
            if piece and self._log_cr:
                if not piece.startswith("\n"):
                    self.log.delete("end-1c linestart", "end-1c")
                self._log_cr = False
            self.log.insert("end", piece)
        self.log.configure(state="disabled")
        self.log.see("end")

    def log_line(self, text):
        self.write_log(("" if self.log.index("end-1c").endswith(".0") else "\n") + text + "\n")

    def run_task(self, *args, look=None):
        """Run `dofit args` into the log; `look` also gets each piece of output."""
        if self.task and self.task.running():
            messagebox.showinfo("Dofit", "Still busy with the last check; wait a moment.")
            return
        self.log_line(f"> dofit {' '.join(args)}")

        def done(code):
            self.ui(self.log_line, "" if code == 0 else f"(stopped with code {code})")

        def show(text):
            self.write_log(text)
            if look:
                look(text)
        self.task = Proc(args, lambda t: self.ui(show, t), done)

    def plan(self):
        spec = self.model_spec()
        if spec:
            seen, name = [], self.spec_name(spec)

            def look(text):
                seen.append(text)
                self.show_disk(name, disk_label("".join(seen)))
            self.run_task("plan", spec, *self._ctx_args(spec), look=look)

    def recommend(self):
        text = self.search_var.get().strip()
        self.run_task("recommend", *(["--search", text] if text else []))

    def spec_name(self, spec):
        """The chosen model's name as shown to the user."""
        sel = self.local_box.curselection()
        return (self.local_list[sel[0]][0].split("   (")[0]
                if self.source.get() == "local" and sel else model_label(spec))

    def start(self, ask=True):
        spec = self.model_spec()
        if not spec:
            return
        if self.server and self.server.running():
            if ask and not messagebox.askyesno("Dofit", "A model is already running. Stop it and start "
                                       "this one?"):
                return
            self.stopping = True
            self.server.stop()       # `dofit run` waits for the port to be free
        port = self.port_var.get().strip()
        if not port.isdigit():
            port = "8080"
        self.ready_port = None
        self.running_ctx = None
        self.running_spec = spec
        self.stopping = False
        self._out_tail = ""
        self.local_name = self.spec_name(spec)
        self.save_settings()
        small = helper_args(self.helper_var.get(), self.helper_list)
        self.log_line(" ".join([f"> dofit run {spec} --port {port}", *small]))
        self.show_disk("", "")
        self.show_progress("Starting ...", None, "Checking what fits on this PC")
        self.stop_btn.configure(state="normal")
        self.update_target()
        self.server_gen += 1
        gen = self.server_gen
        self.server = Proc(["run", spec, "--port", port, *self._ctx_args(spec), *small],
                           lambda t: self.ui(self._server_output, t, int(port), gen),
                           lambda code: self.ui(self._server_exit, code, gen))

    def _server_output(self, text, port, gen):
        self.write_log(text)
        if gen != self.server_gen:          # the model being replaced, still stopping
            return
        disk = disk_label(self._out_tail + text)
        if disk:
            self.show_disk(self.local_name, disk)
        self._out_tail = (self._out_tail + text)[-800:]
        m = re.search(r"context: (\d+) tokens", self._out_tail)
        if m and self.ready_port is None:
            self.running_ctx = int(m.group(1))
        if self.ready_port is None and "Ready in" in self._out_tail:
            self.ready_port = port
            self.status_var.set(f"Running on port {port}"
                                + (f", context {self.running_ctx} tokens" if self.running_ctx else ""))
            self.show_progress(None)
            self.model_ready("the helper model is not used" in self._out_tail)
        elif self.ready_port is None:
            step = progress_step(self._out_tail)
            if step:
                self.show_progress(*step)

    def show_disk(self, name, text):
        """The note under the status: this model is bigger than the memory ("" hides it)."""
        if text:
            self.disk_var.set(f"{name} runs partly from disk: {text}.")
            self.disk_note.pack(fill="x", side="bottom", pady=(2, 0))
        else:
            self.disk_note.pack_forget()

    def show_progress(self, title, pct=None, detail=""):
        """The bar under Start; pct None = busy without a known amount; title None hides it."""
        if title is None:
            self.progress.stop()
            self.progress.pack_forget()
            self.progress_text.pack_forget()
            return
        self.status_var.set(title)
        self.progress_var.set(detail)
        if not self.progress.winfo_ismapped():
            self.progress.pack(fill="x", pady=(4, 2))
            self.progress_text.pack(anchor="w")
        if pct is None:
            if str(self.progress.cget("mode")) != "indeterminate":
                self.progress.configure(mode="indeterminate")
                self.progress.start(15)
        else:
            if str(self.progress.cget("mode")) != "determinate":
                self.progress.stop()
                self.progress.configure(mode="determinate")
            self.progress["value"] = pct

    def model_ready(self, helper_off=False):
        """The model answers now: take the user to the chat in this window."""
        self.nb.select(self.local_tab)
        self.update_target()
        if self._hint:
            self._clear_chat()
        self.chat_write(f"✓ {self.local_name} is ready on this PC.\n", "ready")
        self.chat_write("Local models can be confidently wrong: check facts that matter.\n", "hint")
        if helper_off:
            self.chat_write("The helper model is not used: it does not match this model. Choose a "
                            "small model of the same family and version.\n", "hint")
        then, self._after_ready = self._after_ready, None
        if then:
            then()
            return
        self.chat_write("Type your message in the box below and press Enter.\n", "hint")
        self.input.focus_set()

    def _server_exit(self, code, gen):
        if gen != self.server_gen:
            return
        self.ready_port = None
        self._after_ready = None
        self.show_progress(None)
        if self.stopping or code == 0:
            self.show_disk("", "")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("No model running" if self.stopping or code == 0
                            else "Did not start: see the log")
        self.log_line("Model stopped.")
        self.update_target()

    def stop_server(self):
        if self.server:
            self.status_var.set("Stopping ...")
            self.stopping = True
            self.server.stop()

    # ------------------------------------------------------------- cloud AI --
    def provider(self):
        return cloud.PROVIDERS[self.provider_var.get()]

    def provider_changed(self, initial=False):
        name = self.provider_var.get()
        prov = self.provider()
        last = self.cfg.get("last", {})
        self.key_var.set(self.keys.get(name) or cloud.env_key(name))
        bases = self.cfg.get("bases", {})
        self.base_var.set(bases.get(name, prov["base"]))
        self.base_entry.configure(state="normal" if not prov["key_url"] else "readonly")
        self.key_link.configure(state="normal" if prov["key_url"] else "disabled")
        models = list(prov["models"])
        saved = self.cfg.get("models", {}).get(name)
        if saved and saved not in models:
            models.insert(0, saved)
        self.model_box.configure(values=models)
        self.model_var.set(saved or (models[0] if models else ""))
        envs = " or ".join(prov["env"])
        note = (f"Your messages are sent to {name.split(' (')[0]} over the internet and are "
                f"billed to this key.")
        if envs:
            note += f" The key can also come from the {envs} environment variable."
        if not prov["key_url"]:
            note = ("Any server that speaks the OpenAI chat API: Ollama "
                    "(http://localhost:11434/v1), LM Studio (http://localhost:1234/v1), Jan, "
                    "vLLM, or a cloud service. Leave the key empty if it needs none.")
        self.cloud_note.set(note)
        if not initial:
            self.update_target()

    def open_key_page(self):
        url = self.provider()["key_url"]
        if url:
            webbrowser.open(url)

    def refresh_models(self):
        prov = self.provider()
        key, base = self.key_var.get().strip(), self.base_var.get().strip()
        if prov["key_url"] and not key:
            messagebox.showinfo("Dofit", "Enter the API key first.")
            return
        self.model_box.configure(values=["loading ..."])

        def work():
            try:
                models, err = cloud.list_models(prov["kind"], base, key), None
            except Exception as e:
                models, err = [], e
            self.ui(self._show_models, models, err)
        self._bg(work)

    def _show_models(self, models, err):
        if err:
            self.model_box.configure(values=list(self.provider()["models"]))
            messagebox.showerror("Dofit", f"Could not list the models:\n{err}")
            return
        self.model_box.configure(values=models)
        if models and self.model_var.get() not in models:
            self.model_var.set(models[0])

    # ----------------------------------------------------------------- chat --
    def is_local(self):
        return self.nb.select() == str(self.local_tab)

    def target(self):
        """(kind, base, key, model, label) of what the chat talks to, or a reason it cannot."""
        if self.is_local():
            if not self.ready_port:
                return None, "Local AI: start a model first"
            base = f"http://127.0.0.1:{self.ready_port}/v1"
            return ("openai", base, "", "local",
                    f"{self.local_name} (this PC)" if self.local_name else "this PC"), None
        prov = self.provider()
        model = self.model_var.get().strip()
        label = f"{self.provider_var.get().split(' (')[0]} · {model or 'no model chosen'}"
        return (prov["kind"], self.base_var.get().strip(), self.key_var.get().strip(),
                model, label), None

    def update_target(self):
        t, why = self.target()
        self.target_var.set(f"Chatting with: {t[4]}" if t else why)

    def _enter(self, event):
        if event.state & 0x1:            # Shift: new line
            return None
        self.send()
        return "break"

    def chat_write(self, text, *tags):
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tags)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _clear_chat(self):
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self._hint = False

    def show_hint(self):
        self._clear_chat()
        self.chat_write(CHAT_HINT + "\n", "hint")
        self._hint = True

    def new_chat(self):
        if self.answering:
            return
        self.history = []
        if self.is_local() and self.ready_port:
            self._clear_chat()
            self.chat_write(f"✓ {self.local_name} is ready on this PC.\n", "ready")
            self.chat_write("Type your message in the box below and press Enter.\n", "hint")
        else:
            self.show_hint()

    def _placeholder_on(self):
        if not self.input.get("1.0", "end").strip():
            self.input.delete("1.0", "end")
            self.input.insert("1.0", INPUT_PLACEHOLDER, "placeholder")
            self._placeholder = True

    def _placeholder_off(self):
        if self._placeholder:
            self.input.delete("1.0", "end")
            self._placeholder = False

    def message_text(self):
        return "" if self._placeholder else self.input.get("1.0", "end").strip()

    def send(self):
        if self.answering:
            return
        text = self.message_text()
        if not text:
            self.input.focus_set()
            return
        t, why = self.target()
        if not t:
            messagebox.showinfo("Dofit", why + ".")
            return
        kind, base, key, model, label = t
        if not self.is_local() and self.provider()["key_url"] and not key:
            messagebox.showinfo("Dofit", "Enter your API key for this service.")
            return
        if not model:
            messagebox.showinfo("Dofit", "Choose a model.")
            return
        self.save_settings()
        self.input.delete("1.0", "end")
        if self._hint:
            self._clear_chat()
        self.history.append({"role": "user", "content": text})
        self.chat_write("You\n", "who", "you")
        self.chat_write(text + "\n")
        self.chat_write(f"{label}\n", "who")
        self.answering, self.stop_answer = True, False
        self.send_btn.configure(state="disabled")
        self.halt_btn.configure(state="normal")
        messages = list(self.history)
        system = self.system_var.get().strip()
        pack = self.kb_var.get()
        pack = "" if pack == NO_PACK else pack
        if pack and not self.is_local():
            # your documents are not sent to a cloud service
            self.chat_write(KB_LOCAL_ONLY + "\n", "hint")
            pack = ""

        info = {}

        def work():
            answer, err, last = [], None, None
            sys_text, hits = system, []
            try:
                if pack:
                    from . import kb
                    first = self.kb_session is None or self.kb_session.name != pack
                    if first:
                        self.ui(self.chat_write, f"(opening the knowledge pack {pack} ...)\n", "think")
                    s = self.knowledge(pack)
                    asked = [m.get("content", "") for m in messages if m.get("role") == "user"]
                    hits = s.passages(kb.search_question(asked or [text]))
                    if s.problem:
                        self.ui(self.chat_write, f"({s.problem})\n", "think")
                        s.problem = None
                    if hits:
                        sys_text = (system + "\n\n" if system else "") + kb.context_text(hits)
                for what, piece in cloud.stream_chat(kind, base, key, model, messages, sys_text,
                                                     stop=lambda: self.stop_answer, info=info):
                    if what == "text":
                        if last == "think":
                            self.ui(self.chat_write, "\n")
                        answer.append(piece)
                        self.ui(self.chat_write, piece)
                    else:
                        self.ui(self.chat_write, piece, "think")
                    last = what
            except Exception as e:
                err = e
            if hits and answer:
                from . import kb
                info["sources"] = kb.sources_text("".join(answer), hits)
            self.ui(self._answer_done, "".join(answer), err, info, text)
        self._bg(work)

    def _answer_done(self, answer, err, info=None, text=""):
        full = (not self.stop_answer and self.is_local()
                and (cloud.is_context_error(err) or (info or {}).get("finish") == "length"))
        if err:
            self.chat_write(f"\n[{err}]", "error")
        if self.stop_answer:
            self.chat_write(" [stopped]", "error")
        self.chat_write("\n")
        if (info or {}).get("sources"):
            self.chat_write(info["sources"].strip() + "\n", "hint")
        if answer and not full:
            self.history.append({"role": "assistant", "content": answer})
        else:                               # keep user/assistant turns alternating
            self.history.pop()
        self.answering = False
        self.send_btn.configure(state="normal")
        self.halt_btn.configure(state="disabled")
        self.input.focus_set()
        if full and not self._grow_context(lambda: self._send_again(text)):
            self.chat_write("The model ran out of room for this conversation. Choose a larger "
                            "Context under Local AI and press Start, or clear the chat.\n", "hint")

    def _grow_context(self, then):
        """A model this window started ran out of room: restart it with the next larger
        context and call then() when it is ready. False when that is not possible."""
        new = next_context(self.running_ctx or 0)
        if not (new and self.running_ctx and self.ready_port and self.server
                and self.server.running() and self.is_local()):
            return False
        if self.ctx_var.get().strip().isdigit():      # the user chose the context: keep it
            return False
        self.chat_write(f"The model ran out of room at {self.running_ctx} tokens. Restarting it "
                        f"with {new} tokens, then trying again ...\n", "hint")
        self.grown_ctx = (self.running_spec, new)     # this model only; the menu stays "auto"
        self._after_ready = then
        self.start(ask=False)
        return True

    def _send_again(self, text):
        self._placeholder_off()
        self.input.delete("1.0", "end")
        self.input.insert("1.0", text)
        self.send()

    def halt(self):
        self.stop_answer = True

    # ------------------------------------------------------------ test & fix --
    def _ask_unsandboxed(self):
        """From the worker thread: ask in the window whether to run code without a sandbox."""
        done, box = threading.Event(), {}

        def q():
            box["ok"] = messagebox.askyesno(
                "Dofit: run the AI's code?",
                "This system has no sandbox (only Linux with bubblewrap has one).\n\n"
                "The code the AI wrote would run as you, with access to your files and the "
                "network, in a temporary folder, for at most 30 seconds.\n\nRun it?",
                icon="warning", default="no")
            done.set()
        self.ui(q)
        done.wait()
        return box["ok"]

    def test_fix(self):
        """Treat the message as a Python coding task: write, run the tests, fix (codecheck)."""
        if self.answering:
            return
        task = self.message_text()
        if not task:
            messagebox.showinfo("Dofit", "Describe the code you need in the message box, "
                                         "then press Test & fix.")
            self.input.focus_set()
            return
        t, why = self.target()
        if not t:
            messagebox.showinfo("Dofit", why + ".")
            return
        kind, base, key, model, label = t
        if not model:
            messagebox.showinfo("Dofit", "Choose a model.")
            return
        from . import codecheck
        choice = self.lang_var.get()
        lang = (codecheck.guess_language(task) if choice == "Auto" else
                {v: k for k, v in codecheck.LANG_NAMES.items()}[choice])
        if codecheck.tool_for(lang) is None:
            messagebox.showinfo("Dofit", codecheck.missing_tool_message(lang))
            return
        self.save_settings()
        self.input.delete("1.0", "end")
        if self._hint:
            self._clear_chat()
        self.chat_write("You (Test & fix)\n", "who", "you")
        self.chat_write(task + "\n")
        self.chat_write(f"{label}, checked by Dofit ({codecheck.LANG_NAMES[lang]})\n", "who")
        self.answering, self.stop_answer = True, False
        for b in (self.send_btn, self.test_btn):
            b.configure(state="disabled")
        self.halt_btn.configure(state="normal")
        system = self.system_var.get().strip()
        answers = codecheck.ANSWERS if self.answers_var.get() else 1

        def work():
            rep, err = None, None
            try:
                chat = codecheck.chat_function(kind, base, key, model, system,
                                               stop=lambda: self.stop_answer)
                rep = codecheck.solve(task, chat, ask=self._ask_unsandboxed,
                                      log=lambda m: self.ui(self.chat_write, m + "\n", "think"),
                                      stop=lambda: self.stop_answer, lang=lang, candidates=answers)
            except Exception as e:
                err = e
            self.ui(self._test_done, task, rep, err)
        self._bg(work)

    def _test_done(self, task, rep, err):
        from . import codecheck
        if err:
            self.chat_write(f"[{err}]\n", "error")
        L = codecheck.LANGS[rep.get("lang", "python")] if rep else None
        if rep and rep["solution"]:
            self.chat_write(f"\n{L['sol']}\n", "who")
            self.chat_write(rep["solution"].rstrip() + "\n")
            if rep["tests"] and rep["tests_by"] == "AI":
                self.chat_write(f"\n{L['test']} (written by the AI)\n", "who")
                self.chat_write(rep["tests"].rstrip() + "\n")
            if not rep["ok"] and rep["output"]:
                self.chat_write("\nLast test run\n", "who")
                self.chat_write(rep["output"][-codecheck.OUTPUT_TAIL:].rstrip() + "\n", "think")
        if rep:
            self.chat_write("\n" + codecheck.report_text(rep) + "\n", "ready" if rep["ok"] else "error")
            if rep["solution"]:                     # follow-up questions can refer to it
                self.history += [{"role": "user", "content": task},
                                 {"role": "assistant", "content": f"```{L['fence']}\n" + rep["solution"] + "\n```"}]
        self.answering = False
        for b in (self.send_btn, self.test_btn):
            b.configure(state="normal")
        self.halt_btn.configure(state="disabled")
        self.input.focus_set()
        no_room = (rep and rep["note"] == codecheck.NO_ROOM) or cloud.is_context_error(err)
        if no_room and not self.stop_answer:
            self._grow_context(lambda: self._test_again(task))

    def _test_again(self, task):
        self._placeholder_off()
        self.input.delete("1.0", "end")
        self.input.insert("1.0", task)
        self.test_fix()

    # ---------------------------------------------------------------- about --
    def feedback(self):
        """A small menu: report a problem, suggest an idea, or ask / say thanks. Each opens a GitHub
        page in the browser; nothing is sent until the user presses Submit there."""
        m = tk.Menu(self.root, tearoff=0)
        for label, kind in (("Report a problem ...", "problem"), ("Suggest an idea ...", "idea"),
                            ("Ask a question or say how it works for you ...", "talk")):
            m.add_command(label=label, command=lambda k=kind: webbrowser.open(feedback_url(k)))
        b = self.feedback_btn
        try:
            m.tk_popup(b.winfo_rootx(), b.winfo_rooty() + b.winfo_height())
        finally:
            m.grab_release()

    def about(self):
        if getattr(self, "_about", None) and self._about.winfo_exists():
            self._about.lift()
            return
        win = self._about = tk.Toplevel(self.root)
        win.title("About Dofit")
        win.resizable(False, False)
        win.transient(self.root)
        f = ttk.Frame(win, padding=20)
        f.pack(fill="both", expand=True)
        icon = next((i for i in getattr(self.root, "_icons", []) if i.width() == 64), None)
        if icon:
            ttk.Label(f, image=icon).pack()
        ttk.Label(f, text="Dofit", font=("TkDefaultFont", 16, "bold")).pack(pady=(8, 0))
        ttk.Label(f, text=f"Version {__version__}", style="Hint.TLabel").pack()
        ttk.Label(f, text="Run big AI models on the computer you already have,\n"
                          "or chat with a cloud AI.", justify="center").pack(pady=10)
        ttk.Label(f, text=f"Made by {AUTHOR}").pack()
        link = ttk.Label(f, text=HOMEPAGE, foreground="#1a5fb4", cursor="hand2",
                         font=("TkDefaultFont", 10, "underline"))
        link.pack(pady=(2, 0))
        link.bind("<Button-1>", lambda e: webbrowser.open(HOMEPAGE))
        ttk.Label(f, text="Free and open source, MIT License", style="Hint.TLabel").pack(pady=(10, 0))
        ttk.Button(f, text="Close", command=win.destroy).pack(pady=(14, 0))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()                 # centre it on the main window
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 3
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------- settings --
    def save_settings(self):
        name = self.provider_var.get()
        key = self.key_var.get().strip()
        if self.remember_key.get() and key and key != cloud.env_key(name):
            self.keys[name] = key
        elif not self.remember_key.get():
            self.keys.pop(name, None)
        cfg = dict(self.cfg)
        cfg["keys"] = self.keys
        cfg.setdefault("models", {})[name] = self.model_var.get().strip()
        if not self.provider()["key_url"]:
            cfg.setdefault("bases", {})[name] = self.base_var.get().strip()
        cfg["last"] = {"tab": "local" if self.is_local() else "cloud", "provider": name,
                       "source": self.source.get(), "file": self.file_var.get().strip(),
                       "port": self.port_var.get().strip(), "system": self.system_var.get(),
                       "code_lang": self.lang_var.get(),
                       "code_answers": 3 if self.answers_var.get() else 1,
                       "knowledge": "" if self.kb_var.get() == NO_PACK else self.kb_var.get()}
        self.cfg = cfg
        try:
            cloud.save_config(cfg)
        except OSError as e:
            self.log_line(f"could not save settings: {e}")

    def close(self):
        if self.server and self.server.running():
            if not messagebox.askyesno("Dofit", "A model is running. Stop it and quit?"):
                return
            self.server.stop()
        if self.kb_task and self.kb_task.running():
            if not messagebox.askyesno("Dofit", "Dofit is still reading documents for a knowledge "
                                       "module. Stop it and quit? (What is read so far is kept; "
                                       "Add ... again finishes it.)"):
                return
            self.kb_task.stop()
        if self.task and self.task.running():
            self.task.stop()
        if self.kb_session:
            self.kb_session.close()
        self.save_settings()
        self.root.destroy()


def set_icon(root):
    """Dofit's icon on the window, the taskbar and Alt+Tab, in every size the system may ask for."""
    from .icon import PNG
    try:
        root._icons = [tk.PhotoImage(master=root, data=data, format="png")
                       for _, data in sorted(PNG.items(), reverse=True)]
        root.iconphoto(True, *root._icons)
    except tk.TclError:                        # a Tk without PNG support: keep its own icon
        pass


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="dofit gui", description="Open the Dofit window.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--shortcut", action="store_true",
                   help="add Dofit to the app menu (Linux: Show Apps) or the Start menu (Windows)")
    g.add_argument("--remove-shortcut", action="store_true", help="remove that shortcut")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.shortcut or a.remove_shortcut:
        from . import shortcut
        try:
            print(shortcut.add() if a.shortcut else shortcut.remove())
        except OSError as e:
            sys.exit(f"cannot {'add' if a.shortcut else 'remove'} the shortcut: {e}")
        return 0
    from .hardware import is_android
    if is_android():
        sys.exit("The Dofit window is for computers. On a phone, use `dofit run MODEL` and "
                 "chat in the phone's browser at the address it shows.")
    if tk is None:
        sys.exit("The window needs tkinter, which this Python lacks. On Debian/Ubuntu: "
                 "sudo apt install python3-tk; on Fedora: sudo dnf install python3-tkinter. "
                 "On Windows, reinstall Python from python.org with 'tcl/tk' ticked.")
    if IS_WINDOWS:
        try:                                   # sharp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
        try:                                   # taskbar: Dofit's icon, not Python's
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Dofit.Dofit")
        except (AttributeError, OSError):
            pass
    try:
        root = tk.Tk(className="dofit")     # window class "Dofit": the dock matches it to the launcher
    except tk.TclError as e:
        sys.exit(f"cannot open a window: {e} (no desktop session?)")
    set_icon(root)
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
