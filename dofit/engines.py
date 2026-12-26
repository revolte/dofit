"""Inference engines dofit can launch, and their engine-specific flags.

Two llama-server flavours are supported:
  - llama.cpp            https://github.com/ggml-org/llama.cpp
  - ik_llama.cpp (ik)    https://github.com/ikawrakow/ik_llama.cpp  (faster CPU expert
                         maths: +75% prompt and +20% generation speed on a 6 GB GPU)

llama.cpp is the default. Measured 2026-11-30 (Qwen3.6-35B-A3B, RTX 4050 6 GB, 14 GB RAM),
translating a 20-page brochure: llama.cpp 475 s, llama.cpp+MTP 467 s, ik+MTP 474 s.
ik reads faster but, on hybrid models (Qwen3.5/3.6, Qwen3-Next), does not reuse the
cached prompt prefix between requests, so it re-reads shared instructions and whole chat
histories; that cancels its gain on real workloads. Use --engine ik for long one-shot
prompts. (On a 4-page sample ik+MTP was -30%, which did not hold on the full document.)

patches/ik_llama-divergence-checkpoint.patch fixes that: ik saves a context checkpoint
where a prompt diverges from the cached one, so later requests restore the shared prefix.
With it, back to back on the same brochure: llama.cpp+MTP 407 s, patched ik+MTP 377 s (-7%).
Stock ik builds do not have it, so llama.cpp stays the default.

Both speak the same OpenAI-compatible API, so everything above `run` is unchanged.
"""
import os
import shutil
import subprocess

IK_DIRS = ["~/ik_llama.cpp/build/bin", "~/llm-tools/ik_llama.cpp/build/bin"]
# build folders, and a release zip unpacked into ~/llama.cpp (Windows, macOS)
LLAMA_DIRS = ["~/llama.cpp/build/bin", "~/llm-tools/llama.cpp/build/bin", "~/llama.cpp"]
if os.environ.get("TERMUX_VERSION") and os.environ.get("PREFIX"):
    # Termux's package (pkg install llama-cpp), also when PATH does not include it
    LLAMA_DIRS.append(os.path.join(os.environ["PREFIX"], "bin"))
SERVER_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
_HELP = {}


def server_help(path):
    if path not in _HELP:
        try:
            _HELP[path] = subprocess.run([path, "--help"], capture_output=True, text=True,
                                         timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            _HELP[path] = ""
    return _HELP[path]


def kind_of(path):
    """'ik' or 'llama.cpp', from the server's own --help."""
    h = server_help(path)
    return "ik" if ("--no-fused-moe" in h or "-fmoe" in h) else "llama.cpp"


def _executable(p):
    p = os.path.normpath(os.path.expanduser(p))
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


def find_engines(explicit=None):
    """[(kind, path)] best first: llama.cpp, then ik_llama.cpp (see module notes)."""
    if explicit:
        p = _executable(explicit)
        return [(kind_of(p), p)] if p else []
    found = []
    for env, dirs in (("DOFIT_IK_SERVER", IK_DIRS), ("DOFIT_LLAMA_SERVER", LLAMA_DIRS)):
        old = env.replace("DOFIT_", "MODELFIT_")       # the name before the rename (2026-12)
        cands = [os.environ.get(env) or os.environ.get(old)] + [os.path.join(d, SERVER_EXE) for d in dirs]
        if env == "DOFIT_LLAMA_SERVER":
            cands.insert(1, shutil.which("llama-server"))
        for c in cands:
            p = c and _executable(c)
            if p and p not in [f[1] for f in found]:
                found.append((kind_of(p), p))
                break
    found.sort(key=lambda e: e[0] != "llama.cpp")
    return found


def supports_mtp(path):
    h = server_help(path)
    return "draft-mtp" in h or ("--spec-type" in h and "mtp" in h)


def supports_moe_cache(path):
    """llama.cpp's GPU cache of recently used MoE experts, with part of the misses computed on
    the CPU (build b12191 and later)."""
    h = server_help(path)
    return "--moe-cache-mib" in h and "--moe-cache-cpu-share" in h


def lazy_args(path, p, extra=()):
    """Flags that keep a big lookup table (Qwen4) on disk. Recent llama.cpp does this by default;
    spelled out so that another default cannot fill the memory the plan counts on. Nothing when
    the server does not know them or the user chose how the model is loaded."""
    if not p.lazy_bytes or "--lazy-mode" not in server_help(path):
        return []
    own = {x.split("=")[0] for x in extra}
    if own & {"--lazy-mode", "-lzm", "--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock"}:
        return []
    args = ["--load-mode", "mmap", "--lazy-mode", "on"]
    if not own & {"-ot", "--override-tensor"}:
        args += ["-ot", "per_layer_token_embd=CPU"]
    return args


def lazy_missing(path, p):
    """Why this server cannot leave the lookup table on disk ("" when it can, or has none)."""
    h = server_help(path)
    if not p.lazy_bytes or not h or "--lazy-mode" in h:
        return ""
    return ("this llama-server does not know --lazy-mode, so it may not load this model or may read "
            "its lookup table into memory: update llama.cpp")


def safety_args(path, extra=()):
    """Keep web pages from using the local server: llama-server allows every origin by
    default, so any site open in the browser could send it requests and read the answers.
    'localhost' allows only its own chat page. Not added when the user chose origins
    (`dofit run MODEL -- --cors-origins ...`) or when the server is too old to know it."""
    if "--cors-origins" in extra or "--cors-origins" not in server_help(path):
        return []
    return ["--cors-origins", "localhost"]


def engine_args(kind, path, plan, mtp):
    """Extra (args, env) for this engine on top of the plan's common flags."""
    args, env = [], {}
    h = server_help(path)
    if kind == "ik":
        args.append("--jinja")              # model's own chat template (honours enable_thinking)
        if plan.n_cpu_moe or plan.ram_bytes:
            # ik copies RAM-side weights into pinned memory by default: on a small-RAM
            # machine that is the whole model at once and the OOM killer stops it.
            env["GGML_CUDA_NO_PINNED"] = "1"
    elif "--fit" in h:
        args += ["--fit", "off"]           # dofit already decided the fit
    if mtp:
        args += (["--spec-type", "mtp:n_max=3"] if kind == "ik"
                 else ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    return args, env
