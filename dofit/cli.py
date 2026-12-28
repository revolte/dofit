"""dofit: figure out how to run a big GGUF model on the memory you have.

Usage:
  dofit plan  <model.gguf | ollama-name | hf:repo[:QUANT]> [--ctx N] [--ram GB --vram GB]
                                                            [--ram GB --phone]
  dofit ollama            # plan Ollama's models (--apply MODEL: tuned copy)
  dofit hw                # show detected hardware
  dofit probe             # measure this machine's speed (~70 s)
  dofit run <model>       # plan + launch llama-server in one command
  dofit recommend         # which Hugging Face models fit this machine
  dofit bench <model>     # predicted vs measured, for developers
  dofit jan               # use dofit's plan in the Jan app
  dofit lmstudio          # use dofit's plan in LM Studio
  dofit setup             # all of the above at once, after one yes
  dofit kb add <pack> <site|folder>   # answer from your own documents (`dofit kb --help`)
  dofit agent             # an assistant for your mail, the web and your files, on PC and phone
  dofit gui               # a window: local models, or Claude, ChatGPT, Gemini, ... with a key
"""
import argparse
import json
import os
import sys

from . import __version__, hardware, planner
from .gguf_reader import MissingPartError, read_gguf

GiB = 1024 ** 3
OLLAMA_DIRS = [os.path.normpath(os.path.expanduser("~/.ollama/models")), "/usr/share/ollama/.ollama/models",
               os.environ.get("OLLAMA_MODELS", "")]


def ollama_models():
    """Yield (name, gguf_blob_path) for installed Ollama models."""
    # Ollama 0.40 keeps manifests in manifests-v2/<host>/<ns>/<model>/<tag> (links into
    # blobs/); older versions in manifests/<host>/<ns>/<model>/<tag>. Same JSON in both.
    mdirs = [os.path.join(root, d) for root in filter(None, OLLAMA_DIRS)
             for d in ("manifests-v2", "manifests")]
    for mdir in mdirs:
        root = os.path.dirname(mdir)
        if not os.path.isdir(mdir):
            continue
        for dirpath, _, files in os.walk(mdir):
            for f in files:
                try:
                    with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                        manifest = json.load(fh)
                except (OSError, ValueError):
                    continue
                for layer in manifest.get("layers", []):
                    if layer.get("mediaType") == "application/vnd.ollama.image.model":
                        blob = os.path.join(root, "blobs", layer["digest"].replace(":", "-"))
                        rel = os.path.relpath(os.path.join(dirpath, f), mdir).split(os.sep)
                        yield f"{rel[-2]}:{rel[-1]}", blob


GGUF_CACHES = [os.environ.get("HF_HUB_CACHE") or os.path.join(
                   os.environ.get("HF_HOME", os.path.normpath(os.path.expanduser("~/.cache/huggingface"))), "hub"),
               os.environ.get("LLAMA_CACHE") or os.path.normpath(os.path.expanduser("~/.cache/llama.cpp")),
               os.path.normpath(os.path.expanduser("~/.cache/dofit/models"))]   # = hf.MODELS


def cached_gguf_models():
    """Yield (name, path) for GGUF files downloaded by Hugging Face tools, llama.cpp
    or dofit (`dofit run hf:...`). Shards other than the first are skipped."""
    for root in GGUF_CACHES:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root, followlinks=False):
            for f in files:
                if not f.endswith(".gguf") or "mmproj" in f.lower():
                    continue
                if "-of-" in f and "-00001-of-" not in f:
                    continue
                path = os.path.join(dirpath, f)
                if os.path.isfile(path):  # HF snapshots are symlinks into blobs/
                    yield f[:-5], path


def local_models():
    """All local GGUF models: Ollama, then the download caches."""
    yield from ollama_models()
    yield from cached_gguf_models()


def resolve(model_arg):
    if model_arg.startswith("hf:"):
        return model_arg
    if os.path.isfile(model_arg):
        return model_arg
    for name, path in local_models():
        if name == model_arg or name.split(":")[0] == model_arg:
            return path
    sys.exit(f"model not found: {model_arg} (give a .gguf path, an Ollama name, "
             f"or a Hugging Face model as hf:<repo>:<quant>)")


def hf_profile(spec):
    """Profile of a Hugging Face model (hf:<repo>[:<quant>]) read from its remote header:
    nothing is downloaded but the header (a few MB at most, cached)."""
    from . import hf
    try:
        variant = hf.find_variant(spec[3:])
        p, _ = hf.fetch_profile(variant)
    except (ValueError, OSError) as e:
        sys.exit(f"cannot use {spec}: {e}")
    return p, f"hf:{variant.repo}:{variant.quant}"


def gb(x):
    """Sizes in decimal GB (10^9 bytes), as Hugging Face, Ollama and LM Studio show them."""
    return f"{x / 1e9:.2f} GB"


def machine_warnings(hw, indent="  "):
    """Print what in the machine's current state makes models slower than planned."""
    state = hardware.machine_state(hw)
    msgs = hardware.speed_warnings(state)
    diff = hardware.state_differs(planner.CAL.get("state") or {}, state)
    if diff:
        msgs.append("speed estimates may be off: " + "; ".join(diff)
                    + " (run `dofit probe` again in the usual state)")
    for m in msgs:
        print(f"{indent}WARNING: {m}")
    return msgs


def app_header():
    """The same start for `dofit ollama`, `dofit jan` and `dofit lmstudio`: this machine,
    its speed calibration and anything slowing it down. Returns the hardware."""
    hw = hardware.detect()
    planner.load_calibration(hardware.machine_id(hw), hw)
    show_hw(hw)
    print(f"Speed calibration: {planner.CAL['source']}"
          + ("" if planner.CAL["source"].startswith("probe") else "  (run `dofit probe` for this machine)"))
    return hw


def show_phone(ph, hw):
    """The Android part of `dofit hw` (Termux)."""
    android = f", Android {ph.android}" if ph.android else ""
    print(f"Phone: {ph.device}{android}" + (f" | chip: {ph.soc}" if ph.soc else ""))
    if getattr(hw, "manual", False):
        print(f"RAM: {gb(hw.ram_total)} total, about {gb(hw.ram_available)} for a model "
              f"({gb(planner.ram_reserve(hw))} kept free) | CPU threads: {hw.cpu_threads}")
        return
    cores = f"{ph.big_cores} big" + (f" + {ph.little_cores} small (not used)"
                                     if ph.little_cores else "")
    more = (f", about {gb(hw.ram_available)} for a model once Android closes background apps"
            if hw.ram_available > ph.ram_free_now else "")
    print(f"RAM: {gb(hw.ram_total)} total, {gb(ph.ram_free_now)} free now{more} "
          f"({gb(planner.ram_reserve(hw))} kept free) | CPU cores: {cores}, "
          f"{hw.cpu_threads} threads")
    gpu = ph.gpu or "not identified"
    if ph.backends:
        print(f"GPU: {gpu}, shares the phone's memory. llama.cpp GPU support installed "
              f"({', '.join(ph.backends)}): plans use the CPU, which is as fast for writing "
              f"answers; to try the GPU add `-- -ngl 99` to `dofit run`")
    else:
        print(f"GPU: {gpu}, shares the phone's memory (plans use the CPU)")


def show_hw(hw, warn=True):
    if getattr(hw, "phone", None):
        show_phone(hw.phone, hw)
        return
    print(f"RAM: {gb(hw.ram_total)} total, {gb(hw.ram_available)} available | "
          f"CPU threads: {hw.cpu_threads}")
    for g in hw.gpus or []:
        print(f"GPU: {g.name} ({g.backend}) {gb(g.vram_free)} free / {gb(g.vram_total)}")
    if not hw.gpus:
        print("GPU: none detected (CPU-only plan)")
    if warn and not getattr(hw, "manual", False):
        machine_warnings(hw, indent="")


def show_plan(path, hw, ctx, kv, label=None, p=None):
    if p is None:
        p = planner.profile(read_gguf(path))
    best, _ = planner.make_plan(p, hw, n_ctx=ctx, kv_type=kv)
    if p.is_moe and hw.gpus and not getattr(hw, "manual", False):    # as `run` would start it
        from . import engines
        from .run import with_moe_cache
        found = engines.find_engines()
        if found:
            best = with_moe_cache(p, hw, best, *found[0], None, asked=False)
    moe = f", MoE {p.n_expert_used}/{p.n_expert} experts" if p.is_moe else ""
    print(f"\n=== {label or p.name}  [{p.arch}, {p.n_params_b:.1f}B params, "
          f"{p.quant}, {gb(p.total_bytes)}{moe}]")
    print(f"  strategy : {best.strategy}")
    print(f"  context  : {best.n_ctx} tokens, KV cache {best.kv_type}")
    ws = best.breakdown.get("ram_working_set", best.ram_bytes)
    ram = gb(best.ram_bytes) if ws >= best.ram_bytes else (
        f"{gb(ws)} working set ({gb(best.ram_bytes)} mapped from disk)")
    print(f"  GPU use  : {gb(best.gpu_bytes)}   RAM use: {ram}")
    if planner.disk_line(p, best):
        print(f"  disk     : {planner.disk_line(p, best)}")
    if planner.table_line(p):
        print(f"  table    : {planner.table_line(p)}")
    lo, hi = planner.speed_range(best)
    print(f"  speed    : ~{best.est_tok_s:.1f} tok/s at chat start (likely {lo:.0f}-{hi:.0f}), "
          f"~{best.est_tok_s_long:.1f} tok/s at {planner.DEPTH_LONG // 1024}k context")
    from . import history
    if history.measured_line(p, hw, best):
        print(f"  measured : {history.measured_line(p, hw, best)}")
    if hw.gpus:
        mc = planner.max_context(p, hw)
        print(f"  max ctx fully on GPU (q8_0 KV): {mc or 'does not fit'}")
    for n in best.notes:
        print(f"  note     : {n}")
    if path.startswith("hf:"):
        print(f"  run      : dofit run {path}   (downloads {gb(p.total_bytes)}, then starts it)")
    else:
        more = ""
        if p.lazy_bytes:
            from . import engines
            found = engines.find_engines()
            more = " ".join([""] + engines.lazy_args(found[0][1], p)) if found else ""
        print(f"  run      : {best.llama_args(path, hw.cpu_threads)}{more}")


SUBTOOLS = {"probe": "probe", "recommend": "recommend", "run": "run", "bench": "bench", "jan": "jan", "ollama": "ollama",
            "lmstudio": "lmstudio", "setup": "setup", "gui": "gui", "code": "codecheck", "share": "share",
            "kb": "kb", "agent": "agent"}
HELP = {"plan": "show the best way to run one model on this (or another) machine",
        "ollama": "plan Ollama's models; --apply MODEL gives Ollama a tuned copy",
        "hw": "show detected hardware",
        "run": "plan and start a model with llama-server (local file, Ollama, or hf:repo:quant)",
        "recommend": "rank Hugging Face models that fit this machine",
        "probe": "measure this machine's speed once (~70 s) for better estimates",
        "bench": "measure a plan against llama-server (for developers)",
        "share": "share this machine's measured speeds on GitHub, so estimates improve (shows all first)",
        "jan": "write dofit's plan into the Jan app's model settings (jan.ai)",
        "lmstudio": "write dofit's plan into LM Studio's model load settings (lmstudio.ai)",
        "setup": "tune every model in Jan, Ollama and LM Studio at once",
        "gui": "open the Dofit window: run a local model or chat with a cloud AI",
        "kb": "knowledge packs: answer from your own documents and websites, with sources",
        "agent": "a local assistant: mail, the web, files and knowledge packs, on this PC and your phone",
        "code": "the AI writes code (Python, JavaScript, C, C++) and tests, Dofit runs them and has the AI fix failures"}


def migrate_old_dirs():
    """Before the rename (2026-12) settings lived in ~/.config/modelfit and caches in
    ~/.cache/modelfit. Move only our own files: pdftranslate looks for its old files
    (glossary, memory, fonts) in the same folders. Returns the moved paths."""
    import shutil
    home = os.path.expanduser("~")
    moves = [(os.path.join(home, ".config", "modelfit", "calibration.json"),
              os.path.join(home, ".config", "dofit", "calibration.json"))]
    moves += [(os.path.join(home, ".cache", "modelfit", n), os.path.join(home, ".cache", "dofit", n))
              for n in ("hf", "llama-server.log", "bench.jsonl")]
    moved = []
    for old, new in moves:
        if os.path.exists(old) and not os.path.exists(new):
            os.makedirs(os.path.dirname(new), exist_ok=True)
            shutil.move(old, new)
            moved.append(new)
    for d in (os.path.join(home, ".config", "modelfit"), os.path.join(home, ".cache", "modelfit")):
        try:
            os.rmdir(d)                       # only if now empty
        except OSError:
            pass
    return moved


def _safe_console():
    """Windows consoles and redirected output may use a code page without é, →, ...:
    print a replacement character rather than crash."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv=None):
    try:
        return _main(argv)
    except MissingPartError as e:     # a message, not a traceback
        print(f"dofit: {e}", file=sys.stderr)
        return 1


def _main(argv=None):
    _safe_console()
    for path in migrate_old_dirs():
        print(f"moved from the old modelfit folder: {path}", file=sys.stderr)
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] and argv[0] in SUBTOOLS:
        import importlib
        mod = importlib.import_module(f".{SUBTOOLS[argv[0]]}", __package__)
        return mod.main(argv[1:])
    ap = argparse.ArgumentParser(
        prog="dofit", description="Run big GGUF models on the memory you have.",
        epilog="Run `dofit <command> --help` for a command's options.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"dofit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    for name in ("plan",):
        sp = sub.add_parser(name, help=HELP[name])
        sp.add_argument("model", help="GGUF path, Ollama model name, or hf:<repo>[:<quant>]")
        sp.add_argument("--ctx", type=int, default=None, help="desired context length")
        sp.add_argument("--kv", choices=list(planner.KV_BYTES), default=None)
        sp.add_argument("--ram", type=float, help="plan for a machine with this RAM (GB)")
        sp.add_argument("--vram", type=float, default=0.0, help="...and this VRAM (GB)")
        sp.add_argument("--phone", action="store_true", help="with --ram: an Android phone")
    sub.add_parser("hw", help=HELP["hw"])
    for name in SUBTOOLS:
        sub.add_parser(name, help=HELP[name], add_help=False)
    a = ap.parse_args(argv)

    if a.cmd == "hw":
        hw = hardware.detect()
        planner.load_calibration(hardware.machine_id(hw), hw)
        show_hw(hw)
        return 0
    path = resolve(a.model)
    p = None
    if path.startswith("hf:"):
        p, path = hf_profile(path)
    if a.ram:
        hw = hardware.manual(a.ram, a.vram, phone=a.phone)
        planner.use_defaults(hw)
    else:
        hw = hardware.detect()
        planner.load_calibration(hardware.machine_id(hw), hw)
    show_hw(hw)
    print(f"Speed calibration: {planner.CAL['source']}"
          + ("" if planner.CAL["source"].startswith("probe") or a.ram
             else "  (run `dofit probe` for this machine)"))
    show_plan(path, hw, a.ctx, a.kv, p=p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
