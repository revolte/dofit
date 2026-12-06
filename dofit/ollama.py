"""Plan Ollama's models, and give Ollama a tuned copy of a model.

  dofit ollama                        # plan every installed Ollama model (changes nothing)
  dofit ollama --apply MODEL [--ctx N]  # create MODEL's tuned copy, e.g. qwen3:8b -> qwen3:8b-dofit
  dofit ollama --undo MODEL           # delete the tuned copy again

Ollama (0.40) runs llama.cpp and lets llama.cpp's fit place the model, which works well.
Two defaults hold big models back (measured 2026-12-04, Ollama 0.40.21, Qwen3.6-35B-A3B on
an 8 GB GPU): the context is 4096 tokens, so a ~5,000-token document is refused, and prompts
are read in 512-token batches, 2.35x slower than with 2048 when MoE experts sit in RAM.
The tuned copy sets num_ctx and num_batch. It shares the original's model file (no extra
disk space) and the original stays as it was. MTP cannot be turned on per model in Ollama.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from . import hardware, planner
from .gguf_reader import read_gguf

MiB = 1024 ** 2
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not HOST.startswith("http"):
    HOST = "http://" + HOST
FIT_RESERVE_MIB = 1024       # Ollama lets llama.cpp's fit keep this much GPU memory free
MAX_AUTO_CTX = planner.MAX_AUTO_CTX
MOE_BATCH = 2048


def api(path, body=None, method=None, timeout=600):
    req = urllib.request.Request(HOST + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode()
    return json.loads(text.strip().splitlines()[-1]) if text.strip() else {}


def installed():
    """The Ollama command, or a folder of Ollama models, exists on this computer."""
    import shutil
    from .cli import OLLAMA_DIRS
    return bool(shutil.which("ollama")) or any(d and os.path.isdir(d) for d in OLLAMA_DIRS)


def copy_name(name):
    """qwen3:8b -> qwen3:8b-dofit; qwen36 / qwen36:latest -> qwen36:dofit."""
    base, _, tag = name.partition(":")
    return f"{base}:dofit" if tag in ("", "latest") else f"{base}:{tag}-dofit"


def model_file(show):
    """The GGUF behind an Ollama model, from /api/show's Modelfile (FROM <blob>)."""
    for line in show.get("modelfile", "").splitlines():
        if line.startswith("FROM "):
            path = line[5:].strip()
            if os.path.isfile(path):
                return path
    return None


def choose_context(p, hw, reserve, want=None):
    """The context to set: `want`, else planner.pick_context's choice."""
    def plan(n):
        best, _ = planner.make_plan(p, hw, n_ctx=n, vram_reserve=reserve)
        return best
    return planner.pick_context(plan, p.n_ctx_train, want)


def settings_for(p, plan, n_ctx):
    params = {"num_ctx": n_ctx}
    # Ollama's fit keeps a MoE model's experts in RAM whenever the model is bigger than the
    # GPU, whatever dofit's own placement would be: then the bigger batch pays off.
    if p.is_moe and (plan.n_cpu_moe > 0 or plan.ngl < p.n_slots):
        params["num_batch"] = MOE_BATCH
    return params


def plan_copy(path, hw, ctx=None):
    """(profile, context, plan, parameters) for the tuned copy of the model in `path`."""
    p = planner.profile(read_gguf(path))
    n_ctx, plan = choose_context(p, hw, FIT_RESERVE_MIB * MiB, ctx)
    return p, n_ctx, plan, settings_for(p, plan, n_ctx)


def create_copy(model, params):
    """Create (or update) MODEL's tuned copy; it shares the model file."""
    api("/api/create", {"model": copy_name(model), "from": model, "parameters": params,
                        "stream": False})


def is_copy(name):
    base, _, tag = name.partition(":")
    return tag == "dofit" or tag.endswith("-dofit")


def copy_params(name):
    """The parameters an existing copy has ({} if there is none)."""
    try:
        text = api("/api/show", {"model": name}).get("parameters", "")
    except (urllib.error.URLError, OSError):
        return {}
    out = {}
    for line in text.splitlines():
        k, _, v = line.strip().partition(" ")
        if k in ("num_ctx", "num_batch"):
            try:
                out[k] = int(v.strip())
            except ValueError:
                pass
    return out


def running():
    try:
        api("/api/version", timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False


def main(argv=None):
    from .cli import app_header, gb, ollama_models, show_hw, show_plan
    ap = argparse.ArgumentParser(prog="dofit ollama", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("model", nargs="?", help="Ollama model name, e.g. qwen3:8b")
    ap.add_argument("--apply", action="store_true", help="create the tuned copy MODEL-dofit")
    ap.add_argument("--undo", action="store_true", help="delete the tuned copy")
    ap.add_argument("--ctx", type=int, help="context length (default: largest that stays fast, "
                                             f"up to {MAX_AUTO_CTX})")
    ap.add_argument("--kv", choices=list(planner.KV_BYTES), default=None,
                    help="(listing only) KV cache type to plan with")
    ap.add_argument("--ram", type=float, help="(listing only) plan for a machine with this RAM (GB)")
    ap.add_argument("--vram", type=float, default=0.0, help="(listing only) ...and this VRAM (GB)")
    a = ap.parse_args(argv)

    if not (a.apply or a.undo):        # the original `dofit ollama`: plans, no changes
        if a.ram:
            hw = hardware.manual(a.ram, a.vram)
            show_hw(hw)
        else:
            hw = app_header()
        everything = sorted(set(ollama_models()))
        found = [m for m in everything if not a.model or a.model in (m[0], m[0].split(":")[0])]
        if not installed():
            print("\nOllama: not installed (no `ollama` command or model folder found).\n"
                  "Install it from https://ollama.com, or set OLLAMA_MODELS if its models are "
                  "elsewhere.")
            return 0
        if not everything:
            print("\nOllama: installed, no models yet. Download one: ollama pull qwen3:8b")
            return 0
        print(f"\nOllama: {len(everything)} model{'s' if len(everything) != 1 else ''}")
        if a.model and not found:
            print(f"Ollama has no model {a.model}. Its models: "
                  + ", ".join(n for n, _ in everything))
            return 1
        for name, blob in found:
            show_plan(blob, hw, a.ctx, a.kv, label=name)
        print("\nTo give Ollama a tuned copy of one: dofit ollama --apply MODEL")
        return 0

    if not a.model:
        print("name the Ollama model, e.g. dofit ollama --apply qwen3:8b", file=sys.stderr)
        return 1
    try:
        api("/api/version")
    except (urllib.error.URLError, OSError):
        print(f"Ollama is not running at {HOST}. Start it (`ollama serve`, or open the Ollama "
              f"app) and try again.", file=sys.stderr)
        return 1
    target = copy_name(a.model)

    if a.undo:
        try:
            api("/api/delete", {"model": target}, method="DELETE")
            print(f"deleted {target} (the original {a.model} is unchanged)")
        except urllib.error.HTTPError as e:
            print(f"{target} not found ({e.code})", file=sys.stderr)
            return 1
        return 0

    try:
        show = api("/api/show", {"model": a.model})
    except urllib.error.HTTPError:
        names = [m["name"] for m in api("/api/tags").get("models", [])]
        print(f"Ollama has no model {a.model}. Its models: {', '.join(names) or 'none'}",
              file=sys.stderr)
        return 1
    path = model_file(show)
    if not path:
        print(f"cannot find the model file of {a.model} on this computer", file=sys.stderr)
        return 1

    hw = hardware.detect()
    planner.load_calibration(hardware.machine_id(hw), hw)
    total = sum(g.vram_total for g in hw.gpus)
    if hw.gpus and hw.vram_free < 0.6 * total:
        print(f"Only {gb(hw.vram_free)} of {gb(total)} GPU memory is free: a model is loaded "
              f"(in Ollama?). Stop it first (`ollama stop {a.model}`) so the plan sees the whole "
              f"GPU, then run this again.", file=sys.stderr)
        return 1
    p, n_ctx, plan, params = plan_copy(path, hw, a.ctx)
    print(f"{a.model}  ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
    print(f"  expected : ~{plan.est_tok_s:.0f} tok/s at the start of a chat "
          f"(Ollama places the model itself, with llama.cpp's fit)")
    print(f"  settings : " + ", ".join(f"{k} {v}" for k, v in params.items())
          + f"   (Ollama's defaults: num_ctx 4096 on most GPUs, num_batch 512)")
    try:
        create_copy(a.model, params)
    except urllib.error.HTTPError as e:
        print(f"Ollama refused to create {target}: {e.read().decode()[:300]}", file=sys.stderr)
        return 1
    print(f"\ncreated {target}: use it like any Ollama model (`ollama run {target}`).")
    print(f"It shares {a.model}'s model file, so it takes no extra disk space; "
          f"`dofit ollama --undo {a.model}` deletes it.")
    if p.n_nextn > 0:
        print("This model has MTP heads: Ollama cannot turn MTP on per model; `dofit run` "
              "or `dofit jan` use them (+15-20% speed measured).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
