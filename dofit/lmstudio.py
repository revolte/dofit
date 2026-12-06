"""Give LM Studio (https://lmstudio.ai) dofit's plan for its llama.cpp models.

  dofit lmstudio                          # LM Studio's models, with the plan for each (changes nothing)
  dofit lmstudio --apply MODEL [MODEL..]  # write the plan into those models' load settings
  dofit lmstudio --apply --all
  dofit lmstudio --undo MODEL             # put back the settings saved before --apply

LM Studio (0.4.29) lets llama.cpp's fit place a model too big for the GPU, with 512-token
prompt batches, flash attention off and 4 parallel slots. Measured 2026-12-04 with
Qwen3.6-35B-A3B on an 8 GB GPU, A-B-B-A: 16-22 tok/s and long prompts read at ~350 tok/s;
with dofit's plan 30-32 tok/s and ~940 tok/s. The plan goes into LM Studio's per-model
load settings (the ones its model settings screen edits), so the app's own Load button and
`lms load` both use it. Eject and load the model again afterwards.
"""
import argparse
import json
import os
import shutil
import sys

from . import hardware, planner
from .cli import app_header, gb
from .jan import JAN_GPU_RESERVE_MIB, _int, plan_model

MiB = 1024 ** 2
BACKUP_SUFFIX = ".before-dofit"
NO_FILE = "dofit: there was no settings file before --apply\n"
# LM Studio's llama.cpp needs the same margin as Jan's: measured peak 6969 of 8188 MiB with
# n-cpu-moe 32 (1024 MiB reserve) while answering 5.6k-token prompts with MTP.
GPU_RESERVE_MIB = JAN_GPU_RESERVE_MIB
# Raw llama-server flags passed through LM Studio's "arguments override" (dofit's placement:
# the settings screen offers only a GPU ratio and a ratio of expert layers on the CPU).
# Flags that would clash with the plan are dropped from an existing override; others stay.
OUR_ARGS = ("--n-gpu-layers", "-ngl", "--gpu-layers", "--n-cpu-moe", "-ncmoe", "--cpu-moe",
            "-cmoe", "--fit", "-fit", "--ubatch-size", "-ub", "--batch-size", "-b",
            "--flash-attn", "-fa", "--ctx-size", "-c", "--parallel", "-np", "-ot",
            "--override-tensor")
EVAL_BATCH = 2048          # LM Studio's default logical batch


def lmstudio_home():
    return os.environ.get("LMSTUDIO_HOME") or os.path.join(os.path.expanduser("~"), ".lmstudio")


def models_folder(home):
    try:
        with open(os.path.join(home, "settings.json"), encoding="utf-8") as f:
            d = json.load(f).get("downloadsFolder")
        if d:
            return d
    except (OSError, ValueError, AttributeError):
        pass
    return os.path.join(home, "models")


def config_path(home, rel):
    return os.path.join(home, ".internal", "user-concrete-model-default-config",
                        *rel.split("/")) + ".json"


def lms_models(folder):
    """(publisher/repo/file.gguf, GGUF path) for chat models: skips vision projectors and
    the later parts of split models."""
    out = []
    for d, _, files in os.walk(folder, followlinks=True):
        for fn in files:
            low = fn.lower()
            if not low.endswith(".gguf") or "mmproj" in low:
                continue
            if "-of-" in low and "-00001-of-" not in low:
                continue
            path = os.path.join(d, fn)
            out.append((os.path.relpath(path, folder).replace(os.sep, "/"), path))
    return sorted(out)


def matches(rel, name):
    """A model is named by its path as listed, its file name, or publisher/repo."""
    name = name.strip("/")
    return name in (rel, rel.rsplit("/", 1)[-1], rel.rsplit("/", 1)[0])


# --------------------------------------------------------------------- plan --

def lms_fields(plan, p, mtp, old_override=None):
    """LM Studio load fields for a plan: {key: value}, None = remove (LM Studio's default)."""
    moe = plan.n_cpu_moe if p.is_moe else 0
    kv = plan.kv_type if plan.kv_type != "f16" else None
    args = [{"key": "--n-gpu-layers", "value": str(plan.ngl)}, {"key": "--fit", "value": "off"}]
    if moe:
        args.insert(1, {"key": "--n-cpu-moe", "value": str(moe)})
    old = old_override or {}
    keep = [a for a in old.get("overrideParameters", []) if a.get("key") not in OUR_ARGS]
    return {
        "llm.load.llama.autoFit": False,
        "llm.load.contextLength": plan.n_ctx,
        "llm.load.numParallelSessions": 1,       # the plan's memory is for one slot (LM Studio: 4)
        "llm.load.llama.flashAttention": True,
        "llm.load.llama.physicalBatchSize": plan.n_ubatch,
        "llm.load.llama.evalBatchSize": max(EVAL_BATCH, plan.n_ubatch),
        "llm.load.llama.kCacheQuantizationType": {"checked": True, "value": kv} if kv else None,
        "llm.load.llama.vCacheQuantizationType": {"checked": True, "value": kv} if kv else None,
        "llm.load.speculativeDecoding.draftMtp": bool(mtp) if p.n_nextn else None,
        "llm.load.llama.argumentsOverride": {
            "enabled": True,
            "disabledParameters": old.get("disabledParameters", []),
            "overrideParameters": keep + args,
            "excludeAllConfig": False,
        },
    }


def read_config(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_fields(cfg):
    return {f["key"]: f.get("value") for f in cfg.get("load", {}).get("fields", [])
            if isinstance(f, dict) and "key" in f}


def update_config(cfg, changes):
    """Set or remove load fields, keeping every other field and section as it was."""
    cfg = dict(cfg)
    cfg.setdefault("preset", "")
    cfg.setdefault("operation", {"fields": []})
    load = dict(cfg.get("load") or {})
    fields = [f for f in load.get("fields", []) if not (isinstance(f, dict) and f.get("key") in changes)]
    fields += [{"key": k, "value": v} for k, v in changes.items() if v is not None]
    load["fields"] = fields
    cfg["load"] = load
    return cfg


def write_config(path, cfg, new):
    """Write load fields into a model's settings file, keeping the first backup (for --undo)."""
    bak = path + BACKUP_SUFFIX
    if not os.path.exists(bak):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            shutil.copyfile(path, bak)
        else:
            with open(bak, "w", encoding="utf-8") as f:
                f.write(NO_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(update_config(cfg, new), f, indent=2)
    os.replace(tmp, path)


def lms_running():
    import subprocess
    try:
        if sys.platform == "win32":
            out = subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower()
            return "lm studio.exe" in out or "lm-studio.exe" in out
        out = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True).stdout
        return any(n.strip().lower() in ("lm-studio", "lm studio", "llmster") for n in out.splitlines())
    except OSError:
        return False


# --------------------------------------------------------------------- main --

def main(argv=None):
    home = lmstudio_home()
    ap = argparse.ArgumentParser(prog="dofit lmstudio", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("models", nargs="*", help="models as listed (path, file name or publisher/repo)")
    ap.add_argument("--apply", action="store_true", help="write the plan into the load settings")
    ap.add_argument("--all", action="store_true", help="with --apply/--undo: every model")
    ap.add_argument("--undo", action="store_true", help="restore the settings saved by --apply")
    ap.add_argument("--force", action="store_true",
                    help="write even when the GPU is busy (the plan then uses less GPU)")
    ap.add_argument("--ctx", type=int, help="context length (default: the largest up to 32768 that keeps 90%% of the speed)")
    ap.add_argument("--kv", choices=list(planner.KV_BYTES), help="force KV cache type")
    ap.add_argument("--mtp", choices=["auto", "on", "off"], default="auto",
                    help="speculative decoding with the model's MTP heads (auto: when present)")
    ap.add_argument("--vram-reserve", type=int, default=GPU_RESERVE_MIB, metavar="MB",
                    help="GPU memory to leave free (default %(default)s)")
    ap.add_argument("--lmstudio-home", default=home, help="LM Studio's folder (default %(default)s)")
    a = ap.parse_args(argv)

    home = a.lmstudio_home
    listing = not (a.apply or a.undo)
    if not os.path.isdir(os.path.join(home, ".internal")):
        msg = (f"LM Studio: not installed (no folder at {home}).\nInstall it from "
               f"https://lmstudio.ai and start it once, or pass --lmstudio-home FOLDER.")
        if listing:
            app_header()
            print("\n" + msg)
            return 0
        print(msg, file=sys.stderr)
        return 1
    folder = models_folder(home)
    models = lms_models(folder)
    if not models:
        if listing:
            app_header()
        print(f"\nLM Studio: installed, no GGUF models in {folder} yet. Download one in the "
              f"app, or add a file you have: lms import FILE.gguf --symbolic-link (no copy)")
        return 0
    for name in a.models:
        if not any(matches(rel, name) for rel, _ in models):
            print(f"LM Studio has no model {name!r}. Its models:\n  "
                  + "\n  ".join(rel for rel, _ in models), file=sys.stderr)
            return 1
    picked = [m for m in models if a.all or any(matches(m[0], n) for n in a.models)]
    chosen = picked if (a.apply or a.undo) else (picked if a.models else models)
    if (a.apply or a.undo) and not chosen:
        print("name the models to change, or --all", file=sys.stderr)
        return 1

    if a.undo:
        for rel, _ in chosen:
            path = config_path(home, rel)
            bak = path + BACKUP_SUFFIX
            if not os.path.exists(bak):
                print(f"{rel}: nothing to undo")
                continue
            with open(bak, encoding="utf-8") as f:
                had_none = f.read() == NO_FILE
            if had_none:
                if os.path.exists(path):
                    os.remove(path)
                os.remove(bak)
            else:
                os.replace(bak, path)
            print(f"{rel}: settings restored")
        _reload_hint()
        return 0

    hw = app_header()
    print(f"\nLM Studio: {len(models)} model{'s' if len(models) != 1 else ''} ({folder})")
    total = sum(g.vram_total for g in hw.gpus)
    if hw.gpus and hw.vram_free < 0.6 * total:
        print(f"  WARNING: only {gb(hw.vram_free)} of {gb(total)} GPU memory is free: a model is "
              f"probably loaded (eject it in LM Studio, or `lms unload --all`). The plan below "
              f"is for that much.")
        if a.apply and not a.force:
            print("  Not writing anything while the GPU is busy (add --force to write anyway).")
            a.apply = False

    for rel, gguf in chosen:
        path = config_path(home, rel)
        cfg = read_config(path)
        now = load_fields(cfg)
        try:
            p, plan, mtp = plan_model(gguf, hw, a.ctx,
                                      a.kv, a.mtp, a.vram_reserve * MiB,
                                      current=_int(now.get("llm.load.contextLength")))
        except (OSError, ValueError, KeyError) as e:
            print(f"\n{rel}: cannot read {gguf}: {e}")
            continue
        new = lms_fields(plan, p, mtp, now.get("llm.load.llama.argumentsOverride"))
        args = " ".join(f"{x['key']} {x['value']}" for x in
                        new["llm.load.llama.argumentsOverride"]["overrideParameters"])
        print(f"\n{rel}  ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
        print(f"  plan : {plan.strategy}" + (", MTP on" if mtp else ""))
        print(f"  context: {planner.context_line(plan.n_ctx, asked=bool(a.ctx))}")
        print(f"  speed: ~{plan.est_tok_s:.0f} tok/s, GPU {gb(plan.gpu_bytes)}, RAM {gb(plan.ram_bytes)}"
              + (" (+ disk)" if plan.disk_streaming else ""))
        print(f"  dofit: context {plan.n_ctx}, 1 slot, flash attention, batch {plan.n_ubatch}"
              + (f", KV {plan.kv_type}" if plan.kv_type != "f16" else "") + f", llama.cpp {args}")
        if a.apply:
            write_config(path, cfg, new)
            print(f"  written to {path}")
    if a.apply:
        _reload_hint()
    elif chosen:
        print("\nNothing changed. Add --apply and model names (or --all) to write these settings.")
    return 0


def _reload_hint():
    print("\nIn LM Studio, eject the model and load it again (or `lms unload --all`), so it "
          "loads with these settings.\nIf you change the model's context length in LM Studio, "
          "run this again: the plan depends on it.")


if __name__ == "__main__":
    sys.exit(main())
