"""Give Jan (https://jan.ai) dofit's plan for its llama.cpp models.

  dofit jan                          # Jan's models, with the plan for each (changes nothing)
  dofit jan --apply MODEL [MODEL..]  # write the plan into those models' settings
  dofit jan --apply --all
  dofit jan --add FILE.gguf          # add a GGUF already on disk to Jan (no copy), then --apply
  dofit jan --undo MODEL             # put back the settings saved before --apply

Jan runs llama.cpp with fixed defaults: auto-fit off, all layers on the GPU, 512-token
batches, MTP off. A model bigger than the GPU then fails to load (measured 2026-12-04,
Jan 0.8.8, Qwen3.6-35B-A3B on 8 GB: cudaMalloc out of memory). This writes, per model,
what `dofit run` would use: GPU layers, MoE experts kept in RAM, batch size, KV cache
type, context and MTP. Jan reads these from <data>/llamacpp/models/<id>/model.yml.
Restart Jan afterwards so it rebuilds its engine settings.
"""
import argparse
import os
import re
import shutil
import sys

from . import hardware, planner
from .cli import app_header, gb
from .gguf_reader import read_gguf

MiB = 1024 ** 2
BACKUP = "model.yml.before-dofit"
OLD_BACKUP = "model.yml.before-modelfit"      # written before the rename (2026-12)
MTP_DRAFT_N_MAX = 3
# Jan's bundled llama.cpp is older than the one `run` plans for and needs more GPU memory
# while answering: Qwen3.6-35B-A3B + MTP on 8 GB (2026-12-04, Jan 0.8.8 / b11669) ran out of
# memory mid-request with dofit's usual 300 MiB margin (n-cpu-moe 30, peak 7833 of 7857 MiB)
# and peaked at 7133 MiB with 1024 (n-cpu-moe 32, 31.8 tok/s). 1024 is also llama.cpp's fit margin.
JAN_GPU_RESERVE_MIB = 1024
# Keys this writes; --undo restores the file as it was, so nothing else is touched.
KEYS = ("ctx_size", "n_gpu_layers", "n_cpu_moe", "ubatch_size", "batch_size", "flash_attn",
        "cache_type_k", "cache_type_v", "parallel", "mtp", "mtp_layers", "mtp_check_v",
        "spec_draft_n_max")


def data_folder():
    """Jan's default data folder on this OS (Jan lets users move it: use --jan-data)."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA", os.path.expanduser("~\\AppData\\Roaming"))
    elif sys.platform == "darwin":
        base = os.path.normpath(os.path.expanduser("~/Library/Application Support"))
    else:
        base = os.environ.get("XDG_DATA_HOME", os.path.normpath(os.path.expanduser("~/.local/share")))
    return os.path.join(base, "Jan", "data")


# ---------------------------------------------------------------- model.yml --
# Jan writes model.yml as flat `key: value` lines (plus a few lists). Only the top-level
# lines of the keys we own are replaced or added, so the rest stays byte for byte.

def _scalar(text):
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    if t in ("true", "false"):
        return t == "true"
    try:
        return int(t)
    except ValueError:
        try:
            return float(t)
        except ValueError:
            return t


def read_yml(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([A-Za-z_][\w]*):(.*)$", line.rstrip("\n"))
            if m and m.group(2).strip():
                out[m.group(1)] = _scalar(m.group(2))
    return out


def _yaml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"    # quoted: `on` must stay a string


def update_yml(text, changes):
    """Set (value) or remove (None) top-level keys in model.yml text."""
    lines = text.splitlines(keepends=True)
    done = set()
    out = []
    for line in lines:
        m = re.match(r"^([A-Za-z_][\w]*):", line)
        if m and m.group(1) in changes:
            key = m.group(1)
            done.add(key)
            if changes[key] is not None:
                out.append(f"{key}: {_yaml_value(changes[key])}\n")
            continue
        out.append(line)
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    for key, v in changes.items():
        if key not in done and v is not None:
            out.append(f"{key}: {_yaml_value(v)}\n")
    return "".join(out)


# --------------------------------------------------------------------- plan --

def jan_settings(plan, p, mtp):
    """model.yml values for a plan (None = remove the key, i.e. Jan's default)."""
    moe = plan.n_cpu_moe if p.is_moe else 0
    ub = plan.n_ubatch if plan.n_ubatch != planner.N_UBATCH else None
    kv = plan.kv_type if plan.kv_type != "f16" else None
    s = {
        "ctx_size": plan.n_ctx,
        "n_gpu_layers": plan.ngl,
        "n_cpu_moe": moe or None,
        "ubatch_size": ub,
        "batch_size": ub,
        "flash_attn": "on",
        "cache_type_k": kv,
        "cache_type_v": kv,
        "parallel": 1,              # the plan's memory is for one slot (llama.cpp's auto is 4)
        "mtp": bool(mtp),
        "spec_draft_n_max": MTP_DRAFT_N_MAX if mtp else None,
    }
    if mtp:   # Jan fills these in lazily; set them so MTP is on at the first load
        s["mtp_layers"] = p.n_nextn
        s["mtp_check_v"] = 1
    return s


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def plan_model(path, hw, ctx, kv, mtp_mode, reserve, current=None):
    """Profile, plan and MTP choice for one model. ctx None: the largest context that stays
    fast (planner.pick_context), or the app's `current` one if larger and it fits."""
    from .run import launch_plan, mtp_slows          # run imports cli/bench; keep `jan` light to import
    p = planner.profile(read_gguf(path))
    mtp = mtp_mode == "on" or (mtp_mode == "auto" and p.n_nextn > 0)
    _, plan = planner.pick_context(lambda n: launch_plan(p, hw, n, kv, mtp, reserve),
                                   p.n_ctx_train, want=ctx, current=current)
    if mtp and mtp_mode == "auto" and mtp_slows(p, plan):
        return (p, *plan_model(path, hw, ctx, kv, "off", reserve, current)[1:])
    return p, plan, mtp


# ------------------------------------------------------------------- models --

def jan_models(data):
    """(model id, model.yml path, GGUF path) for Jan's llama.cpp models."""
    root = os.path.join(data, "llamacpp", "models")
    out = []
    for d, _, files in os.walk(root):
        if "model.yml" not in files:
            continue
        yml = os.path.join(d, "model.yml")
        cfg = read_yml(yml)
        mp = str(cfg.get("model_path", ""))
        if not mp:
            continue
        gguf = mp if os.path.isabs(mp) else os.path.normpath(os.path.join(data, mp))
        mid = os.path.relpath(d, root).replace(os.sep, "/")
        out.append((mid, yml, gguf, cfg))
    return sorted(out)


def add_model(data, gguf_path):
    """Register a GGUF on disk the way Jan's Import does with a local file (no copy)."""
    gguf_path = os.path.abspath(gguf_path)
    model = read_gguf(gguf_path)
    mid = re.sub(r"[^A-Za-z0-9_.\-]", "-", os.path.splitext(os.path.basename(gguf_path))[0])
    d = os.path.join(data, "llamacpp", "models", mid)
    if os.path.exists(os.path.join(d, "model.yml")):
        raise FileExistsError(f"Jan already has a model called {mid}")
    if model.arch == "clip":
        raise ValueError("this is a vision projector (clip), not a chat model")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.yml"), "w", encoding="utf-8") as f:
        f.write(update_yml("", {
            "model_path": gguf_path,
            "name": mid,
            "size_bytes": os.path.getsize(gguf_path),
            "embedding": False,
        }))
    return mid


def write_settings(yml, new):
    """Write settings into a model.yml, keeping the first backup (for --undo)."""
    bak = os.path.join(os.path.dirname(yml), BACKUP)
    old_bak = os.path.join(os.path.dirname(yml), OLD_BACKUP)
    if os.path.exists(old_bak) and not os.path.exists(bak):
        os.replace(old_bak, bak)         # keep the oldest settings, under the new name
    if not os.path.exists(bak):
        shutil.copyfile(yml, bak)
    with open(yml, encoding="utf-8") as f:
        text = f.read()
    with open(yml, "w", encoding="utf-8") as f:
        f.write(update_yml(text, new))


def jan_running():
    import subprocess
    try:
        if sys.platform == "win32":
            out = subprocess.run(["tasklist"], capture_output=True, text=True).stdout
            return "Jan.exe" in out or "jan.exe" in out
        out = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True).stdout
        return any(n.strip() in ("Jan", "Jan-Desktop", "jan") for n in out.splitlines())
    except OSError:
        return False


def global_fit_on(data):
    import json
    try:
        with open(os.path.join(data, "llamacpp", "settings.json"), encoding="utf-8") as f:
            items = json.load(f)
        for s in items:
            if s.get("key") == "fit":
                return bool(s.get("controllerProps", {}).get("value"))
    except (OSError, ValueError, AttributeError):
        pass
    return False


# --------------------------------------------------------------------- main --

def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit jan", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("models", nargs="*", help="Jan model ids (as listed)")
    ap.add_argument("--apply", action="store_true", help="write the plan into model.yml")
    ap.add_argument("--all", action="store_true", help="with --apply: every chat model")
    ap.add_argument("--add", metavar="GGUF", help="add a GGUF file on disk to Jan (no copy)")
    ap.add_argument("--undo", action="store_true", help="restore the settings saved by --apply")
    ap.add_argument("--force", action="store_true",
                    help="write even when the GPU is busy (the plan then uses less GPU)")
    ap.add_argument("--ctx", type=int, help="context length (default: the largest up to 32768 that "
                                             "keeps 90%% of the speed)")
    ap.add_argument("--kv", choices=list(planner.KV_BYTES), help="force KV cache type")
    ap.add_argument("--mtp", choices=["auto", "on", "off"], default="auto",
                    help="speculative decoding with the model's MTP heads (auto: when present)")
    ap.add_argument("--vram-reserve", type=int, default=JAN_GPU_RESERVE_MIB, metavar="MB",
                    help="GPU memory to leave free (default %(default)s)")
    ap.add_argument("--jan-data", default=data_folder(), help="Jan's data folder (default %(default)s)")
    a = ap.parse_args(argv)

    data = a.jan_data
    listing = not (a.apply or a.undo or a.add)
    if not os.path.isdir(os.path.join(data, "llamacpp")):
        msg = (f"Jan: not installed (no data folder at {data}).\nInstall it from https://jan.ai "
               f"and start it once, or pass --jan-data FOLDER if you moved its data (Jan shows "
               f"the folder under Settings > General).")
        if listing:
            app_header()
            print("\n" + msg)
            return 0
        print(msg, file=sys.stderr)
        return 1

    if a.add:
        try:
            mid = add_model(data, a.add)
        except (OSError, ValueError) as e:
            print(f"cannot add {a.add}: {e}", file=sys.stderr)
            return 1
        print(f"added {mid} to Jan (the file stays where it is)")
        a.models.append(mid)
        a.apply = True

    models = [m for m in jan_models(data) if m[3].get("embedding") is not True]
    if not models:
        if listing:
            app_header()
        print(f"\nJan: installed ({data}), no llama.cpp chat models yet. Add a GGUF file you "
              f"have: dofit jan --add FILE.gguf")
        return 0
    known = {m[0] for m in models}
    for name in a.models:
        if name not in known:
            print(f"Jan has no model {name!r}. Its models: {', '.join(sorted(known))}",
                  file=sys.stderr)
            return 1
    chosen = [m for m in models if (a.all or m[0] in a.models)] if (a.apply or a.undo) else \
        [m for m in models if not a.models or m[0] in a.models]
    if (a.apply or a.undo) and not chosen:
        print("name the models to change, or --all", file=sys.stderr)
        return 1

    if a.undo:
        for mid, yml, _, _ in chosen:
            bak = os.path.join(os.path.dirname(yml), BACKUP)
            if not os.path.exists(bak):
                bak = os.path.join(os.path.dirname(yml), OLD_BACKUP)
            if os.path.exists(bak):
                shutil.copyfile(bak, yml)
                os.remove(bak)
                print(f"{mid}: settings restored")
            else:
                print(f"{mid}: nothing to undo")
        _restart_hint()
        return 0

    hw = app_header()
    print(f"\nJan: {len(models)} chat model{'s' if len(models) != 1 else ''} ({data})")
    total = sum(g.vram_total for g in hw.gpus)
    if hw.gpus and hw.vram_free < 0.6 * total:
        who = "Jan is running and may have a model loaded" if jan_running() else \
            "another program is using it (a model server?)"
        print(f"  WARNING: only {gb(hw.vram_free)} of {gb(total)} GPU memory is free: {who}. "
              f"The plan below is for that much; close it and run this again for the full GPU.")
        if a.apply:
            print("  Not writing anything while the GPU is busy (add --force to write anyway).")
            if not a.force:
                a.apply = False

    for mid, yml, gguf, cfg in chosen:
        if not os.path.exists(gguf):
            print(f"\n{mid}: model file missing ({gguf})")
            continue
        try:
            p, plan, mtp = plan_model(gguf, hw, a.ctx, a.kv,
                                      a.mtp, a.vram_reserve * MiB,
                                      current=_int(cfg.get("ctx_size")))
        except (OSError, ValueError, KeyError) as e:
            print(f"\n{mid}: cannot read {gguf}: {e}")
            continue
        new = jan_settings(plan, p, mtp)
        print(f"\n{mid}  ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
        print(f"  plan : {plan.strategy}" + (", MTP on" if mtp else ""))
        print(f"  context: {planner.context_line(plan.n_ctx, asked=bool(a.ctx))}")
        print(f"  speed: ~{plan.est_tok_s:.0f} tok/s, GPU {gb(plan.gpu_bytes)}, RAM {gb(plan.ram_bytes)}"
              + (" (+ disk)" if plan.disk_streaming else ""))
        jan_now = {k: cfg.get(k) for k in KEYS if k in cfg}
        print(f"  Jan now : {_fmt(jan_now) or 'defaults (fit off, all layers on GPU, batch 512, MTP off)'}")
        print(f"  dofit: {_fmt({k: v for k, v in new.items() if v is not None})}")
        if a.apply:
            write_settings(yml, new)
            print(f"  written to {yml} (old settings: {BACKUP})")
    if a.apply:
        if global_fit_on(data):
            print("\nNote: Jan's global 'Fit' setting is on, so Jan ignores the GPU-layer count "
                  "and lets llama.cpp choose. Turn it off in Settings > Model Providers > "
                  "Llama.cpp to use this plan.")
        _restart_hint()
    elif chosen:
        print("\nNothing changed. Add --apply and model names (or --all) to write these settings.")
    return 0


def _fmt(d):
    return ", ".join(f"{k}={v}" for k, v in d.items())


def _restart_hint():
    print("\nRestart Jan so it rebuilds its engine settings" +
          (" (it is running now)." if jan_running() else ".") +
          "\nIf you later change a model's context size in Jan (or Jan raises it for a long chat), "
          "run this again with Jan closed: the plan depends on it.")


if __name__ == "__main__":
    sys.exit(main())
