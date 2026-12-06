"""Tune every model in the apps you have: Jan, Ollama and LM Studio, in one go.

  dofit setup              # find the apps, show the changes, apply them after one "yes"
  dofit setup --yes        # apply without asking
  dofit setup --undo       # put back everything dofit changed in these apps

For each model it uses the same plan as `dofit jan`, `dofit ollama --apply` and
`dofit lmstudio`: GPU layers, MoE experts in RAM, batch size, MTP, and the largest context
that keeps 90% of the speed. Backups are kept; Ollama gets a tuned copy (MODEL:dofit) and
its originals stay as they are.
"""
import argparse
import os
import sys

from . import jan, lmstudio, ollama, planner

MiB = 1024 ** 2


class Change:
    def __init__(self, app, model, summary, apply, done=False, note=""):
        self.app, self.model, self.summary, self.apply, self.done, self.note = \
            app, model, summary, apply, done, note


def _summary(plan, extra="", placement=None):
    s = f"context {plan.n_ctx}, {placement or plan.strategy}"
    if extra:
        s += f", {extra}"
    return s + f", ~{plan.est_tok_s:.0f} tok/s" + (" (reads part from disk)" if plan.disk_streaming else "")


# ---------------------------------------------------------------- per app --

def jan_changes(hw, ctx):
    data = jan.data_folder()
    if not os.path.isdir(os.path.join(data, "llamacpp")):
        return None, "not installed"
    out = []
    for mid, yml, gguf, cfg in jan.jan_models(data):
        if cfg.get("embedding") is True:
            continue
        if not os.path.exists(gguf):
            out.append(Change("Jan", mid, f"model file missing ({gguf})", None))
            continue
        try:
            p, plan, mtp = jan.plan_model(gguf, hw, ctx, None, "auto",
                                          jan.JAN_GPU_RESERVE_MIB * MiB,
                                          current=jan._int(cfg.get("ctx_size")))
        except (OSError, ValueError, KeyError) as e:
            out.append(Change("Jan", mid, f"cannot read the model file: {e}", None))
            continue
        new = jan.jan_settings(plan, p, mtp)
        done = all(cfg.get(k) == v for k, v in new.items() if v is not None) and \
            not any(k in cfg for k, v in new.items() if v is None)
        out.append(Change("Jan", mid, _summary(plan, "MTP on" if mtp else ""),
                          lambda yml=yml, new=new: jan.write_settings(yml, new), done))
    return out, data


def lmstudio_changes(hw, ctx):
    home = lmstudio.lmstudio_home()
    if not os.path.isdir(os.path.join(home, ".internal")):
        return None, "not installed"
    out = []
    for rel, gguf in lmstudio.lms_models(lmstudio.models_folder(home)):
        path = lmstudio.config_path(home, rel)
        cfg = lmstudio.read_config(path)
        now = lmstudio.load_fields(cfg)
        try:
            p, plan, mtp = jan.plan_model(gguf, hw, ctx, None, "auto",
                                          lmstudio.GPU_RESERVE_MIB * MiB,
                                          current=jan._int(now.get("llm.load.contextLength")))
        except (OSError, ValueError, KeyError) as e:
            out.append(Change("LM Studio", rel, f"cannot read the model file: {e}", None))
            continue
        new = lmstudio.lms_fields(plan, p, mtp, now.get("llm.load.llama.argumentsOverride"))
        done = all(now.get(k) == v for k, v in new.items() if v is not None)
        out.append(Change("LM Studio", rel, _summary(plan, "MTP on" if mtp else ""),
                          lambda path=path, cfg=cfg, new=new: lmstudio.write_config(path, cfg, new),
                          done))
    return out, home


def ollama_changes(hw, ctx):
    if not ollama.installed():
        return None, "not installed"
    if not ollama.running():
        return None, ("installed but not running: start it (open the Ollama app, or "
                      "`ollama serve`) and run `dofit setup` again to include it")
    out = []
    for m in ollama.api("/api/tags").get("models", []):
        name = m.get("name") or m.get("model")
        if not name or ollama.is_copy(name):
            continue
        try:
            show = ollama.api("/api/show", {"model": name})
        except (OSError, ValueError):
            continue
        caps = show.get("capabilities")
        if caps is not None and "completion" not in caps:
            continue                                    # embedding models
        path = ollama.model_file(show)
        if not path:
            out.append(Change("Ollama", name, "model file not found on this computer", None))
            continue
        try:
            p, n_ctx, plan, params = ollama.plan_copy(path, hw, ctx)
        except (OSError, ValueError, KeyError) as e:
            out.append(Change("Ollama", name, f"cannot read the model file: {e}", None))
            continue
        target = ollama.copy_name(name)
        done = ollama.copy_params(target) == params
        extra = f"batch {params['num_batch']}" if "num_batch" in params else ""
        out.append(Change("Ollama", name, f"copy {target}: "
                          + _summary(plan, extra, placement="placed by Ollama"),
                          lambda name=name, params=params: ollama.create_copy(name, params), done))
    return out, ollama.HOST


# ------------------------------------------------------------------- main --

def undo():
    print("Jan:")
    jan.main(["--undo", "--all"]) if os.path.isdir(os.path.join(jan.data_folder(), "llamacpp")) \
        else print("  not installed")
    print("\nLM Studio:")
    lmstudio.main(["--undo", "--all"]) if os.path.isdir(
        os.path.join(lmstudio.lmstudio_home(), ".internal")) else print("  not installed")
    print("\nOllama:")
    if not ollama.running():
        print("  not running (start it to delete the tuned copies)")
        return 0
    names = [m.get("name") for m in ollama.api("/api/tags").get("models", [])]
    copies = [n for n in names if n and ollama.is_copy(n)]
    for n in copies:
        ollama.api("/api/delete", {"model": n}, method="DELETE")
        print(f"  deleted {n} (its original is unchanged)")
    if not copies:
        print("  no tuned copies")
    return 0


def main(argv=None):
    from .cli import app_header, gb
    ap = argparse.ArgumentParser(prog="dofit setup", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--yes", "-y", action="store_true", help="apply without asking")
    ap.add_argument("--undo", action="store_true", help="put back what dofit changed")
    ap.add_argument("--ctx", type=int, help="context for every model (default: the largest "
                                             "that keeps 90%% of the speed, up to 32768)")
    ap.add_argument("--force", action="store_true", help="plan even when the GPU is busy")
    a = ap.parse_args(argv)
    if a.undo:
        return undo()

    hw = app_header()
    total = sum(g.vram_total for g in hw.gpus)
    if hw.gpus and hw.vram_free < 0.6 * total and not a.force:
        busy = [n for n, up in (("Jan", jan.jan_running()), ("LM Studio", lmstudio.lms_running()))
                if up]
        print(f"\nOnly {gb(hw.vram_free)} of {gb(total)} GPU memory is free: a model is loaded"
              + (f" ({' or '.join(busy)} is running)" if busy else "")
              + ". Eject it or close the app (Ollama: `ollama stop MODEL`) and run this again, "
                "so the plans use the whole GPU. (--force plans for what is free now.)")
        return 1

    found, notes = [], []
    for name, fn in (("Jan", jan_changes), ("Ollama", ollama_changes),
                     ("LM Studio", lmstudio_changes)):
        try:
            changes, where = fn(hw, a.ctx)
        except (OSError, ValueError) as e:
            changes, where = None, f"could not be read ({e})"
        if changes is None:
            notes.append(f"{name}: {where}")
            continue
        found.append((name, where, changes))

    for name, where, changes in found:
        print(f"\n{name} ({where}): "
              + (f"{len(changes)} model{'s' if len(changes) != 1 else ''}" if changes else "no models yet"))
        for c in changes:
            mark = "already set" if c.done else ("cannot plan" if c.apply is None else "change")
            print(f"  [{mark}] {c.model}\n      {c.summary}")
    for n in notes:
        print(f"\n{n}")

    todo = [c for _, _, cs in found for c in cs if c.apply and not c.done]
    if not found:
        print("\nNone of Jan, Ollama or LM Studio was found. Install one, add a model, and run "
              "`dofit setup` again; or run models directly with `dofit run`.")
        return 0
    if not todo:
        print("\nNothing to change: every model already has dofit's settings.")
        return 0

    print(f"\n{len(todo)} change{'s' if len(todo) != 1 else ''} to make. Backups are kept; "
          f"`dofit setup --undo` puts everything back.")
    if not a.yes:
        if not sys.stdin.isatty():
            print("Run `dofit setup --yes` to apply them.")
            return 0
        try:
            answer = input("Apply them? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes", "o", "oui"):
            print("Nothing changed.")
            return 0

    failed = 0
    for c in todo:
        try:
            c.apply()
            print(f"  done: {c.app} {c.model}")
        except Exception as e:          # one app's refusal must not stop the others
            failed += 1
            print(f"  FAILED: {c.app} {c.model}: {e}")
    apps = {c.app for c in todo}
    print()
    if "Jan" in apps:
        print("Jan: restart it" + (" (it is running now)" if jan.jan_running() else "")
              + " so it uses the new settings.")
        if jan.global_fit_on(jan.data_folder()):
            print("     Its global 'Fit' setting is on, so it ignores the GPU-layer count: turn it "
                  "off in Settings > Model Providers > Llama.cpp.")
    if "LM Studio" in apps:
        print("LM Studio: eject the model and load it again (or `lms unload --all`).")
    if "Ollama" in apps:
        print("Ollama: use the copies ending in 'dofit', e.g. `ollama run "
              + next(ollama.copy_name(c.model) for c in todo if c.app == "Ollama") + "`.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
