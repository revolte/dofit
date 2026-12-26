"""What this machine has already shown: placements that did not start, and measured speeds.

Placements: when `dofit run` runs out of GPU memory it backs off step by step, and each step loads
the model again. The placement that started in the end is saved, so the next run of the same plan
begins there. It is used only while nothing that decides the outcome has changed (see `recall`);
with less free GPU memory than then, `run` backs off as usual.

Speeds: `dofit bench` results of the same model, layout and machine are shown beside the estimate.
They never change a plan or a ranking.
"""
import glob
import json
import os
import time

from . import hardware, planner

MiB = 1024 ** 2
DIR = os.path.normpath(os.path.expanduser("~/.cache/dofit"))
PLACEMENTS = os.path.join(DIR, "placements.json")
BENCH = os.path.join(DIR, "bench.jsonl")
MAX_AGE = 30 * 86400
MORE_VRAM = 256 * MiB       # with this much more free than at the failure, the plan is tried again
KEEP = 100                  # newest records kept


def server_stamp(path):
    """Changes when llama.cpp is updated or rebuilt, also when only its libraries are."""
    files = [path]
    for pat in ("*.so*", "*.dylib", "*.dll"):
        files += glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.abspath(path))), pat))
    size = newest = 0
    for f in files:
        try:
            st = os.stat(f)
        except OSError:
            continue
        size, newest = size + st.st_size, max(newest, st.st_mtime_ns)
    return f"{os.path.abspath(path)}|{size}|{newest}"


def layout(plan):
    """The placement without the size of the expert cache, which follows the free GPU memory."""
    return [plan.ngl, plan.n_cpu_moe, plan.n_ubatch, plan.n_ctx, plan.kv_type, bool(plan.moe_cache_mib)]


def key(p, hw, plan, server, options):
    """options: everything else on the command line that uses memory (MTP, helper, extra flags)."""
    return json.dumps([p.name, p.total_bytes, [g.name for g in hw.gpus], layout(plan),
                       server_stamp(server), options])


def _load():
    try:
        with open(PLACEMENTS, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(d):
    d = dict(sorted(d.items(), key=lambda kv: kv[1].get("time", 0))[-KEEP:])
    tmp = f"{PLACEMENTS}.{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(PLACEMENTS), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, PLACEMENTS)
    except OSError:
        pass                # a full or read-only disk must not stop the model


def remember(k, hw, plan):
    """`plan` started where the plan behind `k` did not."""
    d = _load()
    d[k] = {"time": time.time(), "vram_free": hw.vram_free, "ngl": plan.ngl, "n_cpu_moe": plan.n_cpu_moe,
            "n_ubatch": plan.n_ubatch, "moe_cache_mib": plan.moe_cache_mib}
    _save(d)


def forget(k):
    d = _load()
    if d.pop(k, None) is not None:
        _save(d)


def recall(k, p, hw, plan):
    """The placement to start with instead of `plan`, or None."""
    r = _load().get(k)
    try:
        if not r or not 0 <= time.time() - r["time"] < MAX_AGE or hw.vram_free > r["vram_free"] + MORE_VRAM:
            return None
        if plan.moe_cache_mib and 0 < plan.moe_cache_mib <= r["moe_cache_mib"]:
            return None     # less free memory than then: the plan's own cache is already smaller
        c = planner.evaluate(p, hw, r["ngl"], r["n_cpu_moe"], plan.n_ctx, plan.kv_type,
                             n_ubatch=r["n_ubatch"], moe_cache=r["moe_cache_mib"] * MiB)
    except (KeyError, TypeError):
        return None
    day = time.strftime("%Y-%m-%d", time.localtime(r["time"]))
    c.notes = [n for n in plan.notes if not n.startswith("expert cache:")]
    c.notes.append(f"starting with the placement that worked on {day}, when the planned one did not start "
                   "(--forget tries the plan again)")
    return c


def measured(p, hw, plan):
    """(tok/s, date) of the newest `dofit bench` of this model and layout on this machine, or None.
    Runs on battery or in a power-saving mode do not count."""
    want = [plan.ngl, plan.n_cpu_moe, plan.n_ctx, plan.kv_type, bool(plan.moe_cache_mib)]
    here = [hardware.cpu_name(), [g.name for g in hw.gpus]]
    best = None
    try:
        with open(BENCH, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    pl, m, state = r["plan"], r["machine"], r.get("state") or {}
                    speed = r["measured"].get("gen_tok_s")
                    if (speed and not r.get("extra") and not hardware.speed_warnings(state)
                            and (r.get("name") or planner.model_name(r["model"])) == p.name
                            and r.get("bytes", p.total_bytes) == p.total_bytes
                            and [m["cpu"], m["gpus"]] == here
                            and [pl["ngl"], pl["n_cpu_moe"], pl["n_ctx"], pl["kv_type"],
                                 bool(pl.get("moe_cache_mib"))] == want):
                        best = (speed, str(r.get("time", ""))[:10])
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    except OSError:
        return None
    return best


def measured_line(p, hw, plan):
    """'27.2 tok/s with dofit bench on 2026-12-02' ("" when never measured)."""
    if getattr(hw, "manual", False):
        return ""
    m = measured(p, hw, plan)
    return f"{m[0]:.1f} tok/s with `dofit bench` on {m[1]}, same layout" if m else ""
