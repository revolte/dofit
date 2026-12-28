"""Plan and launch a model with llama-server in one command.

  dofit run <model.gguf | ollama-name | hf:repo:QUANT> [--ctx N] [--port 8080] [--dry-run]
                          [--engine auto|ik|llama.cpp] [--mtp auto|on|off]
                          [--helper <small model of the same family>]
                          [-- extra llama-server flags]

The engine is llama.cpp; --engine ik uses ik_llama.cpp if installed (see engines.py
for measurements). Models that ship MTP heads get speculative decoding automatically.

Memory is measured right before launch (free RAM/VRAM move a lot). If the GPU
still runs out of memory while loading, the plan backs off one step (fewer GPU
layers, or more MoE experts in RAM) and retries.
"""
import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error

from . import engines, hardware, helper, hf, history, planner
from .bench import _get, find_server
from .cli import gb, machine_warnings, resolve
from .gguf_reader import read_gguf, shard_paths

MiB = 1024 ** 2
LOG_DIR = os.path.normpath(os.path.expanduser("~/.cache/dofit"))
OOM_MARKERS = ("out of memory", "cudaMalloc failed", "hipMalloc failed", "failed to allocate",
               "unable to allocate", "ErrorOutOfDeviceMemory", "failed to load model")
HELPER_OFF = "the helper model is not used"       # the window looks for this
BIND_MARKERS = ("couldn't bind", "address already in use", "failed to bind")


def back_off(p, hw, plan):
    """One step less GPU memory, or None if there is nothing left to move.
    First the big prompt batch goes back to 512 tokens: the compute buffers (main and
    MTP) shrink by hundreds of MiB, which moving layers off the GPU barely changes."""
    L = p.n_layers
    if plan.moe_cache_mib:
        # an expert cache gives way first: half of it, then none (the experts stay in RAM)
        half = plan.moe_cache_mib // 2 * MiB
        return planner.evaluate(p, hw, plan.ngl, plan.n_cpu_moe, plan.n_ctx, plan.kv_type,
                                n_ubatch=plan.n_ubatch,
                                moe_cache=half if half >= planner.MOE_CACHE_MIN else 0)
    if plan.n_ubatch > planner.N_UBATCH:
        return planner.evaluate(p, hw, plan.ngl, plan.n_cpu_moe, plan.n_ctx, plan.kv_type,
                                n_ubatch=planner.N_UBATCH)
    if p.is_moe and plan.ngl == p.n_slots and plan.n_cpu_moe < L:
        step = max(1, L // 12)
        return planner.evaluate(p, hw, plan.ngl, min(L, plan.n_cpu_moe + step),
                                plan.n_ctx, plan.kv_type, n_ubatch=plan.n_ubatch)
    if plan.ngl > 0:
        step = max(1, (L + 1) // 10)
        return planner.evaluate(p, hw, max(0, plan.ngl - step), plan.n_cpu_moe,
                                plan.n_ctx, plan.kv_type, n_ubatch=plan.n_ubatch)
    return None


def mtp_moe_buffers(n_embd):
    """GPU buffers MTP adds to a MoE plan at the 2048 batch, beside the layer itself. Measured:
    Qwen3.6 (n_embd 2048) 416 MiB; Ornith-122B (3072) 488 for its compute buffer, 16 KV, 24
    for the hidden rows, and 234 the plan's own compute buffer is short of on that model."""
    return int(420 + max(0, n_embd - 2048) * 342 / 1024) * MiB




def launch_plan(p, hw, n_ctx, kv_type, mtp, vram_reserve, slots=1):
    """The plan `run` launches (and `jan` writes): make_plan with GPU memory set aside
    for what the plan itself does not count (the MTP layer and its buffers)."""
    reserve = launch_reserve(p, mtp, vram_reserve, slots)
    plan, _ = planner.make_plan(p, hw, n_ctx=n_ctx, kv_type=kv_type, vram_reserve=reserve)
    return plan


# llama-server options that place experts themselves: the automatic cache stays out of their way
PLACES_EXPERTS = ("--moe-cache-mib", "--moe-cache-fit", "--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe",
                  "-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers", "--fit", "-fit")


def with_moe_cache(p, hw, plan, kind, server, reserve, dry_run=False, asked=True):
    """The plan with every expert in RAM and the freed GPU memory as llama.cpp's cache of
    recently used experts, where that applies; otherwise `plan`, with a note saying why not when
    the user asked for the cache (`--moe-cache on`)."""
    if kind != "llama.cpp" or not (engines.supports_moe_cache(server) or (asked and dry_run)):
        c, why = None, "it needs llama.cpp build b12191 or later (llama-server --moe-cache-cpu-share)"
        # worth saying without being asked too: an update would make this model faster
        asked = asked or (kind == "llama.cpp" and planner.moe_cache_plan(p, hw, plan, reserve)[0] is not None)
    else:
        c, why = planner.moe_cache_plan(p, hw, plan, reserve)
    if c is None:
        if asked:
            plan.notes.append(f"expert cache not used: {why}")
        return plan
    return c


def launch_reserve(p, mtp, vram_reserve, slots=1):
    """GPU memory to set aside beside the plan (the MTP layer and its buffers)."""
    reserve = vram_reserve
    if mtp:   # the MTP layer is loaded on the GPU on top of the plan
        # its real size: Ornith-122B Q3's is 2.5 GiB (experts kept at Q8), 2.3x an average layer;
        # counting 1.1 GiB made the first two starts run out of memory
        reserve += p.nextn_bytes or int(p.total_bytes * p.n_nextn / max(1, p.n_layers + p.n_nextn))
        if p.is_moe:
            reserve += mtp_moe_buffers(p.n_embd)
        if slots > 1:
            # measured 2026-12-01 (Qwen3.6 MTP, -np 2): the MTP draft pass ran out of GPU
            # memory mid-request with the default reserve; +1.2 GB per extra slot was stable.
            reserve += (slots - 1) * 1200 * MiB
    return reserve


def mtp_slows(p, plan):
    """MTP guesses cost more than they give when experts come from disk: each checked guess
    uses other experts. Ornith-122B, 2x RAM, 2 runs each: 4.2 tok/s prose and 3.8 code without,
    3.1 and 3.4 with MTP, which also takes 1.3 to 3 GB of GPU memory."""
    return p.is_moe and plan.disk_streaming


def parallel_slots(extra):
    """Number of server slots requested through extra flags (-np N / --parallel N)."""
    for flag in ("-np", "--parallel"):
        if flag in extra[:-1]:
            try:
                return int(extra[extra.index(flag) + 1])
            except ValueError:
                pass
    return 1


def describe(p, plan, hw=None):
    lo, hi = planner.speed_range(plan)
    ws = plan.breakdown.get("ram_working_set", plan.ram_bytes)
    print(f"  plan   : {plan.strategy}")
    print(f"  memory : GPU {gb(plan.gpu_bytes)}, RAM {gb(min(ws, plan.ram_bytes))}"
          + (f" (+{gb(plan.ram_bytes - ws)} paged from disk as needed)"
             if ws < plan.ram_bytes else ""))
    if planner.disk_line(p, plan):
        print(f"  disk   : {planner.disk_line(p, plan)}")
    if planner.table_line(p):
        print(f"  table  : {planner.table_line(p)}")
    print(f"  context: {plan.n_ctx} tokens, KV cache {plan.kv_type}")
    print(f"  speed  : ~{plan.est_tok_s:.0f} tok/s (likely {lo:.0f}-{hi:.0f}), "
          f"~{plan.est_tok_s_long:.0f} tok/s once the chat reaches "
          f"{planner.DEPTH_LONG // 1024}k tokens")
    if hw and history.measured_line(p, hw, plan):
        print(f"  measured: {history.measured_line(p, hw, plan)}")
    for n in plan.notes:
        print(f"  note   : {n}")


def _read_bytes_linux(pid):
    """Model bytes the process has read so far: file pages it mapped in (mmap, the
    default) or bytes it read() (--no-mmap)."""
    rss = rchar = 0
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssFile:"):
                rss = int(line.split()[1]) * 1024
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                if line.startswith("rchar:"):
                    rchar = int(line.split()[1])
    except OSError:
        pass
    return max(rss, rchar)


def _read_bytes_windows(pid):
    import ctypes
    from ctypes import wintypes

    class Mem(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    class Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    h = k32.OpenProcess(0x1000 | 0x0010, False, pid)   # QUERY_LIMITED_INFORMATION | VM_READ
    if not h:
        raise OSError("OpenProcess failed")
    try:
        mem, io = Mem(), Io()
        mem.cb = ctypes.sizeof(Mem)
        ws = mem.WorkingSetSize if k32.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb) else 0
        rd = io.ReadTransferCount if k32.GetProcessIoCounters(h, ctypes.byref(io)) else 0
        return max(ws, rd)
    finally:
        k32.CloseHandle(h)


def read_bytes(pid):
    """How much of the model a loading llama-server has read, or None if unknown here.
    llama-server prints nothing while it loads (minutes for a big model from a slow disk)."""
    try:
        if sys.platform.startswith("linux") or sys.platform == "android":
            return _read_bytes_linux(pid)
        if os.name == "nt":
            return _read_bytes_windows(pid)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def load_line(done, total, secs, short=False):
    """The progress line `dofit run` prints while the model loads (the window reads it);
    `short` for a narrow terminal."""
    if done is None or total <= 0:
        return f" loading ... {secs:.0f} s" if short else f"  loading the model ... {secs:.0f} s"
    # the bytes read also count the program's own libraries (Termux's llama.cpp is not one
    # file): never show more read than the model's size ("0.7 of 0.6 GB")
    done = min(done, total)
    pct = min(99, int(done * 100 / total))
    if short:
        return f" loading {pct}%, {secs:.0f} s"
    return f"  loading the model: {pct}% ({done / 1e9:.1f} of {total / 1e9:.1f} GB), {secs:.0f} s"


def launch(cmd, log_path, port, host, timeout=900, env=None, model_bytes=0, out=None):
    """Start llama-server; return (proc, None) once healthy or (proc, log tail).
    With `out`, a progress line is rewritten there while the model loads."""
    # the server writes through its own copy of the file; ours is not needed once it started
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, **(env or {})))
    t0 = time.time()
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    base, peak, shown = None, 0, ""

    def progress(end=False):
        nonlocal base, peak, shown
        if out is None:
            return
        if not end:
            got = read_bytes(proc.pid)
            if got is not None:
                base = got if base is None else min(base, got)   # the program itself
                # never backwards: pages already copied to the GPU can be dropped again
                got = peak = max(peak, got - base)
            secs = time.time() - t0
            line = hf.fit_line(out, load_line(got, model_bytes, secs) + "   ",
                               load_line(got, model_bytes, secs, short=True) + " ")
            if line != shown:
                out.write("\r" + line)
                out.flush()
                shown = line
        elif shown:
            out.write("\n")
            out.flush()

    while True:
        if proc.poll() is not None:
            progress(end=True)
            with open(log_path, encoding="utf-8", errors="replace") as f:
                return proc, f.read()[-3000:]
        try:
            if _get(f"http://{probe_host}:{port}/health")[0] == 200:
                progress(end=True)
                return proc, None
        except OSError:
            pass
        if time.time() - t0 > timeout:
            progress(end=True)
            proc.terminate()
            return proc, f"timed out after {timeout // 60} minutes while loading"
        progress()
        time.sleep(0.5)


def fetch(variant):
    """Download a Hugging Face model unless it is on disk already; its path, or None after
    Ctrl+C."""
    # every part of a split model: a stopped download can leave part 1 complete
    have = all(hf._existing_copy(variant.repo, f, size) for f, size in variant.files)
    if not have:
        print(f"  {hf.license_line(variant.repo)}", flush=True)
        print(f"Downloading {variant.name} ({variant.size / 1e9:.1f} GB) to {hf.MODELS} "
              f"(Ctrl+C stops; running the same command again resumes) ...", flush=True)
    try:
        return hf.download(variant, out=sys.stdout)
    except (OSError, urllib.error.URLError) as e:
        sys.exit(f"download failed: {e}")
    except KeyboardInterrupt:
        print("\nDownload stopped; run the same command again to resume.")
        return None


LOOPBACK = ("127.0.0.1", "localhost", "::1")
ANDROID_KILLED = ("Android stopped llama-server: it needed more memory than the phone gave it, "
                  "or Termux went to the background. Close other apps and keep Termux open "
                  "with the screen on, or try a smaller model or --ctx 2048.")
# Measured 2026-12-26 on a Galaxy S24 Ultra: with the screen off, Android packs llama.cpp's
# threads onto fewer cores and its spinning threads wait on each other (runs at 15-17 tok/s
# +-12 instead of 33, one stuck for 5 minutes). A wake lock keeps it alive, not fast.
PHONE_SCREEN = ("Keep Termux open with the screen on while you chat: with the screen off, "
                "Android slows llama.cpp down a lot (often 2x or worse). `termux-wake-lock` "
                "only keeps it from being stopped.")
NOT_ALWAYS_RIGHT = "Local models can be confidently wrong: check facts that matter."


# llama-server errors that mean the model is newer than this llama.cpp (seen 2026-12-26: build
# 12921 and Qwen4, "unknown pre-tokenizer type: 'qwen4'"); trying other placements cannot help.
TOO_OLD_MARKERS = ("unknown pre-tokenizer type", "unknown model architecture", "unknown tokenizer",
                   "invalid ggml type", "unknown vocab type")


def too_old(log):
    """What to tell the user when llama.cpp is too old for the model ("" when that is not it)."""
    for line in log.splitlines():
        low = line.lower()
        for m in TOO_OLD_MARKERS:
            if m in low:
                what = line[low.index(m):].strip()
                how = ("`pkg upgrade llama-cpp` in Termux" if hardware.is_android()
                       else "a newer release from https://github.com/ggml-org/llama.cpp/releases")
                return (f"this llama.cpp is too old for this model ({what}). Update llama.cpp: {how}, "
                        "or point --server at a newer llama-server.")
    return ""


def killed_by_android(returncode, hw):
    """llama-server ended with SIGKILL on a phone: Android's memory or background-process
    limits, not a llama.cpp error."""
    return bool(getattr(hw, "phone", None)) and returncode == -getattr(signal, "SIGKILL", 9)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="dofit run",
                                 description="Plan and launch a model with llama-server.")
    ap.add_argument("model", help="GGUF path, Ollama model name, or hf:<repo>:<quant>")
    ap.add_argument("--ctx", type=int, help="context length (default 8192)")
    ap.add_argument("--kv", choices=list(planner.KV_BYTES), help="force KV cache type")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to allow other devices on your network (then also set a key: "
                         "-- --api-key SECRET)")
    ap.add_argument("--threads", type=int, help="default: the fastest count found by `dofit probe`, else one per physical core")
    ap.add_argument("--vram-reserve", type=int, default=planner.GPU_RESERVE // MiB,
                    metavar="MB", help="GPU memory to leave free (default %(default)s)")
    ap.add_argument("--retries", type=int, default=4,
                    help="back-off steps to try if the GPU runs out of memory")
    ap.add_argument("--forget", action="store_true",
                    help="try the planned placement again, although an earlier run had to back off from it")
    ap.add_argument("--server", help="path to llama-server (llama.cpp or ik_llama.cpp)")
    ap.add_argument("--engine", choices=["auto", "ik", "llama.cpp"], default="auto",
                    help="auto: llama.cpp, falling back to ik_llama.cpp")
    ap.add_argument("--mtp", choices=["auto", "on", "off"], default="auto",
                    help="speculative decoding with the model's MTP heads (auto: when present)")
    ap.add_argument("--moe-cache", choices=["auto", "on", "off"], default="auto",
                    help="MoE models: keep every expert in RAM and use the GPU memory this frees "
                         "as llama.cpp's cache of recently used experts (auto: when all experts "
                         "fit in RAM and llama.cpp is b12191 or later)")
    ap.add_argument("--helper", metavar="MODEL",
                    help="a small model of the same family (path, Ollama name or hf:<repo>:<quant>) "
                         "that guesses the next words for the big one: often much faster, most on code")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and command only")
    a = ap.parse_args(argv)

    variant = None
    if a.model.startswith("hf:"):
        try:
            variant = hf.find_variant(a.model[3:])
        except (ValueError, OSError) as e:
            sys.exit(f"cannot use {a.model}: {e}")
        path = f"{variant.repo}/{variant.files[0][0]}"
        m = hf.SHARD_RE.search(variant.files[0][0])
        if m and len(variant.files) < int(m.group(2)):
            # e.g. Qwen4 GSQ builds: file 2 of 2 is an n-gram table kept elsewhere in the repo
            sys.exit(f"cannot use {a.model}: the repo has {len(variant.files)} of the "
                     f"{int(m.group(2))} files of this model. Its README says where the other "
                     f"parts come from: https://huggingface.co/{variant.repo}")
    else:
        path = resolve(a.model)
    found = engines.find_engines(a.server)
    if a.engine != "auto":
        found = [e for e in found if e[0] == a.engine]
    if not found:
        if a.dry_run:
            found = [("llama.cpp", "llama-server")]
        else:
            find_server(a.server)              # prints install instructions and exits
            sys.exit(f"no {a.engine} llama-server found")
    hw = hardware.detect()
    planner.load_calibration(hardware.machine_id(hw), hw)
    threads = a.threads or hw.cpu_threads
    if variant:
        try:
            p, _ = hf.fetch_profile(variant, need_vocab=bool(a.helper))  # exact plan from the remote header
        except (ValueError, OSError) as e:
            sys.exit(f"cannot use {a.model}: {e}")
    else:
        p = planner.profile(read_gguf(path))
    kind, server = found[0]
    mtp = a.mtp == "on" or (a.mtp == "auto" and p.n_nextn > 0 and engines.supports_mtp(server))
    small, reserve = None, a.vram_reserve * MiB
    if a.helper:
        found = [e for e in found if a.dry_run or (e[0] == "llama.cpp" and helper.supported(e[1]))]
        if not found:
            sys.exit("--helper needs a newer llama.cpp (its llama-server must know "
                     "--spec-type draft-simple). Update llama.cpp, or leave --helper out.")
        kind, server = found[0]
        try:
            small = helper.load(a.helper, resolve)
        except (ValueError, OSError) as e:
            sys.exit(f"cannot use the helper {a.helper}: {e}")
        why = helper.mismatch(p, small.profile)
        if why:
            sys.exit(f"cannot use {small.profile.name} as helper for {p.name}: {why}.")
        mtp = False                            # one kind of guessing at a time
        more, hw = helper.place(small, hw, min(a.ctx or 8192, p.n_ctx_train))
        reserve += more
    plan = launch_plan(p, hw, a.ctx, a.kv, mtp, reserve, parallel_slots(extra))
    if mtp and a.mtp == "auto" and mtp_slows(p, plan):
        mtp = False
        plan = launch_plan(p, hw, a.ctx, a.kv, mtp, reserve, parallel_slots(extra))
        plan.notes.append("MTP speculative decoding is off: it slows down a model that runs "
                          "partly from disk (--mtp on forces it)")
    # not together with a helper: not measured. `split` is what to go back to if it fails.
    split = plan
    if a.moe_cache == "on" or (a.moe_cache == "auto" and not small and p.is_moe
                               and not any(x.split("=")[0] in PLACES_EXPERTS for x in extra)):
        plan = with_moe_cache(p, hw, plan, kind, server,
                              launch_reserve(p, mtp, reserve, parallel_slots(extra)), a.dry_run,
                              asked=a.moe_cache == "on")

    # a placement that did not start before: begin with the one that did
    past = None
    if hw.gpus:
        past = history.key(p, hw, plan, server, [mtp, a.helper or "", a.vram_reserve, extra])
        if a.forget:
            history.forget(past)
        plan = history.recall(past, p, hw, plan) or plan
    planned, planned_with = plan, server

    print(f"dofit: {p.name} ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
    free = f"RAM {gb(hw.ram_available)} free"
    if hw.phone and hw.ram_available > hw.phone.ram_free_now:
        free = (f"RAM {gb(hw.phone.ram_free_now)} free now, about {gb(hw.ram_available)} "
                f"once Android closes background apps")
    if hw.gpus:
        free += f", GPU {gb(hw.vram_free)} free"
    print(f"  machine: {free}, {threads} threads | speed calibration: {planner.CAL['source']}")
    machine_warnings(hw, indent="  ")
    describe(p, plan, hw)
    if small:
        helper.describe(small, p)
    print(f"  engine : {'ik_llama.cpp' if kind == 'ik' else 'llama.cpp'} ({server})"
          + ("  + MTP speculative decoding" if mtp else ""))
    if engines.lazy_missing(server, p):
        print(f"  WARNING: {engines.lazy_missing(server, p)}")
    if plan.disk_streaming and not p.is_moe:
        print("  WARNING: this model is larger than your free memory and will run very "
              "slowly. Consider a smaller quantization.")

    def command(pl):
        args = pl.server_args(path, threads)
        more, env = engines.engine_args(kind, server, pl, mtp)
        more += engines.safety_args(server, extra)
        more += engines.lazy_args(server, p, extra)
        if small:
            more += helper.args(small, p, pl)
        cmd = [server] + args + ["--host", a.host, "--port", str(a.port)] + more
        return cmd + extra, env

    if variant:   # where the file is, or will be once downloaded
        path = hf.local_path(variant)
    if a.dry_run:
        cmd, env = command(plan)
        print("  command:", " ".join([f"{k}={v}" for k, v in env.items()] + [shlex.join(cmd)]))
        return 0

    if variant:
        path = fetch(variant)
        if path is None:
            return 130
        print(f"  model file: {path}")
    if small and small.variant:
        small.path = fetch(small.variant)
        if small.path is None:
            return 130
        print(f"  helper file: {small.path}")
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "llama-server.log")
    model_bytes = sum(os.path.getsize(f) for m in [path] + ([small.path] if small else [])
                      for f in shard_paths(m) if os.path.exists(f)) - p.lazy_bytes
    attempt, bind_waits = 0, 0
    while True:
        cmd, env = command(plan)
        print(f"Starting {kind} llama-server (log: {log_path}) ...", flush=True)
        t0 = time.time()
        proc, failure = launch(cmd, log_path, a.port, a.host, timeout=900, env=env,
                               model_bytes=model_bytes, out=sys.stdout)
        if failure is None:
            break
        low = failure.lower()
        if any(m in low for m in BIND_MARKERS) and bind_waits < 12:
            bind_waits += 1   # a server that just stopped can hold the port ~1 minute
            print(f"  port {a.port} is still being released; waiting ...", flush=True)
            time.sleep(5)
            continue
        if too_old(failure):
            if len(found) > 1:   # another engine may know the model
                print(f"  {kind} cannot read this model; trying {found[1][0]} instead")
                found.pop(0)
                kind, server = found[0]
                mtp = mtp and engines.supports_mtp(server)
                continue
            print("dofit: " + too_old(failure))
            return 1
        if plan.moe_cache_mib and a.moe_cache == "auto":
            print("  the expert cache did not start here; using whole layers instead", flush=True)
            plan = split
            continue
        if not any(m.lower() in low for m in OOM_MARKERS):
            if len(found) > 1:   # e.g. ik_llama.cpp cannot load this model: fall back
                print(f"  {kind} failed to start; trying {found[1][0]} instead")
                found.pop(0)
                kind, server = found[0]
                mtp = mtp and engines.supports_mtp(server)
                continue
            if killed_by_android(proc.returncode, hw):
                print(ANDROID_KILLED)
                return 1
            print("llama-server failed to start:\n" + failure[-1500:])
            return 1
        attempt += 1
        smaller = back_off(p, hw, plan) if attempt <= a.retries else None
        if smaller is None:
            print("Out of GPU memory and nothing left to move off the GPU. "
                  "Try --ctx with a smaller value or a smaller model.\n" + failure[-800:])
            return 1
        change = (f"expert cache {plan.moe_cache_mib} -> {smaller.moe_cache_mib} MiB"
                  if smaller.moe_cache_mib != plan.moe_cache_mib
                  else f"experts of {plan.n_cpu_moe} -> {smaller.n_cpu_moe} layers in RAM"
                  if smaller.n_cpu_moe != plan.n_cpu_moe
                  else f"GPU layers {plan.ngl} -> {smaller.ngl}")
        print(f"  GPU ran out of memory; backing off: {change}")
        plan = smaller
    if past and server == planned_with and plan is not planned:
        history.remember(past, hw, plan)      # the next run starts here at once

    if a.host not in LOOPBACK and "--api-key" not in extra:
        print(f"  WARNING: --host {a.host} lets other devices on your network use this server, "
              f"and it has no password. Add one: dofit run MODEL --host {a.host} -- --api-key "
              f"SOME-SECRET (clients then send it as their API key).")
    if small and helper.ignored(log_path):
        print(f"  WARNING: {HELPER_OFF}: {small.profile.name} splits text into other tokens than "
              f"{p.name}. Use a small model of the same family and version.")
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    if os.environ.get("DOFIT_GUI"):          # started by `dofit gui`: its chat is the way in
        print(f"Ready in {time.time() - t0:.0f} s: chat in the Dofit window "
              f"(other apps can use http://{host}:{a.port}/v1)", flush=True)
    else:
        print(f"Ready in {time.time() - t0:.0f} s: http://{host}:{a.port}  "
              f"(chat in the browser, or OpenAI-compatible API at /v1/chat/completions)")
        print("Press Ctrl+C to stop.", flush=True)
        print(NOT_ALWAYS_RIGHT, flush=True)
        if hw.phone:
            print(PHONE_SCREEN, flush=True)

    def _stop(signum, frame):
        raise KeyboardInterrupt
    # SIGTERM (kill, systemd, docker) and SIGHUP (terminal closed) must also stop
    # llama-server, or it would keep running and hold the GPU memory.
    signal.signal(signal.SIGTERM, _stop)
    if hasattr(signal, "SIGHUP"):           # not on Windows
        signal.signal(signal.SIGHUP, _stop)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code = proc.wait()
        if killed_by_android(code, hw):
            print(ANDROID_KILLED)
            return 1
        return code
    except KeyboardInterrupt:
        print("\nStopping ...")
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
