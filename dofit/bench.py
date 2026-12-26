"""Run a dofit plan for real with llama-server and compare predicted vs measured.

  dofit bench <model.gguf | ollama-name | hf:repo:QUANT> [--ctx 8192] [--server PATH] [--out results.jsonl]
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from . import __version__, engines, hardware, planner
from .gguf_reader import shard_paths
from .pagecache import evict
from .cli import resolve
from .gguf_reader import read_gguf

MiB = 1024 ** 2
SERVER_HINT = ("llama-server not found. Install llama.cpp (https://github.com/ggml-org/"
               "llama.cpp), put llama-server on PATH, or pass --server / set "
               "DOFIT_LLAMA_SERVER.")
TERMUX_HINT = "llama-server not found. In Termux, install it with: pkg install llama-cpp"


def server_hint():
    from .hardware import is_android
    return TERMUX_HINT if is_android() else SERVER_HINT


def find_server(explicit=None):
    """llama-server: --server, $DOFIT_LLAMA_SERVER, PATH, then common build dirs."""
    from .engines import LLAMA_DIRS, SERVER_EXE
    for cand in (explicit, os.environ.get("DOFIT_LLAMA_SERVER"), os.environ.get("MODELFIT_LLAMA_SERVER"),
                 shutil.which("llama-server"),
                 *[os.path.normpath(os.path.expanduser(os.path.join(d, SERVER_EXE))) for d in LLAMA_DIRS]):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    sys.exit(server_hint() if not explicit else f"llama-server not found at {explicit}")
BUF_RE = re.compile(r"(\S+)\s+(model|KV|compute|RS) buffer size =\s*([\d.]+) MiB")
PROMPT = ("Write a detailed, technical explanation of how virtual memory, paging and "
          "memory-mapped files work in a modern operating system. ") * 4
# Different topics route to different MoE experts -> realistic cache behaviour.
PROMPTS = [PROMPT,
           "Écris une recette traditionnelle marocaine de tajine au poulet et aux citrons "
           "confits, avec les étapes détaillées et des conseils de cuisson. " * 3,
           "def quicksort(arr):\n    # Implement an in-place quicksort in Python with "
           "comments, then write unit tests using pytest for edge cases.\n" * 3]
# ~1500-token prompt: realistic chat/RAG prompt processing speed
LONG_PROMPT = ("Summarise the following meeting notes into action items. " + " ".join(
    f"Item {i}: the team discussed supplier delivery delays for order {1000 + i}, agreed to "
    f"contact the logistics partner, update the inventory forecast, and report back by "
    f"Friday with revised quantities and costs for the regional warehouses." for i in range(40)))


def evict_page_cache(path):
    """Drop a model's pages (every part of a split model) from the OS page cache
    (no root needed) -> cold start. False where the OS cannot (macOS, Windows)."""
    return all([evict(p) for p in shard_paths(path)])


def _get(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def _post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _gpu_used_by(pid):
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.strip().splitlines():
        try:
            p, mem = (int(x.strip()) for x in line.split(","))
        except ValueError:          # "[N/A]" on GPUs that share system RAM
            continue
        if p == pid:
            return mem * MiB
    return None


def _rss(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        try:
            import psutil  # optional, for macOS / Windows
            return psutil.Process(pid).memory_info().rss
        except Exception:
            pass
    return None


def parse_buffers(log):
    acc = {}
    for dev, kind, mib in BUF_RE.findall(log):
        side = "gpu" if dev.startswith("CUDA") and not dev.startswith("CUDA_Host") else "cpu"
        key = f"{side}_{'weights' if kind == 'model' else kind.lower()}"
        acc[key] = acc.get(key, 0) + int(float(mib) * MiB)
    return acc


def _start(args, log_path, port, timeout=600):
    """Start llama-server; return (proc, load seconds, error or None)."""
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            return proc, time.time() - t0, "server exited (likely out of memory)"
        try:
            if _get(f"http://127.0.0.1:{port}/health")[0] == 200:
                return proc, time.time() - t0, None
        except OSError:
            pass
        if time.time() - t0 > timeout:
            return proc, time.time() - t0, "timeout loading model"
        time.sleep(0.5)


def _stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run(model_path, plan, server, threads, port=8099, n_predict=128, extra=(),
        cold=False):
    args = [server, "-m", model_path, "-c", str(plan.n_ctx), "-ngl", str(plan.ngl),
            "-fa", "on", "-t", str(threads), "--port", str(port), "-np", "1"]
    if plan.kv_type != "f16":
        args += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]
    if plan.n_cpu_moe:
        args += ["--n-cpu-moe", str(plan.n_cpu_moe)]
    if plan.n_ubatch != planner.N_UBATCH:
        args += ["-ub", str(plan.n_ubatch), "-b", str(plan.n_ubatch)]
    if plan.moe_cache_mib:
        args += ["--moe-cache-mib", str(plan.moe_cache_mib),
                 "--moe-cache-cpu-share", str(planner.MOE_CACHE_CPU_SHARE)]
    args += list(extra)
    if _supports(server, "--fit"):
        args += ["--fit", "off"]  # measure *our* plan, not llama.cpp's auto-fit
    result = {"cmd": " ".join(args)}
    log_path = os.path.join(tempfile.gettempdir(), f"dofit-bench-{os.getpid()}.log")

    # Phase 1: buffer sizes are only logged at -lv 4, but verbose logging slows
    # CPU generation by ~17%, so measure memory and speed in separate starts.
    proc, _, err = _start(args + ["-lv", "4"], log_path, port)
    if not err:
        result["gpu_process_bytes"] = _gpu_used_by(proc.pid)
    _stop(proc)
    with open(log_path, encoding="utf-8", errors="replace") as f:
        log = f.read()
    result["buffers"] = parse_buffers(log)
    if err:
        result["error"], result["log_tail"] = err, log[-1500:]
        os.unlink(log_path)
        return result

    # Phase 2: speed, at normal verbosity.
    if cold and not evict_page_cache(model_path):
        print("  --cold: this system cannot drop the model from its file cache without "
              "admin rights; the result may be a warm start", file=sys.stderr)
    proc, load_s, err = _start(args, log_path, port)
    result["load_s"] = round(load_s, 1)
    try:
        if err:
            result["error"] = err
        else:
            runs = []
            for prompt in PROMPTS + [PROMPTS[0], LONG_PROMPT]:  # repeat = warm cache
                r = _post(f"http://127.0.0.1:{port}/completion",
                          {"prompt": prompt, "n_predict": n_predict, "cache_prompt": False,
                           "temperature": 0, "ignore_eos": True})
                runs.append(r["timings"])
            result["runs"] = [{"gen": round(t["predicted_per_second"], 2),
                               "prompt": round(t["prompt_per_second"], 1),
                               "prompt_n": t["prompt_n"],
                               "depth": t["prompt_n"] + n_predict // 2} for t in runs]
            short = runs[:-1]
            best = max(short, key=lambda t: t["predicted_per_second"])
            result["gen_tok_s"] = round(best["predicted_per_second"], 2)
            result["gen_depth"] = best["prompt_n"] + n_predict // 2
            result["prompt_tok_s"] = round(best["prompt_per_second"], 1)
            result["long_gen_tok_s"] = round(runs[-1]["predicted_per_second"], 2)
            result["long_depth"] = runs[-1]["prompt_n"] + n_predict // 2
            result["long_prompt_tok_s"] = round(runs[-1]["prompt_per_second"], 1)
            result["rss_bytes"] = _rss(proc.pid)
    finally:
        _stop(proc)
        with open(log_path, encoding="utf-8", errors="replace") as f:
            log = f.read()
        os.unlink(log_path)
    if "error" in result:
        result["log_tail"] = log[-1500:]
    return result


_SUPPORT_CACHE = {}


def _supports(server, flag):
    if server not in _SUPPORT_CACHE:
        out = subprocess.run([server, "--help"], capture_output=True, text=True).stdout
        _SUPPORT_CACHE[server] = out
    return re.search(rf"(^|[\s,]){re.escape(flag)}([\s,]|$)", _SUPPORT_CACHE[server], re.M)


def _fmt(x):
    return "-" if x is None else f"{x / MiB:8.0f}"


hw_for_report = None


def shareable(x):
    """The same record without folder names: paths show the user's name, and results files are
    meant to be shared. Model files and programs keep their file name."""
    if isinstance(x, dict):
        return {k: shareable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [shareable(v) for v in x]
    if not isinstance(x, str):
        return x
    for home in sorted({os.path.expanduser("~"), os.path.realpath(os.path.expanduser("~"))}, key=len, reverse=True):
        if len(home) > 3:
            for h in {home, home.replace("\\", "/")}:
                x = re.sub(re.escape(h) + r"(?![^\\/\s\"'])", "~", x, flags=re.I if os.name == "nt" else 0)
    return x


def model_file(name):
    """The model's file; hf:<repo>:<quant> is downloaded first when it is not here yet."""
    if not name.startswith("hf:"):
        return resolve(name)
    from . import hf
    try:
        return hf.download(hf.find_variant(name[3:]))
    except (ValueError, OSError) as e:
        sys.exit(f"cannot use {name}: {e}")


def machine_info(hw):
    """What the speeds depend on, without names of people or computers."""
    return {"cpu": hardware.cpu_name(), "gpus": [g.name for g in hw.gpus], "ram_bytes": hw.ram_total,
            "os": f"{platform.system()} {platform.release()}", "dofit": __version__}


def report(name, p, plan, pred, meas):
    print(f"\n=== {name}: {plan.strategy}, ngl={plan.ngl}, n_cpu_moe={plan.n_cpu_moe}, "
          f"ctx={plan.n_ctx}, kv={plan.kv_type}")
    if "error" in meas:
        print("  ERROR:", meas["error"])
        print(meas.get("log_tail", ""))
        return
    b = meas["buffers"]
    print(f"  {'buffer (MiB)':<14}{'predicted':>10}{'measured':>10}{'error':>8}")
    for k in ("gpu_weights", "gpu_kv", "gpu_rs", "gpu_moe_cache", "gpu_compute", "cpu_weights",
              "cpu_kv"):
        if k in ("gpu_rs", "gpu_moe_cache") and not pred.get(k) and not b.get(k):
            continue
        m = b.get(k)
        e = f"{(pred.get(k, 0) - m) / m * 100:+6.0f}%" if m else ""
        print(f"  {k:<14}{_fmt(pred.get(k, 0)):>10}{_fmt(m):>10}{e:>8}")
    m_gpu = sum(v for k, v in b.items() if k.startswith("gpu_"))
    e = f"{(plan.gpu_bytes - m_gpu) / m_gpu * 100:+6.0f}%" if m_gpu else ""
    print(f"  {'gpu buffers':<14}{_fmt(plan.gpu_bytes):>10}{_fmt(m_gpu):>10}{e:>8}")
    print(f"  {'nvidia-smi':<14}{_fmt(plan.gpu_bytes + planner.GPU_RESERVE):>10}"
          f"{_fmt(meas['gpu_process_bytes']):>10}   (pred. incl. reserve)")
    e = (plan.est_tok_s - meas["gen_tok_s"]) / meas["gen_tok_s"] * 100
    print(f"  speed: predicted {plan.est_tok_s:.1f} tok/s, measured {meas['gen_tok_s']} tok/s "
          f"({e:+.0f}%) generation, {meas['prompt_tok_s']} tok/s prompt; load {meas['load_s']}s")
    long_pred = planner.evaluate(p, hw_for_report, plan.ngl, plan.n_cpu_moe, plan.n_ctx,
                                 plan.kv_type, depth=meas["long_depth"],
                                 moe_cache=plan.moe_cache_mib * MiB).est_tok_s
    e = (long_pred - meas["long_gen_tok_s"]) / meas["long_gen_tok_s"] * 100
    print(f"  long prompt ({meas['runs'][-1]['prompt_n']} tokens): "
          f"{meas['long_prompt_tok_s']} tok/s prompt processing; generation predicted "
          f"{long_pred:.1f}, measured {meas['long_gen_tok_s']} tok/s ({e:+.0f}%)")
    print("  per request (gen tok/s | prompt tok/s): "
          + ", ".join(f"{r['gen']} | {r['prompt']}" for r in meas.get("runs", [])))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit.bench")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--kv")
    ap.add_argument("--ngl", type=int, help="override the planned -ngl")
    ap.add_argument("--n-cpu-moe", type=int, help="override the planned --n-cpu-moe")
    ap.add_argument("--server", help="path to llama-server (default: auto-detect)")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--cold", action="store_true", help="evict model from page cache first")
    ap.add_argument("--moe-cache", action="store_true",
                    help="MoE: every expert in RAM, the freed GPU memory as llama.cpp's expert cache "
                         "(compare with a run without it)")
    ap.add_argument("--extra", default="", help="extra llama-server flags, e.g. '--no-mmap'")
    ap.add_argument("--out", default=os.path.normpath(os.path.expanduser("~/.cache/dofit/bench.jsonl")),
                    help="results file (JSON lines, appended)")
    a = ap.parse_args(argv)
    a.server = find_server(a.server)
    hw = hardware.detect()
    planner.load_calibration(hardware.machine_id(hw), hw)
    threads = a.threads or hw.cpu_threads
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for m in a.models:
        path = model_file(m)
        p = planner.profile(read_gguf(path))
        plan, _ = planner.make_plan(p, hw, n_ctx=a.ctx, kv_type=a.kv)
        if a.ngl is not None or a.n_cpu_moe is not None:
            plan = planner.evaluate(p, hw, plan.ngl if a.ngl is None else a.ngl,
                                    plan.n_cpu_moe if a.n_cpu_moe is None else a.n_cpu_moe,
                                    plan.n_ctx, plan.kv_type)
        if a.moe_cache:
            if not _supports(a.server, "--moe-cache-cpu-share"):
                sys.exit("--moe-cache: this llama-server has no --moe-cache-cpu-share (needs "
                         "llama.cpp build b12191 or later)")
            cached, why = planner.moe_cache_plan(p, hw, plan)
            if cached is None:
                print(f"\n=== {m}: no expert cache: {why}")
                continue
            plan = cached
            for n in plan.notes:
                print(f"  note: {n}")
        pred = plan.breakdown
        state = hardware.machine_state()
        extra = a.extra.split()
        meas = run(path, plan, a.server, threads, extra=engines.lazy_args(a.server, p, extra) + extra,
                   cold=a.cold)
        global hw_for_report
        hw_for_report = hw
        plan = planner.evaluate(p, hw, plan.ngl, plan.n_cpu_moe, plan.n_ctx, plan.kv_type,
                                depth=meas.get("gen_depth", planner.DEPTH_SHORT),
                                n_ubatch=plan.n_ubatch, moe_cache=plan.moe_cache_mib * MiB)
        report(m, p, plan, pred, meas)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(shareable({"model": m, "name": p.name, "bytes": p.total_bytes, "machine": machine_info(hw), "time": time.strftime("%F %T"),
                                "plan": vars(plan), "predicted": pred,
                                "measured": meas, "threads": threads,
                                "extra": a.extra, "cold": a.cold, "state": state,
                                "calibration": dict(planner.CAL)})) + "\n")


if __name__ == "__main__":
    sys.exit(main())
