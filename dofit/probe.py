"""Measure this machine's real inference speed constants (~30 s) and save them.

  dofit probe [--model MODEL] [--server PATH]

Uses llama-server itself (not a synthetic benchmark) so the numbers include
everything a real chat pays for: sampling, HTTP, kernel launches.

  GPU: generate with a short context, then with a ~5500-token context on the same
       server. The extra KV-cache bytes read per token / extra time = real GPU
       bandwidth; what remains at short context = fixed per-token overhead.
  CPU: two small dense models, each CPU-only and half on the GPU -> CPU bandwidth per
       model and the fixed cost of each layer computed on the CPU (shared).
       The cost of MoE experts on the CPU is not probed: measuring it takes several layouts
       of a big MoE model (one layout mixes it with everything else the model does), and two
       quite different models agreed with the default (results/moe-expert-cost-2026-12-07.md).
  Disk: sequential read of a 1 GiB scratch file after evicting it from cache.
"""
import argparse
import contextlib
import os
import subprocess
import sys
import time

from . import hardware, planner
from .bench import LONG_PROMPT, find_server, PROMPT, _get, _post, _supports
from .cli import gb, local_models, resolve
from .gguf_reader import read_gguf
from .pagecache import ALIGN, UncachedFile

SHORT_PROMPT = "List three facts about the planet Mars."
N_GEN = 64


@contextlib.contextmanager
def serve(server, model_path, ngl, threads, n_ctx=8192, port=8097, n_cpu_moe=0):
    args = [server, "-m", model_path, "-c", str(n_ctx), "-ngl", str(ngl), "-fa", "on",
            "-np", "1", "-t", str(threads), "--port", str(port)]
    if n_cpu_moe:
        args += ["--n-cpu-moe", str(n_cpu_moe)]
    if _supports(server, "--fit"):
        args += ["--fit", "off"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited: {' '.join(args)}")
            try:
                if _get(f"http://127.0.0.1:{port}/health")[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > 300:
                raise RuntimeError("llama-server did not start within 300 s")
            time.sleep(0.3)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


UNSTABLE = 0.15     # repeats differing more than this are not saved (Windows test: 25% while
                    # the GPU was capped at 20 W; that calibration made every estimate 6x low)
NOISE = []  # run-to-run variation of every measurement, for the stability check


def gen(url, prompt, n=N_GEN, repeats=3):
    """Best-of-N seconds per generated token, and the prompt length in tokens."""
    samples, prompt_n = [], 0
    for _ in range(repeats):
        t = _post(f"{url}/completion", {"prompt": prompt, "n_predict": n,
                                        "cache_prompt": False, "temperature": 0,
                                        "ignore_eos": True})["timings"]
        samples.append(1.0 / t["predicted_per_second"])
        prompt_n = t["prompt_n"]
    if len(samples) > 1:
        NOISE.append(max(samples) / min(samples) - 1)
    return min(samples), prompt_n


def thread_candidates(hw):
    """Thread counts worth trying: one per physical core and, on a hybrid CPU,
    one per performance core."""
    counts = [hw.cpu_threads]
    perf = hardware.performance_cores()
    if perf and perf < hw.cpu_threads:
        counts.append(perf)
    return counts


def pick_threads(server, model_path, counts):
    """Time CPU-only generation with each thread count; return the fastest."""
    if len(counts) < 2:
        return counts[0]
    speeds = {}
    for n in counts:
        with serve(server, model_path, 0, n) as url:
            speeds[n] = 1 / gen(url, PROMPT, n=N_GEN, repeats=2)[0]
    best = max(speeds, key=speeds.get)
    print("Threads : " + ", ".join(f"{n} -> {s:.1f} tok/s" for n, s in speeds.items())
          + f" (CPU only) -> using {best}")
    return best


def disk_random_bw(path, size, block=128 << 10, threads=6, total=512 << 20):
    """Random reads of the kernel's read-ahead size from several threads: how MoE
    experts that are not in RAM come in (mmap page faults while generating)."""
    import random
    import threading
    n = total // block // threads
    files = [UncachedFile(path) for _ in range(threads)]     # one handle per thread

    def work(seed):
        r = random.Random(seed)
        f = files[seed]
        for _ in range(n):
            f.read_at(block, r.randrange(0, size - block) // ALIGN * ALIGN)
    try:
        t0 = time.time()
        ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return n * threads * block / (time.time() - t0)
    finally:
        for f in files:
            f.close()


def random_read_file(extra=()):
    """The biggest GGUF file we own (Linux eviction needs write access on kernel 7): random
    reads over a span of many GB, like a big model's experts. A small file just
    written may still sit in the drive's own cache and read far too fast (2.8 vs 1.6
    GB/s measured)."""
    from .gguf_reader import shard_paths
    files = set()
    for p in list(extra) + [p for _, p in local_models()]:
        for s in shard_paths(p):
            if os.path.isfile(s) and os.access(s, os.W_OK):
                files.add(s)
    files = sorted(files, key=os.path.getsize)
    return files[-1] if files and os.path.getsize(files[-1]) >= 4 << 30 else None


def disk_read_bw(directory, size=1 << 30, big_file=None):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"probe-{os.getpid()}.bin")
    chunk = os.urandom(16 << 20)
    try:
        with open(path, "wb") as f:
            for _ in range(size // len(chunk)):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        t0 = time.time()
        with UncachedFile(path) as f:
            offset = 0
            while offset < size:
                got = f.read_at(len(chunk), offset)
                if not got:
                    break
                offset += got
        seq = size / (time.time() - t0)
        if big_file:
            return seq, disk_random_bw(big_file, os.path.getsize(big_file))
        return seq, disk_random_bw(path, size)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def local_dense_models():
    """(size, path, profile) of local dense GGUF models, smallest first."""
    cands = {}
    for name, blob in set(local_models()):
        try:
            p = planner.profile(read_gguf(blob))
        except (OSError, ValueError):
            continue
        if not p.is_moe:
            cands[blob] = (p.total_bytes, blob, p)
    return sorted(cands.values(), key=lambda c: c[0])


def pick_model(hw, explicit=None):
    """Smallest local model that fits entirely on the GPU (or just the smallest)."""
    if explicit:
        return resolve(explicit)
    cands = []
    for name, blob in set(local_models()):
        try:
            p = planner.profile(read_gguf(blob))
        except (OSError, ValueError):
            continue
        if p.is_moe:
            continue
        cands.append((p.total_bytes, blob, p))
    if not cands:
        sys.exit("no local GGUF model found. Pass --model path/to/model.gguf, or download "
                 "a small one first:\n  dofit run hf:Qwen/Qwen3-0.6B-GGUF:Q8_0")
    # Prefer full-attention models: with sliding-window attention the KV cache
    # barely grows with context, so the depth measurements carry little signal.
    cands.sort(key=lambda c: (any(c[2].is_swa), c[0]))
    vram = max(0, hw.vram_free - planner.GPU_RESERVE)
    for size, blob, p in cands:
        if not hw.gpus or planner.evaluate(p, hw, p.n_slots, 0, 8192, "f16").gpu_bytes <= vram:
            return blob
    return cands[0][1]


def disk_only(mid, a, hint=""):
    """Measure only the disk (no llama-server installed yet) and keep any earlier results."""
    print(f"Machine : {mid}")
    print("llama-server was not found, so only the disk is measured now. Model speeds need it:")
    if hint:
        print("          " + hint.strip().replace("\n", "\n          "))
    t0 = time.time()
    files = [a.disk_file] if a.disk_file else []
    big = random_read_file(files)
    disk_bw, disk_rand_bw = disk_read_bw(os.path.expanduser(os.path.join("~", ".cache", "dofit")),
                                         big_file=big)
    print(f"Disk    : {disk_bw/1e9:.2f} GB/s sequential, {disk_rand_bw/1e9:.2f} GB/s random "
          "(MoE experts that do not fit in RAM)")
    if not big:
        print("          (random reads used a small scratch file and may read too fast; "
              "pass --disk-file with a big model of yours)")
    entry = planner.load_calibration(mid) or {}
    entry.update(disk_bw=disk_bw, disk_rand_bw=disk_rand_bw)
    entry.setdefault("time", time.strftime("%F %T"))
    planner.save_calibration(mid, entry)
    print(f"Saved the disk speeds to {planner.CAL_PATH} ({time.time() - t0:.0f} s). Run `dofit probe` "
          f"again after installing llama.cpp to measure model speeds too.")
    return 0


def distinct_dense(path, p):
    """Local dense models under 6 GiB clearly heavier per layer than `p` (other copies of the
    same model, e.g. one in Ollama and one in dofit's folder, do not count), lightest first."""
    per_layer = p.total_bytes / p.n_layers
    out = [(b, q) for _, b, q in local_dense_models()
           if b != path and q.total_bytes < 6 * 1024**3
           and q.total_bytes / q.n_layers > 1.8 * per_layer]
    return out


def cpu_terms(q, hw, ngl, depth, entry, overhead, attn_bw):
    """For one run: (seconds that do not depend on the CPU fit, layers on the CPU, bytes the
    CPU reads per token)."""
    slots = q.n_slots
    start = slots - ngl
    gpu_layers = [i for i in range(q.n_layers) if i >= start]
    cpu_layers = [i for i in range(q.n_layers) if i < start]
    b = planner.evaluate(q, hw, ngl, 0, 2048, "f16", depth=depth).breakdown
    gpu_bw = entry.get("gpu_bw", planner.CAL["gpu_bw"])
    fixed = (overhead + (b["read_gpu"] + planner.kv_bytes(q, depth, "f16", gpu_layers)) / gpu_bw
             + planner.kv_bytes(q, depth, "f16", cpu_layers) / attn_bw)
    n_cpu = len(cpu_layers) + (0 if ngl >= 1 else 1)
    return fixed, n_cpu, b["read_cpu"] + b["cpu_extra"]


def fit_cpu(rows, n_models, same_format=False):
    """rows: (model, fixed s, CPU layers, CPU bytes, measured s). Fits one per-layer cost
    shared by all models and one bandwidth per model (relative least squares). same_format:
    the models are stored in the same format (e.g. both Q8_0), so with CPU-only runs alone
    they may be assumed to read at the same speed.
    Returns (per-layer s, [bandwidth per model], fitted?). When the runs cannot separate the
    two, the default cost is used, capped so it explains at most half of any run's CPU time."""
    rows = [r for r in rows if r[4] - r[1] > 0]

    def bandwidths(x):
        bws, err = [], 0.0
        for m in range(n_models):
            mine = [r for r in rows if r[0] == m]
            # minimise sum(((n x + R u) / y - 1)^2) over u, y = measured - fixed
            num = sum(r[3] / (r[4] - r[1]) * (1 - r[2] * x / (r[4] - r[1])) for r in mine)
            den = sum((r[3] / (r[4] - r[1])) ** 2 for r in mine) or 1.0
            u = max(1e-15, num / den)
            bws.append(1 / u)
            err += sum(((r[2] * x + r[3] * u) / (r[4] - r[1]) - 1) ** 2 for r in mine)
        return bws, err

    def fallback():
        x = min([planner.cpu_layer_cost()]
                + [0.5 * (r[4] - r[1]) / r[2] for r in rows if r[2]])
        return x, bandwidths(x)[0], False

    def shared():
        """No GPU (phones): one CPU-only run per model. Fit the per-layer cost with one
        bandwidth shared by the models (the bandwidths are then given per model as above)."""
        def err(x):
            ys = [r[4] - r[1] for r in rows]
            num = sum(r[3] / y * (1 - r[2] * x / y) for r, y in zip(rows, ys))
            den = sum((r[3] / y) ** 2 for r, y in zip(rows, ys)) or 1.0
            u = max(1e-15, num / den)
            return sum(((r[2] * x + r[3] * u) / y - 1) ** 2 for r, y in zip(rows, ys)), u
        e, x = min((err(k * 1e-5)[0], k * 1e-5) for k in range(0, 201))
        bw = 1 / err(x)[1]
        if not 5e9 < bw < 500e9:
            return fallback()
        return x, bandwidths(x)[0], True

    # Separable only from runs with a different share of CPU layers to CPU bytes: CPU-only
    # and half-GPU runs (the output layer moves to the GPU), best with two models.
    if not any(sum(1 for r in rows if r[0] == m) >= 2 for m in range(n_models)):
        # Without a GPU, two models of the same format with clearly different bytes per CPU
        # layer still separate the two if they read at the same speed (measured on a phone:
        # Qwen3 0.6B and 1.7B Q8_0, both 28 layers, 63 and 23 tok/s -> ~0 ms per layer).
        # Not across formats: Q4_K reads slower per byte than Q8_0 (P16v: 0.04 ms per layer
        # from that assumption, 0.18 ms from the full fit).
        ratios = [r[3] / r[2] for r in rows if r[2]]
        if same_format and len({r[0] for r in rows}) >= 2 and max(ratios, default=1) > 1.8 * min(ratios, default=1):
            return shared()
        return fallback()
    best = min((bandwidths(k * 1e-5)[1], k * 1e-5) for k in range(0, 201))
    bws = bandwidths(best[1])[0]
    if not 0 < best[1] < 2e-3 or not all(5e9 < b < 500e9 for b in bws):
        return fallback()
    return best[1], bws, True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit probe")
    ap.add_argument("--model", help="GGUF path or Ollama name (default: smallest local)")
    ap.add_argument("--server", help="path to llama-server (default: auto-detect)")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--save-anyway", action="store_true",
                    help="save the results even if they varied a lot or the machine was in a "
                         "power-saving state")
    ap.add_argument("--disk-file", help="a big model file of yours (>= 4 GB) for the random-read "
                    "test (default: the biggest one dofit finds)")
    a = ap.parse_args(argv)
    hw = hardware.detect()
    mid = hardware.machine_id(hw)
    try:
        a.server = find_server(a.server)
    except SystemExit as e:   # no llama-server: the disk test does not need one
        if a.server:
            raise
        return disk_only(mid, a, hint=str(e.code or ""))
    threads = a.threads or hw.cpu_threads
    path = pick_model(hw, a.model)
    p = planner.profile(read_gguf(path))
    L = p.n_layers
    print(f"Machine : {mid}")
    print(f"Model   : {p.name} ({gb(p.total_bytes)}) -> {path}")
    state = hardware.machine_state(hw)
    limits = hardware.speed_warnings(state)
    for m in limits:
        print(f"WARNING : {m}")
    if limits and not a.save_anyway:
        print("          Measuring anyway, but the results will not be saved: estimates would "
              "assume this slower state. Fix it and run again (or add --save-anyway).")
    t_start = time.time()
    if not a.threads:   # hybrid CPUs: slow cores can hold the fast ones back
        threads = pick_threads(a.server, path, thread_candidates(hw))
    entry = {"time": time.strftime("%F %T"), "model": p.name, "threads": threads,
             "best_threads": threads, "state": {k: state[k] for k in (
                 "on_ac_power", "power_profile", "gpu_power_w", "gpu_default_power_w")
                 if k in state}}

    if hw.gpus:
        # Two models of different size, both fully on the GPU: time per token is
        # overhead + bytes/bandwidth, so two sizes pin down both numbers.
        vram = max(0, hw.vram_free - planner.GPU_RESERVE)
        fits = [(b, q) for _, b, q in local_dense_models()
                if planner.evaluate(q, hw, q.n_slots, 0, 2048, "f16").gpu_bytes <= vram]
        if not fits:
            sys.exit("the GPU probe needs a small dense (non-MoE) model that fits entirely on "
                     "the GPU, and none was found. Download one first, e.g.:\n"
                     "  dofit run hf:Qwen/Qwen3-0.6B-GGUF:Q8_0")
        fits.sort(key=lambda c: (c[0] != path, c[1].total_bytes))
        gpu_models = fits[:1] + [c for c in fits[1:]
                                 if c[1].total_bytes > 1.4 * fits[0][1].total_bytes][-1:]
        pts = []
        for mpath, q in gpu_models:
            with serve(a.server, mpath, q.n_slots, threads, n_ctx=2048) as url:
                t, n_ctx_used = gen(url, SHORT_PROMPT)
            b = planner.evaluate(q, hw, q.n_slots, 0, 2048, "f16",
                                 depth=n_ctx_used + N_GEN // 2).breakdown
            g = b["read_gpu"] + planner.kv_bytes(q, n_ctx_used + N_GEN // 2, "f16",
                                                 range(q.n_layers))
            pts.append((g, t))
            print(f"GPU     : {q.name}: {1/t:.1f} tok/s ({g/1e9:.2f} GB read per token)")
        gpu_bw = overhead = None
        if len(pts) == 2 and pts[1][1] > pts[0][1]:
            gpu_bw = (pts[1][0] - pts[0][0]) / (pts[1][1] - pts[0][1])
            overhead = pts[0][1] - pts[0][0] / gpu_bw
        if not gpu_bw or not (20e9 < gpu_bw < 10e12) or not (0 <= overhead < 0.02):
            overhead = planner.TOKEN_OVERHEAD  # one model only: keep default overhead
            gpu_bw = pts[0][0] / max(1e-6, pts[0][1] - overhead)
            print("          (single-model GPU fit: per-token overhead kept at default)")
        entry.update(gpu_bw=gpu_bw, token_overhead=overhead,
                     gpu_raw=[{"bytes": g, "tok_s": 1 / t} for g, t in pts])
        print(f"          -> {gpu_bw/1e9:.0f} GB/s effective, {overhead*1e3:.1f} ms fixed per token")
    else:
        overhead = 2e-3  # sampling + HTTP only; no kernel launches
        entry["token_overhead"] = overhead

    # CPU decode speed per byte differs between models (quantization, architecture), and each
    # layer on the CPU adds a fixed cost (thread sync, the hand-over from the GPU). Two models
    # of different layer weight, each CPU-only and half on the GPU, separate the two.
    others = distinct_dense(path, p)
    if not hw.gpus:   # CPU-only runs separate the two only for models of the same format
        others = [o for o in others if o[1].quant == p.quant] or others
    cpu_models = [(path, p)] + others[-1:]
    vram = max(0, hw.vram_free - planner.GPU_RESERVE) if hw.gpus else 0
    attn_bw = planner.CAL["cpu_attn_bw"]
    runs = []        # (model index, ngl, measured s/token, depth)
    for i, (mpath, q) in enumerate(cpu_models):
        with serve(a.server, mpath, 0, threads) as url:
            # chat-shaped request (~100-token prompt, 128 tokens out): a 9-token
            # burst overstates real CPU speed by ~25%
            t_cpu, n_short = gen(url, PROMPT, n=128, repeats=2)
            if i == 0:  # CPU attention speed from a second, deeper run
                t_deep, n_deep = gen(url, LONG_PROMPT, n=32, repeats=2)
        runs.append((i, 0, t_cpu, n_short + 64))
        if i == 0:
            kvq = lambda d: planner.kv_bytes(q, d, "f16", range(q.n_layers))
            d_kv = kvq(n_deep + 16) - kvq(n_short + 64)
            if t_deep > t_cpu and d_kv > 0:
                attn_bw = d_kv / (t_deep - t_cpu)
            entry["cpu_attn_bw"] = attn_bw
            print(f"CPU     : attention {1/t_cpu:.1f} -> {1/t_deep:.1f} tok/s from {n_short} "
                  f"to {n_deep} ctx -> KV processed at {attn_bw/1e9:.1f} GB/s")
        print(f"CPU     : {q.name}, CPU only: {1/t_cpu:.1f} tok/s")
        half = q.n_slots // 2
        if hw.gpus and planner.evaluate(q, hw, half, 0, 2048, "f16").gpu_bytes <= vram:
            with serve(a.server, mpath, half, threads, n_ctx=2048) as url:
                t_half, n_half = gen(url, PROMPT, n=128, repeats=2)
            runs.append((i, half, t_half, n_half + 64))
            print(f"CPU     : {q.name}, {q.n_slots - half} of {q.n_slots} layers on the CPU: "
                  f"{1/t_half:.1f} tok/s")
    models = [q for _, q in cpu_models]
    rows = [(i, *cpu_terms(models[i], hw, ngl, depth, entry, overhead, attn_bw), t)
            for i, ngl, t, depth in runs]
    layer_s, bws, fitted = fit_cpu(rows, len(models),
                                   same_format=len({q.quant for q in models}) == 1)
    entry["cpu_layer_s"] = layer_s       # always: the bandwidths were derived with it
    if not fitted:
        print(f"          the per-layer cost could not be separated from the bandwidth here "
              f"(a second small model of the same format helps, e.g. "
              f"`dofit run hf:Qwen/Qwen3-1.7B-GGUF:Q8_0` next to Qwen3-0.6B Q8_0); "
              f"assumed {layer_s*1e3:.2f} ms")
    cpu_bw = (bws[0] * bws[-1]) ** 0.5  # geometric mean
    spread = max(bws) / min(bws) - 1
    entry.update(cpu_bw=cpu_bw, cpu_spread=spread,
                 cpu_raw={q.name: {"bw": bw} for q, bw in zip(models, bws)})
    print(f"          -> {cpu_bw/1e9:.1f} GB/s"
          + (f" (model-to-model spread {spread:.0%})" if len(bws) > 1 else "")
          + f", {layer_s*1e3:.2f} ms per layer on the CPU")

    disk_bw, disk_rand_bw = disk_read_bw(os.path.normpath(os.path.expanduser("~/.cache/dofit")),
                                         big_file=random_read_file(
                                             [a.disk_file] if a.disk_file else [path]))
    entry.update(disk_bw=disk_bw, disk_rand_bw=disk_rand_bw)
    print(f"Disk    : {disk_bw/1e9:.2f} GB/s sequential, {disk_rand_bw/1e9:.2f} GB/s random "
          "(MoE experts that do not fit in RAM)")
    if not random_read_file([a.disk_file] if a.disk_file else [path]):
        print("          (random reads used a small scratch file and may read too fast; "
              "pass --disk-file with a big model of yours)")

    noise = max(NOISE) if NOISE else 0.0
    entry["noise"] = noise
    unstable = noise > UNSTABLE
    if noise > 0.10:
        print(f"WARNING : measurements varied up to {noise:.0%} between repeats; the machine "
              "is busy or changing power state (power-saving mode, battery, heat). Close "
              "heavy apps, plug in, choose the performance or balanced mode, and run again.")
    else:
        print(f"Stable  : repeats agreed within {noise:.0%}")
    if (unstable or limits) and not a.save_anyway:
        why = f"they varied up to {noise:.0%}" if unstable else "of the power state above"
        print(f"NOT SAVED: these results are not reliable because {why}; the previous "
              f"calibration (if any) stays. Add --save-anyway to keep them. "
              f"({time.time() - t_start:.0f} s)")
        return 1
    planner.save_calibration(mid, entry)
    print(f"Saved to {planner.CAL_PATH} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
