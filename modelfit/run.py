"""Plan and launch a model with llama-server in one command.

  modelfit run <model.gguf | ollama-name | hf:repo:QUANT> [--ctx N] [--port 8080] [--dry-run]
                          [-- extra llama-server flags]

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

from . import hardware, hf, planner
from .bench import _get, _supports, find_server
from .cli import gb, resolve
from .gguf_reader import read_gguf

MiB = 1024 ** 2
LOG_DIR = os.path.expanduser("~/.cache/modelfit")
OOM_MARKERS = ("out of memory", "cudaMalloc failed", "failed to allocate",
               "unable to allocate", "ErrorOutOfDeviceMemory", "failed to load model")


def back_off(p, hw, plan):
    """One step less GPU memory, or None if there is nothing left to move."""
    L = p.n_layers
    if p.is_moe and plan.ngl == p.n_slots and plan.n_cpu_moe < L:
        step = max(1, L // 12)
        return planner.evaluate(p, hw, plan.ngl, min(L, plan.n_cpu_moe + step),
                                plan.n_ctx, plan.kv_type)
    if plan.ngl > 0:
        step = max(1, (L + 1) // 10)
        return planner.evaluate(p, hw, max(0, plan.ngl - step), plan.n_cpu_moe,
                                plan.n_ctx, plan.kv_type)
    return None


def describe(p, plan):
    lo, hi = planner.speed_range(plan)
    ws = plan.breakdown.get("ram_working_set", plan.ram_bytes)
    print(f"  plan   : {plan.strategy}")
    print(f"  memory : GPU {gb(plan.gpu_bytes)}, RAM {gb(min(ws, plan.ram_bytes))}"
          + (f" (+{gb(plan.ram_bytes - ws)} paged from disk as needed)"
             if ws < plan.ram_bytes else ""))
    print(f"  context: {plan.n_ctx} tokens, KV cache {plan.kv_type}")
    print(f"  speed  : ~{plan.est_tok_s:.0f} tok/s (likely {lo:.0f}-{hi:.0f}), "
          f"~{plan.est_tok_s_long:.0f} tok/s once the chat reaches "
          f"{planner.DEPTH_LONG // 1024}k tokens")
    for n in plan.notes:
        print(f"  note   : {n}")


def launch(cmd, log_path, port, host, timeout=900):
    """Start llama-server; return (proc, None) once healthy or (proc, log tail)."""
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    while True:
        if proc.poll() is not None:
            log.close()
            with open(log_path, errors="replace") as f:
                return proc, f.read()[-3000:]
        try:
            if _get(f"http://{probe_host}:{port}/health")[0] == 200:
                return proc, None
        except OSError:
            pass
        if time.time() - t0 > timeout:
            proc.terminate()
            return proc, f"timed out after {timeout // 60} minutes while loading"
        time.sleep(0.5)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="modelfit run",
                                 description="Plan and launch a model with llama-server.")
    ap.add_argument("model", help="GGUF path, Ollama model name, or hf:<repo>:<quant>")
    ap.add_argument("--ctx", type=int, help="context length (default 8192)")
    ap.add_argument("--kv", choices=list(planner.KV_BYTES), help="force KV cache type")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to allow other devices on your network")
    ap.add_argument("--threads", type=int, help="default: one per physical core")
    ap.add_argument("--vram-reserve", type=int, default=planner.GPU_RESERVE // MiB,
                    metavar="MB", help="GPU memory to leave free (default %(default)s)")
    ap.add_argument("--retries", type=int, default=4,
                    help="back-off steps to try if the GPU runs out of memory")
    ap.add_argument("--server", help="path to llama-server")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and command only")
    a = ap.parse_args(argv)

    variant = None
    if a.model.startswith("hf:"):
        try:
            variant = hf.find_variant(a.model[3:])
        except (ValueError, OSError) as e:
            sys.exit(f"cannot use {a.model}: {e}")
        path = f"{variant.repo}/{variant.files[0][0]}"
    else:
        path = resolve(a.model)
    server = None if a.dry_run else find_server(a.server)
    hw = hardware.detect()
    planner.load_calibration(hardware.machine_id(hw))
    threads = a.threads or hw.cpu_threads
    if variant:
        p, _ = hf.fetch_profile(variant)  # exact plan from the remote header
    else:
        p = planner.profile(read_gguf(path))
    plan, _ = planner.make_plan(p, hw, n_ctx=a.ctx, kv_type=a.kv,
                                vram_reserve=a.vram_reserve * MiB)

    print(f"modelfit: {p.name} ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
    free = f"RAM {gb(hw.ram_available)} free"
    if hw.gpus:
        free += f", GPU {gb(hw.vram_free)} free"
    print(f"  machine: {free}, {threads} threads | speed calibration: {planner.CAL['source']}")
    describe(p, plan)
    if plan.disk_streaming and not p.is_moe:
        print("  WARNING: this model is larger than your free memory and will run very "
              "slowly. Consider a smaller quantization.")

    def command(pl):
        args = pl.server_args(path, threads)
        if variant:  # llama-server downloads (and caches) the exact file itself
            args = ["-hf", variant.repo, "-hff", variant.files[0][0]] + args[2:]
        cmd = [server or "llama-server"] + args
        cmd += ["--host", a.host, "--port", str(a.port)]
        if server and _supports(server, "--fit"):
            cmd += ["--fit", "off"]  # we already decided the fit
        return cmd + extra

    if a.dry_run:
        print("  command:", shlex.join(command(plan)))
        return 0

    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "llama-server.log")
    for attempt in range(a.retries + 1):
        cmd = command(plan)
        print(f"Starting llama-server (log: {log_path}) ...", flush=True)
        t0 = time.time()
        if variant and attempt == 0:
            print(f"  (first run downloads {variant.size / 1e9:.1f} GB into the Hugging Face cache (~/.cache/huggingface/hub); "
                  f"progress in the log)", flush=True)
        proc, failure = launch(cmd, log_path, a.port, a.host,
                               timeout=6 * 3600 if variant else 900)
        if failure is None:
            break
        if not any(m.lower() in failure.lower() for m in OOM_MARKERS):
            print("llama-server failed to start:\n" + failure[-1500:])
            return 1
        smaller = back_off(p, hw, plan) if attempt < a.retries else None
        if smaller is None:
            print("Out of GPU memory and nothing left to move off the GPU. "
                  "Try --ctx with a smaller value or a smaller model.\n" + failure[-800:])
            return 1
        change = (f"experts of {plan.n_cpu_moe} -> {smaller.n_cpu_moe} layers in RAM"
                  if smaller.n_cpu_moe != plan.n_cpu_moe
                  else f"GPU layers {plan.ngl} -> {smaller.ngl}")
        print(f"  GPU ran out of memory; backing off: {change}")
        plan = smaller

    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"Ready in {time.time() - t0:.0f} s: http://{host}:{a.port}  "
          f"(chat in the browser, or OpenAI-compatible API at /v1/chat/completions)")
    print("Press Ctrl+C to stop.", flush=True)

    def _stop(signum, frame):
        raise KeyboardInterrupt
    # SIGTERM (kill, systemd, docker) and SIGHUP (terminal closed) must also stop
    # llama-server, or it would keep running and hold the GPU memory.
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return proc.wait()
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
