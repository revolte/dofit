"""Plan and launch a model with llama-server in one command.

  dofit run <model.gguf | ollama-name | hf:repo:QUANT> [--ctx N] [--port 8080] [--dry-run]
                          [--engine auto|ik|llama.cpp] [--mtp auto|on|off]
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

from . import engines, hardware, hf, planner
from .bench import _get, find_server
from .cli import gb, machine_warnings, resolve
from .gguf_reader import read_gguf

MiB = 1024 ** 2
LOG_DIR = os.path.normpath(os.path.expanduser("~/.cache/dofit"))
OOM_MARKERS = ("out of memory", "cudaMalloc failed", "failed to allocate",
               "unable to allocate", "ErrorOutOfDeviceMemory", "failed to load model")
BIND_MARKERS = ("couldn't bind", "address already in use", "failed to bind")


def back_off(p, hw, plan):
    """One step less GPU memory, or None if there is nothing left to move.
    First the big prompt batch goes back to 512 tokens: the compute buffers (main and
    MTP) shrink by hundreds of MiB, which moving layers off the GPU barely changes."""
    L = p.n_layers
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


MTP_MOE_BATCH_BUFFER = 420 * MiB


def launch_plan(p, hw, n_ctx, kv_type, mtp, vram_reserve, slots=1):
    """The plan `run` launches (and `jan` writes): make_plan with GPU memory set aside
    for what the plan itself does not count (the MTP layer and its buffers)."""
    reserve = vram_reserve
    if mtp:   # the MTP layer is loaded on the GPU on top of the plan
        reserve += int(p.total_bytes * p.n_nextn / max(1, p.n_layers + p.n_nextn))
        if p.is_moe:
            # the MTP context has its own compute buffer, sized by the batch: at the MoE
            # batch (2048) it needs 416 MiB (Qwen3.6, measured: start failed with OOM)
            reserve += MTP_MOE_BATCH_BUFFER
        if slots > 1:
            # measured 2026-12-01 (Qwen3.6 MTP, -np 2): the MTP draft pass ran out of GPU
            # memory mid-request with the default reserve; +1.2 GB per extra slot was stable.
            reserve += (slots - 1) * 1200 * MiB
    plan, _ = planner.make_plan(p, hw, n_ctx=n_ctx, kv_type=kv_type, vram_reserve=reserve)
    return plan


def parallel_slots(extra):
    """Number of server slots requested through extra flags (-np N / --parallel N)."""
    for flag in ("-np", "--parallel"):
        if flag in extra[:-1]:
            try:
                return int(extra[extra.index(flag) + 1])
            except ValueError:
                pass
    return 1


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


def launch(cmd, log_path, port, host, timeout=900, env=None):
    """Start llama-server; return (proc, None) once healthy or (proc, log tail)."""
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, **(env or {})))
    t0 = time.time()
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    while True:
        if proc.poll() is not None:
            log.close()
            with open(log_path, encoding="utf-8", errors="replace") as f:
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


LOOPBACK = ("127.0.0.1", "localhost", "::1")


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
    ap.add_argument("--server", help="path to llama-server (llama.cpp or ik_llama.cpp)")
    ap.add_argument("--engine", choices=["auto", "ik", "llama.cpp"], default="auto",
                    help="auto: llama.cpp, falling back to ik_llama.cpp")
    ap.add_argument("--mtp", choices=["auto", "on", "off"], default="auto",
                    help="speculative decoding with the model's MTP heads (auto: when present)")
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
        p, _ = hf.fetch_profile(variant)  # exact plan from the remote header
    else:
        p = planner.profile(read_gguf(path))
    kind, server = found[0]
    mtp = a.mtp == "on" or (a.mtp == "auto" and p.n_nextn > 0 and engines.supports_mtp(server))
    plan = launch_plan(p, hw, a.ctx, a.kv, mtp, a.vram_reserve * MiB, parallel_slots(extra))

    print(f"dofit: {p.name} ({p.n_params_b:.1f}B, {p.quant}, {gb(p.total_bytes)})")
    free = f"RAM {gb(hw.ram_available)} free"
    if hw.gpus:
        free += f", GPU {gb(hw.vram_free)} free"
    print(f"  machine: {free}, {threads} threads | speed calibration: {planner.CAL['source']}")
    machine_warnings(hw, indent="  ")
    describe(p, plan)
    print(f"  engine : {'ik_llama.cpp' if kind == 'ik' else 'llama.cpp'} ({server})"
          + ("  + MTP speculative decoding" if mtp else ""))
    if plan.disk_streaming and not p.is_moe:
        print("  WARNING: this model is larger than your free memory and will run very "
              "slowly. Consider a smaller quantization.")

    def command(pl):
        args = pl.server_args(path, threads)
        more, env = engines.engine_args(kind, server, pl, mtp)
        more += engines.safety_args(server, extra)
        cmd = [server] + args + ["--host", a.host, "--port", str(a.port)] + more
        return cmd + extra, env

    if variant:   # where the file is, or will be once downloaded
        path = (hf._existing_copy(variant.repo, *variant.files[0])
                or os.path.join(hf.MODELS, *variant.repo.split("/"), *variant.files[0][0].split("/")))
    if a.dry_run:
        cmd, env = command(plan)
        print("  command:", " ".join([f"{k}={v}" for k, v in env.items()] + [shlex.join(cmd)]))
        return 0

    if variant:
        have = hf._existing_copy(variant.repo, variant.files[0][0], variant.files[0][1])
        if not have:
            print(f"Downloading {variant.name} ({variant.size / 1e9:.1f} GB) to {hf.MODELS} "
                  f"(Ctrl+C stops; running the same command again resumes) ...", flush=True)
        try:
            path = hf.download(variant, out=sys.stdout)
        except (OSError, urllib.error.URLError) as e:
            sys.exit(f"download failed: {e}")
        except KeyboardInterrupt:
            print("\nDownload stopped; run the same command again to resume.")
            return 130
        print(f"  model file: {path}")
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "llama-server.log")
    attempt, bind_waits = 0, 0
    while True:
        cmd, env = command(plan)
        print(f"Starting {kind} llama-server (log: {log_path}) ...", flush=True)
        t0 = time.time()
        proc, failure = launch(cmd, log_path, a.port, a.host,
                               timeout=900, env=env)
        if failure is None:
            break
        low = failure.lower()
        if any(m in low for m in BIND_MARKERS) and bind_waits < 12:
            bind_waits += 1   # a server that just stopped can hold the port ~1 minute
            print(f"  port {a.port} is still being released; waiting ...", flush=True)
            time.sleep(5)
            continue
        if not any(m.lower() in low for m in OOM_MARKERS):
            if len(found) > 1:   # e.g. ik_llama.cpp cannot load this model: fall back
                print(f"  {kind} failed to start; trying {found[1][0]} instead")
                found.pop(0)
                kind, server = found[0]
                mtp = mtp and engines.supports_mtp(server)
                continue
            print("llama-server failed to start:\n" + failure[-1500:])
            return 1
        attempt += 1
        smaller = back_off(p, hw, plan) if attempt <= a.retries else None
        if smaller is None:
            print("Out of GPU memory and nothing left to move off the GPU. "
                  "Try --ctx with a smaller value or a smaller model.\n" + failure[-800:])
            return 1
        change = (f"experts of {plan.n_cpu_moe} -> {smaller.n_cpu_moe} layers in RAM"
                  if smaller.n_cpu_moe != plan.n_cpu_moe
                  else f"GPU layers {plan.ngl} -> {smaller.ngl}")
        print(f"  GPU ran out of memory; backing off: {change}")
        plan = smaller

    if a.host not in LOOPBACK and "--api-key" not in extra:
        print(f"  WARNING: --host {a.host} lets other devices on your network use this server, "
              f"and it has no password. Add one: dofit run MODEL --host {a.host} -- --api-key "
              f"SOME-SECRET (clients then send it as their API key).")
    host = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    if os.environ.get("DOFIT_GUI"):          # started by `dofit gui`: its chat is the way in
        print(f"Ready in {time.time() - t0:.0f} s: chat in the Dofit window "
              f"(other apps can use http://{host}:{a.port}/v1)", flush=True)
    else:
        print(f"Ready in {time.time() - t0:.0f} s: http://{host}:{a.port}  "
              f"(chat in the browser, or OpenAI-compatible API at /v1/chat/completions)")
        print("Press Ctrl+C to stop.", flush=True)

    def _stop(signum, frame):
        raise KeyboardInterrupt
    # SIGTERM (kill, systemd, docker) and SIGHUP (terminal closed) must also stop
    # llama-server, or it would keep running and hold the GPU memory.
    signal.signal(signal.SIGTERM, _stop)
    if hasattr(signal, "SIGHUP"):           # not on Windows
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
