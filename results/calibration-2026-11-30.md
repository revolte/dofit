# Calibration run — 2026-11-30

Machine: RTX 4050 Laptop 6 GB (CUDA 13.2, driver 595.99), Core Ultra 7 155H, 14.6 GB RAM.
llama.cpp f6621d0 (built locally, CUDA, sm_89). Flags: -fa on -np 1, 22 threads.
Raw data: results/bench.jsonl

| model | ngl | ctx | kv | GPU MiB pred/meas | err | tok/s pred/meas | err |
|---|---|---|---|---|---|---|---|
| qwen3:4b  | 37 | 8192   | f16  | 3613 / 3613 | -0%  | 51.0 / 51.0 | -0%  |
| gemma3:4b | 35 | 8192   | f16  | 2790 / 2792 | -0%  | 51.1 / 50.3 | +2%  |
| qwen3:8b  | 37 | 8192   | q8_0 | 5368 / 5368 | -0%  | 29.5 / 29.5 | -0%  |
| gemma3:4b | 35 | 131072 | q8_0 | 4473 / 4486 | -0%  | 51.1 / 49.2 | +4%  |
| qwen3:4b  | 37 | 32768  | q8_0 | 5022 / 5020 | +0%  | 51.0 / 49.6 | +3%  |
| qwen3:4b  | 0  | 8192   | f16  |   85 /   98 | -14% | 12.5 / 13.3 | -6%  |
| qwen3:8b  | 19 | 8192   | q8_0 | 2996 / 2999 | -0%  | 12.2 / 12.2 | -0%  |
| qwen3:8b  | 28 | 8192   | q8_0 | 4169 / 4172 | -0%  | 17.2 / 16.2 | +6%  |
| gemma3:4b | 12 | 16384  | f16  | 1440 / 1443 | -0%  | 19.1 / 17.1 | +12% |

## Fixes found by measuring
- `-ngl` counts the output head as slot n_layer (llama-model.cpp: i_gpu_start = n_layer+1-ngl).
- Tied embeddings: output head is a GPU copy of token_embd.
- SWA layers cache pad256(window + n_ubatch) cells (gemma3: 5 of 6 layers).
- Compute buffer = 512*4*(3*n_ff + 4*n_embd) + 9.4*n_ctx*512 - 29.6 MiB.
- CUDA context overhead beyond buffers: 100-150 MiB (reserve 300 MiB).
- Speed: t = 4.6 ms + gpu_bytes/166 GB/s + cpu_bytes/39.4 GB/s + 0.33 ms per CPU layer.

## Caveats
- Speed constants are fitted on this machine (in-sample except qwen3:8b@28, gemma3:4b@12).
  Other GPUs/CPUs need their own bandwidth numbers (next step: derive from specs or a quick probe).
- Only dense models tested. MoE (--n-cpu-moe) path is unvalidated.
- Memory model is hardware-independent and should transfer; speed model does not.

# MoE: Qwen3-30B-A3B (Thinking 2507, Q4_K_M, 17.3 GiB, 128 experts / 8 active)

Free RAM during tests: ~6.5 GB (other apps use ~8 GB). GPU: 5.6 GB free.
Model copied to ~/llm-models (a file we own): on kernel 7.0, mincore/cachestat hide page-cache
state for files you can't write, so Ollama's blob can't be used for cold-cache tests.

| config | GPU MiB pred/meas | tok/s pred/meas | long prompt (1841 tok) |
|---|---|---|---|
| -ngl 49 --n-cpu-moe 37 (planner pick), warm | 5410 / 5378 | 18.7 / 19.4 | 96.5 tok/s |
| same, **cold page cache** | 5410 / 5378 | 18.7 / 19.5 | — |
| --n-cpu-moe 44 | 2944 / 2912 | 12.5 / 14.2 | 83.5 tok/s |
| --n-cpu-moe 44 --moe-cache-mib 1200 | — | (not modelled) / 6.7 | 87.4 tok/s |
| --n-cpu-moe 44 --moe-cache-mib 2300 | — | (not modelled) / 8.9 | 79.2 tok/s |
| --n-cpu-moe 44 --moe-cache-mib 2300 --moe-cache-cpu-share 1 | — | (not modelled) / 17.4 | 89.0 tok/s |

## Findings
- A 30B model generates at ~19 tok/s on a 6 GB GPU with ~6.5 GB free RAM, even from a cold start.
- Experts are mmapped and paged in lazily: after a cold run only 6.7 of 17.3 GiB were resident.
  RAM need is the *working set* (~50% of CPU expert bytes here), not the full expert size.
- Each layer with CPU experts costs ~0.52 ms per token (GPU->CPU->GPU hand-off).
- MoE compute buffer is larger with CPU experts: ~ one expert tensor + 40 MiB extra (226 vs 60 MiB).
- `--moe-cache-mib` (GPU expert cache) is slower than a static split at equal VRAM on this machine;
  default miss handling uploads experts over PCIe every token. Not recommended by modelfit for now.
- Prompt processing is the weak point: ~20-35 tok/s for short prompts, ~90 tok/s for long ones
  (vs 1000-2000 tok/s when a model fits on the GPU). Long chats/RAG will feel slow to start.

## Caveats
- MoE constants (0.52 ms/layer, 50% working set, quadratic miss) come from ONE model on ONE machine.

# Probe (`python3 -m modelfit probe`, ~70 s) — validation, evening session

Probe = 2 models fully on GPU (overhead + bandwidth), 2 models CPU-only with a chat-shaped
request + one deep-context run (CPU weights + CPU attention speed), disk read, stability check.
Saved per machine in ~/.config/modelfit/calibration.json; planner loads it automatically.

| config | measured | predicted (probe cal.) | error |
|---|---|---|---|
| qwen3:4b full GPU | 60.8 | 60.4 | -1% |
| qwen3:8b full GPU | 34.9 | 35.3 | +1% |
| gemma3:4b full GPU | 60.4 | 60.3 | -0% |
| same three at ~1.9k context | 54.7 / 32.6 / 56.1 | 56.0 / 34.5 / 57.1 | +2..+6% |
| qwen3:30b-a3b MoE (37 CPU-expert layers) | 14.7 | 15.3 | +4% |
| qwen3:4b CPU only | 14.9 | 19.2 | +29% |
| qwen3:8b ngl 19 / 28 | 14.9 / 21.1 | 18.7 / 24.3 | +26% / +15% |
| gemma3:4b ngl 12 | 24.3 | 27.0 | +11% |

GPU-side prediction transfers well. CPU-side does not on this laptop: the same CPU measurement
swings ±20% between back-to-back runs (hybrid P/E cores, dynamic boost); the probe flags it.

## Other findings this session
- Threads = physical cores (16) instead of all 22 hardware threads: +25-47% on every config
  that uses the CPU (hyper-threads compete for memory bandwidth). Now modelfit's default.
- `-lv 4` (needed to read buffer sizes) slows CPU generation ~17%: bench now measures memory
  and speed in two separate server starts. Earlier CPU-side bench numbers were biased low.
- CPU attention processes the KV cache at only ~11-14 GB/s: CPU layers slow down sharply as a
  chat grows (qwen3:4b CPU-only: 18.7 tok/s empty -> 9.3 tok/s at 4k context). GPU barely slows.
- Same laptop, same config: ~15% faster in the evening than in the morning (power/thermal state).
- MoE speed collapses when free RAM shrinks: 19.4 tok/s with ~6.5 GB free vs 10.3 with ~5 GB.
