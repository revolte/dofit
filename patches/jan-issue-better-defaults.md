Posted 2026-12-04: https://github.com/janhq/jan/issues/9762

Title: idea: better llama.cpp defaults for models bigger than VRAM (fit as fallback, larger ubatch for MoE, MTP auto)

**Version:** Jan 0.8.8 (AppImage, bundled engine b11669, CUDA 13.2), Linux

## Problem

With default settings, Jan cannot load a MoE model that is bigger than the GPU, even when the
machine has plenty of RAM for it. Example: Qwen3.6-35B-A3B (UD-IQ4_NL with MTP heads, 18.5 GB) on an
RTX 2000 Ada Laptop (8 GB VRAM) with 30 GB RAM:

```
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 16747.34 MiB on device 0: cudaMalloc failed: out of memory
E llama_model_load: error loading model: unable to allocate CUDA0 buffer
```

With **Fit** turned on, the same model loads and runs at ~28-31 tok/s. A user who doesn't know about the
Fit setting only sees an error. I understand Fit was turned off by default after reports in 0.8
(#8236), so here is a narrower proposal, with measurements.

## Proposal

1. **Use fit as a fallback, not globally.** When the model would not fit in VRAM (the RED/YELLOW
   case of `isModelSupported`), or after a `cudaMalloc failed: out of memory` at load time, load
   with `fit = on`. Jan already sets `ctx-size` explicitly, and fit only changes unset arguments,
   so the context size stays Jan's choice; fit only decides `-ngl` / which experts go to the CPU
   (checked with `llama-fit-params`: the output keeps `-c 8192` and adds only `-ngl` and `-ot`).
2. **`ubatch_size = 2048` (with `batch_size = 2048`) for MoE models whose experts are partly on the CPU.**
   Prompt processing of a ~4,900-token prompt goes from ~295 tok/s at the default 512 to
   665-985 tok/s. Generation speed is unchanged. The cost is a larger compute buffer on the GPU,
   which fit accounts for when it runs after the ubatch is set.
3. **Turn on MTP automatically for models with embedded MTP heads** (`mtp_layers > 0`), with one
   slot. Generation went from ~28-29 to ~33 tok/s (+15%), draft acceptance ~64%. (#9183 showed
   MTP is slow with 4 slots; with 1 slot it is a clear gain here.)

## Measurements

Machine: ThinkPad P16v Gen 1, i9-13900H, 30 GB RAM, RTX 2000 Ada Laptop 8 GB, Linux, on mains power.
Same GGUF in every run, 8192 context, flash attention on, 6 threads, temperature 0, `ignore_eos`,
thinking off. Each request was sent twice with a fresh prefix so the prompt cache was not reused.
Jan was measured with its own `jan-llama-worker` and its own `router.preset.ini`; the rest with a
newer llama.cpp (b12921), which also has `--fit`.

| Setup | Loads | Long prompt (4,870 tok) | Generation | GPU |
|---|---|---|---|---|
| Jan defaults (fit off) | no, OOM | - | - | - |
| Jan + Fit on (ubatch 512) | yes | 300-395 tok/s | 30-33 tok/s | 6.6 GB |
| llama.cpp `--fit on`, ubatch 512 | yes | ~295 tok/s | ~28.5 tok/s | 6.8 GB |
| llama.cpp `--fit on`, ubatch 2048 | yes | 665-1000 tok/s | 28-30 tok/s | 6.9 GB |
| llama.cpp `--fit on`, ubatch 2048 + MTP | yes | 600-635 tok/s | 31-35 tok/s | 6.8 GB |

Note: this laptop drifts between a fast and a slow state (long-prompt reading ~985 vs ~665 tok/s,
sometimes within one run), so only runs done back to back are directly comparable. The ubatch
and MTP gains held in alternating (A-B-B-A) runs. I also compared fit's placement with a
hand-tuned `--n-cpu-moe` plan in A-B-B-A runs: they were within 2-4%, so fit's placement is good.
Whether experts of the first or the last layers go to the CPU made no difference.

I made these measurements with the help of an AI assistant (Claude); the numbers come from the
runs described above, and I can share the scripts and raw results.
