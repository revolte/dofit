# Jan 0.8.8 vs modelfit run, ThinkPad P16v (RTX 2000 Ada 8 GB, 30 GB RAM), mains power

Model: Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf (18.5 GB MoE), same file for all. Requests: short question with
300 generated tokens, ~4870-token document with 200 generated tokens; temperature 0, ignore_eos,
thinking off; each twice with a new prefix (no prompt cache). Jan measured with its own bundled engine
(jan-llama-worker, llama.cpp router) and its own preset file, on a separate port.

| Setup | Loads | Long prompt read | Generation | Long request total | GPU | Server RAM |
|---|---|---|---|---|---|---|
| Jan defaults (fit off, ngl auto, ctx 8192) | no: cudaMalloc 16.7 GB OOM | - | - | - | - | - |
| Jan + "fit" on (llama.cpp --fit, target 1024 MiB) | yes, 4-5 s | 300-395 tok/s | 30-33 tok/s | 19-23 s | 6.6 GB | 18.2 GB |
| modelfit run (MTP, -ub 2048, n-cpu-moe 30) | yes, <1 s | ~700 tok/s | 33-35 tok/s | 12.9 s | 7.7 GB | 14.3 GB |
| modelfit run --mtp off (n-cpu-moe 28) | yes, <1 s | ~740 tok/s | 28-29 tok/s | 13.7 s | 7.5 GB | 13.2 GB |

Planner prediction without MTP: 28 tok/s, measured 28.5. Jan's second fit run (after modelfit) matched the
first within ~10% (prompt reading 300 vs 390 tok/s, generation 30-31 vs 31-33).
On battery (earlier, same day) everything was much slower: modelfit no-MTP 8.9 tok/s; avoid battery for benches.

Findings
- Jan's default cannot load a model bigger than VRAM: it turns llama.cpp's auto-fit off and leaves layer
  placement to llama.cpp's auto, which tries to put everything on the GPU.
- With fit on, llama.cpp's own placement generates ~8% faster than modelfit's no-MTP plan, with less VRAM.
  Unknown yet whether this is placement or Jan's newer llama.cpp build.
- modelfit's lead comes from prompt batches (-ub 2048: ~2x prompt reading) and MTP (+10-20% generation).
  Jan has both as settings (ubatch_size, MTP toggle), but both are off by default.
