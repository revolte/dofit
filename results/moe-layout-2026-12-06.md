# MoE layout: whole layers on GPU vs experts in RAM (P16v, 2026-12-06)

Machine: ThinkPad P16v, RTX 2000 Ada 8 GB (35 W), 6 CPU threads, 32 GB RAM; on AC,
battery full, performance profile. llama.cpp llama-server via `dofit bench`, q8_0 KV,
ctx 8192, order A-B-B-A (GPU 40 -> 61 C over the four runs).

Model: unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF Q4_K_M (18.6 GB, 128 experts, 8 active).

| layout | start tok/s | ~1.9k tokens in | prompt tok/s (long) | GPU |
|---|---|---|---|---|
| A: 20/49 whole layers on GPU (old pick) | 23.3 / 23.4 | 17.3 / 18.2 | 449 / 455 | 8.06 GB |
| B: 49/49 on GPU, experts of 32 layers in RAM | 30.9 / 31.3 | 27.6 / 27.5 | 1068 / 1063 | 7.78 GB |

B is +33% at the start, +55% deeper in the chat, 2.4x faster at reading prompts.

The planner predicted A 28.3 and B 25.9 tok/s (wrong order). Its two per-layer costs came
from one machine: fitted alone on this machine they are ~0.6 ms per CPU layer (was 0.33) and
~0.32 ms per expert hand-off (was 0.52). Refitted on all 10 measured configurations of both
laptops: 0.65 ms and 0.44 ms; every case is now inside the test bands (worst 22%), and the
planner picks B (predicted 27.7 -> 26.7 tok/s).

Note: a first attempt failed with out-of-memory because the layouts were computed from the
unfinished download (.part); from the complete file the planner's GPU estimate for A (9.32 GB
of weights) was above llama.cpp's actual 8.88 GB, i.e. on the safe side.
