# LM Studio defaults vs Dofit's plan, 4 models (2026-12-18)

P16v, RTX 2000 Ada 8 GB, LM Studio 0.4.29, engine cuda12 2.87.1. `dofit lmstudio --apply` / `--undo`, A-B-B-A, mean of 4
requests per cell, new prefix each time. Short = 250 tokens written; long = ~4.7k tokens read, 150 written.
Defaults: context 8192 (user's setting), 4 slots. Dofit: context 32768, 1 slot.

| model | short s | long s | read tok/s (long) | write tok/s (long) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B MoE, MTP | 14.4 -> 8.9 (1.62x) | 24.3 -> 12.7 (1.91x) | 325 -> 656 | 15.6 -> 27.3 |
| gpt-oss-20b MoE | 10.1 -> 8.5 (1.18x) | 19.6 -> 10.8 (1.82x) | 377 -> 891 | 20.5 -> 26.9 |
| Qwen2.5-Coder-32B dense, partial GPU | 103.8 -> 108.1 (0.96x) | 105.1 -> 102.7 (1.02x) | 163 -> 162 | 1.9 -> 2.0 |
| Qwen3-4B, all on GPU | 5.6 -> 5.7 (0.99x) | 5.9 -> 6.4 (0.92x) | 2275 -> 2170 | 39.5 -> 35.3 |

- Gains only for MoE models bigger than the GPU. Goal set before the race (most of the 4 at 1.5x or more): NOT met, 2 of 4.
- Dense and all-on-GPU models: a little slower, probably the 4x larger context with q8_0 KV (not tested apart).
- GPU limit was 25 W during the two MoE models (both sides), 35 W for the others.
