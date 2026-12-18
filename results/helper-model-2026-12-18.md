# A small helper (draft) model when the main model streams from disk (2026-12-18)

ThinkPad P16v, llama-server, main model qwen2.5-coder-3b f16 (6.2 GB) CPU only (-ngl 0, 6 threads),
helper Qwen2.5-Coder-0.5B Q8_0 (0.68 GB), temp 0. "Limit" = systemd scope MemoryMax=5G, no swap.
One code prompt and one prose prompt. Flags: -md HELPER -ngld 99 --spec-type draft-simple
--spec-draft-n-max 8. Output text identical to plain in every run.

| setting | tokens | code tok/s | text tok/s | SSD read (code / text) |
|---|---|---|---|---|
| limit, plain | 48 | 0.51 | 0.48 | 155 / 164 GB |
| limit, helper GPU, n=4 | 48 | 1.44 | 0.83 | 51 / 80 |
| limit, helper GPU, n=8 | 48 | 2.90 | 1.17 | 26 / 58 |
| limit, helper GPU, n=16 | 48 | 2.22 | 0.85 | 32 / 78 |
| limit, helper CPU, n=8 | 48 | 2.04 | 0.67 | 37 / 107 |
| limit, plain | 96 (text 85) | 0.50 | 0.49 | 316 / 288 |
| limit, helper GPU, n=8 | 96 (85) | 3.04 | 1.18 | 47 / 98 |
| limit, helper GPU, n=8, p-min 0.5 | 96 (85) | 2.87 | 0.83 | 50 / 152 |
| limit, helper GPU, n=16, p-min 0.5 | 96 (85) | 3.62 | 0.77 | 40 / 163 |
| no limit, plain | 48 | 6.00 | 5.99 | 0 |
| no limit, helper GPU, n=8 | 48 | 24.45 | 11.28 | 0 |

- n=8 without a p-min is the best all-round setting: 6x on code, 2.4x on prose.
- Untested: a real model bigger than 30 GB RAM, main model partly or fully on the GPU, MoE models,
  other model families, temperature > 0.

# With the GPU, and choosing --spec-draft-p-min (same day, `dofit run --helper`, 160 tokens)

tok/s code / prose, n=8:

| main model | plain | p-min 0 | 0.5 | 0.8 |
|---|---|---|---|---|
| 3B f16, all on GPU | 28.2 / 27.9 | 109 / 33.4 | 107 / 37.6 | 92 / 31 |
| 3B f16, 18 of 37 layers on GPU | 10.1 / 10.1 | 55.1 / 17.0 | 54.7 / 15.7 | 43.7 / 12.7 |
| Qwen3-30B-A3B Q4_K_M, experts in RAM (helper Qwen3-0.6B Q8_0) | 28 / 28 | 42.5 / 12.0 | 41.2 / 20.3 | 44 / 23 |

- dofit picks 0 (CPU, disk, partial GPU), 0.5 (all on GPU), 0.8 (MoE).
- The MoE texts differ slightly from plain (rounding); the dense ones are identical.
- Qwen2.5 as helper for Qwen3: same tokenizer kind and size, but llama-server ignores it
  ("vocabs are not compatible", only in its log). dofit now prints a warning.
- Not tested: a dense model bigger than RAM (Qwen2.5-Coder-32B Q4_K_M is planned at ~3 tok/s).
