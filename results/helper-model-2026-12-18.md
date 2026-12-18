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

# A real big dense model: Qwen2.5-Coder-32B Q4_K_M (19.9 GB), helper 0.5B Q8_0 (same day)

`dofit run`, ThinkPad P16v, 20 of 65 slots on the GPU with the helper (23 without), rest in RAM, 200 tokens max, temp 0.
tok/s (accepted/drafted):

| | code 1 | code 2 | prose 1 | prose 2 |
|---|---|---|---|---|
| no helper | 2.59 | 2.60 | 2.57 | 2.58 |
| p-min 0 (0.1.15-0.1.17) | 4.95 (169/239) | 3.37 (153/354) | **1.44** (72/528) | **1.45** (82/688) |
| p-min 0.5 | 5.13 (169/226) | 3.93 (148/261) | 3.39 (57/115) | 3.20 (67/152) |
| p-min 0.8 | 6.01 (163/173) | 4.55 (130/163) | 3.13 (35/45) | 3.05 (40/54) |
| p-min 0.9 | 6.07 (162/162) | 4.29 (119/129) | 2.59 (27/30) | 2.63 (30/34) |

- p-min 0 is wrong for a partly offloaded big model: the CPU pays for each wrong guess. The 3B f16 test hid that.
- The prose 2 text differed from plain at p-min 0.5 (rounding), so "identical" does not always hold for dense models.
- dofit now picks 0.8 for a dense model partly on the GPU or on the CPU. Run again with it: 5.73 / 4.25 / 2.79 / 2.70, same guesses, GPU held to 25 W of 35 W that time.
