# MTP on a MoE model bigger than RAM: Ornith-1.5-122B Q3_K_XL (2026-12-18)

ThinkPad P16v (30 GB RAM, 8 GB GPU), llama-server, ctx 8192, -ub/-b 2048, temp 0.

Bug: `dofit run` ran out of GPU memory twice (50 -> 46 -> 42 layers), 172 s to load, 2.9 tok/s.
- The MTP layer is 2559 MiB (2448 of it Q8 experts, which --n-cpu-moe does not move); dofit set
  aside an average layer, 1111 MiB. Qwen3.6: 404 real, 421 assumed, so it never showed there.
- MTP buffers on this model: 488 MiB compute + 16 KV + 24 hidden rows (420 set aside).

| setting | load s | tok/s code | tok/s text |
|---|---|---|---|
| MTP off, experts of 48 / 47 layers in RAM | 44 / 43 | 3.9 / 3.8 | 4.0 / 4.3 |
| MTP on, its experts in RAM too (--n-cpu-moe 49), 2 runs | 42 / 43 | 3.3 / 3.5 | 3.1 / 3.1 |
| MTP on, 26 layers on GPU | 42 | 3.1 | 3.1 |
| `dofit run` after the fix (MTP off by itself), 2 runs | 43 / 42 | 4.0 / 4.0 | 4.2 / 4.3 |

Fix: the layer's real size and buffers that grow with n_embd; MTP off (auto) when a MoE model
streams from disk. Qwen3.6 unchanged: 36.8-39.8 code, 35.0-37.1 text, with MTP.

Open: dofit still says "up to 8 tok/s" here; measured 4 today, 6-7 on 2026-12-02 (more free RAM then).
