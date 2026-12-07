# Cost of MoE experts on the CPU, three models (P16v, 2026-12-07)

Question: can the planner estimate the per-layer expert cost from the model's shape?
Answer: no formula is justified by this data; one shared value (0.30 ms) is good enough.

ThinkPad P16v, RTX 2000 Ada 8 GB at 35 W throughout, 6 threads, plugged in. All layers on the
GPU, experts of k layers in RAM, ctx 4096, f16 KV, ubatch 512, 128 tokens, best of 3; order
k = low, mid, all, all, mid, low. Each pair agrees within ~1%. Raw: moe-expert-cost-2026-12-07.jsonl

| model | active/total experts | k: ms per token (mean) | slope per layer | explained by bytes | expert cost |
|---|---|---|---|---|---|
| gpt-oss-20b Q4_K_M (experts MXFP4) | 4/32 | 10: 25.8, 17: 34.7, 24: 44.4 | 1.330 ms | 1.020 ms | 0.31 ms |
| Qwen3-30B-A3B-2507 Q4_K_M | 8/128 | 32: 31.5, 40: 37.3, 48: 43.3 | 0.732 ms | 0.448 ms | 0.29 ms |
| Qwen3.6-35B-A3B IQ4_NL (experts mostly IQ3_S/IQ4_NL) | 8/256 | 28: 34.0, 34: 35.3, 40: 36.5 | 0.208 ms | 0.244 ms | ~0 (-0.04) |

"Explained by bytes" uses the probed bandwidths (CPU 38.8, GPU 152.8 GB/s).

- The 0.15 / 0.48 ms of 2026-12-06 were wrong: each came from one layout, which mixes the expert
  cost with any other time the planner does not model.
- Qwen3.6 has ~12 ms per token that does not depend on k. Its cause is not established
  (its recurrent layers on the GPU are one candidate). With the shared value its errors
  partly cancel: +7% to -4% over the measured layouts, but not for the right reason.
- Default changed 0.32 -> 0.30 ms (mean of the two models that show a cost). Predicted speed
  at the start of a chat: gpt-oss-20b -10% to -6%, Qwen3-30B -14% to -11%, Qwen3.6 -4% to +7%.
  No layout pick changed. The 9 layouts are now cases in tests/data/measured.json.
- One laptop, one thread count; the per-layer cost may differ on other machines.
