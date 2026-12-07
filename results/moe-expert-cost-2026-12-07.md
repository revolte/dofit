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
- Qwen3.6's line extrapolates to ~12 ms per token beyond the bytes at k = 0, a layout that does
  not fit this GPU. At measured layouts the gap is smaller; see the follow-up below. With the
  shared value its errors partly cancel (+7% to -4%), not for the right reason.
- Default changed 0.32 -> 0.30 ms (mean of the two models that show a cost). Predicted speed
  at the start of a chat: gpt-oss-20b -10% to -6%, Qwen3-30B -14% to -11%, Qwen3.6 -4% to +7%.
  No layout pick changed. The 9 layouts are now cases in tests/data/measured.json.
- One laptop, one thread count; the per-layer cost may differ on other machines.

## Follow-up: Qwen3.6's extra time (same day)

Taking the CPU-expert cost from k = 40 (0.26 ms per layer), what is left at k = 28 is 3.5 ms of
34 ms: ~0.3 ms for each of the 12 layers whose experts run on the GPU. The other two models
show -0.1 to -0.2 ms there, so the method itself is only good to about 0.1-0.2 ms per layer.

| suspect | test | result |
|---|---|---|
| graph rebuilt every token | "graphs reused" in the log; LLAMA_GRAPH_REUSE_DISABLE=1 | not the cause: reused on nearly every token, rebuilding adds ~3 ms |
| recurrent layers (30 of 40) | Qwen3.5 0.8B and 2B Q8_0 (18 of 24 recurrent, no experts), all on the GPU | not the cause: +0.4 / -0.7 ms against the prediction (Qwen3-4B: -0.7) |
| IQ3_S slow on the GPU | Qwen3-4B requantized to 4 formats, all on the GPU | not enough: 111 GB/s vs 122-153, ~0.02 ms per expert layer |
| expert format vs model design | Qwen3.6 requantized to Q3_K_S, same sweep (k 23, 31, 40) | mixed: 0.15-0.23 ms per GPU-expert layer instead of 0.29-0.33 |

Not established: what the rest is. The router over 256 experts and the shared expert are
untested candidates. The Q3_K_S copy also changed the non-expert tensors (Q8_0 -> Q3_K), so that
comparison is not clean. Per-operation GPU timing would be needed.

Side finding, Qwen3-4B on the CPU only (6 threads), GB/s = bytes read / time per token:
Q4_K_S 32.5, IQ4_NL 32.0, Q3_K_S 31.0, **IQ3_S 19.0**. The planner uses one CPU speed for all
formats, so a dense IQ3_S model on the CPU is probably predicted too fast. Not changed: for
Qwen3.6 that correction alone would make the k = 40 estimate worse, and it is one model on one
laptop.
