# CPU speed per GGUF format (P16v, 2026-12-07)

Qwen3-4B (from the Q6_K file) converted with `llama-quantize --allow-requantize --pure`, CPU only
(-ngl 0), 6 threads of an i9-13900H, plugged in, performance mode, no power warnings. Each format
timed twice (forward, then reverse order); pairs agree within ~3%. GB/s = bytes read per token /
(time - the planner's fixed, per-layer and KV costs). Raw: cpu-formats-2026-12-07.jsonl

| format | ms per token | GB/s | vs Q4_K |
|---|---|---|---|
| Q8_0 | 117.4 / 118.7 | 38.2 | 1.04 |
| Q6_K | 94.3 / 95.0 | 37.3 | 1.01 |
| Q5_K | 80.3 / 81.3 | 37.0 | 1.01 |
| Q4_K | 67.5 / 67.6 | 36.8 | 1.00 |
| Q4_0 | 67.9 / 67.9 | 36.6 | 0.99 |
| IQ4_NL | 68.4 / 68.6 | 36.2 | 0.99 |
| IQ4_XS | 64.5 / 65.4 | 36.3 | 0.99 |
| Q3_K | 55.4 / 55.0 | 35.1 | 0.95 |
| Q2_K | 44.1 / 44.2 | 34.6 | 0.94 |
| **IQ3_S** | 98.0 / 99.0 | 18.7 | 0.51 |

Second session, with an importance matrix (needed below IQ3_S; made from this repo's own text, so
only the speed means anything) and a Q4_K output head. Q4_K 37.1 and IQ3_S 18.7 GB/s repeated:

| format | ms per token | GB/s (layers) | vs Q4_K |
|---|---|---|---|
| IQ2_S (files named IQ2_M) | 58.3 / 59.6 | 24.8 | 0.67 |
| IQ3_XXS | 69.8 / 70.5 | 24.0 | 0.65 |
| IQ2_XS (files named IQ2_S, IQ2_XS) | 64.0 / 63.8 | 20.3 | 0.55 |
| IQ2_XXS | 57.9 / 58.9 | 20.2 | 0.54 |
| IQ1_S | 56.5 / 57.0 | 15.9 | 0.43 |
| IQ1_M | 62.5 / 62.2 | 15.8 | 0.43 |

## In the planner
`CPU_FORMAT_COST` charges these formats extra time for layers on the CPU. Error of the predicted
speed, before -> now. Half of the layers on the GPU was not used for the fit:

| format | CPU only | half on the GPU |
|---|---|---|
| Q4_K_S | +10% -> +10% | +5% -> +5% |
| IQ3_S | +88% -> +6% | +81% -> +8% |
| IQ3_XXS | +55% -> +9% | +50% -> +9% |
| IQ2_M | +48% -> +9% | +51% -> +14% |
| IQ2_XXS | +71% -> +9% | +73% -> +14% |
| IQ1_S | +97% -> +9% | +102% -> +14% |

Limits: one model on one x86 CPU (other CPUs, ARM especially, may differ). MoE experts are not
charged: Qwen3.6 (IQ3_S experts) is already predicted within 7%, so other MoE models with low-bit
IQ experts may still be predicted too fast. For models not yet downloaded, `recommend` judges a
file by its name; files that mix formats are approximated.
