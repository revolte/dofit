# Speed of a MoE model bigger than RAM, measured again: Ornith-122B Q3_K_XL (2026-12-18)

`dofit run` 0.1.16 (-ngl 50 --n-cpu-moe 47, no MTP), ~27.5 GB RAM available, 2 runs, temp 0.

| answer (256 tokens unless noted) | tok/s run 1 / 2 | MB read per token |
|---|---|---|
| 1. story (first after start) | 4.93 / 4.66 | 179 / 192 |
| 2. same question | 5.67 / 5.43 | 95 / 102 |
| 3. same question | 6.09 / 6.07 | 90 / 91 |
| 4. diesel engine (new topic) | 4.91 / 4.83 | 157 / 161 |
| 5. Python CSV (new topic) | 4.80 / 4.75 | 167 / 171 |
| 6. Morocco (new topic) | 5.46 / 5.42 | 129 / 125 |
| 7. tomatoes, 512 tokens (new topic) | 4.80 / 4.79 | 157 / 155 |

- dofit says ~8 (likely 7-9). Real: ~5 in a normal chat, 6 only when a question is repeated.
  The December 2 figures (6.3-7.2, 54-82 MB/token) match the repeated case.
- MOE_MISS_SLOPE 0.08 gives 61 MB/token; 0.2 gives 151 MB/token and 5.6 tok/s, 0.24 5.1 tok/s.
  The disk speed (1.59 GB/s random) is not the error.

# Why one slope did not fit: Qwen3-30B-A3B Q4_K_M in a memory limit (same day)

--n-cpu-moe 37, 13.6 GB on the CPU side, 256 tokens per answer, new topics vs the same question again:

| limit | cached | overflow | new topics tok/s, MB/token | repeated |
|---|---|---|---|---|
| 10 GB | 10.2 GB | 0.25 | 18.9-21.3, 8-16 | 23.5-24.3, 1-2 |
| 7 GB | 7.0 GB | 0.49 | 11.4-13.1, 48-67 | 18.8-19.1, 11-13 |

- The old 0.08 came from best-of-several runs, one of them repeated.
- Misses per overflow: ~0.09 fits 128 experts (and the reference laptop's new-topic runs: 13.3
  estimated, 13.5 measured), ~0.22 fits 256 (Ornith). planner.moe_miss_slope does that; other
  expert counts are not measured.
- Ornith estimate now ~5.4 tok/s (was 8.1); measured 4.8-5.5 on new topics.
