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
