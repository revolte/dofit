# Dollama 0.3.0 on the P16v (2026-12-25)

Dollama 0.3.0 = llama.cpp b13501 + 4 patches, built here with CUDA 13.5 (pip toolkit in
~/llm-tools/cuda-venv), installed in ~/dollama/bin. Measured with Dollama's own
`tests/speed_ab.py` through `dofit run` (main + the dollama branch, worktree
../dofit-dollama-test), Qwen3.6-35B-A3B-MTP-UD-IQ4_NL, mains power, A-B-B-A order.
Dofit's plan: experts of 40 layers in RAM, 3.7 GB GPU expert cache, 80% of misses on the
CPU, MTP. Each line: tok/s of 4 answers (thinking off, temperature 0), quiz of 30 exact
questions. Raw output in dollama-0.3-2026-12-25/.

## 0003 expert prefetch (LLAMA_MOE_CACHE_PREFETCH): no gain here

| | code | text | history | list | quiz |
|---|---|---|---|---|---|
| A normal (warm run) | 67.8 | 58.9 | 56.4 | 60.9 | 29/30 |
| G prefetch 4 (2 runs) | 67.2 / 69.0 | 56.3 / 56.9 | 57.3 / 55.7 | 53.9 / 53.0 | 29/30 |
| H prefetch 8 (2 runs) | 63.5 / 63.6 | 55.3 / 56.9 | 55.5 / 55.7 | 52.1 / 52.0 | 30/30 |

(The first A run was a cold start: code 45.8.) Prefetch was active: a server started by
hand with -lv 4 logs it, and 92% of prefetched experts were used by the next layer. At
Dofit's log level (3) the cache lines are hidden, so speed_ab prints no hit rate.
Likely reason for no gain: with 80% of misses computed on the CPU, few experts are
uploaded, so there is little upload time to hide; prefetch adds PCIe traffic.

## 0004 grouped experts in MTP checks (LLAMA_MOE_GROUP_EXPERTS=16): faster code, worse quiz

| | code | text | history | list | quiz |
|---|---|---|---|---|---|
| A normal | 64.6 / 65.6 | 58.0 / 56.8 | 57.4 / 56.4 | 60.6 / 58.2 | 29/30, 29/30 |
| K grouped 16 | 70.2 / 69.0 | 57.0 / 56.6 | 58.6 / 59.1 | 58.2 / 58.6 | 27/30, 27/30 |

Code answers about +7%, other answers within noise, quiz 2 questions worse in both runs.
Not worth it as a default.

## Verdict

Neither patch should be turned on by Dofit on this machine. Not measured: other
machines (where uploads dominate, e.g. less CPU share or a faster GPU), DFlash variants
(need the DFlash draft, tests/get_dflash.sh).
