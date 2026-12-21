# Coding contest on the P16v (RTX 2000 Ada 8 GB, 32 GB RAM), 2026-12-20

Models (all via `dofit run`, ctx 16k, expert cache automatic, llama.cpp b12921, temperature 0, thinking OFF for all):
Qwen3.6-35B-A3B UD-IQ4_NL (+MTP), Qwen3-Coder-30B-A3B-Instruct Q4_K_M, GLM-4.7-Flash Q4_K_M (unsloth, sha256 checked).

| | Qwen3.6 35B | Qwen3-Coder 30B | GLM-4.7-Flash |
|---|---|---|---|
| A: 35 new tasks written today, hidden tests | **30** | 26 | 21 |
| B: 18 tool options (llama.cpp, Ollama, git, curl, tar...) | **17** | 16 | 11 |
| B: 22 "what does this Python print" | **20** | 18 | 15 |
| C: 48 LiveCodeBench (Jan-Apr 2025, may be memorised) | **26** | 21 | 17 |
| C easy / medium / hard (16 each) | 14 / **8** / **4** | **15** / 5 / 1 | 14 / 2 / 1 |
| writing speed, A-B-C-C-B-A, 4 coding prompts x 400 tokens | **56.1, 54.9** | 41.0, 41.2 | 32.7, 32.7 |

- Every test was checked against a correct solution first (passes) and a wrong one (fails); code ran in bwrap without network.
- Marking fix during the run: the "no eval / no isqrt" checks first searched the answer text, so copying the task's docstring
  failed Qwen3.6 on isqrt_big; now AST-based, re-marked for all (only that one changed).
- Answers cut off at the token limit (A 2000, C 3000): Qwen3.6 10, Coder 6, GLM 13.
- GLM-4.7-Flash is a thinking model; thinking was off for everyone, its weakest setting. Not tested with thinking.
- Even the winner failed 5 of 35 everyday tasks (wrong import `from typing import list`, recursion too deep on a 300x300
  grid, rounding edge cases): run its code and tests, do not trust it blindly.

## Test & fix (dofit code) on the same 35 new tasks, Qwen3.6, AI writes its own tests, up to 3 tries

| | single answer | with Test & fix |
|---|---|---|
| correct by my hidden tests | 30 / 35 | 32 / 35 |
| said PASSED | - | 29, all 29 really correct |
| said NOT PASSED | - | 6: 3 wrong, 3 actually correct (the AI's own tests expected wrong values) |

Fixed by the loop: dijkstra, moving_median, islands. Made worse: roman_strict (passed alone, failed 3 tries;
a rerun passed: answers are not fully repeatable). Time: 1671 s for 35 tasks (48 s each, median 10 tests).
Bug found and fixed after the run: an unmarked example block (a drawn table) was taken as the solution.

## Side by side (2026-12-21): Test & fix 0.1.21 against the fixed version, same settings

Qwen3.6, 16384 context, temperature 0, thinking off, the two versions taking turns task by task, nothing else running.

| 35 tasks | 0.1.21 | fixed (short retries, "a test can be wrong too", keep good tests) |
|---|---|---|
| correct by hidden tests | 32 | 34 |
| said PASSED | 30, all correct | 33, all correct |
| NOT PASSED but correct | 2 | 1 |
| seconds per task | 47 | 41 |

Only the fixed version: moving_median, calc. Only 0.1.21: none. The earlier run with 29 correct used the
window's settings (random sampling, 8192 context, shared with chat), so it did not compare versions.
