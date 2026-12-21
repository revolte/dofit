# Test & fix: two ways to make fewer errors (2026-12-21)

**Question:** Test & fix says PASSED when the AI's code passes the AI's own tests. On harder
problems, can it still say PASSED for wrong code, and which change makes that less frequent?

**Setup:** The 48 LiveCodeBench problems from the [coding contest](coding-contest-2026-12-20.md)
(16 easy, 16 medium, 16 hard). The model is Qwen3.6-35B-A3B IQ4_NL with `dofit run`, a 16384 context,
thinking off and temperature 0. Each problem was run 3 ways, in rotating order. Afterwards each
solution was checked with the problem's hidden tests, which the AI never saw.

- **Normal:** Test & fix as in 0.1.22 (one answer, then up to 2 fixes).
- **A, tests first:** the AI writes the tests in their own request, then the code for those tests.
- **B, 3 answers:** 3 answers (the first at temperature 0, the others at 0.8). Every solution is run
  against every answer's tests, and the solution that passes the most is kept, together with the
  tests it passes best. Then the normal fixes follow.

## Results

| | Correct (hidden tests) | Said PASSED | **PASSED but wrong** | PASSED was right | Seconds per problem |
|---|---|---|---|---|---|
| Normal | 29 | 34 | **7** | 79% | 95 |
| A: tests first | 32 | 39 | **8** | 79% | 124 |
| B: 3 answers | **32** | 31 | **2** | **94%** | 193 |

By difficulty (correct / PASSED but wrong):

| | Easy | Medium | Hard |
|---|---|---|---|
| Normal | 14 / 2 | 10 / 1 | 5 / 4 |
| A | 16 / 0 | 12 / 2 | 4 / 6 |
| B | 15 / 1 | 11 / 1 | 6 / 0 |

For comparison, a single answer with no tests got 26 of these 48 in the contest.

## What it means

- On everyday tasks PASSED was almost always right (always in the earlier comparison, once wrong in
  the check below). On contest problems normal Test & fix said PASSED for wrong code 7 times, mostly on hard problems, where the AI's tests share the
  code's misunderstanding or miss large and edge-case inputs.
- **A** gets more correct, but it also says PASSED for wrong code more often (8), most of all on hard
  problems (6): tests written first still carry the same wrong idea of the task. Dropped.
- **B** gets as many correct as A and says PASSED for wrong code only twice. Answers that disagree
  catch each other's mistakes. It takes about twice the time of normal.

## Check on the 35 everyday tasks

Does the new default cost anything on ordinary work? These are the 35 everyday tasks from the contest, with the same
model and settings, 1 answer against 3, in rotating order, checked with hidden tests:

| | Correct (hidden tests) | Said PASSED | **PASSED but wrong** | NOT PASSED but right | Seconds per task |
|---|---|---|---|---|---|
| 1 answer | 32 | 32 | **1** (business_days) | 1 | 50 |
| 3 answers | **35** | 32 | **0** | 3 | 76 |

3 answers solved all 35 tasks and never said PASSED for wrong code. It took 26 s more per task. Its only
mistakes were 3 correct solutions marked NOT PASSED, the safe kind of mistake. (In the earlier comparison
the same 1-answer setup got 34 of 35, so a run varies by a task or two.)

**Decision:** Test & fix compares 3 answers by default (`dofit code --answers 1` and the
"3 answers" box in the window turn it off for speed). Idea A was removed.

Files: [test-and-fix-ideas-2026-12-21/](test-and-fix-ideas-2026-12-21/) (`hard_eval.py`, `hard_run.sh`,
`hard.jsonl`, and `day_eval.py` + `day.jsonl` for the everyday check; one line per problem and version: id, diff, v, loop_ok, hidden_ok, tries, n_tests, secs).
