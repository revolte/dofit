# Removing experts from Qwen3.6-35B-A3B (REAP-like, no retraining), P16v, 2026-12-20

Question: can a MoE model be cut down to fit small PCs (goal: Ornith-122B in RAM) without losing much?

Method: llama-imatrix (b13501, experts on the CPU: GPU copy mixes up names, plain run ran out of GPU memory) over
~850 kB of text (50% Magicoder code, English, French, Arabic Wikipedia). Score per expert = uses x typical output size
(sum of squared inputs to ffn_down_exps weighted by its column norms; router weights not included, so not exact REAP).
Same number of experts kept in every layer, MTP layer included. Tensors copied, no requantizing (cut.py).
Exam (exam.py, temperature 0, thinking off, `dofit run`, ctx 8k): HumanEval 164 (code run in a bwrap sandbox),
MMLU 300 random questions in English, 150 of them in French and Arabic (openai/MMMLU). Not in the calibration text.

| | full (256) | 25% cut (192) | 50% cut (128) |
|---|---|---|---|
| file | 18.5 GB | 14.5 GB | 10.5 GB |
| HumanEval | 157 (95.7%) | 155 (94.5%) | 145 (88.4%) |
| MMLU English | 242/300 (80.7%) | 224 (74.7%) | 167 (55.7%; 34 answers without a letter) |
| MMLU French | 120/150 (80.0%) | 101 (67.3%) | 81 (54.0%) |
| MMLU Arabic | 105/150 (70.0%) | 98 (65.3%) | 86 (57.3%) |
| writing speed (HumanEval answers) | 63 tok/s | 71 | 81 |

Rule set before the run: 25% passes if <= 3 points lost in code and in English MMLU and clearly faster or smaller.
Result: FAILS (English MMLU -6.0, French -12.7); code -1.2 only. 50% cut: code -7.3 (under the 10-point stop line),
knowledge -25 points and broken instruction following.

Conclusion: knowledge lives in the rarely used experts; code survives. A general "smaller model" does not work this way.
A code-only cut is possible, but HumanEval is too easy to show whether a cut Ornith would beat full Qwen3.6 (95.7%).
