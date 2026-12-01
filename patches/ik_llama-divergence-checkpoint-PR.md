- [x] I have read the [contributing guidelines](https://github.com/ikawrakow/ik_llama.cpp/blob/master/CONTRIBUTING.md)
- Self-reported review complexity:
  - [x] Low
  - [ ] Medium
  - [ ] High

### Problem

With hybrid/recurrent models (tested with Qwen3.6-35B-A3B, `qwen35moe`), a prompt that shares a prefix with the cached one but then diverges (same system prompt, different user message) is always reprocessed from scratch. Context checkpoints are only created near the end of the prompt (`--ctx-checkpoints-tolerance`) and at `--ctx-checkpoints-interval`, so no checkpoint exists at or before the divergence point and `apply_checkpoint` falls back to full reprocessing.

### Change

When the common prefix with the cache is computed and the prompt diverges inside it, remember that position and end the prompt batch there with `do_checkpoint`, the same way the prompt-end checkpoint is made. The next prompt sharing that prefix restores this checkpoint and only processes the new tokens. Only active when `do_checkpoint` is already enabled (models that need checkpoints) and the prefix is at least 64 tokens.

### Testing

RTX 4050 6 GB + 14 GB RAM, Qwen3.6-35B-A3B-MTP UD-IQ4_NL, `-ngl 99 --n-cpu-moe 34 -fa on --jinja --spec-type mtp:n_max=3`, `GGML_CUDA_NO_PINNED=1`.

Same system prompt (~190 tokens), four different short user messages, temperature 0:

| request | before: tokens processed | after: tokens processed |
|---|---|---|
| 1 | 210 | 210 |
| 2 | 207 | 207 |
| 3 | 210 | **18** |
| 4 | 207 | **15** |

Outputs are identical before and after.

- Multi-turn chat (4 turns, ~100-token system prompt): unchanged (31/37/34 new tokens per turn before and after), identical outputs.
- Non-hybrid model (Qwen3-30B-A3B-Instruct): no checkpoints are created, behaviour unchanged.
- Real workload (translating a 20-page document in 8 requests that share a 216-token system prompt): requests 3-8 restore the checkpoint (~11 ms each) instead of reprocessing 216 tokens.

### AI disclosure

The change was found and written with the help of an AI assistant (Claude). I reviewed it, and ran the tests above.
