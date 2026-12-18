"""A small helper ("draft") model that guesses the next tokens for a big one.

The big model checks several guesses in one pass, so each pass gives more than one token. The
big model still decides every token (rounding can change a word now and then). Measured 2026-12-18 (results/helper-model-
2026-12-18.md; Qwen2.5-Coder 3B f16 on the CPU, 0.5B helper on the GPU): 6x faster on code and
2.4x on prose when the big model streams from disk, 4x and 1.9x when it fits in RAM.
"""
import dataclasses

from . import engines, hf, planner
from .gguf_reader import read_gguf

N_MAX = 8               # guesses per pass: best of 4/8/16 over code and prose
MAX_VOCAB_DIFF = 128    # llama.cpp accepts small padding differences
GPU_SHARE = 0.4         # a helper needing more of the free GPU memory stays in RAM
BIG_SHARE = 0.25        # of the main model's size: above this the helper is slow itself


@dataclasses.dataclass
class Helper:
    profile: object
    path: str               # the file, or where it will be once downloaded
    variant: object = None  # a Hugging Face model (else a local file)
    on_gpu: bool = False


def load(spec, resolve):
    """The helper named by a path, an Ollama name or hf:<repo>:<quant>. ValueError/OSError if
    it cannot be used. Reads only the header; nothing is downloaded yet."""
    if spec.startswith("hf:"):
        v = hf.find_variant(spec[3:])
        p, _ = hf.fetch_profile(v, need_vocab=True)
        return Helper(p, hf.local_path(v), v)
    path = resolve(spec)
    return Helper(planner.profile(read_gguf(path)), path)


def mismatch(main, small):
    """Why `small` cannot guess for `main`, or "" if the pair looks right."""
    if small.total_bytes >= main.total_bytes:
        return "it is not smaller than the main model"
    if (main.vocab_id and small.vocab_id and main.vocab_id != small.vocab_id) \
            or abs(main.n_vocab - small.n_vocab) > MAX_VOCAB_DIFF:
        return ("the two models split text into different tokens. Use a small model of the same "
                "family (for example Qwen2.5-Coder-0.5B for Qwen2.5-Coder-32B)")
    return ""


def gpu_bytes(p, n_ctx):
    return (p.total_bytes + planner.kv_bytes(p, n_ctx, "f16", range(p.n_layers))
            + planner.compute_buffer(p, n_ctx))


def place(h, hw, n_ctx):
    """Decide GPU or RAM for the helper. Returns (GPU bytes to set aside, hardware left)."""
    need = gpu_bytes(h.profile, n_ctx)
    h.on_gpu = bool(hw.gpus) and need <= GPU_SHARE * hw.vram_free
    if h.on_gpu:
        return need, hw
    return 0, dataclasses.replace(hw, ram_available=max(0, hw.ram_available - need))


def supported(server):
    return "draft-simple" in engines.server_help(server)


def min_sure(main, plan):
    """How sure the helper must be to guess (tok/s without a helper -> with one, code / prose):
    - experts in RAM: a wrong guess costs a lot, as each guess uses other experts
      (Qwen3-30B-A3B: 28/28 -> 42.5/12.0 at 0, 44/23 at 0.8)
    - all on the GPU: 0.5 (3B f16: 28.2/27.9 -> 109/33.4 at 0, 107/37.6 at 0.5, 92/31 at 0.8)
    - partly on the GPU, or on the CPU: 0.8. The CPU pays for every wrong guess of a big model
      (Qwen2.5-Coder-32B Q4_K_M, 2.6 without: 5.0 and 3.4 code, 1.4 prose at 0; 6.0, 4.6 and
      3.1 at 0.8; a small 3B f16 does best at 0, but still gains 4x on code at 0.8)
    - dense and partly on disk: reading the disk dwarfs a longer check, so always guess
      (3B f16 in a memory limit: 0.50/0.49 -> 3.04/1.18 at 0, 2.87/0.83 at 0.5)"""
    if main.is_moe:
        return 0.8
    if plan.disk_streaming:
        return 0.0
    return 0.5 if plan.ngl >= main.n_slots else 0.8


def ignored(log_path):
    """llama-server starts without the helper when the token lists differ (seen: Qwen2.5 for
    Qwen3, same tokenizer kind and size) and says so only in its log."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return any("vocabs are not compatible" in line
                       or "failed to initialize speculative" in line for line in f)
    except OSError:
        return False


def args(h, main, plan):
    return ["-md", h.path, "-ngld", str(h.profile.n_slots if h.on_gpu else 0),
            "--spec-type", "draft-simple", "--spec-draft-n-max", str(N_MAX),
            "--spec-draft-p-min", str(min_sure(main, plan))]


def describe(h, main):
    print(f"  helper : {h.profile.name} ({h.profile.total_bytes / 1e9:.1f} GB) in "
          f"{'GPU memory' if h.on_gpu else 'RAM'}, guesses up to {N_MAX} tokens per pass. "
          "The speed above is without it. "
          + ("Code gets faster; normal text can get a little slower" if main.is_moe
             else "Code gains most"))
    if h.profile.total_bytes > BIG_SHARE * main.total_bytes:
        print(f"  note   : this helper is {h.profile.total_bytes / main.total_bytes:.0%} of the "
              "main model's size and may not make it faster. One of 10% or less is better")
