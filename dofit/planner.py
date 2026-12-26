"""Decide how to split a GGUF model across GPU VRAM, system RAM and disk.

All memory/speed numbers come from one function, `evaluate()`, which mirrors
llama.cpp's actual placement rules (verified against llama.cpp source and
measured with `dofit bench`):

  * -ngl N offloads the *last* N of (n_layer + 1) slots, where slot n_layer is
    the output head. So -ngl 1 puts only the output head on the GPU.
  * --n-cpu-moe K keeps the expert FFN weights of layers 0..K-1 in RAM.
  * token embeddings always stay in RAM; with tied embeddings, a GPU copy is
    made for the output head when it is offloaded.
  * sliding-window (SWA) layers cache only pad256(window + n_ubatch) tokens.
  * the KV cache of each layer lives on the same device as the layer.

`make_plan()` searches -ngl / --n-cpu-moe / KV-cache type for the fastest
configuration that fits.
"""
import json
import os
import re
from dataclasses import dataclass, field

MiB, GiB = 1024 ** 2, 1024 ** 3

KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
N_UBATCH = 512
# MoE with experts in RAM: llama.cpp brings the experts to the GPU (or in from disk) once
# per physical batch while reading a prompt, so bigger batches mean fewer passes.
# Measured -ub/-b 2048 vs 512 (1841-token prompt, P16v): Qwen3.6-35B-A3B 312-443 ->
# 1047-1061 tok/s; Ornith-1.5-122B (2x RAM) 16 -> 50-56 tok/s, disk 140 -> 62-66 GB.
# Generation speed unchanged. 4096 gained nothing more and used 550 MiB more VRAM.
MOE_UBATCH = 2048
MOE_UBATCH_EXTRA = 240 * 2**20   # GPU compute buffer growth: measured +144 / +224 MiB
# Measured: CUDA context etc. costs ~100-140 MiB beyond llama.cpp's buffers;
# keep ~150 MiB more as safety margin.
GPU_RESERVE = 300 * MiB
RAM_RESERVE = 1 * GiB     # leave something for the OS / other apps


# A lookup table of word pairs and triples (Qwen4's n-gram table, tensor per_layer_token_embd:
# 11.5 GB at 4 bits, 41 GB in BF16). Each token reads 16 of its 160 million rows, so llama.cpp
# leaves it on disk (--lazy-mode, on by default for tensors over 4 GiB) and it needs neither
# GPU memory nor RAM. Smaller ones are loaded like any other weights.
LOOKUP_TABLE = "per_layer_token_embd"
LAZY_MIN = 4 * GiB


def ram_reserve(hw):
    """RAM to leave free: more on a phone, where Android closes the app that uses too much."""
    r = getattr(hw, "ram_reserve", None)
    return RAM_RESERVE if r is None else r
# Generation time per token = TOKEN_OVERHEAD + gpu_bytes/GPU_BW + cpu_bytes/CPU_BW.
# Calibrated on RTX 4050 Laptop (192 GB/s peak) + Core Ultra 7 155H (LPDDR5x).
TOKEN_OVERHEAD = 4.6e-3
DEFAULT_GPU_BW = 166e9
DEFAULT_CPU_BW = 39.4e9
DEFAULT_DISK_BW = 2e9
# Expert misses are page faults: scattered ~128 KiB reads (the kernel's read-ahead),
# far slower than a sequential read. Measured on a P16v NVMe: 3.4 GB/s sequential,
# 1.6 GB/s random 128 KiB x 6 threads, 1.1 GB/s effective during generation.
DISK_RAND_SHARE = 0.47   # random/sequential on that NVMe; used until `probe` measures it


def cpu_layer_cost():
    """Seconds per token for each layer computed on the CPU (this machine's, once probed)."""
    v = CAL.get("cpu_layer_s")
    return CPU_LAYER_OVERHEAD if v is None else v


def moe_cpu_layer_cost():
    """Seconds per token for each MoE layer whose experts run on the CPU (routing, many small
    matrix products, and the GPU->CPU->GPU hand-off when the rest of the layer is on the GPU)."""
    v = CAL.get("moe_cpu_layer_s")
    return MOE_CPU_LAYER_OVERHEAD if v is None else v


def disk_rand_bw():
    return CAL.get("disk_rand_bw") or CAL["disk_bw"] * DISK_RAND_SHARE
# Per-layer costs. `dofit probe` measures both on each machine (they differ up to 2x between
# laptops); these defaults are fitted on all speed measurements in tests/data/measured.json
# (two laptops) and keep every case inside the test bands.
CPU_LAYER_OVERHEAD = 0.50e-3  # thread sync per layer computed on CPU
# Active speed calibration. Defaults = the reference machine above; replaced by
# load_calibration() with numbers measured by `dofit probe` on this machine.
CAL = {"gpu_bw": DEFAULT_GPU_BW, "cpu_bw": DEFAULT_CPU_BW, "disk_bw": DEFAULT_DISK_BW,
       "disk_rand_bw": None,
       "token_overhead": TOKEN_OVERHEAD, "cpu_spread": 0.35,
       # CPU attention processes the KV cache far slower than it reads weights
       # (measured ~11 GB/s vs ~65 GB/s): long chats slow CPU layers down a lot.
       "cpu_attn_bw": 11e9,
       # per-layer costs (s); None = the constants below, fitted on two laptops
       "cpu_layer_s": None, "moe_cpu_layer_s": None,   # probe measures the first
       "source": "default (reference laptop)"}
GPU_SPREAD = 0.06  # GPU-only predictions measured within ~6%
# How far plans that use the CPU were off in tests/data/measured.json, times the square root of
# the CPU's share of the bytes read (the error grows fast with the first CPU layers, then
# levels off). More often too fast than too slow, so the range reaches further down.
CPU_MODEL_LOW, CPU_MODEL_HIGH = 0.26, 0.17


def speed_range(plan):
    """(low, high) tok/s, the "likely" range shown with a plan. GPU-bound parts are precise;
    CPU-bound parts carry both the planner's own error, measured, and how much this CPU's
    speed varies from run to run (`dofit probe` measures it). Every measured speed in
    tests/data/measured.json falls inside its range."""
    b = plan.breakdown
    if plan.moe_cache_mib:
        return tuple(plan.est_tok_s * f for f in (1 - MOE_CACHE_SPREAD[0], 1 + MOE_CACHE_SPREAD[1]))
    total = b.get("read_gpu", 0) + b.get("read_cpu", 0)
    cpu_share = b.get("read_cpu", 0) / total if total else 0
    varies = cpu_share * CAL["cpu_spread"] / 2
    down = GPU_SPREAD + max(CPU_MODEL_LOW * cpu_share ** 0.5, varies)
    up = GPU_SPREAD + max(CPU_MODEL_HIGH * cpu_share ** 0.5, varies)
    return plan.est_tok_s * (1 - down), plan.est_tok_s * (1 + up)


CAL_PATH = os.path.normpath(os.path.expanduser("~/.config/dofit/calibration.json"))

# An unprobed phone with the reference laptop's numbers was estimated at half its speed
# (Qwen3 0.6B: 27 tok/s, measured 58-65). These come from `dofit probe` in Termux on a
# Galaxy S24 Ultra (2026-12-26): CPU-only Qwen3 0.6B 63 tok/s and 1.7B 23 tok/s, the same
# 28 layers, so ~0 ms per layer (llama.cpp's thread pool syncs fast) and ~48 GB/s.
# Slower phones fall inside the wide CPU range (Xiaomi 15T Pro 0.6B in the app: 45 tok/s).
PHONE_CAL = {"cpu_bw": 48.4e9, "cpu_layer_s": 0.0, "token_overhead": 2e-3,
             "cpu_attn_bw": 14.0e9, "disk_bw": 1.2e9,
             "source": "default for phones (measured on a Galaxy S24 Ultra)"}


def use_defaults(hw):
    """The starting numbers before `dofit probe`: a phone's, or the reference laptop's."""
    if getattr(hw, "phone", None):
        CAL.update(PHONE_CAL)


def load_calibration(machine_id, hw=None):
    """Use this machine's probe results if `dofit probe` has been run. With hw,
    also use the thread count the probe found fastest on this machine, and
    before that the phone defaults when hw is a phone."""
    use_defaults(hw)
    try:
        with open(CAL_PATH, encoding="utf-8") as f:
            entry = json.load(f).get(machine_id)
    except (OSError, ValueError):
        entry = None
    if entry:
        CAL.update({k: entry[k] for k in ("gpu_bw", "cpu_bw", "disk_bw", "disk_rand_bw",
                                          "token_overhead", "cpu_spread", "cpu_attn_bw",
                                          "cpu_layer_s", "moe_cpu_layer_s")
                    if entry.get(k) is not None})
        CAL["source"] = f"probe {entry.get('time', '')}"
        CAL["state"] = entry.get("state") or {}
        if hw is not None and entry.get("best_threads"):
            hw.cpu_threads = int(entry["best_threads"])
    return entry


MAX_AUTO_CTX = 32768   # largest context chosen without being asked: the KV cache grows with it
SPEED_KEEP = 0.9       # a larger context may cost at most 10% of the speed at 8k


def context_line(n_ctx, asked=False):
    """'32768 tokens (~40 pages), the largest that keeps 90% of the speed' (~800 tokens a page)."""
    why = "as asked" if asked else (f"the largest that keeps {SPEED_KEEP:.0%} of the speed"
                                    if n_ctx < MAX_AUTO_CTX else "the most dofit picks itself (more: --ctx)")
    return f"{n_ctx} tokens (~{max(1, round(n_ctx / 800))} pages), {why}"


def pick_context(plan_for, n_ctx_train, want=None, current=None, start=8192):
    """(context, plan) for an app's model settings. `want` (--ctx) wins. Otherwise the largest
    context up to MAX_AUTO_CTX that keeps SPEED_KEEP of the speed at `start` and adds no disk
    reads; `current` (what the app uses now, e.g. Jan raised it for a long chat) is kept
    when it is larger and still fits without disk reads. plan_for(n) -> plan."""
    if want:
        n = min(want, n_ctx_train)
        return n, plan_for(n)
    n0 = min(start, n_ctx_train)
    base = plan_for(n0)
    choice = (n0, base)
    n = n0 * 2
    while n <= min(MAX_AUTO_CTX, n_ctx_train):
        c = plan_for(n)
        # More context must not start reading from disk; a model that already does (bigger than
        # RAM + GPU) is judged on speed alone, which the plan's estimate already charges.
        if (c.disk_streaming and not base.disk_streaming) or c.est_tok_s < SPEED_KEEP * base.est_tok_s:
            break
        choice = (n, c)
        n *= 2
    if current and choice[0] < current <= n_ctx_train:
        c = plan_for(current)
        if not c.disk_streaming or base.disk_streaming:
            choice = (current, c)
    return choice


def save_calibration(machine_id, entry):
    os.makedirs(os.path.dirname(CAL_PATH), exist_ok=True)
    try:
        with open(CAL_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}
    data[machine_id] = entry
    with open(CAL_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# Each MoE layer whose experts run on the CPU, on top of the bytes it reads (see
# CPU_LAYER_OVERHEAD for how it was fitted). Measured on the P16v from the slope over 3
# layouts: 0.31 ms gpt-oss-20b, 0.29 ms Qwen3-30B-A3B, ~0 for Qwen3.6-35B-A3B (whose layers
# cost about the same extra with experts on the GPU); see results/moe-expert-cost-2026-12-07.md.
MOE_CPU_LAYER_OVERHEAD = 0.30e-3
MOE_WORKING_SET = 0.5             # share of CPU expert bytes actually touched (mmap)
# When the experts do not fit in RAM, routing over many tokens touches nearly all of
# them (8 of 256 per token: ~96% touched after 100 tokens), but unevenly: hot experts
# stay cached and only the long tail comes from disk. Share of expert reads that miss
# the page cache = slope x overflow (the part of the CPU-side weights that does not fit in
# free RAM). Measured 2026-12-18 with a new topic for each answer, as in a chat (asking the same
# again reads 2 to 5 times less; that is what 0.08 was fitted to): Qwen3-30B-A3B (128 experts)
# overflow 0.25 -> 1.0-1.9%, 0.49 -> 5.8-8.0%; Ornith-122B (256 experts) 0.48 -> 8-11%. More
# experts = a longer tail of rare ones. See results/disk-speed-recheck-2026-12-18.md.
MOE_MISS_SLOPE = 0.09              # at 128 experts

# llama.cpp's GPU cache of recently used MoE experts (--moe-cache-mib, from build b11480,
# Oct 2026; --moe-cache-cpu-share from b12191). It holds single experts, not whole layers, for
# layers whose experts all stay in RAM, and is used for batches of up to 32 tokens (answers, MTP
# checks), not for reading prompts. Measured 2026-12-19 on an 8 GB GPU with 30 GB RAM, against
# the split into whole layers: Qwen3.6-35B with MTP 30 -> 57 tok/s, Qwen3-30B 30 -> 50,
# gpt-oss-20b 37 -> 44, prompts read as fast, also with 32k contexts
# (results/moe-cache-2026-12-19.md). With experts partly on disk it lost (laptop with 6.5 GB of
# free RAM, 2026-11-30: 17 against 19 tok/s), so it is used only when all of them fit in RAM.
MOE_CACHE_CPU_SHARE = 0.8          # of the missed experts computed on the CPU; best of 0 - 0.95
MOE_CACHE_LAYER_S = 0.20e-3        # per layer and token, fitted on the same measurements
MOE_CACHE_SPREAD = (0.20, 0.30)    # how far those measurements are from the estimate
DEFAULT_PCIE_BW = 12e9             # uploads of missed experts; laptop PCIe 4.0 x8, pageable memory
MOE_CACHE_MARGIN = 256 * MiB       # its own buffers (peak GPU use measured 7.4 of 8 GB)
MOE_CACHE_MIN = 512 * MiB
MOE_CACHE_MIN_SHARE = 0.15         # of the experts; 20% is the smallest cache measured, and tiny
                                   # ones were slower than none for others


def moe_cache_hit_rate(share):
    """Share of expert reads served by the cache, from the share of RAM experts it holds."""
    return min(0.95, 0.6 + 0.9 * share) if share > 0 else 0.0


def moe_cache_plan(p, hw, plan, vram_reserve=None):
    """(plan, None) with all experts in RAM and the GPU memory this frees given to llama.cpp's
    expert cache; (None, reason) when it does not apply. Same context, KV type and batch as
    `plan`; vram_reserve as given to make_plan."""
    if not p.is_moe:
        return None, "not a MoE model"
    if not hw.gpus:
        return None, "no GPU"
    if plan.n_cpu_moe == 0 and plan.ngl >= p.n_slots:
        return None, "every expert already fits on the GPU"
    if plan.disk_streaming:
        return None, ("the experts do not all fit in free RAM, so missed experts would come from "
                      "disk (measured slower than the plain split on a 6 GB laptop)")
    reserve = GPU_RESERVE if vram_reserve is None else vram_reserve
    vram = max(0, hw.vram_free - reserve)
    base = evaluate(p, hw, p.n_slots, p.n_layers, plan.n_ctx, plan.kv_type,
                    n_ubatch=plan.n_ubatch)
    cache = (vram - base.gpu_bytes - MOE_CACHE_MARGIN) // MiB * MiB
    # llama.cpp refuses a cache smaller than one token's experts; keep room for two
    one_token = sum(p.layer_expert_bytes) * p.n_expert_used // max(1, p.n_expert)
    if cache < max(MOE_CACHE_MIN, 2 * one_token, MOE_CACHE_MIN_SHARE * sum(p.layer_expert_bytes)):
        return None, f"only {max(0, cache) / GiB:.1f} GB of GPU memory left for the cache"
    c = evaluate(p, hw, p.n_slots, p.n_layers, plan.n_ctx, plan.kv_type,
                 n_ubatch=plan.n_ubatch, moe_cache=cache)
    if c.disk_streaming or c.ram_bytes > max(0, hw.ram_available - ram_reserve(hw)):
        return None, ("with every expert in RAM, the model would not fit in free RAM, so missed "
                      "experts would come from disk")
    c.notes.append(f"expert cache: the GPU keeps the most recently used {cache / max(1, sum(p.layer_expert_bytes)):.0%} "
                   "of the experts (--moe-cache off: whole layers instead)")
    return c, None


# arch -> (pattern, dense_first) as in llama.cpp's load_swa_pattern() calls.
# Only applied when the model has attention.sliding_window set.
SWA_PATTERNS = {
    "gemma2": (2, False), "gemma3": (6, False), "gemma3n": (5, False),
    "gemma-embedding": (6, False), "cohere2": (4, False), "cohere2moe": (4, True),
    "exaone4": (4, False), "olmo2": (4, False), "llama4": (4, False),
    "gpt-oss": (2, False), "openai-moe": (2, False), "smallthinker": (4, True),
    "plamo3": (8, False), "afmoe": (4, False),
}

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")


# Time per byte on the CPU relative to Q4_K. The low-bit IQ formats look weights up in tables,
# so they are slow there although the files are small; Q8_0 ... Q2_K and IQ4_* are all within 6%.
# Measured on one model on one CPU (i9-13900H, 6 threads): results/cpu-formats-2026-12-07.md
CPU_FORMAT_COST = {"IQ3_S": 1.99, "IQ3_XXS": 1.55, "IQ2_S": 1.50, "IQ2_XS": 1.83,
                   "IQ2_XXS": 1.83, "IQ1_S": 2.34, "IQ1_M": 2.35}
# main tensor format of llama.cpp's file types whose name differs from it
FILE_TYPE_FORMAT = {"IQ3_M": "IQ3_S", "IQ3_XS": "IQ3_XXS", "IQ2_M": "IQ2_S", "IQ2_S": "IQ2_XS"}


def cpu_format_cost(type_name):
    return CPU_FORMAT_COST.get(type_name, 1.0)


def file_type_cost(quant):
    """cpu_format_cost of a file's quantization name ('UD-IQ2_M', 'IQ3_XXS', 'Q4_K_M')."""
    q = re.sub(r"^UD-", "", quant.upper())
    return cpu_format_cost(FILE_TYPE_FORMAT.get(q, q))


@dataclass
class ModelProfile:
    name: str
    arch: str
    n_layers: int
    n_params_b: float
    quant: str
    n_ctx_train: int
    n_vocab: int
    n_embd: int
    n_ff: int
    layer_bytes: list           # per layer: all weights
    layer_expert_bytes: list    # per layer: MoE expert weights (subset of above)
    embd_bytes: int             # token embeddings (always in RAM)
    output_bytes: int           # output head + final norm (GPU copy if tied)
    tied_embeddings: bool
    kv_bytes_per_token: list    # per layer, at f16
    is_swa: list                # per layer: sliding-window attention?
    n_expert: int = 0
    n_expert_used: int = 0
    sliding_window: int = 0
    max_expert_tensor: int = 0
    n_nextn: int = 0            # MTP/NextN layers: skipped by llama.cpp, but count in -ngl
    is_recr: list = field(default_factory=list)  # per layer: recurrent (SSM / linear attn)?
    rs_bytes_per_layer: int = 0  # fixed recurrent state per recurrent layer
    n_expert_params_b: float = 0.0   # parameters in routed MoE experts (0: unknown)
    # per layer, without the experts: bytes to add for formats that are slow on the CPU
    # (nbytes * (cost - 1)); empty = none
    cpu_extra_bytes: list = field(default_factory=list)
    nextn_bytes: int = 0        # weights of the MTP layers (0: unknown if n_nextn)
    vocab_id: str = ""          # tokenizer kind, e.g. "gpt2/qwen2" ("" = unknown)
    lazy_bytes: int = 0         # lookup table that stays on disk (LOOKUP_TABLE); not in the above

    @property
    def n_slots(self):
        """-ngl value that puts everything on the GPU (layers + MTP + output head)."""
        return self.n_layers + self.n_nextn + 1

    @property
    def total_bytes(self):
        """Size of the model file's weights."""
        out = 0 if self.tied_embeddings else self.output_bytes
        return sum(self.layer_bytes) + self.embd_bytes + out + self.lazy_bytes

    @property
    def is_moe(self):
        return self.n_expert > 1 and sum(self.layer_expert_bytes) > 0

    @property
    def active_fraction(self):
        return self.n_expert_used / self.n_expert if self.is_moe else 1.0


def _per_layer(value, n, default=0):
    if isinstance(value, list) and not value:   # some headers store an empty array
        value = default
    if isinstance(value, list) and not value:
        value = 0
    if isinstance(value, list):
        return [int(v) for v in value][:n] + [int(value[-1])] * max(0, n - len(value))
    return [int(value or 0)] * n


def _swa_layers(model, n_layers):
    if not model.get("attention.sliding_window"):
        return [False] * n_layers
    pat = model.get("attention.sliding_window_pattern")
    if isinstance(pat, list):
        return [bool(x) for x in pat][:n_layers] + [False] * max(0, n_layers - len(pat))
    n_pat, dense_first = SWA_PATTERNS.get(model.arch, (0, False))
    if isinstance(pat, int):
        n_pat = pat
    if not n_pat:
        return [False] * n_layers  # unknown pattern: assume full attention (safe)
    if dense_first:
        return [il % n_pat != 0 for il in range(n_layers)]
    return [il % n_pat < n_pat - 1 for il in range(n_layers)]


def _recurrent_layers(model, n_layers, tensors_by_layer):
    """Which layers keep a fixed recurrent state instead of a growing KV cache
    (Mamba/SSM, gated delta-net, ...). Mirrors llama.cpp's per-arch rules."""
    arr = model.get("attention.recurrent_layers")
    if isinstance(arr, list):
        return [bool(x) for x in arr][:n_layers] + [False] * max(0, n_layers - len(arr))
    interval = model.get("full_attention_interval")
    if interval:
        return [(i + 1) % int(interval) != 0 for i in range(n_layers)]
    if not any(k.startswith(f"{model.arch}.ssm.") for k in model.metadata):
        return [False] * n_layers
    # generic: a layer with SSM tensors and no K/Q projection is recurrent
    out = []
    for i in range(n_layers):
        names = tensors_by_layer.get(i, ())
        has_ssm = any(".ssm_" in n for n in names)
        has_attn = any(x in n for n in names for x in (".attn_k.", ".attn_q.", ".attn_kv"))
        out.append(has_ssm and not has_attn)
    return out


_SHARD = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)", re.I)


def model_name(path, meta_name=None):
    """The name to show: the file name, which uploaders keep accurate (Qwen's own
    Qwen3-4B-Q4_K_M.gguf says "Qwen3 4B Instruct Awq" inside). The name stored in the file
    only when the file name says nothing (Ollama's sha256-... blobs)."""
    base = _SHARD.sub("", os.path.basename(str(path or "")).replace("\\", "/").split("/")[-1])
    stem = base[:-5] if base.lower().endswith(".gguf") else base
    if stem and not re.fullmatch(r"(sha256[-:])?[0-9a-f]{16,}", stem, re.I):
        return stem
    return meta_name or stem or "model"


def profile(model):
    n_layers_all = int(model.get("block_count", 0))
    n_nextn = int(model.get("nextn_predict_layers", 0) or 0)
    n_layers = n_layers_all - n_nextn  # MTP layers are not loaded by default
    n_embd = int(model.get("embedding_length", 0))
    n_head = _per_layer(model.get("attention.head_count", 0), n_layers)
    n_head_kv = _per_layer(model.get("attention.head_count_kv", n_head), n_layers, n_head)
    head_dim_default = n_embd // max(1, n_head[0]) if n_head and n_head[0] else 0
    k_len = int(model.get("attention.key_length", head_dim_default))
    v_len = int(model.get("attention.value_length", k_len))
    n_ff = max(_per_layer(model.get("feed_forward_length", 4 * n_embd), n_layers) or [0])
    if model.get("expert_feed_forward_length"):
        n_ff = max(n_ff, int(model.get("expert_feed_forward_length"))
                   * max(1, int(model.get("expert_used_count", 1))))

    layer_bytes = [0] * n_layers
    expert_bytes = [0] * n_layers
    embd = output = other = lazy = 0
    has_output_weight = False
    max_expert_tensor = 0
    n_params = 0
    n_expert_params = 0
    type_bytes = {}
    cpu_extra = [0] * n_layers
    tensors_by_layer = {}
    nextn_bytes = 0
    for t in model.tensors:
        mm = _LAYER_RE.match(t.name)
        if mm:
            tensors_by_layer.setdefault(int(mm.group(1)), []).append(t.name)
        if mm and int(mm.group(1)) >= n_layers:
            nextn_bytes += t.nbytes
            continue  # MTP/NextN layer: skipped (TENSOR_SKIP) unless MTP is enabled
        if t.name.startswith(LOOKUP_TABLE) and t.nbytes > LAZY_MIN:
            lazy += t.nbytes  # nor in the parameter count: Qwen4-35B is 35B without its table
            continue
        count = 1
        for d in t.shape:
            count *= d
        n_params += count
        if "_exps" in t.name:
            n_expert_params += count
        type_bytes[t.type_name] = type_bytes.get(t.type_name, 0) + t.nbytes
        m = _LAYER_RE.match(t.name)
        if m and int(m.group(1)) < n_layers:
            i = int(m.group(1))
            layer_bytes[i] += t.nbytes
            if "_exps" not in t.name:
                cpu_extra[i] += int(t.nbytes * (cpu_format_cost(t.type_name) - 1))
            if "_exps" in t.name:
                expert_bytes[i] += t.nbytes
                max_expert_tensor = max(max_expert_tensor, t.nbytes)
        elif t.name.startswith("token_embd"):
            embd += t.nbytes
        elif t.name.startswith("output"):
            output += t.nbytes
            has_output_weight |= t.name == "output.weight"
        else:
            other += t.nbytes
    output += other  # rope freqs, etc. – tiny
    tied = not has_output_weight
    if tied:
        output += embd  # the output head is a copy of token_embd

    is_recr = _recurrent_layers(model, n_layers, tensors_by_layer)
    kv = [0 if r else h * (k_len + v_len) * 2 for h, r in zip(n_head_kv, is_recr)]
    d_conv = int(model.get("ssm.conv_kernel", 0) or 0)
    d_inner = int(model.get("ssm.inner_size", 0) or 0)
    d_state = int(model.get("ssm.state_size", 0) or 0)
    n_group = int(model.get("ssm.group_count", 0) or 0)
    rs = (max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state) + d_state * d_inner) * 4
    quant = max(type_bytes, key=type_bytes.get) if type_bytes else "?"
    return ModelProfile(
        name=model_name(model.path, model.metadata.get("general.name")),
        arch=model.arch, n_layers=n_layers, n_params_b=n_params / 1e9,
        vocab_id="/".join(str(model.metadata[k]) for k in ("tokenizer.ggml.model",
                                                           "tokenizer.ggml.pre")
                          if k in model.metadata),
        quant=quant, n_ctx_train=int(model.get("context_length", 4096)),
        n_vocab=model.array_lengths.get("tokenizer.ggml.tokens",
                                        int(model.get("vocab_size", 32000))),
        n_embd=n_embd, n_ff=n_ff, layer_bytes=layer_bytes,
        layer_expert_bytes=expert_bytes, embd_bytes=embd, output_bytes=output,
        tied_embeddings=tied, kv_bytes_per_token=kv,
        is_swa=_swa_layers(model, n_layers),
        n_expert=int(model.get("expert_count", 0)),
        n_expert_params_b=n_expert_params / 1e9, cpu_extra_bytes=cpu_extra,
        n_expert_used=int(model.get("expert_used_count", 0)),
        sliding_window=int(model.get("attention.sliding_window", 0)),
        max_expert_tensor=max_expert_tensor,
        n_nextn=n_nextn, nextn_bytes=nextn_bytes, lazy_bytes=lazy, is_recr=is_recr, rs_bytes_per_layer=rs if any(is_recr) else 0,
    )


# ---------------------------------------------------------------- evaluation

def kv_cells(p, layer, n_ctx):
    if p.is_swa[layer]:
        cells = min(n_ctx, p.sliding_window + N_UBATCH)
        return -(-cells // 256) * 256
    return n_ctx


def moe_miss_slope(p):
    """0.09 at 128 experts, 0.22 at 256: the two counts measured, and not beyond them. Estimate
    against new topics: Ornith +8%, Qwen3-30B -2% (overflow 0.25), +30% (0.49), and -1% on the
    reference laptop (0.63)."""
    return MOE_MISS_SLOPE * min(2.0, max(1.0, p.n_expert / 128)) ** 1.3


def kv_bytes(p, n_ctx, kv_type, layers):
    scale = KV_BYTES[kv_type] / 2.0
    return int(sum(p.kv_bytes_per_token[i] * kv_cells(p, i, n_ctx) for i in layers) * scale)


def compute_buffer(p, n_ctx, cpu_experts=False, n_ubatch=N_UBATCH):
    """GPU scratch buffer; fitted to measurements (flash attention on, -np 1):
    activations scale with n_ff/n_embd, attention masks with n_ctx * n_ubatch."""
    acts = N_UBATCH * 4 * (3 * p.n_ff + 4 * p.n_embd)
    attn = n_ctx * N_UBATCH * 9.4
    buf = max(32 * MiB, acts + attn - 29.6 * MiB)
    if cpu_experts:
        # batches upload CPU-held expert tensors to the GPU one at a time
        # (measured 226 MiB vs 60 MiB on Qwen3-30B-A3B; single-model fit)
        buf += p.max_expert_tensor + 40 * MiB
        if n_ubatch > N_UBATCH:
            buf += MOE_UBATCH_EXTRA
    return int(buf)


@dataclass
class Plan:
    strategy: str
    n_ctx: int
    kv_type: str
    ngl: int                    # llama.cpp -ngl (counts the output head as a layer)
    n_cpu_moe: int = 0          # layers whose experts stay in RAM
    gpu_bytes: int = 0          # all llama.cpp GPU buffers (excl. CUDA context)
    ram_bytes: int = 0
    disk_streaming: bool = False
    est_tok_s: float = 0.0          # at the start of a chat (DEPTH_SHORT tokens)
    est_tok_s_long: float = 0.0     # deep into a chat (DEPTH_LONG tokens)
    n_ubatch: int = N_UBATCH        # llama.cpp -ub/-b (bigger with experts in RAM)
    breakdown: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    moe_cache_mib: int = 0          # llama.cpp --moe-cache-mib (0: no expert cache)

    def server_args(self, model_path, threads):
        """llama-server arguments for this plan (without the executable)."""
        a = ["-m", model_path, "-c", str(self.n_ctx), "-ngl", str(self.ngl),
             "-fa", "on", "-np", "1", "-t", str(threads)]
        if self.kv_type != "f16":
            a += ["-ctk", self.kv_type, "-ctv", self.kv_type]
        if self.n_cpu_moe:
            a += ["--n-cpu-moe", str(self.n_cpu_moe)]
        if self.n_ubatch != N_UBATCH:
            a += ["-ub", str(self.n_ubatch), "-b", str(self.n_ubatch)]
        if self.moe_cache_mib:
            a += ["--moe-cache-mib", str(self.moe_cache_mib),
                  "--moe-cache-cpu-share", str(MOE_CACHE_CPU_SHARE)]
        return a

    def llama_args(self, model_path, threads):
        import shlex
        return shlex.join(["llama-server"] + self.server_args(model_path, threads))


DEPTH_SHORT, DEPTH_LONG = 256, 4096


def evaluate(p, hw, ngl, n_cpu_moe, n_ctx, kv_type, gpu_bw=None, cpu_bw=None,
             disk_bw=None, token_overhead=None, depth=DEPTH_SHORT, n_ubatch=None,
             moe_cache=0):
    """Memory use and speed estimate of one concrete llama.cpp configuration.
    n_ubatch None: MOE_UBATCH when experts stay in RAM, else llama.cpp's 512.
    moe_cache: bytes of llama.cpp's GPU cache of recently used experts (--moe-cache-mib)."""
    if n_ubatch is None:
        n_ubatch = MOE_UBATCH if (p.is_moe and n_cpu_moe > 0) else N_UBATCH
    gpu_bw = gpu_bw or CAL["gpu_bw"]
    cpu_bw = cpu_bw or CAL["cpu_bw"]
    disk_bw = disk_bw or CAL["disk_bw"]
    token_overhead = CAL["token_overhead"] if token_overhead is None else token_overhead
    L = p.n_layers
    has_gpu = bool(hw.gpus)
    slots = p.n_slots
    ngl = min(ngl, slots) if has_gpu else 0
    start = slots - ngl                      # first slot on GPU (MTP slots hold nothing)
    gpu_layers = [i for i in range(L) if i >= start]
    cpu_layers = [i for i in range(L) if i < start]
    out_on_gpu = ngl >= 1
    k = min(n_cpu_moe, L)
    act = p.active_fraction

    def exp_cpu(i):
        return p.layer_expert_bytes[i] if i < k else 0

    gpu_w = sum(p.layer_bytes[i] - exp_cpu(i) for i in gpu_layers)
    cpu_w = sum(p.layer_bytes[i] for i in cpu_layers) + sum(exp_cpu(i) for i in gpu_layers)
    cpu_w += p.embd_bytes
    if out_on_gpu:
        gpu_w += p.output_bytes
    elif not p.tied_embeddings:
        cpu_w += p.output_bytes

    b = {
        "gpu_weights": gpu_w,
        "gpu_kv": kv_bytes(p, n_ctx, kv_type, gpu_layers),
        "gpu_compute": compute_buffer(p, n_ctx, k > 0 and p.is_moe, n_ubatch) if has_gpu else 0,
        "cpu_weights": cpu_w,
        "cpu_kv": kv_bytes(p, n_ctx, kv_type, cpu_layers),
    }
    if p.rs_bytes_per_layer:
        b["gpu_rs"] = p.rs_bytes_per_layer * sum(1 for i in gpu_layers if p.is_recr[i])
        b["cpu_rs"] = p.rs_bytes_per_layer * sum(1 for i in cpu_layers if p.is_recr[i])
    if moe_cache:
        b["gpu_moe_cache"] = int(moe_cache)
    gpu_total = (b["gpu_weights"] + b["gpu_kv"] + b["gpu_compute"] + b.get("gpu_rs", 0)
                 + b.get("gpu_moe_cache", 0))
    ram_total = b["cpu_weights"] + b["cpu_kv"] + b.get("cpu_rs", 0) + 64 * MiB
    ram_free = max(0, hw.ram_available - ram_reserve(hw))
    # MoE experts are mmapped and paged in lazily: only the used ones need RAM.
    cpu_exp_bytes = sum(exp_cpu(i) for i in gpu_layers) + sum(
        p.layer_expert_bytes[i] for i in cpu_layers)
    ram_need = ram_total - cpu_exp_bytes * (1 - MOE_WORKING_SET)
    streaming = ram_need > ram_free

    # bytes read per generated token (embedding lookup is ~free; experts: active share)
    def read(i, on_gpu_dev):
        dense = p.layer_bytes[i] - p.layer_expert_bytes[i]
        e_gpu = (p.layer_expert_bytes[i] - exp_cpu(i)) * act
        e_cpu = exp_cpu(i) * act
        if on_gpu_dev:
            return dense + e_gpu, e_cpu
        return 0, dense + p.layer_expert_bytes[i] * act
    g_read = c_read = 0.0
    for i in range(L):
        g, c = read(i, i >= start)
        g_read += g
        c_read += c
    if out_on_gpu:
        g_read += p.output_bytes
    else:
        c_read += p.output_bytes
    up_read, hit = 0.0, 0.0
    cached = sum(exp_cpu(i) for i in gpu_layers)
    if moe_cache and p.is_moe and cached:
        # Expert cache: hits are read on the GPU; of the misses, MOE_CACHE_CPU_SHARE are
        # computed on the CPU and the rest cross PCIe.
        hit = moe_cache_hit_rate(moe_cache / cached)
        e_read = cached * act
        g_read += e_read * hit
        up_read = e_read * (1 - hit) * (1 - MOE_CACHE_CPU_SHARE)
        c_read -= e_read * (1 - (1 - hit) * MOE_CACHE_CPU_SHARE)
    t = token_overhead + g_read / gpu_bw + up_read / CAL.get("pcie_bw", DEFAULT_PCIE_BW)
    t += (len(cpu_layers) + (0 if out_on_gpu else 1)) * cpu_layer_cost()
    if p.is_moe:
        # experts computed on the CPU: in RAM-expert layers on the GPU and in CPU layers alike
        t += (sum(1 for i in gpu_layers if exp_cpu(i)) + len(cpu_layers)) * (
            MOE_CACHE_LAYER_S if hit else moe_cpu_layer_cost())
    # formats the CPU decodes slowly take longer than their bytes (not for MoE experts: the one
    # MoE measured with IQ3_S experts, Qwen3.6, is already predicted within 7%)
    c_extra = sum(p.cpu_extra_bytes[i] for i in cpu_layers) if p.cpu_extra_bytes else 0
    t += c_extra / cpu_bw
    if c_read:
        if p.is_moe and ram_total > ram_free:
            # Experts beyond free RAM: share of expert reads that miss the page cache
            # (skewed routing keeps hot experts cached), paid as random disk reads.
            over = (ram_total - ram_free) / max(1, ram_total)
            miss = moe_miss_slope(p) * over
            t += c_read * (1 - miss) / cpu_bw + c_read * miss / disk_rand_bw()
            streaming = streaming or miss > 0.01
        elif streaming:
            # dense: every weight is read each token, so misses grow linearly
            over = (ram_need - ram_free) / max(1, ram_need)
            t += c_read * (1 - over) / cpu_bw + c_read * over / disk_bw
        else:
            t += c_read / cpu_bw
    # attention reads the KV cache of every token so far
    def with_kv(d):
        d = min(d, n_ctx)
        return (t + kv_bytes(p, d, kv_type, gpu_layers) / gpu_bw
                + kv_bytes(p, d, kv_type, cpu_layers) / CAL["cpu_attn_bw"])
    speed = 1.0 / with_kv(depth)
    speed_long = 1.0 / with_kv(DEPTH_LONG)

    if not has_gpu or ngl == 0:
        strategy = "CPU only"
    elif ngl == slots and k == 0:
        strategy = "full GPU"
    elif p.is_moe and ngl == slots and moe_cache and hit:
        strategy = (f"MoE: all layers on GPU, experts of {k} layers in RAM, "
                    f"{moe_cache / GiB:.1f} GB GPU cache of recently used experts")
    elif p.is_moe and ngl == slots:
        strategy = f"MoE: all layers on GPU, experts of {k} layers in RAM"
    elif p.is_moe and k > 0:
        strategy = f"MoE: {ngl}/{slots} layers on GPU, experts of {k} layers in RAM"
    else:
        strategy = f"partial GPU offload ({ngl}/{slots} slots on GPU)"
    b["ram_working_set"] = int(ram_need)
    if p.is_moe and ram_total > ram_free:
        b["moe_miss"] = moe_miss_slope(p) * (ram_total - ram_free) / max(1, ram_total)
    b["read_gpu"], b["read_cpu"] = int(g_read), int(c_read)
    b["cpu_extra"] = int(c_extra)
    if hit:
        b["moe_cache_hit"], b["read_upload"] = hit, int(up_read)
    return Plan(strategy, n_ctx, kv_type, ngl, k, gpu_total, ram_total,
                streaming, speed, speed_long, n_ubatch, b,
                moe_cache_mib=int(moe_cache // MiB) if hit else 0)


def breakdown(p, plan, hw=None):
    from . import hardware
    hw = hw or hardware.Hardware(0, 1 << 62, 0, 1, [hardware.GPU("x", 0, 0, "cuda")])
    return evaluate(p, hw, plan.ngl, plan.n_cpu_moe, plan.n_ctx, plan.kv_type).breakdown


# ------------------------------------------------------------------- search

# Quality cost of KV quantization, as a speed multiplier it must beat:
# q8_0 is near-lossless; q4_0 must buy a clear (>15%) speedup to be chosen.
KV_PENALTY = {"f16": 1.0, "q8_0": 1.02, "q4_0": 1.15}


def make_plan(p, hw, n_ctx=None, kv_type=None, vram_reserve=None, **bw):
    n_ctx = min(n_ctx or 8192, p.n_ctx_train)
    reserve = GPU_RESERVE if vram_reserve is None else vram_reserve
    vram = max(0, hw.vram_free - reserve) if hw.gpus else 0
    L = p.n_layers
    kv_types = [kv_type] if kv_type else list(KV_BYTES)
    moe_opts = range(L + 1) if p.is_moe else [0]

    candidates = []
    for kvt in kv_types:
        for k in moe_opts:
            # GPU use grows with ngl, so take the largest ngl that fits.
            for ngl in range(p.n_slots, -1, -1) if hw.gpus else [0]:
                c = evaluate(p, hw, ngl, k, n_ctx, kvt, **bw)
                if ngl == 0 or c.gpu_bytes <= vram:
                    candidates.append(c)
                    break

    def score(c):
        # The speed model already charges disk reads for streamed weights. Speed is judged over
        # a chat, not only its first token: the average of the start and DEPTH_LONG tokens in.
        # Layouts that run attention on the CPU look as fast at the start and then fall behind
        # (Qwen3-Coder-30B-A3B Q6_K, 8 GB GPU: 15 layers on GPU 20.7 -> 18.9 tok/s, experts in
        # RAM 20.2 -> 19.9 tok/s with 4x bigger prompt batches).
        speed = (c.est_tok_s + (c.est_tok_s_long or c.est_tok_s)) / 2
        return (c.disk_streaming, -speed / KV_PENALTY[c.kv_type])

    candidates.sort(key=score)
    best = candidates[0]
    over = best.ram_bytes - max(0, hw.ram_available - ram_reserve(hw))
    if best.disk_streaming and over > 0:
        best.breakdown["disk_bytes"] = int(min(over, p.total_bytes))
    if best.disk_streaming and p.is_moe:
        best.notes.append(
            f"the experts need {over / 1e9:.0f} GB more than the free RAM: rarely used ones "
            f"stay on disk (~{best.breakdown.get('moe_miss', 0):.0%} of expert reads, after "
            "warm-up). Closing other apps speeds it up.")
        best.notes.append(
            "the first answers after start and long prompts are slow: reading a prompt touches "
            "nearly every expert, so much of the model is read from disk (measured: 122B model, "
            "2x RAM: 4-13 tok/s prompt reading, 4 tok/s at first, 5 tok/s once warm)")
    elif best.disk_streaming:
        best.notes.append("weights exceed free RAM: part streams from disk via mmap "
                          "(slow). A smaller quant (e.g. Q3_K / IQ2) would fit.")
    if p.is_moe:
        best.notes.append(f"MoE: {p.n_expert_used}/{p.n_expert} experts active per token")
    phone = getattr(hw, "phone", None)
    if phone and not best.disk_streaming and \
            best.ram_bytes > max(0, phone.ram_free_now - ram_reserve(hw)):
        best.notes.append(
            f"needs more than the {phone.ram_free_now / 1e9:.1f} GB free right now: Android "
            "closes background apps to make room. Close the ones you need first, and keep "
            "Termux open while the model runs.")
    return best, candidates


def disk_line(p, plan):
    """One line on a model that runs partly from disk ("" when it fits in memory). Shown by
    `plan` and `run`; the window reads it (gui.disk_label)."""
    on_disk = plan.breakdown.get("disk_bytes", 0)
    if not on_disk:
        return ""
    v = plan.est_tok_s
    speed = f"{v:.0f}" if v >= 2 else f"{v:.1f}" if v >= 0.1 else f"{v:.2f}"
    d = 0 if p.total_bytes >= 10e9 else 1
    size = f"about {on_disk / 1e9:.{d}f} of {p.total_bytes / 1e9:.{d}f} GB stays on disk"
    if p.is_moe:
        return f"{size}; about {speed} tok/s once warmed up, the first answers are slower"
    return f"{size} and is read again for every token: very slow, about {speed} tok/s"


def table_line(p):
    """One line on a lookup table that llama.cpp reads from disk ("" when there is none)."""
    if not p.lazy_bytes:
        return ""
    return (f"{p.lazy_bytes / 1e9:.1f} of {p.total_bytes / 1e9:.1f} GB is a lookup table that stays "
            "on disk and needs no memory; keep the model on an SSD")


def max_context(p, hw, kv_type="q8_0"):
    """Largest context (power-of-two steps) that keeps the whole model on GPU."""
    if not hw.gpus:
        return 0
    vram = max(0, hw.vram_free - GPU_RESERVE)
    best, ctx = 0, 1024
    while ctx <= p.n_ctx_train:
        if evaluate(p, hw, p.n_slots, 0, ctx, kv_type).gpu_bytes > vram:
            break
        best, ctx = ctx, ctx * 2
    return best
