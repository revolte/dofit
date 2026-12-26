"""Which models from Hugging Face can this machine (or another one) actually run?

  dofit recommend                       # popular GGUF models
  dofit recommend --search qwen         # search Hugging Face
  dofit recommend --repo unsloth/X-GGUF --repo Y/Z-GGUF
  dofit recommend --ram 8 --vram 0      # for someone else's laptop
  dofit recommend --ram 8 --phone       # for an Android phone with 8 GB

Reads only GGUF headers (a few MB per model, cached); no model is downloaded.
For every model it picks the highest-quality quantization that fits in memory
and still generates at least --min-speed tokens/s, then ranks the models.
Files below --min-bits per weight (default 3) are not recommended: a smaller model
at normal compression usually answers better.
"""
import argparse
import concurrent.futures as cf
import sys
import urllib.error

from . import hardware, hf, planner

GB = 1e9
MAX_BPW = 6.8        # up to Q6_K: above it quality gains are negligible, speed drops
LOW_BPW = 3.6        # below ~Q3_K_M quality loss becomes noticeable
MIN_BPW = 3.0        # below it (IQ2, IQ1) not recommended unless asked (--min-bits)
BIGGER_THAN_MEMORY = 3.0   # consider files up to this many times RAM + VRAM (MoE streaming)
# Who made the files. Model makers publish official GGUFs; these quantizers are widely used and
# keep the original model. Everyone else is ranked after them (Windows test: an "Abliterated-
# Uncensored" IQ1_M upload came out above Qwen's own Qwen3-4B-GGUF).
OFFICIAL = {"qwen", "meta-llama", "google", "mistralai", "microsoft", "deepseek-ai", "ibm-granite",
            "openai", "nvidia", "allenai", "huggingfacetb", "zai-org", "moonshotai", "ggml-org",
            "baidu", "tencent", "lgai-exaone", "cohereforai", "stepfun-ai", "minimaxai"}
TRUSTED = {"unsloth", "bartowski", "lmstudio-community", "mradermacher", "thebloke"}
# Always checked besides the search results, so small computers get suggestions too (the most
# downloaded list has few small models). Only the SHOW_SMALL largest that run well are shown.
SMALL_MODELS = ["unsloth/Qwen3.5-9B-GGUF", "unsloth/Qwen3.5-4B-GGUF", "unsloth/Qwen3.5-2B-GGUF",
                "unsloth/Qwen3.5-0.8B-GGUF", "unsloth/gemma-4-E4B-it-GGUF",
                "unsloth/gemma-4-E2B-it-GGUF", "ibm-granite/granite-4.0-h-tiny-GGUF",
                "unsloth/Ministral-3-3B-Instruct-2512-GGUF", "unsloth/Phi-4-mini-instruct-GGUF"]
SHOW_SMALL = 3
# On a phone the most downloaded list is mostly models far too big (reading their headers took
# 286 MiB of mobile data on a Galaxy S24 Ultra): check only these, unless --search or --repo.
# Includes the Android app's own list.
PHONE_MODELS = SMALL_MODELS + ["unsloth/Qwen3-4B-Instruct-2507-GGUF", "bartowski/Llama-3.2-3B-Instruct-GGUF",
                               "unsloth/Qwen3-1.7B-GGUF", "bartowski/Llama-3.2-1B-Instruct-GGUF",
                               "unsloth/gemma-3-1b-it-GGUF", "Qwen/Qwen3-0.6B-GGUF"]
SHOW_PHONE = 6
MODIFIED = ("abliterat", "uncensor", "heretic", "jailbr", "nsfw", "erotic", "rp-")


def source(repo):
    """'official', 'trusted' (known quantizer), 'modified' (uncensored etc.) or 'other'."""
    owner = repo.split("/")[0].lower()
    if any(w in repo.lower() for w in MODIFIED):
        return "modified"
    if owner in OFFICIAL:
        return "official"
    return "trusted" if owner in TRUSTED else "other"


def small_models(search, found, models=None):
    """SMALL_MODELS (or `models`) to check besides `found`; with a search text, those whose
    name has its words."""
    words = (search or "").lower().split()
    have = {r.lower() for r in found}
    return [r for r in (models or SMALL_MODELS)
            if r.lower() not in have and all(w in r.lower() for w in words)]


def keep_small(results, small, show=SHOW_SMALL):
    """Drop the added small models that do not run well here, and all but the largest few."""
    def runs(r):
        return "plan" in r and not r.get("too_slow") and not r.get("low_quality")
    ok = sorted((r for r in results if r["repo"] in small and runs(r)),
                key=lambda r: -r["profile"].n_params_b)[:show]
    return [r for r in results if r["repo"] not in small or "error" in r or r in ok]


def rank_key(r, sort):
    """Normal compression from known sources first; then size (or speed)."""
    tier = {"official": 0, "trusted": 0, "other": 1, "modified": 2}[source(r["repo"])]
    squeezed = r["bpw"] < LOW_BPW
    main = -r["profile"].n_params_b if sort == "size" else -r["plan"].est_tok_s
    return (squeezed, tier, main)


def _bpw(variant, prof):
    # a lookup table on disk (Qwen4) is in neither: it says nothing about the model's compression
    return (variant.size - prof.lazy_bytes) * 8 / max(1, prof.n_params_b * 1e9)


def _ok(plan, prof, min_speed):
    if plan.disk_streaming and not prof.is_moe:
        return False
    return plan.est_tok_s >= min_speed


def evaluate_repo(repo, hw, ctx, min_speed, min_bits=MIN_BPW):
    """Best variant of one repo for this machine, as a result dict. "low_quality" is set when
    only files below min_bits per weight are fast enough."""
    res = {"repo": repo}
    try:
        variants = [v for v in hf.list_variants(repo) if v.size > 0]
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {**res, "error": f"listing failed: {e}"}
    if not variants:
        return {**res, "error": "no GGUF files"}
    # Files bigger than RAM + VRAM are still candidates: a MoE model reads only its
    # active experts per token, so the rest can stay on disk (mmap). The plan's speed
    # estimate (which charges the disk reads) decides; dense models never stream.
    total_mem = hw.ram_total + sum(g.vram_total for g in hw.gpus)
    usable = [v for v in variants if v.size < total_mem * BIGGER_THAN_MEMORY]
    if not usable:
        return {**res, "too_big": True, "smallest": variants[0]}

    ref = next((v for v in usable if v.quant in ("Q4_K_M", "UD-Q4_K_XL")),
               usable[len(usable) // 2])
    try:
        ref_prof, fetched = hf.fetch_profile(ref)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        return {**res, "error": f"header read failed: {e}"}
    res["fetched"] = fetched

    def plan_for(v, prof):
        best, _ = planner.make_plan(prof, hw, n_ctx=ctx)
        return best

    scored = []
    # some small models are published only as Q8_0: then that is the one to take
    max_bpw = max(MAX_BPW, min(_bpw(v, ref_prof) for v in usable))
    for v in usable:
        prof = ref_prof if v is ref else hf.scaled_profile(ref_prof, ref, v)
        if _bpw(v, prof) > max_bpw:
            continue
        plan = plan_for(v, prof)
        if _ok(plan, prof, min_speed):
            scored.append((_bpw(v, prof), v, prof, plan))
    if not scored:
        smallest = usable[0]
        prof = ref_prof if smallest is ref else hf.scaled_profile(ref_prof, ref, smallest)
        return {**res, "too_slow": True, "variant": smallest, "profile": prof,
                "plan": plan_for(smallest, prof)}

    # Highest quality that fits in free memory first: reading part of a MoE from disk works
    # but its speed is the least certain estimate (Windows test: a 19 GB file was ranked
    # first for 13 GB free). Heavily compressed or disk-streaming variants only when needed.
    def order(s):
        bpw, _, _, plan = s
        return (bpw < min_bits, plan.disk_streaming, bpw < LOW_BPW, -bpw)
    for bpw, v, prof, plan in sorted(scored, key=order):
        if v is not ref:
            try:
                prof, n = hf.fetch_profile(v)
                res["fetched"] += n
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                pass  # keep the scaled estimate
            plan = plan_for(v, prof)
            if not _ok(plan, prof, min_speed):
                continue
        if bpw < min_bits:
            res["low_quality"] = True
        return {**res, "variant": v, "profile": prof, "plan": plan, "bpw": bpw,
                "n_ok": len(scored), "n_variants": len(variants)}
    return {**res, "too_slow": True, "variant": usable[0], "profile": ref_prof,
            "plan": plan_for(usable[0], ref_prof)}


def active_params_b(prof):
    if not prof.is_moe:
        return prof.n_params_b
    if prof.n_expert_params_b and prof.n_expert:
        return prof.n_params_b - prof.n_expert_params_b * (1 - prof.n_expert_used / prof.n_expert)
    exp_share = sum(prof.layer_expert_bytes) / max(1, prof.total_bytes)
    return prof.n_params_b * (1 - exp_share * (1 - prof.active_fraction))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dofit recommend",
                                 description="Rank Hugging Face GGUF models for a machine.")
    ap.add_argument("--search", help="Hugging Face search text, e.g. 'qwen' or 'coder'")
    ap.add_argument("--repo", action="append", default=[], help="repo id (repeatable)")
    ap.add_argument("--limit", type=int, default=20, help="repos to consider (default 20), besides a few "
                         "well-known small models")
    ap.add_argument("--ctx", type=int, default=8192, help="context to plan for (default 8192)")
    ap.add_argument("--min-speed", type=float, default=10,
                    help="minimum tokens/s at chat start (default 10)")
    ap.add_argument("--min-bits", type=float, default=MIN_BPW,
                    help="do not recommend files with fewer bits per weight (default "
                         f"{MIN_BPW:g}; 0 = allow every compression)")
    ap.add_argument("--sort", choices=["size", "speed"], default="size",
                    help="rank by model size (default; bigger is usually smarter) or speed")
    ap.add_argument("--ram", type=float, help="plan for a machine with this RAM (GB)")
    ap.add_argument("--vram", type=float, default=0.0, help="...and this GPU memory (GB)")
    ap.add_argument("--phone", action="store_true", help="with --ram: an Android phone")
    a = ap.parse_args(argv)

    if a.ram and a.phone:
        hw = hardware.manual(a.ram, phone=True)
        planner.use_defaults(hw)
        where = f"an Android phone with {a.ram:g} GB RAM"
    elif a.ram:
        hw = hardware.manual(a.ram, a.vram)
        where = f"a machine with {a.ram:g} GB RAM" + (f" + {a.vram:g} GB GPU" if a.vram else ", no GPU")
    else:
        hw = hardware.detect()
        planner.load_calibration(hardware.machine_id(hw), hw)
        if hw.phone:
            where = (f"this phone (about {hw.ram_available / GB:.1f} GB RAM for a model, "
                     f"{hw.cpu_threads} CPU threads)")
        else:
            where = (f"this machine ({hw.ram_available / GB:.1f} GB RAM free"
                     + (f", GPU {hw.vram_free / GB:.1f} GB free" if hw.gpus else ", no GPU") + ")")
    phone_only = hw.phone is not None and not a.repo and not a.search
    try:
        repos = a.repo or ([] if phone_only else hf.search_repos(a.search, a.limit))
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"cannot reach Hugging Face: {e}")
    small = [] if a.repo else small_models(a.search, repos, PHONE_MODELS if hw.phone else None)
    if phone_only:
        print("On a phone: checking small models only (--search NAME to look at others).")
    repos = list(repos) + small
    print(f"Checking {len(repos)} model repos for {where}; context {a.ctx}, "
          f"at least {a.min_speed:g} tok/s ...", flush=True)

    results = []
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(evaluate_repo, r, hw, a.ctx, a.min_speed, a.min_bits): r for r in repos}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as e:   # one odd model header must not stop the ranking
                results.append({"repo": futs[f], "error": f"{type(e).__name__}: {e}"})
            print(f"\r  {i}/{len(repos)} checked", end="", flush=True)
    print()

    results = keep_small(results, small, SHOW_PHONE if hw.phone else SHOW_SMALL)
    good = [r for r in results if "plan" in r and not r.get("too_slow")
            and not r.get("low_quality")]
    good.sort(key=lambda r: rank_key(r, a.sort))
    if good:
        w = min(70, max(len(r["variant"].name) for r in good))
        terms = False
        print(f"\n{'#':>2}  {'model (repo:quant)':<{w}}{'params':>12}{'size':>8}{'tok/s':>7}  setup")
        for i, r in enumerate(good, 1):
            v, p, pl = r["variant"], r["profile"], r["plan"]
            params = f"{p.n_params_b:.0f}B" if p.n_params_b >= 100 else f"{p.n_params_b:.1f}B"
            if p.is_moe:
                params += f"/{active_params_b(p):.1f}A"
            setup = ("GPU" if pl.strategy == "full GPU" else
                     "CPU" if pl.strategy == "CPU only" else
                     "GPU+RAM experts" if pl.strategy.startswith("MoE") else "GPU+CPU")
            notes = []
            src = source(r["repo"])
            if src in ("official", "modified"):
                notes.append(src + (" (uncensored or altered)" if src == "modified" else ""))
            if r["bpw"] < LOW_BPW:
                notes.append("heavily compressed")
            if pl.disk_streaming:
                notes.append("reads part from disk")
            lic, _, lic_open = hf.model_license(r["repo"])
            if not lic_open:
                notes.append(f"license terms: {lic}" if lic else "license not stated")
                terms = True
            flag = ("  " + ", ".join(notes)) if notes else ""
            name = v.name if len(v.name) <= w else "…" + v.name[-(w - 1):]
            print(f"{i:>2}  {name:<{w}}{params:>12}{v.size / GB:>7.1f}G"
                  f"{pl.est_tok_s:>7.0f}  {setup}{flag}")
        print("\nRun one:  dofit run hf:<repo>:<quant>   "
              "(downloads it, then starts it with this plan)")
        if terms:
            print("'license terms': the model's license has its own conditions (e.g. Llama, Gemma); "
                  "`dofit run` shows where to read them before it downloads.")
    else:
        print("\nNo model met the requirements; try --min-speed lower, --search smaller models, "
              "or a higher --limit to check more of them.")

    big = [r for r in results if r.get("too_big")]
    slow = [r for r in results if r.get("too_slow")]
    low = [r for r in results if r.get("low_quality")]
    err = [r for r in results if "error" in r]
    if big:
        print(f"Too big for this machine ({len(big)}): "
              + ", ".join(f"{r['repo']} (smallest {r['smallest'].size / GB:.0f} GB)" for r in big[:8])
              + (" ..." if len(big) > 8 else ""))
    if low:
        print(f"Reach {a.min_speed:g} tok/s only below {a.min_bits:g} bits per weight, where answers "
              f"usually get worse ({len(low)}): "
              + ", ".join(f"{r['variant'].name} ({r['bpw']:.1f} bits, ~{r['plan'].est_tok_s:.0f})"
                          for r in low[:8])
              + (" ..." if len(low) > 8 else "") + "\n  (--min-bits 0 ranks them too)")
    if slow:
        print(f"Fit, but below {a.min_speed:g} tok/s ({len(slow)}): "
              + ", ".join(f"{r['repo']} (~{r['plan'].est_tok_s:.1f})" for r in slow[:8]))
    if err:
        print(f"Skipped ({len(err)}): " + ", ".join(f"{r['repo']}: {r['error']}" for r in err[:5]))
    fetched = sum(r.get("fetched", 0) for r in results)
    if fetched:
        print(f"(read {fetched / 2**20:.0f} MiB of model headers; cached for next time)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
