# MoE model bigger than RAM: Ornith-1.5-122B on a 30 GB machine (2026-12-02)

Machine: ThinkPad P16v Gen 1, i9-13900H (6P+8E), 30 GB RAM, RTX 2000 Ada 8 GB, NVMe
(3.45 GB/s sequential, 1.52 GB/s random 128 KiB x 6 threads). llama.cpp b12921, 6 threads.

Model: unsloth/Ornith-1.5-122B-GGUF UD-Q3_K_XL, 59.8 GB in 3 parts (2x RAM), qwen35moe,
48 layers, 256 experts / 8 active (~12B active). Plan: -ngl 50 --n-cpu-moe 47, ctx 8192:
GPU 6.6 GB (all buffers within 0-3% of llama.cpp's, compute buffer +29%), experts 48.6 GB
mmapped from disk, 29.4 GB RAM free.

## Speed

| phase | measured | old prediction | new prediction |
|---|---|---|---|
| cold start: load | 50.7 s | | |
| `bench --cold` (5 short requests) | 3.3-4.2 tok/s, prompt 4-13 tok/s | 11.5 | |
| warm, 256 tokens | 6.41 tok/s, 76 MB/token from disk | 11.5 | 8.3 |
| warm, 256 tokens | 6.34 tok/s, 82 MB/token | 11.5 | 8.3 |
| warm, 512 tokens | 7.21 tok/s, 54 MB/token | 11.5 | 8.3 |

The cold benchmark read 447 GB from disk in 503 s: each prompt touches nearly every expert.

## Findings
- The old model assumed only 50% of CPU experts are ever touched, so a 2x-RAM model
  "fit". In fact routing reaches nearly all experts, but unevenly: once warm only 3.4-5.2%
  of expert reads (1.57 GB/token) miss the page cache.
- Those misses are scattered page faults: the extra time per token (52-71 ms) corresponds to
  ~1.1 GB/s, close to random 128 KiB reads (1.5-1.6 GB/s), far from sequential 3.45 GB/s.
- Disk share vs overflow (part of CPU-side weights not fitting in free RAM), three points:
  Ornith 0.42 -> 3.4-5.2%; Qwen3-30B-A3B on the reference laptop 0.63 -> ~3.3%, 0.71 -> ~6.8%.
  A power law of the overflow fits none of them together; linear 0.08 x overflow fits all
  (and keeps the laptop replay tests in band).
- Prompt reading and the first answers are the real cost for models bigger than RAM.

## Changes
- planner: MoE misses = 0.08 x overflow, charged at the random-read speed; notes say how much
  comes from disk and warn about slow prompts/first answers.
- probe: measures random-read speed on the biggest model file you own (`--disk-file`); a small
  scratch file read 2.8 GB/s (drive cache), the 50 GB model file 1.5 GB/s.
- gguf_reader: split models (-00001-of-0000N) read all parts (the first may hold no tensors).
- recommend: considers files up to 3x RAM + VRAM (MoE); dense models still never stream.

## Open
- Still 15-30% optimistic once warm (8.3 predicted vs 6.3-7.2).
- Prompt-reading speed for streamed MoE is not modelled.
- One big model on one machine; miss slope from three points on two models.

# Prompt reading: bigger batches (same day)

1841-token prompt, Ornith-1.5-122B (2x RAM), plan -ngl 50 --n-cpu-moe 47:

| setting | prompt tok/s | disk read per prompt | GPU MiB |
|---|---|---|---|
| default (-ub 512) | 16 | 140 GB | 7097 |
| -ub 2048 -b 2048 | **50-56** | 62-66 GB | 7241 |
| -ub 4096 -b 4096 | 49-56 | 64-67 GB | 7793 |
| --no-op-offload | 21 | 121-130 GB | 6421 |
| -ub 2048 --no-op-offload | 50-53 | 51-62 GB | 6823 |

Each 512-token batch brought nearly every expert in from disk (and over PCIe) again.
Qwen3.6-35B-A3B (fits in RAM, 28 layers of experts in RAM): 312-443 -> 1047-1061 tok/s.
Generation speed unchanged; after a long prompt, Ornith generates ~3 tok/s (the prompt
evicted the hot experts) with any setting.

GPU compute buffer (llama.cpp -lv 4): Qwen3.6 320 -> 544 MiB, Ornith 810 -> 954 MiB.
The planner's formula is exact for Qwen3.6 at 512 but 234 MiB low for Ornith (576 vs 810);
no tensor-size combination explains it yet. MTP adds its own compute buffer, sized by the
batch: 416 MiB (Qwen3.6) / 488 MiB (Ornith) at 2048 -> MTP starts failed with OOM.

Changes: MoE plans with experts in RAM use -ub/-b 2048 (+240 MiB GPU budget); `run`
reserves 420 MiB for the MTP batch buffer of MoE models; on OOM, `run` first goes back to
512-token batches, then moves layers.

Translation (4 brochure pages, no memory, EN->FR): Qwen3.6 36 s with either batch size
(requests are short and the prompt prefix is cached: generation-bound). Ornith-122B
(MTP off; its MTP layer is 2.4 GB of Q8 experts) 358 s. Quality about even: Ornith better
on terms (perte au feu (PAF), sentence case), but lost "ease of use" twice and wrote
"au lieu de heures". Qwen3.6 stays the translation model.
