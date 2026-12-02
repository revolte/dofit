# modelfit

**Run big AI language models on the computer you already have.**

You can run a 30-billion-parameter model on a laptop with a 6 GB graphics card
and 15 GB of RAM, at a usable 16-19 tokens (word pieces) per second. You just
have to place it right: the right layers on the GPU, the rest in RAM, the right
cache settings and the right compression level. Getting that right by hand
means trial, error and out-of-memory crashes.

modelfit does it for you. It reads a model file's header (never the whole
model), looks at your hardware, and works out how to run the model with
[llama.cpp](https://github.com/ggml-org/llama.cpp):

- **how much fits where:** GPU, RAM, or streamed from disk, to within about 1% of what llama.cpp actually allocates;
- **how fast it will be**, at the start of a chat and deep into one;
- **which models and compression levels** from Hugging Face your machine can run at all;
- and it **starts the model for you**, backing off automatically if the GPU runs out of memory.

It is a single Python package with no dependencies. It is developed and measured on
Linux; macOS and Windows are supported (RAM, CPU cores incl. Intel P/E cores, NVIDIA
GPUs, disk speed) but not yet tested on real machines: reports welcome.

## Install

```bash
pip install .            # from this folder (Python 3.9+)
# or, to keep it isolated:
pipx install .
```

You also need **llama-server** from llama.cpp to actually run models. Install
it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases),
your package manager (`brew install llama.cpp` on macOS, `winget install llama.cpp`
on Windows), or build it yourself. modelfit finds it on your `PATH`, in `~/llama.cpp`
(a release zip unpacked there), or you can set
`MODELFIT_LLAMA_SERVER=/path/to/llama-server`. Planning and recommending work without it,
and so does `translate --provider gemini|openrouter` (online, with a free key).

On Windows, use PowerShell; set a key with `setx GEMINI_API_KEY <key>` and open a new
window. `bench --cold` cannot drop a model from the file cache on macOS or Windows
(it says so and measures a warm start).

## Quick start

```bash
modelfit recommend                 # which popular models fit this machine, and how fast
modelfit recommend --search coder  # search Hugging Face

modelfit run hf:Qwen/Qwen3-8B-GGUF:Q4_K_M   # download (once), plan, start
# -> open http://localhost:8080 to chat, or use the OpenAI-compatible API at /v1
```

Example `recommend` output (shortened) on a laptop with a 6 GB RTX 4050 and 15 GB RAM,
6.6 GB of it free:

```
 #  model (repo:quant)                               params    size  tok/s  setup
 1  ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M         35B/4A   21.7G     16  GPU+RAM experts
 4  prism-ml/Ternary-Bonsai-2-27B-gguf:Q2_0             27B    7.6G     14  GPU+CPU  (heavily compressed)
 9  AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF:Q5_K_M 24B/3A   17.3G     22  GPU+RAM experts
11  ornith-ai/Ornith-1.5-9B-GGUF:Q6_K                  9.0B    7.6G     18  GPU+CPU
13  XHToken/Spark-X2.6-4B-GGUF:Q4_K_M                  4.4B    3.5G     53  GPU
Too big for this machine (5): ornith-ai/Ornith-1.5-397B-GGUF (smallest 244 GB), ...
```

`35B/4A` means a *mixture-of-experts* model: 35 billion parameters in total, but
only about 4 billion are used for each token. These models are the best fit for
small machines: modelfit keeps the always-used parts on the GPU and the rarely-used
"experts" in RAM.

## Commands

| command | what it does |
|---|---|
| `modelfit recommend` | Ranks Hugging Face GGUF models for your machine. It reads only headers (a few MB per model, cached) and picks the best-quality compression up to Q6_K that fits and reaches `--min-speed` (default 10 tok/s). Use `--repo user/name-GGUF` to check specific repos. |
| `modelfit run MODEL` | Plans and starts `llama-server` (llama.cpp by default; `--engine ik` uses [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) if installed). Models with MTP heads get speculative decoding automatically (`--mtp off` to disable). MODEL can be a `.gguf` file, an Ollama model name (e.g. `qwen3:8b`), or `hf:user/repo:QUANT`. Use `--ctx 32768` for a longer context, `--dry-run` to only print the command, and put extra llama-server flags after `--`. |
| `modelfit plan MODEL` | Prints the plan (memory, speed, maximum context) and the llama-server command. |
| `modelfit ollama` | Plans every model installed in Ollama. |
| `modelfit probe` | Measures this machine's real speeds once (~70 s, needs a small local model) and saves them; estimates for this machine then use your numbers instead of defaults. |
| `modelfit hw` | Shows the detected RAM, GPU and CPU. |
| `modelfit translate FILE.pdf --to English` | Translates a PDF with the running local model and keeps its layout: each paragraph is replaced in place with the same size, colour, weight, alignment and bullet indent; images and graphics stay untouched. Uses the PDF's own font when it has every character, otherwise the same free font from Fontsource (only the font name is sent) or the closest system font. Needs `pip install pymupdf` and a server from `modelfit run` (or `--server http://127.0.0.1:11434 --model NAME` for Ollama). Translations are cached in `OUT.pdf.cache.json`, so an interrupted run resumes. Scanned PDFs (no text layer) are left as they are. |
| `modelfit memory stats\|export\|import` | Shows the shared translation memory, exports it to a CSV file to review in a spreadsheet, and imports your corrections (they become *checked* entries the model never overwrites). |
| `modelfit bench MODEL` | Runs a plan for real and compares predicted with measured memory and speed (for developers). |

**Planning for someone else's computer:** `plan` and `recommend` accept
`--ram GB --vram GB`. For example, `modelfit recommend --ram 8` answers "what can
an 8 GB laptop without a GPU run?".

## Glossary and translation memory (translate)

**Glossary.** A CSV file of terms that must always be translated the same way. For
`--from English --to French` it is loaded from `~/.config/modelfit/glossary/english-french.csv`
(more files with `--glossary FILE`):

```
# source term,target term   (same on both sides = keep as is)
ashing,calcination
analytical blank,blanc analytique
MODEL X200,MODEL X200
```

Only the terms that occur in a batch are sent to the model, in the request itself (the system
prompt stays identical, so the server keeps reusing its cache). Each translation is then checked;
plurals, gender endings, accents and small linking words (*de/des/d'*) are tolerated. A text that
still misses a term is retried alone and, if needed, listed at the end for you to check.

**Translation memory.** Every translated text is stored in `~/.local/share/modelfit/memory.sqlite`
and reused by all later documents, without the model. Translating the same 20-page brochure
again takes 1 s instead of ~4 min. A second brochure reused 12% of its text. To correct wording:

```bash
modelfit memory export fixes.csv --from English --to French   # open in a spreadsheet, fix 'translation'
modelfit memory import fixes.csv                              # corrections win from now on
```

`--refresh` translates again anyway; `--no-memory` neither reads nor writes the memory.

## How it works

1. **Read the header.** A GGUF file starts with its metadata and a table of
   every tensor. modelfit reads only that part, from disk or with HTTP range
   requests from Hugging Face, so it gets exact per-layer sizes without
   downloading the model.
2. **Model llama.cpp's memory use.** Weights per layer, the KV cache (including
   sliding-window layers, which cache only a window, and hybrid recurrent layers,
   which keep a small fixed state), compute buffers, and how `-ngl` and
   `--n-cpu-moe` split the model, following llama.cpp's own placement rules.
3. **Estimate speed.** Generating one token reads the active weights once, so
   speed comes mostly from memory bandwidth: GPU memory, system RAM and disk,
   plus fixed per-token and per-layer costs and the cost of reading a growing
   KV cache. For mixture-of-experts models with experts in RAM, it estimates the
   share of experts actually touched and slows the estimate down when that
   share no longer fits in free RAM.
4. **Search.** It tries every GPU/RAM split and KV-cache type, keeps the ones
   that fit, and picks the fastest. It slightly prefers better cache quality
   (q8_0 must win clearly over f16, and q4_0 by more than 15%).

## How accurate is it?

Measured against llama.cpp on one laptop (RTX 4050 6 GB, Core Ultra 7 155H,
15 GB RAM). The raw data is in `results/` and the test suite checks it on every run.

| | accuracy |
|---|---|
| Memory (11 configurations: 4B-30B, dense, sliding-window, MoE, contexts up to 128k) | within 1% for weights and KV cache; compute buffers within ~30 MiB |
| Speed, model fully on the GPU (with `modelfit probe`) | within ±6% |
| Speed, mixture-of-experts with experts in RAM | within ~5% |
| Speed, model split between GPU and CPU | 11-35% optimistic |

**Known limits:**
- Speeds have been measured on **one machine so far**. The memory model doesn't
  depend on the hardware, but speed does: run `modelfit probe` on yours.
  Measurements from other machines are the most useful contribution right now
  (see below).
- Estimates for CPU-heavy plans are optimistic, partly because this laptop's
  CPU speed varies by about ±20% from run to run.
- Speed for newer hybrid architectures (recurrent and attention layers mixed)
  is estimated, not yet measured.
- Very small models (under 1B) run faster than predicted.
- NVIDIA GPUs are detected automatically (through `nvidia-smi`). For other GPUs,
  pass `--vram` to `plan` and `recommend`.

## Contributing measurements

The best way to make modelfit accurate for everyone is to measure more machines:

```bash
modelfit probe                     # ~70 s, saves your machine's speeds
modelfit bench qwen3:8b --out my-machine.jsonl
```

`bench` starts llama-server with modelfit's plan, reads llama.cpp's actual buffer
sizes and the generation speed, prints predicted vs measured, and appends a JSON
record. Sharing that file, together with your CPU, GPU and RAM, helps tune the model.

## Development

```bash
python3 -m unittest discover -s tests -t .     # 32 tests, ~3 s, no network or GPU needed
```

The tests replay the real measurements (`tests/data/measured.json`) through the
planner using stored model profiles, so they run anywhere without model files.
`tests/make_fixtures.py` regenerates that data from `results/*.jsonl` and local
models.

## License

MIT
