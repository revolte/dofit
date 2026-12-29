# Dofit

**Run big AI language models on the computer you already have.**

You can run a 30-billion-parameter model on a laptop with a 6 GB graphics card
and 15 GB of RAM, at a usable 16-19 tokens (word pieces) per second. You just
have to place it right: the right layers on the GPU, the rest in RAM, the right
cache settings and the right compression level. Getting that right by hand
means trial, error and out-of-memory crashes.

Dofit does it for you. It reads a model file's header (never the whole
model), looks at your hardware, and works out how to run the model with
[llama.cpp](https://github.com/ggml-org/llama.cpp):

- **how much fits where:** GPU, RAM, or streamed from disk, to within about 1% of what llama.cpp actually allocates;
- **how fast it will be**, at the start of a chat and deep into one;
- **which models and compression levels** from Hugging Face your machine can run at all;
- and it **starts the model for you**, backing off automatically if the GPU runs out of memory.

It is a single Python package with no dependencies. It is developed and measured on
Linux, and tested on Android phones (Galaxy S24 Ultra and Xiaomi 15T Pro, through Termux and the
[Android app](android/)); macOS and Windows are supported (RAM, CPU cores incl. Intel P/E cores, NVIDIA
GPUs, disk speed) but not yet tested on real machines: reports welcome.

## Install

Dofit was called *modelfit* until December 2026. The first run moves your saved settings
(`~/.config/modelfit`, `~/.cache/modelfit`) to the `dofit` folders; `MODELFIT_LLAMA_SERVER` still works.

```bash
pipx install dofit       # Python 3.9+, no other dependencies (or: pip install dofit)
# from a copy of this repository instead:
pipx install .
```

If pipx on Linux stops with *"Cannot write the shared pip path"*: newer versions of pipx (seen with 1.19.3)
refuse folders that your user group can write to, which is how Ubuntu creates them by default.
It happens with every package, not only Dofit. This fixes it:

```bash
chmod -R g-w "$(pipx environment --value PIPX_HOME)"
umask 022                # for this terminal only
pipx install dofit
```

With Jan, Ollama or LM Studio you need nothing else: `dofit jan`, `dofit ollama` and
`dofit lmstudio` tune the app you already have. To run models with `dofit run` you also
need **llama-server** from llama.cpp. Install
it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases),
your package manager (`brew install llama.cpp` on macOS, `winget install llama.cpp`
on Windows), or build it yourself. Dofit finds it on your `PATH`, in `~/llama.cpp`
(a release zip unpacked there), or you can set
`DOFIT_LLAMA_SERVER=/path/to/llama-server`. Planning and recommending work without it.

On an Android phone, use the Dofit app in [`android/`](android/README.md): it suggests the models
that fit the phone, downloads one and chats with it on the phone through llama.cpp, with no Termux.

On Windows, use PowerShell. `bench --cold` cannot drop a model from the file cache on
macOS or Windows (it says so and measures a warm start).

## Quick start

Already using **Jan, Ollama or LM Studio**? One command tunes all their models for this PC:

```bash
dofit setup                     # shows the changes, applies them after one "yes"
```

Or pick and run models with Dofit itself:

```bash
dofit recommend                 # which popular models fit this machine, and how fast
dofit recommend --search coder  # search Hugging Face

dofit run hf:Qwen/Qwen3-8B-GGUF:Q4_K_M   # download (once), plan, start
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

**Gated and private models** (the official Llama and Gemma files, for example) need your
Hugging Face account: accept the model's license on its page, then log in once with
`hf auth login` (from `pip install huggingface_hub`), or set `HF_TOKEN` to a token from
[your settings](https://huggingface.co/settings/tokens). Dofit sends the token only to
Hugging Face.

`35B/4A` means a *mixture-of-experts* model: 35 billion parameters in total, but
only about 4 billion are used for each token. These models are the best fit for
small machines: dofit keeps the always-used parts on the GPU and the rarely-used
"experts" in RAM.

## On an Android phone (Termux)

Dofit runs on Android phones (64-bit) in [Termux](https://termux.dev), a terminal app. Install
Termux from F-Droid or its GitHub releases, open it and type:

```bash
pkg update && pkg upgrade
pkg install python llama-cpp
pip install dofit

dofit recommend                 # models that fit this phone, and how fast
dofit run hf:unsloth/Qwen3.5-2B-GGUF:Q4_K_M   # or one from the list
# -> open http://localhost:8080 in the phone's browser to chat
```

On a phone Dofit plans for the CPU's big cores and leaves out the small power-saving ones,
which would slow the others down. The graphics chip shares the phone's memory and writes
answers about as fast as the CPU, so plans don't use it. To try it anyway, install
`llama-cpp-backend-vulkan` (or `llama-cpp-backend-opencl` on Snapdragon phones) and add
`-- -ngl 99` to `dofit run`. Android closes background apps when the app in front needs
memory, so Dofit counts on about half the phone's RAM for a model and keeps 1.5 GB or more free.
`dofit hw` shows what it found, and `dofit recommend --ram 8 --phone` plans for another phone.

- Keep Termux open with the screen on while you chat. With the screen off, Android slows llama.cpp down a lot (measured 2x or worse); `termux-wake-lock` only keeps it from being stopped.
- If Android stops the model, close other apps, or use a smaller model or `--ctx 2048`.
- Phones slow down when they get hot. `dofit probe` (after your first `dofit run`) measures
  this phone's real speed, so later estimates use it.
- `dofit code` (Test & fix) works on the phone too: `pkg install clang` for C and C++,
  `pkg install nodejs` for JavaScript. Android has no sandbox for it, so Dofit asks before it
  runs the AI's code.
- The Dofit window, and `dofit jan`, `ollama` and `lmstudio`, are for computers.

## The window

Prefer clicking to typing? `dofit gui` opens a window (`dofit-gui` does the same, and on
Windows opens without a terminal). It works on Windows, Linux and macOS with nothing else to
install; on Linux, tkinter may be a separate package (`sudo apt install python3-tk`).

- **Local AI (this PC):** pick a model from **Hugging Face** (search, or "Best for my PC"),
  one **already downloaded** (Ollama, LM Studio, Hugging Face and dofit's folders), or **your
  own `.gguf` file** (a fine-tune or merge you made: convert other formats with llama.cpp's
  `convert_hf_to_gguf.py` first). "Check fit" shows the plan, and says so when a model is bigger than your memory and runs partly from disk; "Start" downloads the model if
  needed and runs it with `dofit run`; "Stop" shuts it down.
  **Context (tokens)** is how much text the model can hold at once (question, answer and its
  thinking). "auto" starts at 8192 and the status line shows the real value; when a chat or
  Test & fix runs out of room, Dofit restarts the model with the next size (up to 32768) and
  asks again. Pick or type a number to choose it yourself (larger contexts use more memory).
  **Helper model** (optional) is a small model of the same family that guesses the next words
  for the big one (`dofit run BIG --helper SMALL` in a terminal).
- **Cloud AI:** Claude, ChatGPT, Gemini, Mistral, DeepSeek, Grok, Groq, OpenRouter, or any
  OpenAI-compatible server (Ollama, LM Studio, vLLM, ...). Paste your API key (or set
  `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, ...); "Refresh list" shows the
  models your key can use. Keys are saved only if you tick "Remember on this PC", in
  `~/.config/dofit/gui.json`, readable only by you.

The chat on the right talks to whichever tab is open, and shows a model's reasoning in grey.

**1. Your knowledge (optional)**, at the top left, comes before the model: it picks a
[knowledge pack](#answer-from-your-own-documents-knowledge-packs) for the local model to answer
from, with its sources under each answer. Once one is chosen, the window advises the model for
it on your PC (Qwen3-30B-A3B Instruct with 24 GB of memory or more, Qwen3-4B Instruct from
6 GB, Qwen3-1.7B below), and **Choose the advised model** selects it, from your downloaded
models or Hugging Face. **New ...** makes a pack from folders, files and websites, **Add ...**
adds more to the chosen one, and **Help** says how it all works.

`dofit gui --shortcut` adds Dofit to your app menu (Show Apps on GNOME, the menu on KDE and
others) or, on Windows, to the Start menu, so you can open it without a terminal.
`dofit gui --remove-shortcut` takes it away.

## Answer from your own documents (knowledge packs)

A model only knows what it learned in training: it has never read your suppliers' catalogues,
manuals or spare parts lists, and guesses part numbers with confidence. A **knowledge pack**
gives it those documents. Dofit reads them once, cuts them into passages and indexes them; for
each question it finds the best passages and gives them to the model with the question, and
the answer names its sources. Everything stays on your computer, and the model file is not
changed, so any model can use any pack.

```bash
dofit kb add suppliers example.com            # a website: its pages and the PDFs, Word and Excel files it links to
dofit kb add suppliers ~/Documents/catalogues # a folder (PDF, .docx, .xlsx, .csv, .txt, .md, .html)
dofit kb search suppliers "CF2-0047"          # the passages that match, without a model

dofit run hf:Qwen/Qwen3-8B-GGUF:Q4_K_M        # any model, in another terminal
dofit kb ask suppliers "Which gasket fits the CF-200 lid, and its price?"
dofit kb serve suppliers                      # then chat at http://localhost:8081
```

- **Websites:** Dofit starts at the address, reads the site's sitemap and follows links on the
  same site, obeys robots.txt, waits half a second between requests and skips shop pages (cart,
  account, sorting). Documents linked on other servers, such as a maker's catalogue, are
  downloaded too (`--same-site` to stop that). Menus, footers and text repeated on every page
  are left out. `dofit kb update suppliers` reads every source again and only re-indexes what
  changed; documents gone from the site or folder leave the pack.
- **Tables stay whole:** each row of a table (web page, Word, Excel, or a PDF read with
  `pdftotext -layout`) stays on one line, a long table is cut between rows with its header
  repeated, and a passage never spans two PDF pages, so a source says which page.
- **Search:** exact words find part numbers and model codes, written with or without their
  separators (`LLG-6.263.500`, `6.263.500`, `6263500`); a small embedding model
  ([Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), about 640 MB,
  downloaded once and run by llama-server, on the GPU when 2.5 GB are free) finds passages
  that say the same thing in other words or another language. A passage holding a code from
  the question comes first, and a word also finds its other endings and its cousin in another
  language (`spectromètre`, `spectrometer`). The model gets up to 10 passages (`-n` to change
  it). A question about a price looks first for passages that show an amount, your own quotes
  included. Without llama-server, word search alone works; `--embed none`
  chooses it, `--embed hf:<repo>:<quant>` another embedding model.
- **Chatting:** `dofit kb serve` puts the pack between you and the model `dofit run` started:
  open http://localhost:8081 for llama-server's chat page, or point any OpenAI-compatible app at
  http://localhost:8081/v1. Each answer ends with the sources it cited. In the window, choose
  the pack under **1. Your knowledge** (used with Local AI only, so documents are never sent to
  a cloud service); **New ...** and **Add ...** there do what `dofit kb add` does.
- **Sharing:** `dofit kb export suppliers` writes one file (`suppliers.dofit-pack.zip`: the
  passages and their index; `--with-files` adds the downloaded originals). It lists the
  sources first: everything in those documents goes with the file, so keep price lists and
  client documents in a separate pack. The other person runs `dofit kb import
  suppliers.dofit-pack.zip` and uses it with any model. Folder paths of your computer are not
  in the file, only file names.
- **Where packs are kept:** `~/.local/share/dofit/knowledge` (Windows:
  `%LOCALAPPDATA%\dofit\knowledge`, or `DOFIT_KB_DIR`); give a path instead of a name to keep
  a pack in a folder of your choice. `dofit kb list`, `info`, `remove` and `delete` manage them.
- **PDFs** need `pdftotext` (`sudo apt install poppler-utils`, `brew install poppler`, `winget
  install oschwartz10612.Poppler`) or `pip install pypdf`. Scanned PDFs without a text layer
  are listed as not read: Dofit does not read text in images.

## A local assistant for mail, the web and files (agent)

`dofit agent` is an assistant that works with the model `dofit run` started: it reads and
searches your mail, searches the web and reads pages and online PDFs, reads files in folders
you choose, and searches your [knowledge packs](#answer-from-your-own-documents-knowledge-packs).
It drafts and sends email and writes files only after you press **Approve** on exactly what it
will do. Nothing goes to a cloud AI.

```bash
dofit run hf:Qwen/Qwen3-8B-GGUF:Q4_K_M --ctx 32768   # or any model that knows tool calls
dofit agent mail add you@gmail.com      # once: tests the login, keeps it in a file only you can read
dofit agent                             # the chat page on this computer
dofit agent --lan                       # ... and on your phone: open the address it shows, type the code
dofit agent chat                        # in the terminal, with y/N for each action
```

- **Models:** any that uses tools through llama-server (Qwen3, Qwen3.5/3.6, Gemma 4, gpt-oss, Llama
  3.1+). Mail and web pages are long, so give it a context of 32k or more; older results are left
  out when the conversation gets too long. `--model hf:...` starts the model for you.
- **Mail:** IMAP and SMTP. Gmail and Google Workspace need IMAP turned on and an **app password**
  (Google account > Security > 2-Step Verification > App passwords); add `--gmail` for a Workspace
  address on your own domain, or `--imap HOST --smtp HOST:PORT` for other hosts. Reading never
  marks mail as read. Gmail accounts can search with Gmail's words (`from:`, `newer_than:7d`, ...).
- **Phone:** with `--lan` the page is served to the home Wi-Fi. A phone pairs once with a 6-digit
  code from the terminal (five wrong codes make a new one), then **Add to Home screen** gives it
  an icon. The connection is plain HTTP, fine at home but not on a public Wi-Fi.
  `--forget-devices` makes every paired device pair again.
- **Safety:** pages on this computer or the home network (the router, the model server) are never
  opened, also after a redirect; files only inside `dofit agent folders` (by default Documents,
  Downloads and Desktop); an existing file is replaced only when the approval says so. What the
  agent reads is given to the model as data with the rule never to follow instructions in it.
  A local model can still get things wrong, so read each approval before you press it.
- **Other programs:** `POST /api/ask` with `{"text": "..."}` and `Authorization: Bearer KEY`
  (`web_token` in `~/.config/dofit/agent.json`) returns the answer as JSON; approvals appear on the page.
- **Settings:** `~/.config/dofit/agent.json`: `server`, `instructions` (your own rules for the
  agent), `search_url` (your own SearXNG server instead of DuckDuckGo), `allow_private_web`.
  Chats are kept in `~/.local/share/dofit/agent`. `dofit agent status` shows what it can reach.

## Commands

Sizes are in decimal GB (10^9 bytes), as on Hugging Face, Ollama and LM Studio; an "8 GB" GPU
shows as 8.59 GB. Dofit warns when the laptop runs on battery or in a power-saving mode, or when
the GPU is held below its usual power: models then run much slower than planned.

| command | what it does |
|---|---|
| `dofit recommend` | Ranks Hugging Face GGUF models for your machine. It reads only headers (a few MB per model, cached) and picks the best-quality compression up to Q6_K that fits and reaches `--min-speed` (default 10 tok/s). It checks the most downloaded models plus a few well-known small ones, so small computers get suggestions too. Files below 3 bits per weight (IQ2, IQ1) are not recommended, because a smaller model at normal compression usually answers better; `--min-bits 0` allows them. Use `--repo user/name-GGUF` to check specific repos. |
| `dofit run MODEL` | Plans and starts `llama-server` (llama.cpp by default; `--engine ik` uses [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) if installed). Models with MTP heads get speculative decoding automatically (`--mtp off` to disable). Mixture-of-experts models too big for the GPU, but whose experts fit in RAM, use llama.cpp's cache of recently used experts by themselves (llama.cpp b12191 or later; `--moe-cache off` to disable): on an 8 GB GPU with 30 GB RAM, Qwen3.6-35B wrote 60-70% faster, Qwen3-30B 50-70% and gpt-oss-20b 13-18% (see results/moe-cache-2026-12-19.md). MODEL can be a `.gguf` file, an Ollama model name (e.g. `qwen3:8b`), or `hf:user/repo:QUANT` (the uploader may be left out, e.g. `hf:Qwen3-4B-GGUF:Q6_K`: the official or best-known repo of that name is used; downloaded once into `~/.cache/dofit/models` with progress; a dropped or stalled connection resumes by itself, and after Ctrl+C the same command continues; a copy already in the Hugging Face cache is reused). If the GPU runs out of memory at the start, Dofit backs off and remembers the placement that worked, so the next start does not fail first (`--forget` tries the original plan again). Use `--ctx 32768` for a longer context, `--dry-run` to only print the command, and put extra llama-server flags after `--`. Only this computer can use the server, and web pages open in your browser cannot (`--cors-origins localhost`); `--host 0.0.0.0` opens it to your network, then also add `-- --api-key SECRET`. |
| `dofit run MODEL --helper SMALL` | Adds a small model of the same family and version that guesses the next words; the big one checks them. Measured: 6x faster on code and 2.4x on prose for a model streaming from disk, about 2x and 1.2x for a 32B model partly on the GPU, about 4x and 1.3x for one fully on it; for a mixture-of-experts model 1.6x on code, but prose about 18% slower. Example: `dofit run hf:bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M --helper hf:bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q8_0`. |
| `dofit code "TASK"` | The AI writes code in **Python, JavaScript, C or C++** (the language the task names, or `--lang`; JavaScript needs Node.js, C/C++ need gcc/g++) and its tests, Dofit runs the tests and sends the failures back, up to 3 tries, then prints the code with PASSED or NOT PASSED. The AI first writes 3 answers that check each other's code, which on hard contest problems cut wrong PASSED results from 7 to 2 at about twice the time, and on 35 everyday tasks got all 35 right against 32 ([results](results/test-and-fix-ideas-2026-12-21.md)); `--answers 1` (or untick **3 answers** in the window) is faster. Uses the model `dofit run` started (or `--server` for another OpenAI-compatible server: LM Studio, Ollama, or an online service that speaks the OpenAI API, with `--key`; for Claude or Gemini use the window, which talks to them directly); `--tests my_tests.py` uses your own tests instead of the AI's. Also the **Test & fix** button in the window. On Linux with bubblewrap (`bwrap`) the code runs in a closed sandbox (no network, no access to your files, 30 s, 2 GB); elsewhere there is no sandbox, so Dofit asks before every run. Why: in a coding contest on an 8 GB laptop the best local model still got 5 of 35 everyday tasks wrong ([results](results/coding-contest-2026-12-20.md)). |
| `dofit agent` | A local assistant for your mail, the web, your files and knowledge packs, on this computer and your phone; sending and writing wait for your approval (see [agent](#a-local-assistant-for-mail-the-web-and-files-agent)). |
| `dofit kb add PACK SOURCE` | Builds a knowledge pack from websites, folders or files, then `dofit kb ask`, `serve`, `search`, `export` and `import` use it (see [knowledge packs](#answer-from-your-own-documents-knowledge-packs)). |
| `dofit plan MODEL` | Prints the plan (memory, speed, maximum context) and the llama-server command. MODEL can be a GGUF file, an Ollama name, or a Hugging Face model as `hf:<repo>:<quant>` (e.g. `hf:Qwen/Qwen3-4B-GGUF:Q4_K_M`): only its header is read, nothing is downloaded. |
| `dofit ollama [MODEL]` | Plans each installed Ollama model. `dofit ollama --apply MODEL` gives Ollama a tuned copy (`MODEL-dofit`, sharing the same file, no extra disk space): a larger context (Ollama's default 4096 tokens refuses a few-page document) and bigger prompt batches for MoE models that do not fit on the GPU. Measured with Qwen3.6-35B-A3B on an 8 GB GPU: long prompts read 2.3x faster, context 32k instead of 4k. `--undo MODEL` deletes the copy. |
| `dofit probe` | Measures this machine's real speeds once (~70 s, needs a small local model; with two different small ones it also measures the cost of each layer run on the CPU, which differs 2x between laptops) and saves them; estimates for this machine then use your numbers instead of defaults. Run it plugged in and in the normal or performance power mode: results from battery, a power-saving mode or that vary between repeats are not saved (`--save-anyway` keeps them). Without llama-server it measures only the disk. |
| `dofit hw` | Shows the detected RAM, GPU and CPU (on a phone: the chip, its big and small cores, and the memory a model can use). |
| `dofit setup` | **The easy way.** Finds Jan, Ollama and LM Studio on this computer, shows what it would change for each of their models (the same plans as the three commands below), and applies everything after one "yes". Backups are kept; `dofit setup --undo` puts everything back. Ollama is included when it is running. |
| `dofit jan [--apply MODEL \| --all] [--add FILE.gguf] [--undo MODEL]` | Uses dofit's plan in the [Jan](https://jan.ai) chat app. Jan's defaults put every layer on the GPU, so a model bigger than the GPU fails to load; this writes GPU layers, MoE experts in RAM, batch size, KV type, MTP and the largest context that keeps 90% of the speed (up to 32k; `--ctx` for another size) into Jan's per-model settings (a backup is kept). `--add` gives Jan a GGUF already on disk without copying it. Restart Jan afterwards, and run it again if you change a model's context size in Jan. Measured: Qwen3.6-35B-A3B on an 8 GB GPU, Jan's defaults fail, with this it answers at ~25-32 tok/s. |
| `dofit lmstudio [--apply MODEL \| --all] [--undo MODEL]` | Uses dofit's plan in [LM Studio](https://lmstudio.ai). LM Studio lets llama.cpp place a big model itself, with 4 parallel slots, 512-token prompt batches and flash attention off; this writes GPU layers, MoE experts in RAM, batch size, KV type, MTP and the largest context that keeps 90% of the speed (up to 32k; `--ctx` for another size) into LM Studio's per-model load settings (a backup is kept), used by the app's Load button and by `lms load`. Eject and load the model again afterwards. Measured: Qwen3.6-35B-A3B on an 8 GB GPU, 16-22 → 30-32 tok/s, long prompts read 2.7x faster. |
| `dofit bench MODEL` | Runs a plan for real and compares predicted with measured memory and speed; `dofit plan` and `dofit run` then show that measured speed beside the estimate. |
| `dofit share` | Shows this machine's measured speeds (`dofit probe`, `dofit bench`) and, on a yes, opens the filled-in results form on GitHub for you to post: estimates for machines like yours improve. Nothing is sent by Dofit itself. |

**Planning for someone else's computer:** `plan` and `recommend` accept
`--ram GB --vram GB`. For example, `dofit recommend --ram 8` answers "what can
an 8 GB laptop without a GPU run?", and `dofit recommend --ram 8 --phone` the same for an
Android phone.

## Translating PDFs

PDF translation that keeps the layout moved to its own project,
[pdftranslate](https://github.com/revolte/pdftranslate). It uses the server that
`dofit run` starts: `pdftranslate FILE.pdf --to French`.

## How it works

1. **Read the header.** A GGUF file starts with its metadata and a table of
   every tensor. Dofit reads only that part, from disk or with HTTP range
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
| Speed, model fully on the GPU (with `dofit probe`) | within ±6% |
| Speed, mixture-of-experts with experts in RAM | -14% to +7% at the start of a chat; up to 28% optimistic about 2,000 tokens in |
| Speed, model split between GPU and CPU | -12% to +19% at the start of a chat; -9% to +27% about 2,000 tokens in |

A + means the estimate was faster than the measurement. The "likely" range printed with each
plan is as wide as these errors, so every measured speed falls inside it (the tests check this).

**Known limits:**
- Speeds have been measured on **two laptops so far**, both with NVIDIA cards. The memory model doesn't
  depend on the hardware, but speed does: run `dofit probe` on yours.
  Measurements from other machines are the most useful contribution right now
  (see below).
- Estimates for CPU-heavy plans are optimistic, partly because this laptop's
  CPU speed varies by about ±20% from run to run.
- Speed for newer hybrid architectures (recurrent and attention layers mixed)
  is estimated, not yet measured.
- Very small models (under 1B) run faster than predicted.
- NVIDIA GPUs are detected automatically (through `nvidia-smi`), and so are AMD
  graphics cards on Linux (from the amdgpu driver; use llama.cpp's Vulkan or ROCm build
  with them). AMD speeds are not measured yet: run `dofit probe`. For other GPUs, and AMD
  on Windows, pass `--vram` to `plan` and `recommend`.

## Contributing measurements

The best way to make dofit accurate for everyone is to measure more machines:

```bash
dofit bench hf:Qwen/Qwen3-0.6B-GGUF:Q8_0 hf:Qwen/Qwen3-4B-GGUF:Q4_K_M --out my-machine.jsonl
dofit probe                     # saves your machine's speeds
dofit bench hf:Qwen/Qwen3-0.6B-GGUF:Q8_0 hf:Qwen/Qwen3-4B-GGUF:Q4_K_M --out my-machine.jsonl
```

The first line downloads two small models (about 3 GB) and shows how good dofit's default
numbers are on your machine; the last one, how good they are after `dofit probe`. `bench` runs
the model with dofit's plan, prints predicted vs measured memory and speed, and adds a record to
the file: the processor, graphics card, RAM size, system, dofit version, speeds and settings.
Your home folder is written as `~`, so your user name is not in it; look through the file
before you share it. Share it with the [My machine's results](https://github.com/revolte/dofit/issues/new?template=results.yml) form.

Or, after `dofit probe`, simply run:

```bash
dofit share
```

It prints everything it would share: the processor, graphics card, RAM size, system, dofit and
llama.cpp versions, `dofit probe`'s speeds and this machine's `dofit bench` results (model names,
no folder, computer or user names). Nothing is sent: on a yes, your browser opens that form filled
in, and you post it yourself. `dofit share --print` only prints it.

## Feedback

Every report helps, even a short one:

- **Something went wrong:** [report a problem](https://github.com/revolte/dofit/issues/new?template=bug.yml).
- **An idea or a wish:** [suggest it](https://github.com/revolte/dofit/issues/new?template=idea.yml).
- **A question, or how Dofit works on your computer:** [Discussions](https://github.com/revolte/dofit/discussions).

In the window, the **Feedback** button opens these pages; for a problem it fills in your Dofit
version, system, RAM, graphics card and processor (no names, paths or files). Nothing is sent
until you press Submit on GitHub, and Dofit collects no usage data.

## Development

```bash
python3 -m unittest discover -s tests -t .     # 280+ tests, about 30 seconds, no network or GPU needed
```

GitHub runs them on Linux, macOS and Windows, with Python 3.9 to 3.13, on every push
(`.github/workflows/tests.yml`).

The tests replay the real measurements (`tests/data/measured.json`) through the
planner using stored model profiles, so they run anywhere without model files.
`tests/make_fixtures.py` regenerates that data from `results/*.jsonl` and local
models.

## License

MIT
