# Holding part of a dense model in RAM while the rest streams from disk (2026-12-18)

ThinkPad P16v, llama.cpp CPU only (-ngl 0, 6 threads), qwen2.5-coder-3b f16 (6.2 GB), inside a
systemd scope with MemoryMax=5G, no swap. 24 tokens, 2 runs each, file dropped from the cache first.

| setting | tok/s | total read from SSD |
|---|---|---|
| no limit (12 tokens) | 6.07 | 6.3 GB |
| 5 GB limit, plain | 0.64, 0.64 | 67-68 GB (~2.9 GB/token) |
| + tools/keepram.py touching 2 / 3 / 3.8 GB | 0.60 / 0.58 / 0.51-0.52 | 68-74 GB + 2-12 GB by the keeper |
| split in files, all on SSD | 0.56, 0.56 | 83 GB |
| split, first 2.5 GB on a RAM disk | 0.74, 0.67 | 64-70 GB |
| split, first 3.5 GB on a RAM disk | 0.83, 0.82 | 56-57 GB |

- Touching pages (no admin rights needed) does not help: slower in every run.
- A real hold of 3.5 GB: +28% over the plain file, still 7x slower than fitting in memory.
- Plain Linux (MGLRU) already reads ~2.9 of 6.2 GB per token, not all of it, so there is little to win.
- mlock itself not tested: the user limit is 8 MB (needs admin rights). Expected to match the RAM disk.
- Careful: /tmp is a RAM disk on this PC; test files there never touch the SSD.
