#!/usr/bin/env python3
"""Experiment: hold a fixed part of a GGUF file in RAM while llama.cpp runs it from disk.

    python3 tools/keepram.py MODEL.gguf [--gb N] [--ngl N]      (Ctrl+C lets go)

A normal (dense) model reads all its weights in the same order for every token. When it is
bigger than the free memory, each page can be evicted just before it is needed again, so far
more than the missing part is read from disk. Holding a fixed part leaves only the rest to read.

llama.cpp maps the same file, so it uses the pages held here: nothing is copied. Uses mlock
when the user's limit allows it (`ulimit -l`); otherwise touches every page a few times per
second, which the kernel sees as "in use" (weaker: it can still evict them). Linux only.
"""
import argparse
import ctypes
import mmap
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dofit.gguf_reader import read_gguf, shard_paths  # noqa: E402

PAGE = mmap.PAGESIZE
CHUNK = 64 << 20
RESERVE = 5e9        # left free for llama.cpp's own buffers and the other programs
STOP_BELOW = 1.5e9   # let go when the PC gets this short of memory


def mem_available():
    with open("/proc/meminfo") as f:
        return next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable"))


def choose(path, budget, ngl):
    """Byte ranges [(start, end)] to hold: the layers that stay on the CPU, from the first."""
    m = read_gguf(path)
    start = m.file_size - max(t.offset + t.nbytes for t in m.tensors)
    cpu_layers = max(0, m.get("block_count", 0) + 1 - ngl)
    ranges = []
    for t in sorted(m.tensors, key=lambda t: t.offset):
        b = re.match(r"blk\.(\d+)\.", t.name)
        if not b or int(b.group(1)) >= cpu_layers:
            continue
        if budget < PAGE:
            break
        n = int(min(t.nbytes, budget))
        budget -= n
        a = start + t.offset
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = a + n
        else:
            ranges.append([a, a + n])
    return [(a // PAGE * PAGE, b) for a, b in ranges]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--gb", type=float, help="how much to hold (default: free memory - 5 GB)")
    ap.add_argument("--ngl", type=int, default=0, help="llama.cpp's -ngl: skip layers on the GPU")
    ap.add_argument("--interval", type=float, default=0.3, help="seconds between touches")
    a = ap.parse_args()
    if not sys.platform.startswith("linux"):
        sys.exit("Linux only for now")
    if len(shard_paths(a.model)) > 1:
        sys.exit("split models are not supported yet")
    limit = mem_available() - RESERVE
    budget = min(a.gb * 1e9, limit) if a.gb else limit
    ranges = choose(a.model, budget, a.ngl)
    size = sum(e - s for s, e in ranges)
    if not size:
        sys.exit("nothing to hold (no free memory, or every layer is on the GPU)")

    fd = os.open(a.model, os.O_RDONLY)
    # private mapping: ctypes needs a writable buffer for the address; nothing is ever written
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    t = time.time()
    for s, e in ranges:                      # read it in order, at the disk's full speed
        for o in range(s, e, CHUNK):
            os.posix_fadvise(fd, o, min(CHUNK, e - o), os.POSIX_FADV_WILLNEED)
            mm[o:min(o + CHUNK, e):PAGE]
    locked = all(libc.mlock(base + s, e - s) == 0 for s, e in ranges)
    if not locked:
        for s, e in ranges:
            libc.munlock(ctypes.c_void_p(base + s), ctypes.c_size_t(e - s))
    print(f"holding {size / 1e9:.1f} GB after {time.time() - t:.0f} s "
          f"({'locked' if locked else 'by touching'})", flush=True)
    try:
        while True:
            time.sleep(a.interval)
            if mem_available() < STOP_BELOW:
                print("the PC is short of memory: letting go", flush=True)
                break
            if not locked:
                for s, e in ranges:
                    for o in range(s, e, CHUNK):
                        mm[o:min(o + CHUNK, e):PAGE]
    except KeyboardInterrupt:
        pass
    os._exit(0)                              # unmaps and unlocks everything


if __name__ == "__main__":
    main()
