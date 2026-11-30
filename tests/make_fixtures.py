"""Regenerate tests/data from local models + results/*.jsonl (maintainers only).

Profiles are stored as JSON so the tests run anywhere, without the model files.
"""
import dataclasses
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from modelfit import cli, planner  # noqa: E402
from modelfit.gguf_reader import read_gguf  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
NAMES = {"qwen3:4b": "qwen3-4b", "qwen3:8b": "qwen3-8b", "gemma3:4b": "gemma3-4b",
         "qwen3:30b-a3b": "qwen3-30b-a3b"}


def key(model):
    if "30B-A3B" in model:
        return "qwen3-30b-a3b"
    return NAMES[model]


def flag(cmd, name, default=None):
    m = re.search(rf"(?:^| ){re.escape(name)} (\S+)", cmd)
    return m.group(1) if m else default


def main():
    profiles, mem, speed = {}, {}, []
    for fn in ("bench-session1.jsonl", "bench.jsonl"):
        for line in open(os.path.join(ROOT, "results", fn)):
            d = json.loads(line)
            m = d["measured"]
            if not m.get("buffers") or "--moe-cache" in m["cmd"]:
                continue
            k = key(d["model"])
            if k not in profiles:
                path = d["model"] if d["model"].startswith("/") else cli.resolve(d["model"])
                profiles[k] = planner.profile(read_gguf(path))
            cmd = m["cmd"]
            case = {"model": k, "n_ctx": int(flag(cmd, "-c")), "ngl": int(flag(cmd, "-ngl")),
                    "n_cpu_moe": int(flag(cmd, "--n-cpu-moe", 0)),
                    "kv_type": flag(cmd, "-ctk", "f16")}
            mem[json.dumps(case, sort_keys=True)] = {**case, "buffers": m["buffers"]}
            if d.get("calibration") and " -lv " not in cmd:
                speed.append({**case, "calibration": d["calibration"],
                              "gen_tok_s": m["gen_tok_s"], "gen_depth": m["gen_depth"],
                              "long_gen_tok_s": m["long_gen_tok_s"],
                              "long_depth": m["long_depth"],
                              "ram_available": d["state"]["ram_available"],
                              "vram_free": d["state"]["vram_free"]})
    os.makedirs(DATA, exist_ok=True)
    for k, p in profiles.items():
        with open(os.path.join(DATA, f"profile-{k}.json"), "w") as f:
            json.dump(dataclasses.asdict(p), f)
    with open(os.path.join(DATA, "measured.json"), "w") as f:
        json.dump({"source": "RTX 4050 Laptop 6 GB, 14 GB RAM, llama.cpp f6621d0, 2026-11-30",
                   "memory": list(mem.values()), "speed": speed}, f, indent=1)
    print(f"{len(profiles)} profiles, {len(mem)} memory cases, {len(speed)} speed cases")


if __name__ == "__main__":
    main()
