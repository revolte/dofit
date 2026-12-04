"""Same requests to an OpenAI-compatible llama-server; prints llama.cpp's own timings.
usage: cmp_bench.py URL MODEL LABEL PID_PATTERN
"""
import json, os, random, subprocess, sys, time, urllib.request

url, model, label, pidpat = sys.argv[1:5]
README = open(os.path.expanduser("~/AI Modules/README.md"), encoding="utf-8").read()


def chat(content, n):
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": n, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    tm = d.get("timings", {})
    return {"wall_s": round(time.time() - t, 1), "prompt_n": tm.get("prompt_n"),
            "prompt_tok_s": round(tm.get("prompt_per_second", 0), 1),
            "gen_n": tm.get("predicted_n"), "gen_tok_s": round(tm.get("predicted_per_second", 0), 1),
            "draft_acc": tm.get("draft_n_accepted"), "draft_n": tm.get("draft_n")}


def mem():
    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()
    rss = 0
    for pid in subprocess.run(["pgrep", "-f", pidpat], capture_output=True, text=True).stdout.split():
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS"):
                    rss += int(line.split()[1])
        except OSError:
            pass
    return {"vram_mib": int(vram or 0), "server_rss_gib": round(rss / 2**20, 1)}


out = {"label": label}
t = time.time()
chat("Say OK.", 4)                                    # load (router) + warm-up
out["first_request_s"] = round(time.time() - t, 1)
for rep in (1, 2):
    nonce = f"[{random.random()}] "                    # no prompt-cache reuse between runs
    out[f"short{rep}"] = chat(nonce + "Explain how a refrigerator works, step by step.", 300)
    out[f"long{rep}"] = chat(nonce + "Summarise this document:\n\n" + README * 2, 200)
out.update(mem())
print(json.dumps(out, indent=1))
with open(os.path.join(os.path.dirname(__file__), "cmp_results.jsonl"), "a") as f:
    f.write(json.dumps(out) + "\n")
