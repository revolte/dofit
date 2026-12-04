"""Same requests as cmp_bench.py, through Ollama's native API (it reports its own timings).
usage: ollama_bench.py MODEL LABEL [NUM_CTX]
"""
import json, os, urllib.error, random, subprocess, sys, time, urllib.request

model, label = sys.argv[1:3]
num_ctx = int(sys.argv[3]) if len(sys.argv) > 3 else None
num_batch = int(sys.argv[4]) if len(sys.argv) > 4 else None
README = open(os.path.expanduser("~/AI Modules/README.md"), encoding="utf-8").read()


def chat(content, n):
    opts = {"num_predict": n, "temperature": 0}
    if num_ctx:
        opts["num_ctx"] = num_ctx
    if num_batch:
        opts["num_batch"] = num_batch
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "stream": False, "think": False, "options": opts}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:160]}"}
    pe, pd = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 1)
    ge, gd = d.get("eval_count", 0), d.get("eval_duration", 1)
    return {"wall_s": round(time.time() - t, 1), "prompt_n": pe,
            "prompt_tok_s": round(pe / (pd / 1e9), 1) if pd else 0,
            "gen_n": ge, "gen_tok_s": round(ge / (gd / 1e9), 1) if gd else 0,
            "load_s": round(d.get("load_duration", 0) / 1e9, 1)}


out = {"label": label, "num_ctx": num_ctx}
t = time.time()
chat("Say OK.", 4)
out["first_request_s"] = round(time.time() - t, 1)
for rep in (1, 2):
    nonce = f"[{random.random()}] "
    out[f"short{rep}"] = chat(nonce + "Explain how a refrigerator works, step by step, in detail.", 300)
    out[f"long{rep}"] = chat(nonce + "Summarise this document:\n\n" + README * 2, 200)
out["vram_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.strip() or 0)
out["ollama_ps"] = subprocess.run([os.path.expanduser("~/llm-tools/ollama/bin/ollama"), "ps"],
                                  capture_output=True, text=True).stdout.strip()
print(json.dumps(out, indent=1))
