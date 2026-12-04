"""Same requests as cmp_bench.py, through LM Studio's /api/v0 (it reports its own stats).
usage: lms_bench.py MODEL_IDENTIFIER LABEL"""
import json, os, random, subprocess, sys, time, urllib.error, urllib.request
model, label = sys.argv[1:3]
README = open(os.path.expanduser("~/AI Modules/README.md"), encoding="utf-8").read()

def chat(content, n):
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": n, "temperature": 0, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:1234/api/v0/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:160]}"}
    st, u = d.get("stats", {}), d.get("usage", {})
    ttft = st.get("time_to_first_token") or 0
    return {"wall_s": round(time.time() - t, 1), "prompt_n": u.get("prompt_tokens"),
            "prompt_tok_s": round(u.get("prompt_tokens", 0) / ttft, 1) if ttft else 0,
            "gen_n": u.get("completion_tokens"), "gen_tok_s": round(st.get("tokens_per_second", 0), 1)}

out = {"label": label}
t = time.time(); chat("Say OK.", 4); out["first_request_s"] = round(time.time() - t, 1)
for rep in (1, 2):
    nonce = f"[{random.random()}] "
    out[f"short{rep}"] = chat(nonce + "Explain how a refrigerator works, step by step.", 300)
    out[f"long{rep}"] = chat(nonce + "Summarise this document:\n\n" + README * 2, 200)
out["vram_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.strip() or 0)
print(json.dumps(out))
