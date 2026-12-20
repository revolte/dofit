import sys, json, re, time
sys.path.insert(0, "/tmp/claude-1000/s/092746709750/scratchpad/contest"); sys.path.insert(0, "/home/revolte/AI Modules")
import sandbox, tasks_a
from dofit import codecheck as cc
chat0 = cc.chat_function("openai", "http://127.0.0.1:8396/v1", "", "local")
def chat(m):   # same settings as the contest: temperature 0, no thinking
    import json, urllib.request as u
    b = {"messages": m, "temperature": 0, "max_tokens": 3000, "chat_template_kwargs": {"enable_thinking": False}}
    d = json.load(u.urlopen(u.Request("http://127.0.0.1:8396/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    return d["choices"][0]["message"]["content"] or ""
out = open(sys.argv[1], "a")
for t in tasks_a.T:
    t0 = time.time()
    task = "Implement this (keep the exact name and signature):\n```python\n" + t["prompt"] + "\n```"
    rep = cc.solve(task, chat, tries=3, ask=lambda: False, log=lambda m: None)
    hidden = sandbox.check_a(t, rep["solution"] or "")[0]
    out.write(json.dumps({"id": t["name"], "loop_ok": rep["ok"], "tries": rep["tries"], "hidden_ok": hidden, "n_tests": cc.count_tests(rep["tests"]),
                          "note": rep["note"], "secs": round(time.time() - t0)}) + "\n"); out.flush()
