"""Test & fix on the 35 everyday tasks: 1 answer vs 3 answers, same settings, rotating order. Checked by hidden tests."""
import os, sys, json, time, urllib.request as u
C = "/tmp/claude-1000/s/092746709750/scratchpad/contest"
sys.path.insert(0, C); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sandbox, tasks_a
from dofit import codecheck as cc
def chat(m, temperature=0):
    b = {"messages": m, "temperature": temperature, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False}}
    return json.load(u.urlopen(u.Request("http://127.0.0.1:8396/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))["choices"][0]["message"]["content"] or ""
V = {"one": 1, "three": 3}
out = sys.argv[1]
done = set()
try: done = {(json.loads(l)["id"], json.loads(l)["v"]) for l in open(out)}
except FileNotFoundError: pass
o = open(out, "a")
for i, t in enumerate(tasks_a.T):
    task = "Implement this (keep the exact name and signature):\n```python\n" + t["prompt"] + "\n```"
    for v in (["one", "three"] if i % 2 == 0 else ["three", "one"]):
        if (t["name"], v) in done: continue
        t0 = time.time()
        try:
            rep = cc.solve(task, chat, tries=3, ask=lambda: False, log=lambda m: None, candidates=V[v])
        except Exception as e:
            rep = {"ok": False, "tries": 0, "solution": None, "tests": None, "note": f"error: {e}"[:200]}
        o.write(json.dumps({"id": t["name"], "v": v, "loop_ok": rep["ok"], "tries": rep["tries"],
                            "hidden_ok": sandbox.check_a(t, rep["solution"] or "")[0], "n_tests": cc.count_tests(rep["tests"]),
                            "note": rep.get("note", ""), "secs": round(time.time() - t0)}) + "\n"); o.flush()
