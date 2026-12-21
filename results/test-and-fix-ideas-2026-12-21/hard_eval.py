"""Test & fix on the 48 LiveCodeBench problems: normal, A (tests first), B (3 answers). Checked by the hidden tests."""
import os, sys, json, time, urllib.request as u
C = "/tmp/claude-1000/s/092746709750/scratchpad/contest"
sys.path.insert(0, C); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sandbox, lcb_check
from dofit import codecheck as cc
def chat(m, temperature=0):
    b = {"messages": m, "temperature": temperature, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False}}
    return json.load(u.urlopen(u.Request("http://127.0.0.1:8396/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))["choices"][0]["message"]["content"] or ""
def task(p):
    if p["starter"]:
        return p["content"] + "\n\nComplete this starter code (keep the class and method names):\n```python\n" + p["starter"] + "\n```"
    return p["content"] + "\n\nThis is a whole program: it reads from standard input and writes to standard output."
V = {"normal": {}, "A": {"tests_first": True}, "B": {"candidates": 3}}
out = sys.argv[1]
done = set()
try: done = {(json.loads(l)["id"], json.loads(l)["v"]) for l in open(out)}
except FileNotFoundError: pass
o = open(out, "a")
for i, p in enumerate(json.load(open(C + "/lcb48.json"))):
    names = list(V)[i % 3:] + list(V)[:i % 3]           # rotate the order
    for v in names:
        if (p["id"], v) in done: continue
        t0 = time.time()
        try:
            rep = cc.solve(task(p), chat, tries=3, ask=lambda: False, log=lambda m: None, **V[v])
        except Exception as e:
            rep = {"ok": False, "tries": 0, "solution": None, "tests": None, "note": f"error: {e}"[:200]}
        hidden = lcb_check.check(sandbox, p, rep["solution"])[0] if rep["solution"] else False
        o.write(json.dumps({"id": p["id"], "diff": p["difficulty"], "v": v, "loop_ok": rep["ok"], "hidden_ok": hidden,
                            "tries": rep["tries"], "n_tests": cc.count_tests(rep["tests"]), "note": rep["note"],
                            "secs": round(time.time() - t0)}) + "\n"); o.flush()
