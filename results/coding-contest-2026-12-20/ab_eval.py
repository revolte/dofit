import sys, json, time, importlib.util, urllib.request as u
C = "/tmp/claude-1000/s/092746709750/scratchpad/contest"
sys.path.insert(0, C); sys.path.insert(0, "/home/revolte/AI Modules")
import sandbox, tasks_a
from dofit import codecheck as new
spec = importlib.util.spec_from_file_location("codecheck_old", C + "/codecheck_old.py"); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
def chat(m):   # identical for both: temperature 0, thinking off
    b = {"messages": m, "temperature": 0, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False}}
    return json.load(u.urlopen(u.Request("http://127.0.0.1:8396/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))["choices"][0]["message"]["content"] or ""
out = open(sys.argv[1], "a")
for i, t in enumerate(tasks_a.T):
    task = "Implement this (keep the exact name and signature):\n```python\n" + t["prompt"] + "\n```"
    for name, mod in ((("old", old), ("new", new)) if i % 2 == 0 else (("new", new), ("old", old))):
        t0 = time.time(); rep = mod.solve(task, chat, tries=3, ask=lambda: False, log=lambda m: None)
        out.write(json.dumps({"id": t["name"], "v": name, "loop_ok": rep["ok"], "tries": rep["tries"], "hidden_ok": sandbox.check_a(t, rep["solution"] or "")[0],
                              "n_tests": mod.count_tests(rep["tests"]), "secs": round(time.time() - t0)}) + "\n"); out.flush()
