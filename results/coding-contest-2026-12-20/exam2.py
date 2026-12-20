"""exam2.py LABEL PORT OUT [think] : Part A (new tasks), B (tool facts + what prints), C (LiveCodeBench 48)."""
import sys, json, re, time, urllib.request as u
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
import sandbox, tasks_a, tasks_b, lcb_check
label, port, out = sys.argv[1:4]; think = len(sys.argv) > 4 and sys.argv[4] == "think"
done = set()
try: done = {(json.loads(l)["part"], str(json.loads(l)["id"])) for l in open(out) if json.loads(l)["label"] == label}
except FileNotFoundError: pass
o = open(out, "a")
def ask(q, n):
    b = {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": n + (12000 if think else 0),
         "chat_template_kwargs": {"enable_thinking": think}}
    t0 = time.time()
    d = json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
    m = d["choices"][0]["message"]
    return m.get("content") or "", len(m.get("reasoning_content") or ""), d["timings"], time.time() - t0, d["choices"][0].get("finish_reason")
def code_of(a):
    blocks = re.findall(r"```(?:python|py|Python)?[^\n]*\n(.*?)```", a, re.S)
    return max(blocks, key=len) if blocks else a
def rec(part, i, ok, ans, r, t, w, fin, info=""):
    o.write(json.dumps({"label": label, "part": part, "id": i, "ok": bool(ok), "tok": t["predicted_n"], "tps": t["predicted_per_second"],
                        "secs": round(w, 1), "think_chars": r, "finish": fin, "answer": ans[-4000:], "info": info[-300:]}) + "\n"); o.flush()
for t in tasks_a.T:
    if ("A", t["name"]) in done: continue
    a, r, tm, w, fin = ask("Write this Python function (or class). Reply with the complete code in one code block, including any imports.\n\n```python\n" + t["prompt"] + "\n```", 2000)
    ok, _, err = sandbox.check_a(t, code_of(a)); rec("A", t["name"], ok, a, r, tm, w, fin, err)
for k, (q, pats) in enumerate(tasks_b.Q):
    if ("B", str(k)) in done: continue
    a, r, tm, w, fin = ask(q, 120); rec("B", k, tasks_b.grade_fact(a, pats), a, r, tm, w, fin)
for k, snip in enumerate(tasks_b.P):
    if ("P", str(k)) in done: continue
    truth = sandbox.run({"s.py": snip}, "s.py")[1].strip()
    a, r, tm, w, fin = ask("What exactly does this Python 3 code print? Reply with only the output, nothing else.\n\n```python\n" + snip + "\n```", 120)
    g = a.strip().strip("`").strip()
    g = re.sub(r"^(text|python|output:?)\s*\n?", "", g, flags=re.I).strip().strip("`").strip()
    rec("P", k, g == truth, a, r, tm, w, fin, truth)
for p in json.load(open(sys.argv[0].rsplit("/", 1)[0] + "/lcb48.json")):
    if ("C", p["id"]) in done: continue
    a, r, tm, w, fin = ask(lcb_check.prompt(p), 3000)
    ok, _, err = lcb_check.check(sandbox, p, code_of(a)); rec("C", p["id"], ok, a, r, tm, w, fin, err)
