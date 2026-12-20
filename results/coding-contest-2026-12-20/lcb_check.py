import json
HARNESS = r'''
import json, subprocess, sys
P = json.load(open("p.json")); kind = P["tests"][0]["testtype"]
def same(a, b):
    ta, tb = a.split(), b.split()
    if ta == tb: return True
    if len(ta) != len(tb): return False
    for x, y in zip(ta, tb):
        if x == y: continue
        try:
            fx, fy = float(x), float(y)
            if abs(fx - fy) > 1e-6 * max(1, abs(fy)): return False
        except ValueError: return False
    return True
def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try: return abs(a - b) <= 1e-6 * max(1, abs(b))
        except TypeError: return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b
if kind == "functional":
    import answer, re
    S = answer.Solution(); name = re.search(r"def (\w+)\(self", P["starter"]).group(1); f = getattr(S, name)
for t in P["tests"]:
    if kind == "stdin":
        try: r = subprocess.run([sys.executable, "-S", "answer.py"], input=t["input"], capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired: sys.exit("timeout")
        if r.returncode or not same(r.stdout, t["output"]): sys.exit("wrong: " + r.stderr[-200:])
    else:
        args = [json.loads(x) for x in t["input"].split("\n") if x.strip()]
        if not close(f(*args), json.loads(t["output"])): sys.exit("wrong")
'''
PRE = "from typing import *\nimport math, collections, heapq, itertools, bisect, functools, sys, re, string\nfrom collections import *\nfrom functools import *\nfrom itertools import *\nfrom heapq import *\nfrom bisect import *\n"
def check(sandbox, prob, code):
    code = PRE + code
    return sandbox.run({"answer.py": code, "p.json": json.dumps(prob), "h.py": HARNESS}, "h.py", timeout=240, mem=3_000_000_000)
def prompt(prob):
    if prob["starter"]:
        return ("Solve this problem in Python 3. Complete the starter code and reply with one code block.\n\n" + prob["content"] + "\n\nStarter code:\n```python\n" + prob["starter"] + "\n```")
    return ("Solve this problem in Python 3. The program reads from standard input and writes to standard output. Reply with one code block.\n\n" + prob["content"])
