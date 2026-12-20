import json, random, sys, collections, sandbox
rows = [json.loads(l) for l in open(sys.argv[1])]
random.seed(20261220); by = collections.defaultdict(list)
for r in rows: by[r["platform"], r["difficulty"]].append(r)
pick = [r for k in sorted(by) for r in random.sample(by[k], 8)]
DEC = r'''
import json, sys, base64, zlib, pickle
out = []
for s in json.load(open("in.json")):
    try: t = json.loads(s)
    except Exception: t = json.loads(pickle.loads(zlib.decompress(base64.b64decode(s.encode()))))
    out.append(t)
json.dump(out, open("/tmp/o.json", "w")); print(open("/tmp/o.json").read())
'''
ok, outp, err = sandbox.run({"in.json": json.dumps([r["private_test_cases"] for r in pick]), "dec.py": DEC}, "dec.py", timeout=120, mem=6_000_000_000)
assert ok, err
priv = json.loads(outp)
probs = []
for r, p in zip(pick, priv):
    tests = json.loads(r["public_test_cases"]) + p
    probs.append(dict(id=r["question_id"], title=r["question_title"], platform=r["platform"], difficulty=r["difficulty"],
                      content=r["question_content"], starter=r["starter_code"], meta=r["metadata"], tests=tests))
json.dump(probs, open("lcb48.json", "w"))
print(len(probs), "problems,", sum(len(p["tests"]) for p in probs), "tests,", collections.Counter(t["testtype"] for p in probs for t in p["tests"]))
