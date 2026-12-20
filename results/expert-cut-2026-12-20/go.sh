S=/tmp/claude-1000/s/092746709750/scratchpad; C=$S/cut; cd "/home/revolte/AI Modules"; export PYTHONPATH="$PWD"
one(){ python3 -u -m dofit run "$2" --ctx 8192 --port 8396 > $C/run-$1.log 2>&1 & p=$!
 for i in $(seq 240); do grep -q "Ready in" $C/run-$1.log && break; kill -0 $p 2>/dev/null || break; sleep 1; done
 grep -E "plan  |memory |Ready in" $C/run-$1.log; nvidia-smi --query-gpu=memory.used --format=csv,noheader; cat /sys/class/power_supply/A*/online
 (cd $C; $S/dol/tools/bin/python exam.py $1 8396 $C/data $C/res.jsonl); kill $p; wait $p; sleep 4; }
rm -f $C/res.jsonl
one full ~/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf
one cut25 ~/llm-models/cut-tests/q36-192.gguf
one cut50 ~/llm-models/cut-tests/q36-128.gguf
$S/dol/tools/bin/python - $C/res.jsonl <<'PY'
import json,sys,collections as c
d=c.defaultdict(list)
for l in open(sys.argv[1]): r=json.loads(l); d[r["label"],r["kind"]].append(r)
for k,v in d.items(): print(k, f'{sum(x["ok"] for x in v)}/{len(v)} = {100*sum(x["ok"] for x in v)/len(v):.1f}%', f'{sum(x["n"] for x in v)/sum(x["n"]/x["tps"] for x in v if x["tps"]):.0f} tok/s' if k[1]=="humaneval" else "")
PY
