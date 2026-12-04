#!/bin/bash
S=/tmp/claude-1000/s/418368280257/scratchpad
BIN=$HOME/llm-tools/llama.cpp/build/bin/llama-server
BASE="-m $HOME/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf -c 8192 -ngl 42 -fa on -np 1 -t 6 --host 127.0.0.1 --port 8080 --fit off"
srv() { local label=$1; shift
  setsid $BIN $BASE "$@" > $S/$label.log 2>&1 & local g=$!
  for i in $(seq 1 150); do curl -sf -m2 http://127.0.0.1:8080/health >/dev/null && break; sleep 2; done
  python3 -I $S/cmp_bench.py http://127.0.0.1:8080 qwen "$label" llama-server > $S/$label.json 2>&1
  kill -- -$g 2>/dev/null; sleep 5; }
echo "power: $(cat /sys/class/power_supply/AC/online)"
srv order-first28-ub2048  --n-cpu-moe 28 -ub 2048 -b 2048
srv order-last28-ub2048   -ot "$(cat $S/ot_last28.txt)" -ub 2048 -b 2048
srv order-first28-ub512   --n-cpu-moe 28
srv order-last28-ub512    -ot "$(cat $S/ot_last28.txt)"
echo "power: $(cat /sys/class/power_supply/AC/online)"; echo done
