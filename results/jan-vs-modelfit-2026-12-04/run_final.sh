#!/bin/bash
# ABBA order, back to back: modelfit placement vs llama.cpp fit, both with -ub 2048.
S=/tmp/claude-1000/s/418368280257/scratchpad
BIN=$HOME/llm-tools/llama.cpp/build/bin/llama-server
BASE="-m $HOME/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf -c 8192 -fa on -np 1 -t 6 --host 127.0.0.1 --port 8080 -ub 2048 -b 2048"
MTP="--spec-type draft-mtp --spec-draft-n-max 3"
srv() { local label=$1; shift
  setsid $BIN $BASE "$@" > $S/$label.log 2>&1 & local g=$!
  for i in $(seq 1 150); do curl -sf -m2 http://127.0.0.1:8080/health >/dev/null && break; sleep 2; done
  python3 -I $S/cmp_bench.py http://127.0.0.1:8080 qwen "$label" llama-server > $S/$label.json 2>&1
  kill -- -$g 2>/dev/null; sleep 5; }
echo "power: $(cat /sys/class/power_supply/AC/online)"
srv fin-mf-1     --fit off -ngl 42 --n-cpu-moe 28
srv fin-fit-1    --fit on
srv fin-fit-2    --fit on
srv fin-mf-2     --fit off -ngl 42 --n-cpu-moe 28
srv fin-mfmtp-1  --fit off -ngl 42 --n-cpu-moe 30 $MTP
srv fin-fitmtp-1 --fit on $MTP
srv fin-fitmtp-2 --fit on $MTP
srv fin-mfmtp-2  --fit off -ngl 42 --n-cpu-moe 30 $MTP
echo "power: $(cat /sys/class/power_supply/AC/online)"; echo done
