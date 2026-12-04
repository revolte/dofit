#!/bin/bash
# Our llama.cpp build with --fit on (llama.cpp chooses placement) + modelfit's extras.
S=/tmp/claude-1000/s/418368280257/scratchpad
BIN=$HOME/llm-tools/llama.cpp/build/bin/llama-server
MODEL=$HOME/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf
BASE="-m $MODEL -c 8192 -fa on -np 1 -t 6 --host 127.0.0.1 --port 8080"
MTP="--spec-type draft-mtp --spec-draft-n-max 3"

srv() {   # $1 label, rest: extra args
  local label=$1; shift
  setsid $BIN $BASE "$@" > $S/$label.log 2>&1 &
  local g=$!
  for i in $(seq 1 150); do curl -sf -m2 http://127.0.0.1:8080/health >/dev/null && break; sleep 2; done
  python3 -I $S/cmp_bench.py http://127.0.0.1:8080 qwen "$label" llama-server > $S/$label.json 2>&1
  kill -- -$g 2>/dev/null; sleep 5
}

echo "power: $(cat /sys/class/power_supply/AC/online)"
srv fit-plain        --fit on
srv fit-ub2048       --fit on -ub 2048 -b 2048
srv fit-mtp          --fit on $MTP
srv fit-ub2048-mtp   --fit on -ub 2048 -b 2048 $MTP
echo "power: $(cat /sys/class/power_supply/AC/online)"
echo done
