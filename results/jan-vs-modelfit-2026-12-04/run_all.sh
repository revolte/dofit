#!/bin/bash
# Jan vs modelfit, back to back on mains power. Each server runs in its own process group.
S=/tmp/claude-1000/s/418368280257/scratchpad
BIN=$HOME/llm-tools/jan/squashfs-root/usr/lib/Jan/resources/bin
MODEL=$HOME/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf
JAN_ID=Qwen3.6-35B-A3B-MTP-UD-IQ4_NL
: > $S/cmp_results.jsonl

wait_url() { for i in $(seq 1 150); do curl -s -m2 "$1" | grep -q "$2" && return 0; sleep 2; done; return 1; }
stop() { kill -- -"$1" 2>/dev/null; sleep 5; }

jan() {   # $1 preset, $2 label
  setsid bash -c "cd $BIN && sleep infinity | LD_LIBRARY_PATH=$BIN ./jan-llama-worker --preset $S/$1 --port 8091 --models-max 1 --slot-cache-mib 8192" > $S/$2.log 2>&1 &
  local g=$!
  wait_url http://127.0.0.1:8091/v1/models $JAN_ID
  python3 -I $S/cmp_bench.py http://127.0.0.1:8091 $JAN_ID "$2" jan-llama-worker > $S/$2.json 2>&1
  stop $g
}
mf() {    # $2.. extra run args, $1 label
  local label=$1; shift
  setsid bash -c "cd '$HOME/AI Modules' && python3 -m modelfit run $MODEL $*" > $S/$label.log 2>&1 &
  local g=$!
  wait_url http://127.0.0.1:8080/health ok
  python3 -I $S/cmp_bench.py http://127.0.0.1:8080 qwen "$label" llama-server > $S/$label.json 2>&1
  stop $g
}

echo "power: $(cat /sys/class/power_supply/AC/online)"
jan jan-default.ini jan-default
jan jan-fit.ini jan-fit-on
mf modelfit-mtp
mf modelfit-nomtp --mtp off
jan jan-fit.ini jan-fit-on-again
echo "power: $(cat /sys/class/power_supply/AC/online)"
echo done
