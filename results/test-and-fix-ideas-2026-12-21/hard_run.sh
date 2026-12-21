C=/tmp/claude-1000/s/092746709750/scratchpad/contest; cd "$(dirname "$0")/../.."; export PYTHONPATH="$PWD"
python3 -u -m dofit run ~/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf --ctx 16384 --port 8396 > $C/hard-run.log 2>&1 & p=$!
for i in $(seq 300); do grep -q "Ready in" $C/hard-run.log && break; sleep 1; done
python3 $C/hard_eval.py $C/hard.jsonl
kill $p; wait $p 2>/dev/null
