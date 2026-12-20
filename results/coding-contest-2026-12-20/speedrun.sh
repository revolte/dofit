C=/tmp/claude-1000/s/092746709750/scratchpad/contest; M=~/.cache/dofit/models/unsloth; cd "/home/revolte/AI Modules"; export PYTHONPATH="$PWD"
declare -A F=([qwen36]=~/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf [coder]=$M/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf [glm]=$M/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-Q4_K_M.gguf)
for m in qwen36 coder glm glm coder qwen36; do
  python3 -u -m dofit run "${F[$m]}" --ctx 16384 --port 8395 > $C/sp.log 2>&1 & p=$!
  for i in $(seq 300); do grep -q "Ready in" $C/sp.log && break; kill -0 $p 2>/dev/null || break; sleep 1; done
  echo "$(cat /sys/class/power_supply/A*/online) $(python3 -I $C/speed.py $m)"; kill $p; wait $p 2>/dev/null; sleep 3
done
