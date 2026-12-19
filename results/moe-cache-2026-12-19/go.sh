S=/tmp/claude-1000/s/092746709750/scratchpad/moe
cd "/home/revolte/AI Modules"
for i in $(seq 1 720); do [ "$(cat /sys/class/power_supply/A*/online | head -1)" = 1 ] && break; sleep 10; done
[ "$(cat /sys/class/power_supply/A*/online | head -1)" = 1 ] || { echo "never plugged in"; exit 1; }
sleep 60; echo "start $(date +%T) branch $(git branch --show-current)"
one(){ case $2 in A) x=();; B) x=(--moe-cache);; C) x=(--moe-cache "--extra=--moe-cache-cpu-share 0.5");; D) x=(--moe-cache "--extra=--moe-cache-cpu-share 0.95");; esac
 echo "## $3 $2 $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) ac $(cat /sys/class/power_supply/A*/online | head -1) $(cat /sys/firmware/acpi/platform_profile)"
 python3 -m dofit bench "$1" "${x[@]}" --out $S/$3-$2.jsonl 2>&1 | grep -E "speed:|long prompt|per request|ERROR|no expert|rror:|moe_cache|nvidia-smi"; }
for o in A B C D D C B A; do one hf:unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M $o qwen30; done
for o in A B C D D C B A; do one hf:unsloth/gpt-oss-20b-GGUF:Q4_K_M $o gptoss; done
for o in A B C D D C B A; do one ~/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf $o qwen36; done
