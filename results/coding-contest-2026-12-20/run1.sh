# run1.sh LABEL MODEL [think]: start the model with dofit run (16k context), run the exam, stop it
C=/tmp/claude-1000/s/092746709750/scratchpad/contest; cd "/home/revolte/AI Modules"; export PYTHONPATH="$PWD"
python3 -u -m dofit run "$2" --ctx 16384 --port 8395 > $C/run-$1.log 2>&1 & p=$!
for i in $(seq 300); do grep -q "Ready in" $C/run-$1.log && break; kill -0 $p 2>/dev/null || break; sleep 1; done
grep -E "plan  |engine|Ready in" $C/run-$1.log | cut -c1-160 || tail -20 $C/run-$1.log
python3 -I $C/exam2.py $1 8395 $C/res.jsonl $3
kill $p; wait $p 2>/dev/null; sleep 3
