#!/usr/bin/env bash
# Waits for the queue of the eighth round (pid given), then checks the gate (58 runs: last line DONE,
# no error line, 20 epoch lines) and, only if it passes, runs code_v23/run_attr8_analysis.sh. CPU only.
cd /path/to/project
while kill -0 "$1" 2>/dev/null; do sleep 120; done
n=0; bad=0
while IFS='|' read -r out _ _; do
  n=$((n+1)); ok=1
  tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$' || ok=0
  grep -q -i -e Traceback -e "out of memory" "$out/train.log" 2>/dev/null && ok=0
  [ -s "$out/metrics.json" ] || ok=0
  [ "$(grep -c '^epoch ' "$out/train.log" 2>/dev/null)" = 20 ] || ok=0
  [ $ok = 1 ] || { bad=$((bad+1)); echo "gate failed: $out"; }
done < <(grep -v -e '^#' -e '^$' code_v23/attr8_runs.txt)
echo "$(date '+%m-%d %H:%M:%S') queue ended: $((n-bad)) of $n runs pass the gate"
if [ $bad -eq 0 ]; then bash code_v23/run_attr8_analysis.sh > runs/diagnostics/attr8/analysis.log 2>&1; echo "$(date '+%m-%d %H:%M:%S') analysis: $(tail -1 runs/diagnostics/attr8/analysis.log)"; else echo "analysis not run"; fi
echo WAITER FINISHED
