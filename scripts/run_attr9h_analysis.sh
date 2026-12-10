#!/usr/bin/env bash
# Analysis of 9h (attr9h_runs.txt). Usage (on the server, from the project root; CPU only):
#     bash code_v25/run_attr9h_analysis.sh > runs/diagnostics/attr9/analysis9h.log 2>&1
# The runs are read only if all 36 passed: last line DONE, 20 epoch lines, a metrics.json, no Traceback
# or out-of-memory line. Writes runs/diagnostics/attr9/crossfit_attr9h.{md,json,log}.
# The last line of the log is "ATTR9H ANALYSED" or starts with "STOP".
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v25
D=runs/diagnostics/attr9
passed() {
    tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$' || return 1
    grep -q -i -e Traceback -e "out of memory" "$1/train.log" && return 1
    [ -s "$1/metrics.json" ] && [ "$(grep -c '^epoch ' "$1/train.log")" = 20 ]
}
n=0; bad=0
while IFS='|' read -r out _ _; do
    n=$((n + 1)); passed "$out" || { bad=$((bad + 1)); echo "not passed: $out"; }
done < <(grep -v -e '^#' -e '^$' $C/attr9h_runs.txt)
echo "9h: $((n - bad)) of $n runs passed"
for r in 2 3 4 5 6 7; do for m in b1_inst b3; do for s in 0 1; do
    passed "runs/v12_xfit/f$r/${m}_s$s" || { echo "STOP: earlier run not finished: runs/v12_xfit/f$r/${m}_s$s"; exit 1; }
done; done; done
if [ $n -ne 36 ] || [ $bad -ne 0 ]; then echo "STOP: 9h is not complete"; exit 1; fi
$PY -I $C/crossfit_attr9h_tests.py runs $D/crossfit_attr9h > $D/crossfit_attr9h.log 2>&1 || { echo "STOP: crossfit_attr9h_tests.py failed"; exit 1; }
echo "$(date '+%m-%d %H:%M:%S') ATTR9H ANALYSED"
