#!/usr/bin/env bash
# Analysis of the seventh round for the report (xfit_runs.txt), after its queue has finished.
# Usage (on the server, from the project root; CPU only):
#     nohup bash code_v18/run_xfit_analysis.sh > runs/diagnostics/xfit/analysis.log 2>&1 &
# Writes runs/diagnostics/xfit/crossfit.{md,json} (crossfit_tests.py: the primary test, the secondary
# family with Holm's correction, the estimate over all eight folds, the scores per fold).
# Stops if a listed run is not finished, unless PARTIAL=1 (the deadline rule of the round: only models
# and seeds that are complete on all six confirmatory folds are then used; crossfit_tests.py does that
# by itself). The last line of the log is "XFIT ROUND ANALYSED: <n> of 77 runs finished".
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v18
D=runs/diagnostics/xfit
mkdir -p $D

total=0; done_=0
while IFS='|' read -r out _ _; do
    total=$((total + 1))
    if tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$'; then done_=$((done_ + 1)); else echo "not finished: $out"; fi
done < <(grep -v -e '^#' -e '^$' $C/xfit_runs.txt)
if [ $done_ -ne $total ] && [ "${PARTIAL:-0}" != 1 ]; then echo "STOP: $((total - done_)) of $total runs not finished"; exit 1; fi

$PY -I $C/crossfit_tests.py runs $D/crossfit > $D/crossfit.log 2>&1 || echo "FAILED: crossfit_tests.py"
echo "$(date '+%m-%d %H:%M:%S') XFIT ROUND ANALYSED: $done_ of $total runs finished"
