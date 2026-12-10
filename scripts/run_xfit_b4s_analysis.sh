#!/usr/bin/env bash
# Analysis of the supplement to the seventh round for the report (xfit_b4s_runs.txt), after its queue
# and the runs of the seventh round that it uses have finished.
# Usage (on the server, from the project root; CPU only):
#     mkdir -p runs/diagnostics/xfit_b4s
#     nohup bash code_v19/run_xfit_b4s_analysis.sh > runs/diagnostics/xfit_b4s/analysis.log 2>&1 &
# Writes runs/diagnostics/xfit_b4s/crossfit_b4s.{md,json} (crossfit_b4s_tests.py: the primary test, the
# secondary family with Holm's correction, the scores per fold).
# Stops if one of the 24 listed runs, or one of the 48 runs of the seventh round that the comparisons
# use (b4, b3, b1_inst, b1_genre; rotations 2-7; seeds 0 and 1), is not finished, unless PARTIAL=1 (the
# deadline rule: only models and seeds that are complete on all six folds are then used;
# crossfit_b4s_tests.py does that by itself). The last line of the log is
# "XFIT B4S ANALYSED: <n> of 72 runs finished".
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v19
D=runs/diagnostics/xfit_b4s
mkdir -p $D

total=0; done_=0
check() {
    total=$((total + 1))
    if tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$'; then done_=$((done_ + 1)); else echo "not finished: $1"; fi
}
while IFS='|' read -r out _ _; do check "$out"; done < <(grep -v -e '^#' -e '^$' $C/xfit_b4s_runs.txt)
for r in 2 3 4 5 6 7; do for m in b4 b3 b1_inst b1_genre; do for s in 0 1; do check "runs/v12_xfit/f$r/${m}_s$s"; done; done; done
if [ $done_ -ne $total ] && [ "${PARTIAL:-0}" != 1 ]; then echo "STOP: $((total - done_)) of $total runs not finished"; exit 1; fi

$PY -I $C/crossfit_b4s_tests.py runs $D/crossfit_b4s > $D/crossfit_b4s.log 2>&1 || echo "FAILED: crossfit_b4s_tests.py"
echo "$(date '+%m-%d %H:%M:%S') XFIT B4S ANALYSED: $done_ of $total runs finished"
