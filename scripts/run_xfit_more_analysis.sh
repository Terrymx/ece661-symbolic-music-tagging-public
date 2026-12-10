#!/usr/bin/env bash
# Analysis of chains 7c and 7d for the report (xfit_more_runs.txt), after their runs and the runs of
# the seventh round that they use have finished.
# Usage (on the server, from the project root; CPU only):
#     mkdir -p runs/diagnostics/xfit_more
#     nohup bash code_v21/run_xfit_more_analysis.sh > runs/diagnostics/xfit_more/analysis.log 2>&1 &
# Writes runs/diagnostics/xfit_more/crossfit_more.{md,json} (crossfit_more_tests.py: the primary test
# of 7c, its secondary family and the nine tests of 7d with Holm's correction, the scores per fold).
# Stops if one of the 60 listed runs, or one of the 60 runs of the seventh round that the comparisons
# use (b1_inst, b1_genre, b3, b4 with seeds 0 and 1; seed 0 of the pair with 3% of the genre labels;
# rotations 2-7), is not finished, unless PARTIAL=1 (the deadline rule: only models and seeds that are
# complete on all six folds are then used; crossfit_more_tests.py does that by itself). The last line
# of the log is "XFIT MORE ANALYSED: <n> of 120 runs finished".
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v21
D=runs/diagnostics/xfit_more
mkdir -p $D

total=0; done_=0
check() {
    total=$((total + 1))
    if tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$'; then done_=$((done_ + 1)); else echo "not finished: $1"; fi
}
while IFS='|' read -r out _ _; do check "$out"; done < <(grep -v -e '^#' -e '^$' $C/xfit_more_runs.txt)
for r in 2 3 4 5 6 7; do
    for m in b1_inst b1_genre b3 b4; do for s in 0 1; do check "runs/v12_xfit/f$r/${m}_s$s"; done; done
    for m in b1_genre_g0.03 b3_g0.03; do check "runs/v12_xfit/f$r/${m}_s0"; done
done
if [ $done_ -ne $total ] && [ "${PARTIAL:-0}" != 1 ]; then echo "STOP: $((total - done_)) of $total runs not finished"; exit 1; fi

$PY -I $C/crossfit_more_tests.py runs $D/crossfit_more > $D/crossfit_more.log 2>&1 || echo "FAILED: crossfit_more_tests.py"
echo "$(date '+%m-%d %H:%M:%S') XFIT MORE ANALYSED: $done_ of $total runs finished"
