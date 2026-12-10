#!/usr/bin/env bash
# Analysis of the partial-sharing runs (branch_runs.txt), after their queue has finished.
# Usage (on the server, from the project root):
#     nohup bash code_v11/run_branch_analysis.sh > runs/diagnostics/mechanism/branch_analysis.log 2>&1 &
# Writes runs/diagnostics/mechanism/tests/branch_*.{md,json}; the last line of the log is
# "BRANCH ANALYSED: <n> outputs" (n = 6) if everything was written.
set -u
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/mechanism
mkdir -p $D/tests

missing=0
while IFS='|' read -r out _ _; do
    tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$' || { echo "not finished: $out"; missing=$((missing + 1)); }
done < <(grep -v -e '^#' -e '^$' code_v11/branch_runs.txt)
[ $missing -eq 0 ] || { echo "STOP: $missing runs not finished"; exit 1; }

N=runs/v5_mech_nopre; M=runs/v2_sweep_main
cmp() { $PY -I code_v11/compare_runs.py data/processed "$D/tests/$1" "${@:2}" > "$D/tests/$1.log" 2>&1 || echo "FAILED: $1"; }
for k in 2 4 5; do   # K shared layers against all six shared (B3) and against nothing shared (the B1 pair)
    cmp branch_share${k}_vs_b3 --a $N/b3_share$k --b $M/b3 &
    cmp branch_share${k}_vs_b1 --a $N/b3_share$k --b-inst $M/b1_inst --b-genre $M/b1_genre &
done
wait
n=$(ls $D/tests/branch_*.md 2>/dev/null | wc -l)
echo "$(date '+%m-%d %H:%M:%S') BRANCH ANALYSED: $n outputs"
