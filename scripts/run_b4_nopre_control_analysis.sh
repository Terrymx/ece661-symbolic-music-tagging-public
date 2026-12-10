#!/usr/bin/env bash
# Paired tests for the shuffled-groups control of B4 without pretraining (b4_nopre_control_runs.txt).
# CPU only; on the server, from the project root:  bash code_v9/run_b4_nopre_control_analysis.sh
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/controls
C="nice -n 5 $PY -I code_v9/compare_runs.py data/processed"
S=runs/v4_sweep_nopre_control/b4_shuffle
$C $D/b4shufflenopre_vs_b4nopre --a $S --b runs/v4_sweep_nopre/b4 > $D/b4shufflenopre_b4.log 2>&1 &
$C $D/b4shufflenopre_vs_b3 --a $S --b runs/v2_sweep_main/b3 > $D/b4shufflenopre_b3.log 2>&1 &
$C $D/b4shufflenopre_vs_b1 --a $S --b-inst runs/v2_sweep_main/b1_inst --b-genre runs/v2_sweep_main/b1_genre > $D/b4shufflenopre_b1.log 2>&1 &
wait
grep -l Traceback $D/b4shufflenopre_*.log
ls $D/b4shufflenopre_*.md | wc -l
echo "B4 NOPRE CONTROL ANALYSED"
