#!/usr/bin/env bash
# Paired comparisons for the optional controls (capacity-matched B1, update-matched low-label B1).
# Usage (on the server, from the project root; CPU only):  bash code_v5/run_optional_analysis.sh
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/controls
mkdir -p $D
C="nice -n 5 $PY -I code_v5/compare_runs.py data/processed"
L3="--a-inst runs/v2_sweep_capacity/b1_inst_L3 --a-genre runs/v2_sweep_capacity/b1_genre_L3"
$C $D/capacity_b1L3_vs_b2 $L3 --b runs/v2_sweep_main/b2 > $D/capacity_b1L3_vs_b2.log 2>&1 &
$C $D/capacity_b1L3_vs_b3 $L3 --b runs/v2_sweep_main/b3 > $D/capacity_b1L3_vs_b3.log 2>&1 &
$C $D/capacity_b1L3_vs_b1 $L3 --b-inst runs/v2_sweep_main/b1_inst --b-genre runs/v2_sweep_main/b1_genre > $D/capacity_b1L3_vs_b1.log 2>&1 &
wait
for v in v2 v3; do
  M=runs/${v}_sweep_stepmatch/b1_genre_g0.03
  $C $D/stepmatch_${v}_b2_vs_b1matched --tasks genre --a runs/${v}_sweep_labeleff/b2_g0.03 --b-genre $M > $D/stepmatch_${v}_b2.log 2>&1 &
  $C $D/stepmatch_${v}_b3_vs_b1matched --tasks genre --a runs/${v}_sweep_labeleff/b3_g0.03 --b-genre $M > $D/stepmatch_${v}_b3.log 2>&1 &
  $C $D/stepmatch_${v}_b1matched_vs_b1 --tasks genre --a-genre $M --b-genre runs/${v}_sweep_labeleff/b1_genre_g0.03 > $D/stepmatch_${v}_b1.log 2>&1 &
  wait
done
grep -h "^| \(Instr\|Genre\)" $D/*.md | wc -l
echo "$(date '+%m-%d %H:%M:%S') CONTROLS ANALYSED"
