#!/usr/bin/env bash
# Paired comparisons for the remaining controls (CPU only; on the server, from the project root):
#     bash code_v6/run_remaining_analysis.sh
# Parts whose runs are missing fail in their own log and do not stop the rest.
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/controls
mkdir -p $D
C="nice -n 5 $PY -I code_v6/compare_runs.py data/processed"
# update-matched B1 at 1% / 10% / 30% of the genre labels
for f in 0.01 0.1 0.3; do for v in v2 v3; do
  M=runs/${v}_sweep_stepmatch/b1_genre_g$f
  $C $D/stepmatch_${v}_g${f}_b2_vs_b1matched --tasks genre --a runs/${v}_sweep_labeleff/b2_g$f --b-genre $M > $D/stepmatch_${v}_g${f}_b2.log 2>&1 &
  $C $D/stepmatch_${v}_g${f}_b3_vs_b1matched --tasks genre --a runs/${v}_sweep_labeleff/b3_g$f --b-genre $M > $D/stepmatch_${v}_g${f}_b3.log 2>&1 &
  $C $D/stepmatch_${v}_g${f}_b1matched_vs_b1 --tasks genre --a-genre $M --b-genre runs/${v}_sweep_labeleff/b1_genre_g$f > $D/stepmatch_${v}_g${f}_b1.log 2>&1 &
done; wait; done
# repetition control: B1 on the repeated multiset against the normal B1, and the joint models against it
for f in 0.03 0.1; do for v in v2 v3; do
  R=runs/${v}_sweep_repeat/b1_inst_m$f
  $C $D/repeat_${v}_m${f}_b1rep_vs_b1 --tasks inst --a-inst $R --b-inst runs/${v}_sweep_main/b1_inst > $D/repeat_${v}_m${f}_b1.log 2>&1 &
  $C $D/repeat_${v}_m${f}_b2_vs_b1rep --tasks inst --a runs/${v}_sweep_labeleff/b2_g$f --b-inst $R > $D/repeat_${v}_m${f}_b2.log 2>&1 &
  $C $D/repeat_${v}_m${f}_b3_vs_b1rep --tasks inst --a runs/${v}_sweep_labeleff/b3_g$f --b-inst $R > $D/repeat_${v}_m${f}_b3.log 2>&1 &
done; wait; done
# capacity control with pretraining
L3="--a-inst runs/v3_sweep_capacity/b1_inst_L3 --a-genre runs/v3_sweep_capacity/b1_genre_L3"
$C $D/capacity_v3_b1L3_vs_b2 $L3 --b runs/v3_sweep_main/b2 > $D/capacity_v3_b2.log 2>&1 &
$C $D/capacity_v3_b1L3_vs_b3 $L3 --b runs/v3_sweep_main/b3 > $D/capacity_v3_b3.log 2>&1 &
$C $D/capacity_v3_b1L3_vs_b1 $L3 --b-inst runs/v3_sweep_main/b1_inst --b-genre runs/v3_sweep_main/b1_genre > $D/capacity_v3_b1.log 2>&1 &
wait
grep -l "Traceback" $D/*.log
echo "$(date '+%m-%d %H:%M:%S') REMAINING CONTROLS ANALYSED"
