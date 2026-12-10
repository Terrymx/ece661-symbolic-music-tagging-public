#!/usr/bin/env bash
# The main comparisons again, with every joint model scored from its single saved checkpoint (CPU only).
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/single_checkpoint_tests
mkdir -p $D
C="nice -n 5 $PY -I code_v6/compare_runs.py data/processed"
for v in v2 v3; do for x in b2 b3; do
  $C $D/${v}_${x}_vs_b1 --single-checkpoint --a runs/${v}_sweep_main/$x --b-inst runs/${v}_sweep_main/b1_inst --b-genre runs/${v}_sweep_main/b1_genre > $D/${v}_${x}.log 2>&1 &
done; done
for x in b2 b3; do
  $C $D/pretraining_$x --single-checkpoint --a runs/v3_sweep_main/$x --b runs/v2_sweep_main/$x > $D/pre_$x.log 2>&1 &
done
wait
$C $D/b4_vs_b3 --single-checkpoint --a runs/v4_sweep_main/b4 --b runs/v3_sweep_main/b3 > $D/b4_b3.log 2>&1 &
$C $D/b4_vs_b1 --single-checkpoint --a runs/v4_sweep_main/b4 --b-inst runs/v3_sweep_main/b1_inst --b-genre runs/v3_sweep_main/b1_genre > $D/b4_b1.log 2>&1 &
$C $D/b4shuffle_vs_b4 --single-checkpoint --a runs/v4_sweep_control/b4_shuffle --b runs/v4_sweep_main/b4 > $D/b4s_b4.log 2>&1 &
wait
echo "$(date '+%m-%d %H:%M:%S') SINGLE CHECKPOINT TESTS FINISHED"
