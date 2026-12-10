#!/usr/bin/env bash
# Analyses for the final batch of runs (final_runs.txt, capacity_d180_pretrained_runs.txt).
# CPU only; on the server, from the project root:
#     bash code_v8/run_final_analysis.sh
# Parts whose runs are missing fail in their own log and do not stop the rest. The last line says
# whether every expected output was written by this call: "FINAL BATCH ANALYSED: all N outputs"
# or "FINAL BATCH INCOMPLETE" followed by the missing ones (exit status 1).
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/controls
F=runs/diagnostics/final2
mkdir -p $D $F
STAMP=$(mktemp)
C="nice -n 5 $PY -I code_v8/compare_runs.py data/processed"
# mirror experiment with 5 seeds: families C and D of the follow-up tests
nice -n 5 $PY -I code_v8/followup_tests.py data/processed $F/followup_tests --ie-seeds 0 1 2 3 4 > $F/followup_tests.log 2>&1 &
# repetition control of the mirror experiment (genre): genre-only B1 on the repeated multiset
for f in 0.03 0.1; do for v in v2 v3; do
  R=runs/${v}_sweep_repeat/b1_genre_mi$f
  $C $D/repeatmirror_${v}_mi${f}_b1rep_vs_b1 --tasks genre --a-genre $R --b-genre runs/${v}_sweep_main/b1_genre > $D/repeatmirror_${v}_mi${f}_b1.log 2>&1 &
  $C $D/repeatmirror_${v}_mi${f}_b2_vs_b1rep --tasks genre --a runs/${v}_sweep_insteff/b2_i$f --b-genre $R > $D/repeatmirror_${v}_mi${f}_b2.log 2>&1 &
  $C $D/repeatmirror_${v}_mi${f}_b3_vs_b1rep --tasks genre --a runs/${v}_sweep_insteff/b3_i$f --b-genre $R > $D/repeatmirror_${v}_mi${f}_b3.log 2>&1 &
done; wait; done
# size control at full depth (6 layers, d = 180)
for v in v2 v3; do
  N="--a-inst runs/${v}_sweep_capacity/b1_inst_d180 --a-genre runs/${v}_sweep_capacity/b1_genre_d180"
  $C $D/capacityd180_${v}_b1d180_vs_b2 $N --b runs/${v}_sweep_main/b2 > $D/capacityd180_${v}_b2.log 2>&1 &
  $C $D/capacityd180_${v}_b1d180_vs_b3 $N --b runs/${v}_sweep_main/b3 > $D/capacityd180_${v}_b3.log 2>&1 &
  $C $D/capacityd180_${v}_b1d180_vs_b1 $N --b-inst runs/${v}_sweep_main/b1_inst --b-genre runs/${v}_sweep_main/b1_genre > $D/capacityd180_${v}_b1.log 2>&1 &
  $C $D/capacityd180_${v}_b1d180_vs_b1L3 $N --b-inst runs/${v}_sweep_capacity/b1_inst_L3 --b-genre runs/${v}_sweep_capacity/b1_genre_L3 > $D/capacityd180_${v}_L3.log 2>&1 &
done; wait
# B4 without pretraining
B=runs/v4_sweep_nopre/b4
$C $D/b4nopre_vs_b3 --a $B --b runs/v2_sweep_main/b3 > $D/b4nopre_b3.log 2>&1 &
$C $D/b4nopre_vs_b2 --a $B --b runs/v2_sweep_main/b2 > $D/b4nopre_b2.log 2>&1 &
$C $D/b4nopre_vs_b1 --a $B --b-inst runs/v2_sweep_main/b1_inst --b-genre runs/v2_sweep_main/b1_genre > $D/b4nopre_b1.log 2>&1 &
$C $D/b4_pretraining --a runs/v4_sweep_main/b4 --b $B > $D/b4_pretraining.log 2>&1 &
wait
# every output this script is meant to write (the jobs run in background subshells, so list them here)
EXPECT=("$F/followup_tests")
for f in 0.03 0.1; do for v in v2 v3; do for k in b1rep_vs_b1 b2_vs_b1rep b3_vs_b1rep; do
  EXPECT+=("$D/repeatmirror_${v}_mi${f}_$k")
done; done; done
for v in v2 v3; do for k in b2 b3 b1 b1L3; do EXPECT+=("$D/capacityd180_${v}_b1d180_vs_$k"); done; done
EXPECT+=("$D/b4nopre_vs_b3" "$D/b4nopre_vs_b2" "$D/b4nopre_vs_b1" "$D/b4_pretraining")
MISSING=()
for o in "${EXPECT[@]}"; do
  { [ "$o.md" -nt "$STAMP" ] && [ "$o.json" -nt "$STAMP" ]; } || MISSING+=("$o")
done
rm -f "$STAMP"
grep -l "Traceback" $D/*.log $F/*.log
if [ ${#MISSING[@]} -eq 0 ]; then
  echo "$(date '+%m-%d %H:%M:%S') FINAL BATCH ANALYSED: all ${#EXPECT[@]} outputs"
else
  echo "$(date '+%m-%d %H:%M:%S') FINAL BATCH INCOMPLETE: ${#MISSING[@]} of ${#EXPECT[@]} outputs missing"
  for o in "${MISSING[@]}"; do echo "  missing: $o"; done
  exit 1
fi
