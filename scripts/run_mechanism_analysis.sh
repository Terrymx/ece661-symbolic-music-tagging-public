#!/usr/bin/env bash
# Analysis of the mechanism runs (mechanism_runs.txt), after the queue has finished.
# Usage (on the server, from the project root):
#     nohup bash code_v12/run_mechanism_analysis.sh > runs/diagnostics/mechanism/analysis.log 2>&1 &
# Writes runs/diagnostics/mechanism/gradients.{md,json} and tests/*.{md,json}; the last line of
# the log is "MECHANISM ANALYSED: <n> outputs" (n = 11) if everything was written.
# (The 48 runs themselves were trained from code_v10/; code_v12/ = code_v11/ + this analysis.)
set -u
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/mechanism
mkdir -p $D/tests

missing=0
while IFS='|' read -r out _ _; do
    tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$' || { echo "not finished: $out"; missing=$((missing + 1)); }
done < <(grep -v -e '^#' -e '^$' code_v12/mechanism_runs.txt)
[ $missing -eq 0 ] || { echo "STOP: $missing runs not finished"; exit 1; }

N=runs/v5_mech_nopre; P=runs/v5_mech_pre
$PY -I code_v12/grad_report.py $D/gradients \
    "B2, no pretraining=$N/grad_b2=runs/v2_sweep_main/b2" "B3, no pretraining=$N/grad_b3=runs/v2_sweep_main/b3" \
    "B4, no pretraining=$N/grad_b4=runs/v4_sweep_nopre/b4" \
    "B2, pretrained=$P/grad_b2=runs/v3_sweep_main/b2" "B3, pretrained=$P/grad_b3=runs/v3_sweep_main/b3" \
    "B4, pretrained=$P/grad_b4=runs/v4_sweep_main/b4" --seeds 0 1 2 > $D/gradients.log 2>&1 || echo "FAILED: grad_report"

cmp() { $PY -I code_v12/compare_runs.py data/processed "$D/tests/$1" "${@:2}" > "$D/tests/$1.log" 2>&1 || echo "FAILED: $1"; }
# parts and bars shuffled separately (no pretraining; real groups and both shuffled are older runs)
cmp split_shufparts_vs_b4      --a $N/b4_shufparts --b runs/v4_sweep_nopre/b4 &
cmp split_shufbars_vs_b4       --a $N/b4_shufbars  --b runs/v4_sweep_nopre/b4 &
cmp split_shufboth_vs_shufparts --a runs/v4_sweep_nopre_control/b4_shuffle --b $N/b4_shufparts &
cmp split_shufboth_vs_shufbars  --a runs/v4_sweep_nopre_control/b4_shuffle --b $N/b4_shufbars &
# the branches of B4 as single-task models: effect of sharing under grouped pooling, and
# the gain of grouped pooling without sharing
cmp single_b4_vs_b4single_nopre --a runs/v4_sweep_nopre/b4 --b-inst $N/b4_inst --b-genre $N/b4_genre &
cmp single_b4_vs_b4single_pre   --a runs/v4_sweep_main/b4  --b-inst $P/b4_inst --b-genre $P/b4_genre &
cmp single_b4single_vs_b1_nopre --a-inst $N/b4_inst --a-genre $N/b4_genre --b-inst runs/v2_sweep_main/b1_inst --b-genre runs/v2_sweep_main/b1_genre &
cmp single_b4single_vs_b1_pre   --a-inst $P/b4_inst --a-genre $P/b4_genre --b-inst runs/v3_sweep_main/b1_inst --b-genre runs/v3_sweep_main/b1_genre &
# does sharing change the scores by a different amount under grouped pooling than under flat pooling?
# (joint B4 - its branches alone) - (B3 - B1 pair); added after the eight comparisons above had been read
con() { $PY -I code_v12/contrast_runs.py data/processed "$D/tests/$1" "${@:2}" > "$D/tests/$1.log" 2>&1 || echo "FAILED: $1"; }
con single_contrast_nopre --a runs/v4_sweep_nopre/b4 --b $N/b4_inst,$N/b4_genre --c runs/v2_sweep_main/b3 --d runs/v2_sweep_main/b1_inst,runs/v2_sweep_main/b1_genre &
con single_contrast_pre   --a runs/v4_sweep_main/b4  --b $P/b4_inst,$P/b4_genre --c runs/v3_sweep_main/b3 --d runs/v3_sweep_main/b1_inst,runs/v3_sweep_main/b1_genre &
wait
n=$(ls $D/gradients.md $D/tests/split_*.md $D/tests/single_*.md 2>/dev/null | wc -l)
echo "$(date '+%m-%d %H:%M:%S') MECHANISM ANALYSED: $n outputs"
