#!/usr/bin/env bash
# Mechanism analyses that need no training: input ablations, then CKA and linear probes,
# on the saved checkpoints of the main runs. One GPU.
# Usage (on the server, from the project root):
#     CUDA_VISIBLE_DEVICES=<free GPU> nohup setsid bash code_v10/run_mechanism_frozen.sh > runs/diagnostics/mechanism/frozen.log 2>&1 &
set -u
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/mechanism
mkdir -p $D
$PY -I code_v10/input_ablation.py data/processed $D/input_ablation \
    --sets "no pretraining=runs/v2_sweep_main" "pretrained=runs/v3_sweep_main" || echo "FAILED: input_ablation"
$PY -I code_v10/representation_analysis.py data/processed $D/representation \
    --sets "no pretraining=runs/v2_sweep_main,runs/v4_sweep_nopre" "pretrained=runs/v3_sweep_main,runs/v4_sweep_main" \
    || echo "FAILED: representation_analysis"
echo "$(date '+%m-%d %H:%M:%S') FROZEN ANALYSES FINISHED"
