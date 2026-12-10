#!/usr/bin/env bash
# B4 (part-level pooling for instruments, bar-level pooling for genre), pretrained encoder.
# Usage (on the server, from the project root):
#     SEEDS="0 1 2 3 4" nohup setsid bash code_v4/run_b4.sh > runs/v4_sweep_main/launcher.log 2>&1 &
# Before every run the allowed GPUs are read afresh; the one with the most free memory is
# taken once it has at least $NEED MiB free (so a run may share a GPU with another run of ours).
set -u
PY=/path/to/envs/ece661-project/bin/python
OUT=${OUT:-runs/v4_sweep_main}
SEEDS=${SEEDS:-"0 1 2"}
GPUS=${GPUS:-"0 5 7"}
NEED=${NEED:-11000}
EXTRA=${EXTRA:-"--init runs/v3_pretrain/pretrain.pt --lr $(cat runs/v3_pilot/chosen_lr.txt)"}
mkdir -p "$OUT"
for seed in $SEEDS; do
    run="$OUT/b4_s$seed"
    mkdir "$run" 2>/dev/null || continue      # already there: skip
    while true; do
        gpu=$(for g in $GPUS; do nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$g"; done |
              awk -F', ' -v need="$NEED" '{f=$3-$2; if (f>best) {best=f; g=$1}} END {if (best>=need) print g}')
        [ -n "$gpu" ] && break
        sleep 120
    done
    echo "$(date '+%m-%d %H:%M:%S') start $run on gpu $gpu"
    CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I code_v4/train_neural.py --model b4 --seed "$seed" \
        --out "$run" $EXTRA > "$run/train.log" 2>&1
    rc=$?   # stored first: inside the echo below, $? would be the exit code of date
    echo "$(date '+%m-%d %H:%M:%S') end   $run (exit $rc)"
done
echo "$(date '+%m-%d %H:%M:%S') B4 FINISHED"
