#!/usr/bin/env bash
# Required extension: label efficiency. Genre labels are kept for 30% / 10% / 3% of the
# train scores; instrument labels stay complete. B1 (genre only), B2 and B3, three seeds.
# The 100% point is the main sweep (runs/sweep_main).
# Usage (on the server, from the project root):
#     nohup setsid bash code/run_labeleff.sh "0:2000" "5 7:1000" > runs/sweep_labeleff/launcher.log 2>&1 &
# Each argument is one worker: "<GPU indices it may use>:<MiB threshold>" -- see run_sweep.sh.
set -u
PY=/path/to/envs/ece661-project/bin/python
OUT=${OUT:-runs/sweep_labeleff}
CODE=${CODE:-code}
EPOCHS=${EPOCHS:-20}
EXTRA=${EXTRA:-}     # extra train_neural.py arguments, e.g. "--init runs/v3_pretrain/pretrain.pt --lr 1e-4"
RUNS=""
for seed in 0 1 2; do for frac in 0.03 0.1 0.3; do for model in b1_genre b2 b3; do
    RUNS="$RUNS ${model}_g${frac}_s${seed}"
done; done; done
mkdir -p "$OUT"

unclaimed() { for run in $RUNS; do [ -d "$OUT/$run" ] || { echo "$run"; return; }; done; }

pick_gpu() {   # pick_gpu "<gpu list>" <threshold MiB>  -> prints a free gpu index, or "none"
    while true; do
        for g in $1; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
            if [ "$used" -lt "$2" ]; then echo "$g"; return; fi
        done
        if [ -z "$(unclaimed)" ]; then echo none; return; fi
        sleep 120
    done
}

worker() {   # worker "<gpu list>" <threshold>
    while true; do
        local gpu; gpu=$(pick_gpu "$1" "$2")
        [ "$gpu" = none ] && break
        local run=""
        for r in $RUNS; do
            if mkdir "$OUT/$r" 2>/dev/null; then run=$r; break; fi   # atomic claim
        done
        [ -z "$run" ] && break
        local seed=${run##*_s} rest=${run%_s*}
        local frac=${rest##*_g} model=${rest%_g*}
        echo "$(date +%H:%M:%S) start $run on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$CODE/train_neural.py" --model "$model" \
            --seed "$seed" --genre-frac "$frac" --epochs "$EPOCHS" --out "$OUT/$run" $EXTRA \
            > "$OUT/$run/train.log" 2>&1
        rc=$?   # stored first: inside the echo below, $? would be the exit code of date
        echo "$(date +%H:%M:%S) end   $run (exit $rc)"
    done
}

for spec in "$@"; do
    worker "${spec%%:*}" "${spec##*:}" &
done
wait
echo "$(date +%H:%M:%S) SWEEP FINISHED"
