#!/usr/bin/env bash
# Main comparison: B1 (two independent models), B2, B3 -- three seeds each.
# Usage (on the server, from the project root):
#     nohup setsid bash code/run_sweep.sh "0:2000" "5 7:1000" > runs/sweep_main/launcher.log 2>&1 &
# Each argument is one worker: "<GPU indices it may use>:<MiB threshold>".
# A worker first waits until one of its GPUs has less memory in use than its
# threshold (so it never lands on top of someone else's job), then takes the next
# run nobody has claimed. All workers share one run list, so if a worker's GPUs
# never become free the other workers simply finish the whole list.
set -u
PY=/path/to/envs/ece661-project/bin/python
OUT=${OUT:-runs/sweep_main}
CODE=${CODE:-code}
EPOCHS=${EPOCHS:-20}
EXTRA=${EXTRA:-}     # extra train_neural.py arguments, e.g. "--init runs/v3_pretrain/pretrain.pt --lr 1e-4"
RUNS="b3_s0 b2_s0 b1_genre_s0 b1_inst_s0 b3_s1 b2_s1 b1_genre_s1 b1_inst_s1 b3_s2 b2_s2 b1_genre_s2 b1_inst_s2"
mkdir -p "$OUT"

pick_gpu() {   # pick_gpu "<gpu list>" <threshold MiB>  -> prints a free gpu index
    while true; do
        for g in $1; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
            if [ "$used" -lt "$2" ]; then echo "$g"; return; fi
        done
        if [ -z "$(unclaimed)" ]; then echo none; return; fi
        sleep 120
    done
}

unclaimed() { for run in $RUNS; do [ -d "$OUT/$run" ] || { echo "$run"; return; }; done; }

worker() {   # worker "<gpu list>" <threshold>
    while true; do
        local gpu; gpu=$(pick_gpu "$1" "$2")
        [ "$gpu" = none ] && break
        local run=""
        for r in $RUNS; do
            if mkdir "$OUT/$r" 2>/dev/null; then run=$r; break; fi   # atomic claim
        done
        [ -z "$run" ] && break
        local model=${run%_s*} seed=${run##*_s}
        echo "$(date +%H:%M:%S) start $run on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$CODE/train_neural.py" --model "$model" \
            --seed "$seed" --epochs "$EPOCHS" --out "$OUT/$run" $EXTRA > "$OUT/$run/train.log" 2>&1
        rc=$?   # stored first: inside the echo below, $? would be the exit code of date
        echo "$(date +%H:%M:%S) end   $run (exit $rc)"
    done
}

for spec in "$@"; do
    worker "${spec%%:*}" "${spec##*:}" &
done
wait
echo "$(date +%H:%M:%S) SWEEP FINISHED"
