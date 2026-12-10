#!/usr/bin/env bash
# More training seeds for the runs behind the paired tests: main sweep and label-efficiency
# sweep, without (v2) and with (v3) pretraining. New runs go next to the existing ones
# (<sweep>/<model>_s<seed>), with exactly the code and arguments of the original sweeps.
# Usage (on the server, from the project root):
#     SEEDS="3 4" nohup setsid bash code_v3/run_extra_seeds.sh "0:2000" "5 7:1000" \
#         > runs/extra_seeds.log 2>&1 &
# Each argument is one worker: "<GPU indices it may use>:<MiB threshold>". A worker waits
# until one of its GPUs has less memory in use than its threshold, then takes the next run
# nobody has claimed (a run is claimed by creating its folder, so existing runs are skipped
# and the script can be started again).
set -u
PY=/path/to/envs/ece661-project/bin/python
SEEDS=${SEEDS:-"3 4"}
EPOCHS=${EPOCHS:-20}
PRE="--init runs/v3_pretrain/pretrain.pt --lr $(cat runs/v3_pilot/chosen_lr.txt)"

# one line per run: <output folder>|<code folder>|<train_neural.py arguments>
# order: full-label runs first, then 3% / 10% / 30% of the genre labels
RUNS=()
for seed in $SEEDS; do for model in b3 b2 b1_genre b1_inst; do
    RUNS+=("runs/v3_sweep_main/${model}_s$seed|code_v3|--model $model --seed $seed $PRE")
    RUNS+=("runs/v2_sweep_main/${model}_s$seed|code_v2|--model $model --seed $seed")
done; done
for frac in 0.03 0.1 0.3; do for seed in $SEEDS; do for model in b1_genre b2 b3; do
    RUNS+=("runs/v3_sweep_labeleff/${model}_g${frac}_s$seed|code_v3|--model $model --seed $seed --genre-frac $frac $PRE")
    RUNS+=("runs/v2_sweep_labeleff/${model}_g${frac}_s$seed|code_v2|--model $model --seed $seed --genre-frac $frac")
done; done; done

unclaimed() { for r in "${RUNS[@]}"; do [ -d "${r%%|*}" ] || { echo "$r"; return; }; done; }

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
        for r in "${RUNS[@]}"; do
            if mkdir "${r%%|*}" 2>/dev/null; then run=$r; break; fi   # atomic claim
        done
        [ -z "$run" ] && break
        local out=${run%%|*} rest=${run#*|}
        local code=${rest%%|*} args=${rest#*|}
        echo "$(date '+%m-%d %H:%M:%S') start $out on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$code/train_neural.py" $args \
            --epochs "$EPOCHS" --out "$out" > "$out/train.log" 2>&1
        rc=$?   # stored first: inside the echo below, $? would be the exit code of date
        echo "$(date '+%m-%d %H:%M:%S') end   $out (exit $rc)"
        sleep 20   # let the GPU memory be released before the next nvidia-smi reading
    done
}

echo "$(date '+%m-%d %H:%M:%S') ${#RUNS[@]} runs listed, seeds: $SEEDS"
for spec in "$@"; do
    worker "${spec%%:*}" "${spec##*:}" &
    sleep 45   # stagger the workers so two of them do not pick the same free GPU
done
wait
echo "$(date '+%m-%d %H:%M:%S') EXTRA SEEDS FINISHED"
