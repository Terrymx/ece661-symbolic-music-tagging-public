#!/usr/bin/env bash
# Runs that may share a GPU with our own jobs (used for the b4 shuffled-group control).
# Usage (on the server, from the project root):
#     nohup setsid bash code_v5/run_control.sh code_v5/control_runs.txt > runs/control.log 2>&1 &
# List lines: <output folder>|<code folder>|<train_neural.py arguments>. A run is claimed by
# creating its folder. A GPU is taken if it is empty (< 1000 MiB in use), or if every compute
# process on it is ours, at most one of them is a training run and < 12000 MiB is in use.
# A GPU with anybody else's process on it is never used. Up to PARALLEL runs at a time.
set -u
PY=/path/to/envs/ece661-project/bin/python
ME=$(id -un)
PARALLEL=${PARALLEL:-2}
mapfile -t RUNS < <(grep -v '^\s*$' "$1" | tr -d '\r')

pick_gpu() {
    while true; do
        while IFS=', ' read -r g uuid used; do
            if [ "$used" -lt 1000 ]; then echo "$g"; return; fi
            pids=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1==u{print $2}')
            ok=1; n=0
            for p in $pids; do
                [ "$(ps -o user= -p "$p" | tr -d ' ')" = "$ME" ] || ok=0
                ps -o args= -p "$p" | grep -q train_neural.py && n=$((n + 1))
            done
            if [ -n "$pids" ] && [ $ok = 1 ] && [ $n -le 1 ] && [ "$used" -lt 12000 ]; then echo "$g"; return; fi
        done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
        sleep 120
    done
}

worker() {
    while true; do
        local run=""
        for r in "${RUNS[@]}"; do [ -d "${r%%|*}" ] || { run=$r; break; }; done
        [ -z "$run" ] && break
        local gpu; gpu=$(pick_gpu)
        run=""
        for r in "${RUNS[@]}"; do if mkdir "${r%%|*}" 2>/dev/null; then run=$r; break; fi; done
        [ -z "$run" ] && break
        local out=${run%%|*} rest=${run#*|}
        local code=${rest%%|*} args=${rest#*|}
        echo "$(date '+%m-%d %H:%M:%S') start $out on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$code/train_neural.py" $args --out "$out" > "$out/train.log" 2>&1
        rc=$?   # stored first: inside the echo below, $? would be the exit code of date
        echo "$(date '+%m-%d %H:%M:%S') end   $out (exit $rc)"
        sleep 20
    done
}

echo "$(date '+%m-%d %H:%M:%S') ${#RUNS[@]} runs listed"
for _ in $(seq "$PARALLEL"); do worker & sleep 90; done
wait
echo "$(date '+%m-%d %H:%M:%S') CONTROL FINISHED"
