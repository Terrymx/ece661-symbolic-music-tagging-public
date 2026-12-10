#!/usr/bin/env bash
# Generic run queue for train_neural.py.
# Usage (on the server, from the project root):
#     nohup setsid bash code_v4/run_queue.sh <list file> "0:2000" "5 7:1000" > <log> 2>&1 &
# The list file has one run per line:  <output folder>|<code folder>|<train_neural.py arguments>
# Each further argument is one worker: "<GPU indices it may use>:<MiB threshold>". A worker waits
# until one of its GPUs has less memory in use than its threshold, then takes the next run nobody
# has claimed (a run is claimed by creating its folder, so the script can be started again).
# WAIT_FOR="<file>:<text>" delays the start until <text> appears in <file> (to queue behind another sweep).
set -u
PY=/path/to/envs/ece661-project/bin/python
LIST=$1; shift
mapfile -t RUNS < <(grep -v -e '^#' -e '^$' "$LIST")
if [ -n "${WAIT_FOR:-}" ]; then
    until grep -q "${WAIT_FOR#*:}" "${WAIT_FOR%%:*}" 2>/dev/null; do sleep 300; done
fi

unclaimed() { for r in "${RUNS[@]}"; do [ -d "${r%%|*}" ] || { echo "$r"; return; }; done; }

pick_gpu() {
    while true; do
        for g in $1; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
            if [ "$used" -lt "$2" ]; then echo "$g"; return; fi
        done
        if [ -z "$(unclaimed)" ]; then echo none; return; fi
        sleep 120
    done
}

worker() {
    while true; do
        local gpu; gpu=$(pick_gpu "$1" "$2")
        [ "$gpu" = none ] && break
        local run=""
        for r in "${RUNS[@]}"; do
            if mkdir -p "$(dirname "${r%%|*}")" && mkdir "${r%%|*}" 2>/dev/null; then run=$r; break; fi
        done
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

echo "$(date '+%m-%d %H:%M:%S') ${#RUNS[@]} runs listed in $LIST"
for spec in "$@"; do
    worker "${spec%%:*}" "${spec##*:}" &
    sleep 45
done
wait
echo "$(date '+%m-%d %H:%M:%S') QUEUE FINISHED"
