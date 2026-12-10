#!/usr/bin/env bash
# Run queue for train_neural.py on GPUs that are shared with another user's job.
# Same list format and worker arguments as run_queue.sh. Differences:
#   - every run goes through capped_train.py with a hard limit of $LIMIT MiB on its GPU memory, so a run
#     of ours can fail for lack of memory but cannot grow into what the other job on the card needs;
#   - give exactly one worker per GPU and a threshold that leaves room: a worker starts a run only when
#     its GPU has less than <threshold> MiB in use, threshold = 24576 - (LIMIT + 800 for what CUDA holds
#     outside PyTorch + 1500 spare). With our run on the card the use is above the threshold, so a
#     second run of ours never joins it;
#   - a GPU is taken only if every compute process on it belongs to us or to a user named in OTHERS_OK
#     (space-separated), so a run never lands next to the job of anybody else;
#   - the list file is read again before every start, so lines can be added or moved while the queue
#     runs (replace the file with mv, do not edit it in place).
# Usage (on the server, from the project root):
#     LIMIT=8500 OTHERS_OK="<user>" nohup setsid bash code_v26/run_queue_shared.sh <list file> "0:13800" ... "7:13800" > <log> 2>&1 &
set -u
PY=${PY:-/path/to/envs/ece661-project/bin/python}
WRAP=$(dirname "$0")/capped_train.py
LIMIT=${LIMIT:?set LIMIT to the MiB of GPU memory one run may use}
LIST=$1; shift

runs() { grep -v -e '^#' -e '^$' "$LIST"; }
unclaimed() { local r; while IFS= read -r r; do [ -d "${r%%|*}" ] || { echo "$r"; return; }; done < <(runs); }

allowed() {   # every compute process on GPU $1 belongs to $USER or to a user in OTHERS_OK
    local uuid pid u
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$1")
    for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1 == u {print $2}'); do
        u=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
        [ -z "$u" ] && continue                      # the process has ended in the meantime
        case " $USER ${OTHERS_OK:-} " in *" $u "*) ;; *) return 1 ;; esac
    done
    return 0
}

pick_gpu() {
    while true; do
        for g in $1; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
            if [ "$used" -lt "$2" ] && allowed "$g"; then echo "$g"; return; fi
        done
        if [ -z "$(unclaimed)" ]; then echo none; return; fi
        sleep 120
    done
}

worker() {
    while true; do
        local gpu; gpu=$(pick_gpu "$1" "$2")
        [ "$gpu" = none ] && break
        local run="" r
        while IFS= read -r r; do
            if mkdir -p "$(dirname "${r%%|*}")" && mkdir "${r%%|*}" 2>/dev/null; then run=$r; break; fi
        done < <(runs)
        [ -z "$run" ] && break
        local out=${run%%|*} rest=${run#*|}
        local code=${rest%%|*} args=${rest#*|}
        echo "$(date '+%m-%d %H:%M:%S') start $out on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$WRAP" "$LIMIT" "$code/train_neural.py" $args --out "$out" > "$out/train.log" 2>&1
        rc=$?   # stored first: inside the echo below, $? would be the exit code of date
        echo "$(date '+%m-%d %H:%M:%S') end   $out (exit $rc)"
        sleep 20
    done
}

echo "$(date '+%m-%d %H:%M:%S') $(runs | wc -l) runs listed in $LIST; shared GPUs, limit $LIMIT MiB per run, next to jobs of: ${OTHERS_OK:-nobody}"
for spec in "$@"; do
    worker "${spec%%:*}" "${spec##*:}" &
    sleep 45
done
wait
echo "$(date '+%m-%d %H:%M:%S') QUEUE FINISHED"
