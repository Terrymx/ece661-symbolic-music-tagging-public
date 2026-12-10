#!/usr/bin/env bash
# Ninth round, 9b and 9c: a short trial of each of the six configurations, then the queue of 72 runs.
# Usage (on the server, from the project root):
#     nohup setsid bash code_v24/run_attr9_chain.sh > runs/v16_attr9.log 2>&1 &
# The trials run one after the other on the first GPU that has less than 1000 MiB in use (looked up
# right before each start): one epoch on 3,000 train scores of fold 2, with the full validation and
# test pass, so that every new code path is executed once on a GPU. Their numbers mean nothing and
# are not read. If a trial does not end with DONE the script stops and the queue is not started.
# The queue is run_queue.sh with one worker per GPU, each waiting for its GPU to be free.
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v24
S=runs/v16_check

free_gpu() {
    while true; do
        for g in 0 1 2 3 4 5 6 7; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
            if [ "$used" -lt 1000 ]; then echo "$g"; return; fi
        done
        sleep 120
    done
}

while read -r name args; do
    out=$S/trial9_$name
    if tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$'; then echo "trial finished earlier: $name"; continue; fi
    if [ -e "$out" ]; then echo "TRIAL STOPPED: $out exists without DONE; the queue is not started"; exit 1; fi
    gpu=$(free_gpu)
    mkdir -p "$out"
    echo "$(date '+%m-%d %H:%M:%S') trial $name on gpu $gpu"
    CUDA_VISIBLE_DEVICES=$gpu nice -n 5 $PY -I $C/train_neural.py $args --seed 0 --fold 2 --epochs 1 --max-train 3000 --out "$out" > "$out/train.log" 2>&1
    rc=$?
    echo "$(date '+%m-%d %H:%M:%S') trial $name ended (exit $rc)"
    if [ $rc -ne 0 ] || ! tail -1 "$out/train.log" | grep -q '^DONE$'; then
        echo "TRIAL FAILED: $name; the queue is not started"; exit 1
    fi
    sleep 20
done <<'TRIALS'
b3_auxpart --model b3 --aux-target part
b3_auxscore --model b3 --aux-target score
b1_inst_auxpart --model b1_inst --aux-target part
b3_ctx --model b3 --part-context real
b3_ctxshuf --model b3 --part-context shuffled
b1_inst_ctx --model b1_inst --part-context real
TRIALS
echo "$(date '+%m-%d %H:%M:%S') all six trials ended with DONE; starting the queue"
exec bash $C/run_queue.sh $C/attr9_runs.txt "0:1000" "1:1000" "2:1000" "3:1000" "4:1000" "5:1000" "6:1000" "7:1000"
