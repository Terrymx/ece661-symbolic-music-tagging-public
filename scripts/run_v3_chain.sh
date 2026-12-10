#!/usr/bin/env bash
# v3: masked-note pretraining -> learning-rate pilot -> main sweep -> label-efficiency sweep.
# Usage (on the server, from the project root):
#     nohup setsid bash code_v3/run_v3_chain.sh > runs/v3_chain.log 2>&1 &
# Every step waits for a free GPU from $GPUS ("<index>:<MiB threshold>" pairs) and is
# skipped if its output is already complete, so the script can simply be started again.
set -u
PY=/path/to/envs/ece661-project/bin/python
CODE=${CODE:-code_v3}
GPUS=${GPUS:-"0:2000 5:1000 7:1000"}
PRE=${PRE:-runs/v3_pretrain}
PRE_EPOCHS=${PRE_EPOCHS:-40}
PILOT=${PILOT:-runs/v3_pilot}
LRS=${LRS:-"3e-4 1e-4"}
MAIN=${MAIN:-runs/v3_sweep_main}
LABELEFF=${LABELEFF:-runs/v3_sweep_labeleff}

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
finished() { [ -f "$1" ] && [ "$(tail -n 1 "$1")" = DONE ]; }
wait_gpu() {   # prints the index of a GPU whose memory in use is below its threshold
    while true; do
        for spec in $GPUS; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${spec%%:*}")
            if [ "$used" -lt "${spec##*:}" ]; then echo "${spec%%:*}"; return; fi
        done
        sleep 120
    done
}

# 1. pretraining
if ! finished "$PRE/train.log"; then
    mkdir -p "$PRE"
    gpu=$(wait_gpu)
    log "pretraining on gpu $gpu ($PRE_EPOCHS epochs)"
    CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$CODE/pretrain_mlm.py" --data data/pretrain \
        --out "$PRE" --epochs "$PRE_EPOCHS" > "$PRE/train.log" 2>&1
    log "pretraining ended (exit $?)"
fi
finished "$PRE/train.log" || { log "pretraining did not finish, stopping"; exit 1; }

# 2. fine-tuning learning rate: B3, seed 0, chosen on VALIDATION only
for lr in $LRS; do
    run="$PILOT/b3_lr$lr"
    if ! finished "$run/train.log"; then
        mkdir -p "$run"
        gpu=$(wait_gpu)
        log "pilot lr=$lr on gpu $gpu"
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$CODE/train_neural.py" --model b3 --seed 0 \
            --lr "$lr" --init "$PRE/pretrain.pt" --out "$run" > "$run/train.log" 2>&1
        log "pilot lr=$lr ended (exit $?)"
    fi
    finished "$run/train.log" || { log "pilot lr=$lr did not finish, stopping"; exit 1; }
done
LR=$("$PY" -I - "$PILOT" $LRS <<'EOF'
import json, sys
pilot, lrs = sys.argv[1], sys.argv[2:]
score = {}
for lr in lrs:
    best = json.load(open(f"{pilot}/b3_lr{lr}/metrics.json"))["best"]
    score[lr] = sum(best[t]["val_macro_ap"] for t in ("inst", "genre")) / 2
    print(f"lr {lr}: val macro-AP inst {best['inst']['val_macro_ap']:.4f} "
          f"genre {best['genre']['val_macro_ap']:.4f} mean {score[lr]:.4f}", file=sys.stderr)
print(max(lrs, key=score.get))
EOF
)
[ -n "$LR" ] || { log "could not choose a learning rate, stopping"; exit 1; }
echo "$LR" > "$PILOT/chosen_lr.txt"
log "chosen fine-tuning learning rate: $LR"

# 3. the two sweeps, all models initialised from the pretrained encoder
export CODE EXTRA="--init $PRE/pretrain.pt --lr $LR"
mkdir -p "$MAIN" "$LABELEFF"
log "main sweep"
OUT=$MAIN bash "$CODE/run_sweep.sh" $GPUS >> "$MAIN/launcher.log" 2>&1
log "label-efficiency sweep"
OUT=$LABELEFF bash "$CODE/run_labeleff.sh" $GPUS >> "$LABELEFF/launcher.log" 2>&1
log "V3 ALL FINISHED"
