#!/usr/bin/env bash
# Runs a few listed train_neural.py runs again, each ALONE on a GPU that is empty when it starts.
# Meant for runs that died for a procedural reason before producing any result (out of memory at
# start-up) and that the user agreed to repeat; it never touches a run that finished.
# Usage (on the server, from the project root):
#     nohup setsid bash code_v22/run_rerun.sh <list file> <tag> > <log> 2>&1 &
# The list file has one run per line, copied unchanged from the original list:
#     <output folder>|<code folder>|<train_neural.py arguments>
# Before anything is changed, every listed run is checked: its folder must exist, must hold no
# metrics.json, its train.log must not end with DONE, it must not be running, and <folder>.<tag>
# must not exist. If one check fails nothing is started.
# Then, for each run: the folder of the failed attempt is renamed to <folder>.<tag> and kept, and
# the run starts on a GPU that has less than EMPTY_MIB in use, has no compute process on it and
# is not in use by this script. One run per GPU; nothing else is started next to it.
# The exit code is stored before it is printed. (The other launchers print "$(date ...) ... $?",
# where $? is taken after the date command has run, so they always print 0.)
# DRY=1 prints what would be done and changes nothing. Stops nothing and signals nothing.
# Last line: RERUN FINISHED.
set -u
PY=${PY:-/path/to/envs/ece661-project/bin/python}
LIST=$1; TAG=$2
EMPTY_MIB=${EMPTY_MIB:-1000}; POLL=${POLL:-30}; DRY=${DRY:-0}
ME=$(id -un)
mapfile -t RUNS < <(grep -v -e '^#' -e '^$' "$LIST")
LOCK=$(mktemp -d)

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

empty_gpu() {   # prints the index of one GPU this script may use now, or nothing
    local busy idx uuid used
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
    while IFS=, read -r idx uuid used; do
        idx=${idx// /}; uuid=${uuid// /}; used=${used// /}
        [ -e "$LOCK/$idx" ] && continue
        [ "$used" -lt "$EMPTY_MIB" ] || continue
        grep -qxF "$uuid" <<< "$busy" && continue
        echo "$idx"; return
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
}

log "${#RUNS[@]} runs listed in $LIST (tag $TAG)"
for r in "${RUNS[@]}"; do
    out=${r%%|*}
    [ -d "$out" ] || { log "ABORT: $out does not exist; nothing changed"; exit 1; }
    [ -e "$out.$TAG" ] && { log "ABORT: $out.$TAG exists already; nothing changed"; exit 1; }
    [ -e "$out/metrics.json" ] && { log "ABORT: $out holds a metrics.json; nothing changed"; exit 1; }
    if [ -f "$out/train.log" ] && tail -n 1 "$out/train.log" | grep -qx DONE; then
        log "ABORT: $out finished; nothing changed"; exit 1
    fi
    if pgrep -u "$ME" -f "train_neural\.py.* --out $out\$" > /dev/null; then
        log "ABORT: $out is running; nothing changed"; exit 1
    fi
done

for r in "${RUNS[@]}"; do
    out=${r%%|*}; rest=${r#*|}
    code=${rest%%|*}; args=${rest#*|}
    while true; do
        gpu=$(empty_gpu)
        [ -n "$gpu" ] && break
        sleep "$POLL"
    done
    : > "$LOCK/$gpu"
    if [ "$DRY" = 1 ]; then
        log "DRY: would rename $out to $out.$TAG and start it alone on gpu $gpu: $code/train_neural.py $args"
        continue
    fi
    if ! { mv "$out" "$out.$TAG" && mkdir "$out"; }; then
        log "ABORT: could not set up $out"; exit 1
    fi
    log "start $out on gpu $gpu (alone; the failed attempt is kept in $out.$TAG)"
    (
        CUDA_VISIBLE_DEVICES=$gpu nice -n 5 "$PY" -I "$code/train_neural.py" $args --out "$out" > "$out/train.log" 2>&1
        rc=$?
        log "end   $out (exit $rc)"
        rm -f "$LOCK/$gpu"
    ) &
    sleep "$POLL"
done
wait
rm -rf "$LOCK"
log "RERUN FINISHED"
