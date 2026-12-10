#!/usr/bin/env bash
# Keeps the GPUs that the runs of the seventh round (xfit_runs.txt) and of its supplement
# (xfit_b4s_runs.txt) already use. It runs next to their queues and claims runs the same way
# (by creating the run folder), so no run is started twice.
#
# Why: run_queue.sh starts a run only on an empty GPU and leaves the GPU empty for about a minute
# between two runs. On a busy server another user's queue takes the GPU in that minute, and ours
# then waits for hours. Nothing of ours was ever stopped; the GPUs were lost between runs.
#
# What it does (hand-over): when the only process on a GPU is one of these runs and it has
# finished LEAD of its 20 epochs, the next unclaimed run is started on the same GPU, so that the
# GPU is never empty. The two runs share the GPU for the last epochs of the first one.
#
# What it never does: it starts nothing on a GPU that has a process of another user, or any
# process of ours that is not one of these runs, or two of these runs already, or less than
# FREE_MIB free memory; it keeps at most HOLD_MAX GPUs this way (default 4, half of the server);
# it does not take empty GPUs (the queues do that, slowly, which avoids starting at the same
# moment as somebody else); it never stops or signals any process.
#
# Order of the runs: xfit_runs.txt from the top; once its first three blocks are claimed (the
# folder runs/v12_xfit/f7/b3_gs03_s0 exists), alternately xfit_b4s_runs.txt and xfit_runs.txt.
#
# Usage (on the server, from the project root):
#     HOLD_MAX=4 nohup setsid bash code_v20/run_hold.sh > runs/xfit_hold.log 2>&1 < /dev/null &
#     DRY=1 bash code_v20/run_hold.sh      # one pass: prints the GPUs and what it would start, starts nothing
# The log has the same "start" / "end ... (exit N)" lines as run_queue.sh; the last line is "HOLD FINISHED".
set -u
PY=/path/to/envs/ece661-project/bin/python
LIST_A=code_v18/xfit_runs.txt
LIST_B=code_v19/xfit_b4s_runs.txt
GATE=runs/v12_xfit/f7/b3_gs03_s0
HOLD_MAX=${HOLD_MAX:-4}; POLL=${POLL:-20}; LEAD=${LEAD:-17}; FREE_MIB=${FREE_MIB:-12000}; DRY=${DRY:-0}
ME=$(id -un)
mapfile -t RUNS_A < <(grep -v -e '^#' -e '^$' "$LIST_A")
mapfile -t RUNS_B < <(grep -v -e '^#' -e '^$' "$LIST_B")
turn=B
declare -A handed=()

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

claim() {    # $1: A or B. Claims the first unclaimed run of that list and prints its line.
    local r
    local -n runs=RUNS_$1
    for r in "${runs[@]}"; do
        if [ "$DRY" = 1 ]; then
            [ -d "${r%%|*}" ] || { echo "$r"; return 0; }
        elif mkdir -p "$(dirname "${r%%|*}")" && mkdir "${r%%|*}" 2>/dev/null; then
            echo "$r"; return 0
        fi
    done
    return 1
}

start() {    # $1: GPU, $2: note for the log. Starts the next run there; returns 1 if no run is left.
    local run="" l order="A"
    if [ -d "$GATE" ]; then
        [ "$turn" = A ] && order="A B" || order="B A"
        [ "$turn" = A ] && turn=B || turn=A
    fi
    for l in $order; do run=$(claim "$l") && break; done
    [ -z "$run" ] && return 1
    local out=${run%%|*} rest=${run#*|}
    local code=${rest%%|*} args=${rest#*|}
    if [ "$DRY" = 1 ]; then log "would start $out on gpu $1 ($2)"; return 0; fi
    log "start $out on gpu $1 ($2)"
    ( CUDA_VISIBLE_DEVICES=$1 nice -n 5 "$PY" -I "$code/train_neural.py" $args --out "$out" > "$out/train.log" 2>&1
      rc=$?   # stored first: inside the echo below, $? would be the exit code of date
      echo "$(date '+%m-%d %H:%M:%S') end   $out (exit $rc)" ) &
    return 0
}

scan() {     # per GPU index: free[g] MiB, ours[g] number of these runs, dirs[g] the folder of one, other[g] other processes
    local g uuid used total pid user cmd out
    declare -gA uuid2g=() free=() ours=() dirs=() other=()
    while IFS=', ' read -r g uuid used total; do
        uuid2g[$uuid]=$g; free[$g]=$((total - used)); ours[$g]=0; other[$g]=0; dirs[$g]=""
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits)
    while IFS=', ' read -r uuid pid; do
        g=${uuid2g[${uuid:-x}]:-}
        [ -z "$g" ] && continue
        user=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
        cmd=$( { tr '\0' ' ' < "/proc/$pid/cmdline"; } 2>/dev/null )
        out=$(sed -n 's/.*train_neural\.py .*--out \(runs\/v1[23]_xfit[^ ]*\).*/\1/p' <<< "$cmd")
        if [ "$user" = "$ME" ] && [ -n "$out" ]; then ours[$g]=$((ours[$g] + 1)); dirs[$g]=$out
        else other[$g]=$((other[$g] + 1)); fi
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
}

log "hold: hand-over on at most $HOLD_MAX GPUs after $LEAD epochs; ${#RUNS_A[@]} + ${#RUNS_B[@]} runs listed; a pass every ${POLL}s"
while true; do
    left=0
    for r in "${RUNS_A[@]}" "${RUNS_B[@]}"; do [ -d "${r%%|*}" ] || left=$((left + 1)); done
    [ "$left" -eq 0 ] && break
    scan
    kept=0
    for g in $(printf '%s\n' "${!free[@]}" | sort -n); do
        [ "$DRY" = 1 ] && log "gpu $g: these runs ${ours[$g]}, other processes ${other[$g]}, free ${free[$g]} MiB ${dirs[$g]}"
        [ "${ours[$g]}" -ge 1 ] && [ "${other[$g]}" -eq 0 ] || continue      # a GPU that holds only these runs
        kept=$((kept + 1))
        [ "$kept" -le "$HOLD_MAX" ] || continue
        [ "${ours[$g]}" -eq 1 ] || continue
        out=${dirs[$g]}
        [ -z "${handed[$out]:-}" ] || continue
        n=$(grep -c '^epoch ' "$out/train.log" 2>/dev/null)
        [ "$DRY" = 1 ] && log "gpu $g: $out has finished ${n:-0} epochs"
        if [ "${n:-0}" -ge "$LEAD" ] && [ "${free[$g]}" -ge "$FREE_MIB" ]; then
            start "$g" "hand-over from $out after $n epochs; $left runs were unclaimed" && handed[$out]=1
        fi
    done
    [ "$DRY" = 1 ] && { log "dry pass finished: $left runs unclaimed, $kept GPUs hold only these runs"; exit 0; }
    sleep "$POLL"
done
wait
log "HOLD FINISHED"
