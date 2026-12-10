#!/usr/bin/env bash
# Second version of run_hold.sh: keeps the GPUs that the runs of the seventh round and of the chains
# added to it (7b, 7c, 7d) already use. It runs next to the queues of run_queue.sh and claims runs
# the same way (by creating the run folder), so no run is started twice. Only one of run_hold.sh /
# run_hold2.sh may run at a time.
#
# Hand-over (as in run_hold.sh): when the only one of these runs on a GPU has finished LEAD of its
# 20 epochs, the next unclaimed run is started on the same GPU, so that the GPU is never empty.
#
# New here:
#   - a third list (xfit_more_runs.txt) and one fixed order of all runs:
#       the first three blocks of xfit_runs.txt (48 runs);
#       alternately xfit_b4s_runs.txt and the next two blocks of xfit_runs.txt (runs 49-66);
#       rotation 1 of xfit_runs.txt (runs 67-77), which decides nothing but is part of that list,
#       so that the seventh round and its supplement can be analysed as soon as they are complete;
#       xfit_more_runs.txt;
#   - our runs are counted from the process table (GPU from the environment of the process, run
#     folder from its command line), so a run that has just been started and has no GPU memory
#     yet is counted too.
#
# What it never does: it starts nothing on a GPU that has a process of another user, or any
# process of ours that is not one of these runs, or two of these runs already, or less than
# FREE_MIB free memory; it keeps at most HOLD_MAX GPUs this way (default 4, half of the server);
# it does not take empty GPUs (the queues do that); it never stops or signals any process.
#
# Usage (on the server, from the project root):
#     HOLD_MAX=4 nohup setsid bash code_v21/run_hold2.sh > runs/xfit_hold2.log 2>&1 < /dev/null &
#     DRY=1 bash code_v21/run_hold2.sh     # one pass: prints the GPUs and what it would start, starts nothing
# The log has the same "start" / "end ... (exit N)" lines as run_queue.sh; the last line is "HOLD FINISHED".
set -u
PY=/path/to/envs/ece661-project/bin/python
HOLD_MAX=${HOLD_MAX:-4}; POLL=${POLL:-20}; LEAD=${LEAD:-17}; FREE_MIB=${FREE_MIB:-12000}; DRY=${DRY:-0}
ME=$(id -un)
mapfile -t A < <(grep -v -e '^#' -e '^$' code_v18/xfit_runs.txt)
mapfile -t B < <(grep -v -e '^#' -e '^$' code_v19/xfit_b4s_runs.txt)
mapfile -t C < <(grep -v -e '^#' -e '^$' code_v21/xfit_more_runs.txt)
[ "${#A[@]}" -eq 77 ] && [ "${#B[@]}" -eq 24 ] && [ "${#C[@]}" -eq 60 ] || { echo "unexpected list sizes"; exit 1; }
[[ "${A[47]}" == runs/v12_xfit/f7/b3_gs03_s0\|* ]] && [[ "${A[65]}" == runs/v12_xfit/f7/b4_s1\|* ]] && [[ "${A[66]}" == runs/v12_xfit/f1/* ]] \
    || { echo "xfit_runs.txt is not in the expected order"; exit 1; }
ORDER=("${A[@]:0:48}")
i=0; j=48
while [ $i -lt 24 ] || [ $j -lt 66 ]; do
    [ $i -lt 24 ] && { ORDER+=("${B[$i]}"); i=$((i + 1)); }
    [ $j -lt 66 ] && { ORDER+=("${A[$j]}"); j=$((j + 1)); }
done
ORDER+=("${A[@]:66}" "${C[@]}")
declare -A handed=()

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

claim() {    # claims the first unclaimed run of ORDER and prints its line
    local r
    for r in "${ORDER[@]}"; do
        if [ "$DRY" = 1 ]; then
            [ -d "${r%%|*}" ] || { echo "$r"; return 0; }
        elif mkdir -p "$(dirname "${r%%|*}")" && mkdir "${r%%|*}" 2>/dev/null; then
            echo "$r"; return 0
        fi
    done
    return 1
}

start() {    # $1: GPU, $2: note for the log. Starts the next run there; returns 1 if no run is left.
    local run
    run=$(claim) || return 1
    local out=${run%%|*} rest=${run#*|}
    local code=${rest%%|*} args=${rest#*|}
    if [ "$DRY" = 1 ]; then log "would start $out on gpu $1 ($2)"; return 0; fi
    log "start $out on gpu $1 ($2)"
    ( CUDA_VISIBLE_DEVICES=$1 nice -n 5 "$PY" -I "$code/train_neural.py" $args --out "$out" > "$out/train.log" 2>&1
      rc=$?   # stored first: inside the echo below, $? would be the exit code of date
      echo "$(date '+%m-%d %H:%M:%S') end   $out (exit $rc)" ) &
    return 0
}

scan() {     # per GPU index: free[g] MiB, ours[g] number of these runs, dirs[g] the folder of one, other[g] other GPU processes
    local g uuid used total pid cmd out mine=" "
    declare -gA uuid2g=() free=() ours=() dirs=() other=()
    while IFS=', ' read -r g uuid used total; do
        uuid2g[$uuid]=$g; free[$g]=$((total - used)); ours[$g]=0; other[$g]=0; dirs[$g]=""
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits)
    for pid in $(pgrep -u "$ME" -f 'train_neural\.py'); do
        cmd=$( { tr '\0' ' ' < "/proc/$pid/cmdline"; } 2>/dev/null )
        out=$(sed -n 's/.*train_neural\.py .*--out \(runs\/v1[0-9]_xfit[^ ]*\).*/\1/p' <<< "$cmd")
        [ -n "$out" ] || continue
        g=$( { tr '\0' '\n' < "/proc/$pid/environ"; } 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' )
        [ -n "${free[${g:-x}]:-}" ] || continue
        ours[$g]=$((ours[$g] + 1)); dirs[$g]=$out; mine="$mine$pid "
    done
    while IFS=', ' read -r uuid pid; do
        g=${uuid2g[${uuid:-x}]:-}
        [ -z "$g" ] && continue
        [[ "$mine" == *" $pid "* ]] || other[$g]=$((other[$g] + 1))
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
}

log "hold2: hand-over on at most $HOLD_MAX GPUs after $LEAD epochs; ${#ORDER[@]} runs in the order; a pass every ${POLL}s"
while true; do
    left=0
    for r in "${ORDER[@]}"; do [ -d "${r%%|*}" ] || left=$((left + 1)); done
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
    [ "$DRY" = 1 ] && { log "dry pass finished: $left runs unclaimed, $kept GPUs hold only these runs; next in the order: $(claim | cut -d'|' -f1)"; exit 0; }
    sleep "$POLL"
done
wait
log "HOLD FINISHED"
