#!/usr/bin/env bash
# feat1 from start to end: checks on a GPU, the two runs of the second pretraining stage, the
# downstream queue (feat_runs.txt), the analysis. Usage (on the server, from the project root):
#     WAIT_FOR="runs/v11_seq.log:QUEUE FINISHED" nohup setsid bash code_feat1/run_feat_chain.sh > runs/f1_chain.log 2>&1 &
# WAIT_FOR="<file>:<text>" delays the start until <text> appears in <file> (to queue behind another sweep).
# A card is used only if less than 1000 MiB of its memory is in use at that moment (nobody's job on it).
# The gates were written down before any run (PROJECT_LOG, section 10); the chain stops with a line
# "ABORT: ..." when one of them fails, and it never starts anything again by itself:
#   (a) "epoch 0" of both pretraining runs reproduces the masked-note validation loss of the v3
#       checkpoint, 1.2537, within 0.0005;
#   (b) after the contrastive run, the other excerpt of a held-out score is the nearest candidate in
#       at least 20% of the cases.
# The last line of the log is "CHAIN FINISHED" when everything ran.
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_feat1
V3=runs/v3_pretrain/pretrain.pt
CON=runs/f1_pretrain_con
CTL=runs/f1_pretrain_ctl
say() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
stop() { say "ABORT: $*"; exit 1; }

[ -e $CON ] || [ -e $CTL ] || [ -e runs/f1_feat ] && stop "outputs of an earlier start exist; nothing started"
if [ -n "${WAIT_FOR:-}" ]; then
    until grep -q "${WAIT_FOR#*:}" "${WAIT_FOR%%:*}" 2>/dev/null; do sleep 60; done
    say "found '${WAIT_FOR#*:}' in ${WAIT_FOR%%:*}"
    sleep 30
fi

free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}'; }
two_free() {   # sets G to the free cards, waits until there are two
    while true; do
        mapfile -t G < <(free_gpus)
        [ ${#G[@]} -ge 2 ] && return
        sleep 120
    done
}

two_free
say "free cards: ${G[*]}; checks on card ${G[0]}"
CUDA_VISIBLE_DEVICES=${G[0]} $PY -I $C/check_views.py data/pretrain $V3 --cuda > runs/f1_check.log 2>&1
grep -q "ALL CHECKS PASSED" runs/f1_check.log || stop "check_views.py failed, see runs/f1_check.log"
say "$(grep '^cuda ok' runs/f1_check.log)"

two_free
say "pretraining: con on card ${G[0]}, ctl on card ${G[1]}"
CUDA_VISIBLE_DEVICES=${G[0]} nice -n 5 $PY -I $C/pretrain_views.py --init $V3 --out $CON > $CON.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=${G[1]} nice -n 5 $PY -I $C/pretrain_views.py --init $V3 --con-weight 0 --out $CTL > $CTL.log 2>&1 &
P2=$!

# gate (a)
for _ in $(seq 1 90); do
    [ "$(cat $CON.log $CTL.log 2>/dev/null | grep -c '^epoch  0')" -ge 2 ] && break
    kill -0 $P1 2>/dev/null && kill -0 $P2 2>/dev/null || break
    sleep 10
done
for f in $CON.log $CTL.log; do
    v=$(grep -m1 '^epoch  0' $f | sed -n 's/.*val loss \([0-9.]*\).*/\1/p')
    ok=$(awk -v v="${v:-9}" 'BEGIN { d = v - 1.2537; if (d < 0) d = -d; print (d <= 0.0005) ? 1 : 0 }')
    say "gate (a) $f: epoch 0 val loss ${v:-missing}"
    if [ "$ok" != 1 ]; then kill $P1 $P2 2>/dev/null; stop "gate (a) failed for $f"; fi
done

wait $P1; e1=$?
wait $P2; e2=$?
say "pretraining ended: con exit $e1, ctl exit $e2"
[ $e1 -eq 0 ] && [ $e2 -eq 0 ] && [ "$(tail -1 $CON.log)" = DONE ] && [ "$(tail -1 $CTL.log)" = DONE ] || stop "a pretraining run did not finish"

# gate (b)
hit=$($PY -I -c "import json; print(json.load(open('$CON/metrics.json'))['epochs'][-1]['val_views']['hit'])")
say "gate (b): other excerpt nearest in $hit of the held-out cases (con, last epoch)"
[ "$(awk -v h="$hit" 'BEGIN { print (h >= 0.20) ? 1 : 0 }')" = 1 ] || stop "gate (b) failed"

say "queue: $C/feat_runs.txt"
bash $C/run_queue.sh $C/feat_runs.txt "0:1000" "1:1000" "2:1000" "3:1000" "4:1000" "5:1000" "6:1000" "7:1000" > runs/f1_feat.log 2>&1
say "queue ended: $(grep -c ' end ' runs/f1_feat.log) runs, $(grep ' end ' runs/f1_feat.log | grep -vc 'exit 0') with a non-zero exit"

mkdir -p runs/diagnostics/feat
bash $C/run_feat_analysis.sh > runs/diagnostics/feat/analysis.log 2>&1
say "$(tail -1 runs/diagnostics/feat/analysis.log)"
say "CHAIN FINISHED"
