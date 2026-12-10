#!/usr/bin/env bash
# Ninth round: 9h first, then 9b and 9c. Replaces run_attr9_chain.sh (which never got a GPU).
# Usage (on the server, from the project root):
#     nohup setsid bash code_v25/run_attr9h_chain.sh > runs/v17_attr9h.log 2>&1 &
# 1. Short trials of the nine configurations (trial9h_runs.txt; log runs/v17_attr9h_trials.log), run by
#    run_queue.sh, so each waits for a GPU with less than 1000 MiB in use, looked up right before its start.
# 2. One queue: the 36 runs of 9h (attr9h_runs.txt) if its three trials ended with DONE, then the 72 runs
#    of 9b / 9c (code_v24/attr9_runs.txt, unchanged) if their six trials did. A group whose trials did not
#    all pass is not queued. One worker per GPU, each waiting for its GPU to be free.
set -u
C=code_v25
S=runs/v16_check
G=("0:1000" "1:1000" "2:1000" "3:1000" "4:1000" "5:1000" "6:1000" "7:1000")
LIST=runs/v17_attr9h.list

bash $C/run_queue.sh $C/trial9h_runs.txt "${G[@]}" > runs/v17_attr9h_trials.log 2>&1
passed() {
    tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$' || return 1
    grep -q -i -e Traceback -e "out of memory" "$1/train.log" && return 1
    ! grep -e '^epoch ' -e 'gradient norm' "$1/train.log" | grep -q -i -w -e nan -e inf   # a loss or a norm that is not a number
}
h=1; for n in b3_sepopt b3_shufgenre b1_inst_enc06; do passed $S/trial9h_$n || { echo "TRIAL FAILED: trial9h_$n"; h=0; }; done
o=1; for n in b3_auxpart b3_auxscore b1_inst_auxpart b3_ctx b3_ctxshuf b1_inst_ctx; do passed $S/trial9_$n || { echo "TRIAL FAILED: trial9_$n"; o=0; }; done
: > $LIST
[ $h = 1 ] && grep -v -e '^#' -e '^$' $C/attr9h_runs.txt >> $LIST
[ $o = 1 ] && grep -v -e '^#' -e '^$' code_v24/attr9_runs.txt >> $LIST
echo "$(date '+%m-%d %H:%M:%S') TRIALS ENDED: 9h passed=$h, 9b/9c passed=$o; $(wc -l < $LIST) runs queued"
[ -s $LIST ] || { echo "NOTHING QUEUED"; exit 1; }
exec bash $C/run_queue.sh $LIST "${G[@]}"
