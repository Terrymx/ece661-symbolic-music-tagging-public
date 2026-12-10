#!/usr/bin/env bash
# Ninth round on shared GPUs: the same chain as run_attr9h_chain.sh (trials, then 9h, then 9b and 9c),
# but the runs may sit next to another user's job (decided by the user on 12-10, after all eight GPUs
# had been held by one other user for more than a day). Protection for the other job, see
# run_queue_shared.sh: one run of ours per GPU, each with a hard memory limit, and room left free.
# Usage (on the server, from the project root):
#     nohup setsid bash code_v25/run_attr9h_chain_shared.sh > runs/v17_attr9h.log 2>&1 &
set -u
C=code_v25
S=runs/v16_check
export LIMIT=${LIMIT:-8500}     # MiB of GPU memory one run of ours may use
T=${T:-13800}                   # a GPU with less than this in use takes one run: 24576 - (8500 + 800 + 1500)
G=("0:$T" "1:$T" "2:$T" "3:$T" "4:$T" "5:$T" "6:$T" "7:$T")
LIST=runs/v17_attr9h.list

bash $C/run_queue_shared.sh $C/trial9h_runs.txt "${G[@]}" > runs/v17_attr9h_trials.log 2>&1
passed() {
    tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$' || return 1
    grep -q -i -e Traceback -e "out of memory" "$1/train.log" && return 1
    ! grep -e '^epoch ' -e 'gradient norm' "$1/train.log" | grep -q -i -w -e nan -e inf   # a loss or a norm that is not a number
}
h=1; for n in b3_sepopt b3_shufgenre b1_inst_enc06; do passed $S/trial9h_$n || { echo "TRIAL FAILED: trial9h_$n"; h=0; }; done
o=1; for n in b3_auxpart b3_auxscore b1_inst_auxpart b3_ctx b3_ctxshuf b1_inst_ctx; do passed $S/trial9_$n || { echo "TRIAL FAILED: trial9_$n"; o=0; }; done
: > $LIST.new
[ $h = 1 ] && grep -v -e '^#' -e '^$' $C/attr9h_runs.txt >> $LIST.new
[ $o = 1 ] && grep -v -e '^#' -e '^$' code_v24/attr9_runs.txt >> $LIST.new
mv $LIST.new $LIST
echo "$(date '+%m-%d %H:%M:%S') TRIALS ENDED: 9h passed=$h, 9b/9c passed=$o; $(wc -l < $LIST) runs queued"
[ -s $LIST ] || { echo "NOTHING QUEUED"; exit 1; }
exec bash $C/run_queue_shared.sh $LIST "${G[@]}"
