#!/usr/bin/env bash
# Ninth round, 9i: two short trials, then the 24 runs of attr9i_runs.txt, then the analysis (CPU).
# The GPUs may be shared with the job of a user named in OTHERS_OK (decided by the user on 12-10 for the
# one job that has held all eight GPUs since 12-09); see run_queue_shared.sh: one run of ours per GPU,
# each with a hard memory limit, room left free, and no GPU that carries anybody else's process.
# Usage (on the server, from the project root):
#     OTHERS_OK="<user>" nohup setsid bash code_v26/run_attr9i_chain.sh > runs/v18_attr9i.log 2>&1 &
set -u
C=code_v26
S=runs/v18_check
D=runs/diagnostics/attr9
export LIMIT=${LIMIT:-8500}     # MiB of GPU memory one run of ours may use
export OTHERS_OK=${OTHERS_OK:-}
T=${T:-13800}                   # a GPU with less than this in use takes one run: 24576 - (8500 + 800 + 1500)
G=("0:$T" "1:$T" "2:$T" "3:$T" "4:$T" "5:$T" "6:$T" "7:$T")

bash $C/run_queue_shared.sh $C/trial9i_runs.txt "${G[@]}" > runs/v18_attr9i_trials.log 2>&1
passed() {
    tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$' || return 1
    grep -q -i -e Traceback -e "out of memory" "$1/train.log" && return 1
    [ -s "$1/grad_gram.npz" ] || return 1
    ! grep '^epoch ' "$1/train.log" | grep -q -i -w -e nan -e inf   # a loss that is not a number
}
REST="soundtrack, folk, rock, pop, electronic, jazz, rbfunksoul, worldmusic, religiousmusic"
ok=1
for n in b3_genrecl b3_genrenocl; do passed $S/trial9i_$n || { echo "TRIAL FAILED: trial9i_$n"; ok=0; }; done
grep -q -x "genre loss on classical; not on $REST" $S/trial9i_b3_genrecl/train.log || { echo "TRIAL FAILED: columns of b3_genrecl"; ok=0; }
grep -q -x "genre loss on $REST; not on classical" $S/trial9i_b3_genrenocl/train.log || { echo "TRIAL FAILED: columns of b3_genrenocl"; ok=0; }
[ $ok = 1 ] || { echo "$(date '+%m-%d %H:%M:%S') STOP: trials failed, nothing queued"; exit 1; }
echo "$(date '+%m-%d %H:%M:%S') TRIALS PASSED; $(grep -c -v -e '^#' -e '^$' $C/attr9i_runs.txt) runs queued"
bash $C/run_queue_shared.sh $C/attr9i_runs.txt "${G[@]}"
echo "$(date '+%m-%d %H:%M:%S') QUEUE ENDED; analysis"
bash $C/run_attr9i_analysis.sh > $D/analysis9i.log 2>&1
echo "$(date '+%m-%d %H:%M:%S') CHAIN ENDED: $(tail -1 $D/analysis9i.log)"
