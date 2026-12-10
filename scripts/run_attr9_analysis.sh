#!/usr/bin/env bash
# Analysis of the ninth round for the report (attr9_runs.txt), chain by chain.
# Usage (on the server, from the project root; CPU only):
#     nohup bash code_v24/run_attr9_analysis.sh > runs/diagnostics/attr9/analysis.log 2>&1 &
# A chain (9b: the auxiliary target, 9c: the part context; 36 runs each) is analysed only if all its
# runs passed: last line DONE, 20 epoch lines, a metrics.json, no Traceback or out-of-memory line.
# A chain that is not complete is not read at all. Writes, under runs/diagnostics/attr9/:
#     crossfit_attr9.{md,json}   the tests of the complete chains (crossfit_attr9_tests.py)
#     probe/f<r>/*.json          the measurements of 9a on the new encoders (note_probe.py; the check
#                                that the intervention changed what it was meant to change)
#     note_probe.{md,json}       the report of 9a again, now with the new encoders
# The last line of the log is "ATTR9 ANALYSED: families <...>".
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v24
D=runs/diagnostics/attr9
mkdir -p $D/logs

passed() {
    tail -1 "$1/train.log" 2>/dev/null | grep -q '^DONE$' || return 1
    grep -q -i -e Traceback -e "out of memory" "$1/train.log" && return 1
    [ -s "$1/metrics.json" ] && [ "$(grep -c '^epoch ' "$1/train.log")" = 20 ]
}
fam=""
for f in 9b 9c; do
    if [ $f = 9b ]; then key=_aux; else key=_ctx; fi
    n=0; bad=0
    while IFS='|' read -r out _ _; do
        n=$((n + 1)); passed "$out" || { bad=$((bad + 1)); echo "not passed: $out"; }
    done < <(grep -v -e '^#' -e '^$' $C/attr9_runs.txt | grep -- "$key")
    echo "$f: $((n - bad)) of $n runs passed"
    [ $n -eq 36 ] && [ $bad -eq 0 ] && fam="$fam $f"
done
for r in 2 3 4 5 6 7; do for m in b1_inst b1_genre b3; do for s in 0 1; do
    passed "runs/v12_xfit/f$r/${m}_s$s" || { echo "STOP: earlier run not finished: runs/v12_xfit/f$r/${m}_s$s"; exit 1; }
done; done; done
if [ -z "$fam" ]; then echo "STOP: no chain is complete"; exit 1; fi

$PY -I $C/crossfit_attr9_tests.py runs $D/crossfit_attr9 --families $fam > $D/crossfit_attr9.log 2>&1 || echo "FAILED: crossfit_attr9_tests.py"

export CUDA_VISIBLE_DEVICES=""
for r in 2 3 4 5 6 7; do
    args=""
    for f in $fam; do
        if [ $f = 9b ]; then models="b3_auxpart b3_auxscore b1_inst_auxpart"; else models="b3_ctx b3_ctxshuf b1_inst_ctx"; fi
        for m in $models; do for s in 0 1; do args="$args ${m}_s$s=runs/v16_attr9/f$r/${m}_s$s/best.pt"; done; done
    done
    nice -n 10 $PY -I $C/note_probe.py extract data/processed $D/probe --set f$r --threads "${THREADS:-6}" --runs $args > $D/logs/f${r}_new.log 2>&1 &
done
wait
for r in 2 3 4 5 6 7; do tail -1 $D/logs/f${r}_new.log | grep -q 'DONE$' || echo "FAILED: note_probe on fold $r"; done
$PY -I $C/note_probe.py report $D/probe $D/note_probe > $D/note_probe.log 2>&1 || echo "FAILED: note_probe report"
echo "$(date '+%m-%d %H:%M:%S') ATTR9 ANALYSED: families$fam"
