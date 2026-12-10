#!/usr/bin/env bash
# Ninth round, 9a: the note-level measurements of note_probe.py on encoders that already exist.
# Usage (on the server, from the project root; CPU only, no GPU is touched):
#     mkdir -p runs/diagnostics/attr9
#     nohup setsid bash code_v24/run_note_probe.sh > runs/diagnostics/attr9/note_probe_run.log 2>&1 &
# Ten processes, THREADS threads each (default 5), at low priority:
#     stored split, 5 seeds each: b1_inst, b1_genre, b2, b3 (runs/v2_sweep_main), B3 with the genre
#         gradient x 0 on the encoder (runs/v6_attr_nopre), x 0.1, x 0.3, x 3 (runs/v8_dose_nopre),
#         and the untrained encoder
#     new folds 2-7: b1_inst and b3 with seeds 0 and 1 (runs/v12_xfit), B3 with the genre gradient
#         x 0 with seed 0 (runs/v14_xfit_more), the untrained encoder of seed 0
# Then the report: runs/diagnostics/attr9/note_probe.{md,json}. An encoder whose json exists is
# skipped, so the script can be started again. The last line is "NOTE PROBE FINISHED: <n> files".
set -u
export CUDA_VISIBLE_DEVICES=""
PY=/path/to/envs/ece661-project/bin/python
C=code_v24
D=runs/diagnostics/attr9
T=${THREADS:-5}
mkdir -p $D/probe $D/logs

run() {   # <log name> <set> <arguments of note_probe.py extract>
    local name=$1 set_=$2; shift 2
    nice -n 10 $PY -I $C/note_probe.py extract data/processed $D/probe --set "$set_" --threads "$T" "$@" > "$D/logs/$name.log" 2>&1 &
}
ck() {    # <folder> <model> ...: "<model>_s<seed>=<folder>/<model>_s<seed>/best.pt" for seeds 0-4
    local dir=$1 m s; shift
    for m in "$@"; do for s in 0 1 2 3 4; do
        [ -f "$dir/${m}_s$s/best.pt" ] || echo "missing: $dir/${m}_s$s/best.pt" >&2
        printf '%s_s%s=%s/%s_s%s/best.pt ' "$m" "$s" "$dir" "$m" "$s"
    done; done
}
M=runs/v2_sweep_main; A=runs/v6_attr_nopre; O=runs/v8_dose_nopre
run stored_1 stored --runs $(ck $M b1_inst b1_genre)
run stored_2 stored --runs $(ck $M b2 b3)
run stored_3 stored --runs $(ck $A b3_routeall) $(ck $O b3_gs01)
run stored_4 stored --runs $(ck $O b3_gs03 b3_gs3) --random-seeds 0 1 2 3 4
for r in 2 3 4 5 6 7; do
    X=runs/v12_xfit/f$r
    run f$r f$r --runs b1_inst_s0=$X/b1_inst_s0/best.pt b1_inst_s1=$X/b1_inst_s1/best.pt b3_s0=$X/b3_s0/best.pt \
        b3_s1=$X/b3_s1/best.pt b3_routeall_s0=runs/v14_xfit_more/f$r/b3_routeall_s0/best.pt --random-seeds 0
done
wait
for f in $D/logs/stored_?.log $D/logs/f?.log; do tail -1 "$f" | grep -q 'DONE$' || echo "NOT FINISHED: $f ($(tail -1 "$f" | cut -c1-200))"; done
$PY -I $C/note_probe.py report $D/probe $D/note_probe > $D/note_probe.log 2>&1 || echo "FAILED: report"
echo "$(date '+%m-%d %H:%M:%S') NOTE PROBE FINISHED: $(ls $D/probe/*/*.json 2>/dev/null | wc -l) files"
