#!/usr/bin/env bash
# Ninth round, 9e and 9g: find_probe.py on encoders that already exist. CPU only, no GPU is touched.
# Usage (on the server, from the project root; part_families.npz must exist):
#     nohup setsid bash code_v24/run_find.sh > runs/diagnostics/attr9/find/run.log 2>&1 &
# 14 processes, THREADS threads each (default 5), at low priority:
#     stored split, 5 seeds each: b1_inst, b3 (runs/v2_sweep_main), B3 with the genre gradient x 0
#         on the encoder (runs/v6_attr_nopre), x 0.1, x 0.3, x 3 (runs/v8_dose_nopre), b1_genre,
#         the untrained encoder, and the input fields
#     new folds 2-7: b1_inst and b3 with seeds 0 and 1 (runs/v12_xfit), B3 with the genre gradient
#         x 0 with seed 0 (runs/v14_xfit_more), the untrained encoder of seed 0
# Then collect: runs/diagnostics/attr9/find/9e.json and 9g.json. An encoder whose json exists is
# skipped. The last line is "FIND PROBE FINISHED: <n> files".
set -u
export CUDA_VISIBLE_DEVICES=""
PY=/path/to/envs/ece661-project/bin/python
C=code_v24
D=runs/diagnostics/attr9/find
T=${THREADS:-5}
mkdir -p $D/probe $D/logs

run() {   # <log name> <set> <arguments of find_probe.py extract>
    local name=$1 set_=$2; shift 2
    nice -n 10 $PY -I $C/find_probe.py extract data/processed runs/diagnostics/attr9/part_families.npz $D/probe \
        --set "$set_" --threads "$T" "$@" > "$D/logs/$name.log" 2>&1 &
}
ck() {    # <folder> <model> <seeds...>: "<model>_s<seed>=<folder>/<model>_s<seed>/best.pt"
    local dir=$1 m=$2 s; shift 2
    for s in "$@"; do
        [ -f "$dir/${m}_s$s/best.pt" ] || echo "missing: $dir/${m}_s$s/best.pt" >&2
        printf '%s_s%s=%s/%s_s%s/best.pt ' "$m" "$s" "$dir" "$m" "$s"
    done
}
M=runs/v2_sweep_main; A=runs/v6_attr_nopre; O=runs/v8_dose_nopre
run stored_1 stored --save-parts --runs $(ck $M b1_inst 0 1 2 3 4)
run stored_2 stored --save-parts --runs $(ck $M b3 0 1 2 3 4)
run stored_3 stored --save-parts --runs $(ck $A b3_routeall 0 1 2 3 4)
run stored_4 stored --runs $(ck $O b3_gs01 0 1 2 3 4)
run stored_5 stored --runs $(ck $O b3_gs03 0 1 2 3 4)
run stored_6 stored --runs $(ck $O b3_gs3 0 1 2 3 4)
run stored_7 stored --input-fields --runs $(ck $M b1_genre 0 1) --random-seeds 0 1 2
run stored_8 stored --runs $(ck $M b1_genre 2 3 4) --random-seeds 3 4
for r in 2 3 4 5 6 7; do
    X=runs/v12_xfit/f$r
    run f$r f$r --runs $(ck $X b1_inst 0 1) $(ck $X b3 0 1) $(ck runs/v14_xfit_more/f$r b3_routeall 0) --random-seeds 0
done
wait
for f in $D/logs/stored_?.log $D/logs/f?.log; do tail -1 "$f" | grep -q 'DONE$' || echo "NOT FINISHED: $f ($(tail -1 "$f" | cut -c1-200))"; done
$PY -I $C/find_probe.py collect $D/probe $D > $D/collect.log 2>&1 || echo "FAILED: collect"
echo "$(date '+%m-%d %H:%M:%S') FIND PROBE FINISHED: $(ls $D/probe/*/*.json 2>/dev/null | wc -l) files"
