#!/usr/bin/env bash
# Analysis of the fourth round for the report (view_runs.txt, read-outs / "dual view"), after its queue
# has finished. Usage (on the server, from the project root; CPU only):
#     nohup bash code_v17/run_view_analysis.sh > runs/diagnostics/views/analysis.log 2>&1 &
# For each setting (nopre = no pretraining, pre = pretrained) it writes into runs/diagnostics/views/tests/
# the comparisons of the five families fixed before the runs (controls_holm.py corrects inside each):
#   vg_  genre read-out, genre alone (genre metrics): part / bar / part+bar against flat, part+bar against
#        part and bar, and against the two fused controls part+part and bar+bar            (7 per setting)
#   vi_  instrument read-out, instruments alone (instrument metric): part / bar / part+bar against flat,
#        part+bar against part                                                            (4 per setting)
#   vs_  the sharing effect under each read-out: joint minus alone, genre for flat / part / bar / part+bar
#        (instrument read-out of the joint model fixed to part), instruments for the four instrument
#        read-outs (genre read-out fixed to bar)                                           (8 per setting)
#   vx_  does the read-out change the sharing effect: (joint - alone) under part / bar / part+bar minus
#        (joint - alone) under flat, for genre and for instruments (contrast_runs.py)       (6 per setting)
#   vd_  dual view (all three metrics): dual against B4, the B1 pair and B3; dual_shared against dual
#        and against B4 (same size as B4)                                                 (5 per setting)
# and runs/diagnostics/views/summary.md (scores of every cell, gate values). The last line of the log is
# "VIEW ROUND ANALYSED: <n> outputs" (n = 60) if every comparison was written.
set -u
PY=/path/to/envs/ece661-project/bin/python
C=code_v17
D=runs/diagnostics/views
mkdir -p $D/tests

missing=0
while IFS='|' read -r out _ _; do
    tail -1 "$out/train.log" 2>/dev/null | grep -q '^DONE$' || { echo "not finished: $out"; missing=$((missing + 1)); }
done < <(grep -v -e '^#' -e '^$' $C/view_runs.txt)
[ $missing -eq 0 ] || { echo "STOP: $missing runs not finished"; exit 1; }

jobs_running=0
throttle() { jobs_running=$((jobs_running + 1)); if [ $jobs_running -ge 8 ]; then wait; jobs_running=0; fi; }
cmp() { $PY -I $C/compare_runs.py data/processed "$D/tests/$1" "${@:2}" > "$D/tests/$1.log" 2>&1 || echo "FAILED: $1"; }
ctr() { $PY -I $C/contrast_runs.py data/processed "$D/tests/$1" "${@:2}" > "$D/tests/$1.log" 2>&1 || echo "FAILED: $1"; }

for v in nopre pre; do
    N=runs/v10_view_$v
    S=runs/v5_mech_$v
    if [ $v = nopre ]; then M=runs/v2_sweep_main; B4=runs/v4_sweep_nopre/b4; else M=runs/v3_sweep_main; B4=runs/v4_sweep_main/b4; fi
    declare -A G=([flat]=$M/b1_genre [part]=$N/g_part [bar]=$S/b4_genre [pb]=$N/g_pb [pp]=$N/g_pp [bb]=$N/g_bb)
    declare -A I=([flat]=$M/b1_inst [part]=$S/b4_inst [bar]=$N/i_bar [pb]=$N/i_pb)
    declare -A JG=([flat]=$N/j_gflat [part]=$N/j_gpart [bar]=$B4 [pb]=$N/j_gpb)
    declare -A JI=([flat]=$N/j_iflat [part]=$B4 [bar]=$N/j_ibar [pb]=$N/j_ipb)

    for pair in part:flat bar:flat pb:flat pb:part pb:bar pb:pp pb:bb; do
        x=${pair%%:*}; y=${pair##*:}
        cmp vg_${v}_${x}_vs_${y} --a ${G[$x]} --b ${G[$y]} --tasks genre & throttle
    done
    for pair in part:flat bar:flat pb:flat pb:part; do
        x=${pair%%:*}; y=${pair##*:}
        cmp vi_${v}_${x}_vs_${y} --a ${I[$x]} --b ${I[$y]} --tasks inst & throttle
    done
    for x in flat part bar pb; do
        cmp vs_${v}_genre_${x} --a ${JG[$x]} --b ${G[$x]} --tasks genre & throttle
        cmp vs_${v}_inst_${x} --a ${JI[$x]} --b ${I[$x]} --tasks inst & throttle
    done
    for x in part bar pb; do
        ctr vx_${v}_genre_${x} --a ${JG[$x]} --b ${G[$x]} --c ${JG[flat]} --d ${G[flat]} --tasks genre & throttle
        ctr vx_${v}_inst_${x} --a ${JI[$x]} --b ${I[$x]} --c ${JI[flat]} --d ${I[flat]} --tasks inst & throttle
    done
    cmp vd_${v}_dual_vs_b4 --a $N/dual --b $B4 & throttle
    cmp vd_${v}_dual_vs_b1 --a $N/dual --b-inst $M/b1_inst --b-genre $M/b1_genre & throttle
    cmp vd_${v}_dual_vs_b3 --a $N/dual --b $M/b3 & throttle
    cmp vd_${v}_shared_vs_dual --a $N/dual_shared --b $N/dual & throttle
    cmp vd_${v}_shared_vs_b4 --a $N/dual_shared --b $B4 & throttle
    unset G I JG JI
done
wait

$PY -I - > $D/summary.md <<'PYEOF'
import json
import os
import numpy as np
seeds = range(5)
d = np.load("data/processed/b0_dataset.npz", allow_pickle=True)
meta = json.load(open("data/processed/b0_meta.json", encoding="utf-8"))
te = np.flatnonzero(d["split"] == 2)
Y = {"inst": d["Y_inst"][te], "genre": d["Y_genre"][te]}
lab = {"inst": np.ones(len(te), bool), "genre": d["genre_mask"][te].astype(bool)}
tags = {"inst": meta["instruments"], "genre": meta["genres"]}

def ms(prefix, task, key):
    v = [json.load(open(f"{prefix}_s{s}/metrics.json"))["best"][task]["test"][key] for s in seeds]
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"

print("# Fourth round for the report: read-outs of the shared encoder (dual view)\n")
print("Generated by `scripts/run_view_analysis.sh`; do not edit by hand. Test macro-AP, mean ± std over "
      "seeds 0-4, each task at its own best validation epoch. Rows marked * existed before this round.\n")
for title, v, M, S, B4 in (("No pretraining", "nopre", "runs/v2_sweep_main", "runs/v5_mech_nopre", "runs/v4_sweep_nopre/b4"),
                           ("Pretrained", "pre", "runs/v3_sweep_main", "runs/v5_mech_pre", "runs/v4_sweep_main/b4")):
    N = f"runs/v10_view_{v}"
    print(f"## {title}\n")
    print("Genre alone and joint (instrument read-out of the joint model: part).\n")
    print("| Genre read-out | Genre alone, top 5 | Genre alone, all 10 | Joint, genre top 5 | Joint, genre all 10 | Joint, instruments |")
    print("|---|---|---|---|---|---|")
    for name, g, j in (("flat", M + "/b1_genre*", N + "/j_gflat"), ("part", N + "/g_part", N + "/j_gpart"),
                       ("bar", S + "/b4_genre*", B4 + "*"), ("part+bar", N + "/g_pb", N + "/j_gpb"),
                       ("part+part (control)", N + "/g_pp", None), ("bar+bar (control)", N + "/g_bb", None)):
        gp, jp = g.rstrip("*"), j.rstrip("*") if j else None
        jt = (f"{ms(jp, 'genre', 'macro_ap_top5')}{'*' if j.endswith('*') else ''} | {ms(jp, 'genre', 'macro_ap')} | "
              f"{ms(jp, 'inst', 'macro_ap')}") if j else "– | – | –"
        print(f"| {name} | {ms(gp, 'genre', 'macro_ap_top5')}{'*' if g.endswith('*') else ''} | {ms(gp, 'genre', 'macro_ap')} | {jt} |")
    print("\nInstruments alone and joint (genre read-out of the joint model: bar).\n")
    print("| Instrument read-out | Instruments alone | Joint, instruments | Joint, genre top 5 |")
    print("|---|---|---|---|")
    for name, i, j in (("flat", M + "/b1_inst*", N + "/j_iflat"), ("part", S + "/b4_inst*", B4 + "*"),
                       ("bar", N + "/i_bar", N + "/j_ibar"), ("part+bar", N + "/i_pb", N + "/j_ipb")):
        ip, jp = i.rstrip("*"), j.rstrip("*")
        print(f"| {name} | {ms(ip, 'inst', 'macro_ap')}{'*' if i.endswith('*') else ''} | "
              f"{ms(jp, 'inst', 'macro_ap')}{'*' if j.endswith('*') else ''} | {ms(jp, 'genre', 'macro_ap_top5')} |")
    print("\nDual view and its references (instruments / genre top 5 / genre all 10).\n")
    print("| Model | Instruments | Genre top 5 | Genre all 10 |\n|---|---|---|---|")
    for name, pi, pg in (("B1 pair*", M + "/b1_inst", M + "/b1_genre"), ("B3*", M + "/b3", M + "/b3"), ("B4*", B4, B4),
                         ("dual (part+bar for both, own read-outs)", N + "/dual", N + "/dual"),
                         ("dual_shared (one part and one bar read-out for both)", N + "/dual_shared", N + "/dual_shared")):
        print(f"| {name} | {ms(pi, 'inst', 'macro_ap')} | {ms(pg, 'genre', 'macro_ap_top5')} | {ms(pg, 'genre', 'macro_ap')} |")
    print("\nGate values on the test set: weight of the FIRST view (part in part+bar). Overall = mean over all "
          "test scores (genre: the genre-labelled ones) and all tags, per seed. Rule fixed before the runs: "
          "'first view' if all five seeds are above 0.55, 'second view' if all are below 0.45, otherwise "
          "'no consistent preference'.\n")
    print("| Run | Task | Overall per seed | Reading |\n|---|---|---|---|")
    per_tag = []
    for run in ("g_pb", "g_pp", "g_bb", "j_gpb", "i_pb", "j_ipb", "dual", "dual_shared"):
        for t in ("inst", "genre"):
            files = [f"{N}/{run}_s{s}/test_gate_{t}.npy" for s in seeds]
            if not os.path.exists(files[0]):
                continue
            G = [np.load(f) for f in files]
            overall = [float(g[lab[t]].mean()) for g in G]
            reading = ("first view" if min(overall) > 0.55 else "second view" if max(overall) < 0.45
                       else "no consistent preference")
            print(f"| {run} | {t} | {', '.join(f'{x:.3f}' for x in overall)} | {reading} |")
            if run in ("g_pb", "i_pb", "dual", "dual_shared"):
                pos = np.array([[g[lab[t] & (Y[t][:, c] > 0), c].mean() for c in range(len(tags[t]))] for g in G])
                per_tag.append((run, t, pos))
    print("\nPer tag (descriptive): mean gate over the test scores that carry the tag, mean ± std over seeds "
          "(number of seeds above 0.5).\n")
    for run, t, pos in per_tag:
        print(f"- {run}, {t}: " + "; ".join(f"{tags[t][c]} {pos[:, c].mean():.3f} ± {pos[:, c].std(ddof=1):.3f} "
                                            f"({int((pos[:, c] > 0.5).sum())})" for c in range(pos.shape[1])))
    print()
PYEOF
[ $? -eq 0 ] || echo "FAILED: summary"

n=$(ls $D/tests/v[gisxd]_*.md 2>/dev/null | wc -l)
echo "$(date '+%m-%d %H:%M:%S') VIEW ROUND ANALYSED: $n outputs"
