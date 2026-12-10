"""Label-efficiency table: test macro-AP versus the fraction of genre labels kept.

Usage:  python -I code/summarize_labeleff.py runs/sweep_labeleff runs/sweep_main [--partial]

Rows are models, columns are genre-label fractions; the 100% column comes from the
main sweep. Cells are mean±std over seeds (number of seeds). Standard library only.
"""
import glob
import json
import os
import statistics as st
import sys

MODELS = [("B1 genre only", "b1_genre"), ("B2 shared pooling", "b2"), ("B3 task pooling", "b3")]


def load(root, partial):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        m = json.load(open(f, encoding="utf-8"))
        if len(m["epochs"]) < m["config"]["epochs"] and not partial:
            continue
        out.setdefault((m["config"]["model"], float(m["config"]["genre_frac"])), []).append(m)
    return out


def cell(ms, task, key):
    xs = [m["best"][task]["test"][key] for m in ms if task in m["best"]]
    if not xs:
        return f"{'-':>18s}"
    return f"{st.mean(xs):.3f}±{st.stdev(xs) if len(xs) > 1 else 0:.3f} ({len(xs)})".rjust(18)


def main():
    partial = "--partial" in sys.argv
    runs = {}
    for root in [a for a in sys.argv[1:] if not a.startswith("--")]:
        for k, v in load(root, partial).items():
            runs.setdefault(k, []).extend(v)
    fracs = sorted({f for _, f in runs})
    if not fracs:
        print("no finished runs yet (use --partial)")
        return
    n = {f: next((m["n_distinct_labelled"]["genre"] if "n_distinct_labelled" in m
                  else m["n_train_labelled"]["genre"])
                 for (mod, ff), ms in runs.items() if ff == f for m in ms if "genre" in m["best"])
         for f in fracs}
    head = "".join(f"{f'{100 * f:g}% ({n[f]})':>18s}" for f in fracs)
    for task, key, title in (("genre", "macro_ap", "GENRE test macro-AP, 10 genres"),
                             ("genre", "macro_ap_top5", "GENRE test macro-AP, top-5 genres"),
                             ("inst", "macro_ap", "INSTRUMENT test macro-AP (instrument labels always complete)")):
        print(f"{title}\n{'genre labels kept (distinct scores)':<36s}{head}")
        for label, model in MODELS:
            if task == "inst" and model == "b1_genre":
                continue
            print(f"{label:<36s}" + "".join(cell(runs.get((model, f), []), task, key) for f in fracs))
        print()
    print("gain of sharing on genre macro-AP (mean over seeds): B2 - B1 and B3 - B1")
    for f in fracs:
        mean = lambda mod: st.mean(m["best"]["genre"]["test"]["macro_ap"] for m in runs[(mod, f)]) \
            if runs.get((mod, f)) else None
        b1, b2, b3 = mean("b1_genre"), mean("b2"), mean("b3")
        if None not in (b1, b2, b3):
            print(f"  {100 * f:5g}%   B2-B1 {b2 - b1:+.3f}   B3-B1 {b3 - b1:+.3f}   B3-B2 {b3 - b2:+.3f}")


if __name__ == "__main__":
    main()
