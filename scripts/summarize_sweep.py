"""Collect the runs of a sweep into mean +/- std tables.

Usage:  python -I code/summarize_sweep.py runs/sweep_main [--partial]

Run folders are named <model>_s<seed>. Unfinished runs are skipped unless --partial
is given (then their best-so-far epoch is used and they are marked with *).
Standard library only.
"""
import glob
import json
import os
import statistics as st
import sys

MODELS = [("B1 independent", {"inst": "b1_inst", "genre": "b1_genre"}),
          ("B2 shared pooling", {"inst": "b2", "genre": "b2"}),
          ("B3 task pooling", {"inst": "b3", "genre": "b3"})]


def fmt(xs):
    if not xs:
        return "      -      "
    return f"{st.mean(xs):.3f}±{st.stdev(xs) if len(xs) > 1 else 0:.3f} ({len(xs)})"


def main():
    root, partial = sys.argv[1], "--partial" in sys.argv
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(f))
        model, seed = name.rsplit("_s", 1)
        m = json.load(open(f, encoding="utf-8"))
        done = len(m["epochs"]) >= m["config"]["epochs"]
        if done or partial:
            runs.setdefault(model, []).append((int(seed), m, done))
    if not runs:
        print("no finished runs yet (use --partial to see runs in progress)")
        return

    print("test metrics at the best-validation epoch, mean±std (number of seeds)\n")
    for task, cols in (("inst", ["macro_ap", "macro_f1", "micro_f1"]),
                       ("genre", ["macro_ap", "macro_ap_top5", "macro_f1", "micro_f1"])):
        print(f"{task.upper():<20s}" + "".join(f"{c:>20s}" for c in cols) + f"{'params':>9s}{'best ep':>9s}")
        for label, src in MODELS:
            rs = [r for r in runs.get(src[task], []) if task in r[1]["best"]]
            cells = [fmt([r[1]["best"][task]["test"][c] for r in rs]) for c in cols]
            par = f"{rs[0][1]['n_params'] / 1e6:.2f}M" if rs else "-"
            ep = ",".join(str(r[1]["best"][task]["epoch"]) + ("" if r[2] else "*") for r in rs) or "-"
            print(f"{label:<20s}" + "".join(f"{c:>20s}" for c in cells) + f"{par:>9s}{ep:>9s}")
        print()

    for task in ("inst", "genre"):
        tags = None
        for label, src in MODELS:
            rs = [r for r in runs.get(src[task], []) if task in r[1]["best"]]
            if rs:
                tags = list(rs[0][1]["best"][task]["test"]["per_tag"])
                break
        if not tags:
            continue
        print(f"{task.upper()} per-tag test AP (mean over seeds)")
        print(f"  {'tag':16s}{'n':>6s}" + "".join(f"{l.split()[0]:>8s}" for l, _ in MODELS))
        for t in tags:
            row, n = [], 0
            for label, src in MODELS:
                rs = [r for r in runs.get(src[task], []) if task in r[1]["best"]]
                if rs:
                    n = rs[0][1]["best"][task]["test"]["per_tag"][t]["support"]
                    row.append(f"{st.mean(r[1]['best'][task]['test']['per_tag'][t]['ap'] for r in rs):8.3f}")
                else:
                    row.append(f"{'-':>8s}")
            print(f"  {t:16s}{n:6d}" + "".join(row))
        print()
    if partial:
        print("* run still in progress (best epoch so far)")


if __name__ == "__main__":
    main()
