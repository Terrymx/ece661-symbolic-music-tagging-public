"""Tests of the seventh round for the report: the comparisons of the main table repeated on folds
that no model had been evaluated on (train_neural.py --fold, xfit_runs.txt). No pretraining.

Usage (from the project root; reads metrics.json only, no GPU):
    python -I code_v18/crossfit_tests.py runs runs/diagnostics/xfit/crossfit          # on the server
    python scripts/crossfit_tests.py results results/diagnostics/xfit/crossfit        # on a copy of the metrics

Rotation r of the eight folds: fold r is the test set, fold r + 1 the validation set. Rotations 2-7
(test folds cut from the training set of the stored split) are the confirmatory ones; their runs are
<root>/v12_xfit/f<r>/<model>_s<seed>. Rotation 1 tests on the validation set of the stored split,
rotation 0 is the stored split itself (the runs of the main tables); these two folds had been
looked at before, so the estimate over all eight is listed and decides nothing.

For a model and a fold, the score is the test macro-AP at the model's own best validation epoch,
averaged over the fold's seeds. A seed is used only if the model has it on every fold of the
analysis. For a comparison a - b the fold differences are tested with a paired two-sided t-test
over the folds (95% interval, p). This covers test-set sampling and training seeds, for this one
corpus. The primary test stands alone (no correction); Holm's correction is applied inside the
secondary family. Decision rules and predictions: PROJECT_LOG.md, entry of 12-07 00:57, written
before any of these runs existed.

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

CONFIRM, ALL = [2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]
# model: (run name in v12_xfit, the same run in the stored split = rotation 0, seeds)
MODELS = {
    "b1_genre": ("b1_genre", "v2_sweep_main/b1_genre", [0, 1]),
    "b1_inst": ("b1_inst", "v2_sweep_main/b1_inst", [0, 1]),
    "b3": ("b3", "v2_sweep_main/b3", [0, 1]),
    "b4": ("b4", "v4_sweep_nopre/b4", [0, 1]),
    "b3_gs03": ("b3_gs03", "v8_dose_nopre/b3_gs03", [0]),
    "b1_genre_g0.03": ("b1_genre_g0.03", "v2_sweep_labeleff/b1_genre_g0.03", [0]),
    "b3_g0.03": ("b3_g0.03", "v2_sweep_labeleff/b3_g0.03", [0]),
}
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"),
           "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5"),
           "all10": ("Genre macro-AP (all 10)", "genre", "macro_ap")}
B1 = {"inst": "b1_inst", "top5": "b1_genre", "all10": "b1_genre"}
B1_3 = {"top5": "b1_genre_g0.03", "all10": "b1_genre_g0.03"}
# (family, label, model a, model b per metric, metric)
TESTS = [("primary", "B3 − B1, all labels", "b3", B1, "top5")] + \
    [("secondary", "B3 − B1, all labels", "b3", B1, m) for m in ("inst", "all10")] + \
    [("secondary", "B4 − B1", "b4", B1, m) for m in ("inst", "top5", "all10")] + \
    [("secondary", "B3 with genre gradient × 0.3 − B1", "b3_gs03", B1, m) for m in ("inst", "top5", "all10")] + \
    [("secondary", "B4 − B3", "b4", {"inst": "b3"}, "inst"),
     ("secondary", "B3 with genre gradient × 0.3 − B3", "b3_gs03", {"inst": "b3"}, "inst")] + \
    [("secondary", "B3 − B1, 3% of the genre labels", "b3_g0.03", B1_3, m) for m in ("top5", "all10")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder with v12_xfit/ and the run folders of the stored split (runs or results)")
    p.add_argument("out")
    a = p.parse_args()

    def run_dir(model, fold, seed):
        name, stored, _ = MODELS[model]
        return os.path.join(a.root, f"{stored}_s{seed}" if fold == 0 else f"v12_xfit/f{fold}/{name}_s{seed}")

    cache = {}

    def best(model, fold, seed):
        """The 'best' block of a finished run, None if the run is missing or not finished."""
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(run_dir(model, fold, seed), "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m["best"] if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    def seeds_used(model, folds):
        return [s for s in MODELS[model][2] if all(best(model, f, s) is not None for f in folds)]

    def scores(model, metric, folds):
        """Per fold: mean over the usable seeds; None if no seed is complete on all folds."""
        _, task, key = METRICS[metric]
        seeds = seeds_used(model, folds)
        if not seeds:
            return None, seeds
        return np.array([np.mean([best(model, f, s)[task]["test"][key] for s in seeds]) for f in folds]), seeds

    def paired(model_a, model_b, metric, folds):
        A, sa = scores(model_a, metric, folds)
        B, sb = scores(model_b, metric, folds)
        if A is None or B is None:
            return None
        d = A - B
        k = len(d)
        se = d.std(ddof=1) / np.sqrt(k)
        half = stats.t.ppf(0.975, k - 1) * se
        return {"folds": folds, "seeds_a": sa, "seeds_b": sb, "a": A.tolist(), "b": B.tolist(), "d": d.tolist(),
                "diff": float(d.mean()), "sd": float(d.std(ddof=1)), "lo": float(d.mean() - half),
                "hi": float(d.mean() + half), "t": float(d.mean() / se),
                "p": float(2 * stats.t.sf(abs(d.mean() / se), k - 1)), "positive": int((d > 0).sum())}

    rows = []
    for family, label, ma, mb, metric in TESTS:
        row = {"family": family, "comparison": label, "metric": METRICS[metric][0], "model_a": ma, "model_b": mb[metric],
               "confirm": paired(ma, mb[metric], metric, CONFIRM), "all": paired(ma, mb[metric], metric, ALL)}
        rows.append(row)
    sec = [r for r in rows if r["family"] == "secondary" and r["confirm"]]
    order = sorted(range(len(sec)), key=lambda i: sec[i]["confirm"]["p"])
    running = 0.0
    for rank, i in enumerate(order):                      # Holm step-down inside the secondary family
        running = max(running, min(1.0, (len(sec) - rank) * sec[i]["confirm"]["p"]))
        sec[i]["confirm"]["holm"] = running

    table = {}        # per test fold: every model and metric, mean over the seeds used in the confirmatory analysis
    for model in MODELS:
        tasks = ("inst",) if model == "b1_inst" else ("genre",) if model.startswith("b1_genre") else ("inst", "genre")
        seeds = seeds_used(model, CONFIRM)
        for metric, (_, task, key) in METRICS.items():
            if task in tasks and seeds:
                per = [[best(model, f, s)[task]["test"][key] for s in seeds if best(model, f, s) is not None] for f in ALL]
                table[f"{model}|{metric}"] = (seeds, [float(np.mean(v)) if len(v) == len(seeds) else None for v in per])
    n_runs = sum(best(m, f, s) is not None for m in MODELS for f in range(1, 8) for s in MODELS[m][2])
    json.dump({"confirmatory_folds": CONFIRM, "all_folds": ALL, "n_finished_runs_rotations_1_to_7": n_runs,
               "n_secondary": len(sec), "tests": rows,
               "scores": {k: {"seeds": v[0], "per_fold": v[1]} for k, v in table.items()}},
              open(a.out + ".json", "w"), indent=1)

    def cell(c, holm):
        if c is None:
            return "not complete | | | |"
        s = (f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f} | "
             f"{(format(c['holm'], '.4f') if 'holm' in c else 'primary') if holm else ''} | {c['positive']} of {len(c['d'])}")
        return s.replace("-", "−")

    md = ["# Seventh round for the report: the main comparisons on folds no model had been evaluated on\n",
          "Generated by `scripts/crossfit_tests.py`; do not edit by hand. No pretraining. For a fold, a model's score is "
          "its test macro-AP at its own best validation epoch, averaged over the fold's seeds; the difference a − b is "
          "tested over the folds with a paired two-sided t-test (95% interval, p). The primary test stands alone; Holm's "
          f"correction is inside the secondary family ({len(sec)} tests). {n_runs} of 77 runs of rotations 1-7 are finished.\n",
          "## Confirmatory: the six folds cut from the training set of the stored split (rotations 2-7)\n",
          "| Comparison | Metric | Seeds a / b | a − b | 95% interval | p | Holm | Folds with a > b |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["confirm"]
        seeds = "" if c is None else f"{len(c['seeds_a'])} / {len(c['seeds_b'])}"
        md.append(f"| {r['comparison']} | {r['metric']} | {seeds} | {cell(c, True)} |")
    md += ["", "## Listed only: all eight folds (rotations 0-7)\n",
           "Rotation 0 is the stored split (runs of the main tables, the same seeds), rotation 1 tests on its validation "
           "set. Both folds had been looked at before this round.\n",
           "| Comparison | Metric | Seeds a / b | a − b | 95% interval | p | | Folds with a > b |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["all"]
        seeds = "" if c is None else f"{len(c['seeds_a'])} / {len(c['seeds_b'])}"
        md.append(f"| {r['comparison']} | {r['metric']} | {seeds} | {cell(c, False)} |")
    md += ["", "## Scores per test fold\n", "Fold 0 from the runs of the stored split; the seeds are those of the confirmatory analysis.\n",
           "| Model | Metric | Seeds | " + " | ".join(f"Fold {f}" for f in ALL) + " | Mean of folds 2-7 |", "|---|---|---|" + "---|" * 9]
    for k, (seeds, per) in table.items():
        model, metric = k.split("|")
        md.append(f"| {model} | {METRICS[metric][0]} | {', '.join(map(str, seeds))} | " +
                  " | ".join("–" if x is None else f"{x:.4f}" for x in per) + f" | {np.mean([per[f] for f in CONFIRM]):.4f} |")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
