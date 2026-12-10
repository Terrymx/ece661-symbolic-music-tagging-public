"""Tests of 9h (attr9h_runs.txt) on the six new folds: does the instrument cost of sharing come with the
optimiser the two losses share, or with what the genre loss teaches the encoder? No pretraining. Exploratory.

    b3_sepopt      B3 with one AdamW per task (own moment statistics of the shared encoder, own clipping)
    b3_shufgenre   B3 with the genre labels permuted over the train scores
    b1_inst_enc06  instrument-only B1 with the learning rate of the encoder x 0.6

Usage (from the project root; reads metrics.json and the first line of train.log, no GPU):
    python -I code_v25/crossfit_attr9h_tests.py runs runs/diagnostics/attr9/crossfit_attr9h       # on the server
    python scripts/crossfit_attr9h_tests.py results results/diagnostics/attr9/crossfit_attr9h     # on a copy of the metrics

The procedure is that of crossfit_attr9_tests.py: per model and fold the test macro-AP at the model's own
best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and tested over
the six folds with a paired two-sided t-test; Holm over the 6 tests; next to it the p with the variance of
the mean multiplied by 1 + n * n_test / n_train. The verdict follows Holm's p and the rule written down
before the runs (PROJECT_LOG.md, 12-09 18:06 and 20:14):
    shared optimiser   H1 > 0 (Holm < 0.05) and at least half of the cost, and H4 < 0 (Holm < 0.05)
    genre content      H3 > 0 (Holm < 0.05) and at least half of the cost, and the interval of H1 includes zero
    mixed              anything else
    H5                 a smaller encoder step alone is enough if H5 < 0 (Holm < 0.05) and at least half of the cost
The cost is B1 - B3 on these folds. Also listed, without a test: training losses, the genre scores, and the
gradient norms of b3_sepopt.

Writes <out>.md and <out>.json.
"""
import json
import os
import re
import sys

import numpy as np
from scipy import stats

FOLDS = [2, 3, 4, 5, 6, 7]
X, H = "v12_xfit", "v17_attr9h"
RUNS = {"b1_inst": {0: X, 1: X}, "b3": {0: X, 1: X},
        "b3_sepopt": {0: H, 1: H}, "b3_shufgenre": {0: H, 1: H}, "b1_inst_enc06": {0: H, 1: H}}
NAMES = {"b1_inst": "Instrument-only B1", "b3": "B3", "b3_sepopt": "B3, one AdamW per task",
         "b3_shufgenre": "B3, genre labels shuffled", "b1_inst_enc06": "B1, encoder learning rate × 0.6"}
JOINT = ("b3", "b3_sepopt", "b3_shufgenre")
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"), "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5")}
TESTS = [("H1", "B3, one AdamW per task − B3", "inst", [(1, "b3_sepopt"), (-1, "b3")]),
         ("H2", "B3, one AdamW per task − B1: cost left", "inst", [(1, "b3_sepopt"), (-1, "b1_inst")]),
         ("H3", "B3, genre labels shuffled − B3", "inst", [(1, "b3_shufgenre"), (-1, "b3")]),
         ("H4", "B3, genre labels shuffled − B1: cost left", "inst", [(1, "b3_shufgenre"), (-1, "b1_inst")]),
         ("H5", "B1, encoder learning rate × 0.6 − B1", "inst", [(1, "b1_inst_enc06"), (-1, "b1_inst")]),
         ("H6", "B3, one AdamW per task − B3", "top5", [(1, "b3_sepopt"), (-1, "b3")])]


def verdict(t, cost):
    """The rule written down before the runs. t: results by test name; cost: B1 - B3."""
    half = 0.5 * cost
    opt = t["H1"]["diff"] > 0 and t["H1"]["holm"] < 0.05 and t["H1"]["diff"] >= half and t["H4"]["diff"] < 0 and t["H4"]["holm"] < 0.05
    con = t["H3"]["diff"] > 0 and t["H3"]["holm"] < 0.05 and t["H3"]["diff"] >= half and t["H1"]["lo"] <= 0 <= t["H1"]["hi"]
    step = t["H5"]["diff"] < 0 and t["H5"]["holm"] < 0.05 and -t["H5"]["diff"] >= half
    return {"cost": cost, "half_of_cost": half, "reading": "shared optimiser" if opt else "genre content" if con else "mixed",
            "h1_share_of_cost": t["H1"]["diff"] / cost, "h3_share_of_cost": t["H3"]["diff"] / cost,
            "h5_share_of_cost": -t["H5"]["diff"] / cost, "smaller_step_alone_is_enough": bool(step)}


def main():
    root, out = sys.argv[1], sys.argv[2]
    cache = {}

    def run(model, fold, seed):
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(root, RUNS[model][seed], f"f{fold}", f"{model}_s{seed}", "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    for model in RUNS:
        missing = [(f, s) for s in RUNS[model] for f in FOLDS if run(model, f, s) is None]
        assert not missing, f"{model}: not finished on (fold, seed) {missing}"

    def scores(model, metric):
        _, task, key = METRICS[metric]
        return np.array([np.mean([run(model, f, s)["best"][task]["test"][key] for s in RUNS[model]]) for f in FOLDS])

    ratios = []
    for f in FOLDS:
        line = open(os.path.join(root, X, f"f{f}", "b3_s0", "train.log"), encoding="utf-8").readline()
        m = re.match(rf"fold {f}: train (\d+), validation (\d+), test (\d+) scores", line)
        ratios.append(int(m.group(3)) / int(m.group(1)))
    inflate = 1 + len(FOLDS) * float(np.mean(ratios))

    def paired(terms, metric):
        d = sum(sign * scores(model, metric) for sign, model in terms)
        k = len(d)
        se = d.std(ddof=1) / np.sqrt(k)
        half = stats.t.ppf(0.975, k - 1) * se
        tval = d.mean() / se if se > 0 else 0.0 if d.mean() == 0 else np.inf      # identical scores in every fold: p = 1
        return {"d": d.tolist(), "diff": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
                "p": float(2 * stats.t.sf(abs(tval), k - 1)),
                "p_overlap": float(2 * stats.t.sf(abs(tval) / np.sqrt(inflate), k - 1)), "positive": int((d > 0).sum())}

    tests = {name: dict(paired(terms, metric), comparison=label, metric=METRICS[metric][0]) for name, label, metric, terms in TESTS}
    running = 0.0
    order = sorted(tests, key=lambda n: tests[n]["p"])
    for rank, n in enumerate(order):                       # Holm step-down over the 6 tests
        running = max(running, min(1.0, (len(order) - rank) * tests[n]["p"]))
        tests[n]["holm"] = running
    cost = paired([(1, "b1_inst"), (-1, "b3")], "inst")
    v = verdict(tests, cost["diff"])

    mean = lambda model, f: float(np.mean([f(run(model, r, s)) for r in FOLDS for s in RUNS[model]]))   # noqa: E731
    check = {m: {"inst_loss_first": mean(m, lambda x: x["epochs"][0]["loss"]["inst"]),
                 "inst_loss_last": mean(m, lambda x: x["epochs"][-1]["loss"]["inst"]),
                 "inst_best_epoch": mean(m, lambda x: x["best"]["inst"]["epoch"])} for m in RUNS}
    for m in JOINT:
        check[m].update(genre_loss_first=mean(m, lambda x: x["epochs"][0]["loss"]["genre"]),
                        genre_loss_last=mean(m, lambda x: x["epochs"][-1]["loss"]["genre"]),
                        genre_val=mean(m, lambda x: x["best"]["genre"]["val_macro_ap"]),
                        genre_top5=mean(m, lambda x: x["best"]["genre"]["test"]["macro_ap_top5"]))
    norms = {t: {k: [mean("b3_sepopt", lambda x, e=e: x["epochs"][e]["sep_opt"][t][k]) for e in (0, 4, 9, 19)]
                 for k in ("mean_norm", "share_clipped")} for t in ("inst", "genre")}
    table = {f"{m}|{k}": scores(m, k).tolist() for m in RUNS for k in METRICS if k == "inst" or m in JOINT}
    json.dump({"folds": FOLDS, "variance_factor_overlap": inflate, "tests": tests, "cost": cost, "verdict": v,
               "checks": check, "sep_opt_norms_epochs_1_5_10_20": norms, "scores_per_fold": table}, open(out + ".json", "w"), indent=1)

    num = lambda c: f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")   # noqa: E731
    md = ["# Ninth round, 9h: the shared optimiser, or what the genre loss teaches the encoder?\n",
          "Generated by `scripts/crossfit_attr9h_tests.py`; do not edit by hand. No pretraining; the six folds cut from the "
          "training set of the stored split (rotations 2-7), 2 seeds per model and fold. A model's score in a fold is its test "
          "macro-AP at its own best validation epoch, averaged over the two seeds; a comparison is formed in every fold and "
          "tested over the folds with a paired two-sided t-test. Holm over the 6 tests. Overlap p: the same test with the "
          f"variance of the mean multiplied by {inflate:.3f}. Exploratory; tests, rule and predictions were written down before "
          "the runs existed.\n",
          "| | Comparison | Metric | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {c['comparison']} | {c['metric']} | {num(c)} | {c['holm']:.4f} | {c['p_overlap']:.4f} | {c['positive']} of 6 |"
           for n, c in tests.items()]
    md += [f"| – | B1 − B3: the cost on these folds (not in the family) | Instrument macro-AP | {num(cost)} | – | {cost['p_overlap']:.4f} | "
           f"{cost['positive']} of 6 |", "",
           f"**Reading by the rule: {v['reading']}.** Cost {v['cost']:.4f}, half of it {v['half_of_cost']:.4f}. One AdamW per task "
           f"brings back {100 * v['h1_share_of_cost']:.0f}% of the cost (H1), shuffled genre labels {100 * v['h3_share_of_cost']:.0f}% "
           f"(H3). The smaller encoder step alone costs {100 * v['h5_share_of_cost']:.0f}% of the cost (H5); by the rule it is "
           f"{'' if v['smaller_step_alone_is_enough'] else 'not '}enough for a loss of this size.", "",
           "## Checks of the manipulations (mean over folds and seeds; no test)\n",
           "| Model | Instrument training loss, epoch 1 | Last epoch | Best epoch for instruments | Genre training loss, epoch 1 | Last epoch | "
           "Genre validation macro-AP (all 10) | Genre test macro-AP (top 5) |", "|---|---|---|---|---|---|---|---|"]
    for m, c in check.items():
        g = (f"{c['genre_loss_first']:.4f} | {c['genre_loss_last']:.4f} | {c['genre_val']:.4f} | {c['genre_top5']:.4f}"
             if m in JOINT else "– | – | – | –")
        md.append(f"| {NAMES[m]} | {c['inst_loss_first']:.4f} | {c['inst_loss_last']:.4f} | {c['inst_best_epoch']:.1f} | {g} |")
    md += ["", "Gradients of B3 with one AdamW per task: mean norm before clipping / share of clipped steps, in epochs 1, 5, 10, 20.\n",
           "| Task | Epoch 1 | Epoch 5 | Epoch 10 | Epoch 20 |", "|---|---|---|---|---|"]
    md += [f"| {t} | " + " | ".join(f"{a:.3f} / {b:.2f}" for a, b in zip(norms[t]["mean_norm"], norms[t]["share_clipped"])) + " |"
           for t in ("inst", "genre")]
    md += ["", "## Scores per test fold\n", "| Model | Metric | " + " | ".join(f"Fold {f}" for f in FOLDS) + " | Mean |", "|---|---|" + "---|" * 7]
    for k, per in table.items():
        m, metric = k.split("|")
        md.append(f"| {NAMES[m]} | {METRICS[metric][0]} | " + " | ".join(f"{x:.4f}" for x in per) + f" | {np.mean(per):.4f} |")
    open(out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
