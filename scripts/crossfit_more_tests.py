"""Tests of chains 7c and 7d for the report, on the six folds that no model had been evaluated on
(xfit_more_runs.txt). No pretraining.

    7c  the pair with 3% of the genre labels, three seeds per fold: does sharing raise the genre
        score when genre labels are scarce, and more than with all labels?
    7d  replication of other sentences of the poster: B2 against B1, a size-matched B1 against B2,
        B4 with shuffled parts or bars against B4, B3 with the genre gradient kept out of the
        shared encoder against B3 and B1.

Usage (from the project root; reads metrics.json only, no GPU):
    python -I code_v21/crossfit_more_tests.py runs runs/diagnostics/xfit_more/crossfit_more      # on the server
    python scripts/crossfit_more_tests.py results results/diagnostics/xfit_more/crossfit_more    # on a copy of the metrics

Runs, for the test folds r = 2..7: <root>/v12_xfit/f<r>/<model>_s<seed> (the seventh round: b1_inst,
b1_genre, b3, b4 with seeds 0 and 1; seed 0 of the 3% pair) and <root>/v14_xfit_more/f<r>/<model>_s<seed>
(everything else, see RUNS below).

The procedure is that of crossfit_tests.py. For a model and a fold, the score is the test macro-AP at
the model's own best validation epoch, averaged over the fold's seeds; a seed is used only if the
model has it on all six folds. A comparison is a signed sum of models; it is formed in every fold and
tested over the six folds with a paired two-sided t-test (95% interval, p). This covers test-set
sampling and training seeds, for this one corpus.

The primary test of 7c stands alone (no correction); the table says whether its p is below 0.0167
(Bonferroni over the three primary tests asked of these folds: seventh round, its supplement, 7c).
Holm's correction is applied inside the secondary family of 7c (3 tests) and inside 7d (9 tests).
Decision rules and predictions: PROJECT_LOG.md, entry of 12-07 03:36, written before these runs
existed and before any result on the new folds had been looked at.

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

FOLDS = [2, 3, 4, 5, 6, 7]
X, M = "v12_xfit", "v14_xfit_more"
# model: {seed: root of the run}
RUNS = {"b1_inst": {0: X, 1: X}, "b1_genre": {0: X, 1: X}, "b3": {0: X, 1: X}, "b4": {0: X, 1: X},
        "b1_genre_g0.03": {0: X, 1: M, 2: M}, "b3_g0.03": {0: X, 1: M, 2: M},
        "b2": {0: M, 1: M}, "b1_inst_d180": {0: M}, "b4_shufparts": {0: M}, "b4_shufbars": {0: M}, "b3_routeall": {0: M}}
BOTH = ("inst", "genre")
TASKS = {"b1_inst": ("inst",), "b1_inst_d180": ("inst",), "b1_genre": ("genre",), "b1_genre_g0.03": ("genre",),
         "b3": BOTH, "b4": BOTH, "b3_g0.03": BOTH, "b2": BOTH, "b4_shufparts": BOTH, "b4_shufbars": BOTH, "b3_routeall": BOTH}
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"),
           "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5"),
           "all10": ("Genre macro-AP (all 10)", "genre", "macro_ap")}
C, C2, D = "7c primary", "7c secondary", "7d"
SCARCE, FULL = [(1, "b3_g0.03"), (-1, "b1_genre_g0.03")], [(1, "b3"), (-1, "b1_genre")]
BLOCKED = "B3 without the genre gradient in the shared encoder"
# (family, label, metric, comparison as [(sign, model), ...])
TESTS = [(C, "B3 − B1, 3% of the genre labels", "top5", SCARCE),
         (C2, "B3 − B1, 3% of the genre labels", "all10", SCARCE),
         (C2, "(B3 − B1 at 3%) − (B3 − B1 with all labels)", "top5", SCARCE + [(-s, m) for s, m in FULL]),
         (C2, "B3 with 3% of the genre labels − B1", "inst", [(1, "b3_g0.03"), (-1, "b1_inst")]),
         (D, "B2 − B1", "inst", [(1, "b2"), (-1, "b1_inst")]),
         (D, "B2 − B1", "top5", [(1, "b2"), (-1, "b1_genre")]),
         (D, "B1 with d = 180 − B2", "inst", [(1, "b1_inst_d180"), (-1, "b2")]),
         (D, "B4 with shuffled parts − B4", "inst", [(1, "b4_shufparts"), (-1, "b4")]),
         (D, "B4 with shuffled bars − B4", "inst", [(1, "b4_shufbars"), (-1, "b4")]),
         (D, "B4 with shuffled bars − B4", "top5", [(1, "b4_shufbars"), (-1, "b4")]),
         (D, BLOCKED + " − B3", "inst", [(1, "b3_routeall"), (-1, "b3")]),
         (D, BLOCKED + " − B1", "inst", [(1, "b3_routeall"), (-1, "b1_inst")]),
         (D, BLOCKED + " − B3", "top5", [(1, "b3_routeall"), (-1, "b3")])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder with v12_xfit/ and v14_xfit_more/ (runs or results)")
    p.add_argument("out")
    a = p.parse_args()
    cache = {}

    def best(model, fold, seed):
        """The 'best' block of a finished run, None if the run is missing or not finished."""
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(a.root, RUNS[model][seed], f"f{fold}", f"{model}_s{seed}", "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m["best"] if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    def seeds_used(model):
        return [s for s in RUNS[model] if all(best(model, f, s) is not None for f in FOLDS)]

    def scores(model, metric):
        """Per fold: mean over the usable seeds; None if no seed is complete on all folds."""
        _, task, key = METRICS[metric]
        seeds = seeds_used(model)
        if not seeds:
            return None
        return np.array([np.mean([best(model, f, s)[task]["test"][key] for s in seeds]) for f in FOLDS])

    def paired(terms, metric):
        d, used = np.zeros(len(FOLDS)), {}
        for sign, model in terms:
            v = scores(model, metric)
            if v is None:
                return None
            d, used[model] = d + sign * v, seeds_used(model)
        k = len(d)
        se = d.std(ddof=1) / np.sqrt(k)
        half = stats.t.ppf(0.975, k - 1) * se
        pv = float(2 * stats.t.sf(abs(d.mean() / se), k - 1))
        return {"folds": FOLDS, "seeds": used, "d": d.tolist(), "diff": float(d.mean()), "sd": float(d.std(ddof=1)),
                "lo": float(d.mean() - half), "hi": float(d.mean() + half), "t": float(d.mean() / se), "p": pv,
                "p_below_0.0167": bool(pv < 0.05 / 3), "positive": int((d > 0).sum())}

    rows = [{"family": family, "comparison": label, "metric": METRICS[metric][0],
             "terms": [f"{'+' if sign > 0 else '-'}{model}" for sign, model in terms], "result": paired(terms, metric)}
            for family, label, metric, terms in TESTS]
    sizes = {}
    for family in (C2, D):                                   # Holm step-down inside each family
        fam = [r for r in rows if r["family"] == family and r["result"]]
        sizes[family], running = len(fam), 0.0
        for rank, i in enumerate(sorted(range(len(fam)), key=lambda i: fam[i]["result"]["p"])):
            running = max(running, min(1.0, (len(fam) - rank) * fam[i]["result"]["p"]))
            fam[i]["result"]["holm"] = running

    table = {}        # per test fold: every model and metric, mean over the usable seeds
    for model, tasks in TASKS.items():
        for metric, (_, task, _) in METRICS.items():
            if task in tasks and scores(model, metric) is not None:
                table[f"{model}|{metric}"] = (seeds_used(model), scores(model, metric).tolist())
    n_new = sum(best(m, f, s) is not None for m in RUNS for s, root in RUNS[m].items() if root == M for f in FOLDS)
    n_old = sum(best(m, f, s) is not None for m in RUNS for s, root in RUNS[m].items() if root == X for f in FOLDS)
    json.dump({"folds": FOLDS, "n_finished_runs_new": n_new, "n_finished_runs_seventh_round_used": n_old,
               "family_sizes": sizes, "tests": rows,
               "scores": {k: {"seeds": v[0], "per_fold": v[1]} for k, v in table.items()}},
              open(a.out + ".json", "w"), indent=1)

    def cells(r):
        c = r["result"]
        if c is None:
            return "| not complete | | | | |"
        seeds = ", ".join(f"{m} {len(s)}" for m, s in c["seeds"].items())
        last = format(c["holm"], ".4f") if "holm" in c else f"alone; p < 0.0167: {'yes' if c['p_below_0.0167'] else 'no'}"
        num = f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")
        return f"| {seeds} | {num} | {last} | {c['positive']} of {len(c['d'])} |"

    md = ["# Chains 7c and 7d for the report: scarce genre labels, and other sentences of the poster, on the new folds\n",
          "Generated by `scripts/crossfit_more_tests.py`; do not edit by hand. No pretraining; the six folds cut from "
          "the training set of the stored split (rotations 2-7). For a fold, a model's score is its test macro-AP at "
          "its own best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and "
          "tested over the folds with a paired two-sided t-test (95% interval, p). The primary test of 7c stands alone "
          "(the table says whether p < 0.0167, Bonferroni over the three primary tests asked of these folds); Holm's "
          f"correction is inside the secondary family of 7c ({sizes[C2]} tests) and inside 7d ({sizes[D]} tests). "
          f"{n_new} of 60 new runs and {n_old} of the 60 runs of the seventh round that the comparisons use are finished.\n",
          "| Family | Comparison | Metric | Seeds per model | Estimate | 95% interval | p | Holm | Folds above zero |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['family']} | {r['comparison']} | {r['metric']} {cells(r)}" for r in rows]
    md += ["", "## Scores per test fold\n",
           "| Model | Metric | Seeds | " + " | ".join(f"Fold {f}" for f in FOLDS) + " | Mean |", "|---|---|---|" + "---|" * 7]
    for k, (seeds, per) in table.items():
        model, metric = k.split("|")
        md.append(f"| {model} | {METRICS[metric][0]} | {', '.join(map(str, seeds))} | " +
                  " | ".join(f"{x:.4f}" for x in per) + f" | {np.mean(per):.4f} |")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
