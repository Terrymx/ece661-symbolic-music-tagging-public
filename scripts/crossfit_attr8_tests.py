"""Tests of the eighth round for the report (attr8_runs.txt) on the six new folds: supplements to
the attribution. No pretraining. All three families are exploratory.

    8c  where the genre gain of B3 comes from: B3 against B3 whose instrument loss does not train
        the shared encoder (b3_instblock) and against B3 trained on instrument labels permuted
        over the train scores (b3_shufinst); both controls against B1
    8d  B4 with the genre gradient kept out of the shared encoder (b4_routeall) against B4 and
        against the instrument branch of B4 trained alone
    8e  B2 with the genre gradient on the encoder x 0.3 (b2_gs03) against B2 and B1

Usage (from the project root; reads metrics.json only, no GPU):
    python -I code_v23/crossfit_attr8_tests.py runs runs/diagnostics/attr8/crossfit_attr8      # on the server
    python scripts/crossfit_attr8_tests.py results results/diagnostics/attr8/crossfit_attr8    # on a copy of the metrics

Runs, for the test folds r = 2..7: <root>/<chain>/f<r>/<model>_s<seed>, see RUNS.

The procedure is that of crossfit_tests.py. For a model and a fold, the score is the test macro-AP at
the model's own best validation epoch, averaged over the fold's seeds; a seed is used only if the
model has it on all six folds. A comparison is a signed sum of models; it is formed in every fold and
tested over the six folds with a paired two-sided t-test (95% interval, p). Holm's correction is
applied inside each family (6, 3 and 4 tests). Decision rules and predictions: PROJECT_LOG.md, entry
of 12-07 21:43, written before these runs existed.

Also listed, without a test: the training loss of both tasks in the last epoch (the permuted labels
change what the instrument loss can learn, so its size is reported).

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

FOLDS = [2, 3, 4, 5, 6, 7]
X, B, M, A = "v12_xfit", "v13_xfit_b4s", "v14_xfit_more", "v15_attr8"
# model: {seed: root of the run}
RUNS = {"b1_inst": {0: X, 1: X}, "b1_genre": {0: X, 1: X}, "b3": {0: X, 1: X}, "b4": {0: X, 1: X},
        "b4_inst": {0: B, 1: B}, "b2": {0: M, 1: M},
        "b3_instblock": {0: A, 1: A}, "b3_shufinst": {0: A, 1: A}, "b4_routeall": {0: A, 1: A}, "b2_gs03": {0: A, 1: A}}
NEW = ("b3_instblock", "b3_shufinst", "b4_routeall", "b2_gs03")
BOTH = ("inst", "genre")
TASKS = {"b1_inst": ("inst",), "b4_inst": ("inst",), "b1_genre": ("genre",), "b3": BOTH, "b4": BOTH, "b2": BOTH,
         "b3_instblock": BOTH, "b3_shufinst": BOTH, "b4_routeall": BOTH, "b2_gs03": BOTH}
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"),
           "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5"),
           "all10": ("Genre macro-AP (all 10)", "genre", "macro_ap")}
C, D, E = "8c", "8d", "8e"
IB, SH = "B3, instrument gradient kept out of the encoder", "B3, instrument labels permuted"
RA, GS = "B4, genre gradient kept out of the encoder", "B2, genre gradient on the encoder x 0.3"
# (family, label, metric, comparison as [(sign, model), ...])
TESTS = [(C, "G1  B3 − " + IB, "top5", [(1, "b3"), (-1, "b3_instblock")]),
         (C, "G2  B3 − " + SH, "top5", [(1, "b3"), (-1, "b3_shufinst")]),
         (C, "G3  " + IB + " − B1", "top5", [(1, "b3_instblock"), (-1, "b1_genre")]),
         (C, "G4  " + SH + " − B1", "top5", [(1, "b3_shufinst"), (-1, "b1_genre")]),
         (C, "G5  B3 − " + IB, "all10", [(1, "b3"), (-1, "b3_instblock")]),
         (C, "G6  B3 − " + SH, "all10", [(1, "b3"), (-1, "b3_shufinst")]),
         (D, "D1  " + RA + " − B4", "inst", [(1, "b4_routeall"), (-1, "b4")]),
         (D, "D2  " + RA + " − instrument branch of B4 alone", "inst", [(1, "b4_routeall"), (-1, "b4_inst")]),
         (D, "D3  " + RA + " − B4", "top5", [(1, "b4_routeall"), (-1, "b4")]),
         (E, "E1  " + GS + " − B2", "inst", [(1, "b2_gs03"), (-1, "b2")]),
         (E, "E2  " + GS + " − B1", "inst", [(1, "b2_gs03"), (-1, "b1_inst")]),
         (E, "E3  " + GS + " − B1", "top5", [(1, "b2_gs03"), (-1, "b1_genre")]),
         (E, "E4  " + GS + " − B2", "top5", [(1, "b2_gs03"), (-1, "b2")])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder with v12_xfit/, v13_xfit_b4s/, v14_xfit_more/ and v15_attr8/ (runs or results)")
    p.add_argument("out")
    a = p.parse_args()
    cache = {}

    def run(model, fold, seed):
        """metrics.json of a finished run, None if the run is missing or not finished."""
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(a.root, RUNS[model][seed], f"f{fold}", f"{model}_s{seed}", "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    def seeds_used(model):
        return [s for s in RUNS[model] if all(run(model, f, s) is not None for f in FOLDS)]

    def scores(model, metric):
        """Per fold: mean over the usable seeds; None if no seed is complete on all folds."""
        _, task, key = METRICS[metric]
        seeds = seeds_used(model)
        if not seeds:
            return None
        return np.array([np.mean([run(model, f, s)["best"][task]["test"][key] for s in seeds]) for f in FOLDS])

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
        return {"folds": FOLDS, "seeds": used, "d": d.tolist(), "diff": float(d.mean()), "sd": float(d.std(ddof=1)),
                "lo": float(d.mean() - half), "hi": float(d.mean() + half), "t": float(d.mean() / se),
                "p": float(2 * stats.t.sf(abs(d.mean() / se), k - 1)), "positive": int((d > 0).sum())}

    rows = [{"family": family, "comparison": label, "metric": METRICS[metric][0],
             "terms": [f"{'+' if sign > 0 else '-'}{model}" for sign, model in terms], "result": paired(terms, metric)}
            for family, label, metric, terms in TESTS]
    sizes = {}
    for family in (C, D, E):                                 # Holm step-down inside each family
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
    losses = {}       # last-epoch training loss per task, mean over folds and usable seeds
    for model in ("b3", "b3_instblock", "b3_shufinst"):
        seeds = seeds_used(model)
        if seeds:
            losses[model] = {t: float(np.mean([run(model, f, s)["epochs"][-1]["loss"][t] for f in FOLDS for s in seeds]))
                             for t in BOTH}
    n_new = sum(run(m, f, s) is not None for m in NEW for s in RUNS[m] for f in FOLDS)
    n_old = sum(run(m, f, s) is not None for m in RUNS if m not in NEW for s in RUNS[m] for f in FOLDS)
    json.dump({"folds": FOLDS, "n_finished_runs_new": n_new, "n_finished_runs_earlier_used": n_old,
               "family_sizes": sizes, "tests": rows, "last_epoch_training_loss": losses,
               "scores": {k: {"seeds": v[0], "per_fold": v[1]} for k, v in table.items()}},
              open(a.out + ".json", "w"), indent=1)

    def cells(r):
        c = r["result"]
        if c is None:
            return "| not complete | | | | |"
        seeds = ", ".join(f"{m} {len(s)}" for m, s in c["seeds"].items())
        num = f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")
        return f"| {seeds} | {num} | {c['holm']:.4f} | {c['positive']} of {len(c['d'])} |"

    md = ["# Eighth round for the report: supplements to the attribution, on the new folds\n",
          "Generated by `scripts/crossfit_attr8_tests.py`; do not edit by hand. No pretraining; the six folds cut from "
          "the training set of the stored split (rotations 2-7). For a fold, a model's score is its test macro-AP at "
          "its own best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and "
          "tested over the folds with a paired two-sided t-test (95% interval, p). Holm's correction is inside each "
          f"family ({', '.join(f'{k}: {v} tests' for k, v in sizes.items())}). All three families are exploratory. "
          f"{n_new} of 48 new runs and {n_old} of the 72 earlier runs that the comparisons use are finished.\n",
          "| Family | Comparison | Metric | Seeds per model | Estimate | 95% interval | p | Holm | Folds above zero |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['family']} | {r['comparison']} | {r['metric']} {cells(r)}" for r in rows]
    md += ["", "## Training loss in the last epoch (mean over folds and seeds; no test)\n",
           "| Model | Instrument loss | Genre loss |", "|---|---|---|"]
    md += [f"| {m} | {v['inst']:.4f} | {v['genre']:.4f} |" for m, v in losses.items()]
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
