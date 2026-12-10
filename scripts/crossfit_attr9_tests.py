"""Tests of the ninth round for the report (attr9_runs.txt) on the six new folds: what the genre loss
changes in the encoder. No pretraining. Both families are exploratory.

    9b  an auxiliary head on the note states predicts four statistics of the note's part
        (b3_auxpart, b1_inst_auxpart) or, as the control, of the whole window (b3_auxscore):
        does keeping that information in the encoder shrink the instrument cost of sharing?
    9c  two more input fields per note, relative to the previous note of the same part (b3_ctx,
        b1_inst_ctx) or of a pseudo-random group of the same size (b3_ctxshuf)

Usage (from the project root; reads metrics.json and the first line of train.log, no GPU):
    python -I code_v24/crossfit_attr9_tests.py runs runs/diagnostics/attr9/crossfit_attr9      # on the server
    python scripts/crossfit_attr9_tests.py results results/diagnostics/attr9/crossfit_attr9    # on a copy of the metrics
    ... --families 9b        only the tests of one family (the other is not read)

Runs, for the test folds r = 2..7: <root>/<chain>/f<r>/<model>_s<seed>, see RUNS.

The procedure is that of crossfit_tests.py. For a model and a fold, the score is the test macro-AP at
the model's own best validation epoch, averaged over the fold's seeds; a seed is used only if the
model has it on all six folds. A comparison is a signed sum of models; it is formed in every fold and
tested over the six folds with a paired two-sided t-test (95% interval, p). Holm's correction is
applied inside each family (6 and 5 tests). Next to it, the p of the same test with the variance of
the mean multiplied by 1 + n * n_test / n_train (the overlap of the folds, as in
crossfit_sensitivity.py); the verdicts follow Holm's p. Decision rules and predictions:
PROJECT_LOG.md, entries of 12-09 01:59 and 02:03, written before these runs existed.

Also listed, without a test: the auxiliary loss in the last epoch.

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os
import re

import numpy as np
from scipy import stats

FOLDS = [2, 3, 4, 5, 6, 7]
X, A = "v12_xfit", "v16_attr9"
# model: {seed: root of the run}
RUNS = {"b1_inst": {0: X, 1: X}, "b1_genre": {0: X, 1: X}, "b3": {0: X, 1: X},
        "b3_auxpart": {0: A, 1: A}, "b3_auxscore": {0: A, 1: A}, "b1_inst_auxpart": {0: A, 1: A},
        "b3_ctx": {0: A, 1: A}, "b3_ctxshuf": {0: A, 1: A}, "b1_inst_ctx": {0: A, 1: A}}
NEW = {"9b": ("b3_auxpart", "b3_auxscore", "b1_inst_auxpart"), "9c": ("b3_ctx", "b3_ctxshuf", "b1_inst_ctx")}
BOTH = ("inst", "genre")
TASKS = {"b1_inst": ("inst",), "b1_genre": ("genre",), "b3": BOTH, "b3_auxpart": BOTH, "b3_auxscore": BOTH,
         "b1_inst_auxpart": ("inst",), "b3_ctx": BOTH, "b3_ctxshuf": BOTH, "b1_inst_ctx": ("inst",)}
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"),
           "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5"),
           "all10": ("Genre macro-AP (all 10)", "genre", "macro_ap")}
P, S, PI = "B3 + part statistics", "B3 + window statistics", "B1 + part statistics"
CX, CS, CI = "B3 + part context", "B3 + context of shuffled groups", "B1 + part context"
COST = [(-1, "b3"), (1, "b1_inst")]
# (family, label, metric, comparison as [(sign, model), ...])
TESTS = [("9b", "A1  " + P + " − B3", "inst", [(1, "b3_auxpart"), (-1, "b3")]),
         ("9b", "A2  (" + P + " − " + PI + ") − (B3 − B1): change of the cost", "inst",
          [(1, "b3_auxpart"), (-1, "b1_inst_auxpart")] + COST),
         ("9b", "A3  " + P + " − " + S, "inst", [(1, "b3_auxpart"), (-1, "b3_auxscore")]),
         ("9b", "A4  " + PI + " − B1", "inst", [(1, "b1_inst_auxpart"), (-1, "b1_inst")]),
         ("9b", "A5  " + P + " − B3", "top5", [(1, "b3_auxpart"), (-1, "b3")]),
         ("9b", "A6  " + P + " − B1: cost left", "inst", [(1, "b3_auxpart"), (-1, "b1_inst")]),
         ("9c", "C1  " + CX + " − B3", "inst", [(1, "b3_ctx"), (-1, "b3")]),
         ("9c", "C2  (" + CX + " − " + CI + ") − (B3 − B1): change of the cost", "inst",
          [(1, "b3_ctx"), (-1, "b1_inst_ctx")] + COST),
         ("9c", "C3  " + CX + " − " + CS, "inst", [(1, "b3_ctx"), (-1, "b3_ctxshuf")]),
         ("9c", "C4  " + CI + " − B1", "inst", [(1, "b1_inst_ctx"), (-1, "b1_inst")]),
         ("9c", "C5  " + CX + " − B3", "top5", [(1, "b3_ctx"), (-1, "b3")])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder with v12_xfit/ and v16_attr9/ (runs or results)")
    p.add_argument("out")
    p.add_argument("--families", nargs="+", default=["9b", "9c"], choices=["9b", "9c"])
    a = p.parse_args()
    cache = {}
    models = ["b1_inst", "b1_genre", "b3"] + [m for f in a.families for m in NEW[f]]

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

    ratios = []       # test scores / train scores of every rotation, for the overlap correction
    for f in FOLDS:
        line = open(os.path.join(a.root, X, f"f{f}", "b3_s0", "train.log"), encoding="utf-8").readline()
        m = re.match(rf"fold {f}: train (\d+), validation (\d+), test (\d+) scores", line)
        ratios.append(int(m.group(3)) / int(m.group(1)))
    inflate = 1 + len(FOLDS) * float(np.mean(ratios))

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
                "p": float(2 * stats.t.sf(abs(d.mean() / se), k - 1)),
                "p_overlap": float(2 * stats.t.sf(abs(d.mean() / se) / np.sqrt(inflate), k - 1)),
                "positive": int((d > 0).sum())}

    rows = [{"family": family, "comparison": label, "metric": METRICS[metric][0],
             "terms": [f"{'+' if sign > 0 else '-'}{model}" for sign, model in terms], "result": paired(terms, metric)}
            for family, label, metric, terms in TESTS if family in a.families]
    sizes = {}
    for family in a.families:                                # Holm step-down inside each family
        fam = [r for r in rows if r["family"] == family and r["result"]]
        sizes[family], running = len(fam), 0.0
        for rank, i in enumerate(sorted(range(len(fam)), key=lambda i: fam[i]["result"]["p"])):
            running = max(running, min(1.0, (len(fam) - rank) * fam[i]["result"]["p"]))
            fam[i]["result"]["holm"] = running

    table = {}        # per test fold: every model and metric, mean over the usable seeds
    for model in models:
        for metric, (_, task, _) in METRICS.items():
            if task in TASKS[model] and scores(model, metric) is not None:
                table[f"{model}|{metric}"] = (seeds_used(model), scores(model, metric).tolist())
    aux = {}          # auxiliary loss (standardised squared error) in the first and in the last epoch
    for model in models:
        seeds = seeds_used(model)
        if seeds and "aux_loss" in run(model, FOLDS[0], seeds[0])["epochs"][-1]:
            aux[model] = [float(np.mean([run(model, f, s)["epochs"][e]["aux_loss"] for f in FOLDS for s in seeds]))
                          for e in (0, -1)]
    new = [m for f in a.families for m in NEW[f]]
    n_new = sum(run(m, f, s) is not None for m in new for s in RUNS[m] for f in FOLDS)
    n_old = sum(run(m, f, s) is not None for m in ("b1_inst", "b1_genre", "b3") for s in RUNS[m] for f in FOLDS)
    json.dump({"folds": FOLDS, "families": a.families, "n_finished_runs_new": n_new, "n_finished_runs_earlier_used": n_old,
               "family_sizes": sizes, "variance_factor_overlap": inflate, "tests": rows, "aux_loss_first_last_epoch": aux,
               "scores": {k: {"seeds": v[0], "per_fold": v[1]} for k, v in table.items()}},
              open(a.out + ".json", "w"), indent=1)

    def cells(r):
        c = r["result"]
        if c is None:
            return "| not complete | | | | | |"
        seeds = ", ".join(f"{m} {len(s)}" for m, s in c["seeds"].items())
        num = f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")
        return f"| {seeds} | {num} | {c['holm']:.4f} | {c['p_overlap']:.4f} | {c['positive']} of {len(c['d'])} |"

    md = ["# Ninth round for the report: what the genre loss changes in the encoder, on the new folds\n",
          "Generated by `scripts/crossfit_attr9_tests.py`; do not edit by hand. No pretraining; the six folds cut from "
          "the training set of the stored split (rotations 2-7). For a fold, a model's score is its test macro-AP at "
          "its own best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and "
          "tested over the folds with a paired two-sided t-test (95% interval, p). Holm's correction is inside each "
          f"family ({', '.join(f'{k}: {v} tests' for k, v in sizes.items())}). Overlap p: the same test with the "
          f"variance of the mean multiplied by {inflate:.3f} for the overlap of the training sets. Both families are "
          f"exploratory. {n_new} of {12 * len(new)} new runs and {n_old} of the 36 earlier runs that the comparisons "
          "use are finished.\n",
          "| Family | Comparison | Metric | Seeds per model | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['family']} | {r['comparison']} | {r['metric']} {cells(r)}" for r in rows]
    if aux:
        md += ["", "## Auxiliary loss (standardised squared error; mean over folds and seeds; no test)\n",
               "| Model | First epoch | Last epoch |", "|---|---|---|"]
        md += [f"| {m} | {v[0]:.4f} | {v[1]:.4f} |" for m, v in aux.items()]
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
