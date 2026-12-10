"""Tests of the supplement to the seventh round for the report: on the six folds that no model had
been evaluated on, the joint B4 against the two branches of B4 trained alone (xfit_b4s_runs.txt).
No pretraining.

Usage (from the project root; reads metrics.json only, no GPU):
    python -I code_v19/crossfit_b4s_tests.py runs runs/diagnostics/xfit_b4s/crossfit_b4s      # on the server
    python scripts/crossfit_b4s_tests.py results results/diagnostics/xfit_b4s/crossfit_b4s    # on a copy of the metrics

Runs, for the test folds r = 2..7 and the seeds 0 and 1:
    <root>/v12_xfit/f<r>/<model>_s<seed>        b4, b3, b1_inst, b1_genre (the seventh round)
    <root>/v13_xfit_b4s/f<r>/<model>_s<seed>    b4_inst, b4_genre (the supplement)

The procedure is that of crossfit_tests.py. For a model and a fold, the score is the test macro-AP at
the model's own best validation epoch, averaged over the fold's seeds; a seed is used only if the
model has it on all six folds. A comparison is a signed sum of models, for example
(b4 - b4_inst) - (b3 - b1_inst); it is formed in every fold and tested over the six folds with a
paired two-sided t-test (95% interval, p). This covers test-set sampling and training seeds, for
this one corpus.

The primary test stands alone (no correction); Holm's correction is applied inside the secondary
family. The row "reference" repeats the primary test of the seventh round (B3 - B1) for the
side-by-side statement the rules ask for: for these two tests the table says whether p < 0.025
(Bonferroni over the two). Decision rules and predictions: PROJECT_LOG.md, entry of 12-07 02:32,
written before these runs existed and before any result of the seventh round had been looked at.

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

FOLDS, SEEDS = [2, 3, 4, 5, 6, 7], [0, 1]
ROOT = {"b4": "v12_xfit", "b3": "v12_xfit", "b1_inst": "v12_xfit", "b1_genre": "v12_xfit",
        "b4_inst": "v13_xfit_b4s", "b4_genre": "v13_xfit_b4s"}
TASKS = {"b4": ("inst", "genre"), "b3": ("inst", "genre"), "b1_inst": ("inst",), "b4_inst": ("inst",),
         "b1_genre": ("genre",), "b4_genre": ("genre",)}
METRICS = {"inst": ("Instrument macro-AP", "inst", "macro_ap"),
           "top5": ("Genre macro-AP (top 5)", "genre", "macro_ap_top5"),
           "all10": ("Genre macro-AP (all 10)", "genre", "macro_ap")}
# a comparison: [(sign, model), ...]
JOINT_INST, JOINT_GENRE = [(1, "b4"), (-1, "b4_inst")], [(1, "b4"), (-1, "b4_genre")]
FLAT_INST, FLAT_GENRE = [(1, "b3"), (-1, "b1_inst")], [(1, "b3"), (-1, "b1_genre")]


def minus(terms):
    return [(-sign, model) for sign, model in terms]


# (family, label, metric, comparison)
TESTS = [("primary", "Joint B4 − single-task B4", "top5", JOINT_GENRE),
         ("secondary", "Joint B4 − single-task B4", "inst", JOINT_INST),
         ("secondary", "Joint B4 − single-task B4", "all10", JOINT_GENRE),
         ("secondary", "Single-task B4 − B1", "inst", [(1, "b4_inst"), (-1, "b1_inst")]),
         ("secondary", "Single-task B4 − B1", "top5", [(1, "b4_genre"), (-1, "b1_genre")]),
         ("secondary", "(Joint B4 − single-task B4) − (B3 − B1)", "inst", JOINT_INST + minus(FLAT_INST)),
         ("secondary", "(Joint B4 − single-task B4) − (B3 − B1)", "top5", JOINT_GENRE + minus(FLAT_GENRE)),
         ("reference", "B3 − B1 (primary test of the seventh round)", "top5", FLAT_GENRE)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder with v12_xfit/ and v13_xfit_b4s/ (runs or results)")
    p.add_argument("out")
    a = p.parse_args()
    cache = {}

    def best(model, fold, seed):
        """The 'best' block of a finished run, None if the run is missing or not finished."""
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(a.root, ROOT[model], f"f{fold}", f"{model}_s{seed}", "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m["best"] if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    def seeds_used(model):
        return [s for s in SEEDS if all(best(model, f, s) is not None for f in FOLDS)]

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
                "p_below_0.025": bool(pv < 0.025), "positive": int((d > 0).sum())}

    rows = [{"family": family, "comparison": label, "metric": METRICS[metric][0],
             "terms": [f"{'+' if sign > 0 else '-'}{model}" for sign, model in terms], "result": paired(terms, metric)}
            for family, label, metric, terms in TESTS]
    sec = [r for r in rows if r["family"] == "secondary" and r["result"]]
    running = 0.0
    for rank, i in enumerate(sorted(range(len(sec)), key=lambda i: sec[i]["result"]["p"])):   # Holm step-down
        running = max(running, min(1.0, (len(sec) - rank) * sec[i]["result"]["p"]))
        sec[i]["result"]["holm"] = running

    table = {}        # per test fold: every model and metric, mean over the usable seeds
    for model, tasks in TASKS.items():
        for metric, (_, task, _) in METRICS.items():
            if task in tasks and scores(model, metric) is not None:
                table[f"{model}|{metric}"] = (seeds_used(model), scores(model, metric).tolist())
    n_new = sum(best(m, f, s) is not None for m in ("b4_inst", "b4_genre") for f in FOLDS for s in SEEDS)
    n_old = sum(best(m, f, s) is not None for m in ("b4", "b3", "b1_inst", "b1_genre") for f in FOLDS for s in SEEDS)
    json.dump({"folds": FOLDS, "n_finished_runs_supplement": n_new, "n_finished_runs_seventh_round_used": n_old,
               "n_secondary": len(sec), "tests": rows,
               "scores": {k: {"seeds": v[0], "per_fold": v[1]} for k, v in table.items()}},
              open(a.out + ".json", "w"), indent=1)

    def cells(r):
        c = r["result"]
        if c is None:
            return "| not complete | | | | |"
        seeds = ", ".join(f"{m} {len(s)}" for m, s in c["seeds"].items())
        last = format(c["holm"], ".4f") if "holm" in c else f"alone; p < 0.025: {'yes' if c['p_below_0.025'] else 'no'}"
        num = f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")
        return f"| {seeds} | {num} | {last} | {c['positive']} of {len(c['d'])} |"

    md = ["# Supplement to the seventh round for the report: the joint B4 against its two branches trained alone\n",
          "Generated by `scripts/crossfit_b4s_tests.py`; do not edit by hand. No pretraining; the six folds cut from "
          "the training set of the stored split (rotations 2-7). For a fold, a model's score is its test macro-AP at "
          "its own best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and "
          "tested over the folds with a paired two-sided t-test (95% interval, p). The primary test stands alone; "
          f"Holm's correction is inside the secondary family ({len(sec)} tests). The last row repeats the primary test "
          "of the seventh round; for it and for the primary test here the table says whether p < 0.025 (Bonferroni "
          f"over the two). {n_new} of 24 runs of the supplement and {n_old} of the 48 runs of the seventh round that "
          "the comparisons use are finished.\n",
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
