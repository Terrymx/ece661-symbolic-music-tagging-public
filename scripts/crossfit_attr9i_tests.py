"""Tests of 9i (attr9i_runs.txt) on the six new folds: which part of the genre labels brings the instrument
cost of sharing, the classical column or the other nine? No pretraining. Exploratory.

    b3_genrecl     B3, the genre loss covers the classical column only
    b3_genrenocl   B3, the genre loss covers the nine columns other than classical

Usage (from the project root; reads metrics.json, the first line of train.log and, where they are, grad_gram.npz):
    python -I code_v26/crossfit_attr9i_tests.py runs runs/diagnostics/attr9/crossfit_attr9i       # on the server
    python scripts/crossfit_attr9i_tests.py results results/diagnostics/attr9/crossfit_attr9i     # on a copy of the metrics

The procedure is that of crossfit_attr9h_tests.py: per model and fold the instrument test macro-AP at the model's
own best validation epoch, averaged over the fold's seeds; a comparison is formed in every fold and tested over
the six folds with a paired two-sided t-test; Holm over the 5 tests; next to it the p with the variance of the
mean multiplied by 1 + n * n_test / n_train. The verdict follows the rule written down before the switch existed
(PROJECT_LOG.md, 12-10 13:20). "Holds" = Holm p < 0.05; "includes zero" = the uncorrected 95% interval does.
    classical column     I4 < 0 holds, I3 includes zero, I5 < 0 holds
    other nine columns   I3 < 0 holds, I4 includes zero, I5 > 0 holds
    both parts           I3 < 0 and I4 < 0 hold
    neither alone        I3 and I4 include zero, I1 > 0 and I2 > 0 hold
    not resolved         anything else
    size of the gradient where a verdict rests on an interval that includes zero and that configuration's ratio of
                         the genre to the instrument gradient norm (shared encoder, all epochs, mean over its runs) is
                         below half of the reference of B3, the verdict is "not resolved (small genre gradient)"
The gradients come from grad_gram.npz (--grad-cos-every; measures of grad_report.py). The npz files stay on the
server: there the summaries are written to <out>_grad.json, and a copy of the metrics is read with that file.

Writes <out>.md, <out>.json and, on the server, <out>_grad.json.
"""
import json
import os
import re
import sys

import numpy as np
from scipy import stats

FOLDS = [2, 3, 4, 5, 6, 7]
SEEDS = [0, 1]
X, I = "v12_xfit", "v18_attr9i"
RUNS = {"b1_inst": X, "b3": X, "b3_genrecl": I, "b3_genrenocl": I}
NAMES = {"b1_inst": "Instrument-only B1", "b3": "B3", "b3_genrecl": "B3, genre loss on classical only",
         "b3_genrenocl": "B3, genre loss without classical"}
JOINT, NEW = ("b3", "b3_genrecl", "b3_genrenocl"), ("b3_genrecl", "b3_genrenocl")
TESTS = [("I1", "B3, genre loss without classical − B3", [(1, "b3_genrenocl"), (-1, "b3")]),
         ("I2", "B3, genre loss on classical only − B3", [(1, "b3_genrecl"), (-1, "b3")]),
         ("I3", "B3, genre loss without classical − B1: cost left", [(1, "b3_genrenocl"), (-1, "b1_inst")]),
         ("I4", "B3, genre loss on classical only − B1: cost left", [(1, "b3_genrecl"), (-1, "b1_inst")]),
         ("I5", "Classical only − without classical", [(1, "b3_genrecl"), (-1, "b3_genrenocl")])]
REFERENCE = ("v5_mech_nopre", "grad_b3", [0, 1, 2])      # B3 on the stored split, gradients every 25 steps
REFERENCE_RATIO = 1.257                                   # the same runs in results/diagnostics/mechanism/gradients.md
PHASES = [("1", 1, 1), ("2–5", 2, 5), ("6–10", 6, 10), ("11–20", 11, 20)]
GRAD = [("ratio", "Norm genre / instrument"), ("same", "Cosine, whole batch"), ("negative", "Steps with negative cosine"),
        ("expected", "Cosine of the expected gradients")]


def verdict(t, ratio, reference):
    """The rule written down before the switch existed. t: results by test name; ratio: norm ratio by configuration."""
    holds = lambda n, sign: sign * t[n]["diff"] > 0 and t[n]["holm"] < 0.05      # noqa: E731
    zero = lambda n: t[n]["lo"] <= 0 <= t[n]["hi"]                                # noqa: E731
    small = {m: ratio[m] < 0.5 * reference for m in NEW}
    reading, rests_on = "not resolved", []
    if holds("I3", -1) and holds("I4", -1):
        reading = "both parts cost on their own"
    elif holds("I4", -1) and zero("I3") and holds("I5", -1):
        reading, rests_on = "the cost comes with the classical column", ["b3_genrenocl"]
    elif holds("I3", -1) and zero("I4") and holds("I5", 1):
        reading, rests_on = "the cost comes with the other nine columns", ["b3_genrecl"]
    elif zero("I3") and zero("I4") and holds("I1", 1) and holds("I2", 1):
        reading, rests_on = "neither part alone is shown to cost", list(NEW)
    before = reading
    if any(small[m] for m in rests_on):
        reading = "not resolved (small genre gradient)"
    return {"reading": reading, "before_the_gradient_rule": before, "reference_ratio": reference, "ratio": ratio,
            "below_half_of_reference": small, "i5_holds": bool(t["I5"]["holm"] < 0.05)}


def gradients(root, out):
    """Summaries of the recorded task gradients on the shared encoder, per configuration and for the reference."""
    path = out + "_grad.json"
    if not os.path.exists(os.path.join(root, I, f"f{FOLDS[0]}", f"{NEW[0]}_s{SEEDS[0]}", "grad_gram.npz")):
        return json.load(open(path, encoding="utf-8"))            # a copy of the metrics: the summaries made on the server
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import grad_report as G
    np.seterr(divide="ignore", invalid="ignore")

    def one(folder):
        r = G.load(os.path.join(folder, "grad_gram.npz"))
        enc = [i for i, n in enumerate(r["groups"]) if n != "shared pooling"]
        m = G.measures(r["K"][:, enc].sum(1), r["share"])
        s = {"all": G.summarise(m, np.ones(len(r["epoch"]), bool)), "steps": r["steps"], "dropped": r["dropped"]}
        s.update({name: G.summarise(m, (r["epoch"] >= lo) & (r["epoch"] <= hi)) for name, lo, hi in PHASES})
        return s

    res = {m: [one(os.path.join(root, I, f"f{f}", f"{m}_s{s}")) for f in FOLDS for s in SEEDS] for m in NEW}
    folder, prefix, seeds = REFERENCE
    if all(os.path.exists(os.path.join(root, folder, f"{prefix}_s{s}", "grad_gram.npz")) for s in seeds):
        res["b3"] = [one(os.path.join(root, folder, f"{prefix}_s{s}")) for s in seeds]
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    return res


def main():
    root, out = sys.argv[1], sys.argv[2]
    cache = {}

    def run(model, fold, seed):
        key = (model, fold, seed)
        if key not in cache:
            f = os.path.join(root, RUNS[model], f"f{fold}", f"{model}_s{seed}", "metrics.json")
            m = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
            cache[key] = m if m and len(m["epochs"]) == m["config"]["epochs"] else None
        return cache[key]

    for model in RUNS:
        missing = [(f, s) for s in SEEDS for f in FOLDS if run(model, f, s) is None]
        assert not missing, f"{model}: not finished on (fold, seed) {missing}"
    for model, keep, drop in (("b3_genrecl", "classical", ""), ("b3_genrenocl", "", "classical")):   # the runs are what the list says
        for f in FOLDS:
            for s in SEEDS:
                c = run(model, f, s)["config"]
                assert (c["genre_keep"], c["genre_drop"], c["fold"], c["seed"], c["model"]) == (keep, drop, f, s, "b3"), (model, f, s)

    def scores(model):
        return np.array([np.mean([run(model, f, s)["best"]["inst"]["test"]["macro_ap"] for s in SEEDS]) for f in FOLDS])

    ratios = []
    for f in FOLDS:
        line = open(os.path.join(root, X, f"f{f}", "b3_s0", "train.log"), encoding="utf-8").readline()
        m = re.match(rf"fold {f}: train (\d+), validation (\d+), test (\d+) scores", line)
        ratios.append(int(m.group(3)) / int(m.group(1)))
    inflate = 1 + len(FOLDS) * float(np.mean(ratios))

    def paired(terms):
        d = sum(sign * scores(model) for sign, model in terms)
        k = len(d)
        se = d.std(ddof=1) / np.sqrt(k)
        half = stats.t.ppf(0.975, k - 1) * se
        tval = d.mean() / se if se > 0 else 0.0 if d.mean() == 0 else np.inf      # identical scores in every fold: p = 1
        return {"d": d.tolist(), "diff": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
                "p": float(2 * stats.t.sf(abs(tval), k - 1)),
                "p_overlap": float(2 * stats.t.sf(abs(tval) / np.sqrt(inflate), k - 1)), "positive": int((d > 0).sum())}

    tests = {name: dict(paired(terms), comparison=label) for name, label, terms in TESTS}
    running = 0.0
    order = sorted(tests, key=lambda n: tests[n]["p"])
    for rank, n in enumerate(order):                       # Holm step-down over the 5 tests
        running = max(running, min(1.0, (len(order) - rank) * tests[n]["p"]))
        tests[n]["holm"] = running
    cost = paired([(1, "b1_inst"), (-1, "b3")])

    grad = gradients(root, out)
    gmean = lambda m, part, k: float(np.nanmean([r[part][k] for r in grad[m]]))            # noqa: E731
    reference = gmean("b3", "all", "ratio") if "b3" in grad else REFERENCE_RATIO
    v = verdict(tests, {m: gmean(m, "all", "ratio") for m in NEW}, reference)

    mean = lambda model, f: float(np.nanmean([f(run(model, r, s)) for r in FOLDS for s in SEEDS]))   # noqa: E731
    check = {m: {"inst_loss_first": mean(m, lambda x: x["epochs"][0]["loss"]["inst"]),
                 "inst_loss_last": mean(m, lambda x: x["epochs"][-1]["loss"]["inst"]),
                 "inst_best_epoch": mean(m, lambda x: x["best"]["inst"]["epoch"])} for m in RUNS}
    tag_ap = lambda x: [t["ap"] for t in x["best"]["genre"]["test"]["per_tag"].values()]       # noqa: E731
    for m in JOINT:
        assert list(run(m, 2, 0)["best"]["genre"]["test"]["per_tag"])[0] == "classical"
        check[m].update(genre_loss_first=mean(m, lambda x: x["epochs"][0]["loss"]["genre"]),
                        genre_loss_last=mean(m, lambda x: x["epochs"][-1]["loss"]["genre"]),
                        genre_best_epoch=mean(m, lambda x: x["best"]["genre"]["epoch"]),
                        classical_ap=mean(m, lambda x: tag_ap(x)[0]),
                        other_nine_ap=mean(m, lambda x: float(np.nanmean(tag_ap(x)[1:]))),
                        soundtrack_folk_rock_pop_ap=mean(m, lambda x: float(np.nanmean(tag_ap(x)[1:5]))))
    table = {m: scores(m).tolist() for m in RUNS}
    json.dump({"folds": FOLDS, "variance_factor_overlap": inflate, "tests": tests, "cost": cost, "verdict": v, "checks": check,
               "gradients": {m: {part: {k: gmean(m, part, k) for k, _ in GRAD} for part in ["all"] + [p[0] for p in PHASES]}
                             for m in grad}, "gradient_runs": {m: len(grad[m]) for m in grad},
               "scores_per_fold": table}, open(out + ".json", "w", encoding="utf-8"), indent=1)

    num = lambda c: f"{c['diff']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.4f}".replace("-", "−")   # noqa: E731
    md = ["# Ninth round, 9i: which part of the genre labels brings the cost, classical or the other nine columns?\n",
          "Generated by `scripts/crossfit_attr9i_tests.py`; do not edit by hand. No pretraining; the six folds cut from the "
          "training set of the stored split (rotations 2-7), 2 seeds per model and fold. A model's score in a fold is its "
          "instrument test macro-AP at its own best validation epoch, averaged over the two seeds; a comparison is formed in "
          "every fold and tested over the folds with a paired two-sided t-test. Holm over the 5 tests. Overlap p: the same test "
          f"with the variance of the mean multiplied by {inflate:.3f}. Exploratory; tests, rule and predictions were written "
          "down before the switch existed.\n",
          "| | Comparison (instrument macro-AP) | Estimate | 95% interval | p | Holm | Overlap p | Folds above zero |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {c['comparison']} | {num(c)} | {c['holm']:.4f} | {c['p_overlap']:.4f} | {c['positive']} of 6 |" for n, c in tests.items()]
    md += [f"| – | B1 − B3: the cost on these folds (not in the family) | {num(cost)} | – | {cost['p_overlap']:.4f} | {cost['positive']} of 6 |", "",
           f"**Reading by the rule: {v['reading']}.** Before the rule on the size of the gradient: {v['before_the_gradient_rule']}. "
           f"Ratio of the genre to the instrument gradient norm on the shared encoder: classical only {v['ratio']['b3_genrecl']:.3f}, "
           f"without classical {v['ratio']['b3_genrenocl']:.3f}; reference of B3 {v['reference_ratio']:.3f} "
           f"({'its three runs on the stored split, recomputed' if 'b3' in grad else 'from the earlier report'}), "
           f"half of it {0.5 * v['reference_ratio']:.3f}.", "",
           "## Checks (mean over folds and seeds; no test)\n",
           "| Model | Instrument training loss, epoch 1 | Last epoch | Best epoch for instruments | Genre training loss, epoch 1 | Last epoch | "
           "Best epoch for genre | Test AP, classical | Test AP, mean of the other nine | Test AP, mean of soundtrack, folk, rock, pop |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for m, c in check.items():
        g = (f"{c['genre_loss_first']:.4f} | {c['genre_loss_last']:.4f} | {c['genre_best_epoch']:.1f} | {c['classical_ap']:.4f} | "
             f"{c['other_nine_ap']:.4f} | {c['soundtrack_folk_rock_pop_ap']:.4f}" if m in JOINT else "– | – | – | – | – | –")
        md.append(f"| {NAMES[m]} | {c['inst_loss_first']:.4f} | {c['inst_loss_last']:.4f} | {c['inst_best_epoch']:.1f} | {g} |")
    md += ["", "The genre training loss is the mean over the cells the loss covers, so it is not the same quantity in the three "
           "rows. The genre scores of the two new configurations are read at the epoch with the best validation macro-AP over "
           "the columns their loss covers, those of B3 at its best epoch over all ten; columns a loss does not cover are "
           "outputs of an untrained head.", "",
           "## Task gradients on the shared encoder (recorded every 50 steps; B3: its runs on the stored split, every 25 steps)\n",
           "| Model | Runs | " + " | ".join(label for _, label in GRAD) + " | " + " | ".join(f"Norm ratio, epochs {p[0]}" for p in PHASES) + " |",
           "|---|---|" + "---|" * (len(GRAD) + len(PHASES))]
    for m in [x for x in JOINT if x in grad]:
        cells = [f"{100 * gmean(m, 'all', k):.0f}%" if k == "negative" else f"{gmean(m, 'all', k):+.3f}".replace("-", "−") if k != "ratio"
                 else f"{gmean(m, 'all', k):.3f}" for k, _ in GRAD]
        md.append(f"| {NAMES[m]} | {len(grad[m])} | " + " | ".join(cells) + " | " + " | ".join(f"{gmean(m, p[0], 'ratio'):.3f}" for p in PHASES) + " |")
    md += ["", "## Scores per test fold (instrument macro-AP)\n", "| Model | " + " | ".join(f"Fold {f}" for f in FOLDS) + " | Mean |",
           "|---|" + "---|" * 7]
    for m, per in table.items():
        md.append(f"| {NAMES[m]} | " + " | ".join(f"{x:.4f}" for x in per) + f" | {np.mean(per):.4f} |")
    open(out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
