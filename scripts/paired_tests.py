"""Paired bootstrap tests on the saved test predictions.

Usage (on the server, from the project root; CPU only):
    python -I code_v3/paired_tests.py data/processed runs/diagnostics/paired_tests \
        --nopre runs/v2_sweep_main --pre runs/v3_sweep_main \
        --nopre-le runs/v2_sweep_labeleff --pre-le runs/v3_sweep_labeleff

Every run saved its test scores at its best validation epoch (test_scores_<task>.npy).
For a comparison "A - B" we resample the test set's WORK GROUPS with replacement (scores
of one work are not independent) and recompute macro-AP of every run on the same
resample, so the two models are compared on identical data (paired). Two intervals:
  - "test": the seeds of each model are averaged; only the test set is resampled;
  - "test+seed": in addition the seeds of each model are drawn with replacement in each
    resample, which adds the training-seed variation (crudely: there are few seeds).
p is two-sided: twice the share of resamples on the other side of zero, counted as
(k + 1) / (resamples + 1) so that it is never zero. The Holm column corrects the
test+seed p-values for multiple comparisons over the headline metrics (instrument
macro-AP and genre macro-AP on the top 5 genres) of ALL comparisons in the file.
--seeds selects the training seeds (every listed seed must exist for every model).
Writes <out>.json and <out>.md. Needs numpy only.
"""
import argparse
import json
import os

import numpy as np

FRACS = ["0.01", "0.03", "0.1", "0.3"]
HEADLINE = ("Instrument macro-AP", "Genre macro-AP (top 5)")


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def two_sided_p(dd):
    k = min(int((dd <= 0).sum()), int((dd >= 0).sum()))
    return min(1.0, 2 * (k + 1) / (len(dd) + 1))


def weighted_ap(y, s, W):
    """Average precision of scores s for labels y under integer sample weights W (B x n)."""
    order = np.argsort(-s, kind="stable")
    s, y, W = s[order], y[order].astype(np.float32), W[:, order].astype(np.float32)
    # examples with the same score enter together: precision is read at the end of each
    # block of equal scores, as in sklearn's average_precision_score
    last = np.append(s[1:] != s[:-1], True)
    tp = np.cumsum(W * y, axis=1)[:, last]
    tot = np.cumsum(W, axis=1)[:, last]
    prec = tp / np.maximum(tot, 1.0)
    npos = tp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(npos > 0, (np.diff(tp, axis=1, prepend=0.0) * prec).sum(1) / npos, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--nopre", default="runs/v2_sweep_main")
    p.add_argument("--pre", default="runs/v3_sweep_main")
    p.add_argument("--nopre-le", default="runs/v2_sweep_labeleff")
    p.add_argument("--pre-le", default="runs/v3_sweep_labeleff")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="training seeds to use")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    d = np.load(os.path.join(a.data, "b0_dataset.npz"), allow_pickle=True)
    te = np.flatnonzero(d["split"] == 2)
    Y = {"inst": d["Y_inst"][te], "genre": d["Y_genre"][te]}
    M = {"inst": np.ones(len(te), bool), "genre": d["genre_mask"][te].astype(bool)}
    rng = np.random.default_rng(a.seed)
    uniq, inv = np.unique(d["group"][te], return_inverse=True)
    draws = rng.integers(0, len(uniq), (a.boot, len(uniq)))
    Wg = np.zeros((a.boot + 1, len(uniq)), np.int16)
    Wg[0] = 1                                             # row 0 = the real test set
    for b in range(a.boot):
        Wg[b + 1] = np.bincount(draws[b], minlength=len(uniq))
    W = Wg[:, inv]                                        # (boot + 1) x n_test
    ns = len(a.seeds)
    seed_draw = rng.integers(0, ns, (a.boot, 2, ns))      # seeds for the two sides of a comparison
    print(f"test scores {len(te)}, work groups {len(uniq)}, resamples {a.boot}, seeds {a.seeds}", flush=True)

    cache = {}

    def run_ap(folder, task):
        """(boot + 1) x n_tags matrix of per-tag AP for one run."""
        key = (folder, task)
        if key not in cache:
            s = np.load(os.path.join(folder, f"test_scores_{task}.npy"))
            m = M[task]
            cache[key] = np.stack([weighted_ap(Y[task][m, j], s[m, j], W[:, m])
                                   for j in range(Y[task].shape[1])], 1)
        return cache[key]

    def metric(root, name, task, tags):
        """n_seeds x (boot + 1): the metric of each seed's run on every resample."""
        folders = [os.path.join(root, f"{name}_s{s}") for s in a.seeds]
        return np.stack([np.nanmean(run_ap(f, task)[:, :tags], 1) for f in folders])

    METRICS = [("Instrument macro-AP", "inst", 12), ("Genre macro-AP (top 5)", "genre", 5),
               ("Genre macro-AP (all 10)", "genre", 10)]
    results = []

    def compare(section, label, spec_a, spec_b, metrics=METRICS):
        for mname, task, tags in metrics:
            A, B = metric(*spec_a[task], task, tags), metric(*spec_b[task], task, tags)
            point = float(A[:, 0].mean() - B[:, 0].mean())
            dt = A[:, 1:].mean(0) - B[:, 1:].mean(0)
            idx = np.arange(a.boot)
            ds = np.stack([A[seed_draw[:, 0, k], idx + 1] for k in range(ns)]).mean(0) - \
                 np.stack([B[seed_draw[:, 1, k], idx + 1] for k in range(ns)]).mean(0)
            row = {"section": section, "comparison": label, "metric": mname, "diff": point}
            for tag, dd in (("test", dt), ("test_seed", ds)):
                lo, hi = np.percentile(dd, [2.5, 97.5])
                row[tag] = {"lo": float(lo), "hi": float(hi), "p": two_sided_p(dd)}
            results.append(row)
        print("done:", section, label, flush=True)

    def main_spec(root, model):
        return {"inst": (root, "b1_inst" if model == "b1" else model),
                "genre": (root, "b1_genre" if model == "b1" else model)}

    vers = [("no pretraining (v2)", a.nopre, a.nopre_le), ("pretrained (v3)", a.pre, a.pre_le)]
    for vname, root, _ in vers:
        for x, y in (("b2", "b1"), ("b3", "b1"), ("b3", "b2")):
            compare("Sharing, all labels", f"{x.upper()} − {y.upper()}, {vname}", main_spec(root, x), main_spec(root, y))
    for m in ("b1", "b2", "b3"):
        compare("Pretraining, all labels", f"pretrained − not, {m.upper()}", main_spec(a.pre, m), main_spec(a.nopre, m))
    gm = METRICS[1:]
    for vname, _, le in vers:
        for f in FRACS:
            for x in ("b2", "b3"):
                compare(f"Sharing, {float(f):.0%} of genre labels, {vname}", f"{x.upper()} − B1",
                        {"genre": (le, f"{x}_g{f}")}, {"genre": (le, f"b1_genre_g{f}")}, gm)
    for f in FRACS:
        for m, name in (("B1", "b1_genre"), ("B2", "b2"), ("B3", "b3")):
            compare(f"Pretraining, {float(f):.0%} of genre labels", f"pretrained − not, {m}",
                    {"genre": (a.pre_le, f"{name}_g{f}")}, {"genre": (a.nopre_le, f"{name}_g{f}")}, gm)

    # sanity check against the stored metrics: resample 0 is the real test set
    check = []
    for root, name, task in ((a.pre, "b3", "inst"), (a.pre, "b3", "genre"), (a.nopre, "b1_genre", "genre")):
        for f in [os.path.join(root, f"{name}_s{s}") for s in a.seeds]:
            stored = json.load(open(os.path.join(f, "metrics.json")))["best"][task]["test"]["macro_ap"]
            check.append(abs(float(np.nanmean(run_ap(f, task)[0])) - stored))
    print(f"max |recomputed - stored macro-AP| over {len(check)} runs: {max(check):.2e}", flush=True)

    head = [r for r in results if r["metric"] in HEADLINE]
    for r, q in zip(head, holm([r["test_seed"]["p"] for r in head])):
        r["test_seed"]["p_holm"] = float(q)

    json.dump({"n_test": int(len(te)), "n_groups": int(len(uniq)), "n_boot": a.boot, "seeds": a.seeds,
               "n_holm": len(head),
               "max_abs_recompute_error": max(check), "results": results},
              open(a.out + ".json", "w"), indent=1)

    def cell(r, tag):
        c = r[tag]
        bold = "" if c["lo"] <= 0 <= c["hi"] else "**"
        return f"{bold}[{c['lo']:+.3f}, {c['hi']:+.3f}]{bold}, p={c['p']:.4f}".replace("-", "−")

    def holm_cell(r):
        q = r["test_seed"].get("p_holm")
        return "n/a" if q is None else (f"**{q:.3f}**" if q < 0.05 else f"{q:.3f}")

    md = ["# Paired bootstrap tests\n",
          "Generated by `scripts/paired_tests.py`; do not edit by hand.\n",
          f"{len(te):,} test scores in {len(uniq):,} work groups, {a.boot:,} resamples of the work groups. "
          "Every model is scored on the same resample (paired). *Difference* is the difference of the "
          f"{ns}-seed mean test macro-AP (seeds {', '.join(map(str, a.seeds))}). *Test* interval: only the "
          f"test set is resampled. *Test + seed* interval: in addition, {ns} training seeds per model are "
          "drawn with replacement. Intervals are 95% and not corrected; bold = the interval excludes zero; "
          f"p is two-sided. *Holm p* is the test + seed p-value after Holm correction over the {len(head)} "
          "headline comparisons of this file (instrument macro-AP and genre top-5 macro-AP; the all-10 "
          f"genre rows are secondary and not corrected); bold = below 0.05. The smallest possible "
          f"uncorrected p is {2 / (a.boot + 1):.4f}.\n"]
    section = None
    for r in results:
        if r["section"] != section:
            section = r["section"]
            md += [f"\n## {section}\n", "| Comparison | Metric | Difference | 95% interval, test | 95% interval, test + seed | Holm p |",
                   "|---|---|---|---|---|---|"]
        diff = "0.000" if abs(r["diff"]) < 0.0005 else f"{r['diff']:+.3f}".replace("-", "−")
        md.append(f"| {r['comparison']} | {r['metric']} | {diff} | {cell(r, 'test')} | {cell(r, 'test_seed')} | {holm_cell(r)} |")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", a.out + ".md")


if __name__ == "__main__":
    main()
