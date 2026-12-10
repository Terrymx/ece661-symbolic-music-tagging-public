"""Which scores lose when the encoder is shared? Per-score analysis of saved test predictions.

Usage (on the server, from the project root; CPU only):
    python -I code_v13/piece_analysis.py data/processed runs/diagnostics/mechanism/tests/piece_overlap \
        --pairs "sharing=runs/v2_sweep_main/b3:runs/v2_sweep_main/b1_inst" \
                "parts=runs/v5_mech_nopre/b4_shufparts:runs/v4_sweep_nopre/b4"

A pair "<name>=<prefix a>:<prefix b>" compares the instrument predictions of two models
(the runs are <prefix>_s<seed>). For every test score the log loss of its instrument
labels is computed (mean over the 12 families, labels masked as in training), and

    D = loss of a - loss of b            (positive: a is worse on that score)

is related to how much the parts of the score overlap in register:
    - every part with at least 8 notes gets the pitch interval [10th, 90th percentile] of
      its notes, widened by half a semitone on both sides;
    - the overlap of two parts is the length of the intersection of their intervals divided
      by the length of the shorter one (0: disjoint registers, 1: one inside the other);
    - the overlap of a score is the mean over all pairs of its parts. A score with fewer
      than two such parts has none and is left out of the regression.

Test: ordinary least squares of D on the overlap, with log2(number of parts),
log10(number of notes) and the 12 instrument labels of the score as covariates. The
coefficient of the overlap gets a 95% interval and a two-sided p from resamples of the
test work groups; in the stricter version the training seeds of both models are redrawn
as well (test + seed, as in compare_runs.py). The tables by number of parts and by
overlap tercile are descriptive.
Writes <out>.md and <out>.json (the latter in the layout controls_holm.py reads; the
p-values are not corrected for multiple comparisons).
"""
import argparse
import json
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_tests import two_sided_p  # noqa: E402

PITCH, PART, MIN_NOTES = 2, 4, 8


def score_features(tok, off, idx):
    """Number of parts, number of notes and register overlap (NaN if undefined) of every score."""
    out = np.full((len(idx), 3), np.nan)
    for r, i in enumerate(idx):
        seg = tok[off[i]: off[i + 1]]
        pitch, part = seg[:, PITCH].astype(np.int64), seg[:, PART].astype(np.int64)
        ids, counts = np.unique(part, return_counts=True)
        iv = []
        for k in ids[counts >= MIN_NOTES]:
            lo, hi = np.percentile(pitch[part == k], [10, 90])
            iv.append((lo - 0.5, hi + 0.5))
        out[r, 0], out[r, 1] = len(ids), len(seg)
        if len(iv) >= 2:
            out[r, 2] = np.mean([max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / min(a[1] - a[0], b[1] - b[0])
                                 for a, b in combinations(iv, 2)])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--pairs", nargs="+", required=True, help='"<name>=<prefix a>:<prefix b>"')
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    d = np.load(os.path.join(a.data, "b0_dataset.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(a.data, "b0_meta.json"), encoding="utf-8"))
    te = np.flatnonzero(d["split"] == 2)
    Y = d["Y_inst"][te].astype(np.float64)
    M = np.ones_like(Y)
    if "piano" in meta["instruments"]:   # as in train_neural.Data
        M[d["piano_status"][te] == "contradicted", meta["instruments"].index("piano")] = 0
    feat = score_features(np.load(os.path.join(a.data, "tokens.npy"), mmap_mode="r"),
                          np.load(os.path.join(a.data, "token_offsets.npy")), te)
    n_parts, n_notes, overlap = feat.T
    multi = ~np.isnan(overlap)
    X = np.column_stack([np.ones(multi.sum()), overlap[multi], np.log2(n_parts[multi]), np.log10(n_notes[multi]),
                         Y[multi]])
    XX = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)

    rng = np.random.default_rng(a.seed)
    uniq, inv = np.unique(d["group"][te], return_inverse=True)
    W = np.empty((a.boot, len(te)))
    for b in range(a.boot):
        W[b] = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
    ns = len(a.seeds)
    seed_draw = rng.integers(0, ns, (a.boot, 2, ns))

    def losses(prefix):
        out = []
        for s in a.seeds:
            pr = np.clip(np.load(f"{prefix}_s{s}/test_scores_inst.npy").astype(np.float64), 1e-6, 1 - 1e-6)
            out.append((-(Y * np.log(pr) + (1 - Y) * np.log(1 - pr)) * M).sum(1) / M.sum(1))
        return np.stack(out)                               # n_seeds x n_test

    def coef(w, D):
        """Coefficient of the overlap in the weighted least-squares fit, for every row of weights."""
        A = (w @ XX).reshape(len(w), X.shape[1], X.shape[1])
        rhs = (w * D) @ X
        return np.einsum("bij,bj->bi", np.linalg.pinv(A, hermitian=True), rhs)[:, 1]

    strata = [("1 part", n_parts == 1), ("2 parts", n_parts == 2), ("3-4 parts", (n_parts >= 3) & (n_parts <= 4)),
              ("5 or more parts", n_parts >= 5)]
    cut = np.quantile(overlap[multi], [1 / 3, 2 / 3])
    terc = [("lowest third of the overlap", multi & (overlap <= cut[0])),
            ("middle third", multi & (overlap > cut[0]) & (overlap <= cut[1])),
            ("highest third", multi & (overlap > cut[1]))]

    res = {"seeds": a.seeds, "n_boot": a.boot, "n_test": int(len(te)), "n_with_overlap": int(multi.sum()),
           "overlap_mean": float(overlap[multi].mean()), "overlap_sd": float(overlap[multi].std()),
           "tercile_cuts": cut.tolist(), "results": [], "tables": {}}
    for spec in a.pairs:
        name, prefixes = spec.split("=")
        pa, pb = prefixes.split(":")
        La, Lb = losses(pa), losses(pb)
        D0 = La.mean(0) - Lb.mean(0)
        row = {"metric": f"{name}: coefficient of the register overlap", "a": pa, "b": pb,
               "mean_loss_a": float(La.mean()), "mean_loss_b": float(Lb.mean()), "mean_D": float(D0.mean()),
               "diff": float(coef(np.ones((1, int(multi.sum()))), D0[None, multi])[0])}
        boot = {"test": [], "test_seed": []}
        means = {"test_seed": {k: [] for k, _ in strata + terc}}
        for lo in range(0, a.boot, 500):
            w, sd = W[lo: lo + 500], seed_draw[lo: lo + 500]
            Ds = La[sd[:, 0]].mean(1) - Lb[sd[:, 1]].mean(1)          # resamples x n_test
            boot["test"].append(coef(w[:, multi], np.broadcast_to(D0[multi], (len(w), int(multi.sum())))))
            boot["test_seed"].append(coef(w[:, multi], Ds[:, multi]))
            for k, m in strata + terc:
                means["test_seed"][k].append((w[:, m] * Ds[:, m]).sum(1) / w[:, m].sum(1))
        for tag in boot:
            dd = np.concatenate(boot[tag])
            lo_, hi_ = np.percentile(dd, [2.5, 97.5])
            row[tag] = {"lo": float(lo_), "hi": float(hi_), "p": two_sided_p(dd)}
        res["results"].append(row)
        res["tables"][name] = []
        for k, m in strata + terc:
            dd = np.concatenate(means["test_seed"][k])
            lo_, hi_ = np.nanpercentile(dd, [2.5, 97.5])
            res["tables"][name].append({"scores": k, "n": int(m.sum()),
                                        "overlap": None if not (m & multi).any() else float(overlap[m & multi].mean()),
                                        "loss_a": float(La[:, m].mean()), "loss_b": float(Lb[:, m].mean()),
                                        "D": float(D0[m].mean()), "lo": float(lo_), "hi": float(hi_)})
        print("done:", name, flush=True)

    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)

    def num(x, k=4):
        return f"{x:+.{k}f}".replace("-", "−")

    md = ["# Per-score loss differences and the register overlap of the parts\n",
          "Generated by `scripts/piece_analysis.py`; do not edit by hand.\n",
          f"Seeds {', '.join(map(str, a.seeds))}; {len(te):,} test scores, {int(multi.sum()):,} of them with at least two "
          f"parts of {MIN_NOTES} or more notes (register overlap: mean {res['overlap_mean']:.2f}, standard deviation "
          f"{res['overlap_sd']:.2f}; tercile cuts {cut[0]:.2f} and {cut[1]:.2f}). D is the log loss of the instrument "
          "labels of model a minus that of model b, per score, mean over seeds; positive means a is worse.\n",
          "## Test: coefficient of the overlap\n",
          "Least squares of D on the overlap, with log2(parts), log10(notes) and the 12 instrument labels as "
          f"covariates. {a.boot:,} resamples of the {len(uniq):,} test work groups; 95% intervals and two-sided p, not "
          "corrected for multiple comparisons. The coefficient is the change of D from disjoint registers "
          "(overlap 0) to full overlap (1).\n",
          "| Pair (a − b) | Mean D, all test scores | Coefficient | Per standard deviation | Test | Test + seed |",
          "|---|---|---|---|---|---|"]
    for r in res["results"]:
        md.append(f"| {r['metric'].split(':')[0]}: `{r['a']}` − `{r['b']}` | {num(r['mean_D'])} | {num(r['diff'])} | "
                  f"{num(r['diff'] * res['overlap_sd'])} | "
                  + " | ".join(f"[{num(r[t]['lo'])}, {num(r[t]['hi'])}], p={r[t]['p']:.4f}" for t in ("test", "test_seed"))
                  + " |")
    for name, rows in res["tables"].items():
        md += [f"\n## {name}: mean D by kind of score (descriptive)\n",
               "| Scores | n | Mean overlap | Loss of a | Loss of b | D | 95% interval (test + seed) |",
               "|---|---|---|---|---|---|---|"]
        for r in rows:
            ov = "–" if r["overlap"] is None else f"{r['overlap']:.2f}"
            md.append(f"| {r['scores']} | {r['n']:,} | {ov} | {r['loss_a']:.4f} | {r['loss_b']:.4f} | {num(r['D'])} | "
                      f"[{num(r['lo'])}, {num(r['hi'])}] |")
    open(a.out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
