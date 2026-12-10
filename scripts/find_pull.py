"""Ninth round, 9f2 (post hoc): is the pull of the instrument predictions towards the genre part of the cost?

Added after 9f showed that the instrument logits of a joint model follow the instrumentation that
is usual for the score's genre more than those of the instrument-only model (f4t). Existing test
predictions only. Rules and predictions: PROJECT_LOG.md, entry of 12-09 18:01, written before this
script was run.

Usage (on the server, from the project root):
    python -I code_v24/find_pull.py data/processed runs/diagnostics/attr9/part_families.npz runs \
        runs/diagnostics/attr9/find/9f2.json

Over the (score, instrument) pairs of the test scores that have genre labels (label mask applied).
The prior of a pair is that of find_predictions.py; a pair is "usual" if its prior is above the
median prior of its instrument over these pairs.
    h1  mean log loss of the negative labels of usual instruments (absent although usual)
    h2  mean log loss of the positive labels of unusual instruments (present although unusual)
    h3  mean log loss of the positive labels of usual instruments
    h4  mean log loss of the negative labels of unusual instruments
    k1  counterfactual: the logits of a run minus (its f4t coefficient - the mean f4t coefficient of
        the instrument-only B1 runs of the same split) x (prior - mean prior of the instrument);
        k1 is the instrument macro-AP on these scores after that change minus before
    k0  the instrument macro-AP on these scores (not a rule quantity; gives the gap to B1)
k1 uses the genre labels of the test scores and coefficients estimated on them: a diagnostic.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
import find_predictions as fpred  # noqa: E402

LABELS = {"h1": "Log loss, negative labels of instruments usual for the genre",
          "h2": "Log loss, positive labels of instruments unusual for the genre",
          "h3": "Log loss, positive labels of instruments usual for the genre",
          "h4": "Log loss, negative labels of instruments unusual for the genre",
          "k1": "Macro-AP after removing the excess pull towards the genre, minus before",
          "k0": "Instrument macro-AP on the scores with genre labels (not in the rules)"}


def block(runs, S, tn):
    """runs: {model: {seed: folder}} of one split -> {quantity: {model: {seed: value}}}"""
    r = S["with_genre"]
    rows = r.any(1)
    Y, M = S["Y"], S["M"]
    med = np.array([np.median(S["prior"][r[:, j], j]) for j in range(Y.shape[1])])
    mean = np.array([S["prior"][r[:, j], j].mean() for j in range(Y.shape[1])])
    usual = S["prior"] > med
    cells = {"h1": (Y == 0) & usual & r, "h2": (Y > 0) & ~usual & r, "h3": (Y > 0) & usual & r, "h4": (Y == 0) & ~usual & r}
    tag = np.broadcast_to(np.arange(Y.shape[1]), Y.shape)[r]
    logits, gamma = {}, {}
    for model, seeds in runs.items():
        for s, path in seeds.items():
            P = np.clip(np.load(os.path.join(path, "test_scores_inst.npy")).astype(np.float64), 1e-6, 1 - 1e-6)
            z = np.log(P / (1 - P))
            y = Y[r].astype(np.float64)
            dummies = np.zeros((len(y), Y.shape[1]))
            dummies[np.arange(len(y)), tag] = 1.0
            coef = np.linalg.lstsq(np.concatenate([dummies, np.stack([y, S["prior"][r]], 1)], 1), z[r], rcond=None)[0]
            logits[(model, s)], gamma[(model, s)] = z, float(coef[-1])
    ref = float(np.mean([g for (m, _), g in gamma.items() if m == "b1_inst"]))
    ap = lambda z: float(np.nanmean(tn.per_tag_ap(Y[rows], M[rows].astype(np.float32), z[rows])))     # noqa: E731
    out = {k: {} for k in LABELS}
    for (model, s), z in logits.items():
        P = 1 / (1 + np.exp(-z))
        for k, c in cells.items():
            out[k].setdefault(model, {})[str(s)] = float((-np.log(P[c]) if k in ("h2", "h3") else -np.log(1 - P[c])).mean())
        k0 = ap(z)
        out["k0"].setdefault(model, {})[str(s)] = k0
        out["k1"].setdefault(model, {})[str(s)] = ap(z - (gamma[(model, s)] - ref) * (S["prior"] - mean)) - k0
    return out, {k: int(c.sum()) for k, c in cells.items()}


def main():
    import train_neural as tn
    data_dir, fam_path, root, out = sys.argv[1:5]
    share = np.load(fam_path)["share"]
    res = {k: {"label": LABELS[k], "in_rules": k != "k0", "stored": {}, "folds": {}} for k in LABELS}
    data = tn.Data(data_dir, 1024)
    b, counts = block({m: {s: os.path.join(root, d, f"{m}_s{s}") for s in range(5)} for m, d in fpred.STORED.items()},
                      fpred.setting(data, share, tn), tn)
    for k in LABELS:
        res[k]["stored"] = b[k]
    for r in range(2, 8):
        data = tn.Data(data_dir, 1024)
        data.use_fold(r)
        b, _ = block({m: {s: os.path.join(root, d, f"f{r}", f"{m}_s{s}") for s in seeds} for m, (d, seeds) in fpred.FOLDS.items()},
                     fpred.setting(data, share, tn), tn)
        for k in LABELS:
            res[k]["folds"][str(r)] = b[k]
    # the reading of k1
    m = lambda d: float(np.mean(list(d.values())))            # noqa: E731
    sd = lambda d: float(np.std(list(d.values()), ddof=1))    # noqa: E731
    S = {k: res[k]["stored"] for k in ("k0", "k1")}
    gap = m(S["k0"]["b1_inst"]) - m(S["k0"]["b3"])
    F = sorted(res["k1"]["folds"], key=int)
    k1f = np.array([m(res["k1"]["folds"][f]["b3"]) for f in F])
    gapf = np.array([m(res["k0"]["folds"][f]["b1_inst"]) - m(res["k0"]["folds"][f]["b3"]) for f in F])
    se = k1f.std(ddof=1) / np.sqrt(len(k1f))
    extra = {"stored": {"k1_b3": m(S["k1"]["b3"]), "k1_b3_sd": sd(S["k1"]["b3"]), "k1_b1": m(S["k1"]["b1_inst"]),
                        "k1_b3_gs3": m(S["k1"]["b3_gs3"]), "gap": gap, "share_of_gap": m(S["k1"]["b3"]) / gap},
             "folds": {"k1_b3": float(k1f.mean()), "p": float(2 * stats.t.sf(abs(k1f.mean() / se), len(k1f) - 1)),
                       "gap": float(gapf.mean()), "share_of_gap": float(k1f.mean() / gapf.mean()), "per_fold": k1f.tolist()}}
    json.dump({"part": "9f2", "family": "post hoc", "title": "The pull towards the genre and the cost", "quantities": res,
               "counts_stored": counts, "k1_reading": extra}, open(out, "w"), indent=1)
    print("cells on the stored split:", counts)
    print("written", out)
    print("DONE")


if __name__ == "__main__":
    main()
