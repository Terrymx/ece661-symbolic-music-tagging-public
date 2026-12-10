"""Ninth round, 9f: which instrument predictions get worse under sharing?

Reads the test predictions that the runs saved (test_scores_inst.npy: probabilities at the run's
best validation epoch for instruments); nothing is trained, no GPU. Rules and predictions:
PROJECT_LOG.md, entry of 12-09 17:42 (proposal 9d-9g), written before this script existed.

Usage (on the server, from the project root):
    python -I code_v24/find_predictions.py data/processed runs/diagnostics/attr9/part_families.npz runs \
        runs/diagnostics/attr9/find/9f.json

Per run, over the test scores and the 12 instrument labels (label mask of the task applied):
    f1  mean log loss of the positive labels whose instrument has under 20% of the stored notes of
        the score (and at least one stored note; part_families.py gives the share)
    f2  the same for instruments with 50% of the notes or more
    f3  mean log loss of the negative labels
    f4  pull towards the genre: over the test scores that have genre labels, the logit of every
        (score, instrument) is regressed on [1, label, prior]; prior is the mean, over the genre
        labels of the score, of the log odds of the instrument among the train scores of that genre
        (counts + 1). f4 is the coefficient of the prior.
    f4t the same with one intercept per instrument (not part of the rules: f4 also picks up how
        well a model follows the overall frequency of every instrument)
Every run's saved predictions are first checked against the macro-AP in its metrics.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it

STORED = {"b1_inst": "v2_sweep_main", "b3": "v2_sweep_main", "b3_routeall": "v6_attr_nopre",
          "b3_gs01": "v8_dose_nopre", "b3_gs03": "v8_dose_nopre", "b3_gs3": "v8_dose_nopre"}
FOLDS = {"b1_inst": ("v12_xfit", (0, 1)), "b3": ("v12_xfit", (0, 1)), "b3_routeall": ("v14_xfit_more", (0,))}
LABELS = {"f1": "Log loss, positive labels of instruments with under 20% of the notes",
          "f2": "Log loss, positive labels of instruments with 50% of the notes or more",
          "f3": "Log loss, negative labels",
          "f4": "Coefficient of the genre prior in the instrument logits",
          "f4t": "The same with an intercept per instrument (not in the rules)"}


def setting(data, share, tn):
    """Everything that depends on the split only: test rows, labels, masks, shares, the genre prior."""
    tr, te = np.flatnonzero(data.split == 0), np.flatnonzero(data.split == 2)
    Y, M = data.Y["inst"][te], data.M["inst"][te] > 0
    sh = share[te]
    G = data.Y["genre"]
    has = data.M["genre"][:, 0] > 0
    logodds = np.zeros((G.shape[1], Y.shape[1]))
    for g in range(G.shape[1]):
        rows = tr[has[tr] & (G[tr, g] > 0)]
        k = data.Y["inst"][rows].sum(0)
        logodds[g] = np.log((k + 1.0) / (len(rows) - k + 1.0))
    Gt = G[te] * has[te, None]
    n_g = Gt.sum(1)
    prior = (Gt @ logodds) / np.maximum(n_g, 1)[:, None]
    return {"te": te, "Y": Y, "M": M, "pos_small": (Y > 0) & M & (sh > 0) & (sh < 0.2), "pos_large": (Y > 0) & M & (sh >= 0.5),
            "neg": (Y == 0) & M, "with_genre": (n_g > 0)[:, None] & M, "prior": prior}


def numbers(path, S, tn):
    P = np.load(os.path.join(path, "test_scores_inst.npy")).astype(np.float64)
    m = json.load(open(os.path.join(path, "metrics.json"), encoding="utf-8"))
    assert P.shape == S["Y"].shape, (path, P.shape)
    ap = float(np.nanmean(tn.per_tag_ap(S["Y"], S["M"].astype(np.float32), P)))
    assert abs(ap - m["best"]["inst"]["test"]["macro_ap"]) < 1e-6, (path, ap, m["best"]["inst"]["test"]["macro_ap"])
    P = np.clip(P, 1e-6, 1 - 1e-6)
    logit = np.log(P / (1 - P))
    r = S["with_genre"]
    y, prior, z = S["Y"][r].astype(np.float64), S["prior"][r], logit[r]
    coef = np.linalg.lstsq(np.stack([np.ones_like(y), y, prior], 1), z, rcond=None)[0]
    tag = np.broadcast_to(np.arange(S["Y"].shape[1]), S["Y"].shape)[r]
    dummies = np.zeros((len(y), S["Y"].shape[1]))
    dummies[np.arange(len(y)), tag] = 1.0
    coef_t = np.linalg.lstsq(np.concatenate([dummies, np.stack([y, prior], 1)], 1), z, rcond=None)[0]
    return {"f1": float(-np.log(P[S["pos_small"]]).mean()), "f2": float(-np.log(P[S["pos_large"]]).mean()),
            "f3": float(-np.log(1 - P[S["neg"]]).mean()), "f4": float(coef[2]), "f4t": float(coef_t[-1])}


def main():
    import train_neural as tn
    data_dir, fam_path, root, out = sys.argv[1:5]
    share = np.load(fam_path)["share"]
    res = {k: {"label": LABELS[k], "in_rules": k != "f4t", "stored": {}, "folds": {}} for k in LABELS}
    counts = {}
    data = tn.Data(data_dir, 1024)
    S = setting(data, share, tn)
    counts["stored"] = {k: int(S[k].sum()) for k in ("pos_small", "pos_large", "neg", "with_genre")}
    for model, d in STORED.items():
        for s in range(5):
            for k, v in numbers(os.path.join(root, d, f"{model}_s{s}"), S, tn).items():
                res[k]["stored"].setdefault(model, {})[str(s)] = v
    for r in range(2, 8):
        data = tn.Data(data_dir, 1024)
        data.use_fold(r)
        S = setting(data, share, tn)
        counts[f"f{r}"] = {k: int(S[k].sum()) for k in ("pos_small", "pos_large", "neg", "with_genre")}
        for model, (d, seeds) in FOLDS.items():
            for s in seeds:
                for k, v in numbers(os.path.join(root, d, f"f{r}", f"{model}_s{s}"), S, tn).items():
                    res[k]["folds"].setdefault(str(r), {}).setdefault(model, {})[str(s)] = v
    json.dump({"part": "9f", "title": "Which instrument predictions get worse", "quantities": res, "counts": counts},
              open(out, "w"), indent=1)
    print("counts:", counts)
    print("every run's saved predictions reproduce its macro-AP; written", out)
    print("DONE")


if __name__ == "__main__":
    main()
