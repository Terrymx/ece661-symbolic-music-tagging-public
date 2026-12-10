"""B0: feature baseline for the two tagging tasks.

Usage (on the server):
    OMP_NUM_THREADS=16 python -I code/train_b0.py data/processed runs/b0 [vel_]

The optional third argument lists feature-name prefixes to exclude, e.g. "vel_" for
the velocity statistics (the main table uses B0 without them: exported velocities
partly reflect playback defaults rather than notation, and the neural models do not
see them either).

Models (one binary classifier per tag, both tasks):
    prior   constant score            -> AP equals the tag's prevalence
    logreg  standardised features + logistic regression (class_weight="balanced")
    hgb     histogram gradient boosting (class_weight="balanced")

Protocol
    - genre models are trained and evaluated only on scores that HAVE a genre
      annotation (missing genre is masked, not treated as negative);
    - instrument models use every score;
    - F1 thresholds are chosen per tag on the validation split, never on test;
    - macro-AP confidence intervals come from a bootstrap over test `best_path` groups.
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    f1 = [f1_score(y, s >= t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1))])


def make_model(kind, seed):
    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                          early_stopping=True, random_state=seed)


def fit_predict(kind, Xtr, Ytr, Xva, Xte, seed=0):
    sva = np.zeros((len(Xva), Ytr.shape[1]))
    ste = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if kind == "prior":
            sva[:, j] = ste[:, j] = Ytr[:, j].mean()
            continue
        m = make_model(kind, seed).fit(Xtr, Ytr[:, j])
        sva[:, j] = m.predict_proba(Xva)[:, 1]
        ste[:, j] = m.predict_proba(Xte)[:, 1]
    return sva, ste


def macro_ap(Y, S):
    return float(np.mean([average_precision_score(Y[:, j], S[:, j])
                          for j in range(Y.shape[1]) if Y[:, j].any()]))


def group_bootstrap(Y, S, groups, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        vals.append(macro_ap(Y[idx], S[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(tags, Yva, Sva, Yte, Ste, groups_te):
    thr = [best_threshold(Yva[:, j], Sva[:, j]) for j in range(len(tags))]
    pred = np.stack([Ste[:, j] >= thr[j] for j in range(len(tags))], 1)
    lo, hi = group_bootstrap(Yte, Ste, groups_te)
    return {
        "macro_ap": macro_ap(Yte, Ste), "macro_ap_ci95": [lo, hi],
        "macro_f1": float(f1_score(Yte, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(Yte, pred, average="micro", zero_division=0)),
        "per_tag": {t: {"support": int(Yte[:, j].sum()),
                        "ap": float(average_precision_score(Yte[:, j], Ste[:, j])) if Yte[:, j].any() else float("nan"),
                        "f1": float(f1_score(Yte[:, j], pred[:, j], zero_division=0))}
                    for j, t in enumerate(tags)},
    }


def show(title, tags, res):
    print(f"\n{title}")
    kinds = list(res)
    print(f"  {'tag':16s} {'test n':>7s} " + " ".join(f"{k + ' AP':>10s}" for k in kinds)
          + " " + " ".join(f"{k + ' F1':>10s}" for k in kinds[1:]))
    for t in tags:
        row = [res[k]["per_tag"][t] for k in kinds]
        print(f"  {t:16s} {row[0]['support']:7d} " + " ".join(f"{r['ap']:10.3f}" for r in row)
              + " " + " ".join(f"{r['f1']:10.3f}" for r in row[1:]))
    print(f"  {'MACRO AP':16s} {'':7s} " + " ".join(f"{res[k]['macro_ap']:10.3f}" for k in kinds))
    for k in kinds:
        lo, hi = res[k]["macro_ap_ci95"]
        print(f"    {k:7s} macro-AP {res[k]['macro_ap']:.3f}  (95% CI {lo:.3f}-{hi:.3f})   "
              f"macro-F1 {res[k]['macro_f1']:.3f}   micro-F1 {res[k]['micro_f1']:.3f}")


def main():
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    d = np.load(os.path.join(data_dir, "b0_dataset.npz"), allow_pickle=False)
    meta = json.load(open(os.path.join(data_dir, "b0_meta.json"), encoding="utf-8"))
    X, split, groups = d["X"], d["split"], d["group"]
    if len(sys.argv) > 3:   # optional: comma-separated feature-name prefixes to leave out
        prefixes = tuple(sys.argv[3].split(","))
        cols = [i for i, f in enumerate(meta["features"]) if not f.startswith(prefixes)]
        print(f"excluding features starting with {prefixes}: {X.shape[1]} -> {len(cols)} features")
        X, meta["features"] = X[:, cols], [meta["features"][i] for i in cols]
    tr, va, te = (split == s for s in range(3))
    results = {}

    def run_task(name, tags, Y, mask, subsets):
        res = {k: {} for k in subsets}
        for kind in ("prior", "logreg", "hgb"):
            sva, ste = fit_predict(kind, X[tr & mask], Y[tr & mask], X[va & mask], X[te & mask])
            for sub, sel in subsets.items():
                sv, st = sel[va & mask], sel[te & mask]
                res[sub][kind] = evaluate(tags, Y[va & mask][sv], sva[sv], Y[te & mask][st],
                                          ste[st], groups[te & mask][st])
        for sub in subsets:
            show(f"{name} | {sub} | train={int((tr & mask).sum())} "
                 f"test={int((te & mask & subsets[sub]).sum())}", tags, res[sub])
        results[name] = res

    everything = np.ones(len(X), dtype=bool)
    run_task("GENRE", meta["genres"], d["Y_genre"], d["genre_mask"], {"all genre-labelled": everything})
    run_task("INSTRUMENT", meta["instruments"], d["Y_inst"], everything,
             {"all scores": everything,
              "multi-instrument (>=2 labels)": d["Y_inst"].sum(1) >= 2,
              "piano label not doubtful": ~np.isin(d["piano_status"], ["unverified", "contradicted"])})

    # which features matter: |standardised logistic-regression weight|, averaged over tags
    for name, Y, mask in (("GENRE", d["Y_genre"], d["genre_mask"]), ("INSTRUMENT", d["Y_inst"], everything)):
        w = np.zeros(X.shape[1])
        for j in range(Y.shape[1]):
            m = make_model("logreg", 0).fit(X[tr & mask], Y[tr & mask][:, j])
            w += np.abs(m[-1].coef_[0])
        top = np.argsort(-w)[:10]
        print(f"\n{name}: top logistic-regression features:",
              ", ".join(meta["features"][i] for i in top))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "b0_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
