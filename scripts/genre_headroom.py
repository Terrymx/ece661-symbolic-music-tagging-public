"""Head-room checks for genre before new training is run (CPU only, descriptive).

Usage (on the server, from the project root):
    OMP_NUM_THREADS=16 python -I code_feat1/genre_headroom.py data/processed runs/diagnostics/feat/headroom

Two questions, answered with models that already exist:

1. How much could knowledge of the instruments add to genre? The feature baseline (B0: 66
   statistics, gradient boosting, no velocities) is refitted for genre with
       stats            the 66 statistics                                   (B0 itself)
       stats+inst*      the statistics and the TRUE 12 instrument tags      (an upper bound: the tags
                        come from the MIDI programs, which no model of this project may read)
       inst*            the true instrument tags alone
       stats+inst^      trained with the true tags, tested with the instrument probabilities of the
                        pretrained single-task Transformer (mean of seeds 0-4), i.e. what a cascade
                        instruments -> genre could use at test time
2. How much do the feature baseline and the Transformer complement each other on genre?
       B1               pretrained single-task genre Transformer, mean of the per-seed scores
       B1 x5            the 5 seeds averaged into one prediction
       B1+stats         per seed: mean of the Transformer's probability and that of `stats`
       B1+stats+inst^   per seed: mean with `stats+inst^`
       B3, B3 x5        the pretrained joint model, for reference

Test macro-AP over the genre-labelled test scores (top 5 / all 10) and paired differences with
95% intervals from 2,000 resamples of the test work groups. Nothing here is a model of the
project: rows marked * read labels a model may not read. Writes <out>.md and <out>.json.
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score


def fit_hgb(Xtr, Ytr, Xte):
    out = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                           early_stopping=True, random_state=0).fit(Xtr, Ytr[:, j])
        out[:, j] = m.predict_proba(Xte)[:, 1]
    return out


def aps(Y, S):
    return np.array([average_precision_score(Y[:, j], S[:, j]) if Y[:, j].any() else np.nan for j in range(Y.shape[1])])


def main():
    data_dir, out = sys.argv[1], sys.argv[2]
    runs = sys.argv[3] if len(sys.argv) > 3 else "runs/v3_sweep_main"
    d = np.load(os.path.join(data_dir, "b0_dataset.npz"), allow_pickle=False)
    meta = json.load(open(os.path.join(data_dir, "b0_meta.json"), encoding="utf-8"))
    cols = [i for i, f in enumerate(meta["features"]) if not f.startswith("vel_")]
    X, split, mask = d["X"][:, cols], d["split"], d["genre_mask"].astype(bool)
    Yi, Yg = d["Y_inst"].astype(np.float64), d["Y_genre"].astype(np.float64)
    te_all = np.flatnonzero(split == 2)                 # the rows of test_scores_*.npy
    keep = mask[te_all]                                 # genre-labelled test scores
    tr, te = (split == 0) & mask, te_all[keep]
    groups = d["group"][te]
    seeds = range(5)
    Pi = np.mean([np.load(f"{runs}/b1_inst_s{s}/test_scores_inst.npy") for s in seeds], 0)[keep]
    b1 = [np.load(f"{runs}/b1_genre_s{s}/test_scores_genre.npy")[keep].astype(np.float64) for s in seeds]
    b3 = [np.load(f"{runs}/b3_s{s}/test_scores_genre.npy")[keep].astype(np.float64) for s in seeds]
    print(f"train {int(tr.sum())}, test {len(te)} genre-labelled scores, {X.shape[1]} statistics", flush=True)

    S = {"stats": fit_hgb(X[tr], Yg[tr], X[te])}
    print("stats done", flush=True)
    Xo = np.hstack([X, Yi])
    S["stats+inst*"] = fit_hgb(Xo[tr], Yg[tr], Xo[te])
    S["stats+inst^"] = fit_hgb(Xo[tr], Yg[tr], np.hstack([X[te], Pi]))
    print("stats+inst done", flush=True)
    S["inst*"] = fit_hgb(Yi[tr], Yg[tr], Yi[te])
    # every entry: a list of score matrices whose macro-APs are averaged (one per seed, or one)
    rows = {k: [v] for k, v in S.items()}
    rows["B1"] = b1
    rows["B1 x5"] = [np.mean(b1, 0)]
    rows["B1+stats"] = [(p + S["stats"]) / 2 for p in b1]
    rows["B1+stats+inst^"] = [(p + S["stats+inst^"]) / 2 for p in b1]
    rows["B3"] = b3
    rows["B3 x5"] = [np.mean(b3, 0)]
    Yt = Yg[te]

    def score(idx):
        return {k: np.mean([aps(Yt[idx], s[idx]) for s in v], 0) for k, v in rows.items()}

    full = score(np.arange(len(te)))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(0)
    pairs = [("stats+inst*", "stats"), ("stats+inst^", "stats"), ("inst*", "stats"), ("B1 x5", "B1"),
             ("B1+stats", "B1"), ("B1+stats+inst^", "B1"), ("B1+stats+inst^", "B1+stats"), ("B3", "B1"), ("B3 x5", "B3")]
    boot = {p: [] for p in pairs}
    for b in range(2000):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        r = score(idx)
        for p in pairs:
            boot[p].append([np.nanmean(r[p[0]][:5]) - np.nanmean(r[p[1]][:5]), np.nanmean(r[p[0]]) - np.nanmean(r[p[1]])])
        if b % 500 == 499:
            print(f"bootstrap {b + 1}", flush=True)

    def num(x):
        return f"{x:+.3f}".replace("-", "−")

    tags = meta["genres"]
    md = ["# Head-room checks for genre (descriptive, CPU only)\n",
          "Generated by `scripts/genre_headroom.py`; do not edit by hand. Test macro-AP on the genre-labelled test "
          f"scores ({len(te)}); Transformer rows are pretrained models, mean over seeds 0-4 unless marked x5 (the five "
          "seeds averaged into one prediction). `stats` is the feature baseline refitted here (66 statistics, gradient "
          "boosting). * reads the true instrument tags (not allowed for a model of the project: an upper bound); ^ uses "
          "the instrument probabilities of the pretrained single-task Transformer at test time and the true tags in "
          "training.\n",
          "| Model | Genre top 5 | Genre all 10 | " + " | ".join(tags[:5]) + " |", "|---|---|---|" + "---|" * 5]
    res = {"rows": {}, "differences": {}}
    for k, v in full.items():
        res["rows"][k] = {"top5": float(np.nanmean(v[:5])), "all10": float(np.nanmean(v)), "per_tag": dict(zip(tags, map(float, v)))}
        md.append(f"| {k} | {np.nanmean(v[:5]):.3f} | {np.nanmean(v):.3f} | " + " | ".join(f"{x:.3f}" for x in v[:5]) + " |")
    md += ["", "| Difference | Genre top 5 | 95% interval | Genre all 10 | 95% interval |", "|---|---|---|---|---|"]
    for p in pairs:
        bt = np.array(boot[p])
        d5 = np.nanmean(full[p[0]][:5]) - np.nanmean(full[p[1]][:5])
        d10 = np.nanmean(full[p[0]]) - np.nanmean(full[p[1]])
        lo5, hi5, lo10, hi10 = (*np.percentile(bt[:, 0], [2.5, 97.5]), *np.percentile(bt[:, 1], [2.5, 97.5]))
        res["differences"][f"{p[0]} - {p[1]}"] = {"top5": float(d5), "top5_ci": [float(lo5), float(hi5)],
                                                  "all10": float(d10), "all10_ci": [float(lo10), float(hi10)]}
        md.append(f"| {p[0]} − {p[1]} | {num(d5)} | [{num(lo5)}, {num(hi5)}] | {num(d10)} | [{num(lo10)}, {num(hi10)}] |")
    md += ["", "Intervals: 2,000 resamples of the test work groups, the fitted models and the training seeds held fixed "
           "(narrower than the test + seed intervals of the main tables). Not corrected, not a test of the project."]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    open(out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    json.dump(res, open(out + ".json", "w", encoding="utf-8"), indent=1)
    print("\n".join(md))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
