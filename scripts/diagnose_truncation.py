"""Why are the neural models below B0? Test the truncation hypothesis without retraining.

Usage (on the server):
    CUDA_VISIBLE_DEVICES=0 python code/diagnose_truncation.py data/processed runs/sweep_main

The neural models are evaluated on the FIRST 1024 notes of a score, while B0 computes
its statistics over the whole piece. This script
  1. re-evaluates saved checkpoints with K evenly spaced 1024-note windows per score
     (K = 1 is the current protocol) and aggregates window probabilities by mean / max;
  2. splits the test set into scores that fit one window and scores that do not;
  3. refits B0 (boosted trees) and reports the same split for it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from train_b0 import make_model
from train_neural import Data, Tagger, per_tag_ap


def load(run, data, device):
    ck = torch.load(os.path.join(run, "best.pt"), map_location=device)
    c = ck["config"]
    names = {"b1_inst": ["inst"], "b1_genre": ["genre"]}.get(c["model"], ["inst", "genre"])
    model = Tagger({t: len(data.tags[t]) for t in names}, "shared" if c["model"] == "b2" else "task",
                   c["d"], c["layers"], c["heads"], 4 * c["d"], c["drop"], c["max_len"],
                   use_globals=not c.get("no_globals", True)).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["epoch"]


@torch.no_grad()
def window_probs(model, data, idx, K, device, bs=96):
    """Probabilities for up to K evenly spaced windows per score: {task: [n, K, C]} (NaN = unused)."""
    L = data.max_len
    jobs = []
    for r, i in enumerate(idx):
        lo, hi = int(data.off[i]), int(data.off[i + 1])
        starts = [0] if hi - lo <= L else np.unique(np.linspace(0, hi - lo - L, K).round().astype(int)).tolist()
        jobs += [(r, k, lo + s, min(lo + s + L, hi)) for k, s in enumerate(starts)]
    out = {t: np.full((len(idx), K, len(data.tags[t])), np.nan, dtype=np.float32) for t in model.heads}
    jobs.sort(key=lambda j: j[3] - j[2])
    for b in range(0, len(jobs), bs):
        chunk = jobs[b: b + bs]
        width = max(j[3] - j[2] for j in chunk)
        x = np.zeros((len(chunk), width, 5), dtype=np.int64)
        pad = np.ones((len(chunk), width), dtype=bool)
        for q, (_, _, lo, hi) in enumerate(chunk):
            seg = data.tok[lo:hi].astype(np.int64)
            seg[0, 0] = 0
            x[q, : len(seg)] = seg
            pad[q, : len(seg)] = False
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(torch.from_numpy(x).to(device), torch.from_numpy(pad).to(device))
        for t in o:
            p = torch.sigmoid(o[t].float()).cpu().numpy()
            for q, (r, k, _, _) in enumerate(chunk):
                out[t][r, k] = p[q]
    return out


def mAP(Y, M, S, rows):
    return float(np.nanmean(per_tag_ap(Y[rows], M[rows], S[rows])))


def main():
    data_dir, sweep = sys.argv[1], sys.argv[2]
    device = torch.device("cuda")
    data = Data(data_dir, 1024)
    te = np.flatnonzero(data.split == 2)
    n_notes = np.diff(data.off)[te]
    subsets = {"all": np.ones(len(te), bool), "fits one window": n_notes <= 1024, "longer": n_notes > 1024}
    print(f"test scores: {len(te)}   fit one 1024-note window: {int(subsets['fits one window'].sum())}   "
          f"longer: {int(subsets['longer'].sum())}  (stored notes are capped at 4096)")
    n_inst = data.Y["inst"][te].sum(1)
    print(f"mean number of instrument labels: short {n_inst[subsets['fits one window']].mean():.2f}   "
          f"long {n_inst[subsets['longer']].mean():.2f}\n")

    print(f"{'model / evaluation':44s}" + "".join(f"{s:>18s}" for s in subsets))
    for run, tasks in (("b1_inst_s0", ["inst"]), ("b1_genre_s0", ["genre"]), ("b3_s0", ["inst", "genre"])):
        model, epoch = load(os.path.join(sweep, run), data, device)
        probs = {K: window_probs(model, data, te, K, device) for K in (1, 4, 8)}
        for t in tasks:
            Y, M = data.Y[t][te], data.M[t][te]
            for K, agg, fn in ((1, "first 1024 notes (current)", None), (4, "4 windows, mean", np.nanmean),
                               (4, "4 windows, max", np.nanmax), (8, "8 windows, mean", np.nanmean),
                               (8, "8 windows, max", np.nanmax)):
                S = probs[K][t][:, 0] if fn is None else fn(probs[K][t], axis=1)
                print(f"{run + ' ' + t + ' | ' + agg:44s}" +
                      "".join(f"{mAP(Y, M, S, rows):18.3f}" for rows in subsets.values()))
        print()

    d = np.load(os.path.join(data_dir, "b0_dataset.npz"))
    X, tr = d["X"], d["split"] == 0
    for t, mask in (("inst", np.ones(len(X), bool)), ("genre", d["genre_mask"])):
        Y = data.Y[t]
        S = np.zeros((len(te), Y.shape[1]), dtype=np.float32)
        for j in range(Y.shape[1]):
            S[:, j] = make_model("hgb", 0).fit(X[tr & mask], Y[tr & mask][:, j]).predict_proba(X[te])[:, 1]
        print(f"{'B0 boosted trees ' + t + ' | whole score':44s}" +
              "".join(f"{mAP(Y[te], data.M[t][te], S, rows):18.3f}" for rows in subsets.values()))


if __name__ == "__main__":
    main()
