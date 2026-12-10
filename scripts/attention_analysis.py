"""What do the pooling layers look at? Attention weights of B3 (one pooling per task) and B2.

Usage (on the server, from the project root; runs on CPU):
    python -I code_v3/attention_analysis.py data/processed runs/diagnostics/attention \
        --runs "pretrained (v3)=runs/v3_sweep_main" "no pretraining (v2)=runs/v2_sweep_main"

For every test score (its first window of up to 1024 notes) we take the pooling weights
of each run's best.pt and describe them:
  - how similar the instrument pooling and the genre pooling of one B3 model are
    (overlap = sum of min(w_inst, w_genre); 1 = identical, 0 = disjoint), next to two
    references from models trained with other seeds;
  - how concentrated the weights are and how much goes to the score-level token;
  - which notes get the weight: a "lift" is the attention mass on a set of notes divided
    by that set's share of the notes (1 = no preference).
best.pt is the epoch with the best mean validation macro-AP, which can differ from the
per-task best epochs used for the reported test metrics.
Writes <out>.json and <out>.md.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I drops the script folder
from train_neural import Data, Tagger  # noqa: E402

STATS = ["global_mass", "eff_fraction", "pitch_shift", "low_lift", "high_lift", "dur_ratio",
         "first_quarter_lift", "eff_tracks_ratio", "lowest_track_lift", "highest_track_lift"]
NAMES = {
    "global_mass": "Weight on the score-level token",
    "eff_fraction": "Effective share of positions used (exp. entropy / length)",
    "pitch_shift": "Attention-weighted mean pitch − plain mean pitch (semitones)",
    "low_lift": "Lift, lowest third of pitches in the score",
    "high_lift": "Lift, highest third of pitches in the score",
    "dur_ratio": "Attention-weighted mean duration / plain mean duration",
    "first_quarter_lift": "Lift, first quarter of the window",
    "eff_tracks_ratio": "Effective number of tracks under attention / under note counts (multi-track scores)",
    "lowest_track_lift": "Lift, track with the lowest mean pitch (multi-track scores)",
    "highest_track_lift": "Lift, track with the highest mean pitch (multi-track scores)",
}


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def describe(w, seg):
    """w: weights over [score token] + notes (sums to 1); seg: [L, 5] note tokens."""
    L = len(seg)
    out = {"global_mass": float(w[0]), "eff_fraction": float(np.exp(entropy(w)) / (L + 1))}
    an = w[1:] / max(w[1:].sum(), 1e-12)
    pitch, dur, trk = seg[:, 2].astype(np.float64), seg[:, 3].astype(np.float64), seg[:, 4]
    out["pitch_shift"] = float((an * pitch).sum() - pitch.mean())
    lo, hi = np.quantile(pitch, [1 / 3, 2 / 3])
    for key, sel in (("low_lift", pitch <= lo), ("high_lift", pitch >= hi)):
        out[key] = float(an[sel].sum() / sel.mean()) if 0 < sel.mean() < 1 else np.nan
    out["dur_ratio"] = float((an * dur).sum() / dur.mean()) if dur.mean() > 0 else np.nan
    out["first_quarter_lift"] = float(an[: L // 4].sum() / ((L // 4) / L)) if L >= 8 else np.nan
    ids = np.unique(trk)
    if len(ids) >= 2:
        mass = np.array([an[trk == k].sum() for k in ids])
        share = np.array([(trk == k).mean() for k in ids])
        mean_pitch = np.array([pitch[trk == k].mean() for k in ids])
        out["eff_tracks_ratio"] = float(np.exp(entropy(mass)) / np.exp(entropy(share)))
        out["lowest_track_lift"] = float(mass[mean_pitch.argmin()] / share[mean_pitch.argmin()])
        out["highest_track_lift"] = float(mass[mean_pitch.argmax()] / share[mean_pitch.argmax()])
    else:
        out["eff_tracks_ratio"] = out["lowest_track_lift"] = out["highest_track_lift"] = np.nan
    return out


@torch.no_grad()
def attention(path, data, idx, bs=64):
    """{task: [n, max_len + 1] float32 weights (zero-padded)} for one checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    tasks = {"inst": len(data.tags["inst"]), "genre": len(data.tags["genre"])}
    model = Tagger(tasks, "shared" if c["model"] == "b2" else "task", c["d"], c["layers"], c["heads"],
                   4 * c["d"], c["drop"], c["max_len"], use_globals=not c["no_globals"])
    model.load_state_dict(ck["model"])
    model.eval()
    att = {t: np.zeros((len(idx), data.max_len + 1), np.float32) for t in tasks}
    order = np.argsort(data.len[idx], kind="stable")
    for b in range(0, len(order), bs):
        rows = order[b: b + bs]
        x, pad, g = data.collate([(int(idx[r]), 0) for r in rows], False, None, "cpu")
        _, w = model(x, pad, g, return_attention=True)
        for t in tasks:
            att[t][rows, : w[t].shape[1]] = w[t].numpy()
    return att, ck["epoch"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--runs", nargs="+", default=["pretrained (v3)=runs/v3_sweep_main"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="use only the first N test scores (smoke test)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    S = a.seeds

    data = Data(a.data, 1024)
    te = np.flatnonzero(data.split == 2)
    if a.limit:
        te = te[: a.limit]
    segs = [data.tok[data.off[i]: data.off[i] + data.len[i]] for i in te]
    multi = np.array([len(np.unique(s[:, 4])) >= 2 for s in segs])
    print(f"test scores {len(te)}, multi-track {int(multi.sum())}", flush=True)

    def overlap(x, y):
        return float(np.minimum(x, y).sum(1).mean())

    res, md = {}, ["# Pooling attention of the shared models\n",
                   "Generated by `scripts/attention_analysis.py`; do not edit by hand.\n",
                   f"{len(te):,} test scores (first window of up to 1,024 notes), {int(multi.sum()):,} of them with "
                   f"at least two tracks. Values are means over scores, then mean ± std over seeds {', '.join(map(str, S))} "
                   "(for pairs of seeds: over the pairs). "
                   "A lift of 1 means no preference; overlap is the sum over positions of the smaller of two "
                   "weights (1 = identical distributions).\n"]
    for spec in a.runs:
        name, root = spec.split("=")
        att = {}
        for model in ("b3", "b2"):
            for s in S:
                att[(model, s)], ep = attention(os.path.join(root, f"{model}_s{s}", "best.pt"), data, te)
                print(f"{name}: {model} seed {s} done (best.pt epoch {ep})", flush=True)

        ov = {"B3 instrument pooling vs B3 genre pooling, same model":
                  [overlap(att[("b3", s)]["inst"], att[("b3", s)]["genre"]) for s in S],
              "B3 instrument pooling vs B3 genre pooling, different seeds":
                  [overlap(att[("b3", s)]["inst"], att[("b3", r)]["genre"]) for s in S for r in S if s != r],
              "B3 instrument pooling, two seeds":
                  [overlap(att[("b3", s)]["inst"], att[("b3", r)]["inst"]) for s in S for r in S if r > s],
              "B3 genre pooling, two seeds":
                  [overlap(att[("b3", s)]["genre"], att[("b3", r)]["genre"]) for s in S for r in S if r > s],
              "B2 shared pooling, two seeds":
                  [overlap(att[("b2", s)]["inst"], att[("b2", r)]["inst"]) for s in S for r in S if r > s],
              "B2 shared pooling vs B3 instrument pooling, same seed index":
                  [overlap(att[("b2", s)]["inst"], att[("b3", s)]["inst"]) for s in S],
              "B2 shared pooling vs B3 genre pooling, same seed index":
                  [overlap(att[("b2", s)]["inst"], att[("b3", s)]["genre"]) for s in S]}

        pools = [("B3 instrument pooling", "b3", "inst"), ("B3 genre pooling", "b3", "genre"),
                 ("B2 shared pooling", "b2", "inst")]
        desc = {}
        for label, model, task in pools:
            per_seed = []
            for s in S:
                rows = [describe(att[(model, s)][task][r, : len(segs[r]) + 1], segs[r]) for r in range(len(te))]
                per_seed.append({k: float(np.nanmean([row[k] for row in rows])) for k in STATS})
            desc[label] = per_seed
        res[name] = {"overlap": ov, "describe": desc}

        md += [f"\n## {name}\n", "### How similar are the pooling distributions?\n",
               "| Pair | Overlap |", "|---|---|"]
        md += [f"| {k} | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} |" for k, v in ov.items()]
        md += ["\n### Where does the weight go?\n", "| Quantity | " + " | ".join(l for l, _, _ in pools) + " |",
               "|" + "---|" * (len(pools) + 1)]
        for k in STATS:
            cells = []
            for label, _, _ in pools:
                v = [d_[k] for d_ in desc[label]]
                cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
            md.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")

    json.dump(res, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", a.out + ".md")


if __name__ == "__main__":
    main()
