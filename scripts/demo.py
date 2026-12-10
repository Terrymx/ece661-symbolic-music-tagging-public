"""Tag MIDI files with one saved joint model: instrument families and genres from a single checkpoint.

Usage (from the project root; a GPU is used if there is one, otherwise the CPU):
    python -I scripts/demo.py --run runs/v3_sweep_main/b3_s0 --midi some_score.mid [more.mid ...]
    python -I scripts/demo.py --run runs/v3_sweep_main/b3_s0 --check 20 --mid-root data/pdmx_mid

The run folder must hold best.pt and single_checkpoint.json (written by eval_checkpoint.py:
the per-tag decision thresholds fitted on validation). A MIDI file goes through exactly the
steps of build_tokens.py (and build_bars.py for b4); programs, percussion flags and track
names are never read. Predictions are the mean over up to 4 evenly spaced 1024-note
windows, as in the evaluation.

--check N re-tags the first N test scores from their MIDI files and compares the
probabilities with the ones eval_checkpoint.py stored for the same checkpoint.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
import build_bars  # noqa: E402
import build_tokens  # noqa: E402
import train_neural as tn  # noqa: E402


class OneScore(tn.Data):
    """A tn.Data that holds a single tokenised score."""

    def __init__(self, tok, glob, bar, max_len, tags):
        self.tok, self.off = tok, np.array([0, len(tok)])
        self.glob = np.array([glob], dtype=np.int64)
        self.bar, self.max_len, self.tags = bar, max_len, tags
        self.n_notes = np.diff(self.off)


def load(run, device):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=True)
    c = ck["config"]
    meta = json.load(open(os.path.join(c["data"], "b0_meta.json"), encoding="utf-8"))
    tags = {"inst": meta["instruments"], "genre": meta["genres"]}
    model = tn.build_model(c, {t: len(v) for t, v in tags.items()}).to(device)
    model.load_state_dict(ck["model"])
    thr = json.load(open(os.path.join(run, "single_checkpoint.json"), encoding="utf-8"))["thresholds"]
    return model, c, tags, thr, ck["epoch"]


def tag(model, c, tags, path, device):
    _, tok, glob = build_tokens.tokens((0, path, 4096))
    bar = build_bars.bars((0, path, 4096))[1] if c["model"].startswith("b4") else None
    data = OneScore(tok, glob, bar, c["max_len"], tags)
    out = tn.predict(model, data, np.array([0]), device, c["eval_windows"])
    return {t: v[0] for t, v in out.items()}, len(tok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--midi", nargs="*", default=[])
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--mid-root", default="data/pdmx_mid")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, c, tags, thr, epoch = load(a.run, device)
    print(f"{a.run}: model {c['model']}, checkpoint of epoch {epoch}, device {device}")

    for path in a.midi:
        probs, n = tag(model, c, tags, path, device)
        print(f"\n{path}  ({n} notes read)")
        for t, title in (("inst", "Instrument families"), ("genre", "Genres")):
            if t not in probs:
                continue
            order = np.argsort(-probs[t])
            yes = [tags[t][j] for j in order if probs[t][j] >= thr[t][tags[t][j]]]
            print(f"  {title}: {', '.join(yes) if yes else '(none above its threshold)'}")
            print("    " + "  ".join(f"{tags[t][j]} {probs[t][j]:.2f}{'*' if probs[t][j] >= thr[t][tags[t][j]] else ''}"
                                     for j in order[:6]) + "   (* = above the tag's threshold)")

    if a.check:
        d = np.load(os.path.join(c["data"], "b0_dataset.npz"))
        te = np.flatnonzero(d["split"] == 2)
        ref = {t: np.load(os.path.join(a.run, f"test_scores_best_{t}.npy")) for t in model.heads}
        worst, flips, cells = 0.0, 0, 0
        for r in range(a.check):
            path = os.path.join(a.mid_root, "mid", str(d["path"][te[r]])[len("./data/"):-len(".json")] + ".mid")
            probs, _ = tag(model, c, tags, path, device)
            for t in probs:
                worst = max(worst, float(np.abs(probs[t] - ref[t][r]).max()))
                th = np.array([thr[t][x] for x in tags[t]])
                flips += int(((probs[t] >= th) != (ref[t][r] >= th)).sum())
                cells += len(th)
        print(f"\ncheck on {a.check} test scores: max |demo - stored probability| = {worst:.4f}; "
              f"{flips} of {cells} yes/no decisions differ")


if __name__ == "__main__":
    main()
