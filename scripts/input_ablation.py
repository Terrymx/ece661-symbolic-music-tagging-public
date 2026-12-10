"""Which information in a score does each task use? Input ablations at test time.

Usage (on the server, from the project root; needs one GPU):
    python -I code_v10/input_ablation.py data/processed runs/diagnostics/mechanism/input_ablation \
        --sets "no pretraining=runs/v2_sweep_main" "pretrained=runs/v3_sweep_main"

The saved checkpoint (best.pt) of every b1_inst, b1_genre, b2 and b3 run of a set scores
the test set again, each time with one kind of information taken out of the note tokens.
Nothing is trained. Two groups of ablations:

  a statistic of the score is removed
    one part            every note is assigned to the same part
    register removed    pitches folded into one octave (pitch classes kept)
    durations equal     every duration replaced by the most frequent one of the window
  the statistics are kept, the arrangement of the notes is destroyed
    pitches shuffled    the pitches of each part are handed to its notes in random order
    durations shuffled  the same for the durations of each part
    note order shuffled the notes of the window in random order (a bag of notes)

The random orders are the same for every model. A drop says that the trained model relies
on that information; the changed scores are unlike the training data, so a drop is not a
measure of how much a model trained without that information would lose.
Writes <out>.md and <out>.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
import train_neural as tn  # noqa: E402

PITCH, DUR, PART = 2, 3, tn.TRACK_FIELD


def one_part(x, pad, gen):
    x = x.clone()
    x[..., PART] = 0
    return x


def fold_register(x, pad, gen):
    x = x.clone()
    x[..., PITCH] = torch.where(pad, x[..., PITCH], 60 + x[..., PITCH] % 12)
    return x


def equal_durations(x, pad, gen):
    counts = torch.zeros(x.size(0), tn.FIELD_SIZES[DUR], dtype=torch.long, device=x.device)
    counts.scatter_add_(1, x[..., DUR], (~pad).long())
    x = x.clone()
    x[..., DUR] = torch.where(pad, x[..., DUR], counts.argmax(1, keepdim=True).expand(-1, x.size(1)))
    return x


def within_parts(field):
    def f(x, pad, gen):
        T = x.size(1)
        part = x[..., PART].masked_fill(pad, 99)                                    # padding last
        r = torch.rand(x.shape[:2], generator=gen, dtype=torch.float64).to(x.device)
        src = (part + r).argsort(1)                                                 # part by part, random inside
        dst = (part * T + torch.arange(T, device=x.device)).argsort(1)              # part by part, in order
        x = x.clone()
        x[..., field] = x[..., field].clone().scatter_(1, dst, x[..., field].gather(1, src))
        return x
    return f


def shuffle_notes(x, pad, gen):
    r = torch.rand(x.shape[:2], generator=gen, dtype=torch.float64).to(x.device)
    src = r.masked_fill(pad, 2.0).argsort(1)                                        # real notes first, random order
    return x.gather(1, src[..., None].expand_as(x))                                 # padding is at the end already


CONDITIONS = [("intact", "Intact score", None),
              ("one_part", "One part", one_part),
              ("fold_register", "Register removed (one octave)", fold_register),
              ("equal_durations", "Durations equal", equal_durations),
              ("shuffle_pitch", "Pitches shuffled inside each part", within_parts(PITCH)),
              ("shuffle_dur", "Durations shuffled inside each part", within_parts(DUR)),
              ("shuffle_notes", "Note order shuffled", shuffle_notes)]
MODELS = [("b1_inst", "B1"), ("b1_genre", "B1"), ("b2", "B2"), ("b3", "B3")]
METRICS = [("inst", "Instruments", 12), ("genre", "Genre (top 5)", 5)]


def check_transforms(data, idx, device):
    """The ablations keep what they claim to keep (run on one batch of test scores)."""
    x, pad, _ = data.collate([(int(i), 0) for i in idx], False, None, device)
    for key, _, fn in CONDITIONS[1:]:
        y = fn(x, pad, torch.Generator().manual_seed(0))
        assert y.shape == x.shape and bool((y[pad] == x[pad]).all()), key
        changed = [f for f in range(x.size(2)) if not bool((y[..., f] == x[..., f]).all())]
        for b in range(x.size(0)):
            n = int((~pad[b]).sum())
            a_, b_ = x[b, :n], y[b, :n]
            if key in ("shuffle_pitch", "shuffle_dur"):   # same values inside every part
                f = PITCH if key == "shuffle_pitch" else DUR
                for k in a_[:, PART].unique():
                    s = a_[:, PART] == k
                    assert bool((a_[s, f].sort().values == b_[s, f].sort().values).all()), key
            if key == "shuffle_notes":                    # the same notes, as a multiset of rows
                assert sorted(map(tuple, a_.tolist())) == sorted(map(tuple, b_.tolist())), key
        print(f"  {key}: fields changed {changed}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--sets", nargs="+", required=True, help='"<name>=<folder of b1 / b2 / b3 runs>"')
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--models", nargs="+", default=[m for m, _ in MODELS], choices=[m for m, _ in MODELS],
                   help="which runs of each folder to score (default: all four)")
    p.add_argument("--limit", type=int, default=0, help="smoke test: only the first N test scores")
    a = p.parse_args()
    models = [(m, label) for m, label in MODELS if m in a.models]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    S = a.seeds

    data = tn.Data(a.data, 1024)
    te = np.flatnonzero(data.split == 2)
    if a.limit:
        te = te[: a.limit]
    check_transforms(data, te[:: max(len(te) // 48, 1)][:48], device)
    chance = {}
    for t, _, k in METRICS:   # macro-AP of scores that carry no information: mean share of positives
        Y, M = data.Y[t][te][:, :k], data.M[t][te][:, :k]
        chance[t] = float(np.mean((Y * M).sum(0) / M.sum(0)))

    out = {"seeds": S, "n_test": int(len(te)), "chance": chance, "sets": {}}
    for spec in a.sets:
        name, root = spec.split("=")
        res = out["sets"][name] = {}
        for m, _ in models:
            res[m] = {key: {} for key, _, _ in CONDITIONS}
            for s in S:
                ck = torch.load(os.path.join(root, f"{m}_s{s}", "best.pt"), map_location="cpu", weights_only=True)
                model = tn.build_model(ck["config"], {t: len(v) for t, v in data.tags.items()}).to(device)
                model.load_state_dict(ck["model"])
                for key, _, fn in CONDITIONS:
                    gen = torch.Generator().manual_seed(0)
                    sc = tn.predict(model, data, te, device, ck["config"]["eval_windows"],
                                    transform=None if fn is None else (lambda x, pad: fn(x, pad, gen)))
                    for t, _, k in METRICS:
                        if t in sc:
                            ap = tn.per_tag_ap(data.Y[t][te], data.M[t][te], sc[t])
                            res[m][key].setdefault(t, []).append(float(np.nanmean(ap[:k])))
                print(f"{name}: {m} seed {s} done  " +
                      " ".join(f"{key}={np.mean([v[-1] for v in res[m][key].values()]):.3f}" for key, _, _ in CONDITIONS),
                      flush=True)

    def cell(v, v0, c):
        """AP under the ablation; share of the intact model's margin over chance that is lost."""
        v, v0 = np.array(v), np.array(v0)
        return f"{v.mean():.3f} ({100 * np.mean((v0 - v) / (v0 - c)):.0f}%)"

    md = ["# Input ablations at test time\n", "Generated by `scripts/input_ablation.py`; do not edit by hand.\n",
          f"Saved checkpoint (`best.pt`) of every run, seeds {', '.join(map(str, S))}, {len(te):,} test scores. "
          "Each cell: test macro-AP with the ablated input, mean over seeds; in brackets the share of the "
          "margin of the intact model over chance that is lost (100% = no better than scores without "
          f"information; chance is {chance['inst']:.3f} for instruments and {chance['genre']:.3f} for the top-5 "
          "genres). The models were trained on intact scores only.\n"]
    for name, res in out["sets"].items():
        cols = [(m, t, f"{tl}, {ml}{' alone' if ml == 'B1' else ''}") for t, tl, _ in METRICS for m, ml in models
                if t in res[m]["intact"]]
        md += [f"\n## {name}\n", "| Input | " + " | ".join(c[2] for c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for key, label, _ in CONDITIONS:
            cells = [f"{np.mean(res[m][key][t]):.3f} ± {np.std(res[m][key][t], ddof=1):.3f}" if key == "intact"
                     else cell(res[m][key][t], res[m]["intact"][t], chance[t]) for m, t, _ in cols]
            md.append(f"| {label} | " + " | ".join(cells) + " |")
    json.dump(out, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    open(a.out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("wrote", a.out + ".md", flush=True)


if __name__ == "__main__":
    main()
