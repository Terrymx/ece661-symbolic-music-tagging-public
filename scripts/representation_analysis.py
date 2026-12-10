"""Do the two tasks ask the encoder for different representations? CKA and linear probes.

Usage (on the server, from the project root; needs one GPU):
    python -I code_v10/representation_analysis.py data/processed runs/diagnostics/mechanism/representation \
        --sets "no pretraining=runs/v2_sweep_main,runs/v4_sweep_nopre" \
               "pretrained=runs/v3_sweep_main,runs/v4_sweep_main"

A set is "<name>=<folder of b1_inst / b1_genre / b2 / b3 runs>,<folder of b4 runs>". For the
saved checkpoint (best.pt) of every run, and for two reference encoders (the random
initialisation of each seed; the masked-note pretraining checkpoint), the encoder is run
on the first window (up to 1,024 notes) of a fixed sample of scores. Nothing is trained
except the linear probes.

1. Similarity (linear CKA, test scores). Two kinds of features, per encoder layer: the mean
   of the states over the positions of the window, and the states of two fixed notes per
   score. Pairs of models always have different seeds, so a shared initialisation is never
   counted as similarity (with pretraining all models start from the same encoder; that
   holds for every pair alike).
2. Linear probes. A multi-label logistic regression on the mean state of the last layer
   (features standardised; L2 strength chosen on validation macro-AP), trained on a sample
   of train scores, for instrument families and for genre. The probe of task A on the
   encoder trained for task B alone says how much of what A needs is kept when only B is
   learned. All encoders are read the same way; the numbers are not the models' own
   results (those use the trained pooling and head and up to four windows).
Writes <out>.md and <out>.json.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
import train_neural as tn  # noqa: E402

MODELS = [("b1_inst", "Instrument-only B1", "instrument-only B1"), ("b1_genre", "Genre-only B1", "genre-only B1"),
          ("b2", "B2", "B2"), ("b3", "B3", "B3"), ("b4", "B4", "B4")]


@torch.no_grad()
def features(model, data, idx, device, notes=None, bs=128):
    """Encoder states of the first window of the scores `idx`.

    Returns the mean over positions [n, layers + 1, d] (every encoder layer, then the
    normalised output) and, if `notes` [n, k] is given, the states of those notes
    [n * k, layers + 1, d]."""
    model.eval()
    grabbed = []
    hooks = [layer.register_forward_hook(lambda m, i, o: grabbed.append(o)) for layer in model.enc.layers]
    L, d = len(model.enc.layers) + 1, model.norm.normalized_shape[0]
    mean = np.zeros((len(idx), L, d), np.float32)
    tok = None if notes is None else np.zeros((len(idx), notes.shape[1], L, d), np.float32)
    order = np.argsort(data.len[idx], kind="stable")
    for b in range(0, len(order), bs):
        rows = order[b: b + bs]
        x, pad, g = data.collate([(int(idx[r]), 0) for r in rows], False, None, device)
        grabbed.clear()
        with torch.autocast("cuda", dtype=torch.float16):
            h, full_pad = model.encode(x, pad, g)
        assert len(grabbed) == L - 1
        states = torch.stack([s.float() for s in grabbed] + [h.float()], 1)   # [B, L, T, d]
        keep = (~full_pad).float()[:, None, :, None]
        mean[rows] = ((states * keep).sum(2) / keep.sum(2)).cpu().numpy()
        if notes is not None:
            p = torch.from_numpy(notes[rows]).to(device) + int(model.use_globals)   # note index -> position
            tok[rows] = states.gather(2, p[:, None, :, None].expand(-1, L, -1, d)).transpose(1, 2).cpu().numpy()
    for h_ in hooks:
        h_.remove()
    return mean, None if tok is None else tok.reshape(-1, L, d)


def gram_parts(X):
    """[n, layers, d] features -> centred [layers, n, d] and the norm of X'X per layer."""
    X = np.ascontiguousarray((X - X.mean(0, keepdims=True)).transpose(1, 0, 2))
    return X, [np.linalg.norm((x.T @ x).astype(np.float64)) for x in X]


def cka(a, b):
    """Linear CKA per layer for two outputs of gram_parts: |X'Y|^2 / (|X'X| |Y'Y|), Frobenius norms."""
    (X, nx), (Y, ny) = a, b
    return [float(np.linalg.norm((x.T @ y).astype(np.float64)) ** 2 / (p * q)) for x, y, p, q in zip(X, Y, nx, ny)]


def probe(Xtr, Ytr, Mtr, Xva, Xte, device, strengths=(1e-5, 1e-4, 1e-3, 1e-2)):
    """Multi-label logistic regression per L2 strength (full batch, L-BFGS). Returns
    [(validation scores, test scores), ...] in the order of `strengths`."""
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    T = [torch.from_numpy((X - mu) / sd).to(device) for X in (Xtr, Xva, Xte)]
    Y, M = torch.from_numpy(Ytr).to(device), torch.from_numpy(Mtr).to(device)
    out = []
    for wd in strengths:
        W = torch.zeros(T[0].shape[1], Y.shape[1], device=device, requires_grad=True)
        b = torch.zeros(Y.shape[1], device=device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=300, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(T[0] @ W + b, Y, reduction="none") * M).sum() / M.sum() \
                + wd * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            out.append(tuple((X @ W + b).cpu().numpy() for X in T[1:]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--sets", nargs="+", required=True, help='"<name>=<folder of b1/b2/b3 runs>,<folder of b4 runs>"')
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--probe-train", type=int, default=16000, help="train scores the probes are fitted on")
    p.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N scores of every split")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    S = a.seeds

    data = tn.Data(a.data, 1024)
    n_tags = {t: len(v) for t, v in data.tags.items()}
    rng = np.random.default_rng(0)
    tr = np.sort(rng.permutation(np.flatnonzero(data.split == 0))[: a.probe_train])
    va, te = np.flatnonzero(data.split == 1), np.flatnonzero(data.split == 2)
    if a.limit:
        tr, va, te = tr[: a.limit], va[: a.limit], te[: a.limit]
    notes = np.stack([rng.integers(0, data.len[i], 2) for i in te])       # two notes of the first window
    print(f"probe train {len(tr)}, validation {len(va)}, test {len(te)}", flush=True)

    def run_model(model):
        """CKA features on test, probe results for both tasks."""
        model = model.to(device)
        mte, tok = features(model, data, te, device, notes)
        X = {"tr": features(model, data, tr, device)[0][:, -1], "va": features(model, data, va, device)[0][:, -1],
             "te": mte[:, -1]}
        res = {}
        for t in ("inst", "genre"):
            lab = data.M[t][tr].sum(1) > 0
            fits = probe(X["tr"][lab], data.Y[t][tr][lab], data.M[t][tr][lab], X["va"], X["te"], device)
            val = [float(np.nanmean(tn.per_tag_ap(data.Y[t][va], data.M[t][va], sv))) for sv, _ in fits]
            ap = tn.per_tag_ap(data.Y[t][te], data.M[t][te], fits[int(np.argmax(val))][1])
            res[t] = {"macro_ap": float(np.nanmean(ap)), "macro_ap_top5": float(np.nanmean(ap[:5])),
                      "strength_index": int(np.argmax(val)), "val_macro_ap": max(val)}
        return {"mean": gram_parts(mte), "tok": gram_parts(tok)}, res

    def trained(path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = tn.build_model(ck["config"], n_tags)
        model.load_state_dict(ck["model"])
        return model, ck["config"]

    feats, probes, out = {}, {}, {"seeds": S, "probe_train": int(len(tr)), "sets": {}}
    base, start_label = None, {}
    for spec in a.sets:
        name, roots = spec.split("=")
        root, root4 = roots.split(",")
        for m, _, _ in MODELS:
            for s in S:
                model, c = trained(os.path.join(root4 if m == "b4" else root, f"{m}_s{s}", "best.pt"))
                feats[(name, m, s)], probes[(name, m, s)] = run_model(model)
                base = base or c
                print(f"{name}: {m} seed {s} done", flush=True)
        # the encoder every run of the set starts from: the pretraining checkpoint, or the random
        # initialisation of its seed (train_neural.py seeds torch and builds the encoder first)
        init = c.get("init", "")
        start_label[name] = "Pretrained encoder, not fine-tuned" if init else "Random initialisation"
        for s in S:
            torch.manual_seed(s)
            model = tn.Tagger({}, "task", c["d"], c["layers"], c["heads"], 4 * c["d"], c["drop"], c["max_len"],
                              not c["no_globals"])
            if init:
                tn.load_encoder(model, init)
            if init and s != S[0]:      # one checkpoint: the same for every seed
                feats[(name, "start", s)], probes[(name, "start", s)] = feats[(name, "start", S[0])], None
            else:
                feats[(name, "start", s)], probes[(name, "start", s)] = run_model(model)
        print(f"{name}: starting point done", flush=True)

    L = base["layers"] + 1
    layer_names = [f"Layer {i + 1}" for i in range(L - 1)] + ["Output"]

    def pm(v):
        return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"

    md = ["# Representations of the single-task and the joint encoders\n",
          "Generated by `scripts/representation_analysis.py`; do not edit by hand.\n",
          f"Saved checkpoint (`best.pt`) of every run, seeds {', '.join(map(str, S))}; first window (up to 1,024 "
          f"notes) of each score. Nothing here is corrected for multiple comparisons; it is a description.\n"]
    for spec in a.sets:
        name = spec.split("=")[0]
        start = start_label[name]
        res = out["sets"][name] = {"probe": {}, "cka": {}}

        md += [f"\n## {name}\n", "### Linear probes on the mean state of the last layer\n",
               f"Test macro-AP of a logistic regression fitted on {len(tr):,} train scores "
               f"(mean ± std over the seeds of the encoder).\n",
               "| Encoder | Instruments | Genre (top 5) | Genre (all 10) |", "|---|---|---|---|"]
        for m, label in [("start", start)] + [x[:2] for x in MODELS]:
            ss = [s for s in S if probes[(name, m, s)] is not None]
            r = [probes[(name, m, s)] for s in ss]
            cells = [[x["inst"]["macro_ap"] for x in r], [x["genre"]["macro_ap_top5"] for x in r],
                     [x["genre"]["macro_ap"] for x in r]]
            res["probe"][label] = {"seeds": ss, "inst": cells[0], "genre_top5": cells[1], "genre_all": cells[2],
                                   "strength_index": [[x[t]["strength_index"] for x in r] for t in ("inst", "genre")]}
            md.append(f"| {label} | " + " | ".join(pm(v) for v in cells) + " |")

        def pairs(m1, m2):
            if m1 == m2:
                return [((name, m1, s), (name, m1, r)) for s, r in itertools.combinations(S, 2)]
            if m1 == "start":      # every model against its own starting point
                return [((name, "start", s), (name, m2, s)) for s in S]
            return [((name, m1, s), (name, m2, r)) for s in S for r in S if s != r]

        rows = [("Instrument-only B1, two seeds", "b1_inst", "b1_inst"), ("Genre-only B1, two seeds", "b1_genre", "b1_genre"),
                ("Instrument-only B1 vs genre-only B1", "b1_inst", "b1_genre")]
        for m, label, _ in MODELS[2:]:
            rows += [(f"{label}, two seeds", m, m), (f"{label} vs instrument-only B1", m, "b1_inst"),
                     (f"{label} vs genre-only B1", m, "b1_genre")]
        rows += [(f"{start} vs {low}", "start", m) for m, _, low in MODELS]
        for kind, title in (("mean", "mean state of the window"), ("tok", "states of single notes")):
            md += [f"\n### Similarity (linear CKA), {title}\n",
                   f"{len(te):,} test scores" + (", two fixed notes each" if kind == "tok" else "") +
                   "; mean ± std over the pairs of models. Pairs of trained models have different seeds; "
                   "a model is compared with its own starting point.\n",
                   "| Pair | " + " | ".join(layer_names) + " |", "|" + "---|" * (L + 1)]
            res["cka"][kind] = {}
            for label, m1, m2 in rows:
                v = np.array([cka(feats[x][kind], feats[y][kind]) for x, y in pairs(m1, m2)])    # pairs x layers
                res["cka"][kind][label] = {"n_pairs": len(v), "mean": v.mean(0).tolist(),
                                           "std": (v.std(0, ddof=1) if len(v) > 1 else v[0] * 0).tolist()}
                md.append(f"| {label} | " + " | ".join(pm(list(v[:, l])) for l in range(L)) + " |")
    json.dump(out, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    open(a.out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("wrote", a.out + ".md", flush=True)


if __name__ == "__main__":
    main()
