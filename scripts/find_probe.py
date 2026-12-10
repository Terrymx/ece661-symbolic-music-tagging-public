"""Ninth round, 9e and 9g: where is the instrument information that a joint encoder has less of?

Not one guessed property this time: the instrument information itself is read at three levels
(whole window, single part, single note), for large and small parts, layer by layer (9e); and the
directions that carry genre are taken out of the states to see what that does to it (9g). Nothing
is trained except ridge regressions; CPU. Rules and predictions: PROJECT_LOG.md, entry of 12-09
17:42 (proposal 9d-9g), written before this script existed.

Usage (on the server, from the project root; see run_find.sh):
    python -I code_v24/find_probe.py extract data/processed runs/diagnostics/attr9/part_families.npz \
        runs/diagnostics/attr9/find/probe --set stored --runs b3_s0=runs/v2_sweep_main/b3_s0/best.pt ...
    python -I code_v24/find_probe.py collect runs/diagnostics/attr9/find/probe runs/diagnostics/attr9/find

Samples (fixed, the same for every encoder of a set; first window of a score, evaluation mode, part
indices as stored):
    A  the scores of 9a (note_probe.sample): 1,000 train, 300 validation, 1,000 test scores with two
       or more parts of at least 8 notes; their parts of at least 8 notes, and 96 of their notes
    B  4,000 train, 1,000 validation and 2,000 test scores, any number of parts
The family of a part (part_families.py) is a probe target and a way to group parts; no model sees it.

A probe is a ridge regression from states to 0/1 targets (fitted on train, strength chosen per
target on validation R2), scored by the average precision on test; "macro" is the mean over targets.
    e1  window level: mean state of all notes -> the 12 instrument labels (sample B; label mask of
        the task applied on test)
    e2  part level: mean state of the notes of a part -> the family of that part (sample A; parts
        whose family is known; families with at least 10 positive test parts)
    e3  e2 scored only on the test parts that are not the largest part of their window
    e4  e2 scored only on the largest part of every window
    e5  note level: state of one note -> the family of its part (the families of e2)
    g1  e1 after the genre directions are removed, minus e1: a ridge regression from the mean state
        to the 10 genre labels (train scores that have genre labels) gives at most 10 directions;
        they are projected out of the standardised train, validation and test states and e1 is
        fitted again. g1_random: the same with random directions of the same number (mean of 5).
e1 and e2 are also given for the embeddings and every layer, e1 per label and e2 per family.
"input_fields" is not an encoder: the one-hot input fields of the notes (without the part index),
averaged the same way.

extract --save-parts also stores the test part states of every layer (float16) for the CKA of
collect: linear CKA per layer between encoders, on the same test parts.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

N_B = {0: 4000, 1: 1000, 2: 2000}
MIN_PART, MIN_POS = 8, 10
LAMBDAS = [1e-4, 1e-2, 1.0, 100.0]
RULES = {"e1": "Window level: instrument labels from the mean state (macro-AP)",
         "e2": "Part level: family of a part from its mean state (macro-AP)",
         "e3": "Part level, parts other than the largest of the window",
         "e4": "Part level, the largest part of the window",
         "e5": "Note level: family of the note's part from the note state (macro-AP)"}


def ridge_fit(Xtr, Ytr, Xva, Yva):
    """Ridge regression per target, strength chosen on validation R2. Returns the function that
    scores new rows and the weights with respect to the input columns [columns, targets]."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-8
    z = lambda X: ((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float64)    # noqa: E731
    A, B = z(Xtr), z(Xva)
    Ytr, Yva = Ytr.astype(np.float64), Yva.astype(np.float64)
    ym = Ytr.mean(0)
    w, V = np.linalg.eigh(A.T @ A / len(A))
    w = np.clip(w, 0, None)
    b = V.T @ (A.T @ (Ytr - ym) / len(A))
    Ws, val = [], []
    for lam in LAMBDAS:
        Ws.append(V @ (b / (w[:, None] + lam)))
        P = B @ Ws[-1] + ym
        val.append(1 - ((P - Yva) ** 2).sum(0) / np.maximum(((Yva - Yva.mean(0)) ** 2).sum(0), 1e-12))
    pick = np.argmax(np.array(val), 0)
    W = np.stack([Ws[k][:, j] for j, k in enumerate(pick)], 1)
    W_in = np.zeros((Xtr.shape[1], W.shape[1]))
    W_in[keep] = W / sd[keep][:, None]
    return (lambda X: z(X) @ W + ym), W_in


def ap_cols(Y, S, cols, mask=None):
    """Average precision per column (nan where a column is not in `cols` or has no positive row)."""
    from sklearn.metrics import average_precision_score
    out = np.full(Y.shape[1], np.nan)
    for j in cols:
        r = np.ones(len(Y), bool) if mask is None else mask[:, j] > 0
        if Y[r, j].sum() > 0:
            out[j] = average_precision_score(Y[r, j], S[r, j])
    return out


def onehot(v, n):
    out = np.zeros((len(v), n), dtype=np.float32)
    out[np.arange(len(v)), v] = 1.0
    return out


def remove_directions(W):
    """Orthonormal basis of the column space of W (the directions a linear read-out uses)."""
    U, s, _ = np.linalg.svd(W, full_matrices=False)
    return U[:, s > 1e-8 * s.max()]


def measure(S, T, data, tags):
    """All numbers of one encoder. S: states (see collect_states), T: targets (see targets)."""
    n_tags, L = len(tags), len(S["score"][2])
    res = {"layers": {"e1": [], "e2": []}}
    # e1: window level
    rows = T["score"]
    Y = {s: data.Y["inst"][rows[s]] for s in rows}
    M = data.M["inst"][rows[2]]
    for li in range(L):
        pred, _ = ridge_fit(S["score"][0][li], Y[0], S["score"][1][li], Y[1])
        ap = ap_cols(Y[2], pred(S["score"][2][li]), range(n_tags), M)
        res["layers"]["e1"].append(float(np.nanmean(ap)))
    res["e1"], res["per_tag_e1"] = res["layers"]["e1"][-1], dict(zip(tags, ap.tolist()))
    # e2-e4: part level
    tab = {s: T["part"][s] for s in T["part"]}
    known = {s: tab[s][:, 2] >= 0 for s in tab}
    Yp = {s: onehot(tab[s][known[s], 2], n_tags) for s in tab}
    fams = [j for j in range(n_tags) if Yp[2][:, j].sum() >= MIN_POS]
    for li in range(L):
        pred, _ = ridge_fit(S["part"][0][li][known[0]], Yp[0], S["part"][1][li][known[1]], Yp[1])
        sc = pred(S["part"][2][li][known[2]])
        ap = ap_cols(Yp[2], sc, fams)
        res["layers"]["e2"].append(float(np.nanmean(ap)))
    res["e2"], res["per_family_e2"] = res["layers"]["e2"][-1], {tags[j]: float(ap[j]) for j in fams}
    largest = tab[2][known[2], 3] == 1
    for key, sub in (("e3", ~largest), ("e4", largest)):
        cols = [j for j in fams if Yp[2][sub, j].sum() >= MIN_POS]
        ap = ap_cols(Yp[2][sub], sc[sub], cols)
        res[key], res["per_family_" + key] = float(np.nanmean(ap)), {tags[j]: float(ap[j]) for j in cols}
    # e5: note level
    kn = {s: T["note"][s] >= 0 for s in T["note"]}
    Yn = {s: onehot(T["note"][s][kn[s]], n_tags) for s in kn}
    pred, _ = ridge_fit(S["note"][0][kn[0]], Yn[0], S["note"][1][kn[1]], Yn[1])
    cols = [j for j in fams if Yn[2][:, j].sum() >= MIN_POS]
    ap = ap_cols(Yn[2], pred(S["note"][2][kn[2]]), cols)
    res["e5"], res["per_family_e5"] = float(np.nanmean(ap)), {tags[j]: float(ap[j]) for j in cols}
    # g1: the genre directions taken out of the mean states of the last layer
    X = {s: S["score"][s][-1] for s in rows}
    mu, sd = X[0].mean(0), X[0].std(0)
    keep = sd > 1e-8
    Z = {s: ((X[s][:, keep] - mu[keep]) / sd[keep]).astype(np.float64) for s in X}
    gm = {s: data.M["genre"][rows[s]][:, 0] > 0 for s in rows}
    Yg = {s: data.Y["genre"][rows[s]] for s in rows}
    _, Wg = ridge_fit(Z[0][gm[0]], Yg[0][gm[0]], Z[1][gm[1]], Yg[1][gm[1]])
    Q = remove_directions(Wg)

    def e1_of(feats):
        p, _ = ridge_fit(feats[0], Y[0], feats[1], Y[1])
        return float(np.nanmean(ap_cols(Y[2], p(feats[2]), range(n_tags), M)))

    def genre_of(feats):
        p, _ = ridge_fit(feats[0][gm[0]], Yg[0][gm[0]], feats[1][gm[1]], Yg[1][gm[1]])
        return float(np.nanmean(ap_cols(Yg[2][gm[2]], p(feats[2][gm[2]]), range(5))))

    out = lambda B: {s: Z[s] - (Z[s] @ B) @ B.T for s in Z}        # noqa: E731
    base, removed = e1_of(Z), out(Q)
    rnd = []
    for j in range(5):
        R, _ = np.linalg.qr(np.random.default_rng(6000 + j).standard_normal((Z[0].shape[1], Q.shape[1])))
        rnd.append(e1_of(out(R)) - base)
    res.update({"g1": e1_of(removed) - base, "g1_random": float(np.mean(rnd)), "e1_standardised": base,
                "genre_ap_top5": genre_of(Z), "genre_ap_top5_removed": genre_of(removed), "genre_rank": int(Q.shape[1]),
                "n": {"scores": {str(s): len(rows[s]) for s in rows}, "parts": {str(s): int(known[s].sum()) for s in known},
                      "notes": {str(s): int(kn[s].sum()) for s in kn}, "families": [tags[j] for j in fams],
                      "test_parts_not_largest": int((~largest).sum()), "test_parts_largest": int(largest.sum())}})
    return res


def targets(tn, data, fam, smp_a, smp_b):
    T = {"part": {}, "note": {}, "score": smp_b}
    for split, (rows, notes) in smp_a.items():
        parts, nfam = [], []
        for k, i in enumerate(rows):
            track = np.asarray(data.tok[data.off[i]: data.off[i] + min(int(data.n_notes[i]), data.max_len),
                                        tn.TRACK_FIELD]).astype(np.int64)
            cnt = np.bincount(track, minlength=16)
            big = np.flatnonzero(cnt >= MIN_PART)
            top = big[np.argmax(cnt[big])]
            parts += [(k, int(p), int(fam[i, p]), int(p == top)) for p in big]
            nfam.append(fam[i, track[notes[k]]].astype(np.int64))
        T["part"][split] = np.array(parts, dtype=np.int64)      # score position, part, family, largest
        T["note"][split] = np.concatenate(nfam)
    return T


def first_windows(data, rows, device, bs=16):
    order = np.argsort([-min(int(data.n_notes[i]), data.max_len) for i in rows], kind="stable")
    for b in range(0, len(order), bs):
        pick = order[b: b + bs]
        x, pad, g = data.collate([(int(rows[k]), 0) for k in pick], False, None, device)
        yield pick, x, pad, g


def collect_states(tn, data, smp_a, smp_b, T, layers_fn):
    """layers_fn(x, pad, g) -> [layers, batch, notes, d]. Returns
    {"score": {split: [per layer: [scores, d]]}, "part": {split: [per layer: [parts, d]]}, "note": {split: [notes, d]}}"""
    import torch
    import torch.nn.functional as F
    S = {"score": {}, "part": {}, "note": {}}
    with torch.no_grad():
        for split, (rows, notes) in smp_a.items():
            tab = T["part"][split]
            at = {(int(k), int(p)): r for r, (k, p, _, _) in enumerate(tab)}
            P, N = None, [None] * len(rows)
            for pick, x, pad, g in first_windows(data, rows, "cpu"):
                H = layers_fn(x, pad, g)
                hot = F.one_hot(x[..., tn.TRACK_FIELD], 16).float() * (~pad).unsqueeze(-1)
                mean = (torch.einsum("lbtd,btp->blpd", H, hot) / hot.sum(1).clamp(min=1.0)[:, None, :, None]).numpy()
                if P is None:
                    P = np.zeros((len(tab), H.size(0), H.size(-1)), dtype=np.float32)
                for b, k in enumerate(pick):
                    for p in np.flatnonzero(hot[b].sum(0).numpy() >= MIN_PART):
                        P[at[(int(k), int(p))]] = mean[b, :, p]
                    N[k] = H[-1, b, torch.from_numpy(notes[k])].numpy()
            S["part"][split] = [P[:, li] for li in range(P.shape[1])]
            S["note"][split] = np.concatenate(N)
        for split, rows in smp_b.items():
            out = None
            for pick, x, pad, g in first_windows(data, rows, "cpu"):
                H = layers_fn(x, pad, g)
                live = (~pad).float()
                mean = ((H * live[None, :, :, None]).sum(2) / live.sum(1)[None, :, None]).numpy()     # [layers, batch, d]
                if out is None:
                    out = np.zeros((len(rows), H.size(0), H.size(-1)), dtype=np.float32)
                out[pick] = mean.transpose(1, 0, 2)
            S["score"][split] = [out[:, li] for li in range(out.shape[1])]
    return S


def dump(obj, path):
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def extract(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
    import note_probe as npb
    import train_neural as tn
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.out, a.set), exist_ok=True)
    runs = [r.split("=", 1) for r in a.runs]
    done = lambda n: os.path.exists(os.path.join(a.out, a.set, n + ".json"))      # noqa: E731
    todo = [(n, p) for n, p in runs if not done(n)] + [(f"random_s{s}", None) for s in a.random_seeds if not done(f"random_s{s}")]
    if a.input_fields and not done("input_fields"):
        todo.insert(0, ("input_fields", None))
    if not todo:
        print(f"{a.set}: nothing to do", flush=True)
        return
    first = next((torch.load(p, map_location="cpu", weights_only=True)["config"] for _, p in todo + runs if p), None)
    fold = a.fold if first is None else first.get("fold", -1)
    data = tn.Data(a.data, 1024)
    if fold >= 0:
        data.use_fold(fold)
    tags = data.tags["inst"]
    fam = np.load(a.families)["family"]
    assert fam.shape == (len(data.split), 16)
    if a.scale < 1:                                               # for a quick check of the code only
        npb.N_SCORES = {k: max(40, int(v * a.scale)) for k, v in npb.N_SCORES.items()}
    smp_a = npb.sample(tn, data)
    smp_b = {s: np.random.default_rng(5000 + s).permutation(np.flatnonzero(data.split == s))[: max(60, int(n * a.scale))]
             for s, n in N_B.items()}
    T = targets(tn, data, fam, smp_a, smp_b)
    print(f"{a.set}: fold {fold}; parts " + ", ".join(f"{s} {len(T['part'][s])}" for s in T["part"])
          + "; scores " + ", ".join(f"{s} {len(smp_b[s])}" for s in smp_b), flush=True)
    sizes = tn.FIELD_SIZES[:4]
    for name, path in todo:
        if name == "input_fields":
            cfg, epoch = {"model": "input_fields"}, None
            layers_fn = lambda x, pad, g: torch.cat([F.one_hot(x[..., f], n).float() for f, n in enumerate(sizes)], -1)[None]  # noqa: E731
        else:
            if path is None:
                cfg = dict(first or {}, model="b3")
                cfg = {k: cfg[k] for k in ("model", "d", "layers", "heads", "drop", "max_len", "no_globals")}
                torch.manual_seed(int(name.split("_s")[1]))
                model, epoch = tn.build_model(cfg, {t: len(v) for t, v in data.tags.items()}), None
            else:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                cfg, epoch = ck["config"], ck["epoch"]
                assert cfg.get("fold", -1) == fold and cfg["max_len"] == 1024 and not cfg.get("part_context"), (name, cfg.get("fold"))
                model = tn.build_model(cfg, {t: len(v) for t, v in data.tags.items()})
                model.load_state_dict(ck["model"])
            assert model.tails is None
            model.eval()
            layers_fn = lambda x, pad, g, model=model: torch.stack(npb.layer_states(tn, model, x, pad, g))     # noqa: E731
        S = collect_states(tn, data, smp_a, smp_b, T, layers_fn)
        res = measure(S, T, data, tags)
        if a.save_parts and name != "input_fields":
            np.save(os.path.join(a.out, a.set, name + "_parts.npy"), np.stack(S["part"][2], 1).astype(np.float16))
        dump({"set": a.set, "fold": fold, "name": name, "path": path, "model": cfg["model"], "epoch": epoch, **res},
             os.path.join(a.out, a.set, name + ".json"))
        print(f"{a.set}/{name}: written", flush=True)
    print(f"{a.set}: DONE", flush=True)


def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float((np.linalg.norm(Y.T @ X) ** 2) / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def collect(a):
    """Per-encoder files -> 9e.json and 9g.json in the format find_report.py reads, plus the CKA."""
    res = {}
    for f in sorted(glob.glob(os.path.join(a.root, "*", "*.json"))):
        r = json.load(open(f))
        m = re.match(r"(.+)_s(\d+)$", r["name"])
        model, seed = (m.group(1), m.group(2)) if m else (r["name"], "0")
        res.setdefault(r["set"], {}).setdefault(model, {})[seed] = r
    folds = sorted((s for s in res if re.fullmatch(r"f\d", s)), key=lambda s: int(s[1:]))

    def quantity(key, label, in_rules=True):
        return {"label": label, "in_rules": in_rules,
                "stored": {m: {s: r[key] for s, r in v.items()} for m, v in res.get("stored", {}).items()},
                "folds": {f[1:]: {m: {s: r[key] for s, r in v.items()} for m, v in res[f].items()} for f in folds}}

    mean_of = lambda v, get: np.mean([get(r) for r in v.values()], 0).tolist()        # noqa: E731
    S = res.get("stored", {})
    e = {"part": "9e", "title": "Instrument information at window, part and note level",
         "quantities": {k: quantity(k, lab) for k, lab in RULES.items()},
         "layers": {m: {k: mean_of(v, lambda r, k=k: r["layers"][k]) for k in ("e1", "e2")} for m, v in S.items()},
         "per_tag_e1": {m: {t: float(np.mean([r["per_tag_e1"][t] for r in v.values()])) for t in next(iter(v.values()))["per_tag_e1"]}
                        for m, v in S.items()},
         "per_family": {k: {m: {t: float(np.mean([r["per_family_" + k].get(t, np.nan) for r in v.values()]))
                                for t in next(iter(v.values()))["per_family_" + k]} for m, v in S.items()} for k in ("e2", "e3", "e4", "e5")},
         "n": next(iter(next(iter(S.values())).values()))["n"] if S else None}
    # CKA per layer on the stored test part states
    files = {os.path.basename(f)[: -len("_parts.npy")]: f for f in glob.glob(os.path.join(a.root, "stored", "*_parts.npy"))}
    groups = {}
    for n in files:
        m = re.match(r"(.+)_s(\d+)$", n)
        groups.setdefault(m.group(1), []).append(n)
    if "b1_inst" in groups:
        arr = {n: np.load(f).astype(np.float64) for n, f in files.items()}
        L = next(iter(arr.values())).shape[1]
        pairs = {"b1_inst, other seed": [(x, y) for x in groups["b1_inst"] for y in groups["b1_inst"] if x < y]}
        for g in sorted(groups):
            if g != "b1_inst":
                pairs[g] = [(x, y) for x in groups[g] for y in groups["b1_inst"]]
        e["cka_with_b1_inst"] = {k: [float(np.mean([cka(arr[x][:, li], arr[y][:, li]) for x, y in v])) for li in range(L)]
                                 for k, v in pairs.items()}
    g = {"part": "9g", "title": "The genre directions taken out of the mean states",
         "quantities": {"g1": quantity("g1", "Window-level instrument probe after removing the genre directions, minus before")},
         "extra": {k: {m: float(np.mean([r[k] for r in v.values()])) for m, v in S.items()}
                   for k in ("g1_random", "e1_standardised", "genre_ap_top5", "genre_ap_top5_removed", "genre_rank")},
         "extra_per_seed": {k: {m: {s: r[k] for s, r in v.items()} for m, v in S.items()} for k in ("g1", "g1_random", "e1_standardised")}}
    json.dump(e, open(os.path.join(a.out, "9e.json"), "w"), indent=1)
    json.dump(g, open(os.path.join(a.out, "9g.json"), "w"), indent=1)
    print("encoders:", {s: {m: len(v) for m, v in res[s].items()} for s in res})
    print("COLLECTED")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("data")
    e.add_argument("families")
    e.add_argument("out")
    e.add_argument("--set", required=True)
    e.add_argument("--runs", nargs="*", default=[], help="<name>=<best.pt> ...")
    e.add_argument("--random-seeds", type=int, nargs="*", default=[])
    e.add_argument("--input-fields", action="store_true")
    e.add_argument("--save-parts", action="store_true")
    e.add_argument("--fold", type=int, default=-1, help="only when the set has no checkpoint")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--scale", type=float, default=1.0, help="smaller samples, to check the code only")
    c = sub.add_parser("collect")
    c.add_argument("root")
    c.add_argument("out")
    a = p.parse_args()
    extract(a) if a.cmd == "extract" else collect(a)


if __name__ == "__main__":
    main()
