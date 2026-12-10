"""Ninth round, 9a: what do the note states of an encoder keep? Measured note by note.

Hypothesis under test (H1): the genre loss makes the state of a note carry more of the statistics
of the whole score and less of the part the note belongs to. Nothing is trained except ridge
regressions. Rules and predictions: PROJECT_LOG.md, entries of 12-09 01:59 and 02:03, written
before this script existed.

Usage (on the server, from the project root; CPU is enough, see run_note_probe.sh):
    python -I code_v24/note_probe.py extract data/processed runs/diagnostics/attr9/probe --set stored \
        --runs b3_s0=runs/v2_sweep_main/b3_s0/best.pt b3_s1=... --random-seeds 0 1 --threads 4
    python -I code_v24/note_probe.py report runs/diagnostics/attr9/probe runs/diagnostics/attr9/note_probe

extract: one json per encoder in <out>/<set>/. All checkpoints of a set must have the same --fold
(stored in their config; the stored split if absent). "random_s<seed>" is the untrained b3 of that
seed; "input_fields" is not an encoder but the one-hot fields of the note itself (onset delta,
sub-beat, pitch, duration; not the part index, which is an arbitrary number).

Sample (fixed, the same for every encoder of a set): 1,000 train, 300 validation and 1,000 test
scores whose first window (up to 1,024 notes) has at least two parts with 8 or more notes; in each,
up to 96 notes of those parts. Evaluation mode, part indices as stored.

Measured on the note states of the last layer after the final norm (what the pooling layers read);
1 and 2 also for the input embeddings and every layer:
    1  share of the variance of the note states that lies between the scores, between the parts
       inside a score, and inside the parts (test notes)
    2  same-part neighbour: how often the nearest note of the same score (cosine) is of the same
       part, divided by the rate expected by chance
    3-6  ridge regressions from a note's state to ten targets (fitted on the train notes, strength
       chosen on the validation notes, R2 on the test notes): four statistics of the note's part and
       the same four of the whole window (train_neural.group_statistics), the note's own pitch and
       log duration
    7  participation ratio of the covariance of the test note states (descriptive)
The six numbers the rules use: m1 = part share of 1, m2 = lift of 2, m3 = mean R2 of the part's
pitch mean and pitch sd, m4 = mean R2 of the part's log duration and density, m5 = mean R2 of the
four window statistics, m6 = mean R2 of the note's own pitch and log duration.

report: tables over the encoders of every set, the shape criteria on the stored split and the paired
tests on the new folds. Writes <out>.md and <out>.json.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

N_SCORES = {0: 1000, 1: 300, 2: 1000}     # train, validation, test
N_NOTES, MIN_PART = 96, 8
TARGETS = ["part pitch mean", "part pitch sd", "part log duration", "part density",
           "window pitch mean", "window pitch sd", "window log duration", "window density",
           "own pitch", "own log duration"]
MEASURES = {"m1": "Variance between parts of a score (share)", "m2": "Same-part neighbour (lift over chance)",
            "m3": "R2, register of the part", "m4": "R2, rhythm of the part",
            "m5": "R2, statistics of the window", "m6": "R2, the note's own pitch and duration",
            "pr": "Participation ratio"}
LAMBDAS = [1e-4, 1e-2, 1.0, 100.0]


def sample(tn, data, rng_base=4000):
    """{split: (rows, [note indices per score])} for the current split of `data`."""
    out = {}
    for split, n in N_SCORES.items():
        rng = np.random.default_rng(rng_base + split)
        rows, notes = [], []
        for i in rng.permutation(np.flatnonzero(data.split == split)):
            track = data.tok[data.off[i]: data.off[i] + min(int(data.n_notes[i]), data.max_len), tn.TRACK_FIELD]
            big = np.flatnonzero(np.bincount(track, minlength=16) >= MIN_PART)
            if len(big) < 2:
                continue
            ok = np.flatnonzero(np.isin(track, big))
            rows.append(int(i))
            notes.append(np.sort(rng.permutation(ok)[:N_NOTES]))
            if len(rows) == n:
                break
        assert len(rows) == n, (split, len(rows))
        out[split] = (rows, notes)
    return out


def layer_states(tn, model, x, pad, g):
    """Note states after the embeddings and after every encoder layer (the last with the final
    norm), without the leading score token: what Tagger.encode computes, layer by layer."""
    import torch
    h = sum(e(x[..., i]) for i, e in enumerate(model.emb))
    if model.ctx is not None:
        h = h + model.ctx[0](x[..., tn.CTX_FIELD]) + model.ctx[1](x[..., tn.CTX_FIELD + 1])
    lead = int(model.use_globals)
    if lead:
        h = torch.cat([sum(e(g[:, i]) for i, e in enumerate(model.gemb)).unsqueeze(1), h], 1)
        pad = torch.cat([pad.new_zeros(pad.size(0), 1), pad], 1)
    h = h + model.pos(torch.arange(h.size(1), device=h.device))[None]
    outs = [h]
    for layer in model.enc.layers:
        h = layer(h, src_key_padding_mask=pad)
        outs.append(h)
    outs[-1] = model.norm(outs[-1])
    return [o[:, lead:] for o in outs]


def batches(data, rows, notes, device, bs=16):
    """Batches of first windows, longest first: (positions in rows, x, pad, g)."""
    order = np.argsort([-min(int(data.n_notes[i]), data.max_len) for i in rows], kind="stable")
    for b in range(0, len(order), bs):
        pick = order[b: b + bs]
        x, pad, g = data.collate([(rows[k], 0) for k in pick], False, None, device)
        yield pick, x, pad, g


def collect_targets(tn, data, smp, device):
    """Per split: targets [N, 10], score index [N], part index [N], one-hot input fields [N, 332]."""
    import torch
    out = {}
    sizes = tn.FIELD_SIZES[:4]
    for split, (rows, notes) in smp.items():
        tg, sc, pt, fl = [None] * len(rows), [None] * len(rows), [None] * len(rows), [None] * len(rows)
        for pick, x, pad, g in batches(data, rows, notes, device, 64):
            part, _ = tn.group_statistics(x, pad, "part")
            win, _ = tn.group_statistics(x, pad, "score")
            own = torch.stack([x[..., tn.PITCH_FIELD].float(), torch.log1p(x[..., tn.DUR_FIELD].float())], -1)
            allt = torch.cat([part, win, own], -1)
            for b, k in enumerate(pick):
                idx = torch.from_numpy(notes[k]).to(device)
                tg[k] = allt[b, idx].double().cpu().numpy()
                sc[k] = np.full(len(idx), k)
                pt[k] = x[b, idx, tn.TRACK_FIELD].cpu().numpy()
                hot = np.zeros((len(idx), sum(sizes)), dtype=np.float32)
                base = 0
                for f, n in enumerate(sizes):
                    hot[np.arange(len(idx)), base + x[b, idx, f].cpu().numpy()] = 1.0
                    base += n
                fl[k] = hot
        out[split] = tuple(np.concatenate(v) for v in (tg, sc, pt, fl))
    return out


def collect_states(tn, data, smp, model, cfg, device):
    """Per split: list over layers of the states of the sampled notes [N, d] (train and validation:
    the last layer only)."""
    import torch
    out = {}
    with torch.no_grad():
        for split, (rows, notes) in smp.items():
            keep = None
            for pick, x, pad, g in batches(data, rows, notes, device):
                if cfg.get("part_context"):
                    x = tn.part_context(x, pad, cfg["part_context"] == "shuffled")
                hs = layer_states(tn, model, x, pad, g)
                hs = hs if split == 2 else hs[-1:]
                keep = keep or [[None] * len(rows) for _ in hs]
                for b, k in enumerate(pick):
                    idx = torch.from_numpy(notes[k]).to(device)
                    for li, h in enumerate(hs):
                        keep[li][k] = h[b, idx].float().cpu().numpy()
            out[split] = [np.concatenate(v) for v in keep]
    return out


def variance_shares(H, score, part):
    """Shares of the total variance: between scores, between parts inside a score, inside the parts."""
    H = H.astype(np.float64)
    mu = H.mean(0)
    total = ((H - mu) ** 2).sum()
    key = score * 16 + part
    between = lambda ids: sum(len(r) * ((H[r].mean(0) - mu) ** 2).sum()                 # noqa: E731
                              for r in (np.flatnonzero(ids == u) for u in np.unique(ids)))
    b_score, b_group = between(score), between(key)        # groups nest in scores
    return {"score": b_score / total, "part": (b_group - b_score) / total, "within": 1 - b_group / total}


def neighbour(H, score, part):
    """Rate at which the nearest other note of the same score is of the same part, and the rate
    expected if the neighbour were drawn at random from the other notes of the score."""
    hit = exp = n = 0.0
    for u in np.unique(score):
        r = np.flatnonzero(score == u)
        if len(r) < 3:
            continue
        h = H[r].astype(np.float64)
        h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
        sim = h @ h.T
        np.fill_diagonal(sim, -np.inf)
        p = part[r]
        hit += (p[sim.argmax(1)] == p).sum()
        exp += ((np.bincount(p, minlength=16)[p] - 1) / (len(r) - 1)).sum()
        n += len(r)
    return {"rate": hit / n, "chance": exp / n, "lift": hit / max(exp, 1e-12)}


def ridge_r2(Xtr, Ytr, Xva, Yva, Xte, Yte):
    """Per target: test R2 of a ridge regression whose strength is chosen on validation R2."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-8                       # constant columns (unused one-hot values) carry nothing
    z = lambda X: ((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float64)   # noqa: E731
    Xtr, Xva, Xte = z(Xtr), z(Xva), z(Xte)
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-12
    t = lambda Y: (Y - ym) / ys            # noqa: E731
    Ytr, Yva, Yte = t(Ytr), t(Yva), t(Yte)
    w, V = np.linalg.eigh(Xtr.T @ Xtr / len(Xtr))
    b = V.T @ (Xtr.T @ Ytr / len(Xtr))
    r2 = lambda P, Y: 1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)   # noqa: E731
    val, test = [], []
    for lam in LAMBDAS:
        W = V @ (b / (w[:, None] + lam))
        val.append(r2(Xva @ W, Yva))
        test.append(r2(Xte @ W, Yte))
    best = np.argmax(np.array(val), 0)
    return [float(test[k][j]) for j, k in enumerate(best)], [LAMBDAS[k] for k in best]


def measures(states, tgt):
    """All numbers of one encoder; `states` as collect_states gives them (or the one-hot fields)."""
    (Ytr, _, _, _), (Yva, _, _, _), (Yte, score, part, _) = tgt[0], tgt[1], tgt[2]
    layers = states[2]
    shares = [variance_shares(H, score, part) for H in layers]
    nn = [neighbour(H, score, part) for H in layers]
    r2, lam = ridge_r2(states[0][-1], Ytr, states[1][-1], Yva, layers[-1], Yte)
    ev = np.clip(np.linalg.eigvalsh(np.cov(layers[-1].astype(np.float64), rowvar=False)), 0, None)
    return {"layers": {"share_score": [s["score"] for s in shares], "share_part": [s["part"] for s in shares],
                       "share_within": [s["within"] for s in shares], "neighbour_rate": [v["rate"] for v in nn],
                       "neighbour_lift": [v["lift"] for v in nn]},
            "neighbour_chance": nn[-1]["chance"], "r2": dict(zip(TARGETS, r2)), "lambda": dict(zip(TARGETS, lam)),
            "m1": shares[-1]["part"], "m2": nn[-1]["lift"], "m3": float(np.mean(r2[0:2])), "m4": float(np.mean(r2[2:4])),
            "m5": float(np.mean(r2[4:8])), "m6": float(np.mean(r2[8:10])), "pr": float(ev.sum() ** 2 / (ev ** 2).sum()),
            "n_notes": {"train": len(Ytr), "validation": len(Yva), "test": len(Yte)}}


def dump(obj, path):
    """Written under another name first: several processes of one set may write the same file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def extract(a):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
    import train_neural as tn
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    os.makedirs(os.path.join(a.out, a.set), exist_ok=True)
    runs = [r.split("=", 1) for r in a.runs]
    todo = [(n, p) for n, p in runs if not os.path.exists(os.path.join(a.out, a.set, n + ".json"))]
    todo += [(f"random_s{s}", None) for s in a.random_seeds
             if not os.path.exists(os.path.join(a.out, a.set, f"random_s{s}.json"))]
    if not todo:
        print(f"{a.set}: nothing to do", flush=True)
        return
    first = next((torch.load(p, map_location="cpu", weights_only=True)["config"] for _, p in todo + runs if p), None)
    fold = a.fold if first is None else first.get("fold", -1)
    data = tn.Data(a.data, 1024)
    if fold >= 0:
        data.use_fold(fold)
    n_tags = {t: len(v) for t, v in data.tags.items()}
    smp = sample(tn, data)
    tgt = collect_targets(tn, data, smp, device)
    print(f"{a.set}: fold {fold}, notes " + ", ".join(f"{k} {len(tgt[k][0])}" for k in tgt), flush=True)
    fields = os.path.join(a.out, a.set, "input_fields.json")
    if not os.path.exists(fields):
        res = measures({k: [tgt[k][3]] for k in tgt}, tgt)
        dump({"set": a.set, "fold": fold, "name": "input_fields", **res}, fields)
    for name, path in todo:
        if path is None:
            cfg = dict(first or {}, model="b3")
            assert cfg.get("d"), "--random-seeds needs a checkpoint of the set for the model size"
            cfg = {k: cfg[k] for k in ("model", "d", "layers", "heads", "drop", "max_len", "no_globals")}
            torch.manual_seed(int(name.split("_s")[1]))
            model = tn.build_model(cfg, n_tags)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            cfg = ck["config"]
            assert cfg.get("fold", -1) == fold and cfg["max_len"] == 1024, (name, cfg.get("fold"))
            model = tn.build_model(cfg, n_tags)
            model.load_state_dict(ck["model"])
        assert model.tails is None
        model.to(device).eval()
        res = measures(collect_states(tn, data, smp, model, cfg, device), tgt)
        dump({"set": a.set, "fold": fold, "name": name, "path": path, "model": cfg["model"],
              "epoch": None if path is None else ck["epoch"], **res}, os.path.join(a.out, a.set, name + ".json"))
        print(f"{a.set}/{name}: " + " ".join(f"{k}={res[k]:.4f}" for k in MEASURES), flush=True)
    print(f"{a.set}: DONE", flush=True)


# ---------------------------------------------------------------------------------------------- report
ORDER = ["input_fields", "random", "b1_inst", "b1_genre", "b2", "b3_routeall", "b3_gs01", "b3_gs03", "b3", "b3_gs3",
         "b3_auxpart", "b3_auxscore", "b1_inst_auxpart", "b3_ctx", "b3_ctxshuf", "b1_inst_ctx"]
LABEL = {"input_fields": "The note's own input fields (no encoder)", "random": "Untrained encoder",
         "b1_inst": "Instrument-only B1", "b1_genre": "Genre-only B1", "b2": "B2", "b3": "B3",
         "b3_routeall": "B3, genre gradient x 0 on the encoder", "b3_gs01": "B3, genre gradient x 0.1",
         "b3_gs03": "B3, genre gradient x 0.3", "b3_gs3": "B3, genre gradient x 3",
         "b3_auxpart": "B3 + part statistics as auxiliary target", "b3_auxscore": "B3 + window statistics as auxiliary target",
         "b1_inst_auxpart": "Instrument-only B1 + part statistics as auxiliary target",
         "b3_ctx": "B3 + part context in the input", "b3_ctxshuf": "B3 + context from shuffled groups",
         "b1_inst_ctx": "Instrument-only B1 + part context in the input"}
DOSE = ["b3_routeall", "b3_gs01", "b3_gs03", "b3", "b3_gs3"]           # genre gradient x 0, 0.1, 0.3, 1, 3
SHAPE = ["m1", "m2", "m3", "m4"]                                       # the measures H1 speaks about


def report(a):
    from scipy import stats
    res = {}                                   # set -> model -> seed -> record
    for f in sorted(glob.glob(os.path.join(a.root, "*", "*.json"))):
        r = json.load(open(f))
        m = re.match(r"(.+)_s(\d+)$", r["name"])
        model, seed = (m.group(1), int(m.group(2))) if m else (r["name"], 0)
        res.setdefault(r["set"], {}).setdefault(model, {})[seed] = r
    keys = list(MEASURES)
    out = {"sets": {}, "shape": {}, "folds": {}}
    md = ["# Ninth round, 9a: what the note states keep\n",
          "Generated by `scripts/note_probe.py report`; do not edit by hand. No pretraining. Note states of the last "
          "layer after the final norm, first window, up to 96 notes of each of 1,000 test scores with two or more parts "
          "of 8 or more notes; evaluation mode. Ridge regressions are fitted on the notes of 1,000 train scores and "
          "their strength is chosen on 300 validation scores. Mean ± standard deviation over the seeds. The saved "
          "checkpoint of a joint model is its epoch with the best mean validation score of the two tasks.\n"]

    def table(name, title):
        models = [m for m in ORDER if m in res[name]]
        md.extend([f"## {title}\n", "| Encoder | Seeds | " + " | ".join(MEASURES[k] for k in keys) + " |",
                   "|---|---|" + "---|" * len(keys)])
        out["sets"][name] = {}
        for m in models:
            v = np.array([[r[k] for k in keys] for r in res[name][m].values()])
            out["sets"][name][m] = {"seeds": sorted(res[name][m]), "mean": dict(zip(keys, v.mean(0))),
                                    "sd": dict(zip(keys, v.std(0, ddof=1) if len(v) > 1 else np.zeros(len(keys))))}
            fmt = lambda j: (f"{v[:, j].mean():.2f}" if keys[j] in ("m2", "pr") else f"{v[:, j].mean():.4f}") + (   # noqa: E731
                (f" ± {v[:, j].std(ddof=1):.2f}" if keys[j] in ("m2", "pr") else f" ± {v[:, j].std(ddof=1):.4f}") if len(v) > 1 else "")
            md.append(f"| {LABEL.get(m, m)} | {len(v)} | " + " | ".join(fmt(j) for j in range(len(keys))) + " |")
        md.append("")

    if "stored" in res:
        table("stored", "Stored split")
        S = out["sets"]["stored"]
        if all(m in S for m in DOSE + ["b1_inst"]):
            md += ["### Shape criteria on the stored split\n",
                   "A measure has the shape H1 predicts if (a) the instrument-only encoder is above B3 by more than "
                   "twice the seed standard deviation (root mean square of the two), (b) B3 without the genre gradient "
                   "in the encoder recovers at least half of that difference, and (c) the mean falls from step to step "
                   "along the genre gradient x 0, 0.1, 0.3, 1, 3. For m5 and m6 the same numbers are listed without a "
                   "criterion.\n",
                   "| Measure | B1 (instruments) − B3 | 2 x seed sd | (a) | Recovered without the genre gradient | (b) | "
                   "Means along x 0, 0.1, 0.3, 1, 3 | (c) | Shape |", "|---|---|---|---|---|---|---|---|---|"]
            for k in ["m1", "m2", "m3", "m4", "m5", "m6"]:
                diff = S["b1_inst"]["mean"][k] - S["b3"]["mean"][k]
                two = 2 * np.sqrt((S["b1_inst"]["sd"][k] ** 2 + S["b3"]["sd"][k] ** 2) / 2)
                rec = S["b3_routeall"]["mean"][k] - S["b3"]["mean"][k]
                dose = [S[m]["mean"][k] for m in DOSE]
                ca, cb, cc = diff > two, diff > 0 and rec >= 0.5 * diff, all(x > y for x, y in zip(dose, dose[1:]))
                out["shape"][k] = {"diff": diff, "two_sd": two, "recovered": rec, "dose": dose,
                                   "a": bool(ca), "b": bool(cb), "c": bool(cc), "shape": bool(ca and cb and cc)}
                yn = lambda c: "yes" if c else "no"    # noqa: E731
                md.append(f"| {MEASURES[k]} | {diff:+.4f} | {two:.4f} | {yn(ca)} | {rec:+.4f} | {yn(cb)} | "
                          + ", ".join(f"{x:.4f}" for x in dose) + f" | {yn(cc)} | "
                          + (("**yes**" if ca and cb and cc else "no") if k in SHAPE else "–") + " |")
            md.append("")
    folds = sorted((s for s in res if re.fullmatch(r"f\d", s)), key=lambda s: int(s[1:]))
    if folds:
        md += ["## New folds\n", "Per fold the mean over the seeds of a model; the table gives the mean over the folds.\n"]
        models = [m for m in ORDER if all(m in res[f] for f in folds)]
        md += ["| Encoder | Seeds per fold | " + " | ".join(MEASURES[k] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
        per = {m: np.array([[np.mean([r[k] for r in res[f][m].values()]) for k in keys] for f in folds]) for m in models}
        for m in models:
            md.append(f"| {LABEL.get(m, m)} | {len(res[folds[0]][m])} | " + " | ".join(
                (f"{x:.2f}" if k in ("m2", "pr") else f"{x:.4f}") for k, x in zip(keys, per[m].mean(0))) + " |")
        md.append("")
        out["folds"]["per_fold"] = {m: per[m].tolist() for m in models}
        pairs = [(x, y) for x, y in (("b3", "b1_inst"), ("b3_routeall", "b3"), ("b3_auxpart", "b3"), ("b3_auxscore", "b3"),
                                      ("b3_auxpart", "b3_auxscore"), ("b1_inst_auxpart", "b1_inst"), ("b3_ctx", "b3"),
                                      ("b3_ctxshuf", "b3"), ("b1_inst_ctx", "b1_inst")) if x in per and y in per]
        if pairs and len(folds) > 2:
            tests = []
            for x, y in pairs:
                for j, k in enumerate(keys[:6]):
                    d = per[x][:, j] - per[y][:, j]
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    half = stats.t.ppf(0.975, len(d) - 1) * se
                    tests.append({"a": x, "b": y, "measure": k, "d": d.tolist(), "diff": float(d.mean()),
                                  "lo": float(d.mean() - half), "hi": float(d.mean() + half),
                                  "p": float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)), "positive": int((d > 0).sum())})
            # Holm over the measures that have the shape on the stored split, for B3 - B1 and for the blocked gradient - B3
            fam = [t for t in tests if (t["a"], t["b"]) in (("b3", "b1_inst"), ("b3_routeall", "b3"))
                   and out["shape"].get(t["measure"], {}).get("shape") and t["measure"] in SHAPE]
            running = 0.0
            for rank, i in enumerate(sorted(range(len(fam)), key=lambda i: fam[i]["p"])):
                running = max(running, min(1.0, (len(fam) - rank) * fam[i]["p"]))
                fam[i]["holm"] = running
            out["folds"]["tests"], out["folds"]["family_size"] = tests, len(fam)
            md += [f"### Paired tests over the {len(folds)} folds\n",
                   "Difference of the fold means, 95% interval and two-sided p of a paired t-test. Holm's correction "
                   f"over the {len(fam)} tests of the measures that have the shape on the stored split (B3 − B1 and "
                   "blocked gradient − B3); the other rows are descriptive.\n",
                   "| Comparison | Measure | Estimate | 95% interval | p | Holm | Folds above zero |", "|---|---|---|---|---|---|---|"]
            for t in tests:
                holm = f"{t['holm']:.4f}" if "holm" in t else "–"
                md.append(f"| {LABEL.get(t['a'], t['a'])} − {LABEL.get(t['b'], t['b'])} | {MEASURES[t['measure']]} | "
                          f"{t['diff']:+.4f} | [{t['lo']:+.4f}, {t['hi']:+.4f}] | {t['p']:.4f} | {holm} | "
                          f"{t['positive']} of {len(t['d'])} |")
            md.append("")
    for name in ["stored"] + folds[:1]:
        if name not in res:
            continue
        md += [f"## Detail, {'stored split' if name == 'stored' else 'fold ' + name[1:]}: R2 per target and the part share per layer\n",
               "| Encoder | " + " | ".join(TARGETS) + " |", "|---|" + "---|" * len(TARGETS)]
        for m in [m for m in ORDER if m in res[name]]:
            md.append(f"| {LABEL.get(m, m)} | " + " | ".join(
                f"{np.mean([r['r2'][t] for r in res[name][m].values()]):.3f}" for t in TARGETS) + " |")
        md += ["", "| Encoder | " + " | ".join(["Embeddings"] + [f"Layer {i}" for i in range(1, 6)] + ["Output"]) + " |",
               "|---|" + "---|" * 7]
        for m in [m for m in ORDER if m in res[name] and m != "input_fields"]:
            v = np.mean([r["layers"]["share_part"] for r in res[name][m].values()], 0)
            md.append(f"| {LABEL.get(m, m)} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
        md.append("")
    json.dump(out, open(a.out + ".json", "w"), indent=1, default=float)
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("data")
    e.add_argument("out")
    e.add_argument("--set", required=True)
    e.add_argument("--runs", nargs="*", default=[], help="<name>=<best.pt> ...")
    e.add_argument("--random-seeds", type=int, nargs="*", default=[])
    e.add_argument("--fold", type=int, default=-1, help="only when the set has no checkpoint")
    e.add_argument("--device", default="cpu")
    e.add_argument("--threads", type=int, default=4)
    r = sub.add_parser("report")
    r.add_argument("root")
    r.add_argument("out")
    a = p.parse_args()
    extract(a) if a.cmd == "extract" else report(a)


if __name__ == "__main__":
    main()
