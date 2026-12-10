"""Do the two task losses pull the shared encoder in different directions?

Usage (on the server, from the project root; numpy only):
    python -I code_v12/grad_report.py runs/diagnostics/mechanism/gradients \
        "B2, no pretraining=runs/v5_mech_nopre/grad_b2=runs/v2_sweep_main/b2" ... --seeds 0 1 2

Each argument is "<label>=<run-folder prefix>[=<prefix of the original runs>]"; the runs
are <prefix>_s<seed> and were trained with --grad-cos-every (train_neural.py), which stores
in grad_gram.npz, every N steps and per parameter group, the inner products of four
gradients: instrument loss and genre loss, each on the even and on the odd rows of the
batch. From them, for the shared encoder (embeddings, six layers, final norm) and per group:

  whole batch      cosine between the instrument and the genre gradient of the batch the
                   step is taken on (the quantity gradient-surgery methods act on;
                   negative = the two losses ask for opposite changes);
  across halves    cosine between the instrument gradient of one half of the batch and the
                   genre gradient of the other half (no score in common);
  two halves       the same for one task: how much of a half-batch gradient is signal;
  expected         estimate of the cosine between the EXPECTED gradients of the two tasks:
                   mean inner product across tasks and halves, divided by the geometric
                   mean of the mean same-task inner products across halves (noise that is
                   independent between the halves cancels in all three means).
If the original runs are given, the test macro-AP of the two sets of runs is compared
(same arguments and seeds; recording the gradients must not change training).
Writes <out>.md and <out>.json.
"""
import argparse
import json
import os

import numpy as np

IDX = [(i, j) for i in range(4) for j in range(i, 4)]      # order of the stored inner products
PHASES = [("1", 1, 1), ("2–5", 2, 5), ("6–10", 6, 10), ("11–20", 11, 20), ("all", 1, 10 ** 6)]
COLS = [("same", "Whole batch"), ("negative", "Steps with negative cosine"), ("apart", "Across halves"),
        ("expected", "Expected gradients"), ("inst", "Instrument, two halves"), ("genre", "Genre, two halves"),
        ("ratio", "Norm genre / instrument")]


def load(path):
    z = np.load(path)
    g = z["gram"].astype(np.float64)
    ok = np.isfinite(g).all((1, 2))
    K = np.zeros(g.shape[:2] + (4, 4))
    for k, (i, j) in enumerate(IDX):
        K[..., i, j] = K[..., j, i] = g[..., k]
    return {"groups": [str(x) for x in z["groups"]], "K": K[ok], "epoch": z["epoch"][ok],
            "share": z["share"][ok].astype(np.float64), "dropped": int((~ok).sum()), "steps": int(ok.sum())}


def measures(K, share):
    """Per-step quantities from the inner products K [steps, 4, 4] of (inst even, inst odd,
    genre even, genre odd); share [steps, 2] = weight of the even rows in the loss of each task."""
    zero = np.zeros(len(K))
    a = np.stack([share[:, 0], 1 - share[:, 0], zero, zero], 1)      # whole-batch gradient = weighted halves
    b = np.stack([zero, zero, share[:, 1], 1 - share[:, 1]], 1)

    def quad(u, v):
        return np.einsum("si,sij,sj->s", u, K, v)

    def cos(i, j):
        return K[:, i, j] / np.sqrt(K[:, i, i] * K[:, j, j])

    ii, gg, ig = quad(a, a), quad(b, b), quad(a, b)
    return {"same": ig / np.sqrt(ii * gg), "apart": (cos(0, 3) + cos(1, 2)) / 2, "inst": cos(0, 1), "genre": cos(2, 3),
            "ratio": np.sqrt(gg / ii), "cross_dot": (K[:, 0, 3] + K[:, 1, 2]) / 2, "inst_dot": K[:, 0, 1],
            "genre_dot": K[:, 2, 3]}


def summarise(m, sel):
    out = {k: float(np.nanmean(m[k][sel])) for k in ("same", "apart", "inst", "genre")}
    out["negative"] = float(np.mean(m["same"][sel] < 0))
    out["ratio"] = float(np.exp(np.nanmean(np.log(m["ratio"][sel]))))
    di, dg = np.nanmean(m["inst_dot"][sel]), np.nanmean(m["genre_dot"][sel])
    out["expected"] = float(np.nanmean(m["cross_dot"][sel]) / np.sqrt(di * dg)) if di > 0 and dg > 0 else float("nan")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("runs", nargs="+", help='"<label>=<run-folder prefix>[=<prefix of the original runs>]"')
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    np.seterr(divide="ignore", invalid="ignore")

    def pm(v, signed=True):
        if np.isnan(v).any():   # only "expected": a same-task inner product across halves is not positive
            return f"not defined ({int(np.isnan(v).sum())} of {len(v)} seeds)"
        f = "{:+.3f}" if signed else "{:.3f}"
        return (f.format(np.mean(v)) + " ± " + "{:.3f}".format(np.std(v, ddof=1))).replace("-", "−")

    def no_nan(x):   # NaN is not JSON
        if isinstance(x, dict):
            return {k: no_nan(v) for k, v in x.items()}
        if isinstance(x, list):
            return [no_nan(v) for v in x]
        return None if isinstance(x, float) and x != x else x

    res, body, top, rep = {}, [], [], []
    for spec in a.runs:
        label, prefix, *orig = spec.split("=")
        phase = {name: [] for name, _, _ in PHASES}
        group, series, info = {}, [], {"steps": [], "dropped": []}
        for s in a.seeds:
            r = load(f"{prefix}_s{s}/grad_gram.npz")
            info["steps"].append(r["steps"])
            info["dropped"].append(r["dropped"])
            enc = [i for i, n in enumerate(r["groups"]) if n != "shared pooling"]
            m = measures(r["K"][:, enc].sum(1), r["share"])
            for name, lo, hi in PHASES:
                phase[name].append(summarise(m, (r["epoch"] >= lo) & (r["epoch"] <= hi)))
            series.append([summarise(m, r["epoch"] == e) for e in range(1, int(r["epoch"].max()) + 1)])
            everything = np.ones(len(r["epoch"]), bool)
            for i, n in enumerate(r["groups"]):
                group.setdefault(n, []).append(summarise(measures(r["K"][:, i], r["share"]), everything))
        res[label] = {"prefix": prefix, "seeds": a.seeds, **info,
                      "phases": {n: {k: [x[k] for x in v] for k, _ in COLS} for n, v in phase.items()},
                      "groups": {n: {k: [x[k] for x in v] for k, _ in COLS} for n, v in group.items()},
                      "per_epoch": {k: np.mean([[e[k] for e in run[:min(map(len, series))]] for run in series], 0).tolist()
                                    for k, _ in COLS}}

        def row(first, v):
            return (f"| {first} | " + " | ".join(
                f"{100 * np.mean([x[k] for x in v]):.0f}%" if k == "negative" else pm([x[k] for x in v], k != "ratio")
                for k, _ in COLS) + " |")

        top.append(row(label, phase["all"]))
        body += [f"\n## {label}\n", f"`{prefix}_s*`, {' / '.join(map(str, info['steps']))} recorded steps per seed"
                 + (f" ({sum(info['dropped'])} dropped: not finite)" if sum(info["dropped"]) else "") + ".\n",
                 "Shared encoder, by training phase:\n",
                 "| Epochs | " + " | ".join(c for _, c in COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
        body += [row(name, phase[name]) for name, _, _ in PHASES]
        body += ["\nBy parameter group, all epochs:\n", "| Group | " + " | ".join(c for _, c in COLS) + " |",
                 "|" + "---|" * (len(COLS) + 1)]
        body += [row(n[0].upper() + n[1:], v) for n, v in group.items()]

        if orig:
            diffs = []
            for s in a.seeds:
                new, old = (json.load(open(f"{q}_s{s}/metrics.json", encoding="utf-8"))["best"] for q in (prefix, orig[0]))
                diffs.append([new["inst"]["test"]["macro_ap"] - old["inst"]["test"]["macro_ap"],
                              new["genre"]["test"]["macro_ap_top5"] - old["genre"]["test"]["macro_ap_top5"]])
            res[label]["replication"] = {"original": orig[0], "diff_inst": [d[0] for d in diffs],
                                         "diff_genre_top5": [d[1] for d in diffs]}
            rep.append(f"| {label} | `{orig[0]}_s*` | " + " | ".join(
                ", ".join(f"{d[k]:+.3f}".replace("-", "−") for d in diffs) for k in (0, 1)) + " |")

    md = ["# Gradients of the two tasks on the shared encoder\n", "Generated by `scripts/grad_report.py`; do not edit by hand.\n",
          f"Runs trained with `--grad-cos-every`, seeds {', '.join(map(str, a.seeds))}; mean ± std over seeds. "
          "Cosines are between gradients with respect to the shared encoder (embeddings, six layers, final norm): "
          "−1 opposite, 0 orthogonal, +1 the same direction. *Whole batch*: instrument against genre gradient of "
          "the batch the step is taken on. *Across halves*: instrument gradient of one half of the batch against "
          "the genre gradient of the other half. *Two halves*: the same task on the two halves. *Expected "
          "gradients*: mean inner product across tasks and halves over the geometric mean of the same-task "
          "inner products across halves, an estimate of the cosine without the sampling noise; it is not "
          "defined where one of the two same-task means is not positive, which happens late in training, "
          "when a half-batch gradient is almost all sampling noise (see the *two halves* columns). *Norm*: "
          "geometric mean over steps of the ratio of the two whole-batch gradient norms. "
          "No test is attached to these numbers.\n",
          "## All epochs\n", "| Model | " + " | ".join(c for _, c in COLS) + " |", "|" + "---|" * (len(COLS) + 1)] + top
    if rep:
        md += ["\n## Did recording change the runs?\n",
               "Test macro-AP of the recorded run minus the original run with the same arguments and seed "
               "(per seed; the recording does not enter the update, differences come from the GPU arithmetic "
               "not being bit-reproducible over 12,460 steps).\n",
               "| Model | Original runs | Instruments | Genre (top 5) |", "|---|---|---|---|"] + rep
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(no_nan(res), open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    open(a.out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md + body) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
