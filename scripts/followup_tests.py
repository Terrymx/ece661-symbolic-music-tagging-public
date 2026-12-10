"""Interaction tests and the instrument-label mirror experiment.

Usage (on the server, from the project root; CPU only):
    python -I code_v5/followup_tests.py data/processed runs/diagnostics/followup_tests

Same paired bootstrap as paired_tests.py (test work groups resampled, every run scored on
the same resample; the "test + seed" interval also redraws the training seeds of every
model independently). Three families, each Holm-corrected on its own:

A. Does pretraining change what sharing gives?   (X - B1 without pretraining) - (X - B1 with)
   for instrument macro-AP (all labels) and genre top-5 macro-AP at every genre-label
   fraction. Positive = sharing is worth more without pretraining.
B. Does sharing give more when genre labels are scarce?   (X - B1 at 1% / 3%) - (X - B1 at 100%)
   on genre top-5 macro-AP, without and with pretraining. This is the label-efficiency
   hypothesis of the proposal. Positive = larger gain with fewer labels.
C. Mirror experiment (instrument labels kept for 3% / 10% of the train scores, genre
   labels complete; --ie-seeds, default 0 1 2): sharing and pretraining effects on
   instrument macro-AP, and the interaction of A. Skipped while runs are missing.
D. Is the pretraining gain larger when labels are scarce?
   (pretrained - not at the given fraction) - (pretrained - not with all labels), for genre
   top-5 macro-AP at every genre-label fraction and for instrument macro-AP in the mirror
   experiment (--ie-seeds for all four terms). Positive = larger gain with fewer labels.

Writes <out>.md and <out>.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_tests import holm, two_sided_p, weighted_ap  # noqa: E402

GENRE_FRACS = [("0.01", "1%"), ("0.03", "3%"), ("0.1", "10%"), ("0.3", "30%")]
INST_FRACS = [("0.03", "3%"), ("0.1", "10%")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--runs", default="runs")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ie-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    R = {(v, k): os.path.join(a.runs, f"{v}_sweep_{k}") for v in ("v2", "v3") for k in ("main", "labeleff", "insteff")}

    d = np.load(os.path.join(a.data, "b0_dataset.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(a.data, "b0_meta.json"), encoding="utf-8"))
    te = np.flatnonzero(d["split"] == 2)
    Y = {"inst": d["Y_inst"][te], "genre": d["Y_genre"][te]}
    M = {"inst": np.ones(Y["inst"].shape, bool), "genre": np.repeat(d["genre_mask"][te][:, None], Y["genre"].shape[1], 1)}
    if "piano" in meta["instruments"]:   # as in train_neural.Data
        M["inst"][d["piano_status"][te] == "contradicted", meta["instruments"].index("piano")] = False
    rng = np.random.default_rng(a.seed)
    uniq, inv = np.unique(d["group"][te], return_inverse=True)
    Wg = np.ones((a.boot + 1, len(uniq)), np.int16)       # row 0 = the real test set
    for b in range(a.boot):
        Wg[b + 1] = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
    W = Wg[:, inv]
    idx = np.arange(a.boot)
    cache = {}

    def metric(folder, task, tags):
        key = (folder, task, tags)
        if key not in cache:
            s = np.load(os.path.join(folder, f"test_scores_{task}.npy"))
            ap = [weighted_ap(Y[task][M[task][:, j], j], s[M[task][:, j], j], W[:, M[task][:, j]]) for j in range(tags)]
            cache[key] = np.nanmean(np.stack(ap, 1), 1)
        return cache[key]

    def done(folder):
        f = os.path.join(folder, "train.log")
        return os.path.exists(f) and "DONE" in open(f, encoding="utf-8", errors="replace").read()[-200:]

    def contrast(terms, task, tags, seeds):
        """terms: [(sign, root, name)]. Returns None if a run is missing."""
        folders = [[os.path.join(root, f"{name}_s{s}") for s in seeds] for _, root, name in terms]
        if not all(done(f) for fs in folders for f in fs):
            return None
        point, dt, ds = 0.0, 0.0, 0.0
        for (sign, _, _), fs in zip(terms, folders):
            A = np.stack([metric(f, task, tags) for f in fs])            # n_seeds x (boot + 1)
            draw = rng.integers(0, len(seeds), (a.boot, len(seeds)))
            point += sign * A[:, 0].mean()
            dt = dt + sign * A[:, 1:].mean(0)
            ds = ds + sign * np.stack([A[draw[:, k], idx + 1] for k in range(len(seeds))]).mean(0)
        row = {"diff": float(point)}
        for tag, dd in (("test", dt), ("test_seed", ds)):
            lo, hi = np.percentile(dd, [2.5, 97.5])
            row[tag] = {"lo": float(lo), "hi": float(hi), "p": two_sided_p(dd)}
        return row

    INST, G5 = ("inst", 12), ("genre", 5)
    b1 = {"inst": "b1_inst", "genre": "b1_genre"}
    families = {"A": [], "B": [], "C": [], "D": []}

    def add(fam, section, label, terms, tt, seeds):
        r = contrast(terms, *tt, seeds)
        if r is None:
            print("skipped (runs missing):", section, label, flush=True)
            return
        families[fam].append(dict(r, section=section, label=label, n_seeds=len(seeds)))
        print("done:", section, label, flush=True)

    def gain(sign, v, kind, x, task, suffix=""):   # sign * (X - B1)
        return [(sign, R[(v, kind)], x + suffix), (-sign, R[(v, kind)], b1[task] + suffix)]

    # A: sharing gain without pretraining minus with pretraining
    for x in ("b2", "b3"):
        add("A", "Instrument macro-AP, all labels", f"{x.upper()} − B1",
            gain(1, "v2", "main", x, "inst") + gain(-1, "v3", "main", x, "inst"), INST, a.seeds)
        for f, name in GENRE_FRACS:
            add("A", f"Genre top-5 macro-AP, {name} of genre labels", f"{x.upper()} − B1",
                gain(1, "v2", "labeleff", x, "genre", f"_g{f}") + gain(-1, "v3", "labeleff", x, "genre", f"_g{f}"), G5, a.seeds)
        add("A", "Genre top-5 macro-AP, all labels", f"{x.upper()} − B1",
            gain(1, "v2", "main", x, "genre") + gain(-1, "v3", "main", x, "genre"), G5, a.seeds)
    # B: sharing gain at few labels minus at all labels
    for v, vname in (("v2", "no pretraining"), ("v3", "pretrained")):
        for f, name in GENRE_FRACS[:2]:
            for x in ("b2", "b3"):
                add("B", f"{name} minus 100% of genre labels, {vname}", f"{x.upper()} − B1",
                    gain(1, v, "labeleff", x, "genre", f"_g{f}") + gain(-1, v, "main", x, "genre"), G5, a.seeds)
    # C: mirror experiment
    for f, name in INST_FRACS:
        for v, vname in (("v2", "no pretraining"), ("v3", "pretrained")):
            for x in ("b2", "b3"):
                add("C", f"Sharing, {name} of instrument labels, {vname}", f"{x.upper()} − B1",
                    gain(1, v, "insteff", x, "inst", f"_i{f}"), INST, a.ie_seeds)
        for x, xn in (("b1_inst", "B1"), ("b2", "B2"), ("b3", "B3")):
            add("C", f"Pretraining, {name} of instrument labels", f"pretrained − not, {xn}",
                [(1, R[("v3", "insteff")], f"{x}_i{f}"), (-1, R[("v2", "insteff")], f"{x}_i{f}")], INST, a.ie_seeds)
        for x in ("b2", "b3"):
            add("C", f"Interaction (as A), {name} of instrument labels", f"{x.upper()} − B1",
                gain(1, "v2", "insteff", x, "inst", f"_i{f}") + gain(-1, "v3", "insteff", x, "inst", f"_i{f}"), INST, a.ie_seeds)
    # D: pretraining gain at few labels minus at all labels (computed last: A-C draw the same random numbers as before)
    for x, xn, xg in (("b1", "B1", "b1_genre"), ("b2", "B2", "b2"), ("b3", "B3", "b3")):
        for f, name in GENRE_FRACS:
            add("D", f"Genre top-5 macro-AP, {name} minus 100% of genre labels", f"pretrained − not, {xn}",
                [(1, R[("v3", "labeleff")], f"{xg}_g{f}"), (-1, R[("v2", "labeleff")], f"{xg}_g{f}"),
                 (-1, R[("v3", "main")], xg), (1, R[("v2", "main")], xg)], G5, a.seeds)
    for x, xn in (("b1_inst", "B1"), ("b2", "B2"), ("b3", "B3")):
        for f, name in INST_FRACS:
            add("D", f"Instrument macro-AP, {name} minus 100% of instrument labels", f"pretrained − not, {xn}",
                [(1, R[("v3", "insteff")], f"{x}_i{f}"), (-1, R[("v2", "insteff")], f"{x}_i{f}"),
                 (-1, R[("v3", "main")], x), (1, R[("v2", "main")], x)], INST, a.ie_seeds)

    for rows in families.values():
        for r, q in zip(rows, holm([r["test_seed"]["p"] for r in rows]) if rows else []):
            r["test_seed"]["p_holm"] = float(q)
    json.dump({"n_boot": a.boot, "seeds": a.seeds, "ie_seeds": a.ie_seeds, "families": families},
              open(a.out + ".json", "w"), indent=1)

    def cell(c):
        bold = "" if c["lo"] <= 0 <= c["hi"] else "**"
        return f"{bold}[{c['lo']:+.3f}, {c['hi']:+.3f}]{bold}, p={c['p']:.4f}".replace("-", "−")

    titles = {"A": "A. Does pretraining change what sharing gives?",
              "B": "B. Does sharing give more when genre labels are scarce?",
              "C": "C. Mirror experiment: instrument labels scarce, genre labels complete",
              "D": "D. Is the pretraining gain larger when labels are scarce?"}
    notes = {"A": "(X − B1 without pretraining) − (X − B1 with pretraining). Positive = sharing is worth more without pretraining.",
             "B": "(X − B1 at the given fraction) − (X − B1 with all genre labels), genre top-5 macro-AP. Positive = larger gain with fewer labels.",
             "C": "Instrument macro-AP. Instrument labels are kept for a fraction of the train scores; the number of "
                  "instrument-supervised examples per epoch is held constant; genre labels stay complete.",
             "D": "(pretrained − not at the given fraction) − (pretrained − not with all labels). Positive = larger "
                  "pretraining gain with fewer labels. The instrument rows use the mirror-experiment seeds for all four terms."}
    md = ["# Interaction tests and mirror experiment\n", "Generated by `scripts/followup_tests.py`; do not edit by hand.\n",
          f"{a.boot:,} paired resamples of the {len(uniq):,} test work groups. *Test + seed* also redraws the training "
          f"seeds of every model (seeds {', '.join(map(str, a.seeds))}; mirror experiment: {', '.join(map(str, a.ie_seeds))}). "
          "95% intervals, bold = excludes zero; p two-sided. Holm p corrects the test + seed p-values within each "
          "of the families separately; bold = below 0.05.\n"]
    for fam, rows in families.items():
        md.append(f"## {titles[fam]}\n\n{notes[fam]}\n")
        if not rows:
            md.append("Runs not finished yet.\n")
            continue
        md += ["| Setting | Contrast | Value | Test | Test + seed | Holm p |", "|---|---|---|---|---|---|"]
        for r in rows:
            q = r["test_seed"]["p_holm"]
            md.append(f"| {r['section']} | {r['label']} | {r['diff']:+.3f} | {cell(r['test'])} | {cell(r['test_seed'])} | "
                      f"{'**%.3f**' % q if q < 0.05 else '%.3f' % q} |".replace("| -", "| −"))
        md.append("")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", a.out + ".md", flush=True)


if __name__ == "__main__":
    main()
