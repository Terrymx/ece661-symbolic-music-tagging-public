"""Ninth round, 9d-9g: one report, with the rules that were written down beforehand applied.

Usage (from the project root; needs numpy and scipy only):
    python scripts/find_report.py results/diagnostics/attr9/find results/diagnostics/attr9/find/find

Reads 9d.json (find_curves.py), 9e.json and 9g.json (find_probe.py collect) and 9f.json
(find_predictions.py) from the folder; a part whose file is missing is left out. Writes <out>.md
and <out>.json.

Rules (PROJECT_LOG.md, entry of 12-09 17:42). A quantity is a candidate if, on the stored split
(5 seeds per model), (a) the instrument-only B1 and B3 differ by more than twice the seed standard
deviation (root mean square of the two), (b) B3 without the genre gradient in the encoder is at
least half of the way back from B3 to B1, and (c) the mean moves in one direction from step to step
along the genre gradient x 0, 0.1, 0.3, 1, 3. Candidates are tested on the six new folds: B3 - B1
and blocked gradient - B3, paired t-tests over the folds, Holm's correction over all candidate tests
of 9d-9g together. A change counts as found if both tests have a Holm p below 0.05 and the signs of
the stored split. Fold tests of the other quantities are listed without a correction.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

DOSE = ["b3_routeall", "b3_gs01", "b3_gs03", "b3", "b3_gs3"]
COLS = ["b1_inst"] + DOSE
NAMES = {"input_fields": "Input fields, no encoder", "random": "Untrained encoder", "b1_genre": "Genre-only B1",
         "b1_inst": "Instrument-only B1", "b3_routeall": "B3, genre gradient × 0", "b3_gs01": "B3, × 0.1",
         "b3_gs03": "B3, × 0.3", "b3": "B3", "b3_gs3": "B3, × 3"}
PAIRS = [("b3", "b1_inst"), ("b3_routeall", "b3")]


def ms(d):
    v = [x for x in d.values() if x is not None]
    return (float(np.mean(v)) if v else float("nan"), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v), len(d))


def shape(q):
    S = q["stored"]
    if any(m not in S or ms(S[m])[2] < 3 for m in COLS):
        return None
    b1, b3, blk = ms(S["b1_inst"]), ms(S["b3"]), ms(S["b3_routeall"])
    diff = b3[0] - b1[0]
    two = 2 * np.sqrt((b1[1] ** 2 + b3[1] ** 2) / 2)
    rec = (blk[0] - b3[0]) / (b1[0] - b3[0]) if diff != 0 else float("nan")
    dose = [ms(S[m])[0] for m in DOSE]
    a, b, c = abs(diff) > two, rec >= 0.5, bool((np.diff(dose) * np.sign(diff) > 0).all())
    return {"diff": diff, "two_sd": float(two), "recovered": float(rec), "dose": dose, "a": bool(a), "b": bool(b), "c": c,
            "candidate": bool(a and b and c), "defined": {m: ms(S[m])[2] for m in COLS}}


def fold_tests(q):
    F = q.get("folds") or {}
    folds = sorted(F, key=int)
    out = []
    for x, y in PAIRS:
        if len(folds) < 3 or any(m not in F[f] or ms(F[f][m])[2] == 0 for f in folds for m in (x, y)):
            continue
        d = np.array([ms(F[f][x])[0] - ms(F[f][y])[0] for f in folds])
        se = d.std(ddof=1) / np.sqrt(len(d))
        half = stats.t.ppf(0.975, len(d) - 1) * se
        out.append({"a": x, "b": y, "d": d.tolist(), "diff": float(d.mean()), "lo": float(d.mean() - half),
                    "hi": float(d.mean() + half), "p": float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)),
                    "positive": int((d > 0).sum())})
    return out


def f(x, nd=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}".replace("-", "−")


def u(x, nd=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace("-", "−")


def main():
    folder, out = sys.argv[1], sys.argv[2]
    parts = {}
    for p in ("9d", "9e", "9f", "9g", "9f2"):
        path = os.path.join(folder, p + ".json")
        if os.path.exists(path):
            parts[p] = json.load(open(path))
    rows = []
    for p, d in parts.items():
        for key, q in d["quantities"].items():
            rows.append({"part": p, "key": key, "label": q["label"], "in_rules": q.get("in_rules", True), "family": d.get("family", "main"),
                         "stored": {m: ms(v) for m, v in q["stored"].items()}, "shape": shape(q), "tests": fold_tests(q)})
    cand = [r for r in rows if r["in_rules"] and r["shape"] and r["shape"]["candidate"]]
    sizes = {}
    for name in sorted({r["family"] for r in rows}):          # Holm inside the planned parts, and inside the post hoc part
        fam = [t for r in cand if r["family"] == name for t in r["tests"]]
        sizes[name], running = len(fam), 0.0
        for rank, i in enumerate(sorted(range(len(fam)), key=lambda i: fam[i]["p"])):
            running = max(running, min(1.0, (len(fam) - rank) * fam[i]["p"]))
            fam[i]["holm"] = running
    for r in cand:
        t = {(x["a"], x["b"]): x for x in r["tests"]}
        s = np.sign(r["shape"]["diff"])
        r["found"] = bool(len(t) == 2 and all("holm" in x and x["holm"] < 0.05 for x in t.values())
                          and np.sign(t[("b3", "b1_inst")]["diff"]) == s and np.sign(t[("b3_routeall", "b3")]["diff"]) == -s)

    md = ["# Ninth round, 9d–9g: looking for what the genre loss changes in the encoder\n",
          "Generated by `scripts/find_report.py`; do not edit by hand. No pretraining; existing runs only, nothing "
          "trained. Stored split: mean ± standard deviation over 5 seeds. A quantity is a **candidate** if (a) the "
          "instrument-only B1 and B3 differ by more than twice the seed standard deviation (root mean square of the "
          "two), (b) B3 without the genre gradient in the encoder is at least half of the way back to B1, and (c) the "
          "mean moves in one direction from step to step along the genre gradient × 0, 0.1, 0.3, 1, 3. Candidates are "
          f"tested on the six new folds; Holm's correction over the {sizes.get('main', 0)} candidate tests of 9d–9g together"
          + (f", and separately over the {sizes['post hoc']} of the part added afterwards (9f2)" if "post hoc" in sizes else "")
          + ". Exploratory; the rules and our predictions were written down before the scripts existed (9f2: before it was run, "
          "after 9f had been seen).\n",
          "## Quantities on the stored split\n",
          "| Part | Quantity | " + " | ".join(NAMES[m] for m in COLS) + " | B3 − B1 | 2 × seed sd | (a) | Recovered when blocked | (b) | (c) | Candidate |",
          "|---|---|" + "---|" * (len(COLS) + 7)]
    yn = lambda c: "yes" if c else "no"        # noqa: E731
    for r in rows:
        cells = " | ".join((f"{u(r['stored'][m][0])} ± {u(r['stored'][m][1])}" + (f" ({r['stored'][m][2]} of {r['stored'][m][3]})"
                            if r["stored"][m][2] < r["stored"][m][3] else "")) if m in r["stored"] else "–" for m in COLS)
        s = r["shape"]
        tail = "– | – | – | – | – | – | not evaluable" if s is None else (
            f"{f(s['diff'])} | {u(s['two_sd'])} | {yn(s['a'])} | {u(100 * s['recovered'], 0)}% | {yn(s['b'])} | {yn(s['c'])} | "
            + (("**yes**" if s["candidate"] else "no") if r["in_rules"] else ("(yes)" if s["candidate"] else "(no)")))
        md.append(f"| {r['part']} | {r['key']}: {r['label']}{'' if r['in_rules'] else ' *'} | {cells} | {tail} |")
    md += ["", "\\* not part of the rules; listed for reference.\n", "## Tests on the six new folds\n",
           "Per fold the mean over the seeds of a model (B1 and B3: 2 seeds, blocked gradient: 1). Paired two-sided "
           "t-test over the folds. Holm only for the candidates; the other rows are descriptive and uncorrected.\n",
           "| Part | Quantity | Comparison | Estimate | 95% interval | p | Holm | Folds above zero | Found |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for t in r["tests"]:
            md.append(f"| {r['part']} | {r['key']} | {NAMES[t['a']]} − {NAMES[t['b']]} | {f(t['diff'])} | [{f(t['lo'])}, {f(t['hi'])}] | "
                      f"{t['p']:.4f} | {u(t.get('holm'))} | {t['positive']} of {len(t['d'])} | "
                      f"{('**yes**' if r.get('found') else 'no') if 'holm' in t else ''} |")
    md.append("")
    extra = {}
    if "9g" in parts:
        P = parts["9g"]["extra_per_seed"]
        g3, g1b = ms(P["g1"]["b3"]), ms(P["g1"]["b1_inst"])
        e3, e1b = ms(P["e1_standardised"]["b3"]), ms(P["e1_standardised"]["b1_inst"])
        gap = e1b[0] - e3[0]
        covered = bool(g3[0] > 2 * g3[1] and g3[0] >= 0.5 * gap)
        tied = bool(g1b[0] - g3[0] > 2 * np.sqrt((g1b[1] ** 2 + g3[1] ** 2) / 2))
        extra["9g"] = {"g1_b3": g3[:2], "g1_b1": g1b[:2], "gap_before": gap, "covered": covered, "tied": tied}
        X = parts["9g"]["extra"]
        md += ["## 9g: the genre directions taken out\n",
               f"g1 of B3 {f(g3[0])} ± {u(g3[1])}, of the instrument-only B1 {f(g1b[0])} ± {u(g1b[1])}; the window-level gap "
               f"between the two before the removal is {u(gap)}. By the rule: covered by the genre directions: "
               f"**{yn(covered)}**; tied to the genre directions: **{yn(tied)}**.\n",
               "| Encoder | Window-level instrument probe | After removing the genre directions (g1) | After removing random directions | "
               "Genre probe (top 5) | Genre probe after the removal | Directions removed |", "|---|---|---|---|---|---|---|"]
        for m in [m for m in ["input_fields", "random", "b1_genre"] + COLS if m in X["g1_random"]]:
            g = ms(P["g1"][m])
            md.append(f"| {NAMES[m]} | {u(X['e1_standardised'][m])} | {f(g[0])} ± {u(g[1])} | {f(X['g1_random'][m])} | "
                      f"{u(X['genre_ap_top5'][m])} | {u(X['genre_ap_top5_removed'][m])} | {u(X['genre_rank'][m], 1)} |")
        md.append("")
    if "9e" in parts:
        E = parts["9e"]
        models = [m for m in ["input_fields", "random", "b1_genre"] + COLS if m in E["layers"]]
        md += ["## 9e, descriptive: other encoders, layers, families\n",
               "| Encoder | " + " | ".join(k for k in ("e1", "e2", "e3", "e4", "e5")) + " |", "|---|---|---|---|---|---|"]
        for m in models:
            md.append(f"| {NAMES[m]} | " + " | ".join(u(ms(E["quantities"][k]["stored"][m])[0]) for k in ("e1", "e2", "e3", "e4", "e5")) + " |")
        for k, title in (("e1", "Window level (e1) per layer"), ("e2", "Part level (e2) per layer")):
            md += ["", f"**{title}**\n", "| Encoder | Embeddings | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 | Output |", "|---|" + "---|" * 7]
            for m in models:
                v = E["layers"][m][k]
                md.append(f"| {NAMES[m]} | " + (" | ".join(u(x) for x in v) if len(v) == 7 else " | ".join(["–"] * 6 + [u(v[-1])])) + " |")
        show = [m for m in ("b1_inst", "b3_routeall", "b3", "b3_gs3") if m in E["layers"]]
        for k, title, src in (("e1", "Window level (e1) per instrument label", E["per_tag_e1"]),
                              ("e2", "Part level (e2) per family", E["per_family"]["e2"]),
                              ("e3", "Parts other than the largest (e3) per family", E["per_family"]["e3"]),
                              ("e4", "The largest part (e4) per family", E["per_family"]["e4"]),
                              ("e5", "Note level (e5) per family", E["per_family"]["e5"])):
            tags = list(src[show[0]])
            md += ["", f"**{title}**\n", "| Encoder | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
            md += [f"| {NAMES[m]} | " + " | ".join(u(src[m][t], 3) for t in tags) + " |" for m in show]
            md.append("| B3 − B1 | " + " | ".join(f(src["b3"][t] - src["b1_inst"][t], 3) for t in tags) + " |")
        if "cka_with_b1_inst" in E:
            md += ["", "**Linear CKA with the instrument-only B1 (test part states, mean over the seed pairs)**\n",
                   "| Encoders | Embeddings | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 | Output |", "|---|" + "---|" * 7]
            md += [f"| {NAMES.get(k, 'Instrument-only B1, another seed')} | " + " | ".join(u(x, 3) for x in v) + " |"
                   for k, v in E["cka_with_b1_inst"].items()]
        n = E["n"]
        md += ["", f"Sample: window level {n['scores']}; parts with a known family {n['parts']} (test: {n['test_parts_largest']} largest, "
               f"{n['test_parts_not_largest']} others); notes {n['notes']}; families scored: {', '.join(n['families'])}.\n"]
    if "9d" in parts:
        C = parts["9d"]["curves"]
        ep = [1, 2, 3, 5, 8, 10, 15, 20]
        md += ["## 9d, descriptive: mean curves on the stored split\n",
               "Instrument training loss / instrument validation macro-AP after the epoch.\n",
               "| Model | " + " | ".join(f"Epoch {e}" for e in ep) + " |", "|---|" + "---|" * len(ep)]
        md += [f"| {NAMES[m]} | " + " | ".join(f"{C[m]['loss'][e - 1]:.4f} / {C[m]['val'][e - 1]:.4f}" for e in ep) + " |" for m in COLS if m in C]
        md.append("")
    if "9f" in parts:
        md += ["## 9f: number of labels behind each quantity\n", "| Split | " + " | ".join(
            ["Positive, under 20% of the notes", "Positive, 50% or more", "Negative", "With a genre label"]) + " |", "|---|---|---|---|---|"]
        md += [f"| {k} | " + " | ".join(str(v[c]) for c in ("pos_small", "pos_large", "neg", "with_genre")) + " |"
               for k, v in parts["9f"]["counts"].items()]
        md.append("")
    if "9f2" in parts:
        K = parts["9f2"]["k1_reading"]
        extra["9f2"] = K
        md += ["## 9f2: the excess pull removed from the logits\n",
               f"Stored split: k1 of B3 {f(K['stored']['k1_b3'])} ± {u(K['stored']['k1_b3_sd'])} (instrument-only B1 {f(K['stored']['k1_b1'])}, "
               f"B3 with the genre gradient × 3 {f(K['stored']['k1_b3_gs3'])}); gap between B1 and B3 on these scores {u(K['stored']['gap'])}; "
               f"share of the gap {u(100 * K['stored']['share_of_gap'], 0)}%. New folds: k1 of B3 {f(K['folds']['k1_b3'])} "
               f"(p {K['folds']['p']:.4f} against zero), gap {u(K['folds']['gap'])}, share {u(100 * K['folds']['share_of_gap'], 0)}%.\n"]
    json.dump({"rows": rows, "family_sizes": sizes, "extra": extra}, open(out + ".json", "w"), indent=1, default=float)
    open(out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
