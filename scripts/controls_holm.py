"""Holm correction for the control comparisons and the single-checkpoint tests.

Usage (from the project root, on the copied-back result files; standard library only):
    python scripts/controls_holm.py [--out results/diagnostics/controls_holm]

compare_runs.py writes one file per comparison with uncorrected p-values. This script
collects them and applies the Holm step-down correction inside each family. A family is
one objection that a set of controls answers; every metric row of every comparison of
that family counts as one test (test + seed p-value, as in paired_tests.py):

    size        B1 pairs with the parameter count of B2 (3 layers; 6 layers, width 180)
    updates     genre-only B1 matched in updates per epoch (1%, 3%, 10%, 30% of genre labels)
    repetition  single-task B1 on the repeated set of scores of a joint model (both directions)
    b4          B4 without pretraining (and its shuffled-groups control, when present)
    checkpoint  the main comparisons read from one checkpoint per joint model
    split       B4 with only the parts or only the bars replaced by random groups
    single      the two branches of B4 trained as single-task models (and, added after these
                had been read, the contrast with the sharing effect under flat pooling)
    branch      B3 with only the lower K encoder layers shared (K = 2, 4, 5)
    route       B3 with the genre gradient kept out of all / the bottom / the middle / the top
                of the shared encoder (instrument macro-AP only)
    drop        B1 and B3 trained without part / register / duration information: the cost of
                sharing that is left and its change against the intact input (instruments only)
    readout     frozen encoders of B1 and B3 with newly trained read-outs (instruments only)
    piece       per-score loss differences against the register overlap of the parts
    only        B3 with the genre loss training one block of the shared encoder only
    newseed     the bottom block kept from the genre loss, B3 and B1 on seeds 5-9
    b4enc       frozen encoders of B4 and of its instrument branch trained alone, new read-outs
    dose        B3 with the genre gradient on the shared encoder times 0.1 / 0.3 / 3, and the slope
                of the scores over the factor (all three metrics)
    pcgrad      B3 with PCGrad on the shared encoder (all three metrics)
    b2route     B2, without and with pretraining, with the genre gradient kept out of the encoder
                and out of encoder and shared pooling (all three metrics)
    vgenre      fourth round (read-outs, "dual view"), genre alone: part / bar / part+bar against
                flat, part+bar against part, bar, part+part, bar+bar (genre metrics)
    vinst       the same for instruments alone: part / bar / part+bar against flat, part+bar
                against part (instrument metric)
    vshare      joint minus alone under each genre and each instrument read-out
    vinter      (joint minus alone) under part / bar / part+bar minus the same under flat
    vdual       part+bar for both tasks (own or shared read-outs) against B4, B1, B3 (all three)
    seqgenre    fifth round (sequential transfer): the encoder of B1 instruments fine-tuned on genre,
                against B1 genre, B3 and a second round of genre on its own encoder (genre metrics)
    seqinst     the mirror: the encoder of B1 genre fine-tuned on instruments (instrument metric)
    seqfrozen   the other task's encoder frozen, new read-out, against B1 of the target task
    seqbudget   a second round on the same task against B1
    featfz      round feat1 (the v3 pretraining continued for 10 epochs with a contrastive loss between
                the two halves of a score, "con"; the same 10 epochs without it, "ctl"): frozen
                encoders with new read-outs, con - ctl, con - v3, ctl - v3 (all three metrics)
    featft      the same three differences for fine-tuned single-task models (v3 = B1 of the main table)
    featjoint   the same three differences for the joint model B3 (v3 = B3 of the main table)

The families up to `branch` were fixed after the comparisons had been run, so the corrected
values say how the uncorrected ones hold up, not more. The last twenty-two families and their
tests were written down before their runs (route to piece: attribution round; only to
b4enc: report round; dose and pcgrad: second round for the report; b2route: third round
for the report; vgenre to vdual: fourth round; seqgenre to seqbudget: fifth round; both settings in each family;
featfz to featjoint: round feat1, with pretraining only). Files named pooled_*
(estimates over all 10 seeds) and dosedesc_* (the factor 0 of the attribution round, read
again with the genre metrics) are in no family.
Writes <out>.md and <out>.json.
"""
import argparse
import glob
import json
import os

FAMILIES = [("size", "Model size", "controls", ("capacity_", "capacityd180_")),
            ("updates", "Number of updates", "controls", ("stepmatch_",)),
            ("repetition", "Repeated scores", "controls", ("repeat_", "repeatmirror_")),
            ("b4", "B4 without pretraining", "controls", ("b4nopre", "b4_pretraining", "b4shufflenopre")),
            ("checkpoint", "One checkpoint for both tasks", "single_checkpoint_tests", ("",)),
            ("split", "Parts and bars shuffled separately", "mechanism/tests", ("split_",)),
            ("single", "Branches of B4 as single-task models", "mechanism/tests", ("single_",)),
            ("branch", "Only the lower layers shared", "mechanism/tests", ("branch_",)),
            ("route", "Genre gradient kept out of parts of the shared encoder", "mechanism/tests", ("route_",)),
            ("drop", "One kind of information removed in training", "mechanism/tests", ("drop_",)),
            ("readout", "New read-outs on frozen encoders", "mechanism/tests", ("readout_",)),
            ("piece", "Per-score loss and register overlap of the parts", "mechanism/tests", ("piece_",)),
            ("only", "Genre loss training one block of the shared encoder only", "mechanism/tests", ("only_",)),
            ("newseed", "Bottom block kept from the genre loss, seeds 5-9", "mechanism/tests", ("newseed_",)),
            ("b4enc", "New read-outs on the frozen encoders of B4", "mechanism/tests", ("b4enc_",)),
            ("dose", "Strength of the genre gradient on the shared encoder", "mechanism/tests", ("dose_",)),
            ("pcgrad", "PCGrad on the shared encoder", "mechanism/tests", ("pcgrad_",)),
            ("b2route", "Genre gradient kept out of the shared parameters of B2", "mechanism/tests", ("b2route_",)),
            ("vgenre", "Genre read-out, genre alone", "views/tests", ("vg_",)),
            ("vinst", "Instrument read-out, instruments alone", "views/tests", ("vi_",)),
            ("vshare", "Sharing effect under each read-out", "views/tests", ("vs_",)),
            ("vinter", "Does the read-out change the sharing effect", "views/tests", ("vx_",)),
            ("vdual", "Dual view: part+bar for both tasks", "views/tests", ("vd_",)),
            ("seqgenre", "Sequential transfer: instruments, then genre", "seq/tests", ("sg_",)),
            ("seqinst", "Sequential transfer: genre, then instruments", "seq/tests", ("si_",)),
            ("seqfrozen", "Encoder of the other task, frozen", "seq/tests", ("sf_",)),
            ("seqbudget", "Second round on the same task", "seq/tests", ("sb_",)),
            ("featfz", "Score-level contrastive pretraining: frozen encoder, new read-out", "feat/tests", ("fz_",)),
            ("featft", "Score-level contrastive pretraining: single-task models, fine-tuned", "feat/tests", ("ft_",)),
            ("featjoint", "Score-level contrastive pretraining: joint model B3", "feat/tests", ("fj_",))]


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, worst = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, (len(p) - rank) * p[i])
        out[i] = min(worst, 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/diagnostics")
    ap.add_argument("--out", default="results/diagnostics/controls_holm")
    a = ap.parse_args()

    def num(x):
        return f"{x:+.3f}".replace("-", "−")

    res, seen = {}, set()
    md = ["# Holm correction for the controls and the single-checkpoint tests\n",
          "Generated by `scripts/controls_holm.py`; do not edit by hand.\n",
          "Test + seed intervals and p-values are those of the single comparison files; Holm p is "
          "corrected inside the family (every metric row of every comparison is one test). The families "
          "were fixed after the comparisons had been run, except route, drop, read-out, per-score "
          "and the families listed after them, which were written down before their runs. Bold: Holm p below 0.05.\n"]
    for key, title, sub, prefixes in FAMILIES:
        rows = []
        for f in sorted(glob.glob(os.path.join(a.root, sub, "*.json"))):
            name = os.path.basename(f)[:-5]
            if not name.startswith(prefixes):
                continue
            seen.add(f)
            d = json.load(open(f, encoding="utf-8"))
            for r in d["results"]:
                rows.append({"comparison": name, "metric": r["metric"], "seeds": len(d["seeds"]),
                             "diff": r["diff"], **{k: r["test_seed"][k] for k in ("lo", "hi", "p")}})
        if not rows:
            continue
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = q
        seeds = sorted({r["seeds"] for r in rows})
        n_unc = sum(not (r["lo"] <= 0 <= r["hi"]) for r in rows)
        n_holm = sum(r["p_holm"] < 0.05 for r in rows)
        res[key] = {"title": title, "n_tests": len(rows), "n_exclude_zero_uncorrected": n_unc,
                    "n_holm_below_0.05": n_holm, "rows": rows}
        md += [f"## {title}\n",
               f"{len(rows)} tests in `{sub}/` ({', '.join(p + '*' for p in prefixes)}), "
               f"{' or '.join(map(str, seeds))} seeds. {n_unc} intervals exclude zero uncorrected; "
               f"{n_holm} have Holm p below 0.05.\n",
               "| Comparison (a − b) | Metric | Difference | Test + seed | p | Holm p |", "|---|---|---|---|---|---|"]
        for r in rows:
            q = f"**{r['p_holm']:.3f}**" if r["p_holm"] < 0.05 else f"{r['p_holm']:.3f}"
            md.append(f"| `{r['comparison']}` | {r['metric']} | {num(r['diff'])} | "
                      f"[{num(r['lo'])}, {num(r['hi'])}] | {r['p']:.4f} | {q} |")
        md.append("")
    left = [f for f in glob.glob(os.path.join(a.root, "controls", "*.json")) if f not in seen]
    assert not left, f"comparison files in no family: {left}"
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    open(a.out + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md))
    for key, v in res.items():
        print(f"{key}: {v['n_tests']} tests, {v['n_exclude_zero_uncorrected']} exclude zero uncorrected, "
              f"{v['n_holm_below_0.05']} Holm < 0.05")


if __name__ == "__main__":
    main()
