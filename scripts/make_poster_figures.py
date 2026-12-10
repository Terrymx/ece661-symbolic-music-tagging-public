"""Figures of the poster (and of the report).

Usage (from the project root, on the copied-back result files; needs numpy and matplotlib):
    python scripts/make_poster_figures.py [--out poster/figures] [--only models sharing ...]

Reads results/ only (per-run metrics.json and the test files under results/diagnostics/).
Writes one PNG (300 dpi) and one PDF per figure. Every figure is 9.5 in wide, the width of a
column of the course poster template (35 in x 19.7 in, three columns), so it is placed at 100%.
For the 48 in x 36 in poster (build_poster.py --size 48x36) the figures are drawn narrower (--scale, so
they are enlarged when placed) and taller (--taller), into poster/figures_48x36:
    python scripts/make_poster_figures.py --out poster/figures_48x36 --scale 1.15 --taller 1.1 --only sharing labels parts
    python scripts/make_poster_figures.py --out poster/figures_48x36 --scale 1.15 --taller 1.4 --only why_a
    python scripts/make_poster_figures.py --out poster/figures_48x36 --scale 1.05 --taller 1.4 --only example_real models

    fig0_example    the task: the notes of a score in, two sets of tags out (schematic, no data)
    fig0_example_real   the same with the first bars of one PDMX test score (notes copied into this file)
    fig1_models     what the models share (schematic, no data)
    fig2_sharing    B2 / B3 / B4 minus B1, both tasks, with and without pretraining
    fig3_labels     genre macro-AP against the fraction of genre labels (B1 and B3)
    fig4_parts      B4 without pretraining and its shuffled controls, instruments
    fig5_why_a      panel (a) of fig5_why alone (the poster uses this one)
    fig5_why        attribution round: genre gradient kept out of blocks, inputs removed,
                    read-outs on frozen encoders (instruments, no pretraining)

Intervals are the test + seed intervals of the comparison files; a filled marker means the
Holm-corrected p of that comparison is below 0.05 in its own family (paired_tests.json,
controls_holm.json; for the pretrained B4 the 12 tests of results/diagnostics/b4/).
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.patheffects import withStroke

R = "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # B1, shared with flat pooling (B2 / B3), B4
W = 9.5
HT = 1.0                                                # height factor (--taller)
FS = 14
SEEDS = range(5)

plt.rcParams.update({"font.family": "Arial", "font.size": FS, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 1,
                     "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "savefig.dpi": 300})


def runs(prefix, task="inst", key="macro_ap"):
    return np.array([json.load(open(f"{R}/{prefix}_s{s}/metrics.json"))["best"][task]["test"][key] for s in SEEDS])


def test(path, metric="Instrument macro-AP"):
    d = json.load(open(f"{R}/diagnostics/{path}.json", encoding="utf-8"))
    r = next(r for r in d["results"] if r["metric"] == metric)
    return r["diff"], r["test_seed"]["lo"], r["test_seed"]["hi"], r["test_seed"]["p"]


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, worst = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, (len(p) - rank) * p[i])
        out[i] = min(worst, 1.0)
    return out


HOLM = json.load(open(f"{R}/diagnostics/controls_holm.json", encoding="utf-8"))


def holds(family, comparison, metric="Instrument macro-AP"):
    r = next(r for r in HOLM[family]["rows"] if r["comparison"] == comparison and r["metric"] == metric)
    return r["p_holm"] < 0.05


def num(x, digits=3):
    return f"{x:+.{digits}f}".replace("-", "−")


def tint(color, t=0.5):
    """The colour mixed with white: controls and variants of a model keep its hue."""
    return tuple(1 - (1 - c) * (1 - t) for c in to_rgb(color))


def status(d, lo, hi, ok):
    return "holds" if ok else "not detected" if lo <= 0 <= hi else "uncorrected only"


def frame(ax, grid="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)


def interval(ax, y, d, lo, hi, color, filled, label=True):
    ax.plot([lo, hi], [y, y], color=color, lw=2.6, solid_capstyle="round", zorder=3)
    ax.plot(d, y, "o", ms=11.5, mfc=color if filled else "white", mec=color, mew=2.4, zorder=4)
    if label:
        # white halo: the zero line must not run through the minus sign of a label
        # ... and a label that would start on the zero line starts to the right of it instead
        ax.annotate(num(d), (0.0 if -0.005 < hi < 0 else hi, y), xytext=(11, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=FS, color=INK if filled else INK2, fontweight="bold" if filled else "normal",
                    path_effects=[withStroke(linewidth=4, foreground="white")])


def dots(ax, y, values, color, label=True, light=False, dx=7):
    """Five seeds (small) and their mean (large, with a ring in the surface colour)."""
    off = np.linspace(-0.17, 0.17, len(values))
    color = tint(color, 0.45) if light else color
    ax.plot(values, y + off, "o", ms=4.5, color=tint(color, 0.5), mew=0, zorder=3)
    ax.plot(np.mean(values), y, "o", ms=12.5, mfc=color, mec="white", mew=2, zorder=4)
    if label:
        ax.annotate(f"{np.mean(values):.3f}", (max(values), y), xytext=(dx, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=FS, color=INK)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".png"))
    fig.savefig(os.path.join(out, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------------------------
# First four bars (with the upbeat) of PDMX score QmNviaixvJCrLhDada35XXqCPDNXJRFnPLbATBiVpFQHf7 (test split, licence
# cc-zero): Fritz Kreisler, "Rondino on a Theme by Beethoven", violin and piano; labels strings + piano, classical.
# (onset, pitch, duration, part, bar) as in tokens.npy, onsets and durations in 1/12 quarter notes.
REAL = [[0, 63, 12, 0, 0], [12, 65, 12, 0, 0], [24, 67, 3, 0, 1], [24, 55, 6, 1, 1], [24, 39, 12, 2, 1], [30, 58, 6, 1, 1],
        [36, 67, 12, 0, 1], [36, 63, 6, 1, 1], [36, 67, 6, 1, 1], [36, 46, 12, 2, 1], [42, 58, 6, 1, 1], [48, 70, 12, 0, 1],
        [48, 55, 6, 1, 1], [48, 34, 11, 2, 1], [54, 58, 6, 1, 1], [60, 68, 3, 0, 2], [60, 56, 6, 1, 2], [60, 41, 12, 2, 2],
        [66, 58, 6, 1, 2], [72, 68, 6, 0, 2], [72, 62, 6, 1, 2], [72, 68, 6, 1, 2], [72, 46, 12, 2, 2], [78, 70, 6, 0, 2],
        [78, 58, 6, 1, 2], [84, 68, 6, 0, 2], [84, 56, 6, 1, 2], [84, 41, 11, 2, 2], [90, 67, 6, 0, 2], [90, 58, 6, 1, 2],
        [96, 65, 3, 0, 3], [96, 56, 6, 1, 3], [96, 34, 12, 2, 3], [102, 58, 6, 1, 3], [108, 65, 6, 0, 3], [108, 62, 6, 1, 3],
        [108, 68, 6, 1, 3], [108, 46, 12, 2, 3], [114, 67, 6, 0, 3], [114, 58, 6, 1, 3], [120, 68, 6, 0, 3], [120, 56, 6, 1, 3],
        [120, 34, 11, 2, 3], [126, 69, 6, 0, 3], [126, 58, 6, 1, 3]]


def fig_example(out, real=False):
    """Piano roll of a few bars for three parts, and the tags to predict. Schematic (invented notes) or REAL."""
    fig = plt.figure(figsize=(W, 2.3 * HT))
    PARTS = ["#7b5ea7", "#b98a00", "#5d6d7e"]             # anonymous parts; not the colours of the models
    ax = fig.add_axes([0.085, 0.15, 0.47, 0.7])
    if real:
        notes = [(t / 12, d / 12, p, k) for t, p, d, k, _ in REAL]
        bars = sorted({min(t for t, _, _, _, b in REAL if b == bb) / 12 for bb in range(1, 4)})
        xmax, ylim, h, labels = 11, (29, 75), 2.2, ((67, "part 1"), (58, "part 2"), (40, "part 3"))
        title = "Input: one score (Kreisler, Rondino; first bars)"
    else:
        chords = [(60, 64, 67), (59, 62, 67), (57, 60, 64), (57, 60, 65)]
        melody = [[(0, 1, 76), (1, 1, 79), (2, 1.5, 84), (3.5, 0.5, 83)], [(0, 2, 79), (2, 1, 74), (3, 1, 79)],
                  [(0, 1, 76), (1, 1, 81), (2, 1.5, 84), (3.5, 0.5, 81)], [(0, 1, 77), (1, 1, 81), (2, 2, 84)]]
        notes = []
        for b, (ch, mel) in enumerate(zip(chords, melody)):
            notes += [(b * 4 + t, d, pt + 8, 0) for t, d, pt in mel]
            notes += [(b * 4 + k * 0.5, 0.5, ch[k % 3] + (12 if k % 6 >= 3 else 0), 1) for k in range(8)]
            notes += [(b * 4, 2, ch[0] - 24, 2), (b * 4 + 2, 2, ch[1] - 24 if b % 2 else ch[2] - 24, 2)]
        bars, xmax, ylim, h, labels = [4, 8, 12], 16, (29, 96), 2.8, ((87, "part 1"), (66, "part 2"), (37, "part 3"))
        title = "Input: the notes of one score (schematic)"
    for t, d, pt, part in notes:
        ax.add_patch(plt.Rectangle((t + 0.05 * xmax / 16, pt - h / 2), d - 0.1 * xmax / 16, h, fc=PARTS[part], ec="none"))
    for x in bars:
        ax.axvline(x, color=AXIS, lw=1)
    ax.set_xlim(0, xmax)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS)
    for (y, name), c in zip(labels, PARTS):
        ax.text(-0.022 * xmax, y, name, ha="right", va="center", fontsize=12.5, color=c, fontweight="bold")
    fig.text(0.085, 0.985, title, fontsize=FS, fontweight="bold", va="top")
    fig.text(0.085, 0.02, "one token per note: onset, pitch, duration, part", fontsize=12.5, color=INK2, va="bottom")
    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.annotate("", (0.655, 0.55), (0.575, 0.55), arrowprops=dict(arrowstyle="-|>", color="#8c8c8c", lw=1.6, mutation_scale=16))
    bg.text(0.615, 0.62, "model", fontsize=12.5, color=INK2, ha="center", va="bottom")
    fig.text(0.675, 0.985, "Output: two sets of tags", fontsize=FS, fontweight="bold", va="top")
    for y, task, tags, sub in ((0.72, "Instruments", "strings, piano", "12 families; every score labelled"),
                               (0.38, "Genre", "classical", "10 tags; 64% of the scores labelled")):
        fig.text(0.675, y, task, fontsize=FS, va="center")
        fig.text(0.675 + (0.125 if task == "Instruments" else 0.07), y, tags, fontsize=FS, fontweight="bold", va="center")
        fig.text(0.675, y - 0.11, sub, fontsize=12.5, color=INK2, va="center")
    save(fig, out, "fig0_example_real" if real else "fig0_example")


def fig_example_real(out):
    fig_example(out, real=True)


def fig_models(out):
    fig = plt.figure(figsize=(W, 3.9 * HT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.5)
    ax.axis("off")
    SHARED, OWN = "#e4e4e4", "white"

    def box(x, y, w, h, text, fill, fs=12.5):
        ax.add_patch(FancyBboxPatch((x + 0.25, y), w - 0.5, h, boxstyle="round,pad=0,rounding_size=0.7",
                                    fc=fill, ec="#8c8c8c", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15)

    def arrow(x, y0, y1):
        ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="-|>", color="#8c8c8c", lw=1.2,
                                                           shrinkA=0, shrinkB=0, mutation_scale=11))

    Y_ENC, H_ENC, Y_POOL, H_POOL, Y_HEAD, H_HEAD, Y_OUT = 4.6, 6.4, 14.4, 7.6, 25.4, 4.2, 31.7
    panels = [("B1", "independent", BLUE, 0.4, 19.6, "sep"), ("B2", "shared pooling", ORANGE, 22.6, 19.6, "one"),
              ("B3", "own pooling", ORANGE, 44.8, 19.6, "two"), ("B4", "pooling follows the score", AQUA, 67.0, 32.6, "b4")]
    for name, sub, color, x0, w, kind in panels:
        half, mid = w / 2, x0 + w / 2
        ax.plot([x0 + 0.5], [37.4], "s", ms=11, color=color)
        ax.text(x0 + 2.6, 37.3, name, fontsize=15, fontweight="bold", va="center")
        ax.text(x0 + 6.7, 37.3, sub, fontsize=12.5, color=INK2, va="center")
        cols = [(x0, half - 0.5), (x0 + half + 0.5, half - 0.5)]
        centres = [c + cw / 2 for c, cw in cols]
        if kind == "sep":
            for c, cw in cols:
                box(c, Y_ENC, cw, H_ENC, "encoder", OWN)
        else:
            box(x0, Y_ENC, w, H_ENC, "shared encoder", SHARED)
        if kind == "one":
            box(x0, Y_POOL, w, H_POOL, "attention\npooling", SHARED)
        elif kind == "b4":
            box(*cols[0][:1], Y_POOL, cols[0][1], H_POOL, "pool per part,\nthen over parts", OWN)
            box(*cols[1][:1], Y_POOL, cols[1][1], H_POOL, "pool per bar,\nthen over bars", OWN)
        else:
            for c, cw in cols:
                box(c, Y_POOL, cw, H_POOL, "attention\npooling", OWN)
        for (c, cw), task in zip(cols, ("instruments", "genre")):
            box(c, Y_HEAD, cw, H_HEAD, "head", OWN)
            ax.text(c + cw / 2, Y_OUT, task, ha="center", va="bottom", fontsize=12.5, color=INK)
        for cx in centres:
            arrow(cx, Y_ENC + H_ENC, Y_POOL)
            arrow(cx, Y_POOL + H_POOL, Y_HEAD)
            arrow(cx, Y_HEAD + H_HEAD, Y_OUT - 0.2)
        ax.text(mid, 1.9, "notes of one score", ha="center", va="center", fontsize=12, color=INK2)
        arrow(mid, 3.0, Y_ENC) if kind != "sep" else [arrow(cx, 3.0, Y_ENC) for cx in centres]
    save(fig, out, "fig1_models")


# ---------------------------------------------------------------------------------------------
def fig_sharing(out):
    pt = json.load(open(f"{R}/diagnostics/paired_tests.json", encoding="utf-8"))["results"]

    def main(comparison, metric):
        r = next(r for r in pt if r["section"] == "Sharing, all labels" and r["comparison"] == comparison
                 and r["metric"] == metric)
        return r["diff"], r["test_seed"]["lo"], r["test_seed"]["hi"], r["test_seed"]["p_holm"] < 0.05

    # the pretrained B4: Holm over the 12 tests of results/diagnostics/b4/ (4 comparisons x 3 metrics)
    b4 = [(os.path.basename(f)[:-5], r["metric"], r["test_seed"]["p"])
          for f in sorted(glob.glob(f"{R}/diagnostics/b4/*.json")) for r in json.load(open(f, encoding="utf-8"))["results"]]
    assert len(b4) == 12, len(b4)
    b4_holm = {(c, m): q for (c, m, _), q in zip(b4, holm([p for _, _, p in b4]))}

    metrics = [("Instrument macro-AP", "Instrument families"), ("Genre macro-AP (top 5)", "Genre (top 5)")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.9 * HT), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.88, bottom=0.19, wspace=0.07)
    ys = {("v2", "B2"): 6, ("v2", "B3"): 5, ("v2", "B4"): 4, ("v3", "B2"): 2, ("v3", "B3"): 1, ("v3", "B4"): 0}
    for ax, (metric, title) in zip(axes, metrics):
        frame(ax)
        ax.axvspan(-0.033, 0, color=tint(ORANGE, 0.92), lw=0, zorder=0)     # the side where sharing hurts
        ax.axvline(0, color="#8c8c8c", lw=1.2, zorder=2)
        for (version, model), y in ys.items():
            if model == "B4":
                path = "controls/b4nopre_vs_b1" if version == "v2" else "b4/b4_vs_b1"
                d, lo, hi, _ = test(path, metric)
                ok = holds("b4", "b4nopre_vs_b1", metric) if version == "v2" else b4_holm[("b4_vs_b1", metric)] < 0.05
            else:
                d, lo, hi, ok = main(f"{model} − B1, {'no pretraining (v2)' if version == 'v2' else 'pretrained (v3)'}", metric)
            interval(ax, y, d, lo, hi, AQUA if model == "B4" else ORANGE, ok)
        ax.set_title(title, fontsize=FS + 1, fontweight="bold", pad=8, loc="left")
        ax.set_ylim(-0.7, 6.7)
        ax.set_xlim(-0.033, 0.058)
        ax.set_xticks([-0.02, 0, 0.02, 0.04])
        ax.set_xticklabels(["−0.02", "0", "+0.02", "+0.04"])
        ax.text(-0.0015, 3, "sharing hurts", ha="right", va="center", fontsize=12, color=INK2)
        ax.text(0.0015, 3, "sharing helps", ha="left", va="center", fontsize=12, color=INK2)
    axes[0].set_yticks(list(ys.values()))
    axes[0].set_yticklabels([m for _, m in ys])
    axes[0].tick_params(axis="y", pad=6)
    for y, text in ((5, "No pre-\ntraining"), (1, "Pre-\ntrained")):
        axes[0].text(-0.36, y, text, transform=axes[0].get_yaxis_transform(), ha="left", va="center",
                     fontsize=FS, color=INK, linespacing=1.1)
    fig.text(0.012, 0.035, "difference to B1 in macro-AP (95% interval)", ha="left", va="center", fontsize=13.5, color=INK2)
    marks = [Line2D([], [], ls="", marker="o", ms=11, mfc=f, mec="#8c8c8c", mew=2.2) for f in ("#8c8c8c", "white")]
    fig.legend(marks, ["holds after Holm correction", "not established"], loc="center right", bbox_to_anchor=(0.995, 0.037),
               ncol=2, frameon=False, fontsize=13.5, handletextpad=0.1, columnspacing=1.0, labelcolor=INK2, borderpad=0)
    save(fig, out, "fig2_sharing")


# ---------------------------------------------------------------------------------------------
def fig_labels(out):
    fracs = [0.01, 0.03, 0.1, 0.3, 1.0]

    def curve(version, model):
        vals = [runs(f"{version}_sweep_main/{model}" if f == 1.0 else f"{version}_sweep_labeleff/{model}_g{f:g}",
                     "genre", "macro_ap_top5") for f in fracs]
        return np.array([v.mean() for v in vals]), np.array([v.std(ddof=1) for v in vals])

    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5 * HT), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.9, top=0.89, bottom=0.19, wspace=0.3)
    ref, _ = curve("v2", "b1_genre")
    for ax, version, title in zip(axes, ("v2", "v3"), ("No pretraining", "Pretrained")):
        frame(ax, "y")
        if version == "v3":
            ax.plot(fracs, ref, color="#a8a8a8", lw=2, zorder=2)
            ax.annotate("B1, no\npretraining", (1.0, ref[-1]), xytext=(9, -19), textcoords="offset points",
                        va="center", fontsize=12.5, color=INK2, linespacing=1.05)
        ends = {}
        for model, color in (("b1_genre", BLUE), ("b3", ORANGE)):
            m, s = curve(version, model)
            ax.errorbar(fracs, m, yerr=s, color=color, lw=2.2, marker="o", ms=8.5, mec="white", mew=1.6,
                        elinewidth=1.2, capsize=0, zorder=4 if model == "b3" else 3)
            ends[model] = m[-1]
        close = abs(ends["b3"] - ends["b1_genre"]) < 0.02
        for model, label in (("b1_genre", "B1"), ("b3", "B3")):
            up = (ends[model] == max(ends.values()))
            ax.annotate(label, (1.0, ends[model]), xytext=(9, (8 if up else -8) if close else 0), textcoords="offset points",
                        va="center", fontsize=FS, color=INK, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks(fracs)
        ax.set_xticklabels(["1%", "3%", "10%", "30%", "all"])
        ax.minorticks_off()
        ax.set_xlim(0.0075, 1.35)
        ax.set_title(title, fontsize=FS + 1, fontweight="bold", pad=8, loc="left")
        ax.set_ylim(0.283, 0.492)
        ax.set_yticks([0.30, 0.35, 0.40, 0.45])
        ax.tick_params(axis="y", labelcolor=INK2)
    axes[0].set_ylabel("genre macro-AP (top 5)")
    b1, _ = curve("v2", "b1_genre")
    b3, _ = curve("v2", "b3")
    b1p, _ = curve("v3", "b1_genre")
    notes = ((axes[0], (0.03, b3[1]), 7, f"sharing at 3%: {num(b3[1] - b1[1])}\n(uncorrected only)"),
             (axes[1], (0.03, (b1[1] + b1p[1]) / 2), 1, f"pretraining at 3%: {num(b1p[1] - b1[1])}\n(holds)"))
    for ax, xy, shrink, text in notes:
        ax.annotate(text, xy, xytext=(0.0082, 0.447), ha="left", va="center", fontsize=12.5, color=INK, linespacing=1.15,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=1, shrinkA=2, shrinkB=shrink, relpos=(0.45, 0)))
    axes[1].annotate("", (0.03, b1p[1] - 0.004), (0.03, b1[1] + 0.001),
                     arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=9))
    marks = [Line2D([], [], color=c, lw=2.2, marker="o", ms=8.5, mec="white", mew=1.6) for c in (BLUE, ORANGE)]
    axes[0].legend(marks, ["B1  genre alone", "B3  shared encoder"], loc="lower right", frameon=False, fontsize=12.5,
                   handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    fig.text(0.49, 0.035, "genre labels used in training", ha="center", fontsize=FS, color=INK2)
    save(fig, out, "fig3_labels")


# ---------------------------------------------------------------------------------------------
def fig_parts(out):
    rows = [("B1  independent", runs("v2_sweep_main/b1_inst"), BLUE, False),
            ("B3  shared, flat pooling", runs("v2_sweep_main/b3"), ORANGE, False),
            ("B4  shared, parts and bars", runs("v4_sweep_nopre/b4"), AQUA, False),
            ("B4, bars shuffled", runs("v5_mech_nopre/b4_shufbars"), AQUA, True),
            ("B4, parts shuffled", runs("v5_mech_nopre/b4_shufparts"), AQUA, True)]
    # the comparison each row is read against: (test file, Holm family, comparison, reference)
    tests = {2: ("controls/b4nopre_vs_b3", "b4", "b4nopre_vs_b3", "vs B3"),
             3: ("mechanism/tests/split_shufbars_vs_b4", "split", "split_shufbars_vs_b4", "vs B4"),
             4: ("mechanism/tests/split_shufparts_vs_b4", "split", "split_shufparts_vs_b4", "vs B4")}
    fig, ax = plt.subplots(figsize=(W, 2.7 * HT))
    fig.subplots_adjust(left=0.30, right=0.77, top=0.915, bottom=0.21)
    frame(ax)
    b1 = rows[0][1].mean()
    ax.axvline(b1, color=BLUE, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(b1, len(rows) - 0.45, "B1 level", ha="center", va="bottom", fontsize=12, color=BLUE)
    for i, (label, v, color, light) in enumerate(rows):
        y = len(rows) - 1 - i
        dots(ax, y, v, color, light=light, label=False)
        if i in tests:
            path, family, comparison, ref = tests[i]
            d, lo, hi, _ = test(path)
            ok = holds(family, comparison)
            ax.annotate(f"{num(d)} {ref}" + ("  holds" if ok else ""), (1.01, y), xycoords=("axes fraction", "data"),
                        va="center", ha="left", fontsize=FS, color=INK if ok else INK2, fontweight="bold" if ok else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.tick_params(axis="y", pad=8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0.703, 0.7465)
    ax.set_xticks([0.71, 0.72, 0.73, 0.74])
    ax.set_xlabel("instrument macro-AP, no pretraining (dots: 5 seeds)", labelpad=7)
    save(fig, out, "fig4_parts")


# ---------------------------------------------------------------------------------------------
def fig_why(out):
    A = "v6_attr_nopre"
    b1, b3, b4 = runs("v2_sweep_main/b1_inst"), runs("v2_sweep_main/b3"), runs("v4_sweep_nopre/b4")
    fig = plt.figure(figsize=(W, 5.6 * HT))

    # (a) the genre gradient kept out of all / one third of the shared encoder
    ax = fig.add_axes([0.33, 0.615, 0.645, 0.27])
    frame(ax)
    blocks = [("the whole encoder", "all"), ("embeddings + layers 1–2", "bottom"), ("layers 3–4", "middle"),
              ("layers 5–6", "top")]
    for x, color, label in ((b3.mean(), ORANGE, "B3"), (b1.mean(), BLUE, "B1")):
        ax.axvline(x, color=color, lw=2, zorder=2)
        ax.text(x + 0.0003, len(blocks) - 0.38, f"{label}  {x:.3f}", ha="right", va="bottom", fontsize=FS, fontweight="bold")
    for i, (label, key) in enumerate(blocks):
        y = len(blocks) - 1 - i
        v = runs(f"{A}/b3_route{key}")
        dots(ax, y, v, ORANGE, label=False, light=True)
        d, lo, hi, _ = test(f"mechanism/tests/route_{key}_vs_b3")
        ok = holds("route", f"route_{key}_vs_b3")
        ax.annotate(f"{num(d)}  {status(d, lo, hi, ok)}", (0.7318, y), va="center", ha="left", fontsize=13.5,
                    color=INK if ok else INK2, fontweight="bold" if ok else "normal")
    ax.text(0.7318, len(blocks) - 0.38, "gain over B3", ha="left", va="bottom", fontsize=13.5, color=INK2)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels([b[0] for b in blocks][::-1])
    ax.tick_params(axis="y", pad=8)
    ax.set_ylim(-0.6, len(blocks) - 0.45)
    ax.set_xlim(0.703, 0.7495)
    ax.set_xticks([0.71, 0.72, 0.73])
    fig.text(0.012, 0.955, "a", fontsize=FS + 3, fontweight="bold")
    fig.text(0.04, 0.955, "B3 with the genre loss not allowed to train …", fontsize=FS + 1, fontweight="bold")
    fig.text(0.6525, 0.532, "instrument macro-AP (5 seeds and their mean)", ha="center", fontsize=FS - 1, color=INK2)

    # (b) the cost that is left when both models are trained without one kind of information
    ax = fig.add_axes([0.2, 0.085, 0.265, 0.3])
    frame(ax)
    ax.axvline(0, color="#8c8c8c", lw=1.2, zorder=2)
    pt = json.load(open(f"{R}/diagnostics/paired_tests.json", encoding="utf-8"))["results"]
    full = next(r for r in pt if r["section"] == "Sharing, all labels" and r["comparison"] == "B3 − B1, no pretraining (v2)"
                and r["metric"] == "Instrument macro-AP")
    rows = [("full input", full["diff"], full["test_seed"]["lo"], full["test_seed"]["hi"], full["test_seed"]["p_holm"] < 0.05)]
    for label, key in (("no part ids", "part"), ("no register", "register"), ("no durations", "duration")):
        d, lo, hi, _ = test(f"mechanism/tests/drop_{key}_cost")
        rows.append((label, d, lo, hi, holds("drop", f"drop_{key}_cost")))
    for i, (label, d, lo, hi, ok) in enumerate(rows):
        interval(ax, len(rows) - 1 - i, d, lo, hi, ORANGE, ok, label=False)
        ax.annotate(num(d), (0.0015, len(rows) - 1 - i), va="center", ha="left", fontsize=13.5,
                    color=INK if ok else INK2, fontweight="bold" if ok else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.tick_params(axis="y", pad=6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.029, 0.0125)
    ax.set_xticks([-0.02, -0.01, 0])
    ax.set_xticklabels(["−0.02", "−0.01", "0"])
    ax.set_xlabel("B3 − B1, instruments", fontsize=FS - 1, labelpad=6)
    fig.text(0.012, 0.44, "b", fontsize=FS + 3, fontweight="bold")
    fig.text(0.04, 0.44, "Cost of sharing that is left", fontsize=FS + 1, fontweight="bold")
    fig.text(0.04, 0.403, "both models trained without one input", fontsize=13, color=INK2)

    # (c) newly trained read-outs on the frozen encoders of B1 and B3
    ax = fig.add_axes([0.715, 0.085, 0.26, 0.3])
    frame(ax)
    ax.axvline(b4.mean(), color=AQUA, lw=2, zorder=2)
    heads = [("flat", "flat"), ("per part", "part"), ("shuffled parts", "shuf")]
    for i, (label, key) in enumerate(heads):
        y = len(heads) - 1 - i
        for enc, color in (("b1", BLUE), ("b3", ORANGE)):
            dots(ax, y, runs(f"{A}/enc{enc}_{key}"), color, label=False)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([h[0] for h in heads][::-1])
    ax.tick_params(axis="y", pad=6)
    ax.set_ylim(-0.6, len(heads) - 0.15)
    ax.set_xlim(0.699, 0.7395)
    ax.set_xticks([0.70, 0.72, 0.74])
    ax.text(b4.mean() - 0.0008, len(heads) - 0.32, "B4", ha="right", va="center", fontsize=FS, fontweight="bold")
    ax.set_xlabel("instrument macro-AP", fontsize=FS - 1, labelpad=6)
    fig.text(0.525, 0.44, "c", fontsize=FS + 3, fontweight="bold")
    fig.text(0.553, 0.44, "New read-out, frozen encoder of", fontsize=FS + 1, fontweight="bold")
    for x, color, label in ((0.60, BLUE, "B1"), (0.69, ORANGE, "B3")):
        fig.add_artist(Line2D([x], [0.409], ls="", marker="o", ms=11, color=color, transform=fig.transFigure))
        fig.text(x + 0.016, 0.408, label, va="center", fontsize=FS, fontweight="bold")
    save(fig, out, "fig5_why")


def fig_why_a(out):
    """Panel (a) of fig5_why on its own, for the poster: the genre gradient kept out of all / one third of the encoder."""
    A = "v6_attr_nopre"
    b1, b3 = runs("v2_sweep_main/b1_inst"), runs("v2_sweep_main/b3")
    fig, ax = plt.subplots(figsize=(W, 3.9 * HT))
    fig.subplots_adjust(left=0.27, right=0.70, top=0.87, bottom=0.16)
    frame(ax)
    blocks = [("whole encoder", "all"), ("bottom (emb. + L1–2)", "bottom"), ("middle (L3–4)", "middle"), ("top (L5–6)", "top")]
    for x, color, label in ((b3.mean(), ORANGE, "B3"), (b1.mean(), BLUE, "B1")):
        ax.axvline(x, color=color, lw=1.6, ls=(0, (4, 3)), zorder=2)
        ax.text(x, len(blocks) - 0.45, f"{label} {x:.3f}", ha="center", va="bottom", fontsize=12.5, color=color, fontweight="bold")
    for i, (label, key) in enumerate(blocks):
        y = len(blocks) - 1 - i
        dots(ax, y, runs(f"{A}/b3_route{key}"), ORANGE, label=False, light=(key != "all"))
        d, lo, hi, _ = test(f"mechanism/tests/route_{key}_vs_b3")
        ok = holds("route", f"route_{key}_vs_b3")
        ax.annotate(f"{num(d)}  {status(d, lo, hi, ok)}", (1.02, y), xycoords=("axes fraction", "data"), va="center",
                    ha="left", fontsize=FS, color=INK if ok else INK2, fontweight="bold" if ok else "normal")
    ax.text(1.02, len(blocks) - 0.45, "gain over B3", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=12.5, color=INK2)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels([b[0] for b in blocks][::-1])
    ax.tick_params(axis="y", pad=8)
    ax.set_ylim(-0.6, len(blocks) - 0.45)
    ax.set_xlim(0.705, 0.737)
    ax.set_xticks([0.71, 0.72, 0.73])
    ax.set_xlabel("instrument macro-AP (dots: 5 seeds)", labelpad=7)
    fig.text(0.012, 0.955, "B3 with the genre loss not allowed to train …", fontsize=FS + 1, fontweight="bold")
    save(fig, out, "fig5_why_a")


FIGS = {"why_a": fig_why_a, "example": fig_example, "example_real": fig_example_real, "models": fig_models, "sharing": fig_sharing, "labels": fig_labels, "parts": fig_parts, "why": fig_why}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="poster/figures")
    ap.add_argument("--only", nargs="*", choices=list(FIGS), default=list(FIGS))
    ap.add_argument("--scale", type=float, default=1.0,
                    help="draw each figure 1 / scale as wide (same heights and font sizes), so that it is enlarged "
                         "this much when placed at the column width; 48 x 36 in poster: poster/figures_48x36")
    ap.add_argument("--taller", type=float, default=1.0, help="all figure heights times this")
    a = ap.parse_args()
    global W, HT
    W, HT = 9.5 / a.scale, a.taller
    for k in a.only:
        FIGS[k](a.out)


if __name__ == "__main__":
    main()
