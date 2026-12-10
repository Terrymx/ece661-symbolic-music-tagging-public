"""Label audit of the PDMX metadata table (PDMX.csv from Zenodo record 15571083).

Usage:  python -I scripts/audit_pdmx.py data/pdmx_metadata/PDMX.csv

Standard library only. Answers the week-1 questions of the proposal:
  - how many scores carry a genre label, and how are genres distributed;
  - what the instrument-family labels look like when derived from MIDI programs;
  - how much the two label sets overlap, and how large the leakage groups are;
  - how much of genre is predictable from instrumentation alone;
  - how long the scores are (for choosing a sequence length).
"""
import collections
import csv
import random
import sys

csv.field_size_limit(10**9)

GM_FAMILIES = [
    "piano", "chromatic_perc", "organ", "guitar", "bass", "strings", "ensemble_voice",
    "brass", "reed", "pipe", "synth_lead", "synth_pad", "synth_fx", "ethnic",
    "percussive", "sfx",
]


def is_true(v):
    return v == "True"


def labels(v):
    return [] if v in ("NA", "") else [x for x in v.split("-") if x]


def families(tracks):
    out = set()
    for tok in tracks.split("-"):
        if tok.lstrip("-").isdigit():
            p = int(tok)
            out.add(GM_FAMILIES[p // 8] if 0 <= p < 128 else "other")
    return frozenset(out)


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "  n/a"


def quantiles(xs, qs=(0.1, 0.5, 0.9, 0.99)):
    xs = sorted(xs)
    return {q: xs[min(len(xs) - 1, int(q * len(xs)))] for q in qs} if xs else {}


def average_precision(scores, ys):
    order = sorted(range(len(ys)), key=lambda i: -scores[i])
    hits, total = 0, 0.0
    for rank, i in enumerate(order, 1):
        if ys[i]:
            hits += 1
            total += hits / rank
    return total / hits if hits else float("nan")


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("subset:all_valid") is None:
                continue
            rows.append({
                "genres": labels(r["genres"]),
                "has_tags": r["tags"] not in ("NA", ""),
                "fam": families(r["tracks"]),
                "programs": r["tracks"],
                "n_tracks": int(float(r["n_tracks"] or 0)),
                "n_tokens": int(float(r["n_tokens"] or 0)),
                "bars": int(float(r["song_length.bars"] or 0)),
                "n_notes": int(float(r["n_notes"] or 0)),
                "g_path": r["best_path"],
                "g_arr": r["best_arrangement"],
                "g_uarr": r["best_unique_arrangement"],
                "rated": is_true(r["subset:rated"]),
                "dedup": is_true(r["subset:deduplicated"]),
                "no_conflict": is_true(r["subset:no_license_conflict"]),
                "valid": is_true(r["subset:all_valid"]),
            })
    return rows


def report_subset(name, rows):
    n = len(rows)
    print(f"\n{'=' * 78}\nSUBSET: {name}   (N = {n})\n{'=' * 78}")
    if not n:
        return
    lab = [r for r in rows if r["genres"]]
    print(f"scores with >=1 genre label : {len(lab):7d}  ({pct(len(lab), n)})")
    print(f"scores with free-text tags  : {sum(r['has_tags'] for r in rows):7d}  "
          f"({pct(sum(r['has_tags'] for r in rows), n)})")
    multi = sum(len(r["genres"]) > 1 for r in lab)
    print(f"genre-labelled scores with >1 genre: {multi} ({pct(multi, len(lab))})")

    gc = collections.Counter(g for r in lab for g in r["genres"])
    print("\nGenre label counts (multi-label; share of genre-labelled scores):")
    for g, c in gc.most_common():
        print(f"  {g:18s} {c:7d}  {pct(c, len(lab))}")
    for th in (1000, 500, 200, 100):
        print(f"  genres with >= {th:4d} scores: {sum(c >= th for c in gc.values())}")

    fc = collections.Counter(f for r in rows for f in r["fam"])
    print("\nInstrument-family prevalence from MIDI programs (share of all scores):")
    for f, c in fc.most_common():
        print(f"  {f:18s} {c:7d}  {pct(c, n)}")
    piano_only = sum(r["fam"] == frozenset({"piano"}) for r in rows)
    all_prog0 = sum(set(r["programs"].split("-")) == {"0"} for r in rows)
    single_fam = sum(len(r["fam"]) == 1 for r in rows)
    print(f"  piano-family only          : {piano_only} ({pct(piano_only, n)})")
    print(f"  every track is program 0   : {all_prog0} ({pct(all_prog0, n)})"
          "   <- program 0 is also the default when no instrument was set")
    print(f"  exactly one family         : {single_fam} ({pct(single_fam, n)})")
    print(f"  two or more families       : {n - single_fam} ({pct(n - single_fam, n)})")

    tc = collections.Counter(min(r["n_tracks"], 6) for r in rows)
    print("\nNumber of tracks:")
    for k in sorted(tc):
        print(f"  {str(k) if k < 6 else '6+':>3s} tracks {tc[k]:7d}  {pct(tc[k], n)}")

    print("\nLeakage groups among genre-labelled scores (unique group ids):")
    for key, desc in (("g_path", "best_path"), ("g_arr", "best_arrangement"),
                      ("g_uarr", "best_unique_arrangement")):
        sizes = collections.Counter(r[key] for r in lab)
        big = sorted(sizes.values(), reverse=True)[:5]
        print(f"  {desc:26s} groups={len(sizes):7d}  largest={big}")

    if lab:
        print("\nLength of genre-labelled scores (10% / 50% / 90% / 99%):")
        for k in ("n_tokens", "n_notes", "bars"):
            q = quantiles([r[k] for r in lab])
            print(f"  {k:9s} " + "  ".join(f"{int(v):7d}" for v in q.values()))


def instrument_only_genre_baseline(rows, min_support=200, seed=0):
    """How well does instrumentation alone predict genre?

    Predictor: P(genre | family set, n_tracks bucket) estimated on a group-wise
    80% train split, evaluated by average precision on the remaining 20%.
    The 'prior' column is the AP of a constant predictor (= test prevalence).
    """
    lab = [r for r in rows if r["genres"]]
    groups = sorted({r["g_arr"] for r in lab})
    random.Random(seed).shuffle(groups)
    test_groups = set(groups[: len(groups) // 5])
    train = [r for r in lab if r["g_arr"] not in test_groups]
    test = [r for r in lab if r["g_arr"] in test_groups]
    gc = collections.Counter(g for r in lab for g in r["genres"])
    genres = [g for g, c in gc.most_common() if c >= min_support]

    def key(r):
        return (r["fam"], min(r["n_tracks"], 5))

    tot = collections.Counter(key(r) for r in train)
    print(f"\n{'=' * 78}\nINSTRUMENT-ONLY GENRE BASELINE "
          f"(train={len(train)}, test={len(test)}, split by best_arrangement)\n{'=' * 78}")
    print(f"  {'genre':18s} {'test n':>7s} {'prior AP':>9s} {'instr-only AP':>14s}")
    aps, priors = [], []
    for g in genres:
        pos = collections.Counter(key(r) for r in train if g in r["genres"])
        prior = sum(g in r["genres"] for r in train) / len(train)
        # add-5 smoothing towards the prior so unseen keys fall back to it
        scores = [(pos[key(r)] + 5 * prior) / (tot[key(r)] + 5) for r in test]
        ys = [g in r["genres"] for r in test]
        ap = average_precision(scores, ys)
        base = sum(ys) / len(ys)
        aps.append(ap)
        priors.append(base)
        print(f"  {g:18s} {sum(ys):7d} {base:9.3f} {ap:14.3f}")
    if aps:
        print(f"  {'MACRO':18s} {'':7s} {sum(priors) / len(priors):9.3f} "
              f"{sum(aps) / len(aps):14.3f}")


def main():
    rows = load(sys.argv[1])
    print(f"Loaded {len(rows)} rows from {sys.argv[1]}")
    for flag in ("rated", "dedup", "no_conflict", "valid"):
        c = sum(r[flag] for r in rows)
        print(f"  subset flag {flag:12s}: {c:7d}  ({pct(c, len(rows))})")

    clean = [r for r in rows if r["no_conflict"] and r["valid"]]
    clean_dedup = [r for r in clean if r["dedup"]]
    report_subset("all", rows)
    report_subset("no_license_conflict AND all_valid", clean)
    report_subset("no_license_conflict AND all_valid AND deduplicated", clean_dedup)
    report_subset("... AND rated", [r for r in clean_dedup if r["rated"]])
    report_subset("... AND >= 2 instrument families (multi-instrument)",
                  [r for r in clean_dedup if len(r["fam"]) >= 2])
    instrument_only_genre_baseline(clean_dedup)


if __name__ == "__main__":
    main()
