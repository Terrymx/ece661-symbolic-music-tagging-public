"""Build the tagging dataset used by the B0 feature baseline.

Usage (on the server):
    python -I code/build_b0_dataset.py data/pdmx_metadata/PDMX.csv data/pdmx_mid \
        data/processed --workers 16

What it does
  1. Selects the PDMX subset: no_license_conflict AND all_valid AND deduplicated.
  2. Derives labels.
       genre      : multi-hot over genres with >= --min-genre scores; scores without
                    any genre annotation get genre_mask = 0 (missing, NOT negative).
       instrument : multi-hot over General-MIDI families taken from the MIDI track
                    programs, plus "drums" from the percussion flag.
  3. Splits 80/10/10 by `best_path` group so versions/arrangements of one song never
     straddle train/val/test.
  4. Extracts per-score musical statistics for B0.

Leakage rule: the feature extractor only sees note onsets, durations, pitches,
velocities, the number of (anonymous) tracks, tempo, time and key signatures.
It never reads programs, percussion flags, track names, titles or other metadata.
"""
import argparse
import collections
import csv
import json
import multiprocessing as mp
import os
import random
import re

import numpy as np
import symusic

csv.field_size_limit(10**9)

GM_FAMILIES = [
    "piano", "chromatic_perc", "organ", "guitar", "bass", "strings", "ensemble_voice",
    "brass", "reed", "pipe", "synth_lead", "synth_pad", "synth_fx", "ethnic",
    "percussive", "sfx",
]
PIANO_NAME = re.compile(r"pian|klavier|clavier|keyboard|鋼琴|钢琴|ピアノ|피아노|фортепиано|пианино|zongora")
GENERIC_NAME = re.compile(r"^(|part[_ ]?\d*|p\d+|midi[_ ]?\d*|musicxml part|staff ?\d*|track ?\d*|unnamed.*)$")

FEATURE_NAMES = (
    ["log_n_tracks", "log_n_notes", "log_length_q", "notes_per_q"]
    + ["pitch_min", "pitch_max", "pitch_range", "pitch_mean", "pitch_std",
       "pitch_p05", "pitch_p50", "pitch_p95"]
    + [f"pc_{i}" for i in range(12)] + ["pc_entropy"]
    + ["dur_mean", "dur_std", "dur_median", "dur_lt_0.3", "dur_lt_0.6", "dur_lt_1.2",
       "dur_lt_2.4", "dur_ge_2.4"]
    + ["onset_beat", "onset_half", "onset_quarter", "onset_triplet", "onset_other"]
    + ["chord_mean", "chord_1", "chord_2", "chord_3", "chord_ge4", "log_chord_max"]
    + ["trk_pitch_mean_min", "trk_pitch_mean_avg", "trk_pitch_mean_max",
       "trk_range_min", "trk_range_avg", "trk_range_max",
       "trk_mono_avg", "trk_mono_min", "trk_share_max",
       "trk_interval_abs", "trk_step", "trk_leap", "trk_repeat"]
    + ["tempo_qpm", "log_n_tempo"]
    + ["ts_num", "ts_den", "ts_compound", "log_n_ts"]
    + ["key_fifths", "key_minor", "log_n_key"]
    + ["vel_mean", "vel_std"]
)


def track_arrays(track):
    notes = track.notes
    n = len(notes)
    t = np.fromiter((x.time for x in notes), dtype=np.int64, count=n)
    d = np.fromiter((x.duration for x in notes), dtype=np.int64, count=n)
    p = np.fromiter((x.pitch for x in notes), dtype=np.int64, count=n)
    v = np.fromiter((x.velocity for x in notes), dtype=np.int64, count=n)
    return t, d, p, v


def featurize(score):
    """68 statistics from anonymous note content. Returns None for empty scores."""
    tpq = float(score.ticks_per_quarter)
    per_track = [track_arrays(t) for t in score.tracks if len(t.notes)]
    if not per_track:
        return None
    T = np.concatenate([a[0] for a in per_track])
    D = np.concatenate([a[1] for a in per_track]) / tpq
    P = np.concatenate([a[2] for a in per_track]).astype(np.float64)
    V = np.concatenate([a[3] for a in per_track]).astype(np.float64)
    n = len(T)
    Tq = T / tpq
    length_q = max(float((Tq + D).max() - Tq.min()), 1.0)

    f = [np.log1p(len(per_track)), np.log1p(n), np.log1p(length_q), n / length_q]
    f += [P.min(), P.max(), P.max() - P.min(), P.mean(), P.std(),
          *np.percentile(P, [5, 50, 95])]
    pc = np.bincount(P.astype(np.int64) % 12, minlength=12) / n
    f += list(pc) + [float(-(pc[pc > 0] * np.log(pc[pc > 0])).sum())]
    Dc = np.clip(D, 0, 16)
    f += [Dc.mean(), Dc.std(), float(np.median(Dc)),
          float((D < 0.3).mean()), float(((D >= 0.3) & (D < 0.6)).mean()),
          float(((D >= 0.6) & (D < 1.2)).mean()), float(((D >= 1.2) & (D < 2.4)).mean()),
          float((D >= 2.4).mean())]
    frac = Tq % 1.0
    near = lambda x: np.abs(frac - x) < 0.02
    beat = near(0.0) | near(1.0)
    half = near(0.5)
    quarter = near(0.25) | near(0.75)
    trip = near(1 / 3) | near(2 / 3)
    f += [float(beat.mean()), float(half.mean()), float(quarter.mean()), float(trip.mean()),
          float((~(beat | half | quarter | trip)).mean())]
    _, cnt = np.unique(T, return_counts=True)
    f += [cnt.mean(), float((cnt == 1).mean()), float((cnt == 2).mean()),
          float((cnt == 3).mean()), float((cnt >= 4).mean()), np.log1p(cnt.max())]

    pm, rg, mono, share, ia, st, lp, rp = [], [], [], [], [], [], [], []
    for t, _, p, _ in per_track:
        pm.append(p.mean())
        rg.append(p.max() - p.min())
        share.append(len(t) / n)
        order = np.lexsort((p, t))
        ts, ps = t[order], p[order]
        last = np.r_[ts[1:] != ts[:-1], True]          # highest pitch at each onset
        mono.append(float(last.sum() / len(ts)))        # onsets per note: 1.0 = monophonic
        top = ps[last]
        if len(top) > 1:
            iv = np.abs(np.diff(top))
            ia.append(iv.mean()); st.append(float(((iv > 0) & (iv <= 2)).mean()))
            lp.append(float((iv > 7).mean())); rp.append(float((iv == 0).mean()))
    avg = lambda xs: float(np.mean(xs)) if xs else 0.0
    f += [min(pm), avg(pm), max(pm), min(rg), avg(rg), max(rg), avg(mono), min(mono),
          max(share), avg(ia), avg(st), avg(lp), avg(rp)]

    tempos = score.tempos
    f += [float(tempos[0].qpm) if len(tempos) else 120.0, np.log1p(len(tempos))]
    tss = score.time_signatures
    num = tss[0].numerator if len(tss) else 4
    den = tss[0].denominator if len(tss) else 4
    f += [num, den, float(num in (6, 9, 12)), np.log1p(len(tss))]
    kss = score.key_signatures
    f += [float(kss[0].key) if len(kss) else 0.0,
          float(getattr(kss[0], "tonality", 0)) if len(kss) else 0.0, np.log1p(len(kss))]
    f += [V.mean(), V.std()]
    return np.asarray(f, dtype=np.float32)


def label_info(score):
    """Instrument evidence from the MIDI header. Used for LABELS ONLY."""
    fams, has_drum = set(), False
    p0 = {"piano": 0, "generic": 0, "other": 0}
    other_names, drum_names = [], []
    for t in score.tracks:
        if not len(t.notes):
            continue
        name = t.name.replace("\x00", "").strip().lower()
        if t.is_drum:
            has_drum = True
            drum_names.append(name[:30])
            continue
        fams.add(GM_FAMILIES[t.program // 8] if 0 <= t.program < 128 else "sfx")
        if t.program == 0:
            if PIANO_NAME.search(name):
                p0["piano"] += 1
            elif GENERIC_NAME.match(name):
                p0["generic"] += 1
            else:
                p0["other"] += 1
                other_names.append(name[:30])
    explicit_piano = any((not t.is_drum) and 1 <= t.program <= 7 and len(t.notes)
                         for t in score.tracks)
    if "piano" not in fams:
        status = "absent"
    elif p0["piano"] or explicit_piano:
        status = "confirmed"          # a track is actually named piano
    elif p0["other"]:
        status = "contradicted"       # program 0, but the track is named something else
    else:
        status = "unverified"         # program 0 with an empty/generic name
    return sorted(fams), has_drum, status, other_names, drum_names


def work(args):
    idx, path = args
    try:
        score = symusic.Score(path)
        feat = featurize(score)
        if feat is None or not np.all(np.isfinite(feat)):
            return idx, None, None
        return idx, feat, label_info(score)
    except Exception:
        return idx, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("mid_root")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-genre", type=int, default=200)
    ap.add_argument("--min-inst", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-doubtful-piano", action="store_true")
    ap.add_argument("--min-bars", type=int, default=0)
    ap.add_argument("--merge-titles", action="store_true",
                    help="also put scores with an identical normalised song name in one split group")
    a = ap.parse_args()

    rows, n_short = [], 0
    with open(a.csv, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if (r["subset:no_license_conflict"] == "True" and r["subset:all_valid"] == "True"
                    and r["subset:deduplicated"] == "True"):
                if int(float(r["song_length.bars"] or 0)) < a.min_bars:
                    n_short += 1          # fragments, test files, single-bar excerpts
                    continue
                rows.append({"path": r["path"], "mid": r["mid"], "group": r["best_path"],
                             "song": r["song_name"],
                             "genres": [] if r["genres"] in ("NA", "") else r["genres"].split("-")})
    print(f"dropped {n_short} scores shorter than {a.min_bars} bars")
    if a.limit:
        random.Random(a.seed).shuffle(rows)
        rows = rows[: a.limit]
    print(f"subset rows: {len(rows)}")

    jobs = [(i, os.path.join(a.mid_root, r["mid"][2:])) for i, r in enumerate(rows)]
    feats, info = {}, {}
    with mp.Pool(a.workers) as pool:
        for i, feat, li in pool.imap_unordered(work, jobs, chunksize=256):
            if feat is not None:
                feats[i], info[i] = feat, li
    keep = sorted(feats)
    print(f"parsed with notes: {len(keep)}   dropped (unreadable / empty): {len(rows) - len(keep)}")
    rows = [rows[i] for i in keep]
    X = np.stack([feats[i] for i in keep])
    info = [info[i] for i in keep]
    if a.drop_doubtful_piano:
        # program 0 is both "piano" and the default for an unset instrument: keep a score
        # only if it has no program-0 evidence at all or a track that is actually named piano
        ok = [k for k, li in enumerate(info) if li[2] in ("confirmed", "absent")]
        status = collections.Counter(li[2] for li in info)
        print(f"dropping scores with a doubtful piano label: unverified={status['unverified']} "
              f"contradicted={status['contradicted']}  ->  kept {len(ok)} of {len(info)}")
        rows, X, info = [rows[k] for k in ok], X[ok], [info[k] for k in ok]
    N = len(rows)

    # ---- labels ---------------------------------------------------------------
    gc = collections.Counter(g for r in rows for g in r["genres"])
    genres = [g for g, c in gc.most_common() if c >= a.min_genre]
    genre_mask = np.array([bool(r["genres"]) for r in rows])
    Yg = np.array([[g in r["genres"] for g in genres] for r in rows], dtype=np.int8)

    ic = collections.Counter(f for li in info for f in li[0])
    ic["drums"] = sum(li[1] for li in info)
    insts = [f for f, c in ic.most_common() if c >= a.min_inst]
    Yi = np.array([[(f in li[0]) or (f == "drums" and li[1]) for f in insts] for li in info],
                  dtype=np.int8)
    piano_status = np.array([li[2] for li in info])

    # ---- work groups --------------------------------------------------------------
    # PDMX's best_path does not link every arrangement of a song, so scores that share
    # an identical normalised song name are merged into the same group as well
    # (union-find over best_path ids and titles). This is deliberately conservative:
    # unrelated pieces with the same title end up together, which costs nothing.
    if a.merge_titles:
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, r in enumerate(rows):
            parent[find(("row", k))] = find(("path", r["group"]))
            title = re.sub(r"[^0-9a-zÀ-￿]+", " ", r["song"].lower()).strip()
            if len(title) >= 3 and title != "na":
                parent[find(("row", k))] = find(("title", title))
        roots = [find(("row", k)) for k in range(len(rows))]
        ids = {root: f"g{n}" for n, root in enumerate(dict.fromkeys(roots))}
        before = len({r["group"] for r in rows})
        for r, root in zip(rows, roots):
            r["group"] = ids[root]
        sizes = collections.Counter(r["group"] for r in rows)
        example = {}
        for r in rows:
            example.setdefault(r["group"], r["song"][:40])
        print(f"work groups: {before} by best_path -> {len(sizes)} after merging identical titles")
        print("  largest groups:", [(example[g], c) for g, c in sizes.most_common(8)])

    # ---- group split ------------------------------------------------------------
    groups = sorted({r["group"] for r in rows})
    random.Random(a.seed).shuffle(groups)
    n_g = len(groups)
    # Fill test and validation to 10% of the SCORES each with randomly ordered groups;
    # everything else is train. Merging titles chains some works into one very large
    # group; any group above 1% of the data goes to train so it cannot swamp val/test.
    sizes = collections.Counter(r["group"] for r in rows)
    part, filled = {}, {1: 0, 2: 0}
    for g in groups:
        s = 0
        if sizes[g] <= 0.01 * N:
            s = 2 if filled[2] < 0.1 * N else 1 if filled[1] < 0.1 * N else 0
        part[g] = s
        if s:
            filled[s] += sizes[g]
    forced = [c for c in sizes.values() if c > 0.01 * N]
    print(f"groups larger than 1% of the data, forced into train: {forced}")
    split = np.array([part[r["group"]] for r in rows], dtype=np.int8)

    os.makedirs(a.out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(a.out_dir, "b0_dataset.npz"),
        X=X, Y_genre=Yg, genre_mask=genre_mask, Y_inst=Yi, split=split,
        piano_status=piano_status, n_families=np.array([len(li[0]) + li[1] for li in info]),
        path=np.array([r["path"] for r in rows]), group=np.array([r["group"] for r in rows]),
    )
    with open(os.path.join(a.out_dir, "b0_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"genres": genres, "instruments": insts, "features": list(FEATURE_NAMES),
                   "seed": a.seed, "n": N}, f, ensure_ascii=False, indent=1)

    # ---- report -----------------------------------------------------------------
    names = ["train", "val", "test"]
    print(f"\nfeatures: {X.shape[1]} (expected {len(FEATURE_NAMES)})")
    print(f"split groups: {n_g}")
    for s in range(3):
        m = split == s
        print(f"  {names[s]:5s} scores={m.sum():6d}  with genre={int((m & genre_mask).sum()):6d}")
    print(f"\ngenre vocabulary (>= {a.min_genre} scores), counts train/val/test among genre-labelled:")
    for j, g in enumerate(genres):
        print(f"  {g:16s} " + "  ".join(f"{int(Yg[(split == s) & genre_mask, j].sum()):6d}" for s in range(3)))
    out_vocab = int((genre_mask & (Yg.sum(1) == 0)).sum())
    print(f"  genre-labelled scores whose genres are all outside the vocabulary: {out_vocab}")
    print(f"\ninstrument vocabulary (>= {a.min_inst} scores), counts train/val/test and share:")
    for j, f_ in enumerate(insts):
        print(f"  {f_:16s} " + "  ".join(f"{int(Yi[split == s, j].sum()):6d}" for s in range(3))
              + f"   {100 * Yi[:, j].mean():5.1f}%")
    print(f"  scores with >= 2 instrument labels: {int((Yi.sum(1) >= 2).sum())} "
          f"({100 * (Yi.sum(1) >= 2).mean():.1f}%)")
    print("\nhow trustworthy is the 'piano' label? (program 0 is also the default)")
    for k, c in collections.Counter(piano_status.tolist()).most_common():
        print(f"  {k:13s} {c:6d}  {100 * c / N:5.1f}%")
    on = collections.Counter(x for li in info for x in li[3])
    dn = collections.Counter(x for li in info for x in li[4])
    print("  most common non-piano names on program-0 tracks:", on.most_common(25))
    print("  most common names of percussion-flagged tracks:", dn.most_common(20))


if __name__ == "__main__":
    main()
