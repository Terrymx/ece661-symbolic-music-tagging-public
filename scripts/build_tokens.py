"""Turn every score of the B0 dataset into a note sequence for the neural models.

Usage (on the server):
    python -I code/build_tokens.py data/processed data/pdmx_mid --workers 16

One token per note, five integer fields (all fit in uint8):
    0 delta   onset distance to the previous note, in 1/12 quarter notes, clipped to 0..95
    1 sub     onset position inside the quarter note, 0..11
    2 pitch   MIDI pitch 0..127
    3 dur     duration in 1/12 quarter notes, clipped to 1..96, stored as 0..95
    4 track   index of the (anonymous) part the note belongs to, clipped to 0..15

Notes are ordered by (onset, track, pitch). Only the first --max-notes notes of a
score are stored. A second file, token_globals.npy, holds eight score-level values
per score (tempo, time signature, key signature and how often each changes). Programs, percussion flags and track names are never read, and
the order of rows/splits/labels is exactly that of b0_dataset.npz.
"""
import argparse
import multiprocessing as mp
import os

import numpy as np
import symusic

GRID = 12  # steps per quarter note


TEMPO_EDGES = np.array([40, 50, 60, 66, 72, 80, 88, 96, 104, 112, 120, 132, 144, 160, 180, 208])
DENOMINATORS = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}


def score_globals(s):
    """Eight score-level context values (the notation-level features B0 also uses).

    tempo bucket (17), number of tempo marks (6), time-signature numerator (17) and
    denominator (7), number of time signatures (6), key in fifths (15), mode (2),
    number of key signatures (6). Defaults match B0: 120 bpm, 4/4, C major.
    """
    qpm = float(s.tempos[0].qpm) if len(s.tempos) else 120.0
    num = s.time_signatures[0].numerator if len(s.time_signatures) else 4
    den = s.time_signatures[0].denominator if len(s.time_signatures) else 4
    key = int(s.key_signatures[0].key) if len(s.key_signatures) else 0
    mode = int(getattr(s.key_signatures[0], "tonality", 0)) if len(s.key_signatures) else 0
    return [int(np.searchsorted(TEMPO_EDGES, qpm, side="right")), min(len(s.tempos), 5),
            int(np.clip(num, 0, 16)), DENOMINATORS.get(int(den), 6), min(len(s.time_signatures), 5),
            int(np.clip(key, -7, 7)) + 7, int(mode == 1), min(len(s.key_signatures), 5)]


def tokens(args):
    i, path, max_notes = args
    s = symusic.Score(path)
    if max_notes == 0:          # --globals-only
        return i, None, score_globals(s)
    step = s.ticks_per_quarter / GRID
    t, d, p, k = [], [], [], []
    tracks = [tr for tr in s.tracks if len(tr.notes)]
    for ti, tr in enumerate(tracks):
        n = len(tr.notes)
        t.append(np.fromiter((x.time for x in tr.notes), dtype=np.int64, count=n))
        d.append(np.fromiter((x.duration for x in tr.notes), dtype=np.int64, count=n))
        p.append(np.fromiter((x.pitch for x in tr.notes), dtype=np.int64, count=n))
        k.append(np.full(n, min(ti, 15), dtype=np.int64))
    t, d, p, k = (np.concatenate(a) for a in (t, d, p, k))
    on = np.rint(t / step).astype(np.int64)
    order = np.lexsort((p, k, on))[:max_notes]
    on, d, p, k = on[order], d[order], p[order], k[order]
    delta = np.clip(np.diff(on, prepend=on[0]), 0, 95)
    dur = np.clip(np.rint(d / step).astype(np.int64), 1, 96) - 1
    out = np.stack([delta, on % GRID, np.clip(p, 0, 127), dur, k], 1).astype(np.uint8)
    return i, out, score_globals(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("mid_root")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-notes", type=int, default=4096)
    ap.add_argument("--globals-only", action="store_true",
                    help="write token_globals.npy only and leave the note tokens untouched")
    a = ap.parse_args()

    paths = np.load(os.path.join(a.data_dir, "b0_dataset.npz"))["path"]
    jobs = [(i, os.path.join(a.mid_root, "mid", str(p)[len("./data/"):-len(".json")] + ".mid"),
             0 if a.globals_only else a.max_notes) for i, p in enumerate(paths)]
    seqs = [None] * len(jobs)
    glob = np.zeros((len(jobs), 8), dtype=np.uint8)
    with mp.Pool(a.workers) as pool:
        for i, out, g in pool.imap_unordered(tokens, jobs, chunksize=256):
            seqs[i], glob[i] = out, g
    np.save(os.path.join(a.data_dir, "token_globals.npy"), glob)
    print("score-level tokens:", glob.shape, " per-field max:", glob.max(0),
          " distinct values:", [len(np.unique(glob[:, j])) for j in range(8)])
    if a.globals_only:
        return
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    assert lens.min() > 0
    offsets = np.concatenate([[0], np.cumsum(lens)])
    np.save(os.path.join(a.data_dir, "tokens.npy"), np.concatenate(seqs))
    np.save(os.path.join(a.data_dir, "token_offsets.npy"), offsets)
    q = np.percentile(lens, [10, 50, 90, 99])
    print(f"scores {len(seqs)}  notes {offsets[-1]}  length 10/50/90/99%: {q}")
    for cap in (512, 1024, 2048):
        print(f"  scores fully covered by a {cap}-note window: {100 * (lens <= cap).mean():.1f}%")
    print(f"  scores truncated at {a.max_notes} notes: {100 * (lens == a.max_notes).mean():.1f}%")
    print("  per-field max:", np.concatenate(seqs).max(0))


if __name__ == "__main__":
    main()
