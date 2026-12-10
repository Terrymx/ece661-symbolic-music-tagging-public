"""Bar index of every note token (for the bar-level pooling of model b4).

Usage (on the server):
    python -I code_v4/build_bars.py data/processed data/pdmx_mid --workers 16

Writes data/processed/token_bars.npy: one uint16 per row of tokens.npy, the index of the
bar the note starts in. Notes are read and ordered exactly as in build_tokens.py, and the
script checks every score against the stored tokens, so the two files cannot drift apart.

Bars are counted from the time signatures of the MIDI file: a bar lasts
4 * numerator / denominator quarter notes, and every time-signature change starts a new
bar. No time signature = 4/4. A pickup bar that the file does not mark with its own
time signature is not detected, so bar lines can be shifted in such scores.
"""
import argparse
import multiprocessing as mp
import os

import numpy as np
import symusic

GRID = 12  # steps per quarter note, as in build_tokens.py


def bars(args):
    i, path, max_notes = args
    s = symusic.Score(path)
    step = s.ticks_per_quarter / GRID
    t, p, k = [], [], []
    for ti, tr in enumerate(tr for tr in s.tracks if len(tr.notes)):
        n = len(tr.notes)
        t.append(np.fromiter((x.time for x in tr.notes), dtype=np.int64, count=n))
        p.append(np.fromiter((x.pitch for x in tr.notes), dtype=np.int64, count=n))
        k.append(np.full(n, min(ti, 15), dtype=np.int64))
    t, p, k = (np.concatenate(a) for a in (t, p, k))
    on = np.rint(t / step).astype(np.int64)
    order = np.lexsort((p, k, on))[:max_notes]
    on, p, k = on[order], p[order], k[order]

    # time signatures on the same 1/12-quarter grid; the first one applies from the start
    ts = sorted((int(round(x.time / step)), int(x.numerator), int(x.denominator)) for x in s.time_signatures)
    ts = [(a, n, d) for a, n, d in ts if n > 0 and d > 0] or [(0, 4, 4)]
    start = np.array([min(a, 0) if j == 0 else a for j, (a, _, _) in enumerate(ts)], dtype=np.int64)
    start[0] = min(start[0], int(on.min()), 0)
    length = np.array([GRID * 4 * n / d for _, n, d in ts])
    before = np.zeros(len(ts), dtype=np.int64)          # bars completed before each time signature
    for j in range(1, len(ts)):
        before[j] = before[j - 1] + int(np.ceil((start[j] - start[j - 1]) / length[j - 1] - 1e-6))
    seg = np.searchsorted(start, on, side="right") - 1
    bar = before[seg] + np.floor((on - start[seg]) / length[seg] + 1e-6).astype(np.int64)
    check = np.stack([on % GRID, np.clip(p, 0, 127), k], 1).astype(np.uint8)
    return i, np.clip(bar, 0, 65535).astype(np.uint16), check, len(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("mid_root")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-notes", type=int, default=4096)
    a = ap.parse_args()

    paths = np.load(os.path.join(a.data_dir, "b0_dataset.npz"))["path"]
    tok = np.load(os.path.join(a.data_dir, "tokens.npy"), mmap_mode="r")
    off = np.load(os.path.join(a.data_dir, "token_offsets.npy"))
    jobs = [(i, os.path.join(a.mid_root, "mid", str(p)[len("./data/"):-len(".json")] + ".mid"), a.max_notes)
            for i, p in enumerate(paths)]
    out = np.zeros(len(tok), dtype=np.uint16)
    n_ts = np.zeros(len(jobs), dtype=np.int64)
    with mp.Pool(a.workers) as pool:
        for i, bar, check, k in pool.imap_unordered(bars, jobs, chunksize=256):
            ref = tok[off[i]: off[i + 1]]
            assert len(bar) == len(ref) and np.array_equal(check, ref[:, [1, 2, 4]]), f"score {i} does not match tokens.npy"
            assert np.all(np.diff(bar.astype(np.int64)) >= 0), f"score {i}: bars not monotone"
            out[off[i]: off[i + 1]], n_ts[i] = bar, k
    np.save(os.path.join(a.data_dir, "token_bars.npy"), out)

    n_bars = np.array([int(out[off[i + 1] - 1]) + 1 for i in range(len(jobs))])
    win = np.array([int(out[min(off[i] + 1023, off[i + 1] - 1)]) - int(out[off[i]]) + 1 for i in range(len(jobs))])
    notes = np.diff(off) / n_bars
    q = [10, 50, 90, 99]
    print(f"scores {len(jobs)}  notes {len(out)}  all scores match tokens.npy")
    print(f"bars per stored score, {q}%: {np.percentile(n_bars, q)}  max {n_bars.max()}")
    print(f"bars in the first 1024-note window, {q}%: {np.percentile(win, q)}  max {win.max()}")
    print(f"notes per bar, {q}%: {np.round(np.percentile(notes, q), 1)}")
    print(f"scores with more than one time signature: {100 * (n_ts > 1).mean():.1f}%")


if __name__ == "__main__":
    main()
