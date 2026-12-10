"""Instrument family of every part of every score, for analysis only (ninth round, 9e and 9f).

The models never see this. It is read from the MIDI header by the rule the labels use
(build_b0_dataset.label_info): "drums" for a percussion track, else the General MIDI family of the
program. Part k of a score is its k-th track that has notes, as in build_tokens.py; tracks from the
16th on share part 15.

Usage (on the server, from the project root; CPU):
    python -I code_v24/part_families.py data/processed data/pdmx_mid runs/diagnostics/attr9/part_families.npz --workers 16

Writes
    family  int8 [scores, 16]   index into the instrument tags of b0_meta.json; -1: no such part, a
                                family that is not a tag, a program-0 track whose name is neither
                                piano nor generic (the default program, not evidence of a piano), or
                                part 15 holding tracks of different families
    share   float32 [scores, 12] share of the stored notes of a score that belong to parts of each tag
Checks, printed: the note count of every part against the stored tokens (scores that were not
truncated), and the set of families of a score against its instrument labels.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import symusic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add it
import build_b0_dataset as b0  # noqa: E402

TAGS = None


def work(args):
    i, path = args
    s = symusic.Score(path)
    fam, cnt, raw = np.full(16, -1, dtype=np.int8), np.zeros(16, dtype=np.int64), set()
    mixed = False
    for ti, tr in enumerate(t for t in s.tracks if len(t.notes)):
        name = tr.name.replace("\x00", "").strip().lower()
        f = "drums" if tr.is_drum else (b0.GM_FAMILIES[tr.program // 8] if 0 <= tr.program < 128 else "sfx")
        raw.add(f)
        k = TAGS.index(f) if f in TAGS else -1
        if f == "piano" and tr.program == 0 and not (b0.PIANO_NAME.search(name) or b0.GENERIC_NAME.match(name)):
            k = -1
        p = min(ti, 15)
        if cnt[p] and fam[p] != k:
            mixed = True
        fam[p] = k
        cnt[p] += len(tr.notes)
    if mixed:
        fam[15] = -1
    return i, fam, cnt, sorted(raw)


def init(tags):
    global TAGS
    TAGS = tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("mid_root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    d = np.load(os.path.join(a.data_dir, "b0_dataset.npz"))
    tags = json.load(open(os.path.join(a.data_dir, "b0_meta.json"), encoding="utf-8"))["instruments"]
    tok = np.load(os.path.join(a.data_dir, "tokens.npy"), mmap_mode="r")
    off = np.load(os.path.join(a.data_dir, "token_offsets.npy"))
    n = len(d["path"])
    jobs = [(i, os.path.join(a.mid_root, "mid", str(p)[len("./data/"):-len(".json")] + ".mid")) for i, p in enumerate(d["path"])]
    family = np.full((n, 16), -1, dtype=np.int8)
    share = np.zeros((n, len(tags)), dtype=np.float32)
    bad_count = bad_label = checked = 0
    with mp.Pool(a.workers, initializer=init, initargs=(tags,)) as pool:
        for i, fam, cnt, raw in pool.imap_unordered(work, jobs, chunksize=256):
            family[i] = fam
            stored = np.bincount(np.asarray(tok[off[i]: off[i + 1], 4]), minlength=16)
            if off[i + 1] - off[i] < 4096:                      # not truncated: every note is stored
                checked += 1
                bad_count += int(not np.array_equal(stored, cnt))
            for k in range(16):
                if fam[k] >= 0:
                    share[i, fam[k]] += stored[k]
            share[i] /= max(int(stored.sum()), 1)
            labels = {t for t, y in zip(tags, d["Y_inst"][i]) if y}
            bad_label += int({f for f in raw if f in tags} != labels)
    np.savez_compressed(a.out, family=family, share=share)
    known = (family >= 0).sum()
    print(f"scores {n}; parts with a tag family {known}; scores whose part note counts were checked {checked}, "
          f"differing {bad_count}; scores whose set of families differs from the labels {bad_label}")
    print("parts per tag:", dict(zip(tags, np.bincount(family[family >= 0], minlength=len(tags)).tolist())))
    print("DONE")


if __name__ == "__main__":
    main()
