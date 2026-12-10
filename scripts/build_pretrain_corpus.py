"""Note sequences of the unlabelled PDMX scores used for self-supervised pretraining.

Usage (on the server):
    python -I code_v3/build_pretrain_corpus.py data/pdmx_metadata/PDMX.csv data/pdmx_mid \
        data/processed data/pretrain --workers 32

Corpus: every PDMX score in `no_license_conflict AND all_valid` (deduplicated or not;
labels are never read, so the label-quality filters of the tagging dataset do not apply).

Leakage rule: a score is left out if it IS a validation/test score of the tagging
dataset, shares a PDMX `best_path` with one, or has the same normalised song name as
one. This is the criterion the tagging split itself uses, applied to the whole of PDMX.

Tokens and score-level fields are exactly those of build_tokens.py. Output files in
<out_dir>: tokens.npy, token_offsets.npy, token_globals.npy, paths.txt, meta.json.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from build_tokens import tokens

csv.field_size_limit(10**9)


def norm_title(song):
    """Same normalisation as build_b0_dataset.py --merge-titles; '' = no usable title."""
    title = re.sub(r"[^0-9a-zÀ-￿]+", " ", song.lower()).strip()
    return title if len(title) >= 3 and title != "na" else ""


def safe_tokens(job):
    try:
        return tokens(job)
    except Exception:           # unreadable file or a score without notes
        return job[0], None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("mid_root")
    ap.add_argument("data_dir", help="folder with b0_dataset.npz (defines validation and test)")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-notes", type=int, default=4096)
    ap.add_argument("--min-notes", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N candidates")
    a = ap.parse_args()

    d = np.load(os.path.join(a.data_dir, "b0_dataset.npz"))
    held_out = {str(p) for p, s in zip(d["path"], d["split"]) if s > 0}
    labelled_train = {str(p) for p, s in zip(d["path"], d["split"]) if s == 0}

    with open(a.csv, newline="", encoding="utf-8", errors="replace") as f:
        rows = [{k: r[k] for k in ("path", "mid", "best_path", "song_name",
                                   "subset:no_license_conflict", "subset:all_valid")}
                for r in csv.DictReader(f)]
    found = [r for r in rows if r["path"] in held_out]
    assert len(found) == len(held_out), (len(found), len(held_out))
    ho_best = {r["best_path"] for r in found}
    ho_title = {norm_title(r["song_name"]) for r in found} - {""}

    count = {"pdmx_rows": len(rows), "held_out_scores": len(held_out), "candidates": 0,
             "excluded_is_held_out": 0, "excluded_same_best_path": 0, "excluded_same_title": 0}
    keep = []
    for r in rows:
        if r["subset:no_license_conflict"] != "True" or r["subset:all_valid"] != "True":
            continue
        count["candidates"] += 1
        if r["path"] in held_out:
            count["excluded_is_held_out"] += 1
        elif r["best_path"] in ho_best:
            count["excluded_same_best_path"] += 1
        elif norm_title(r["song_name"]) in ho_title:
            count["excluded_same_title"] += 1
        else:
            keep.append(r)
    if a.limit:
        keep = keep[: a.limit]

    jobs = [(i, os.path.join(a.mid_root, r["mid"][2:]), a.max_notes) for i, r in enumerate(keep)]
    seqs, glob = [None] * len(jobs), np.zeros((len(jobs), 8), dtype=np.uint8)
    with mp.Pool(a.workers) as pool:
        for i, out, g in pool.imap_unordered(safe_tokens, jobs, chunksize=256):
            if out is not None and len(out) >= a.min_notes:
                seqs[i], glob[i] = out, g
    ok = [i for i, s in enumerate(seqs) if s is not None]
    count["dropped_unreadable_or_short"] = len(seqs) - len(ok)
    count["kept"] = len(ok)
    count["kept_also_in_labelled_train"] = sum(keep[i]["path"] in labelled_train for i in ok)
    lens = np.array([len(seqs[i]) for i in ok], dtype=np.int64)
    count["notes"] = int(lens.sum())

    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, "tokens.npy"), np.concatenate([seqs[i] for i in ok]))
    np.save(os.path.join(a.out_dir, "token_offsets.npy"), np.concatenate([[0], np.cumsum(lens)]))
    np.save(os.path.join(a.out_dir, "token_globals.npy"), glob[ok])
    with open(os.path.join(a.out_dir, "paths.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(keep[i]["path"] for i in ok) + "\n")
    with open(os.path.join(a.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(count, f, indent=1)
    for k, v in count.items():
        print(f"{k:32s} {v}")
    print("length 10/50/90/99%:", np.percentile(lens, [10, 50, 90, 99]))

    # the leakage rule, checked on what was actually written
    kept = [keep[i] for i in ok]
    assert not {r["path"] for r in kept} & held_out
    assert not {r["best_path"] for r in kept} & ho_best
    assert not {norm_title(r["song_name"]) for r in kept} & ho_title
    print("leakage check passed: no kept score shares a path, best_path or title with validation/test")


if __name__ == "__main__":
    main()
