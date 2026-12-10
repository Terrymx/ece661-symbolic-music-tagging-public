"""CPU check of the folds that train_neural.py --fold uses (seventh round for the report).

Usage (on the server, from the project root; no GPU):
    python -I code_v18/check_folds.py data/processed

Checks, and stops at the first one that fails:
  1. --fold 0 gives the stored split, score by score;
  2. the eight folds and the scores that are always trained on cover every score once, and no
     work group is in two of them;
  3. in every rotation, the test fold and the validation fold have positives for all 10 genres
     and all 12 instrument families.
Prints the fold sizes, for every rotation the sizes of the three parts with their genre-labelled
scores and the smallest number of positives per tag, and the md5 of the fold array. The last
line is "FOLDS OK" if everything holds. No model is involved.
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_neural import N_FOLDS, Data, fold_ids  # noqa: E402


def main():
    d = np.load(os.path.join(sys.argv[1], "b0_dataset.npz"), allow_pickle=True)
    split, group = d["split"], d["group"]
    fold = fold_ids(split, group)
    assert np.array_equal(fold, fold_ids(split.copy(), group.copy())), "fold_ids is not deterministic"

    data = Data.__new__(Data)                      # the method under test, without loading the tokens
    data.split, data.group = split.copy(), group
    data.use_fold(0)
    assert np.array_equal(data.split, split) and data.split.dtype == split.dtype, "--fold 0 is not the stored split"
    print("1. --fold 0 equals the stored split: True")

    sizes = {f: int((fold == f).sum()) for f in range(-1, N_FOLDS)}
    assert sum(sizes.values()) == len(split) and set(np.unique(fold)) == set(range(-1, N_FOLDS))
    assert np.array_equal(fold == 0, split == 2) and np.array_equal(fold == 1, split == 1)
    uniq, inv = np.unique(group, return_inverse=True)
    lo, hi = np.full(len(uniq), 99), np.full(len(uniq), -99)
    np.minimum.at(lo, inv, fold)
    np.maximum.at(hi, inv, fold)
    assert (lo == hi).all(), "a work group is in two folds"
    print(f"2. {len(split)} scores, {len(uniq)} work groups, none in two folds; always trained on: {sizes[-1]}; "
          f"folds 0-{N_FOLDS - 1}: {[sizes[f] for f in range(N_FOLDS)]}")
    print("   work groups per fold:", [int(len(np.unique(inv[fold == f]))) for f in range(N_FOLDS)])

    gm = d["genre_mask"].astype(bool)
    Yg, Yi = d["Y_genre"], d["Y_inst"]
    print("3. rotation: train / validation / test scores (genre-labelled); smallest number of positives of a tag "
          "in validation and test: genre top 5, genre all 10, instruments")
    for r in range(N_FOLDS):
        data.split = split.copy()
        data.use_fold(r)
        s = data.split
        parts = [s == 0, s == 1, s == 2]
        assert parts[2].sum() == sizes[r] and parts[1].sum() == sizes[(r + 1) % N_FOLDS]
        mins = []
        for m in parts[1:]:
            g, i = Yg[m & gm].sum(0), Yi[m].sum(0)
            assert g.min() > 0 and i.min() > 0, f"rotation {r}: a tag without positives"
            mins.append(f"{int(g[:5].min())}, {int(g.min())}, {int(i.min())}")
        print(f"   {r}: " + " / ".join(f"{int(m.sum())} ({int((m & gm).sum())})" for m in parts) +
              f"; validation {mins[0]}; test {mins[1]}")
    print("md5 of the fold array:", hashlib.md5(fold.tobytes()).hexdigest())
    print("FOLDS OK")


if __name__ == "__main__":
    main()
