"""CPU check of --genre-keep / --genre-drop (train_neural.py; ninth round, 9i) before any run.

    python -I code_v26/check_attr9i.py          # on the server, from the project root; no GPU

Uses the method the training script uses (Data.restrict_train_columns) and its loss (masked_bce) on the
real labels of fold 2: the training mask loses exactly the columns it should and the evaluation mask
none; the two masks of 9i add up to the full one; the loss is the mean over the cells that are left;
outputs of columns the loss does not cover get a gradient of exactly zero; with the same outputs, the
loss of B3 is the cell-weighted mean of the two restricted losses. Prints CHECK PASSED.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_neural as T  # noqa: E402

data = T.Data("data/processed", 1024)
data.use_fold(2)
tags = data.tags["genre"]
full = data.Mtrain["genre"].copy()
assert (full == data.M["genre"]).all() and set(np.unique(full)) <= {0.0, 1.0}
assert ((full.sum(1) == 0) | (full.sum(1) == len(tags))).all()        # a score has all ten genre cells or none
train = data.split == 0


def pos_weight(mask):     # as in main(): on the train scores a joint model uses
    tr = np.flatnonzero(train & ((data.Mtrain["inst"].sum(1) > 0) | (mask.sum(1) > 0)))
    m, y = mask[tr], data.Y["genre"][tr]
    pos = (y * m).sum(0)
    return torch.tensor(np.clip(np.sqrt((m.sum(0) - pos) / np.maximum(pos, 1)), 1, 10), dtype=torch.float32)


masks, active, weights = {"all": full}, {}, {"all": pos_weight(full)}
for name, keep, drop in (("keep", "classical", ""), ("drop", "", "classical")):
    data.Mtrain["genre"] = full.copy()
    active[name] = data.restrict_train_columns("genre", keep, drop)
    masks[name] = data.Mtrain["genre"].copy()
    weights[name] = pos_weight(masks[name])
    a = active[name]
    assert (data.M["genre"] == full).all(), "the evaluation mask has changed"
    assert (masks[name][:, a] == full[:, a]).all() and (masks[name][:, ~a] == 0).all()
    assert ((masks[name].sum(1) > 0) == (full.sum(1) > 0)).all(), "a score lost all its genre cells"
    assert torch.equal(weights[name][a], weights["all"][a]) and (weights[name][~a] == 1).all()
    print(f"{name}: loss on {[t for t, k in zip(tags, a) if k]}; {int(masks[name][train].sum())} train cells of "
          f"{int(full[train].sum())}; {int((masks[name][train].sum(1) > 0).sum())} train scores with a genre label")
assert [t for t, k in zip(tags, active["keep"]) if k] == ["classical"] and (active["drop"] == ~active["keep"]).all()
assert (masks["keep"] + masks["drop"] == full).all()

g = torch.Generator().manual_seed(0)
rows = torch.from_numpy(np.random.default_rng(0).permutation(np.flatnonzero(train))[:256])
y = torch.from_numpy(data.Y["genre"])[rows]
assert 0 < int((full[rows].sum(1) > 0).sum()) < len(rows)              # labelled and unlabelled scores in the batch
logits = torch.randn(len(rows), len(tags), generator=g, requires_grad=True)
loss, n = {}, {}
for name in masks:
    m = torch.from_numpy(masks[name])[rows]
    loss[name], n[name] = T.masked_bce(logits, y, m, weights[name]), float(m.sum())
    cell = F.binary_cross_entropy_with_logits(logits, y, pos_weight=weights[name], reduction="none")
    assert torch.allclose(loss[name], cell[m > 0].mean(), rtol=1e-6), name
    grad, = torch.autograd.grad(loss[name], logits, retain_graph=True)
    assert (grad[m == 0] == 0).all() and (grad[m > 0] != 0).all(), name
    if name != "all":
        assert (grad[:, ~torch.from_numpy(active[name])] == 0).all(), name
        whole, = torch.autograd.grad(loss["all"], logits, retain_graph=True)   # the same cells in the loss of B3: 1 / n["all"] each
        assert torch.allclose(grad[m > 0] * n[name], whole[m > 0] * n["all"], rtol=1e-5, atol=1e-7), name
mix = (n["keep"] * loss["keep"] + n["drop"] * loss["drop"]) / n["all"]
assert torch.allclose(mix, loss["all"], rtol=1e-6) and abs(n["keep"] / n["all"] - 0.1) < 1e-9
print(f"batch of {len(rows)} train scores: loss of B3 {float(loss['all']):.6f} = 0.1 x classical only {float(loss['keep']):.6f} "
      f"+ 0.9 x without classical {float(loss['drop']):.6f}")

ap = T.per_tag_ap(data.Y["genre"][data.split == 1], data.M["genre"][data.split == 1],
                  np.random.default_rng(1).random((int((data.split == 1).sum()), len(tags))))
assert np.isclose(np.nanmean(ap[active["keep"]]), ap[0]) and np.isclose(np.nanmean(ap[active["drop"]]), np.nanmean(ap[1:]))
print("CHECK PASSED")
