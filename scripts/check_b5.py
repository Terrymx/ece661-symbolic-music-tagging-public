"""CPU checks of the b5 read-outs of train_neural.py (no GPU, no training).

Usage (on the server, from the project root):
    CUDA_VISIBLE_DEVICES= python -I code_v17/check_b5.py data/processed

1. b5 without fusion must be the existing models: for b4 / b4_inst / b4_genre / b1_inst /
   b1_genre and the b5 configuration with the same read-outs, the same torch seed has to give
   the same parameter names and values, and the same outputs on a batch of validation windows.
   Runs of those models can then serve as the corners of the b5 grid.
2. Every fused configuration of the planned round builds, gives finite outputs, starts with
   every gate at 0.5 (so its logits are the mean of the two read-outs' logits), and passes a
   gradient to its gate.
Prints the parameter count of every configuration; the last line is "B5 CHECKS PASSED".
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import train_neural as tn

BASE = dict(d=256, layers=6, heads=4, drop=0.1, max_len=1024, no_globals=False, shared_layers=0)


def build(model, **kw):
    torch.manual_seed(0)
    return tn.build_model({**BASE, "model": model, **kw}, N_TAGS)


def main():
    global N_TAGS
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    a = ap.parse_args()
    data = tn.Data(a.data, BASE["max_len"])
    assert data.bar is not None, "token_bars.npy missing"
    N_TAGS = {t: len(v) for t, v in data.tags.items()}
    va = np.flatnonzero(data.split == 1)
    pick = np.random.default_rng(0).choice(va, 8, replace=False)
    x, pad, g = data.collate([(int(i), 0) for i in pick], False, None, torch.device("cpu"))
    print(f"batch {tuple(x.shape)}, bars in the batch up to {int(x[..., tn.BAR_FIELD].max())}", flush=True)

    same = [("b4", "b5", {}), ("b4_inst", "b5_inst", {"inst_view": "part"}),
            ("b4_genre", "b5_genre", {"genre_view": "bar"}), ("b1_inst", "b5_inst", {"inst_view": "flat"}),
            ("b1_genre", "b5_genre", {"genre_view": "flat"})]
    for old, new, kw in same:
        m1, m2 = build(old).eval(), build(new, **kw).eval()
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert list(s1) == list(s2), f"{old} / {new} {kw}: parameter names differ"
        assert all(torch.equal(s1[k], s2[k]) for k in s1), f"{old} / {new} {kw}: initial values differ"
        with torch.no_grad():
            o1, o2 = m1(x, pad, g), m2(x, pad, g)
        diff = max(float((o1[t] - o2[t]).abs().max()) for t in o1)
        assert diff == 0.0, f"{old} / {new} {kw}: outputs differ by {diff}"
        print(f"same model: {old:9s} = {new} {kw}  ({sum(p.numel() for p in m1.parameters()):,} parameters)", flush=True)

    fused = [("b5_genre", {"genre_view": v}) for v in ("part", "part+bar", "part+part", "bar+bar")] + \
            [("b5_inst", {"inst_view": v}) for v in ("bar", "part+bar")] + \
            [("b5", {"inst_view": "part", "genre_view": v}) for v in ("flat", "part", "part+bar")] + \
            [("b5", {"inst_view": v, "genre_view": "bar"}) for v in ("flat", "bar", "part+bar")] + \
            [("b5", {"inst_view": "part+bar", "genre_view": "part+bar"}),
             ("b5", {"inst_view": "part+bar", "genre_view": "part+bar", "shared_views": True})]
    for name, kw in fused:
        m = build(name, **kw).eval()
        with torch.no_grad():
            out, att = m(x, pad, g, return_attention=True)
        for t, o in out.items():
            assert o.shape == (len(pick), N_TAGS[t]) and torch.isfinite(o).all(), f"{name} {kw}: bad output for {t}"
        for t, gate in m.last_gate.items():
            assert torch.equal(gate, torch.full_like(gate, 0.5)), f"{name} {kw}: gate of {t} does not start at 0.5"
        m.train()
        out = m(x, pad, g)
        sum(o.float().pow(2).mean() for o in out.values()).backward()
        for t, gate in m.gates.items():
            assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0, f"{name} {kw}: no gradient to the gate of {t}"
        fusedt = ", ".join(m.gates) or "none"
        print(f"new ok: {name:8s} {kw}  gates: {fusedt}  ({sum(p.numel() for p in m.parameters()):,} parameters)", flush=True)
    print("B5 CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
