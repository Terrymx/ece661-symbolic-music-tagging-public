"""Checks of pretrain_views.py before any pretraining is run.

Usage (on the server, from the project root):
    CUDA_VISIBLE_DEVICES="" python -I code_feat1/check_views.py data/pretrain runs/v3_pretrain/pretrain.pt
    CUDA_VISIBLE_DEVICES=<free card> python -I code_feat1/check_views.py data/pretrain runs/v3_pretrain/pretrain.pt --cuda

On the CPU (always):
  1. ViewModel.encode with no score token hidden is Tagger.encode of the checkpoint, bit for bit;
     hiding the score token of some rows changes those rows and no other row.
  2. nt_xent: the positive of row i is row i + B (and back); identical halves give hit rate 1,
     unrelated vectors a loss near log(2B - 1).
  3. collate_views: the two excerpts of a score are the first min(n // 2, L) and the first
     min(n - n // 2, L) notes of its halves (evaluation mode), share no note, and the part indices
     of an excerpt are a relabelling of the original ones (same grouping of the notes).
  4. A checkpoint written as pretrain_views.py writes it loads with train_neural.load_encoder
     (88 tensors) and gives the same encoder states.
  5. The two evaluations of the per-epoch report (pretrain_mlm.evaluate on full first windows,
     evaluate_views on the excerpts) run on a few scores and give finite numbers.
With --cuda in addition: one training step at the largest batch a run can meet
(2 x 64 excerpts of 1024 notes), its peak memory and time.
Prints "ALL CHECKS PASSED" at the end.
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from pretrain_mlm import evaluate
from pretrain_views import ViewModel, collate_views, evaluate_views, load_corpus, nt_xent, step
from train_neural import FIELD_SIZES, GLOBAL_SIZES, TRACK_FIELD, Tagger, load_encoder


def main():
    data_dir, ckpt = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    c = ck["config"]
    model = ViewModel(c["d"], c["layers"], c["heads"], c["drop"], c["max_len"])
    model.mlm.load_state_dict(ck["mlm"])
    model.eval()

    # 1. encode
    B, T = 6, 50
    x = torch.stack([torch.randint(0, n, (B, T)) for n in FIELD_SIZES], -1)
    g = torch.stack([torch.randint(0, n, (B,)) for n in GLOBAL_SIZES], -1)
    pad = torch.zeros(B, T, dtype=torch.bool)
    pad[1, 30:] = True
    pad[4, 10:] = True
    hide = (torch.rand(B, T) < 0.2) & ~pad
    none = torch.zeros(B, dtype=torch.bool)
    with torch.no_grad():
        ref, _ = model.mlm.body.encode(x, pad, g, hide, model.mlm.hide_vec)
        mine, _ = model.encode(x, pad, g, hide, none)
        some = torch.tensor([True, False, False, True, False, False])
        part, _ = model.encode(x, pad, g, hide, some)
    assert torch.equal(ref, mine), float((ref - mine).abs().max())
    assert torch.equal(part[~some], ref[~some])
    assert all(not torch.allclose(part[i], ref[i], atol=1e-3) for i in (0, 3))
    print("1 ok: encode equals Tagger.encode; a hidden score token changes its own row only")

    # 2. nt_xent
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    loss, hit = nt_xent(torch.cat([z, z]), 0.1)
    assert hit.item() == 1.0 and loss.item() < 0.05, (loss.item(), hit.item())
    zz = torch.cat([z, z])
    sim = (zz @ zz.t()) / 0.1
    sim.fill_diagonal_(float("-inf"))
    assert sim.argmax(1).tolist() == [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
    r = torch.nn.functional.normalize(torch.randn(256, 128), dim=-1)
    loss, hit = nt_xent(r, 0.1)
    print(f"2 ok: positives are rows i and i + B; unrelated vectors: loss {loss.item():.2f} "
          f"(log(2B - 1) = {np.log(255):.2f}), hit {hit.item():.3f}")

    # 3. collate_views on the real corpus
    data = load_corpus(data_dir, c["max_len"])
    L = c["max_len"]
    rng = np.random.default_rng(0)
    order = np.argsort(data.n_notes)
    chunk = np.concatenate([order[:3], order[len(order) // 2: len(order) // 2 + 3], order[-3:]])
    xv, pv, gv = collate_views(data, chunk, rng, torch.device("cpu"), L, False)
    n_chunk = len(chunk)
    assert xv.shape[0] == 2 * n_chunk and torch.equal(gv[:n_chunk], gv[n_chunk:])
    for r, i in enumerate(chunk):
        lo, hi = int(data.off[i]), int(data.off[i + 1])
        cut = lo + (hi - lo) // 2
        for half, (a, b) in enumerate(((lo, cut), (cut, hi))):
            row = r + half * n_chunk
            n = int((~pv[row]).sum())
            assert n == min(b - a, L), (n, b - a)
            src = data.tok[a: a + n].astype(np.int64)
            got = xv[row, :n].numpy()
            keep = [f for f in range(src.shape[1]) if f != TRACK_FIELD]
            assert np.array_equal(got[1:, keep], src[1:, keep]) and got[0, 0] == 0
            assert np.array_equal(got[0, keep[1:]], src[0, keep[1:]])
            # same grouping of the notes into parts: the map old part -> new part is one-to-one
            pairs = set(zip(src[:, TRACK_FIELD].tolist(), got[:, TRACK_FIELD].tolist()))
            assert len(pairs) == len({p[0] for p in pairs}) == len({p[1] for p in pairs})
        assert cut - lo >= 1                                     # [lo, cut) and [cut, hi): no note in both
    xt, pt, _ = collate_views(data, chunk, rng, torch.device("cpu"), L, True)
    assert xt.shape[0] == 2 * n_chunk and int((~pt).sum(1).max()) <= L
    print(f"3 ok: excerpts of {n_chunk} scores ({data.n_notes[chunk].tolist()} notes): halves, lengths, part relabelling")

    # 4. checkpoint -> train_neural.load_encoder
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pretrain.pt")
        torch.save({"model": model.mlm.body.state_dict(), "mlm": model.mlm.state_dict(), "views": model.state_dict(),
                    "config": c, "epoch": 0}, path)
        tagger = Tagger({"genre": 10}, "task", c["d"], c["layers"], c["heads"], 4 * c["d"], c["drop"], c["max_len"])
        n = load_encoder(tagger, path)
        tagger.eval()
        with torch.no_grad():
            h, _ = tagger.encode(x, pad, g)
            ref2, _ = model.mlm.body.encode(x, pad, g)
        assert n == 88 and torch.equal(h, ref2), n
    print(f"4 ok: checkpoint loads with load_encoder ({n} tensors), same encoder states")

    # 5. the two evaluations of the per-epoch report of pretrain_views.py, on a few scores
    class A:
        mask_rate, tau, bs, max_len = 0.2, 0.1, 4, L
    few = np.concatenate([order[:4], order[len(order) // 2: len(order) // 2 + 4], order[-4:]])
    cpu = torch.device("cpu")
    vloss, vacc = evaluate(model.mlm, data, few, A, cpu, False)              # full first windows, as pretrain_mlm.py
    full_len = data.len
    data.len = np.minimum(data.n_notes - data.n_notes // 2, L)
    vmlm, vcon, vhit = evaluate_views(model, data, few, A, cpu, False)
    data.len = full_len
    assert len(vloss) == len(vacc) == 5 and np.isfinite(vloss + [vmlm, vcon, vhit]).all()
    print(f"5 ok: report on {len(few)} scores: masked-note loss {sum(vloss):.3f} (full windows), "
          f"excerpts: mlm {vmlm:.3f} con {vcon:.3f} hit {vhit:.3f}")

    if "--cuda" in sys.argv:
        dev = torch.device("cuda")
        model.to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        gen = torch.Generator(device=dev).manual_seed(0)
        long = order[-64:]
        times = []
        for k in range(4):
            xb, pb, gb = collate_views(data, long, rng, dev, L, True)
            t0 = time.time()
            mlm, con, hit = step(model, xb, pb, gb, A, gen, True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(mlm + con).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        print(f"cuda ok: batch {tuple(xb.shape)}  peak memory {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB  "
              f"step {min(times):.2f}s  mlm {mlm.item():.3f} con {con.item():.3f} hit {hit.item():.3f}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
