"""Second pretraining stage: score-level features from two excerpts of one score.

Usage (on the server, one GPU):
    CUDA_VISIBLE_DEVICES=5 python -I code_feat1/pretrain_views.py --data data/pretrain \
        --init runs/v3_pretrain/pretrain.pt --out runs/f1_pretrain_con
    ... --con-weight 0 --out runs/f1_pretrain_ctl      # control: same data and steps, masked notes only

Masked-note modelling (pretrain_mlm.py) asks for notes from their neighbours. Nothing in it
asks the encoder for what a whole score has in common: its instrumentation, texture, metre,
style. This stage adds that, on the same unlabelled corpus and without any tag, program or name:

    - every score of a batch gives two excerpts, one from the first half of its notes and one
      from the second half (each at most --max-len notes; a random window of the half if it is
      longer). The halves share no note;
    - both excerpts carry the masked-note task of pretrain_mlm.py (same spans, same rate);
    - the mean of the note states of each excerpt goes through a small projection, and a
      contrastive loss (NT-Xent, temperature --tau) asks that the two excerpts of one score be
      closer to each other than to the 2 x (batch - 1) excerpts of the other scores. Batches are
      bucketed by length, so the other scores are about as long.
    - the score-level token (tempo, time signature, key) is identical for the two excerpts and
      would identify the pair by itself. In one of the two excerpts, chosen at random, it is
      replaced by a learned vector; the part indices are permuted independently per excerpt.

loss = masked-note loss + --con-weight x contrastive loss. With --con-weight 0 the run is the
control: identical batches, masks and schedule, masked-note loss only.

The encoder is the Tagger encoder of train_neural.py; `--init` continues a pretrain_mlm.py
checkpoint. pretrain.pt has the same layout as that of pretrain_mlm.py and loads with
`train_neural.py --init` (the projection and the learned vectors are not part of the encoder).

Monitoring on the 2,000 held-out scores of pretrain_mlm.py (the same ones): the masked-note loss
on full first windows exactly as pretrain_mlm.py reports it (so "epoch 0" must reproduce the
last line of the checkpoint's own log), and for the excerpts the contrastive loss and how often
the other half of a score is the nearest of the 2 x (128 - 1) candidates of its batch.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pretrain_mlm import FIELDS, Corpus, MaskedNoteModel, choose_notes, evaluate
from train_neural import TRACK_FIELD


class ViewModel(nn.Module):
    def __init__(self, d, layers, heads, drop, max_len, proj_dim=128):
        super().__init__()
        self.mlm = MaskedNoteModel(d, layers, heads, drop, max_len)   # body (the encoder), hide_vec, out
        self.g_vec = nn.Parameter(torch.randn(d) * 0.02)              # stands in for a hidden score-level token
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, proj_dim))

    def encode(self, x, pad, g, hide, g_hide):
        """Tagger.encode with the score-level token of the rows in `g_hide` replaced by g_vec.
            With g_hide all False this is Tagger.encode(x, pad, g, hide, hide_vec) (checked by check_views.py)."""
        b = self.mlm.body
        h = sum(e(x[..., i]) for i, e in enumerate(b.emb))
        h = torch.where(hide.unsqueeze(-1), self.mlm.hide_vec.to(h.dtype), h)
        gh = sum(e(g[:, i]) for i, e in enumerate(b.gemb))
        gh = torch.where(g_hide.unsqueeze(-1), self.g_vec.to(gh.dtype), gh).unsqueeze(1)
        h = torch.cat([gh, h], dim=1)
        pad = torch.cat([pad.new_zeros(pad.size(0), 1), pad], dim=1)
        h = h + b.pos(torch.arange(h.size(1), device=h.device))[None]
        return b.norm(b.enc(b.drop(h), src_key_padding_mask=pad)), pad

    def forward(self, x, pad, g, hide, target, g_hide):
        h, _ = self.encode(x, pad, g, hide, g_hide)
        notes = h[:, 1:]                                              # score token dropped
        logits = [o(notes[target]) for o in self.mlm.out]
        keep = (~pad).unsqueeze(-1)
        z = (notes.float() * keep).sum(1) / keep.sum(1).clamp(min=1)  # mean note state of the excerpt
        return logits, F.normalize(self.proj(z), dim=-1)


def collate_views(data, chunk, rng, device, max_len, train):
    """Two excerpts per score: rows 0..B-1 from the first half of the notes, rows B..2B-1 from the
    second half of the same scores. Part indices are permuted per excerpt (never an ordering)."""
    segs = []
    for half in (0, 1):
        for i in chunk:
            lo, hi = int(data.off[i]), int(data.off[i + 1])
            cut = lo + (hi - lo) // 2
            a, b = (lo, cut) if half == 0 else (cut, hi)
            start = a + (int(rng.integers(0, b - a - max_len + 1)) if train and b - a > max_len else 0)
            seg = data.tok[start: min(start + max_len, b)].astype(np.int64)
            seg[0, 0] = 0
            seg[:, TRACK_FIELD] = rng.permutation(16)[seg[:, TRACK_FIELD]]
            segs.append(seg)
    width = max(len(s) for s in segs)
    x = np.zeros((len(segs), width, segs[0].shape[1]), dtype=np.int64)
    pad = np.ones((len(segs), width), dtype=bool)
    for r, seg in enumerate(segs):
        x[r, : len(seg)] = seg
        pad[r, : len(seg)] = False
    g = torch.from_numpy(np.concatenate([data.glob[chunk], data.glob[chunk]])).to(device)
    return torch.from_numpy(x).to(device), torch.from_numpy(pad).to(device), g


def nt_xent(z, tau):
    """z [2B, k], unit length; rows i and i + B are the two excerpts of one score."""
    n = z.size(0)
    sim = (z.float() @ z.float().t()) / tau
    sim = sim.masked_fill(torch.eye(n, dtype=torch.bool, device=z.device), float("-inf"))
    target = (torch.arange(n, device=z.device) + n // 2) % n
    return F.cross_entropy(sim, target), (sim.argmax(1) == target).float().mean()


def step(model, x, pad, g, a, gen, amp):
    B = x.size(0) // 2
    target = choose_notes(pad, a.mask_rate, gen)
    if not target.any():
        target[:, 0] = ~pad[:, 0]
    hide = target & (torch.rand(pad.shape, device=pad.device, generator=gen) < 0.9)
    first = torch.rand(B, device=pad.device, generator=gen) < 0.5      # which excerpt loses its score token
    g_hide = torch.cat([first, ~first])
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
        logits, z = model(x, pad, g, hide, target, g_hide)
    gold = x[target]
    mlm = sum(F.cross_entropy(lg.float(), gold[:, i]) for i, lg in enumerate(logits))
    con, hit = nt_xent(z, a.tau)
    return mlm, con, hit


def load_corpus(data_dir, max_len):
    """The Corpus of pretrain_mlm.py. Its __init__ predates the bar column of Data.collate, which
    pretrain_mlm.evaluate goes through; `bar = None` gives the five note fields, as in v3."""
    data = Corpus(data_dir, max_len)
    data.bar = None
    return data


@torch.no_grad()
def evaluate_views(model, data, idx, a, device, amp):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(12345)
    rng = np.random.default_rng(12345)                               # same excerpts, masks and permutations every epoch
    tot, n = np.zeros(3), 0
    for chunk in data.batches(idx, a.bs * 2, False, None):
        if len(chunk) < 2:
            continue
        x, pad, g = collate_views(data, chunk, rng, device, a.max_len, False)
        mlm, con, hit = step(model, x, pad, g, a, gen, amp)
        tot += np.array([mlm.item(), con.item(), hit.item()]) * len(chunk)
        n += len(chunk)
    return (tot / n).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pretrain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="pretrain_mlm.py checkpoint to continue from (its masked-note model)")
    ap.add_argument("--con-weight", type=float, default=1.0, help="weight of the contrastive loss; 0 = control")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64, help="scores per batch (two excerpts each)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--mask-rate", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-scores", type=int, default=0, help="debug: cap the number of scores")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop every epoch after this many steps")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(a.device)
    amp = device.type == "cuda"
    os.makedirs(a.out, exist_ok=True)

    data = load_corpus(a.data, a.max_len)
    order = np.random.default_rng(0).permutation(len(data.n_notes))   # the held-out scores of pretrain_mlm.py
    if a.max_scores:
        order = order[: a.max_scores]
    n_val = min(2000, len(order) // 10)
    va, tr = order[:n_val], order[n_val:]

    model = ViewModel(a.d, a.layers, a.heads, a.drop, a.max_len).to(device)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        model.mlm.load_state_dict(ck["mlm"])
        print(f"masked-note model continued from {a.init} (epoch {ck['epoch']})", flush=True)
    steps_per_epoch = math.ceil(len(tr) / a.bs)
    total = max(1, steps_per_epoch * a.epochs)                        # --epochs 0: only the "epoch 0" report
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    log = {"config": vars(a), "n_params": sum(p.numel() for p in model.parameters()),
           "n_train": int(len(tr)), "n_val": int(len(va)), "epochs": []}
    print(f"two-excerpt pretraining  params={log['n_params'] / 1e6:.2f}M  train={len(tr)}  val={len(va)}  "
          f"steps/epoch={steps_per_epoch}  con_weight={a.con_weight:g}  tau={a.tau:g}", flush=True)

    def report(epoch, train_time, run):
        full_len = data.len
        vloss, vacc = evaluate(model.mlm, data, va, a, device, amp)              # as pretrain_mlm.py: full first windows
        data.len = half_len
        vmlm, vcon, vhit = evaluate_views(model, data, va, a, device, amp)
        data.len = full_len
        row = {"epoch": epoch, "train_sec": round(train_time, 1),
               "train_mlm": float(np.mean(run[0])) if run[0] else None, "train_con": float(np.mean(run[1])) if run[1] else None,
               "train_hit": float(np.mean(run[2])) if run[2] else None,
               "val_loss": dict(zip(FIELDS, vloss)), "val_acc": dict(zip(FIELDS, vacc)),
               "val_views": {"mlm": vmlm, "con": vcon, "hit": vhit}}
        if device.type == "cuda":
            row["max_mem_mib"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
        log["epochs"].append(row)
        tr_txt = "" if not run[0] else (f"train mlm {row['train_mlm']:.4f} con {row['train_con']:.4f} "
                                        f"hit {row['train_hit']:.3f}  ")
        print(f"epoch {epoch:2d}  {train_time:5.0f}s  {tr_txt}val loss {sum(vloss):.4f}  val acc "
              + " ".join(f"{f}={v:.3f}" for f, v in zip(FIELDS, vacc))
              + f"  excerpts: mlm {vmlm:.4f} con {vcon:.4f} hit {vhit:.3f}", flush=True)
        with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)

    full_len = data.len                                        # batches are bucketed by Corpus.len
    half_len = np.minimum(data.n_notes - data.n_notes // 2, a.max_len)   # length of the longer excerpt
    report(0, 0.0, ([], [], []))
    for epoch in range(1, a.epochs + 1):
        model.train()
        data.len = half_len
        t0, run = time.time(), ([], [], [])
        for chunk in data.batches(tr, a.bs, True, rng):
            if len(chunk) < 2:
                continue
            x, pad, g = collate_views(data, chunk, rng, device, a.max_len, True)
            mlm, con, hit = step(model, x, pad, g, a, gen, amp)
            loss = mlm + a.con_weight * con
            for r, v in zip(run, (mlm, con, hit)):
                r.append(v.item())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if a.max_steps and len(run[0]) >= a.max_steps:
                break
        data.len = full_len
        report(epoch, time.time() - t0, run)
        torch.save({"model": model.mlm.body.state_dict(), "mlm": model.mlm.state_dict(), "views": model.state_dict(),
                    "config": vars(a), "epoch": epoch}, os.path.join(a.out, "pretrain.pt"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
