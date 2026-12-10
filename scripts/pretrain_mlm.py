"""Self-supervised pretraining of the note encoder: masked-note modelling.

Usage (on the server, one GPU):
    CUDA_VISIBLE_DEVICES=5 python -I code_v3/pretrain_mlm.py --data data/pretrain --out runs/v3_pretrain

Corpus: build_pretrain_corpus.py (unlabelled PDMX scores; validation/test works of the
tagging dataset are excluded). No tag, program or name is ever read.

Task: short spans of notes (1-5 notes, about --mask-rate of all notes) are chosen. For
90% of the chosen notes all five fields are replaced by one learned vector, 10% are left
as they are; the model predicts the five original fields (onset delta, sub-beat, pitch,
duration, part) of every chosen note. The encoder is exactly the Tagger encoder of
train_neural.py, so the checkpoint loads with `train_neural.py --init`.

A random 2,000 scores are held out to monitor the masked-note loss and accuracy.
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

from train_neural import FIELD_SIZES, Data, Tagger

FIELDS = ["delta", "sub", "pitch", "dur", "part"]


class Corpus(Data):
    """Token store with the batching / windowing / part-permutation of the tagging Data."""

    def __init__(self, data_dir, max_len):
        self.tok = np.load(os.path.join(data_dir, "tokens.npy"))
        self.off = np.load(os.path.join(data_dir, "token_offsets.npy"))
        self.glob = np.load(os.path.join(data_dir, "token_globals.npy")).astype(np.int64)
        self.max_len = max_len
        self.n_notes = np.diff(self.off)
        self.len = np.minimum(self.n_notes, max_len)


class MaskedNoteModel(nn.Module):
    def __init__(self, d, layers, heads, drop, max_len):
        super().__init__()
        self.body = Tagger({}, "task", d, layers, heads, 4 * d, drop, max_len, use_globals=True)
        self.hide_vec = nn.Parameter(torch.randn(d) * 0.02)
        self.out = nn.ModuleList([nn.Linear(d, n) for n in FIELD_SIZES])

    def forward(self, x, pad, g, hide, target):
        h, _ = self.body.encode(x, pad, g, hide, self.hide_vec)
        h = h[:, 1:][target]                      # states of the chosen notes (score token dropped)
        return [o(h) for o in self.out]


def choose_notes(pad, rate, gen):
    """Boolean [B, T]: spans of 1-5 notes covering about `rate` of the real notes."""
    B, T = pad.shape
    start = torch.rand(B, T, device=pad.device, generator=gen) < rate / 3.0
    length = torch.randint(1, 6, (B, T), device=pad.device, generator=gen)
    chosen = torch.zeros_like(pad)
    for k in range(min(5, T)):
        chosen[:, k:] |= (start & (length > k))[:, : T - k]
    return chosen & ~pad


def step(model, x, pad, g, rate, gen, amp):
    target = choose_notes(pad, rate, gen)
    if not target.any():                          # a tiny batch can end up with nothing chosen
        target[:, 0] = ~pad[:, 0]
    hide = target & (torch.rand(pad.shape, device=pad.device, generator=gen) < 0.9)
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
        logits = model(x, pad, g, hide, target)
    gold = x[target]                              # [M, 5]
    losses = [F.cross_entropy(lg.float(), gold[:, i]) for i, lg in enumerate(logits)]
    correct = [(lg.argmax(-1) == gold[:, i]).float().sum().item() for i, lg in enumerate(logits)]
    return sum(losses), [l.item() for l in losses], correct, int(target.sum().item())


@torch.no_grad()
def evaluate(model, data, idx, a, device, amp):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(12345)      # same notes hidden every epoch
    loss, correct, n = np.zeros(5), np.zeros(5), 0
    for chunk in data.batches(idx, a.bs * 2, False, None):
        x, pad, g = data.collate([(int(i), 0) for i in chunk], False, None, device)
        _, ls, cs, m = step(model, x, pad, g, a.mask_rate, gen, amp)
        loss += np.array(ls) * m
        correct += np.array(cs)
        n += m
    return (loss / n).tolist(), (correct / n).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pretrain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--mask-rate", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-scores", type=int, default=0, help="debug: cap the number of scores")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(a.device)
    amp = device.type == "cuda"
    os.makedirs(a.out, exist_ok=True)

    data = Corpus(a.data, a.max_len)
    order = np.random.default_rng(0).permutation(len(data.n_notes))   # held-out scores do not depend on --seed
    if a.max_scores:
        order = order[: a.max_scores]
    n_val = min(2000, len(order) // 10)
    va, tr = order[:n_val], order[n_val:]

    model = MaskedNoteModel(a.d, a.layers, a.heads, a.drop, a.max_len).to(device)
    steps_per_epoch = math.ceil(len(tr) / a.bs)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    log = {"config": vars(a), "n_params": sum(p.numel() for p in model.parameters()),
           "n_train": int(len(tr)), "n_val": int(len(va)), "epochs": []}
    print(f"masked-note pretraining  params={log['n_params'] / 1e6:.2f}M  train={len(tr)}  val={len(va)}  "
          f"steps/epoch={steps_per_epoch}  mask_rate={a.mask_rate}", flush=True)

    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), []
        for chunk in data.batches(tr, a.bs, True, rng):
            x, pad, g = data.collate(data.train_items(chunk, rng), True, rng, device)
            loss, _, _, _ = step(model, x, pad, g, a.mask_rate, gen, amp)
            run.append(loss.item())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        train_time = time.time() - t0
        vloss, vacc = evaluate(model, data, va, a, device, amp)
        log["epochs"].append({"epoch": epoch, "train_sec": round(train_time, 1), "train_loss": float(np.mean(run)),
                              "val_loss": dict(zip(FIELDS, vloss)), "val_acc": dict(zip(FIELDS, vacc))})
        print(f"epoch {epoch:2d}  {train_time:5.0f}s  train loss {np.mean(run):.4f}  val loss {sum(vloss):.4f}  "
              "val acc " + " ".join(f"{f}={v:.3f}" for f, v in zip(FIELDS, vacc)), flush=True)
        torch.save({"model": model.body.state_dict(), "mlm": model.state_dict(), "config": vars(a), "epoch": epoch},
                   os.path.join(a.out, "pretrain.pt"))
        with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
