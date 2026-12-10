"""B1 / B2 / B3 / B4: Transformer taggers for instrument families and genre.

Usage (on the server, one GPU):
    CUDA_VISIBLE_DEVICES=5 python -I code/train_neural.py --model b3 --seed 0 \
        --data data/processed --out runs/b3_s0

Models (identical encoder; they differ only in what is shared)
    b1_inst   own encoder + own attention pooling + instrument head
    b1_genre  own encoder + own attention pooling + genre head
    b2        ONE encoder, ONE shared attention pooling, two heads
    b3        ONE encoder, one attention pooling PER TASK, two heads
    b4        ONE encoder, structured pooling per task: the instrument branch pools the
              notes of each PART, the genre branch the notes of each BAR; each branch then
              runs one Transformer layer over its part / bar vectors and attention-pools
              them. Needs token_bars.npy (build_bars.py).
    b4_inst   the instrument branch of b4 alone (own encoder, pooling over parts)
    b4_genre  the genre branch of b4 alone (own encoder, pooling over bars)
    b5        ONE encoder; the read-out of each task is chosen with --inst-view / --genre-view:
              flat (attention pooling, as b3), part, bar (the grouped pooling of b4), or two
              grouped read-outs fused by a learned gate ("part+bar", and the controls
              "part+part", "bar+bar"). Defaults: part for instruments, bar for genre, which is
              b4 itself (same modules, same order). --shared-views (both views part+bar): one
              part and one bar read-out serve both tasks; each task keeps its own gate and head.
    b5_inst / b5_genre   one task alone with the read-out of --inst-view / --genre-view.

Fused read-outs (b5): the two grouped read-outs give score vectors z1 and z2. For every tag c a
gate g_c = sigmoid(u_c . [z1; z2] + b_c) is computed from the score itself, and the logit of
tag c is g_c * head_c(z1) + (1 - g_c) * head_c(z2), which for the linear head is the head
applied to g_c * z1 + (1 - g_c) * z2. The gate starts at 0.5 for every tag and score (u, b = 0).
The test-set gate values of the epoch whose test scores are kept go to test_gate_<task>.npy
(mean over the evaluation windows of a score; weight of the first view).

Input: one token per note (onset delta, sub-beat, pitch, duration, anonymous part)
plus one leading "score" token built from tempo, time signature and key signature
(the notation-level context B0 also uses; switch off with --no-globals). Velocities,
programs, percussion flags and names are never used.

--init starts the encoder from a masked-note pretraining checkpoint (pretrain_mlm.py);
without it the model is trained from scratch. --init also accepts the best.pt of another
run (only its encoder is read). With --freeze-encoder (single-task models) that encoder is
then a fixed function: no gradient, no dropout below the pooling layer; only the pooling
layer and the head are trained. This asks what a given way of reading the notes out
(b1_inst: flat pooling; b4_inst: pooling over parts, also with --shuffle-parts) can get
from the token states of an encoder that was trained in another model.

Label handling
    - a score without genre annotation contributes no genre loss (missing != negative);
    - --genre-frac / --inst-frac keep the labels of a random fraction of TRAIN scores
      (label-efficiency experiments); validation and test are never touched.
      The scores that keep their label are repeated so that the number of supervised
      examples per epoch of the thinned task stays what it is with all labels.

--shared-layers K (b3): only the lower K encoder layers are shared; each task has its own
copy of the upper layers, its own final norm, pooling and head. K = number of layers is b3
itself; two single-task models (b1) share nothing.

Interventions on a joint model (b3) and on the input
    - --genre-grad-groups G [--genre-grad-scale S] [--genre-grad-epochs A-B]: the gradient of
      the genre loss is multiplied by S (default 0) on the listed groups of the shared
      encoder (emb, 1..6, norm; or all) before the update, in epochs A..B (default: all).
      Architecture, parameter count and the instrument gradient are those of b3; with S = 0
      the genre loss does not train those groups (the genre pooling and head still learn).
      Also for b2, whose pooling layer is shared as well: "enc" names the encoder alone (the
      shared pooling is still trained by both losses), "pool" the shared pooling, and "all"
      both, so that the genre loss trains its own head only. Also for b4 ("all": the genre
      loss trains its bar-level read-out and head only).
    - --inst-grad-groups all [--inst-grad-scale S]: b3; the same for the gradient of the
      instrument loss (default S = 0: the encoder is trained by the genre loss alone).
    - --shuffle-inst-labels: b3 with all labels; the rows of the instrument labels (and their
      masks) are permuted over the train scores, so that tag frequencies and co-occurrence
      stay and the link to the scores is gone. Validation and test labels are not touched.
    - --aux-target part|score [--aux-weight W]: b1_inst or b3; a linear head on the note states
      (used in training only) predicts four statistics of the part a note belongs to (mean and
      standard deviation of its pitches, mean log duration, log number of notes per quarter of
      the window), or with "score" the same four of the whole window. Squared error on
      standardised targets, on the notes of parts with at least 8 notes; added to the loss
      with weight W (default 0.5). See group_statistics().
    - --part-context real|shuffled: b1_inst or b3; two more input fields per note, the pitch
      step and the onset gap to the previous note of the same part (see part_context()). With
      "shuffled" the previous note is taken from pseudo-random groups of the same sizes as the
      parts (the grouping of --shuffle-parts), in training and in evaluation alike.
    - --pcgrad: PCGrad (Yu et al., 2020) on the shared encoder. In every step the gradients of
      the two task losses are compared as two vectors over all encoder parameters; if their
      inner product is negative, each loses its component along the other before they are
      added. Otherwise, and on the pooling layers and heads, the update is that of b3. The
      share of projected steps and the size of what was taken out go to metrics.json.
    - --sep-opt: b3 with one AdamW per task. The gradients of the two task losses are taken
      separately at the same weights; each is clipped on its own (norm 1 over the encoder and
      the task's pooling layer and head) and applied by its task's optimiser, which keeps its
      own moment statistics of the shared encoder. The genre loss still trains the encoder;
      what is gone is that the two gradients are normalised and clipped as one vector. The
      weight decay of the encoder is applied once per step (by the instrument optimiser).
      The mean norm of each gradient and the share of clipped steps go to metrics.json.
    - --shuffle-genre-labels: b3 with all labels; the rows of the genre labels (and their
      masks) are permuted over the train scores, as --shuffle-inst-labels does for the
      instruments. Validation and test labels are not touched.
    - --genre-keep TAGS / --genre-drop TAGS (comma-separated genre tags): b3 with all labels;
      the genre loss covers only the named columns / all columns but the named ones. The
      other columns are taken out of the training mask of the genre labels, so the loss is
      the mean over the cells that are left (masked_bce) and the head outputs of the other
      columns get no gradient. Positive weights per column as in b3. Validation and test
      masks are not touched; the genre side of the run (its best epoch, best.pt) is selected
      on the validation macro-AP of the columns the loss covers.
    - --enc-lr-scale F: single-task model without --init; the learning rate of the encoder
      (ENCODER_PARTS) is F times that of the pooling layer and head (and with it the
      decoupled weight decay of the encoder, which AdamW multiplies by the learning rate).
    - --drop-input part|register|duration: one kind of information is taken out of every
      batch, in training and in evaluation (the changes input_ablation.py makes at test
      time only): all notes in one part / pitches folded into one octave / every duration
      of a window replaced by its most frequent one.

Controls and diagnostics
    - --shuffle-parts / --shuffle-bars (b4): the groups of the instrument / genre branch are
      replaced by random groups of the same sizes; --shuffle-groups does both.
    - --grad-cos-every N (joint models): every N steps the gradients of the two task losses
      with respect to the shared parameters are compared (see half_batch_grams) and written
      to grad_gram.npz. The parameter updates are not changed by it.

Cross-fitting (--fold R, models without pretraining only): the scores are cut into 8 folds
(fold_ids: fold 0 is the test set of the stored split, fold 1 its validation set, folds 2-7
are cut from its training set by work group; the one very large work group stays in every
training set). Fold R is the test set, fold R + 1 (mod 8) the validation set, everything
else is trained on. --fold 0 is the stored split. A pretrained encoder must not be used with
another fold: the pretraining corpus left out the validation and test works of the stored
split only.

Evaluation: a score longer than one window is scored on --eval-windows evenly spaced
windows whose probabilities are averaged. For each task, the epoch with the best
VALIDATION macro-AP is chosen and the test metrics of that epoch are reported; F1
thresholds are fitted on validation.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score

FIELD_SIZES = [96, 12, 128, 96, 16]          # delta, sub-beat, pitch, duration, track
GLOBAL_SIZES = [17, 6, 17, 7, 6, 15, 2, 6]   # tempo, #tempi, ts num, ts den, #ts, key, mode, #keys
PITCH_FIELD, DUR_FIELD = 2, 3
TRACK_FIELD = 4
BAR_FIELD = 5        # bar index relative to the window start; appended by Data.collate, not embedded
MAX_BARS = 1024
VIEWS = ("flat", "part", "bar", "part+bar", "part+part", "bar+bar")   # read-outs of b5
N_AUX = 4            # --aux-target: statistics per group, see group_statistics()
CTX_SIZES = [50, 97]  # --part-context: pitch step -24..24 and "none"; onset gap 0..95 and "none"
CTX_FIELD = 6        # the two context columns follow the bar index; appended by part_context(), embedded


class AttnPool(nn.Module):
    """Learned attention pooling over token positions."""

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.v = nn.Linear(d, 1, bias=False)

    def forward(self, h, pad):
        a = self.v(torch.tanh(self.proj(h))).squeeze(-1).float()
        w = torch.softmax(a.masked_fill(pad, float("-inf")), dim=-1)
        return (w.unsqueeze(-1) * h.float()).sum(1), w


class GroupPool(nn.Module):
    """Notes -> groups -> score vector.

    Attention pooling of the notes inside each group (a part or a bar), one Transformer
    layer over the group vectors, then attention pooling over the groups. Without the
    layer in between, two stacked attention poolings would still be one weighted mean of
    note states; the layer lets groups be compared with each other first.
    `positions` adds a sinusoidal encoding of the group index (bars are ordered, parts are not).
    """

    def __init__(self, d, heads, ff, drop, positions):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.v = nn.Linear(d, 1, bias=False)
        self.layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu",
                                                batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.pool = AttnPool(d)
        self.positions = positions

    def forward(self, h, pad, gid, n_groups):
        """h [B, T, d]; gid [B, T] group index in [0, n_groups). Returns the score vector and the
        weight each position ends up with (within-group weight x weight of its group)."""
        B, T, d = h.shape
        h = h.float()
        a = self.v(torch.tanh(self.proj(h))).squeeze(-1).float()
        gid = gid.masked_fill(pad, n_groups)                       # padding goes to an extra slot
        top = a.new_full((B, n_groups + 1), float("-inf")).scatter_reduce(1, gid, a, "amax")
        e = torch.exp(a - top.gather(1, gid))
        den = a.new_zeros(B, n_groups + 1).scatter_add(1, gid, e)
        w = e / den.gather(1, gid)                                 # softmax inside each group
        gh = h.new_zeros(B, n_groups + 1, d).scatter_add(1, gid.unsqueeze(-1).expand(-1, -1, d), w.unsqueeze(-1) * h)
        gh, gpad = gh[:, :n_groups], den[:, :n_groups] == 0        # empty groups are masked
        if self.positions:
            pos = torch.arange(n_groups, device=h.device, dtype=torch.float32).unsqueeze(1)
            freq = torch.exp(torch.arange(0, d, 2, device=h.device, dtype=torch.float32) * (-math.log(10000.0) / d))
            gh = gh + torch.cat([torch.sin(pos * freq), torch.cos(pos * freq)], dim=1)
        gh = self.norm(self.layer(gh, src_key_padding_mask=gpad))
        z, gw = self.pool(gh, gpad)
        return z, (w * gw.gather(1, gid.clamp(max=n_groups - 1))).masked_fill(pad, 0.0)


class Tagger(nn.Module):
    def __init__(self, tasks, pooling, d=256, layers=6, heads=4, ff=1024, drop=0.1, max_len=1024,
                 use_globals=True, shared_layers=None, views=None, shared_views=False, aux=0, context=False):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(n, d) for n in FIELD_SIZES])
        self.use_globals = use_globals
        if use_globals:
            self.gemb = nn.ModuleList([nn.Embedding(n, d) for n in GLOBAL_SIZES])
        self.pos = nn.Embedding(max_len + int(use_globals), d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        shared = layers if shared_layers is None else shared_layers
        self.enc = nn.TransformerEncoder(layer, shared, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.tails = None
        if shared < layers:   # the upper layers and the final norm exist once per task
            assert shared >= 1 and pooling == "task", "partial sharing: 1 <= shared layers, one pooling per task"
            self.norm = nn.Identity()
            self.tails = nn.ModuleDict({t: nn.TransformerEncoder(layer, layers - shared, enable_nested_tensor=False)
                                        for t in tasks})
            self.tail_norms = nn.ModuleDict({t: nn.LayerNorm(d) for t in tasks})
        self.drop = nn.Dropout(drop)
        self.pooling = pooling
        self.shuffle_groups = False   # controls for b4, see shuffled(): both branches,
        self.shuffle_parts = False    # the instrument branch only,
        self.shuffle_bars = False     # the genre branch only
        self.freeze_encoder = False   # --freeze-encoder: the encoder is a fixed function
        self.views, self.shared_views, self.last_gate = views, shared_views, {}
        if pooling == "hier":   # b4: parts for instruments, bars for genre
            self.pools = nn.ModuleDict({t: GroupPool(d, heads, ff, drop, positions=(t == "genre")) for t in tasks})
        elif pooling == "view":   # b5: one read-out per task, see VIEWS
            def make(kind):
                return AttnPool(d) if kind == "flat" else GroupPool(d, heads, ff, drop, positions=(kind == "bar"))
            if shared_views:
                assert all(views[t] == "part+bar" for t in tasks) and len(tasks) == 2, "--shared-views: b5, both views part+bar"
                self.pools = nn.ModuleDict({k: make(k) for k in ("part", "bar")})
            else:
                self.pools = nn.ModuleDict({t: make(views[t]) if "+" not in views[t] else
                                            nn.ModuleDict({str(i): make(k) for i, k in enumerate(views[t].split("+"))})
                                            for t in tasks})
        else:
            self.pools = nn.ModuleDict({k: AttnPool(d) for k in (["shared"] if pooling == "shared" else list(tasks))})
        self.heads = nn.ModuleDict({t: nn.Linear(d, n) for t, n in tasks.items()})
        if pooling == "view":   # after the heads, so that b5 without fusion is initialised exactly as b4 / b1
            self.gates = nn.ModuleDict({t: nn.Linear(2 * d, n) for t, n in tasks.items() if "+" in views[t]})
            for gate in self.gates.values():   # gate 0.5 for every tag and score at the start
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)
        # created last: without these switches the model and its initialisation are unchanged
        self.ctx = nn.ModuleList([nn.Embedding(n, d) for n in CTX_SIZES]) if context else None
        self.aux = nn.Linear(d, aux) if aux else None
        self.states = None   # --aux-target: the note states of the last forward pass and their padding mask

    def encode(self, x, pad, g=None, hide=None, hide_vec=None):
        """Contextual states of all positions (the leading score token included) and their padding mask.

        `hide` [B, T] marks notes whose five fields are replaced by `hide_vec`
        (masked-note pretraining, see pretrain_mlm.py); it is never used for tagging.
        """
        h = sum(e(x[..., i]) for i, e in enumerate(self.emb))
        if self.ctx is not None:
            h = h + self.ctx[0](x[..., CTX_FIELD]) + self.ctx[1](x[..., CTX_FIELD + 1])
        if hide is not None:
            h = torch.where(hide.unsqueeze(-1), hide_vec.to(h.dtype), h)
        if self.use_globals:   # one leading token that carries the score-level context
            gh = sum(e(g[:, i]) for i, e in enumerate(self.gemb)).unsqueeze(1)
            h = torch.cat([gh, h], dim=1)
            pad = torch.cat([pad.new_zeros(pad.size(0), 1), pad], dim=1)
        h = h + self.pos(torch.arange(h.size(1), device=h.device))[None]
        h = h if self.freeze_encoder else self.drop(h)
        return self.norm(self.enc(h, src_key_padding_mask=pad)), pad

    @staticmethod
    def shuffled(ids, x, pad):
        """Control for b4: the same group ids, handed to the notes of the window in a fixed
        pseudo-random order. Number and sizes of the groups are unchanged, membership carries
        no musical meaning. The order depends only on the notes of the window (not on the part
        indices, which are permuted in training), so a window
        gets the same grouping in training and in evaluation."""
        T = x.size(1)
        key = (torch.arange(T, device=x.device) * 2654435761 + x[..., 2].long() * 40503 + x[..., 3].long() * 9973
               + x[..., :4].long().sum((1, 2))[:, None] * 7919) % 1000003
        dst = key.masked_fill(pad, 1 << 40).argsort(dim=1, stable=True)         # real notes first, in pseudo-random order
        src = pad.long().argsort(dim=1, stable=True)               # real notes first, in their own order
        return ids.clone().scatter_(1, dst, ids.gather(1, src))

    def forward(self, x, pad, g=None, return_attention=False):
        note_pad = pad
        if self.freeze_encoder:
            with torch.no_grad():
                h, pad = self.encode(x, pad, g)
        else:
            h, pad = self.encode(x, pad, g)
        self.states = (h, pad) if self.aux is not None else None
        pooled, out, att = {}, {}, {}
        if self.tails is not None:   # h is the output of the shared lower layers
            for t in self.heads:
                ht = self.tail_norms[t](self.tails[t](h, src_key_padding_mask=pad))
                z, att[t] = self.pools[t](ht, pad)
                out[t] = self.heads[t](self.drop(z))
            return (out, att) if return_attention else out
        if self.pooling == "hier":
            # group 0 is the score-level token; parts and bars are numbered from 1
            lead = x.new_zeros(x.size(0), int(self.use_globals))
            ids = {"inst": x[..., TRACK_FIELD] + 1, "genre": x[..., BAR_FIELD] + 1}
            shuffle = {"inst": self.shuffle_groups or self.shuffle_parts,
                       "genre": self.shuffle_groups or self.shuffle_bars}
            ids = {t: self.shuffled(v, x, note_pad) if shuffle[t] else v for t, v in ids.items()}
            groups = {"inst": (torch.cat([lead, ids["inst"]], 1), FIELD_SIZES[TRACK_FIELD] + 1),
                      "genre": (torch.cat([lead, ids["genre"]], 1), int(x[..., BAR_FIELD].max()) + 2)}
            for t in self.heads:
                z, att[t] = self.pools[t](h, pad, *groups[t])
                out[t] = self.heads[t](self.drop(z))
            return (out, att) if return_attention else out
        if self.pooling == "view":
            # as in b4: group 0 is the score-level token; parts and bars are numbered from 1
            lead = x.new_zeros(x.size(0), int(self.use_globals))
            groups = {"part": (torch.cat([lead, x[..., TRACK_FIELD] + 1], 1), FIELD_SIZES[TRACK_FIELD] + 1),
                      "bar": (torch.cat([lead, x[..., BAR_FIELD] + 1], 1), int(x[..., BAR_FIELD].max()) + 2)}

            def read(module, kind):
                return module(h, pad) if kind == "flat" else module(h, pad, *groups[kind])
            self.last_gate = {}
            for t in self.heads:
                kinds = self.views[t].split("+")
                if len(kinds) == 1:
                    z, att[t] = read(self.pools[t], kinds[0])
                    out[t] = self.heads[t](self.drop(z))
                    continue
                if self.shared_views:   # each grouped read-out is computed once and serves both tasks
                    for k in kinds:
                        if k not in pooled:
                            pooled[k] = read(self.pools[k], k)
                    zs = [pooled[k][0] for k in kinds]
                else:
                    zs = [read(self.pools[t][str(i)], k)[0] for i, k in enumerate(kinds)]
                gate = torch.sigmoid(self.gates[t](torch.cat(zs, -1)).float())   # [B, tags]: weight of the first view
                first, second = (self.heads[t](self.drop(z)).float() for z in zs)
                out[t] = gate * first + (1 - gate) * second
                att[t] = self.last_gate[t] = gate.detach()
            return (out, att) if return_attention else out
        for t in self.heads:
            k = "shared" if self.pooling == "shared" else t
            if k not in pooled:
                pooled[k] = self.pools[k](h, pad)
            out[t] = self.heads[t](self.drop(pooled[k][0]))
            att[t] = pooled[k][1]
        return (out, att) if return_attention else out


ENCODER_PARTS = ("emb", "gemb", "pos", "enc", "norm")   # everything below the pooling layers
SINGLE_TASK = {"b1_inst": "inst", "b1_genre": "genre", "b4_inst": "inst", "b4_genre": "genre",
               "b5_inst": "inst", "b5_genre": "genre"}


def build_model(c, n_tags):
    """The Tagger of a run configuration `c` (the arguments as a dict, as stored in best.pt)."""
    names = [SINGLE_TASK[c["model"]]] if c["model"] in SINGLE_TASK else ["inst", "genre"]
    pooling = ("hier" if c["model"].startswith("b4") else "view" if c["model"].startswith("b5")
               else "shared" if c["model"] == "b2" else "task")
    views = {"inst": c.get("inst_view") or "part", "genre": c.get("genre_view") or "bar"} if pooling == "view" else None
    model = Tagger({t: n_tags[t] for t in names}, pooling, c["d"], c["layers"], c["heads"], 4 * c["d"],
                   c["drop"], c["max_len"], not c["no_globals"], c.get("shared_layers") or None,
                   views, bool(c.get("shared_views", False)), N_AUX if c.get("aux_target") else 0,
                   bool(c.get("part_context")))
    for flag in ("shuffle_groups", "shuffle_parts", "shuffle_bars", "freeze_encoder"):
        setattr(model, flag, bool(c.get(flag, False)))
    return model


GRAD_VECTORS = ("inst, even rows", "inst, odd rows", "genre, even rows", "genre, odd rows")


def grad_groups(model):
    """The parameters both tasks train, in groups: input embeddings, every encoder layer, the
    final norm, and the pooling layer where it is shared (b2)."""
    groups = {}
    for name, p in model.named_parameters():
        part = name.split(".")[0]
        if part in ("emb", "gemb", "pos"):
            key = "embeddings"
        elif part == "enc":
            key = f"layer {int(name.split('.')[2]) + 1}"
        elif part == "norm":
            key = "final norm"
        elif name.startswith("pools.shared."):
            key = "shared pooling"
        else:
            continue
        groups.setdefault(key, []).append(p)
    return groups


def half_batch_grams(out, targets, groups, scaler):
    """Gradients of the two task losses, each on the even and on the odd rows of the batch.

    Four gradients (GRAD_VECTORS) with respect to the shared parameters, taken from the
    graph of the training step itself (same dropout mask; the graph is kept, so the step
    that follows is unchanged). For every parameter group the 10 distinct inner products of
    the four vectors are returned, rows of the upper triangle in order. Two halves of a
    batch share no score, so their inner products are free of the noise the two tasks have
    in common on one batch; the gradient on the whole batch is the weighted sum of the two
    halves with the returned weight of the even rows (masked_bce is a mean over labels).
    """
    params = [p for ps in groups.values() for p in ps]
    grads, share = [], {}
    for t in ("inst", "genre"):
        y, m, pw = targets[t]
        even = torch.arange(len(y), device=y.device) % 2 == 0
        for rows in (even, ~even):
            loss = masked_bce(out[t][rows], y[rows], m[rows], pw)
            grads.append(torch.autograd.grad(scaler.scale(loss), params, retain_graph=True, allow_unused=True))
        share[t] = float(m[even].sum() / m.sum().clamp(min=1.0))
    scale, gram, k = scaler.get_scale(), [], 0
    for ps in groups.values():
        vec = [torch.cat([(torch.zeros_like(p) if g[k + j] is None else g[k + j]).double().flatten()
                          for j, p in enumerate(ps)]) / scale for g in grads]
        k += len(ps)
        gram.append([float(vec[i] @ vec[j]) for i in range(4) for j in range(i, 4)])
    return [share["inst"], share["genre"]], gram


def routed_backward(parts, params, factors, scaler, inst_factors=None):
    """--genre-grad-groups: the gradients of the two task losses are taken separately; the genre
    gradient of parameter i is multiplied by factors[i], the two are added and written to .grad
    (what loss.backward() does when every factor is 1). --inst-grad-groups: the instrument
    gradient of parameter i is multiplied by inst_factors[i] in the same way."""
    gi = torch.autograd.grad(scaler.scale(parts["inst"]), params, retain_graph=True, allow_unused=True)
    gg = torch.autograd.grad(scaler.scale(parts["genre"]), params, allow_unused=True)
    if inst_factors is not None:
        gi = [u if u is None or k == 1.0 else u * k for u, k in zip(gi, inst_factors)]
    for p, u, v, f in zip(params, gi, gg, factors):
        if u is not None or v is not None:
            p.grad = u if v is None else v * f if u is None else u + v * f


def pcgrad_backward(parts, params, shared, scaler, stats):
    """--pcgrad: the gradients of the two task losses are taken separately. Over the parameters
    with shared[i] set (the encoder) each is one vector, u for the instruments and v for the
    genres. If u.v < 0, u loses its component along v and v its component along u (both taken
    from the gradients as they came), and the two are added: (1 - u.v/|u|^2) u + (1 - u.v/|v|^2) v.
    If u.v >= 0, and on every other parameter, .grad is what loss.backward() writes.
    stats counts the steps with finite gradients and the projected ones, and adds up the cosine
    of u and v and, for the projected steps, |what was taken out| / |u + v|."""
    gi = torch.autograd.grad(scaler.scale(parts["inst"]), params, retain_graph=True, allow_unused=True)
    gg = torch.autograd.grad(scaler.scale(parts["genre"]), params, allow_unused=True)
    both = [s and u is not None and v is not None for u, v, s in zip(gi, gg, shared)]
    dot = ni = ng = 0.0
    for u, v, s in zip(gi, gg, both):
        if s:
            u, v = u.double(), v.double()
            dot, ni, ng = dot + (u * v).sum(), ni + (u * u).sum(), ng + (v * v).sum()
    dot, ni, ng = float(dot), float(ni), float(ng)
    finite = math.isfinite(dot) and math.isfinite(ni) and math.isfinite(ng) and ni > 0 and ng > 0
    project = finite and dot < 0
    ci, cg = (dot / ng, dot / ni) if project else (0.0, 0.0)     # u' = u - ci v,  v' = v - cg u
    for p, u, v, s in zip(params, gi, gg, both):
        if s and project:
            p.grad = u * (1.0 - cg) + v * (1.0 - ci)
        elif u is not None or v is not None:
            p.grad = u if v is None else v if u is None else u + v
    if finite:
        stats["steps"] += 1
        stats["cos"] += dot / math.sqrt(ni * ng)
        if project:
            stats["projected"] += 1
            out, whole = ci * ci * ng + cg * cg * ni + 2 * ci * cg * dot, ni + ng + 2 * dot   # |ci v + cg u|^2, |u + v|^2
            stats["removed"] += math.sqrt(max(out, 0.0) / whole) if whole > 0 else 0.0


def separate_step(parts, sep, scaler, stats, clip=1.0):
    """--sep-opt: one optimiser step per task. sep[t] = (parameters the loss of t trains, the
    AdamW of t, its scheduler). Both gradients are taken first, at the weights before the step.
    Then, task by task, the gradient is written to .grad, unscaled, clipped as one vector and
    applied by the task's optimiser. stats adds up, per task, the norm before clipping and the
    number of clipped steps (steps with a finite norm only)."""
    tasks = list(sep)
    grads = {t: torch.autograd.grad(scaler.scale(parts[t]), sep[t][0], retain_graph=k + 1 < len(tasks), allow_unused=True)
             for k, t in enumerate(tasks)}
    for t in tasks:
        params, opt, _ = sep[t]
        for q in tasks:                       # nothing of the other task's gradient stays in .grad
            for p in sep[q][0]:
                p.grad = None
        for p, g in zip(params, grads[t]):
            p.grad = g
        scaler.unscale_(opt)
        norm = float(nn.utils.clip_grad_norm_(params, clip))
        if math.isfinite(norm):
            stats[t]["steps"] += 1
            stats[t]["norm"] += norm
            stats[t]["clipped"] += norm > clip
        scaler.step(opt)
    scaler.update()
    for t in tasks:
        sep[t][2].step()


def load_encoder(model, path):
    """Initialise the encoder from a checkpoint (pretrain_mlm.py, or the best.pt of a run);
    pooling, gates (b5) and heads stay as initialised."""
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    state = {k: v for k, v in state.items() if k.split(".")[0] in ENCODER_PARTS}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.split(".")[0] in ("pools", "heads", "gates") for k in missing), (missing, unexpected)
    return len(state)


N_FOLDS = 8


def fold_ids(split, group, seed=661):
    """Fold of every score for --fold: 0 = test and 1 = validation of the stored split, 2..7 = six
    folds of about equal size cut from its training set, -1 = always trained on.

    Work groups are kept whole. The groups build_b0_dataset.py forced into the training set
    (more than 1% of all scores) stay in every training set. The other training groups are put
    in a fixed random order and handed out in sequence, each fold being filled to a sixth of
    their scores.
    """
    n = len(split)
    uniq, inv, cnt = np.unique(group, return_inverse=True, return_counts=True)
    fold = np.full(n, -1, dtype=np.int8)
    fold[split == 2], fold[split == 1] = 0, 1
    rest = np.flatnonzero((split == 0) & (cnt[inv] <= 0.01 * n))
    order = np.random.default_rng(seed).permutation(np.unique(inv[rest]))
    before = np.cumsum(cnt[order]) - cnt[order]            # scores handed out before each group
    of_group = np.full(len(uniq), -1, dtype=np.int8)
    of_group[order] = 2 + np.minimum(before * (N_FOLDS - 2) // len(rest), N_FOLDS - 3)
    fold[rest] = of_group[inv[rest]]
    return fold


class Data:
    def __init__(self, data_dir, max_len):
        d = np.load(os.path.join(data_dir, "b0_dataset.npz"))
        self.meta = json.load(open(os.path.join(data_dir, "b0_meta.json"), encoding="utf-8"))
        self.tok = np.load(os.path.join(data_dir, "tokens.npy"))
        self.off = np.load(os.path.join(data_dir, "token_offsets.npy"))
        gpath = os.path.join(data_dir, "token_globals.npy")
        self.glob = np.load(gpath).astype(np.int64) if os.path.exists(gpath) else None
        bpath = os.path.join(data_dir, "token_bars.npy")
        self.bar = np.load(bpath) if os.path.exists(bpath) else None   # absolute bar index of every note
        assert self.bar is None or len(self.bar) == len(self.tok)
        self.max_len = max_len
        self.n_notes = np.diff(self.off)
        self.len = np.minimum(self.n_notes, max_len)
        self.split, self.group = d["split"], d["group"]
        n = len(self.split)
        inst_mask = np.ones(d["Y_inst"].shape, dtype=np.float32)
        if "piano" in self.meta["instruments"]:
            inst_mask[d["piano_status"] == "contradicted", self.meta["instruments"].index("piano")] = 0
        genre_mask = np.repeat(d["genre_mask"][:, None].astype(np.float32), d["Y_genre"].shape[1], 1)
        self.Y = {"inst": d["Y_inst"].astype(np.float32), "genre": d["Y_genre"].astype(np.float32)}
        self.M = {"inst": inst_mask, "genre": genre_mask}        # evaluation masks
        self.Mtrain = {k: v.copy() for k, v in self.M.items()}   # may be thinned for label efficiency
        self.tags = {"inst": self.meta["instruments"], "genre": self.meta["genres"]}
        assert len(self.off) == n + 1

    def use_fold(self, r):
        """--fold R: fold R becomes the test set, fold R + 1 the validation set, the rest is trained on."""
        fold = fold_ids(self.split, self.group)
        self.split = np.where(fold == r, 2, np.where(fold == (r + 1) % N_FOLDS, 1, 0)).astype(self.split.dtype)

    def thin_train_labels(self, task, frac, seed):
        """Keep `task` labels for a random `frac` of the train scores that have them.

        Sampling is over scores, not groups: group sizes are very uneven (one merged
        group holds thousands of scores), so sampling groups would make the label
        budget swing wildly between seeds. Only the train split is touched.
        """
        if frac >= 1:
            return
        has = np.flatnonzero((self.split == 0) & (self.Mtrain[task].sum(1) > 0))
        rng = np.random.default_rng(1000 + seed)
        drop = rng.permutation(has)[max(1, int(round(frac * len(has)))):]
        self.Mtrain[task][drop] = 0

    def shuffle_train_labels(self, task, seed):
        """Control (--shuffle-inst-labels): every train score gets the labels and the label mask of
        another train score (one permutation of the rows). Tag frequencies and co-occurrences in the
        training set stay as they are; what a score's labels say about that score is lost.
        Validation and test rows are not touched. Returns the number of train scores whose label
        row changed."""
        rows = np.flatnonzero(self.split == 0)
        perm = np.random.default_rng(2000 + seed).permutation(rows)
        before = self.Y[task][rows].copy()
        self.Y[task][rows] = self.Y[task][perm]
        self.Mtrain[task][rows] = self.Mtrain[task][perm]
        return int((self.Y[task][rows] != before).any(1).sum())

    def restrict_train_columns(self, task, keep, drop):
        """--genre-keep / --genre-drop: the training mask of `task` keeps only the columns named in
        `keep`, or loses the columns named in `drop` (comma-separated tags; one of the two). The
        evaluation mask is not touched. Returns which columns the loss still covers."""
        named = np.zeros(len(self.tags[task]), dtype=bool)
        named[[self.tags[task].index(t) for t in (keep or drop).split(",")]] = True
        active = named if keep else ~named
        assert 0 < active.sum() < len(active)
        self.Mtrain[task][:, ~active] = 0
        return active

    def train_items(self, chunk, rng):
        """One random window per score."""
        return [(int(i), int(rng.integers(0, self.n_notes[i] - self.max_len + 1))
                 if self.n_notes[i] > self.max_len else 0) for i in chunk]

    def eval_items(self, idx, k):
        """Up to k evenly spaced windows per score: [(row, score, start), ...]."""
        items = []
        for r, i in enumerate(idx):
            n = int(self.n_notes[i])
            starts = [0] if n <= self.max_len else \
                np.unique(np.linspace(0, n - self.max_len, k).round().astype(int)).tolist()
            items += [(r, int(i), int(s)) for s in starts]
        return items

    def collate(self, items, train, rng, device):
        """items: [(score, start), ...] -> note tokens, padding mask, score-level tokens."""
        segs = []
        for i, start in items:
            lo = self.off[i] + start
            seg = self.tok[lo: min(lo + self.max_len, self.off[i + 1])].astype(np.int64)
            seg[0, 0] = 0
            if train:  # part indices carry grouping only, never an ordering
                seg[:, TRACK_FIELD] = rng.permutation(16)[seg[:, TRACK_FIELD]]
            if self.bar is not None:   # sixth column: bar index counted from the first note of the window
                bar = self.bar[lo: lo + len(seg)].astype(np.int64)
                seg = np.concatenate([seg, np.clip(bar - bar[0], 0, MAX_BARS - 1)[:, None]], 1)
            segs.append(seg)
        width = max(len(s) for s in segs)
        x = np.zeros((len(segs), width, segs[0].shape[1]), dtype=np.int64)
        pad = np.ones((len(segs), width), dtype=bool)
        for b, seg in enumerate(segs):
            x[b, : len(seg)] = seg
            pad[b, : len(seg)] = False
        g = None if self.glob is None else torch.from_numpy(self.glob[[i for i, _ in items]]).to(device)
        return torch.from_numpy(x).to(device), torch.from_numpy(pad).to(device), g

    def batches(self, idx, bs, shuffle, rng):
        key = self.len[idx] * (rng.uniform(0.85, 1.15, len(idx)) if shuffle else 1.0)
        order = idx[np.argsort(key, kind="stable")]
        chunks = [order[i: i + bs] for i in range(0, len(order), bs)]
        if shuffle:
            chunks = [chunks[i] for i in rng.permutation(len(chunks))]
        return chunks


def drop_input(kind):
    """--drop-input: a function (note tokens, padding mask) -> note tokens without one kind of
    information. The same three changes as in input_ablation.py."""
    def part(x, pad):          # all notes in one part
        x = x.clone()
        x[..., TRACK_FIELD] = 0
        return x

    def register(x, pad):      # pitch classes kept, octaves removed
        x = x.clone()
        x[..., PITCH_FIELD] = torch.where(pad, x[..., PITCH_FIELD], 60 + x[..., PITCH_FIELD] % 12)
        return x

    def duration(x, pad):      # every duration replaced by the most frequent one of the window
        counts = torch.zeros(x.size(0), FIELD_SIZES[DUR_FIELD], dtype=torch.long, device=x.device)
        counts.scatter_add_(1, x[..., DUR_FIELD], (~pad).long())
        x = x.clone()
        x[..., DUR_FIELD] = torch.where(pad, x[..., DUR_FIELD],
                                        counts.argmax(1, keepdim=True).expand(-1, x.size(1)))
        return x

    return {"part": part, "register": register, "duration": duration}[kind]


def group_statistics(x, pad, level):
    """Targets of --aux-target for every note of a batch: four statistics of the group the note
    belongs to, where the group is its part (level "part") or the whole window ("score").

        0  mean pitch of the group
        1  standard deviation of its pitches
        2  mean log duration (durations in 1/12 quarter notes)
        3  log(notes of the group / (quarter notes the window covers + 1))

    Returns the statistics [B, T, 4] and a mask [B, T] of the notes that count: real notes in a
    group of at least 8 notes. Uses the note fields only, so it is the same before and after
    the part indices are permuted."""
    live = (~pad).float()
    gid = x[..., TRACK_FIELD] if level == "part" else torch.zeros_like(x[..., TRACK_FIELD])
    pitch, logdur = x[..., PITCH_FIELD].float() - 60.0, torch.log1p(x[..., DUR_FIELD].float())   # centred: exact sums in float32

    def total(v):
        return live.new_zeros(x.size(0), FIELD_SIZES[TRACK_FIELD]).scatter_add(1, gid, v * live)
    count = total(torch.ones_like(live))
    n = count.clamp(min=1.0)
    mean = total(pitch) / n
    sd = (total(pitch * pitch) / n - mean * mean).clamp(min=0.0).sqrt()
    quarters = (x[..., 0].float() * live).sum(1, keepdim=True) / 12.0
    stats = torch.stack([mean + 60.0, sd, total(logdur) / n, torch.log(n / (quarters + 1.0))], -1)
    return (stats.gather(1, gid.unsqueeze(-1).expand(-1, -1, N_AUX)), (count.gather(1, gid) >= 8) & ~pad)


def part_context(x, pad, shuffled=False):
    """--part-context: the note tokens with two more columns (CTX_FIELD, CTX_FIELD + 1), both
    relative to the previous note of the same part inside the window:

        pitch step   pitch minus the pitch of that note, clipped to -24..24, stored as 0..48
        onset gap    onset minus its onset in 1/12 quarter notes, clipped to 0..95

    The last index of each column says that the part has no earlier note in the window. With
    `shuffled` the notes are first handed to pseudo-random groups of the same sizes as the
    parts (Tagger.shuffled, the grouping of --shuffle-parts): the same kind of field, taken
    from a note that is in general not of the same part."""
    assert x.size(-1) == CTX_FIELD, "part_context: the note tokens need the bar column (token_bars.npy)"
    B, T = pad.shape
    gid = x[..., TRACK_FIELD]
    if shuffled:
        gid = Tagger.shuffled(gid, x, pad)
    pos = torch.arange(T, device=x.device).expand(B, T)
    onset = (x[..., 0] * (~pad)).cumsum(1)
    prev = torch.full_like(gid, -1)
    for k in range(FIELD_SIZES[TRACK_FIELD]):
        own = (gid == k) & ~pad
        last = torch.where(own, pos, torch.full_like(pos, -1)).cummax(1).values   # last note of group k up to here
        before = torch.cat([last.new_full((B, 1), -1), last[:, :-1]], 1)          # ... strictly before here
        prev = torch.where(own, before, prev)
    has, j = prev >= 0, prev.clamp(min=0)
    step = (x[..., PITCH_FIELD] - x[..., PITCH_FIELD].gather(1, j)).clamp(-24, 24) + 24
    gap = (onset - onset.gather(1, j)).clamp(0, 95)
    step = torch.where(has, step, torch.full_like(step, CTX_SIZES[0] - 1))
    gap = torch.where(has, gap, torch.full_like(gap, CTX_SIZES[1] - 1))
    return torch.cat([x, step.unsqueeze(-1), gap.unsqueeze(-1)], -1)


@torch.no_grad()
def aux_scale(data, level, device, n=2000, bs=128):
    """Mean and standard deviation of the four statistics of group_statistics() over the notes
    that count, in the first window of a fixed sample of train scores (the same for every seed)."""
    rows = np.random.default_rng(3000).permutation(np.flatnonzero(data.split == 0))[:n]
    s1 = s2 = cnt = 0.0
    for b in range(0, len(rows), bs):
        x, pad, _ = data.collate([(int(i), 0) for i in rows[b: b + bs]], False, None, device)
        v, ok = group_statistics(x, pad, level)
        v = v[ok].double()
        s1, s2, cnt = s1 + v.sum(0), s2 + (v * v).sum(0), cnt + len(v)
    mean = s1 / cnt
    return mean.float(), (s2 / cnt - mean * mean).clamp(min=1e-8).sqrt().float()


def masked_bce(logits, y, m, pos_weight):
    loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight, reduction="none")
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def per_tag_ap(Y, M, S):
    out = []
    for j in range(Y.shape[1]):
        r = M[:, j] > 0
        out.append(average_precision_score(Y[r, j], S[r, j]) if Y[r, j].sum() > 0 else float("nan"))
    return np.array(out)


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    return float(cands[int(np.argmax([f1_score(y, s >= t, zero_division=0) for t in cands]))])


def full_metrics(tags, Yv, Mv, Sv, Yt, Mt, St):
    ap = per_tag_ap(Yt, Mt, St)
    f1, tp, fp, fn = [], 0, 0, 0
    for j in range(len(tags)):
        rv, rt = Mv[:, j] > 0, Mt[:, j] > 0
        pred = St[rt, j] >= best_threshold(Yv[rv, j], Sv[rv, j])
        y = Yt[rt, j] > 0
        f1.append(f1_score(y, pred, zero_division=0))
        tp += int((pred & y).sum()); fp += int((pred & ~y).sum()); fn += int((~pred & y).sum())
    return {"macro_ap": float(np.nanmean(ap)), "macro_ap_top5": float(np.nanmean(ap[:5])),
            "macro_f1": float(np.mean(f1)), "micro_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "per_tag": {t: {"support": int((Yt[:, j] * Mt[:, j]).sum()), "ap": float(ap[j]), "f1": float(f1[j])}
                        for j, t in enumerate(tags)}}


@torch.no_grad()
def predict(model, data, idx, device, windows=4, bs=128, transform=None, gates=None):
    """Score-level probabilities: mean over up to `windows` evenly spaced windows.
    `transform(x, pad)` may change the note tokens first (input_ablation.py).
    A dict passed as `gates` receives, for every fused read-out of b5, the gate values of
    each score (mean over its windows; weight of the first view per tag)."""
    model.eval()
    total = {t: np.zeros((len(idx), len(data.tags[t])), dtype=np.float64) for t in model.heads}
    gsum = {}
    count = np.zeros(len(idx))
    items = sorted(data.eval_items(idx, windows), key=lambda it: min(data.n_notes[it[1]] - it[2], data.max_len))
    for b in range(0, len(items), bs):
        chunk = items[b: b + bs]
        x, pad, g = data.collate([(i, s) for _, i, s in chunk], False, None, device)
        if transform is not None:
            x = transform(x, pad)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x, pad, g)
        rows = [r for r, _, _ in chunk]
        np.add.at(count, rows, 1)
        for t in out:
            np.add.at(total[t], rows, torch.sigmoid(out[t].float()).cpu().numpy())
        if gates is not None:
            for t, v in getattr(model, "last_gate", {}).items():
                np.add.at(gsum.setdefault(t, np.zeros((len(idx), v.shape[1]))), rows, v.float().cpu().numpy())
    if gates is not None:
        gates.update({t: (v / count[:, None]).astype(np.float32) for t, v in gsum.items()})
    return {t: (total[t] / count[:, None]).astype(np.float32) for t in total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["b1_inst", "b1_genre", "b2", "b3", "b4", "b4_inst", "b4_genre",
                                                       "b5", "b5_inst", "b5_genre"])
    ap.add_argument("--inst-view", default=None, choices=VIEWS, help="b5, b5_inst: read-out of the instrument head (default part)")
    ap.add_argument("--genre-view", default=None, choices=VIEWS, help="b5, b5_genre: read-out of the genre head (default bar)")
    ap.add_argument("--shared-views", action="store_true",
                    help="b5 with both views part+bar: one part and one bar read-out shared by the two tasks")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-windows", type=int, default=4)
    ap.add_argument("--no-globals", action="store_true", help="drop the tempo / time-signature / key token")
    ap.add_argument("--genre-weight", type=float, default=1.0)
    ap.add_argument("--genre-frac", type=float, default=1.0)
    ap.add_argument("--inst-frac", type=float, default=1.0)
    ap.add_argument("--mimic-genre-frac", type=float, default=1.0,
                    help="b1_inst control: train on the example multiset of a joint model at this --genre-frac")
    ap.add_argument("--mimic-inst-frac", type=float, default=1.0,
                    help="b1_genre only: train on the example multiset of a joint model at this --inst-frac")
    ap.add_argument("--shuffle-groups", action="store_true",
                    help="b4 control: parts and bars are replaced by random groups of the same sizes")
    ap.add_argument("--shared-layers", type=int, default=0,
                    help="b3: share only the lower K encoder layers (0 = all of them, the default)")
    ap.add_argument("--shuffle-parts", action="store_true",
                    help="b4 control: random groups instead of parts in the instrument branch only")
    ap.add_argument("--shuffle-bars", action="store_true",
                    help="b4 control: random groups instead of bars in the genre branch only")
    ap.add_argument("--grad-cos-every", type=int, default=0,
                    help="joint models: every N steps compare the task gradients on the shared parameters")
    ap.add_argument("--genre-grad-groups", default="",
                    help="b2 / b3: rescale the gradient of the genre loss on these groups of the shared parameters "
                         "(comma list of emb, 1..6, norm, pool; enc = the encoder; all = enc and, in b2, the shared pooling)")
    ap.add_argument("--genre-grad-scale", type=float, default=0.0,
                    help="the factor for --genre-grad-groups (0: the genre loss does not train them)")
    ap.add_argument("--genre-grad-epochs", default="",
                    help='"A-B": --genre-grad-groups applies in epochs A..B only (default: all epochs)')
    ap.add_argument("--inst-grad-groups", default="",
                    help="b3: as --genre-grad-groups, for the gradient of the instrument loss")
    ap.add_argument("--inst-grad-scale", type=float, default=0.0,
                    help="the factor for --inst-grad-groups (0: the instrument loss does not train them)")
    ap.add_argument("--shuffle-inst-labels", action="store_true",
                    help="b3 control: the instrument labels of the train scores are permuted over the scores")
    ap.add_argument("--shuffle-genre-labels", action="store_true",
                    help="b3 control: the genre labels of the train scores are permuted over the scores")
    ap.add_argument("--genre-keep", default="", help="b3: the genre loss covers only these genre tags (comma-separated)")
    ap.add_argument("--genre-drop", default="", help="b3: the genre loss covers all genre tags but these (comma-separated)")
    ap.add_argument("--sep-opt", action="store_true",
                    help="b3: one AdamW per task, each with its own statistics of the shared encoder and its own clipping")
    ap.add_argument("--enc-lr-scale", type=float, default=1.0,
                    help="single-task model: learning rate of the encoder relative to the pooling layer and head")
    ap.add_argument("--pcgrad", action="store_true",
                    help="b3: PCGrad on the shared encoder (opposing components of the two task gradients are projected out)")
    ap.add_argument("--drop-input", default="", choices=["", "part", "register", "duration"],
                    help="train and evaluate without one kind of information (see the docstring)")
    ap.add_argument("--aux-target", default="", choices=["", "part", "score"],
                    help="b1_inst / b3: auxiliary head on the note states, see the docstring")
    ap.add_argument("--aux-weight", type=float, default=0.5, help="weight of the auxiliary loss of --aux-target")
    ap.add_argument("--part-context", default="", choices=["", "real", "shuffled"],
                    help="b1_inst / b3: two more input fields relative to the previous note of the same part")
    ap.add_argument("--fold", type=int, default=-1, choices=range(-1, N_FOLDS),
                    help="cross-fitting: test on fold R, validate on fold R + 1 (see fold_ids); default: the stored split")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap the number of train scores")
    ap.add_argument("--init", default="", help="checkpoint to initialise the encoder from (pretrain_mlm.py, or a best.pt)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="single-task models with --init: train the pooling layer and the head only")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)

    data = Data(a.data, a.max_len)
    if a.fold >= 0:
        assert not a.init, "--fold: models without pretraining only (the pretraining corpus follows the stored split)"
        data.use_fold(a.fold)
        print(f"fold {a.fold}: train {(data.split == 0).sum()}, validation {(data.split == 1).sum()}, "
              f"test {(data.split == 2).sum()} scores", flush=True)
    use_globals = not a.no_globals
    assert data.glob is not None or not use_globals, "token_globals.npy missing: rerun build_tokens.py"
    data.thin_train_labels("genre", a.genre_frac, a.seed)
    data.thin_train_labels("inst", a.inst_frac, a.seed)
    if a.shuffle_inst_labels:
        assert a.model == "b3" and a.genre_frac >= 1 and a.inst_frac >= 1, "--shuffle-inst-labels: b3 with all labels"
        moved = data.shuffle_train_labels("inst", a.seed)
        print(f"instrument labels permuted over the {(data.split == 0).sum()} train scores "
              f"({moved} scores have a changed label row)", flush=True)
    if a.shuffle_genre_labels:
        assert a.model == "b3" and a.genre_frac >= 1 and a.inst_frac >= 1 and not a.shuffle_inst_labels, \
            "--shuffle-genre-labels: b3 with all labels"
        moved = data.shuffle_train_labels("genre", a.seed)
        print(f"genre labels permuted over the {(data.split == 0).sum()} train scores "
              f"({moved} scores have a changed label row)", flush=True)
    genre_active = None   # --genre-keep / --genre-drop: the genre columns the loss covers
    if a.genre_keep or a.genre_drop:
        assert a.model == "b3" and a.genre_frac >= 1 and a.inst_frac >= 1 and not (a.genre_keep and a.genre_drop) \
            and not (a.shuffle_genre_labels or a.shuffle_inst_labels), "--genre-keep / --genre-drop: one of them, b3 with all labels"
        genre_active = data.restrict_train_columns("genre", a.genre_keep, a.genre_drop)
        print("genre loss on " + ", ".join(t for t, k in zip(data.tags["genre"], genre_active) if k) + "; not on "
              + ", ".join(t for t, k in zip(data.tags["genre"], genre_active) if not k), flush=True)
    assert not a.model.startswith(("b4", "b5")) or data.bar is not None, "token_bars.npy missing: run build_bars.py"
    if a.model.startswith("b5"):   # the defaults are b4's read-outs; stored in the config as used
        a.inst_view, a.genre_view = a.inst_view or "part", a.genre_view or "bar"
        assert not a.shared_views or (a.model == "b5" and a.inst_view == a.genre_view == "part+bar"), \
            "--shared-views: b5 with both views part+bar"
    else:
        assert a.inst_view is None and a.genre_view is None and not a.shared_views, "--inst-view / --genre-view: b5 models only"
    assert a.model.startswith("b4") or not (a.shuffle_groups or a.shuffle_parts or a.shuffle_bars), \
        "the shuffled groups are controls for b4 only"
    assert not a.shared_layers or (a.model == "b3" and 1 <= a.shared_layers < a.layers and not a.init), \
        "--shared-layers: b3 without --init, 1 <= K < number of layers"
    model = build_model(vars(a), {t: len(v) for t, v in data.tags.items()}).to(device)
    tasks = {t: len(data.tags[t]) for t in model.heads}
    assert len(tasks) == 2 or not a.grad_cos_every, "--grad-cos-every needs a joint model"
    assert not a.drop_input or not a.model.startswith(("b4", "b5")), "--drop-input: models with flat pooling only"
    drop = drop_input(a.drop_input) if a.drop_input else None
    if a.aux_target or a.part_context:
        assert a.model in ("b1_inst", "b3") and not (a.aux_target and a.part_context) and not (
            a.drop_input or a.init or a.freeze_encoder or a.shared_layers or a.grad_cos_every or a.genre_grad_groups
            or a.inst_grad_groups or a.pcgrad or a.shuffle_inst_labels or a.no_globals), \
            "--aux-target / --part-context: plain b1_inst or b3, one of the two"
    if a.part_context:   # applied to every batch, in training and in evaluation (as --drop-input is)
        assert data.bar is not None, "--part-context needs token_bars.npy"
        drop = lambda x, pad: part_context(x, pad, a.part_context == "shuffled")   # noqa: E731
        print(f"part context: pitch step and onset gap to the previous note of the same "
              f"{'pseudo-random group' if a.part_context == 'shuffled' else 'part'}", flush=True)
    aux = None   # --aux-target: (mean, standard deviation) of the four targets
    if a.aux_target:
        aux = aux_scale(data, a.aux_target, device)
        print(f"auxiliary target: statistics of the {a.aux_target}, weight {a.aux_weight:g}; mean "
              f"{[round(float(v), 3) for v in aux[0]]}, sd {[round(float(v), 3) for v in aux[1]]}", flush=True)
    route = None   # (parameters, factor of the genre gradient per parameter, first epoch, last epoch[, instrument factors])
    if a.genre_grad_groups:
        assert a.model in ("b2", "b3", "b4") and not a.shared_layers and not a.grad_cos_every, \
            "--genre-grad-groups: plain b2, b3 or b4"
        assert not a.inst_grad_groups, "--genre-grad-groups and --inst-grad-groups: one at a time"
        names = {"emb": "embeddings", "norm": "final norm", "pool": "shared pooling",
                 **{str(k): f"layer {k}" for k in range(1, a.layers + 1)}}
        enc = grad_groups(model)   # b2: the shared pooling layer is the last group
        chosen = (list(enc) if a.genre_grad_groups == "all"
                  else [k for k in enc if k != "shared pooling"] if a.genre_grad_groups == "enc"
                  else [names[k] for k in a.genre_grad_groups.split(",")])
        scaled = {id(p) for k in chosen for p in enc[k]}
        params = list(model.parameters())
        first, last = map(int, a.genre_grad_epochs.split("-")) if a.genre_grad_epochs else (1, a.epochs)
        route = (params, [a.genre_grad_scale if id(p) in scaled else 1.0 for p in params], first, last)
        print(f"genre gradient x {a.genre_grad_scale:g} on {', '.join(chosen)} "
              f"({sum(p.numel() for p in params if id(p) in scaled):,} parameters), epochs {first}-{last}", flush=True)
    if a.inst_grad_groups:
        assert a.model == "b3" and a.inst_grad_groups == "all" and not a.shared_layers and not a.grad_cos_every, \
            "--inst-grad-groups: plain b3, all groups"
        enc = grad_groups(model)
        scaled = {id(p) for ps in enc.values() for p in ps}
        params = list(model.parameters())
        route = (params, [1.0] * len(params), 1, a.epochs, [a.inst_grad_scale if id(p) in scaled else 1.0 for p in params])
        print(f"instrument gradient x {a.inst_grad_scale:g} on {', '.join(enc)} "
              f"({sum(p.numel() for p in params if id(p) in scaled):,} parameters), epochs 1-{a.epochs}", flush=True)
    pc = None      # --pcgrad: (parameters, which of them belong to the shared encoder, statistics of the current epoch)
    if a.pcgrad:
        assert a.model == "b3" and not (a.shared_layers or a.grad_cos_every or a.genre_grad_groups or a.inst_grad_groups), \
            "--pcgrad: plain b3"
        enc_ids = {id(p) for ps in grad_groups(model).values() for p in ps}
        params = list(model.parameters())
        pc = (params, [id(p) in enc_ids for p in params], {})
        print(f"pcgrad on the shared encoder ({sum(p.numel() for p in params if id(p) in enc_ids):,} parameters)", flush=True)
    if a.init:
        print(f"encoder initialised from {a.init}: {load_encoder(model, a.init)} tensors", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    fixed = None   # --freeze-encoder: (the encoder parameters, a copy of their values at the start)
    if a.freeze_encoder:
        assert a.init and a.model in SINGLE_TASK and not a.drop_input, "--freeze-encoder: single-task model with --init"
        enc_params = [p.requires_grad_(False) for n, p in model.named_parameters() if n.split(".")[0] in ENCODER_PARTS]
        fixed = (enc_params, [p.detach().clone() for p in enc_params])
        print(f"encoder frozen: {sum(p.numel() for p in enc_params):,} parameters fixed, "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trained", flush=True)

    # a score is a training example if at least one of the model's tasks has a label for it
    usable = np.zeros(len(data.split), dtype=bool)
    for t in tasks:
        usable |= data.Mtrain[t].sum(1) > 0
    tr = np.flatnonzero((data.split == 0) & usable)
    if a.max_train:
        tr = rng.permutation(tr)[: a.max_train]
    n_distinct = {t: int((data.Mtrain[t][tr].sum(1) > 0).sum()) for t in tasks}
    if "genre" in tasks and a.genre_frac < 1:
        # Label efficiency: keep the number of genre-supervised examples per epoch equal to
        # the full-label setting and vary only how many DISTINCT scores they come from.
        # The independent genre model repeats its small labelled set; the joint models see
        # every score once (instrument labels) plus extra copies of the genre-labelled ones.
        # With --genre-frac 1 nothing is repeated, so this reduces to the main comparison.
        full = int(((data.split == 0) & (data.M["genre"].sum(1) > 0)).sum())
        lab = rng.permutation(tr[data.Mtrain["genre"][tr].sum(1) > 0])
        if list(tasks) == ["genre"]:
            tr = np.resize(lab, full)
        else:
            tr = np.concatenate([tr, np.resize(lab, max(full - len(lab), 0))])
    if "inst" in tasks and a.inst_frac < 1:
        # The mirror experiment (instrument labels scarce, genre labels complete), same rule:
        # as many instrument-supervised examples per epoch as with all labels.
        full = int(((data.split == 0) & (data.M["inst"].sum(1) > 0)).sum())
        lab = rng.permutation(tr[data.Mtrain["inst"][tr].sum(1) > 0])
        if list(tasks) == ["inst"]:
            tr = np.resize(lab, full)
        else:
            tr = np.concatenate([tr, np.resize(lab, max(full - len(lab), 0))])
    if a.mimic_genre_frac < 1:
        # Control: the instrument-only model on the example multiset a joint model sees at
        # --genre-frac f (every train score once, plus the extra copies of the scores that
        # keep their genre label). Genre labels are not used; only the repetition is copied.
        assert a.model == "b1_inst" and a.genre_frac >= 1 and a.inst_frac >= 1
        data.thin_train_labels("genre", a.mimic_genre_frac, a.seed)     # same scores as in the joint run
        tr_all = np.flatnonzero(data.split == 0)
        full = int(((data.split == 0) & (data.M["genre"].sum(1) > 0)).sum())
        lab = rng.permutation(tr_all[data.Mtrain["genre"][tr_all].sum(1) > 0])
        tr = np.concatenate([tr, np.resize(lab, max(full - len(lab), 0))])
    if a.mimic_inst_frac < 1:
        # Mirror of the control above: the genre-only model on the example multiset a joint
        # model sees at --inst-frac f (the scores that keep a label of either task once, plus
        # the extra copies of the scores that keep their instrument label). Scores without a
        # genre label add nothing to the loss; they are kept so that the number of updates
        # and the schedule are those of the joint run.
        assert a.model == "b1_genre" and a.genre_frac >= 1 and a.inst_frac >= 1 and not a.max_train
        Mi = (data.M["inst"].sum(1) > 0).copy()
        has = np.flatnonzero((data.split == 0) & Mi)                    # as Data.thin_train_labels
        Mi[np.random.default_rng(1000 + a.seed).permutation(has)[max(1, int(round(a.mimic_inst_frac * len(has)))):]] = False
        tr = np.flatnonzero((data.split == 0) & ((data.Mtrain["genre"].sum(1) > 0) | Mi))
        full = int(((data.split == 0) & (data.M["inst"].sum(1) > 0)).sum())
        lab = rng.permutation(tr[Mi[tr]])
        tr = np.concatenate([tr, np.resize(lab, max(full - len(lab), 0))])
    va, te = np.flatnonzero(data.split == 1), np.flatnonzero(data.split == 2)

    Y = {t: torch.from_numpy(data.Y[t]).to(device) for t in tasks}
    Mtr = {t: torch.from_numpy(data.Mtrain[t]).to(device) for t in tasks}
    pos_weight = {}
    for t in tasks:  # sqrt-balanced positives, capped, computed on the labels actually used
        m, y = data.Mtrain[t][tr], data.Y[t][tr]
        pos = (y * m).sum(0)
        pos_weight[t] = torch.tensor(np.clip(np.sqrt((m.sum(0) - pos) / np.maximum(pos, 1)), 1, 10),
                                     dtype=torch.float32, device=device)
    weight = {"inst": 1.0, "genre": a.genre_weight}

    steps_per_epoch = math.ceil(len(tr) / a.bs)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda")
    schedule = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))   # noqa: E731
    plain = not (a.init or a.freeze_encoder or a.shared_layers or a.grad_cos_every or a.genre_grad_groups or a.inst_grad_groups
                 or a.pcgrad or a.aux_target or a.part_context or a.drop_input or a.genre_keep or a.genre_drop)
    is_enc = lambda name: name.split(".")[0] in ENCODER_PARTS   # noqa: E731
    if a.enc_lr_scale != 1.0:   # the same AdamW with two parameter groups
        assert a.model in SINGLE_TASK and plain and a.enc_lr_scale > 0, "--enc-lr-scale: plain single-task model"
        opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if is_enc(n)], "lr": a.lr * a.enc_lr_scale},
                                 {"params": [p for n, p in model.named_parameters() if not is_enc(n)]}],
                                lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        print(f"encoder learning rate x {a.enc_lr_scale:g} ({sum(p.numel() for p in opt.param_groups[0]['params']):,} parameters; "
              f"{sum(p.numel() for p in opt.param_groups[1]['params']):,} at the full rate)", flush=True)
    sep = None   # --sep-opt: per task (the parameters its loss trains, its AdamW, its scheduler); and the statistics of the epoch
    if a.sep_opt:
        assert a.model == "b3" and plain and a.enc_lr_scale == 1.0 and list(tasks) == ["inst", "genre"], "--sep-opt: plain b3"
        enc_params = [p for n, p in model.named_parameters() if is_enc(n)]
        own = {t: [p for n, p in model.named_parameters() if n.split(".")[:2] in (["pools", t], ["heads", t])] for t in tasks}
        assert len(enc_params) + sum(len(v) for v in own.values()) == len(list(model.parameters())), "--sep-opt: unassigned parameters"
        sep, sep_stats = {}, {t: {} for t in tasks}
        for t in tasks:   # the encoder is decayed once per step, by the instrument optimiser
            o = torch.optim.AdamW([{"params": enc_params, "weight_decay": a.wd if t == "inst" else 0.0}, {"params": own[t]}],
                                  lr=a.lr, weight_decay=a.wd)
            sep[t] = (enc_params + own[t], o, torch.optim.lr_scheduler.LambdaLR(o, schedule))
        print(f"one AdamW per task: {sum(p.numel() for p in enc_params):,} encoder parameters in both, own parameters "
              + ", ".join(f"{t} {sum(p.numel() for p in own[t]):,}" for t in tasks), flush=True)

    log = {"config": vars(a), "n_params": n_params,
           "n_trained": sum(p.numel() for p in model.parameters() if p.requires_grad), "n_train": int(len(tr)),
           "n_train_labelled": {t: int((data.Mtrain[t][tr].sum(1) > 0).sum()) for t in tasks},
           "n_distinct_labelled": n_distinct,
           "epochs": [], "best": {}}
    if aux:
        log["aux"] = {"target": a.aux_target, "weight": a.aux_weight, "mean": aux[0].tolist(), "sd": aux[1].tolist()}
    if a.model.startswith("b5"):
        print("read-outs: " + ", ".join(f"{t} {model.views[t]}" for t in tasks) +
              (" (part and bar read-outs shared by both tasks)" if a.shared_views else ""), flush=True)
    print(f"{a.model} seed={a.seed} params={n_params / 1e6:.2f}M train={len(tr)} "
          f"labelled={log['n_train_labelled']} distinct={n_distinct} steps/epoch={steps_per_epoch} "
          f"globals={use_globals} eval_windows={a.eval_windows}", flush=True)
    best_val, best_mean = {t: -1.0 for t in tasks}, -1.0
    step, groups = 0, grad_groups(model) if a.grad_cos_every else None
    grad_log = {"step": [], "epoch": [], "share": [], "gram": []}

    for epoch in range(1, a.epochs + 1):
        model.train()
        if a.freeze_encoder:
            model.enc.eval()   # no dropout inside the fixed encoder
        t0, run, run_aux = time.time(), {t: [] for t in tasks}, []
        if pc:
            pc[2].update(steps=0, projected=0, cos=0.0, removed=0.0)
        if sep:
            for t in tasks:
                sep_stats[t].update(steps=0, norm=0.0, clipped=0)
        for chunk in data.batches(tr, a.bs, True, rng):
            x, pad, g = data.collate(data.train_items(chunk, rng), True, rng, device)
            if drop:
                x = drop(x, pad)
            ids = torch.from_numpy(chunk).to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x, pad, g)
                if aux:   # the note states without the leading score token
                    aux_out = model.aux(model.states[0][:, int(use_globals):])
            loss, parts = 0.0, {}
            for t in tasks:
                lt = masked_bce(out[t], Y[t][ids], Mtr[t][ids], pos_weight[t])
                run[t].append(lt.item())
                parts[t] = weight[t] * lt
                loss = loss + parts[t]
            if aux:
                target, counts = group_statistics(x, pad, a.aux_target)
                target = ((target - aux[0]) / aux[1]).clamp(-5.0, 5.0)
                la = ((aux_out.float() - target) ** 2).mean(-1)[counts].mean() if counts.any() else aux_out.sum() * 0.0
                run_aux.append(la.item())
                loss = loss + a.aux_weight * la
            if groups and step % a.grad_cos_every == 0:
                share, gram = half_batch_grams(out, {t: (Y[t][ids], Mtr[t][ids], pos_weight[t]) for t in tasks},
                                               groups, scaler)
                for k, v in zip(("step", "epoch", "share", "gram"), (step, epoch, share, gram)):
                    grad_log[k].append(v)
            step += 1
            if sep:   # one optimiser per task; scaler update and schedulers inside
                separate_step(parts, sep, scaler, sep_stats)
                continue
            opt.zero_grad(set_to_none=True)
            if route and route[2] <= epoch <= route[3]:
                routed_backward(parts, route[0], route[1], scaler, *route[4:])
            elif pc:
                pcgrad_backward(parts, pc[0], pc[1], scaler, pc[2])
            else:
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        train_time = time.time() - t0

        sv = predict(model, data, va, device, a.eval_windows, transform=drop)
        row = {"epoch": epoch, "train_sec": round(train_time, 1),
               "loss": {t: float(np.mean(run[t])) for t in tasks}, "val_macro_ap": {}}
        if aux:
            row["aux_loss"] = float(np.mean(run_aux))
        st, gt, select = None, {}, {}
        for t in tasks:
            tag_ap = per_tag_ap(data.Y[t][va], data.M[t][va], sv[t])
            v = select[t] = float(np.nanmean(tag_ap))
            row["val_macro_ap"][t] = v
            if t == "genre" and genre_active is not None:   # selection on the columns the loss covers
                select[t] = float(np.nanmean(tag_ap[genre_active]))
                row["val_genre"] = {"macro_ap_active": select[t], "ap_per_tag": [float(x) for x in tag_ap]}
            if select[t] > best_val[t]:
                best_val[t] = select[t]
                st = st or predict(model, data, te, device, a.eval_windows, transform=drop, gates=gt)
                np.save(os.path.join(a.out, f"test_scores_{t}.npy"), st[t])  # for paired tests
                log["best"][t] = {"epoch": epoch, "val_macro_ap": v,
                                  "test": full_metrics(data.tags[t], data.Y[t][va], data.M[t][va], sv[t],
                                                       data.Y[t][te], data.M[t][te], st[t])}
                if t in gt:   # b5, fused read-out: gate values on the test scores of this epoch
                    np.save(os.path.join(a.out, f"test_gate_{t}.npy"), gt[t])
                    log["best"][t]["gate_mean_per_tag"] = [round(float(x), 4) for x in gt[t].mean(0)]
        mean_val = float(np.mean(list(select.values())))
        if mean_val > best_mean:
            best_mean = mean_val
            torch.save({"model": model.state_dict(), "config": vars(a), "epoch": epoch},
                       os.path.join(a.out, "best.pt"))
        log["epochs"].append(row)
        print(f"epoch {epoch:2d}  {train_time:5.0f}s  loss " +
              " ".join(f"{t}={row['loss'][t]:.4f}" for t in tasks) + "  val mAP " +
              " ".join(f"{t}={row['val_macro_ap'][t]:.4f}" for t in tasks) +
              (f"  aux loss {row['aux_loss']:.4f}" if aux else ""), flush=True)
        if sep:
            row["sep_opt"] = {t: {"steps": v["steps"], "mean_norm": v["norm"] / max(v["steps"], 1),
                                  "share_clipped": v["clipped"] / max(v["steps"], 1)} for t, v in sep_stats.items()}
            print("          gradient norm before clipping / share of clipped steps: " +
                  ", ".join(f"{t} {v['mean_norm']:.3f} / {v['share_clipped']:.2f}" for t, v in row["sep_opt"].items()), flush=True)
        if pc:
            s = pc[2]
            row["pcgrad"] = {"steps": s["steps"], "projected": s["projected"], "mean_cos": s["cos"] / max(s["steps"], 1),
                             "mean_removed": s["removed"] / max(s["projected"], 1)}
            tot = [sum(r["pcgrad"][k] for r in log["epochs"]) for k in ("steps", "projected")]
            log["pcgrad"] = {"steps": tot[0], "projected": tot[1], "share_projected": tot[1] / max(tot[0], 1),
                             "mean_cos": sum(r["pcgrad"]["mean_cos"] * r["pcgrad"]["steps"] for r in log["epochs"]) / max(tot[0], 1),
                             "mean_removed": sum(r["pcgrad"]["mean_removed"] * r["pcgrad"]["projected"]
                                                 for r in log["epochs"]) / max(tot[1], 1)}
            print(f"          pcgrad: {s['projected']} of {s['steps']} steps projected, mean cosine "
                  f"{row['pcgrad']['mean_cos']:+.4f}, {row['pcgrad']['mean_removed']:.4f} of the gradient norm taken out", flush=True)
        with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
        if groups:   # [steps, parameter groups, 10 inner products of GRAD_VECTORS]
            np.savez(os.path.join(a.out, "grad_gram.npz"), groups=np.array(list(groups)),
                     vectors=np.array(GRAD_VECTORS), **{k: np.array(v) for k, v in grad_log.items()})

    for t in tasks:
        b = log["best"][t]
        print(f"BEST {t}: epoch {b['epoch']}  val mAP {b['val_macro_ap']:.4f}  test mAP {b['test']['macro_ap']:.4f}  "
              f"top5 {b['test']['macro_ap_top5']:.4f}  macro-F1 {b['test']['macro_f1']:.4f}  "
              f"micro-F1 {b['test']['micro_f1']:.4f}", flush=True)
    if fixed:
        assert all(torch.equal(p, q) for p, q in zip(*fixed)), "the frozen encoder has changed"
        print("encoder unchanged: True", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
