"""Ninth round, 9d: is the joint model a slower instrument-only model, or does it learn something else?

Reads the per-epoch records of runs that exist (metrics.json: training loss and validation macro-AP
of every epoch); nothing is trained, no GPU. Rules and predictions: PROJECT_LOG.md, entry of 12-09
17:42 (proposal 9d-9g), written before this script existed.

Usage (from the project root):
    python scripts/find_curves.py results results/diagnostics/attr9/find/9d.json      # on a copy of the metrics
    python -I code_v24/find_curves.py runs runs/diagnostics/attr9/find/9d.json        # on the server

Three numbers per run, all for the instrument task:
    d1  training loss in the last epoch
    d2  training loss in the fifth epoch
    d3  validation macro-AP in the last epoch minus the validation macro-AP that the mean curve of
        the instrument-only B1 has at the same training loss (linear interpolation over the
        training loss; the curve is the mean over the B1 seeds, for a B1 run over the other seeds;
        not defined when the run's loss lies outside the range of that curve)
    d3c the same with the curve held constant beyond its ends (not part of the rules; listed
        because d3 is often not defined for the B1 runs themselves)
Writes the numbers per run in the format find_report.py reads.
"""
import json
import os
import sys

import numpy as np

STORED = {"b1_inst": "v2_sweep_main", "b3": "v2_sweep_main", "b3_routeall": "v6_attr_nopre",
          "b3_gs01": "v8_dose_nopre", "b3_gs03": "v8_dose_nopre", "b3_gs3": "v8_dose_nopre"}
FOLDS = {"b1_inst": ("v12_xfit", (0, 1)), "b3": ("v12_xfit", (0, 1)), "b3_routeall": ("v14_xfit_more", (0,))}
LABELS = {"d1": "Instrument training loss, last epoch", "d2": "Instrument training loss, epoch 5",
          "d3": "Validation AP at the last epoch minus B1's at the same training loss",
          "d3c": "The same, B1's curve held constant beyond its ends (not in the rules)"}


def curve(path):
    m = json.load(open(os.path.join(path, "metrics.json"), encoding="utf-8"))
    assert len(m["epochs"]) == m["config"]["epochs"] == 20, path
    return (np.array([e["loss"]["inst"] for e in m["epochs"]]), np.array([e["val_macro_ap"]["inst"] for e in m["epochs"]]))


def numbers(run, ref):
    """run: (loss, val) of one run; ref: list of (loss, val) of the B1 runs that form the curve."""
    loss, val = run
    x, y = np.mean([r[0] for r in ref], 0), np.mean([r[1] for r in ref], 0)
    order = np.argsort(x)
    inside = x.min() <= loss[-1] <= x.max()
    at = float(np.interp(loss[-1], x[order], y[order]))
    return {"d1": float(loss[-1]), "d2": float(loss[4]), "d3": float(val[-1] - at) if inside else None,
            "d3c": float(val[-1] - at)}


def block(runs):
    """runs: {model: {seed: (loss, val)}} -> {quantity: {model: {seed: value}}}"""
    out = {k: {} for k in LABELS}
    for model, seeds in runs.items():
        for s, run in seeds.items():
            ref = [r for t, r in runs["b1_inst"].items() if not (model == "b1_inst" and t == s)]
            for k, v in numbers(run, ref).items():
                out[k].setdefault(model, {})[str(s)] = v
    return out


def main():
    root, out = sys.argv[1], sys.argv[2]
    stored = block({m: {s: curve(os.path.join(root, d, f"{m}_s{s}")) for s in range(5)} for m, d in STORED.items()})
    folds = {r: block({m: {s: curve(os.path.join(root, d, f"f{r}", f"{m}_s{s}")) for s in seeds}
                       for m, (d, seeds) in FOLDS.items()}) for r in range(2, 8)}
    res = {"part": "9d", "title": "Training curves of the instrument task",
           "quantities": {k: {"label": LABELS[k], "in_rules": k != "d3c", "stored": stored[k],
                              "folds": {str(r): folds[r][k] for r in folds}} for k in LABELS}}
    # descriptive: mean curves on the stored split
    res["curves"] = {m: {"loss": np.mean([curve(os.path.join(root, d, f"{m}_s{s}"))[0] for s in range(5)], 0).tolist(),
                         "val": np.mean([curve(os.path.join(root, d, f"{m}_s{s}"))[1] for s in range(5)], 0).tolist()}
                     for m, d in STORED.items()}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
