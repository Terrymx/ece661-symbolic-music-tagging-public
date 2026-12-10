"""Runs train_neural.py with a hard limit on the GPU memory of this process.

    python -I capped_train.py <limit in MiB> <path to train_neural.py> <its arguments>

For a GPU that is shared with somebody else's job. The limit is on what PyTorch may reserve in this
process; past it this run stops with its own out-of-memory error instead of taking memory the other job
may need. Nothing else changes: the training script runs as if started directly, with the same arguments.
Prints nothing; at exit the peak use is written to gpu_mem.json in the --out folder.
"""
import atexit
import json
import os
import runpy
import sys

import torch

limit, script = float(sys.argv[1]), sys.argv[2]
sys.argv = [script] + sys.argv[3:]
if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), 0)

    def report():
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ""
        if os.path.isdir(out):
            with open(os.path.join(out, "gpu_mem.json"), "w") as f:
                json.dump({"limit_MiB": limit, "total_MiB": round(total),
                           "peak_allocated_MiB": round(torch.cuda.max_memory_allocated(0) / 2 ** 20),
                           "peak_reserved_MiB": round(torch.cuda.max_memory_reserved(0) / 2 ** 20)}, f)

    atexit.register(report)
runpy.run_path(script, run_name="__main__")
