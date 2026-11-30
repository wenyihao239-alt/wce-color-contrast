"""Build the 4-seed RT alignment table (baseline vs aligned, mean±sd)."""
import glob
import json
import os
import re

import numpy as np

EVAL = r"E:\wce\v3_out\eval"
CONDS = ["O", "S", "L", "X", "H", "E"]
MODELS = ["O", "S", "H"]
SEEDS = ["42", "1024", "2025", "3407"]


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))["overall"]["map50"]
    except Exception:
        return None


def base(model, seed, cond):
    return load(os.path.join(EVAL, f"rtx_{model}{seed}_{cond}.json"))


def aligned(model, seed, cond):
    tag = f"rti{'' if seed == '42' else seed}_{model}_{cond}"
    return load(os.path.join(EVAL, tag + ".json"))


rows = []
for m in MODELS:
    row = {"model": m, "cells": {}}
    for c in CONDS:
        b = [base(m, s, c) for s in SEEDS if base(m, s, c) is not None]
        a = [aligned(m, s, c) for s in SEEDS if aligned(m, s, c) is not None]
        row["cells"][c] = {
            "b_mean": float(np.mean(b)) if b else None,
            "b_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
            "a_mean": float(np.mean(a)) if a else None,
            "a_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "n_b": len(b), "n_a": len(a)}
    rows.append(row)

json.dump(rows, open(r"E:\wce\v3_out\rt_align_4seed.json", "w"), indent=2)

hdr = "| train | " + " | ".join(CONDS) + " |"
print(hdr)
print("|" + "---|" * (len(CONDS) + 1))
for r in rows:
    cells = []
    for c in CONDS:
        d = r["cells"][c]
        cells.append(f"{d['b_mean']:.3f}±{d['b_sd']:.3f} → {d['a_mean']:.3f}±{d['a_sd']:.3f} (n={d['n_a']})")
    print(f"| {r['model']} | " + " | ".join(cells) + " |")
