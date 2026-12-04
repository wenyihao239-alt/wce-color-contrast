"""Aggregate the dynamic-Manifold runs and compute 4-seed table + IUT."""
import json
import os
import sys

import numpy as np

ROOT = r"E:\wce"
sys.path.insert(0, os.path.join(ROOT, "wce_v3", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)

import stats_report as SR
import stats_iut as SI

EVAL = os.path.join(ROOT, "v3_out", "eval")
DETS = os.path.join(ROOT, "v3_out", "dets")
OUT = os.path.join(ROOT, "v3_out", "dyn_results.json")
SEEDS = [42, 1024, 2025, 3407]
CONDS = ["O", "S", "L", "X", "H", "E"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


rows = {}
for seed in SEEDS:
    rows[seed] = {}
    for c in CONDS:
        p = os.path.join(EVAL, f"ms_ManifoldDyn_s{seed}_{c}.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        rows[seed][c] = load(p)["overall"]

ap = {c: np.array([rows[s][c]["map50"] for s in SEEDS]) for c in CONDS}
fp = {c: np.array([rows[s][c]["fp_normal"] for s in SEEDS]) for c in CONDS}
own = float(ap["S"].mean())
off = float(np.mean([ap[c].mean() for c in CONDS if c != "S"]))

res = {
    "model": "ManifoldDyn",
    "seeds": SEEDS,
    "indomain": {
        "cond": "S",
        "n": len(SEEDS),
        "ap50_mean": own,
        "ap50_sd": float(ap["S"].std(ddof=1)),
        "fp024_mean": float(fp["S"].mean()),
        "per_seed_ap50": {str(s): float(rows[s]["S"]["map50"]) for s in SEEDS},
    },
    "cells": {c: {"mean": float(ap[c].mean()), "sd": float(ap[c].std(ddof=1))}
              for c in CONDS},
    "own": own,
    "off": off,
    "retention": off / own,
}

# --- IUT against the seed-42 calibrated baseline S
cm = SR.clusters()
ref_val = SI.load_per_image(os.path.join(DETS, "wave1_S_s42_val_val.npz"),
                            "S", "val", cm)
target = SI.sens_at(ref_val, 0.24)
dyn_val = SI.load_per_image(os.path.join(DETS, "ms_ManifoldDyn_s42_S_val_val.npz"),
                            "S", "val", cm)
tau = SI.thr_for_sens(dyn_val, target)
dyn_test_i = SI.load_per_image(os.path.join(DETS, "ms_ManifoldDyn_s42_S_test.npz"),
                               "S", "test", cm)
ref_test_i = SI.load_per_image(os.path.join(DETS, "wave1_S_s42_test.npz"),
                               "S", "test", cm)
a = SI.counts_at(dyn_test_i, tau)
b = SI.counts_at(ref_test_i, tau)
iut = SI.boot_pair(a, b, np.random.default_rng(0), 2000)
iut["tau"] = tau
iut["val_sens"] = SI.sens_at(dyn_val, tau)
iut["iut_p"] = max(iut["p_fp"], iut["p_sens"])
n_normal = int(sum(1 for r in dyn_test_i if r["npos"] == 0))
iut["fp_equal_sens"] = float(a[1].sum() / max(n_normal, 1))
iut["n_normal"] = n_normal
res["iut"] = iut

# --- AP50 difference vs the seed-42 baseline S, cluster bootstrap
A = SR.prep(os.path.join(DETS, "ms_ManifoldDyn_s42_S_test.npz"), "S", "test", cm)
B = SR.prep(os.path.join(DETS, "wave1_S_s42_test.npz"), "S", "test", cm)
res["ap50_diff"] = SR.bootstrap_pair(A, B, n_boot=1000, seed=0)

json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2)
print(json.dumps(res, indent=1)[:1800])
print("saved", OUT)
