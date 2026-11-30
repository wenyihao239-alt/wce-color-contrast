"""Cluster bootstrap CIs and Holm-corrected tests for the paired comparisons.

Bootstrap unit = imaging cluster (manifest `cluster`), resampled with replacement.
AP50 is recomputed from cached detections on every resample, so the CI reflects
the full metric rather than a per-image surrogate.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3 import data as D
from wce3.eval import ap_from, match

DETS = os.path.join(LOCAL, "v3_out", "dets")
MANIFEST = os.path.join(LOCAL, "wce_experiment", "results", "manifest.csv")
NC = 12


def clusters():
    m = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["name"]] = int(r["cluster"] or 0)
    return m


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return z["det"], [str(x) for x in z["names"]]


def prep(path, cond, split, cmap):
    det, names = load_npz(path)
    imgs = []
    for i, n in enumerate(names):
        g = D.labels_xyxy(cond, split, n)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        per = []
        for c in range(NC):
            dc = d[d[:, 6] == c]
            if len(dc) == 0:
                per.append((np.zeros(0), np.zeros(0, bool)))
                continue
            gc = g[g[:, 0] == c] if len(g) else g
            tp, _ = match(dc[:, 1:7], gc, 0.5) if len(gc) else (
                np.zeros(len(dc), bool), None)
            per.append((dc[:, 5], tp))
        npos = np.zeros(NC)
        if len(g):
            for c in range(NC):
                npos[c] = int((g[:, 0] == c).sum())
        imgs.append({"cluster": cmap.get(n, -1), "per": per, "npos": npos})
    return imgs


def ap50_of(imgs, idx):
    scores = [[] for _ in range(NC)]
    tps = [[] for _ in range(NC)]
    npos = np.zeros(NC)
    for i in idx:
        im = imgs[i]
        npos += im["npos"]
        for c in range(NC):
            s, t = im["per"][c]
            if len(s):
                scores[c].append(s)
                tps[c].append(t)
    aps = []
    for c in range(NC):
        if npos[c] == 0:
            continue
        s = np.concatenate(scores[c]) if scores[c] else np.zeros(0)
        t = np.concatenate(tps[c]) if tps[c] else np.zeros(0, bool)
        aps.append(ap_from(s, t, int(npos[c])))
    aps = [a for a in aps if a == a]
    return float(np.mean(aps)) if aps else float("nan")


def bootstrap_pair(a, b, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    ca = np.array([x["cluster"] for x in a])
    uniq = np.unique(ca)
    members = {c: np.where(ca == c)[0] for c in uniq}
    deltas, aa, bb = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in pick])
        va, vb = ap50_of(a, idx), ap50_of(b, idx)
        aa.append(va)
        bb.append(vb)
        deltas.append(va - vb)
    d = np.array(deltas)
    return {"delta_mean": float(d.mean()),
            "ci_lo": float(np.percentile(d, 2.5)),
            "ci_hi": float(np.percentile(d, 97.5)),
            "p_two_sided": float(2 * min((d <= 0).mean(), (d >= 0).mean())),
            "point_a": ap50_of(a, np.arange(n)),
            "point_b": ap50_of(b, np.arange(n))}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, val)
        adj[i] = prev
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(LOCAL, "v3_out", "stats_report.json"))
    args = ap.parse_args()

    cmap = clusters()
    pairs = [
        ("H_v2_active", "S"), ("H_v2_active-nomask", "S"),
        ("H_v2", "S"), ("HSV", "S"), ("CalibManifold_Aug", "S"),
        ("H", "S"), ("L", "S"), ("X", "S"), ("E", "S"), ("O", "S"),
    ]
    results = {}
    pvals, keys = [], []
    for a_cond, b_cond in pairs:
        row = {}
        for split in ("test", "val"):
            if split == "test":
                pa = os.path.join(DETS, f"wave1_{a_cond}_s42_test.npz")
                pb = os.path.join(DETS, f"wave1_{b_cond}_s42_test.npz")
            else:
                pa = os.path.join(DETS, f"wave1_{a_cond}_s42_val_val.npz")
                pb = os.path.join(DETS, f"wave1_{b_cond}_s42_val_val.npz")
            if not (os.path.exists(pa) and os.path.exists(pb)):
                row[split] = None
                continue
            A = prep(pa, a_cond, split, cmap)
            B = prep(pb, b_cond, split, cmap)
            row[split] = bootstrap_pair(A, B, args.boot)
        results[f"{a_cond}_vs_{b_cond}"] = row
        if row.get("test"):
            pvals.append(row["test"]["p_two_sided"])
            keys.append(f"{a_cond}_vs_{b_cond}")
        print(keys[-1] if keys else "", json.dumps(row.get("test")), flush=True)

    if pvals:
        adj = holm(np.array(pvals))
        for k, p in zip(keys, adj):
            results[f"{k}"]["holm_test"] = float(p)

    # IUT over the two splits: reject only if both splits are significant
    for k, row in results.items():
        if row.get("test") and row.get("val"):
            pt, pv = row["test"]["p_two_sided"], row["val"]["p_two_sided"]
            row["iut_p"] = float(max(pt, pv))
    iut = [row["iut_p"] for row in results.values() if "iut_p" in row]
    if iut:
        adj = holm(np.array(iut))
        j = 0
        for k, row in results.items():
            if "iut_p" in row:
                row["iut_holm"] = float(adj[j])
                j += 1

    json.dump(results, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
