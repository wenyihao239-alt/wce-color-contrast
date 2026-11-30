"""Cluster bootstrap CIs and Holm-corrected tests (fast weighted AP).

Bootstrap unit = imaging cluster. AP50 is recomputed exactly on every resample
using per-image multiplicity weights, which is equivalent to duplicating the
resampled images but avoids re-concatenating arrays.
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
from wce3.eval import match

DETS = os.path.join(LOCAL, "v3_out", "dets")
MANIFEST = os.path.join(LOCAL, "wce_experiment", "results", "manifest.csv")
NC = 12


def clusters():
    m = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["name"]] = int(r["cluster"] or 0)
    return m


def prep(path, cond, split, cmap):
    z = np.load(path, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    n = len(names)
    score, tp, cls, img = [], [], [], []
    npos = np.zeros((n, NC))
    cl_of_img = np.array([cmap.get(x, -1) for x in names])
    for i, name in enumerate(names):
        g = D.labels_xyxy(cond, split, name)
        if len(g):
            for c in range(NC):
                npos[i, c] = int((g[:, 0] == c).sum())
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        if len(d) == 0:
            continue
        t, _ = match(d[:, 1:7], g, 0.5) if len(g) else (np.zeros(len(d), bool), None)
        score.append(d[:, 5])
        tp.append(t)
        cls.append(d[:, 6].astype(int))
        img.append(np.full(len(d), i))
    score = np.concatenate(score) if score else np.zeros(0)
    tp = np.concatenate(tp) if tp else np.zeros(0, bool)
    cls = np.concatenate(cls) if cls else np.zeros(0, int)
    img = np.concatenate(img) if img else np.zeros(0, int)
    order = np.argsort(-score)
    score, tp, cls, img = score[order], tp[order], cls[order], img[order]
    cidx = {c: np.where(cls == c)[0] for c in range(NC)}
    uniq = np.unique(cl_of_img)
    mem = {c: np.where(cl_of_img == c)[0] for c in uniq}
    return {"uniq": uniq, "mem": mem, "cidx": cidx, "tp": tp,
            "img": img, "npos": npos, "n": n}


def ap50_w(p, cnt):
    aps = []
    for c in range(NC):
        idx = p["cidx"][c]
        npos = float((p["npos"][:, c] * cnt).sum())
        if npos == 0:
            continue
        if len(idx) == 0:
            aps.append(0.0)
            continue
        w = cnt[p["img"][idx]]
        keep = w > 0
        if not keep.any():
            aps.append(0.0)
            continue
        t = p["tp"][idx][keep].astype(float) * w[keep]
        w = w[keep].astype(float)
        ctp = np.cumsum(t)
        cfp = np.cumsum(w - t)
        rec = ctp / npos
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        aps.append(float(np.interp(np.linspace(0, 1, 101), rec, prec).mean()))
    aps = [a for a in aps if a == a]
    return float(np.mean(aps)) if aps else float("nan")


def full_cnt(p):
    cnt = np.zeros(p["n"])
    cnt[:] = 1.0
    return cnt


def bootstrap_pair(a, b, n_boot, rng):
    uniq = a["uniq"]
    deltas, aa, bb = [], [], []
    base = full_cnt(a)
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals, counts = np.unique(pick, return_counts=True)
        cnt = np.zeros(a["n"])
        found = []
        # map cluster -> multiplicity
        lut = {v: c for v, c in zip(vals, counts)}
        for cl, members in a["mem"].items():
            k = lut.get(cl, 0)
            if k:
                cnt[members] = k
        va, vb = ap50_w(a, cnt), ap50_w(b, cnt)
        aa.append(va)
        bb.append(vb)
        deltas.append(va - vb)
    d = np.array(deltas)
    return {"delta_mean": float(d.mean()),
            "ci_lo": float(np.percentile(d, 2.5)),
            "ci_hi": float(np.percentile(d, 97.5)),
            "p_two_sided": float(2 * min((d <= 0).mean(), (d >= 0).mean())),
            "point_a": ap50_w(a, base),
            "point_b": ap50_w(b, base)}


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


def npz_path(cond, split):
    if split == "test":
        stems = [f"wave1_{cond}_s42_test", f"{cond}_s42_test"]
    else:
        stems = [f"wave1_{cond}_s42_val_val", f"{cond}_s42_val_val"]
    for s in stems:
        p = os.path.join(DETS, s + ".npz")
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(LOCAL, "v3_out", "stats_report.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    cmap = clusters()
    pairs = [("H_v2_active", "S"), ("H_v2_active-nomask", "S"), ("H_v2", "S"),
             ("HSV", "S"), ("CalibManifold_Aug", "S"), ("H", "S"),
             ("L", "S"), ("X", "S"), ("E", "S"), ("O", "S")]
    results = {}
    pv, keys = [], []
    for a_cond, b_cond in pairs:
        row = {}
        for split in ("test", "val"):
            pa = npz_path(a_cond, split)
            pb = npz_path(b_cond, split)
            if not (pa and pb):
                row[split] = None
                continue
            row[split] = bootstrap_pair(prep(pa, a_cond, split, cmap),
                                        prep(pb, b_cond, split, cmap),
                                        args.boot, rng)
        key = f"{a_cond}_vs_{b_cond}"
        results[key] = row
        if row.get("test"):
            pv.append(row["test"]["p_two_sided"])
            keys.append(key)
        json.dump(results, open(args.out, "w"), indent=2)
        print(key, json.dumps(row.get("test")), flush=True)

    if pv:
        for k, p in zip(keys, holm(np.array(pv))):
            results[k]["holm_test"] = float(p)
    iut_keys = [k for k, r in results.items() if r.get("test") and r.get("val")]
    for k in iut_keys:
        results[k]["iut_p"] = float(max(results[k]["test"]["p_two_sided"],
                                        results[k]["val"]["p_two_sided"]))
    if iut_keys:
        adj = holm(np.array([results[k]["iut_p"] for k in iut_keys]))
        for k, p in zip(iut_keys, adj):
            results[k]["iut_holm"] = float(p)
    json.dump(results, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
