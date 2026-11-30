"""IBD-related four-class subgroup analysis with cached per-image matching."""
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
OUT = os.path.join(LOCAL, "v3_out", "ibd_subgroup.json")

CLS = {"Angiodysplasia": 0, "Erosion": 1, "Bleeding": 7, "Redness": 9}
CANON = ["42", "1024", "2025", "3407"]
B = 400
NIMG = 2772
_CACHE = {}


def cmap():
    m = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["name"]] = int(r["cluster"] or 0)
    return m


def prep_all(npz, cond, split, cm):
    key = (npz, cond, split)
    if key in _CACHE:
        return _CACHE[key]
    z = np.load(npz, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    n = len(names)
    per = {c: {"s": [], "t": [], "img": []} for c in CLS.values()}
    npos = {c: np.zeros(n) for c in CLS.values()}
    cl = np.zeros(n, int)
    for i, name in enumerate(names):
        cl[i] = cm.get(name, -1)
        g = D.labels_xyxy(cond, split, name)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        tp = np.zeros(0, bool)
        if len(d):
            tp, _ = match(d[:, 1:7], g, 0.5) if len(g) else (np.zeros(len(d), bool), None)
        for c in CLS.values():
            gc = g[g[:, 0] == c] if len(g) else g
            npos[c][i] = len(gc)
            if len(d) == 0:
                continue
            m = d[:, 6] == c
            if not m.any():
                continue
            per[c]["s"].append(d[m, 5])
            per[c]["t"].append(tp[m])
            per[c]["img"].append(np.full(int(m.sum()), i))
    out = {"cl": cl}
    for c, v in per.items():
        s = np.concatenate(v["s"]) if v["s"] else np.zeros(0)
        t = np.concatenate(v["t"]) if v["t"] else np.zeros(0, bool)
        im = np.concatenate(v["img"]) if v["img"] else np.zeros(0, int)
        o = np.argsort(-s)
        out[c] = {"s": s[o], "t": t[o], "img": im[o], "npos": npos[c], "cl": cl}
    _CACHE[key] = out
    return out


def ap_w(p, cnt):
    npos = float((p["npos"] * cnt).sum())
    if npos == 0 or len(p["s"]) == 0:
        return float("nan")
    w = cnt[p["img"]]
    keep = w > 0
    if not keep.any():
        return 0.0
    t = p["t"][keep].astype(float) * w[keep]
    w = w[keep].astype(float)
    ctp = np.cumsum(t)
    cfp = np.cumsum(w - t)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    return float(np.interp(np.linspace(0, 1, 101), rec, prec).mean())


def boot_delta(a, b, rng, B):
    uniq = np.unique(a["cl"])
    mem = {c: np.where(a["cl"] == c)[0] for c in uniq}
    d = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals, counts = np.unique(pick, return_counts=True)
        lut = dict(zip(vals, counts))
        cnt = np.zeros(len(a["cl"]))
        for c, mm in mem.items():
            k = lut.get(c, 0)
            if k:
                cnt[mm] = k
        d.append(ap_w(a, cnt) - ap_w(b, cnt))
    d = np.array(d)
    return float(np.nanmean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), \
        float(2 * min((d <= 0).mean(), (d >= 0).mean()))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(o):
        v = min(1.0, (m - rank) * p[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def npz_yolo(cond, seed):
    for s in (f"wave1_{cond}_s{seed}_test", f"{cond}_s{seed}_test"):
        p = os.path.join(DETS, s + ".npz")
        if os.path.exists(p):
            return p
    return None


def npz_rt(cond, seed):
    p = os.path.join(DETS, f"rt_{cond}_s{seed}_test.npz")
    return p if os.path.exists(p) else None


def run_family(cm, rng, conds, getter, ref_cond, out):
    for cls, ci in CLS.items():
        row = {}
        pv, keys = [], []
        ref = prep_all(getter(ref_cond, "42"), ref_cond, "test", cm)[ci]
        ones = np.ones(NIMG)
        for cond in conds:
            seeds = [s for s in CANON if getter(cond, s)]
            aps = [ap_w(prep_all(getter(cond, s), cond, "test", cm)[ci], ones)
                   for s in seeds]
            row[cond] = {"ap50": float(np.nanmean(aps)), "n": len(seeds)}
            if cond != ref_cond and getter(cond, "42"):
                a = prep_all(getter(cond, "42"), cond, "test", cm)[ci]
                md, lo, hi, p = boot_delta(a, ref, rng, B)
                row[cond].update({"delta": md, "ci": [lo, hi], "p": p})
                pv.append(p)
                keys.append(cond)
        if pv:
            for k, p in zip(keys, holm(np.array(pv))):
                row[k]["holm"] = float(p)
        out[cls] = row
        print("done", cls, flush=True)


def main():
    cm = cmap()
    rng = np.random.default_rng(0)
    out = {"classes": list(CLS), "yolo": {}, "rt": {}}
    yolo_conds = ["S", "O", "L", "X", "H", "E", "HSV", "H_v2",
                  "H_v2_active", "H_v2_active-nomask", "CalibManifold_Aug"]
    run_family(cm, rng, yolo_conds, npz_yolo, "S", out["yolo"])
    rt_conds = ["S", "O", "L", "X", "H", "E"]
    run_family(cm, rng, rt_conds, npz_rt, "S", out["rt"])
    json.dump(out, open(OUT, "w"), indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
