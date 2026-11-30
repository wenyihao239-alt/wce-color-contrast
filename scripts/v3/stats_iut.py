"""RP §4 IUT: equal-sensitivity threshold on val, then test-side FP ratio and
sensitivity difference with cluster bootstrap, plus Holm."""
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
OUT = os.path.join(LOCAL, "v3_out", "stats_iut.json")
B = 2000
MARGIN = -0.02


def cmap():
    m = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["name"]] = int(r["cluster"] or 0)
    return m


def npz_path(cond, split):
    stems = ([f"wave1_{cond}_s42_test", f"{cond}_s42_test"] if split == "test"
             else [f"wave1_{cond}_s42_val_val", f"{cond}_s42_val_val"])
    for s in stems:
        p = os.path.join(DETS, s + ".npz")
        if os.path.exists(p):
            return p
    return None


def load_per_image(path, cond, split, cm, thr=None):
    """Return per-image tp, npos, fp counts at threshold thr (or arrays for search)."""
    z = np.load(path, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    rows = []
    for i, n in enumerate(names):
        g = D.labels_xyxy(cond, split, n)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        if len(d) and len(g):
            tp, _ = match(d[:, 1:7], g, 0.5)
        elif len(d):
            tp = np.zeros(len(d), bool)
        else:
            tp = np.zeros(0, bool)
        rows.append({"cluster": cm.get(n, -1), "score": d[:, 5] if len(d) else np.zeros(0),
                     "tp": tp, "npos": int(len(g))})
    return rows


def counts_at(rows, thr):
    tp = np.array([(r["tp"] & (r["score"] >= thr)).sum() for r in rows], float)
    fp = np.array([((~r["tp"]) & (r["score"] >= thr)).sum() if r["npos"] == 0 else 0.0
                   for r in rows], float)
    npos = np.array([r["npos"] for r in rows], float)
    cl = np.array([r["cluster"] for r in rows])
    return tp, fp, npos, cl


def sens_at(rows, thr):
    tp, _, npos, _ = counts_at(rows, thr)
    return float(tp.sum() / max(npos.sum(), 1))


def thr_for_sens(rows, target):
    """Exact search: sort all detections by score, sweep thresholds."""
    all_s = np.concatenate([r["score"] for r in rows]) if rows else np.zeros(0)
    all_t = np.concatenate([r["tp"] for r in rows]) if rows else np.zeros(0, bool)
    npos = sum(r["npos"] for r in rows)
    if len(all_s) == 0 or npos == 0:
        return 1.0
    order = np.argsort(-all_s)
    s, t = all_s[order], all_t[order]
    ctp = np.cumsum(t)
    sens = ctp / npos
    k = int(np.argmin(np.abs(sens - target)))
    return float(s[k])


def boot_pair(a, b, rng, B):
    """a,b = (tp, fp, npos, cluster) on test; paired cluster bootstrap."""
    cl = a[3]
    uniq = np.unique(cl)
    mem = {c: np.where(cl == c)[0] for c in uniq}
    ratios, diffs = [], []
    base_fp_a, base_fp_b = a[1].sum(), b[1].sum()
    base_s_a = a[0].sum() / max(a[2].sum(), 1)
    base_s_b = b[0].sum() / max(b[2].sum(), 1)
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([mem[c] for c in pick])
        fa, fb = a[1][idx].sum(), b[1][idx].sum()
        sa = a[0][idx].sum() / max(a[2][idx].sum(), 1)
        sb = b[0][idx].sum() / max(b[2][idx].sum(), 1)
        ratios.append((fa + 1e-9) / (fb + 1e-9))
        diffs.append(sa - sb)
    ratios, diffs = np.array(ratios), np.array(diffs)
    return {
        "fp_ratio": float((base_fp_a + 1e-9) / (base_fp_b + 1e-9)),
        "fp_ratio_ci": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        "p_fp": float((ratios >= 1.0).mean()),
        "sens_cond": float(base_s_a), "sens_ref": float(base_s_b),
        "sens_diff": float(base_s_a - base_s_b),
        "sens_diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_sens": float((diffs <= MARGIN).mean()),
    }


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * p[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def main():
    cm = cmap()
    rng = np.random.default_rng(0)
    conds = ["H_v2_active", "H_v2_active-nomask", "H_v2", "HSV",
             "CalibManifold_Aug", "H", "L", "X", "E", "O"]
    ref = "S"
    ref_val = load_per_image(npz_path(ref, "val"), ref, "val", cm)
    target = sens_at(ref_val, 0.24)
    print("reference S val sens@0.24 =", round(target, 4))
    ref_test = counts_at(load_per_image(npz_path(ref, "test"), ref, "test", cm), 0.24)

    res = {}
    pv, keys = [], []
    for c in conds:
        val = load_per_image(npz_path(c, "val"), c, "val", cm)
        tau = thr_for_sens(val, target)
        test = load_per_image(npz_path(c, "test"), c, "test", cm)
        a = counts_at(test, tau)
        r = boot_pair(a, ref_test, rng, B)
        r["tau"] = tau
        r["val_sens"] = sens_at(val, tau)
        res[c] = r
        pv.append(max(r["p_fp"], r["p_sens"]))
        keys.append(c)
        print(c, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r.items() if k not in ("fp_ratio_ci", "sens_diff_ci")}),
              flush=True)

    adj = holm(np.array(pv))
    for c, p in zip(keys, adj):
        res[c]["iut_p"] = float(max(res[c]["p_fp"], res[c]["p_sens"]))
        res[c]["iut_holm"] = float(p)
    res["_meta"] = {"target_val_sens": target, "ref_thr": 0.24, "B": B,
                    "margin": MARGIN}
    json.dump(res, open(OUT, "w"), indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
