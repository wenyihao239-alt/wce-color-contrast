"""Normal-frame FP at matched sensitivity, generic over YOLOv5 / RT-DETR npz sets."""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"E:\wce\wce_v3")
from wce3 import data as D
from wce3.eval import match

DETS = r"E:\wce\v3_out\dets"
EVAL = r"E:\wce\v3_out\eval"


def load(path):
    z = np.load(path, allow_pickle=True)
    return z["det"], [str(x) for x in z["names"]]


def per_det_flags(det, names, split, cond):
    scores, tps, normal_scores = [], [], []
    for i, n in enumerate(names):
        g = D.labels_xyxy(cond, split, n)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        if len(d) == 0:
            continue
        if len(g) == 0:
            normal_scores.append(d[:, 5])
            continue
        t, _ = match(d[:, 1:7], g, 0.5)
        scores.append(d[:, 5])
        tps.append(t)
    s = np.concatenate(scores) if scores else np.zeros(0)
    t = np.concatenate(tps) if tps else np.zeros(0, bool)
    return s, t, normal_scores, sum(len(D.labels_xyxy(cond, split, n)) for n in names)


def threshold_for_recall(s, t, npos, target):
    order = np.argsort(-s)
    rec = np.cumsum(t[order]) / max(npos, 1)
    idx = np.searchsorted(rec, target)
    return 0.0 if idx >= len(s) else float(s[order][idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="npz tag, e.g. rt_S_s42")
    ap.add_argument("--pattern", default="rt_*")
    ap.add_argument("--out", default="equal_sensitivity_fp_rt.json")
    args = ap.parse_args()

    dv, nv = load(os.path.join(DETS, f"{args.ref}_val.npz"))
    sv, tv, _, npos = per_det_flags(dv, nv, "val", args.ref.split("_")[1])
    ref_recall = float(tv[sv >= 0.24].sum() / max(npos, 1))
    print(f"reference {args.ref} recall@0.24 = {ref_recall:.4f}")

    rows = []
    for valp in sorted(glob.glob(os.path.join(DETS, args.pattern + "_val.npz"))):
        tag = os.path.basename(valp).replace("_val.npz", "")
        testp = os.path.join(DETS, f"{tag}_test.npz")
        if not os.path.exists(testp):
            continue
        cond = tag.split("_")[1]
        if cond == "HSV":
            cond = "S"
        dv, nv = load(valp)
        sv, tv, _, npos_v = per_det_flags(dv, nv, "val", cond)
        thr = threshold_for_recall(sv, tv, npos_v, ref_recall)
        dt, nt = load(testp)
        st, tt, norm_t, npos_t = per_det_flags(dt, nt, "test", cond)
        fp_eq = int(sum((x >= thr).sum() for x in norm_t))
        fp_024 = int(sum((x >= 0.24).sum() for x in norm_t))
        rec = float(tt[st >= thr].sum() / max(npos_t, 1))
        rows.append({"tag": tag, "tau": thr, "recall_at_tau": rec,
                     "fp_equal_sens": fp_eq, "fp_conf024": fp_024,
                     "n_normal": len(norm_t)})
        print(f"{tag:16s} tau={thr:.3f} rec={rec:.3f} FP_eq={fp_eq:4d} "
              f"FP@0.24={fp_024:4d}", flush=True)

    json.dump(rows, open(os.path.join(EVAL, args.out), "w"), indent=2)
    print("saved", os.path.join(EVAL, args.out))


if __name__ == "__main__":
    main()
