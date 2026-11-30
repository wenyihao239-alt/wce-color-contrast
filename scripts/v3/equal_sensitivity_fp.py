"""Normal-frame FP at matched sensitivity (fast: one matching pass per file)."""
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
    det = z["det"]
    names = [str(x) for x in z["names"]]
    return det, names


def per_det_flags(det, names, split, cond):
    """Return (scores, tp) over all detections, plus per-image normal FP arrays."""
    scores, tps = [], []
    normal_scores = []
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
    s_sorted = s[order]
    tp_cum = np.cumsum(t[order])
    rec = tp_cum / max(npos, 1)
    idx = np.searchsorted(rec, target)
    if idx >= len(s_sorted):
        return 0.0
    return float(s_sorted[idx])


def fp_normal(scores_list, thr):
    return int(sum((x >= thr).sum() for x in scores_list))


def main():
    ref_tag = "wave1_S_s42"
    dv, nv = load(os.path.join(DETS, f"{ref_tag}_val_val.npz"))
    sv, tv, _, npos = per_det_flags(dv, nv, "val", "S")
    ref_recall = float((tv.sum()) / max(npos, 1))  # at conf 0.001, upper bound
    # reference at fixed operating point conf=0.24
    order = np.argsort(-sv)
    conf_mask = sv >= 0.24
    ref_recall_024 = float(tv[conf_mask].sum() / max(npos, 1))
    print(f"S_s42 val recall@0.24 = {ref_recall_024:.4f}")

    rows = []
    for val in sorted(glob.glob(os.path.join(DETS, "wave1_*_val_val.npz"))
                      + glob.glob(os.path.join(DETS, "H_v2_*_val_val.npz"))):
        tag = os.path.basename(val).replace("_val_val.npz", "")
        test = os.path.join(DETS, f"{tag}_test.npz")
        if not os.path.exists(test):
            continue
        cond = tag.rsplit("_s", 1)[0]
        if cond.startswith("wave1_"):
            cond = cond[len("wave1_"):]
        if cond == "HSV":
            cond = "S"
        dv, nv = load(val)
        s_v, t_v, _, npos_v = per_det_flags(dv, nv, "val", cond)
        thr = threshold_for_recall(s_v, t_v, npos_v, ref_recall_024)
        dt, nt = load(test)
        s_t, t_t, norm_t, npos_t = per_det_flags(dt, nt, "test", cond)
        fp_eq = fp_normal(norm_t, thr)
        fp_024 = fp_normal(norm_t, 0.24)
        rec_test = float(t_t[s_t >= thr].sum() / max(npos_t, 1))
        rows.append({"tag": tag, "tau": thr, "fp_conf024": fp_024,
                     "fp_equal_sens": fp_eq, "recall_test": rec_test,
                     "n_normal": len(norm_t)})
        print(f"{tag:20s} tau={thr:.3f} FP@0.24={fp_024:4d} FP@eq={fp_eq:4d} "
              f"recall_test={rec_test:.3f} n_norm={len(norm_t)}", flush=True)

    out = os.path.join(EVAL, "equal_sensitivity_fp.json")
    json.dump(rows, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
