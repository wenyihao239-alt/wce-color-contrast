import importlib.util
import json
import os
import sys

import numpy as np

E = r"E:\wce\v3_out\eval"
DETS = r"E:\wce\v3_out\dets"
spec = importlib.util.spec_from_file_location("esf", r"E:\wce\wce_v3\scripts\equal_sens_generic.py")
m = importlib.util.module_from_spec(spec)
sys.modules["esf"] = m
spec.loader.exec_module(m)

TARGET = float(sys.argv[1]) if len(sys.argv) > 1 else 0.781
rows = []
for tag in ("wave1_O_s42", "wave1_S_s42", "wave1_L_s42", "wave1_X_s42",
            "wave1_H_s42", "wave1_E_s42", "wave1_H_v2_active_s42"):
    val = os.path.join(DETS, f"{tag}_val_val.npz")
    test = os.path.join(DETS, f"{tag}_test.npz")
    if not (os.path.exists(val) and os.path.exists(test)):
        continue
    cond = tag.replace("wave1_", "").rsplit("_s", 1)[0]
    dv, nv = m.load(val)
    sv, tv, _, npos_v = m.per_det_flags(dv, nv, "val", cond)
    thr = m.threshold_for_recall(sv, tv, npos_v, TARGET)
    dt, nt = m.load(test)
    st, tt, norm_t, npos_t = m.per_det_flags(dt, nt, "test", cond)
    fp = int(sum((x >= thr).sum() for x in norm_t))
    rec = float(tt[st >= thr].sum() / max(npos_t, 1))
    rows.append({"tag": tag, "target_recall": TARGET, "tau": thr,
                 "fp_equal_sens": fp, "recall_test": rec, "n_normal": len(norm_t)})
    print(f"{tag:26s} tau={thr:.3f} rec={rec:.3f} FP={fp:4d}", flush=True)

json.dump(rows, open(os.path.join(E, "yolo_fp_at_rt_recall.json"), "w"), indent=2)
