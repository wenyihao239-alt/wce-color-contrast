import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/mnt/data2/wyh/wce/v3/scripts")
sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
import exp1_active as A

A.DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
PARAMS = {"lam": 0.85, "eta": 0.90, "alpha": 0.45, "sigma": 0.12}
OUT = "/mnt/data2/wyh/wce/v3_out/preview_active"
os.makedirs(OUT, exist_ok=True)

items = A.prepare("val", 30, 10, scale=1.0)
metrics = []
n_prev = 0
for k, it in enumerate(items):
    p = PARAMS
    o = torch.as_tensor(it["o"], device=A.DEV)[None].permute(0, 3, 1, 2)
    s = torch.as_tensor(it["s"], device=A.DEV)[None].permute(0, 3, 1, 2)
    w = torch.as_tensor(it["w"], device=A.DEV)[None, None]
    with torch.no_grad():
        act = A.render(o, s, w, p["lam"], p["eta"], p["alpha"], p["sigma"])[0]
        act = act.permute(1, 2, 0).cpu().numpy()
    row = np.concatenate([it["o"], it["s"], act], axis=1)
    cv2.imwrite(os.path.join(OUT, f"cmp_{k:02d}.png"),
                (row[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8))
    rec = A.score_item(it, p)
    metrics.append(rec)

les = [r for r in metrics if "V" in r]
print("params", PARAMS)
print("de_med", round(float(np.median([r["de_med"] for r in metrics])), 3))
print("de_les_p95", round(float(np.percentile([r["de_les"] for r in les], 95)), 3))
print("V_detail_ratio", round(float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les])), 3))
print("grad_bad_p95", round(float(np.percentile([r.get("grad_bad", 1) for r in les], 95)), 3))
json.dump({"params": PARAMS,
           "metrics": {"de_med": float(np.median([r["de_med"] for r in metrics])),
                       "de_les_p95": float(np.percentile([r["de_les"] for r in les], 95)),
                       "V_detail_ratio": float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les])),
                       "grad_bad_p95": float(np.percentile([r.get("grad_bad", 1) for r in les], 95))}},
          open("/mnt/data2/wyh/wce/v3_out/active_candidate.json", "w"), indent=2)
print("previews", OUT)
