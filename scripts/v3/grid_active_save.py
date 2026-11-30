import csv
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/data2/wyh/wce/v3/scripts")
sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
import exp1_active as A

A.DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
items = A.prepare("val", 12, 4, scale=1.0)
rows = []
for lam in np.arange(0.60, 0.91, 0.05):
    for alpha in (0.45, 0.55, 0.65):
        for sigma in (0.10, 0.12, 0.14):
            p = {"lam": float(lam), "eta": 0.90, "alpha": alpha, "sigma": sigma}
            recs = [A.score_item(it, p) for it in items]
            les = [r for r in recs if "V" in r]
            vd = float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les]))
            de = float(np.median([r["de_med"] for r in recs]))
            dl = float(np.percentile([r["de_les"] for r in les], 95))
            gb = float(np.percentile([r.get("grad_bad", 1) for r in les], 95))
            rows.append((lam, alpha, sigma, de, vd, dl, gb))
            print(f"{lam:.2f} {alpha:.2f} {sigma:.2f} de={de:.2f} vd={vd:.2f} les={dl:.2f} gb={gb:.2f}", flush=True)

with open("/mnt/data2/wyh/wce/v3_out/active_grid.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lam", "alpha", "sigma", "de_med", "v_detail", "lesion_p95", "grad_bad"])
    w.writerows(rows)
print("saved", len(rows))
