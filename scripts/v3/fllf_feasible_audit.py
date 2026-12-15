import csv
import json
import os

import numpy as np

ROOT = os.environ.get("WCE_ROOT", r"E:\wce")
SRC = os.path.join(ROOT, "v3_out", "active_grid.csv")
OUT = os.path.join(ROOT, "v3_out", "results", "audit", "feasible_sensitivity.csv")
JS = os.path.join(ROOT, "v3_out", "results", "audit", "fllf_feasible.json")
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
de = np.array([float(r["de_med"]) for r in rows])
vd = np.array([float(r["v_detail"]) for r in rows])
p95 = np.array([float(r["lesion_p95"]) for r in rows])
n = len(rows)

A = de <= 2.5
B = p95 <= 5.0
lines = []
res = {"n_points": n, "constraints": {"global_median_de_max": 2.5, "lesion_p95_max": 5.0}}
lines.append("threshold,n_feasible,frac_feasible,n_global_de_ok,n_p95_ok,n_vdetail_ok")
for t in (1.25, 1.30, 1.35, 1.50):
    C = vd >= t
    ok = A & B & C
    lines.append(f"{t:.2f},{int(ok.sum())},{ok.mean():.4f},{int(A.sum())},{int(B.sum())},{int(C.sum())}")
    res[f"vdetail_ge_{t:.2f}"] = {
        "n_feasible": int(ok.sum()), "frac": float(ok.mean()),
        "de_med_range": [float(de[ok].min()), float(de[ok].max())] if ok.any() else None,
        "p95_range": [float(p95[ok].min()), float(p95[ok].max())] if ok.any() else None,
        "points": [{"lam": float(rows[i]["lam"]), "alpha": float(rows[i]["alpha"]),
                    "sigma": float(rows[i]["sigma"]), "de_med": float(de[i]),
                    "v_detail": float(vd[i]), "lesion_p95": float(p95[i])}
                   for i in np.where(ok)[0]],
    }
lines.append("")
lines.append(f"max_vdetail_all,{vd.max():.4f}")
lines.append(f"max_vdetail_p95_le5,{vd[B].max():.4f}")
lines.append(f"max_vdetail_de_le2.5,{vd[A].max():.4f}")
lines.append(f"max_vdetail_both,{vd[A & B].max():.4f}")
lines.append(f"min_de_med,{de.min():.4f}")
res["max_vdetail"] = {"all": float(vd.max()), "p95_le5": float(vd[B].max()),
                      "de_le2.5": float(vd[A].max()), "both": float(vd[A & B].max())}
res["min_global_median_de"] = float(de.min())
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(res, open(JS, "w", encoding="utf-8"), indent=2)
print("\n".join(lines))
