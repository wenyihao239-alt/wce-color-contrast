import sys

import numpy as np

sys.path.insert(0, "/mnt/data2/wyh/wce/v3/scripts")
sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
import exp1_active as A

A.DEV = "cpu"
items = A.prepare("val", 24, 8, scale=1.0)
for lam, eta, alpha, sigma in [
    (0.87, 0.90, 0.45, 0.13),
    (0.87, 0.90, 0.45, 0.10),
    (0.85, 0.90, 0.45, 0.14),
    (0.90, 0.90, 0.45, 0.14),
    (0.88, 0.90, 0.55, 0.14),
]:
    p = {"lam": lam, "eta": eta, "alpha": alpha, "sigma": sigma}
    recs = [A.score_item(it, p) for it in items]
    les = [r for r in recs if "V" in r]
    ref_v = [A.vis_metrics(it["s"], it["s"], it)[0] for it in items if it["lesion"] is not None]
    vm = float(np.median([r["V"] / (rv + 1e-9) for r, rv in zip(les, ref_v)]))
    vd = float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les]))
    de = float(np.median([r["de_med"] for r in recs]))
    dl = float(np.percentile([r["de_les"] for r in les], 95))
    gb = float(np.percentile([r.get("grad_bad", 1) for r in les], 95))
    print(f"lam={lam} a={alpha} s={sigma}: Vm={vm:.3f} Vd={vd:.3f} "
          f"de={de:.3f} les={dl:.3f} gbad={gb:.3f}")
