import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/data2/wyh/wce/v3/scripts")
sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
import exp1_active as A

A.DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
items = A.prepare("val", 16, 6, scale=1.0)
ref_v = [A.vis_metrics(it["s"], it["s"], it)[0] for it in items if it["lesion"] is not None]

for lam in (0.60, 0.65, 0.70, 0.75):
    for alpha in (0.45, 0.50):
        for sigma in (0.08, 0.10, 0.13):
            p = {"lam": lam, "eta": 0.90, "alpha": alpha, "sigma": sigma}
            recs = [A.score_item(it, p) for it in items]
            les = [r for r in recs if "V" in r]
            vm = float(np.median([r["V"] / (rv + 1e-9) for r, rv in zip(les, ref_v)]))
            vd = float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les]))
            de = float(np.median([r["de_med"] for r in recs]))
            dl = float(np.percentile([r["de_les"] for r in les], 95))
            gb = float(np.percentile([r.get("grad_bad", 1) for r in les], 95))
            ok = (vd >= 1.25 and 1.5 <= de <= 2.4 and dl <= 5.0 and gb <= 1.05)
            print(f"{'OK ' if ok else '   '}lam={lam:.2f} a={alpha:.2f} s={sigma:.2f} "
                  f"Vm={vm:.3f} Vd={vd:.3f} de={de:.2f} les={dl:.2f} gb={gb:.2f}", flush=True)
