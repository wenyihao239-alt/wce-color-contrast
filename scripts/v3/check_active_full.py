import json
import sys

import numpy as np

sys.path.insert(0, "/mnt/data2/wyh/wce/v3/scripts")
sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
import exp1_active as A

A.DEV = "cpu"
d = json.load(open("/mnt/data2/wyh/wce/v3_out/exp1_active.json"))
p = d["best_params"]
items = A.prepare("val", 30, 10, scale=1.0)
recs = [A.score_item(it, p) for it in items]
les = [r for r in recs if "V" in r]
ref_v = [A.vis_metrics(it["c"], it["c"], it)[0] for it in items if it["lesion"] is not None]
vm = float(np.median([r["V"] for r in les]))
print("full-res params", {k: round(v, 4) for k, v in p.items()})
print("V_mean", round(vm, 4),
      "V_mean_ratio", round(float(np.median([r["V"] / (rv + 1e-9) for r, rv in zip(les, ref_v)])), 4),
      "V_detail_ratio", round(float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les])), 4))
print("de_med", round(float(np.median([r["de_med"] for r in recs])), 4))
print("de_les_p95", round(float(np.percentile([r["de_les"] for r in les], 95)), 4))
print("grad_bad_p95", round(float(np.percentile([r.get("grad_bad", 1.0) for r in les], 95)), 4))
print("grad_clean_p95", round(float(np.percentile([r.get("grad_clean", 1.0) for r in les], 95)), 4))
