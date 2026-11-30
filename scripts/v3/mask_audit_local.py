"""Mask contamination audit over lesion boxes (local) + figure."""
import glob
import json
import os
import sys

import numpy as np

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3 import data as D
from wce3.ops import clean_weight

rows = []
names = D.split_names("O", "val")
count = 0
for n in names:
    g = D.labels_xyxy("O", "val", n)
    if len(g) == 0:
        continue
    o = D.load_rgb("O", "val", n)
    w = clean_weight(o)
    for b in g:
        x1, y1, x2, y2 = [int(round(v)) for v in b[1:5]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(575, x2), min(575, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        rows.append(float((w[y1:y2, x1:x2] < 0.5).mean()))
    count += 1
    if count >= 300:
        break

rows = np.array(rows)
summary = {
    "n_boxes": int(len(rows)),
    "mean": float(rows.mean()),
    "median": float(np.median(rows)),
    "p90": float(np.percentile(rows, 90)),
    "frac_gt10": float((rows > 0.10).mean()),
    "frac_gt30": float((rows > 0.30).mean()),
}
with open(os.path.join(LOCAL, "v3_out", "mask_audit.json"), "w") as f:
    json.dump({"summary": summary, "values": rows.tolist()}, f)
print(summary)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.hist(rows * 100, bins=np.arange(0, 101, 5), color="#4C72B0")
ax.set_xlabel("% of lesion box covered by specular / bile mask")
ax.set_ylabel("lesion boxes")
ax.set_title(f"Mask contamination audit (n={len(rows)} boxes)")
ax.axvline(10, color="gray", ls="--")
fig.tight_layout()
fig.savefig(os.path.join(LOCAL, "v3_out", "figures", "fig7_mask_audit.png"), dpi=150)
plt.close(fig)
print("saved figure")
