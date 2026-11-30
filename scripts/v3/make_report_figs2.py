"""Extra figures for the consolidated report: robustness trade-off and IBD subgroups."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"E:\wce\v3_out"
FIG = os.path.join(OUT, "figures")
CONDS = ["O", "S", "L", "X", "H", "E"]

b = json.load(open(os.path.join(OUT, "report_assets.json"), encoding="utf-8"))
cross = b["yolo_cross"]
main = {r["cond"]: r["ap50"] for r in b["yolo"]}

# 1) in-domain vs retention
models = ["O", "S", "H_v2", "H_v2_active", "HSV", "CalibManifold_Aug"]
label = {"O": "O", "S": "S (baseline)", "H_v2": "H_v2",
         "H_v2_active": "H_v2_active", "HSV": "HSV_Aug",
         "CalibManifold_Aug": "CalibManifold_Aug"}
pts = []
for m in models:
    diag = cross.get(f"{m}|S")
    off = [cross.get(f"{m}|{c}") for c in CONDS if c != "S"]
    off = [v for v in off if v is not None]
    if diag is None or not off:
        continue
    pts.append((main.get(m, diag), float(np.mean(off)) / diag, m, diag, float(np.mean(off))))

fig, ax = plt.subplots(figsize=(7.2, 4.8))
for x, y, m, diag, off in pts:
    color = "#C44E52" if m == "CalibManifold_Aug" else "#4C72B0"
    ax.scatter(x, y, s=90, color=color, zorder=3)
    ax.annotate(label[m], (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.set_xlabel("in-domain AP50 (trained and tested on S)")
ax.set_ylabel("cross-rendering retention (off-diagonal mean / in-domain)")
ax.set_title("In-domain accuracy vs cross-rendering robustness")
ax.set_ylim(0.55, 1.05)
ax.set_xlim(0.42, 0.49)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig9_tradeoff.png"), dpi=150)
plt.close(fig)
print("fig9")

# 2) IBD subgroups
ibd = json.load(open(os.path.join(OUT, "ibd_subgroup.json"), encoding="utf-8"))
classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
show = ["S", "H_v2_active", "HSV", "CalibManifold_Aug"]
colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, fam in zip(axes, ("yolo", "rt")):
    x = np.arange(len(classes))
    w = 0.8 / len(show)
    for i, m in enumerate(show):
        if m not in ibd[fam].get(classes[0], {}):
            continue
        vals = [ibd[fam][c][m]["ap50"] for c in classes]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=m, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("AP50")
    ax.set_title("YOLOv5s" if fam == "yolo" else "RT-DETR-L")
    ax.legend(fontsize=8)
fig.suptitle("IBD-related lesion classes: per-class AP50")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig10_ibd_subgroups.png"), dpi=150)
plt.close(fig)
print("fig10")
