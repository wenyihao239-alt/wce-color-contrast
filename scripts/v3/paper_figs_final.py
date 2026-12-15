"""Final fig2 / fig3 redraw from the four-seed table and cluster-isolated probes."""
import csv
import json
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

ROOT = r"E:\wce\v3_out"
TAB = os.path.join(ROOT, "paper_assets", "tables")
FIG = os.path.join(ROOT, "paper_assets", "figures")
LNCS = os.path.join(ROOT, "paper_submission", "lncs", "figures")

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GREY = "#7F7F7F"
CONDS = ["O", "S", "L", "X", "H", "E"]


def disp(x):
    return {"H_v2": "D-mild", "H_v2_active": "D-FLLF", "HSV": "HSV-Aug",
            "CalibManifold_Aug": "Manifold-Aug", "ManifoldDyn": "Manifold-Dyn",
            "H": "H"}.get(x, x)


def save(fig, name):
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=600,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10.5, "axes.titlesize": 10,
    "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": 0.5,
    "grid.alpha": 0.25, "pdf.fonttype": 42,
    "axes.unicode_minus": False, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150,
})

# ---- load table 1
t1 = list(csv.DictReader(open(os.path.join(TAB, "tab1_main_indomain.csv"), encoding="utf-8")))
stats = {}
for r in t1:
    mean, sd = r["AP50"].split("$\\pm$")
    stats[(r["Model"], r["Cond."])] = (float(mean), float(sd))

# ---- load table 2
t2 = list(csv.DictReader(open(os.path.join(TAB, "tab2_cross_rendering_fixed.csv"), encoding="utf-8")))
rows = []
for r in t2:
    rows.append({
        "arch": r["Model"], "train": r["Train"].replace("\\_", "_"),
        "cells": {c: float(r[c]) for c in CONDS},
        "own": float(r["Own"]), "off": float(r["Off-diag"]),
        "ret": float(r["Retention"]),
    })

# ---- fig 2
fig = plt.figure(figsize=(4.803, 1.55), constrained_layout=True)
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.35, 1.0])

ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(CONDS))
for arch, color, marker, label in (("YOLOv5s", C_BLUE, "o", "YOLOv5s"),
                                   ("RT-DETR-L", C_ORANGE, "s", "RT-DETR-L")):
    m = [stats[(arch, c)][0] for c in CONDS]
    s = [stats[(arch, c)][1] for c in CONDS]
    ax.errorbar(x, m, yerr=s, marker=marker, ms=3.2, lw=1.0, capsize=2,
                color=color, label=label)
ax.set_xticks(x); ax.set_xticklabels(CONDS)
ax.set_ylabel("Test AP50"); ax.set_ylim(0.42, 0.67)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.545),
          bbox_transform=ax.transData)
ax.set_title("(a) In-domain (mean ± sd)", fontsize=9)

sub = gs[0, 1].subgridspec(2, 1, hspace=0.45)
for k, (arch, trs, title) in enumerate((
        ("YOLOv5s", ["S", "H_v2", "H_v2_active"], "YOLOv5s"),
        ("RT-DETR-L", ["O", "S", "H"], "RT-DETR-L"))):
    rr = [q for q in rows if q["arch"] == arch]
    mat = np.array([[next(q for q in rr if q["train"] == t)["cells"][c] for c in CONDS]
                    for t in trs])
    axh = fig.add_subplot(sub[k])
    im = axh.imshow(mat, cmap="YlGnBu", vmin=0.15, vmax=0.65, aspect="auto")
    axh.set_xticks(range(6)); axh.set_xticklabels(CONDS, fontsize=9.0)
    axh.set_yticks(range(len(trs)))
    axh.set_yticklabels([disp(t) for t in trs], fontsize=9.0)
    axh.grid(False)
    for i in range(len(trs)):
        for j in range(6):
            v = mat[i, j]
            axh.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.0,
                     color="#111111" if v < 0.40 else "white")
        if trs[i] in CONDS:
            jj = CONDS.index(trs[i])
            axh.add_patch(Rectangle((jj - 0.5, i - 0.5), 1, 1, fill=False,
                                    ec=C_ORANGE, lw=1.2))
    axh.set_title(("(b) " if k == 0 else "") + title, fontsize=9)
cb = fig.colorbar(im, ax=fig.axes[-2:], fraction=0.046, pad=0.02)
cb.ax.tick_params(labelsize=9.0)

ax = fig.add_subplot(gs[0, 2])
pr = json.load(open(os.path.join(ROOT, "results", "audit",
                                 "probe_cluster_recompute.json"), encoding="utf-8"))
for key, color, marker, label in (("dinov2", C_GREEN, "o", "DINOv2"),
                                  ("endovit", C_PURPLE, "^", "EndoViT")):
    ax.plot(range(6), [pr[key]["clean_auroc"][c] for c in CONDS],
            marker=marker, ms=3, color=color, lw=1.0, label=label)
srow = next(q for q in rows if q["arch"] == "YOLOv5s" and q["train"] == "S")
rrow = next(q for q in rows if q["arch"] == "RT-DETR-L" and q["train"] == "S")
ax.axhline(srow["ret"], color=C_BLUE, ls="--", lw=1.0)
ax.axhline(rrow["ret"], color=C_ORANGE, ls=":", lw=1.0)
ax.set_xticks(range(6)); ax.set_xticklabels(CONDS)
ax.set_ylim(0.60, 1.02); ax.set_ylabel("AUROC / retention")
ax.text(0.98, srow["ret"] + 0.012, f"YOLO ret. {srow['ret']:.2f}",
        color=C_BLUE, fontsize=9.0, ha="right", transform=ax.get_yaxis_transform())
ax.text(0.98, rrow["ret"] + 0.012, f"RT ret. {rrow['ret']:.2f}",
        color=C_ORANGE, fontsize=9.0, ha="right", transform=ax.get_yaxis_transform())
ax.text(0.55, 0.40, "DINOv2 spread 0.075", color=C_GREEN, fontsize=9.0,
        transform=ax.transAxes)
ax.text(0.55, 0.85, "EndoViT spread 0.005", color=C_PURPLE, fontsize=9.0,
        transform=ax.transAxes)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.86))
ax.set_title("(c) Cluster-isolated frozen probes", fontsize=9)
save(fig, "fig2_decoupling")
shutil.copy2(os.path.join(FIG, "fig2_decoupling.pdf"),
             os.path.join(FIG, "fig2_decoupling_overview.pdf"))
shutil.copy2(os.path.join(FIG, "fig2_decoupling.png"),
             os.path.join(FIG, "fig2_decoupling_overview.png"))

# ---- fig 3
fig = plt.figure(figsize=(4.803, 1.64), constrained_layout=True)
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0])

pairs = [("S", "O"), ("H", "O"), ("O", "S"), ("O", "H"), ("S", "X"), ("H", "X"), ("H", "E")]
rtalign = json.load(open(os.path.join(ROOT, "rt_align_4seed.json"), encoding="utf-8"))
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(pairs)); w = 0.36
bm, bs, am, asd = [], [], [], []
for m, c in pairs:
    cell = next(r["cells"][c] for r in rtalign if r["model"] == m)
    bm.append(cell["b_mean"]); bs.append(cell["b_sd"])
    am.append(cell["a_mean"]); asd.append(cell["a_sd"])
ax.bar(x - w / 2, bm, w, yerr=bs, capsize=2, color=C_GREY, label="Baseline")
ax.bar(x + w / 2, am, w, yerr=asd, capsize=2, color=C_GREEN, label="Input Lab alignment")
for i in range(len(pairs)):
    top = max(bm[i] + bs[i], am[i] + asd[i])
    ax.text(i, top + 0.025, f"{am[i]-bm[i]:+.2f}", ha="center", fontsize=9.0,
            color=C_ORANGE if am[i] < bm[i] else "#222222")
ax.set_xticks(x)
ax.set_xticklabels([f"{m}|{c}" for m, c in pairs], rotation=30, ha="right", fontsize=9.0)
ax.set_ylabel("Test AP50"); ax.set_ylim(0, 0.88)
ax.legend(frameon=False, loc="upper left")
ax.set_title("(a) RT-DETR-L, four seeds", fontsize=9)
ax.text(6, 0.70, "CLAHE boundary", ha="center", va="center", fontsize=9.0,
        color=C_ORANGE, bbox=dict(fc="white", ec=C_ORANGE, lw=0.6, pad=2))

ax = fig.add_subplot(gs[0, 1])
show = ["S", "H_v2", "H_v2_active", "HSV", "CalibManifold_Aug", "ManifoldDyn"]
xs, ys, labs = [], [], []
for m in show:
    q = next(r for r in rows if r["arch"] == "YOLOv5s" and r["train"] == m)
    xs.append(q["own"]); ys.append(q["off"]); labs.append(disp(m))
for r in (1.0, 0.8, 0.7):
    xx = np.linspace(0.44, 0.49, 50)
    ax.plot(xx, r * xx, ls="--", lw=0.8, color=C_GREY, alpha=0.7)
    ax.text(0.486, r * 0.486 - 0.005, f"Ret={r:.2f}", fontsize=9.0, color=C_GREY,
            ha="right", va="top")
ax.scatter(xs, ys, s=40, color=C_BLUE, zorder=3)
for x_, y_, l in zip(xs, ys, labs):
    if l in ("Manifold-Aug", "Manifold-Dyn"):
        continue
    ax.annotate(l, (x_, y_), textcoords="offset points",
                xytext=(4, -9), fontsize=9.0)
i = labs.index("Manifold-Aug")
ax.annotate("Manifold-Aug\nRet.=1.00", (xs[i], ys[i]),
            xytext=(-2, -30), textcoords="offset points", fontsize=9.0,
            ha="left", arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
j = labs.index("Manifold-Dyn")
ax.annotate("Manifold-Dyn (Ret.=0.97)", (xs[j], ys[j]),
            xytext=(-6, 14), textcoords="offset points", fontsize=9.0,
            ha="right", arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
ax.set_xlabel("Own in-domain AP50")
ax.set_ylabel("Off-diagonal mean AP50")
ax.set_xlim(0.44, 0.49); ax.set_ylim(0.29, 0.49)
ax.set_title("(b) In-domain vs cross-rendering", fontsize=9)
save(fig, "fig3_remedies")
shutil.copy2(os.path.join(FIG, "fig3_remedies.pdf"),
             os.path.join(FIG, "fig3_remedies_tradeoff.pdf"))
shutil.copy2(os.path.join(FIG, "fig3_remedies.png"),
             os.path.join(FIG, "fig3_remedies_tradeoff.png"))

for f in ("fig2_decoupling", "fig3_remedies"):
    shutil.copy2(os.path.join(FIG, f + ".pdf"), os.path.join(LNCS, f + ".pdf"))
print("figures written")
