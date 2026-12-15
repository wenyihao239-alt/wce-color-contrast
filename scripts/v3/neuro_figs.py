"""Neurocomputing single-column figure export (Figure_1 ... Figure_6).

Outputs 6.5 in full-width figures (Figure_5: 3.8 in) at 600 dpi
with Arial/DejaVu Sans, 8.5-9.5 pt text and embedded Type-42 fonts.
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle, Patch
from matplotlib.gridspec import GridSpec

ROOT = r"E:\wce"
OUT = r"E:\wce\v3_out"
TAB = os.path.join(OUT, "paper_assets", "tables")
RES = os.path.join(OUT, "results", "audit")
SRC = os.path.join(OUT, "paper_assets", "figures")

sys.path.insert(0, os.path.join(ROOT, "wce_v3", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)

import build_paper_assets as B  # noqa: E402
import paper_figs_v3 as F  # noqa: E402
from wce3.color import delta_e_2000, rgb_to_lab  # noqa: E402
from wce3.ops import clean_weight  # noqa: E402

C_BLUE = F.C_BLUE
C_ORANGE = F.C_ORANGE
C_GREEN = F.C_GREEN
C_PURPLE = F.C_PURPLE
C_GREY = F.C_GREY
C_YELLOW = F.C_YELLOW
C_SKY = F.C_SKY
CONDS = F.CONDS
disp = lambda x: {'ManifoldDyn': 'Manifold-Dyn'}.get(x, F.disp(x))


def setup():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    })


def save(fig, outdir, name, pad=0.12):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=600,
                    bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def fig1(d, outdir):
    src = os.path.join(B.OUT, "fig1_src")
    name = open(os.path.join(src, "name.txt")).read().strip()
    conds = ["O", "S", "L", "X", "H", "H_v2_active", "E"]
    labels = {"O": "O", "S": "S", "L": "L", "X": "X", "H": "H (blend)",
              "H_v2_active": disp("H_v2_active"), "E": "E"}
    ims = {}
    for c in conds:
        ims[c] = cv2.imread(os.path.join(src, c + ".png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    labS = rgb_to_lab(ims["S"])
    de = {c: float(np.median(delta_e_2000(rgb_to_lab(ims[c]), labS))) for c in conds}

    fig = plt.figure(figsize=(5.97, 3.0))
    left, right, gap = 0.03, 0.97, 0.012
    wcol = (right - left - 6 * gap) / 7
    top_y, top_h = 0.62, 0.27
    lab = os.path.join(d.ROOT_, "data", "labels", "O", "test", name + ".txt")
    rows = np.loadtxt(lab, ndmin=2)
    r = rows[np.argmax(rows[:, 3] * rows[:, 4])]
    x, y, w, h = r[1] * 576, r[2] * 576, r[3] * 576, r[4] * 576
    for j, c in enumerate(conds):
        ax = fig.add_axes([left + j * (wcol + gap), top_y, wcol, top_h])
        ax.imshow(ims[c].astype(np.uint8), aspect="auto")
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec="#F0E442", lw=0.9))
        ax.set_title(f"{labels[c]}\nΔE00={de[c]:.1f}", fontsize=9.0, pad=3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True); spine.set_linewidth(0.4)
        pad = 0.55 * max(w, h)
        x0 = int(max(0, x - w / 2 - pad)); x1 = int(min(575, x + w / 2 + pad))
        y0 = int(max(0, y - h / 2 - pad)); y1 = int(min(575, y + h / 2 + pad))
        axi = ax.inset_axes([0.03, 0.04, 0.34, 0.34])
        axi.imshow(ims[c][y0:y1, x0:x1].astype(np.uint8), aspect="auto")
        axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
        for spine in axi.spines.values():
            spine.set_edgecolor("#F0E442"); spine.set_linewidth(0.6)
    fig.text(0.018, 0.99, "(a)", ha="left", va="top", fontsize=9, fontweight="bold")

    base = fig.add_axes([0.03, 0.06, 0.38, 0.42])
    act = ims["H_v2_active"]
    nom = cv2.imread(os.path.join(src, "H_v2_active-nomask.png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    diff = np.abs(act - nom).mean(2)
    m = clean_weight(ims["O"])
    im = base.imshow(diff, cmap="magma", vmin=0, vmax=max(1.0, np.percentile(diff, 99)))
    base.contour(m, levels=[0.5], colors=[C_SKY], linewidths=0.6)
    base.set_xticks([]); base.set_yticks([]); base.grid(False)
    base.set_title("(b) " + disp("H_v2_active") + " - " + disp("H_v2_active-nomask"), fontsize=9.0, pad=4)
    cb = fig.colorbar(im, ax=base, fraction=0.035, pad=0.01)
    cb.ax.tick_params(labelsize=9.0)
    base.text(0.98, 0.98, "boundary: with | without mask", transform=base.transAxes,
              ha="right", va="top", fontsize=9.0,
              bbox=dict(fc="white", ec="none", alpha=0.85))
    yy, xx = np.where(m < 0.5)
    if len(xx):
        cx, cy = int(np.median(xx)), int(np.median(yy))
        hw = 40
        axi = base.inset_axes([0.66, 0.06, 0.32, 0.42])
        crop = np.concatenate([act[max(0, cy - hw):cy + hw, max(0, cx - hw):cx + hw],
                               nom[max(0, cy - hw):cy + hw, max(0, cx - hw):cx + hw]], axis=1)
        axi.imshow(crop.astype(np.uint8))
        axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)

    axh = fig.add_axes([0.535, 0.06, 0.435, 0.42])
    v = np.array(d.mask["values"]) * 100
    axh.hist(v, bins=np.arange(0, 101, 5), color=C_BLUE, alpha=0.85)
    axh.set_xlabel("Masked fraction of lesion box (%)")
    axh.set_ylabel("Lesion boxes", color=C_BLUE)
    axh.tick_params(axis="y", colors=C_BLUE)
    ax2 = axh.twinx()
    xs = np.sort(v)
    ax2.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=C_ORANGE, lw=1.0)
    ax2.set_ylabel("CDF", color=C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    s = d.mask["summary"]
    axh.text(0.98, 0.72, f"Mean = {s['mean']*100:.1f}%\nMedian = {s['median']*100:.1f}%\n"
                         f"p90 = {s['p90']*100:.1f}%",
             transform=axh.transAxes, ha="right", va="top", fontsize=9.0,
             bbox=dict(fc="white", ec="none", alpha=0.85))
    axh.set_title("(c) Lesion mask-occlusion distribution", fontsize=9.0, pad=4)
    save(fig, outdir, "Figure_1", pad=0.14)


def load_tables():
    t1 = list(csv.DictReader(open(os.path.join(TAB, "tab1_main_indomain.csv"), encoding="utf-8")))
    stats = {}
    for r in t1:
        mean, sd = r["AP50"].split("$\\pm$")
        stats[(r["Model"], r["Cond."])] = (float(mean), float(sd))
    t2 = list(csv.DictReader(open(os.path.join(TAB, "tab2_cross_rendering_fixed.csv"), encoding="utf-8")))
    rows = []
    for r in t2:
        rows.append({
            "arch": r["Model"], "train": r["Train"].replace("\\_", "_"),
            "cells": {c: float(r[c]) for c in CONDS},
            "own": float(r["Own"]), "off": float(r["Off-diag"]),
            "ret": float(r["Retention"]),
        })
    return stats, rows


def fig2(d, outdir, stats, rows):
    fig = plt.figure(figsize=(6.28, 2.5), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.90, 2.20, 0.90], wspace=0.12)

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
              bbox_transform=ax.transData, fontsize=9.0)
    ax.set_title("(a) In-domain (mean ± sd)", fontsize=9)

    sub = gs[0, 1].subgridspec(2, 1, hspace=0.55)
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
                axh.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.7,
                         color="#111111" if v < 0.40 else "white")
            if trs[i] in CONDS:
                jj = CONDS.index(trs[i])
                axh.add_patch(Rectangle((jj - 0.5, i - 0.5), 1, 1, fill=False,
                                        ec=C_ORANGE, lw=1.2))
        axh.set_title(("(b) " if k == 0 else "") + title, fontsize=9.0)
    cb = fig.colorbar(im, ax=fig.axes[-2:], fraction=0.025, pad=0.008)
    cb.ax.tick_params(labelsize=9.0)

    ax = fig.add_subplot(gs[0, 2])
    pr = json.load(open(os.path.join(RES, "probe_cluster_recompute.json"), encoding="utf-8"))
    for key, color, marker, label in (("dinov2", C_GREEN, "o", "DINOv2"),
                                      ("endovit", C_PURPLE, "^", "EndoViT")):
        ax.plot(range(6), [pr[key]["clean_auroc"][c] for c in CONDS],
                marker=marker, ms=3, color=color, lw=1.0, label=label)
    ax.set_xticks(range(6)); ax.set_xticklabels(CONDS)
    ax.set_ylim(0.80, 1.01); ax.set_ylabel("AUROC")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.13),
              ncol=2, handlelength=1.0, columnspacing=0.7, borderaxespad=0.2,
              fontsize=8.5)
    ax.set_title("(c) Frozen-probe AUROC", fontsize=8.8, pad=24)
    save(fig, outdir, "Figure_2", pad=0.15)


def fig3(d, outdir, rows):
    fig = plt.figure(figsize=(6.30, 2.7), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.16)

    pairs = [("S", "O"), ("H", "O"), ("O", "S"), ("O", "H"), ("S", "X"), ("H", "X"), ("H", "E")]
    rtalign = json.load(open(os.path.join(OUT, "rt_align_4seed.json"), encoding="utf-8"))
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
        ax.text(i, top + 0.018, f"{am[i]-bm[i]:+.2f}", ha="center", fontsize=9.0,
                color=C_ORANGE if am[i] < bm[i] else "#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}|{c}" for m, c in pairs], rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("Test AP50"); ax.set_ylim(0, 0.91)
    ax.legend(frameon=False, loc="upper left", fontsize=9.0)
    ax.set_title("(a) RT-DETR-L, four seeds", fontsize=9)
    ax.text(6, 0.865, "CLAHE boundary", ha="center", va="center", fontsize=9.0,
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
        if l in ("D-mild", "S"):
            ax.annotate(l, (x_, y_), textcoords="offset points",
                        xytext=(-30, -4), ha="right", fontsize=9.0)
        else:
            ax.annotate(l, (x_, y_), textcoords="offset points",
                        xytext=(4, -9), fontsize=9.0)
    i = labs.index("Manifold-Aug")
    ax.annotate("Manifold-Aug\nRet.=1.00", (xs[i], ys[i]),
                xytext=(-2, -28), textcoords="offset points", fontsize=9.0,
                ha="left", arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
    j = labs.index("Manifold-Dyn")
    ax.annotate("Manifold-Dyn\n(Ret.=0.97)", (xs[j], ys[j]),
                xytext=(-8, 8), textcoords="offset points", fontsize=9.0,
                ha="right", arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
    ax.set_xlabel("Own in-domain AP50")
    ax.set_ylabel("Off-diagonal mean AP50")
    ax.set_xlim(0.44, 0.49); ax.set_ylim(0.29, 0.51)
    ax.set_title("(b) In-domain vs cross-rendering", fontsize=9)
    save(fig, outdir, "Figure_3")


def fig4(d, outdir):
    fig = plt.figure(figsize=(6.29, 2.6), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.16)

    ax = fig.add_subplot(gs[0, 0])
    grid = np.logspace(np.log10(5e-4), np.log10(200), 240)
    for prefix, color, arch in (("wave1_", C_BLUE, "YOLOv5s"),
                                ("rt_", C_ORANGE, "RT-DETR-L")):
        recs, pts = [], []
        for cond in ("O", "S", "H"):
            p = os.path.join(d.DETS_, f"{prefix}{cond}_s42_test.npz")
            if not os.path.exists(p):
                continue
            s, rec, fp = F.froc_curve(p)
            fp = np.maximum(fp, 5e-4)
            order = np.argsort(fp)
            fp, rec = fp[order], rec[order]
            recs.append(np.interp(grid, fp, rec))
            k = np.searchsorted(-s, -0.24)
            if 0 < k < len(s):
                pts.append((max(fp[k], 5e-4), rec[k]))
        arr = np.vstack(recs)
        mean, lo, hi = np.nanmean(arr, 0), np.nanmin(arr, 0), np.nanmax(arr, 0)
        ax.fill_between(grid, lo, hi, color=color, alpha=0.16, lw=0,
                        label="_nolegend_")
        ax.plot(grid, mean, color=color, lw=1.6, label=f"{arch} mean")
        for xp, yp in pts:
            ax.plot(xp, yp, "o", mfc="none", mec=color, ms=4, mew=0.9)
    ax.axhline(0.781, color=C_GREY, ls="--", lw=0.8)
    ax.text(0.0012, 0.79, "recall = 0.781", fontsize=8.5, color=C_GREY)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xlabel("Mean FPs per normal frame (n = 723)")
    ax.set_ylabel("Lesion recall")
    ax.set_ylim(0.2, 0.9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=1)
    ax.set_title("(a) FROC curves", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    conds = ["O", "S", "H"]; x = np.arange(3); w = 0.2
    ax.bar(x - 1.5 * w, [d.yolo[c]["fp"] for c in conds], w, color=C_BLUE, label="YOLO @0.24")
    ax.bar(x - 0.5 * w, [d.rt[c]["fp"] for c in conds], w, color=C_ORANGE, label="RT @0.24")
    ax.bar(x + 0.5 * w, [d.eq.get(c, np.nan) for c in conds], w, color=C_BLUE, alpha=0.45,
           label="YOLO @eq.")
    ax.bar(x + 1.5 * w, [d.eq.get("RT" + c, np.nan) for c in conds], w, color=C_ORANGE, alpha=0.45,
           label="RT @eq.")
    ax.set_yscale("log"); ax.set_ylim(40, 12000)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("Normal-frame FP")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax.set_title("(b) Working point reversal", fontsize=9)
    save(fig, outdir, "Figure_4")


def fig5(d, outdir):
    de = np.array([float(r["de_med"]) for r in d.grid])
    vd = np.array([float(r["v_detail"]) for r in d.grid])
    les = np.array([float(r["lesion_p95"]) for r in d.grid])
    ok = (les <= 5.0) & (vd >= 1.25) & (de <= 2.5)
    fig, ax = plt.subplots(figsize=(3.60, 3.0), constrained_layout=True)
    ax.add_patch(Rectangle((0.6, 1.25), 1.9, 0.30, color=C_GREEN, alpha=0.10, lw=0))
    sc = ax.scatter(de[les <= 5], vd[les <= 5], c=les[les <= 5], cmap="viridis", vmin=2.5, vmax=10,
                    s=20, edgecolor="k", lw=0.4)
    ax.scatter(de[les > 5], vd[les > 5], c=les[les > 5], cmap="viridis", vmin=2.5, vmax=10,
               s=20, marker="x", lw=0.7)
    ax.axvline(2.5, color=C_GREY, ls="--", lw=0.7)
    ax.axhline(1.25, color=C_GREY, ls="--", lw=0.7)
    ax.scatter(de[ok], vd[ok], s=80, marker="*", color=C_ORANGE, edgecolor="k",
               lw=0.4, zorder=5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Lesion p95 ΔE00", fontsize=9.0)
    cb.ax.tick_params(labelsize=9)
    ax.set_xlabel("Global median ΔE00")
    ax.set_ylabel("Vdetail ratio")
    ax.text(0.97, 0.96, f"{int(ok.sum())} / {len(ok)} feasible\n"
                        f"max V = {vd[ok].max():.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.0, color=C_ORANGE,
            bbox=dict(fc="white", ec=C_GREY, lw=0.5, alpha=0.95))
    ax.set_xlim(0.6, 2.7); ax.set_ylim(1.05, 1.52)
    save(fig, outdir, "Figure_5")


def fig6(d, outdir):
    classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
    show = ["S", "O", "H", "H_v2_active", "CalibManifold_Aug", "HSV"]
    colors = [C_GREY, C_BLUE, C_GREEN, C_YELLOW, C_PURPLE, C_ORANGE]
    fig, axes = plt.subplots(1, 4, figsize=(6.30, 2.3), constrained_layout=True, sharey=True)
    for k, cls in enumerate(classes):
        ax = axes[k]
        x = np.arange(len(show)); w = 0.38
        yv = [d.ibd["yolo"][cls][m]["ap50"] if m in d.ibd["yolo"][cls] else np.nan for m in show]
        rv = [d.ibd["rt"][cls][m]["ap50"] if m in d.ibd["rt"][cls] else np.nan for m in show]
        ax.bar(x - w / 2, yv, w, color=colors, alpha=0.95)
        ax.bar(x + w / 2, rv, w, color=colors, alpha=0.45)
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in show], rotation=60, ha="right", fontsize=8.5)
        ax.set_ylim(0, 0.88)
        ax.set_title(f"({chr(97+k)}) {cls}", fontsize=9.0)
        if k == 0:
            ax.set_ylabel("Test AP50")
        if cls == "Bleeding":
            idx = show.index("HSV")
            ax.plot(idx - w / 2, 0.45, marker="*", ms=8, color=C_ORANGE)
            ax.annotate("p < 0.001", (idx - w / 2, 0.62), fontsize=9.0, ha="center",
                        va="bottom", color=C_ORANGE,
                        bbox=dict(fc="white", ec="none", alpha=0.9))
    handles = [Patch(facecolor=C_GREY, alpha=0.95, label="YOLOv5s"),
               Patch(facecolor=C_GREY, alpha=0.45, label="RT-DETR-L")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9.0,
               bbox_to_anchor=(0.5, 1.12))
    save(fig, outdir, "Figure_6", pad=0.14)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(OUT, "neurocomputing_submission", "latex_source")
    os.makedirs(outdir, exist_ok=True)
    setup()
    d = B.Data()
    stats, rows = load_tables()
    fig1(d, outdir)
    fig2(d, outdir, stats, rows)
    fig3(d, outdir, rows)
    fig4(d, outdir)
    fig5(d, outdir)
    fig6(d, outdir)
    print("neuro figures written to", outdir)


if __name__ == "__main__":
    main()
