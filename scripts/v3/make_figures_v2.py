"""Regenerate all report figures (v2, unified publication style)."""
import csv
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = r"E:\wce"
OUT = os.path.join(ROOT, "v3_out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 200,
    "savefig.dpi": 200,
})

CONDS = ["O", "S", "L", "X", "H", "E"]
CN = {"O": "O  original", "S": "S  calibrated", "L": "L  tone only",
      "X": "X  chroma only", "H": "H_v1  detail (linear CP)",
      "E": "E  CLAHE"}
C_MAIN = "#3B6EA5"
C_VAR = "#C0504D"
C_OK = "#2E7D5B"
C_GRAY = "#7F7F7F"

B = json.load(open(os.path.join(OUT, "report_assets.json"), encoding="utf-8"))


def pick_lesion():
    """Find a test frame that has a lesion box and exists in all conditions."""
    for f in sorted(os.listdir(os.path.join(ROOT, "data", "v2", "O", "test")))[:400]:
        if not f.endswith(".png"):
            continue
        name = f[:-4]
        lab = os.path.join(ROOT, "data", "labels", "O", "test", name + ".txt")
        if not os.path.exists(lab) or os.path.getsize(lab) == 0:
            continue
        rows = np.loadtxt(lab, ndmin=2)
        img = os.path.join(ROOT, "data", "v2", "S", "test", f)
        if rows.shape[0] and os.path.exists(img):
            # largest box, in pixels (normalised xywh)
            r = rows[np.argmax(rows[:, 3] * rows[:, 4])]
            x, y, w, h = r[1] * 576, r[2] * 576, r[3] * 576, r[4] * 576
            return name, (x - w / 2, y - h / 2, w, h)
    return None, None


def lesion_box(name):
    lab = os.path.join(ROOT, "data", "labels", "O", "test", name + ".txt")
    if not os.path.exists(lab) or os.path.getsize(lab) == 0:
        return None
    rows = np.loadtxt(lab, ndmin=2)
    r = rows[np.argmax(rows[:, 3] * rows[:, 4])]
    x, y, w, h = r[1] * 576, r[2] * 576, r[3] * 576, r[4] * 576
    return (x - w / 2, y - h / 2, w, h)


def fig1():
    nmf = os.path.join(OUT, "fig1_src", "name.txt")
    if os.path.exists(nmf):
        name = open(nmf, encoding="utf-8").read().strip()
        box = lesion_box(name)
    else:
        name, box = pick_lesion()
    if name is None:
        return
    panels = [("O", "O  original"), ("S", "S  calibrated"), ("L", "L  tone only"),
              ("X", "X  chroma only"), ("H", "H_v1  detail (linear CP)"), ("E", "E  CLAHE"),
              ("H_v2", "H_v2  soft mask + FLLF"), ("H_v2_active", "H_v2_active  feasible edge"),
              ("H_v2_active-nomask", "H_v2_active-nomask  mask ablation")]
    src = os.path.join(OUT, "fig1_src")
    fig, axes = plt.subplots(3, 3, figsize=(11.2, 11.0))
    for ax, (c, title) in zip(axes.ravel(), panels):
        p = os.path.join(src, c + ".png")
        if not os.path.exists(p):
            p = os.path.join(ROOT, "data", "v2", c, "test", name + ".png")
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            ax.axis("off")
            ax.set_title(title, fontsize=9.5)
            continue
        ax.imshow(im[:, :, ::-1])
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
        if box is not None:
            x, y, w, h = box
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#FFD400", lw=1.2))
            axins = ax.inset_axes([0.66, 0.04, 0.32, 0.32])
            x0, y0 = int(max(0, x)), int(max(0, y))
            x1, y1 = int(min(575, x + w)), int(min(575, y + h))
            pad = 18
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(575, x1 + pad), min(575, y1 + pad)
            if x1 > x0 and y1 > y0:
                axins.imshow(im[y0:y1, x0:x1, ::-1])
            axins.set_xticks([])
            axins.set_yticks([])
            for s in axins.spines.values():
                s.set_edgecolor("#FFD400")
                s.set_linewidth(1.0)
    fig.text(0.5, 0.955, "Shared rendering set (top two rows)", ha="center", fontsize=10.5,
             color="#333333")
    fig.text(0.5, 0.335, "H_v2 family: soft mask, mask release and the mask ablation (bottom row)",
             ha="center", fontsize=10.5, color="#333333")
    fig.suptitle(f"Same frame, nine photometric conditions (lesion inset in yellow)  —  {name}",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(FIG, "fig1_conditions.png"), bbox_inches="tight")
    plt.close(fig)


def fig2():
    rows = B["yolo"]
    labels = [r["cond"] for r in rows]
    ap = np.array([r["ap50"] for r in rows])
    sd = np.array([r["sd"] for r in rows])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(rows))
    colors = []
    for lab in labels:
        if lab in ("HSV", "CalibManifold_Aug"):
            colors.append(C_VAR)
        elif lab in ("H_v2_active", "H_v2_active-nomask"):
            colors.append("#B8860B")
        else:
            colors.append(C_MAIN)
    ax.bar(x, ap, yerr=sd, capsize=3, color=colors, width=0.66,
           error_kw={"elinewidth": 0.9})
    ax.axhline(0.4795, color=C_GRAY, ls="--", lw=1)
    ax.text(len(rows) - 0.4, 0.4795 + 0.0015, "S baseline", color=C_GRAY,
            ha="right", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.40, 0.52)
    ax.set_ylabel("test AP50 (mean ± sd)")
    for i, r in enumerate(rows):
        ax.text(i, r["ap50"] + r["sd"] + 0.004, f"{r['ap50']:.3f}\nn={r['n']}",
                ha="center", fontsize=7.2, color="#333333")
    ax.set_title("YOLOv5s: in-domain results (strict protocol, conf = 0.24)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_main_results.png"))
    plt.close(fig)


def fig3():
    rows = B["rt"]
    labels = [r["cond"] for r in rows]
    ap = [r["ap50"] for r in rows]
    sd = [r["sd"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(rows))
    ax.bar(x, ap, yerr=sd, capsize=3, color=C_OK, width=0.6,
           error_kw={"elinewidth": 0.9})
    ax.axhspan(0.4795, 0.4831, color=C_GRAY, alpha=0.22,
               label="YOLOv5s range (0.480–0.483)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['cond']}\nn={r['n']}" for r in rows])
    ax.set_ylim(0.45, 0.68)
    ax.set_ylabel("test AP50 (mean ± sd)")
    ax.set_title("RT-DETR-L on the same renderings (COCO-pretrained, 640 px, 50 ep)")
    for i, r in enumerate(rows):
        ax.text(i, r["ap50"] + 0.006, f"{r['ap50']:.3f}", ha="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_rtdetr_results.png"))
    plt.close(fig)


def heat(ax, models, mat, title, vmin=0.1, vmax=0.65, diag=None):
    im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(CONDS)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_xlabel("test rendering")
    ax.set_ylabel("training domain")
    ax.set_title(title)
    ax.grid(False)
    for i in range(len(models)):
        for j in range(len(CONDS)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v < 0.33 else "#1a1a1a",
                    fontweight="bold" if diag and diag[i] == j else "normal")
    return im


def fig4():
    ymodels = ["O", "S", "H_v2", "H_v2_active"]
    rmodels = ["O", "S", "H"]
    ym = np.array([[B["yolo_cross"].get(f"{m}|{c}", np.nan) for c in CONDS] for m in ymodels])
    rm = np.array([[B["rt_cross"].get(f"{m}|{c}", np.nan) for c in CONDS] for m in rmodels])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0))
    heat(axes[0], ymodels, ym, "YOLOv5s: train domain × test rendering",
         diag=[CONDS.index(m) if m in CONDS else -1 for m in ymodels])
    im = heat(axes[1], rmodels, rm, "RT-DETR-L: train domain × test rendering",
              diag=[CONDS.index(m) for m in rmodels])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("AP50")
    fig.savefig(os.path.join(FIG, "fig4_cross_rendering.png"), bbox_inches="tight")
    plt.close(fig)


def fig5():
    yfp = B["eq_fp_yolo"]
    rfp = B["eq_fp_rt"]
    names, vals, cols = [], [], []
    for r in yfp:
        names.append("YOLO " + r["tag"].replace("wave1_", "").replace("_s42", ""))
        vals.append(r["fp_equal_sens"])
        cols.append(C_MAIN)
    for r in rfp:
        names.append("RT " + r["tag"].replace("rt_", "").replace("_s42", ""))
        vals.append(r["fp_equal_sens"])
        cols.append(C_OK)
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    cols = [cols[i] for i in order]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    y = np.arange(len(names))
    ax.barh(y, vals, color=cols, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("normal-frame FP on test (723 frames) at matched recall = 0.78")
    ax.set_title("Equal-sensitivity comparison (lower is better)")
    for yi, v in zip(y, vals):
        ax.text(v * 1.08, yi, f"{v:,}", va="center", fontsize=7.5)
    ax.axvline(723, color=C_GRAY, ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_equal_sensitivity.png"))
    plt.close(fig)


def fig6():
    ya, ra = B["yolo_align"], B["rt_align"]
    ymodels = ["O", "S", "H_v2", "H_v2_active"]
    rmodels = ["O", "S", "H"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), sharey=True)
    for ax, models, data, title in (
            (axes[0], ymodels, ya, "YOLOv5s"),
            (axes[1], rmodels, ra, "RT-DETR-L")):
        x = np.arange(len(CONDS))
        base = [np.nanmean([data.get(f"{m}|{c}", [np.nan, np.nan])[0] for m in models]) for c in CONDS]
        alig = [np.nanmean([data.get(f"{m}|{c}", [np.nan, np.nan])[1] for m in models]) for c in CONDS]
        w = 0.36
        ax.bar(x - w / 2, base, w, label="baseline", color="#B0B0B0")
        ax.bar(x + w / 2, alig, w, label="input Lab alignment", color=C_OK)
        for i, c in enumerate(CONDS):
            pts_b = [data.get(f"{m}|{c}", [np.nan, np.nan])[0] for m in models]
            pts_a = [data.get(f"{m}|{c}", [np.nan, np.nan])[1] for m in models]
            ax.scatter([i - w / 2] * len(pts_b), pts_b, s=10, color="#333333", zorder=3)
            ax.scatter([i + w / 2] * len(pts_a), pts_a, s=10, color="#333333", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(CONDS)
        ax.set_title(title)
        ax.set_ylabel("AP50 (mean over training domains; dots = domains)")
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylim(0.1, 0.68)
    fig.suptitle("Input-side Lab alignment (no retraining): mean-domain effect", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_input_alignment.png"))
    plt.close(fig)


def fig7():
    d = json.load(open(os.path.join(OUT, "mask_audit.json")))
    v = np.array(d["values"]) * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.hist(v, bins=np.arange(0, 101, 5), color=C_MAIN, alpha=0.85)
    ax.set_xlabel("% of lesion box covered by specular / bile mask")
    ax.set_ylabel("lesion boxes", color=C_MAIN)
    ax2 = ax.twinx()
    xs = np.sort(v)
    ax2.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=C_VAR, lw=1.4)
    ax2.set_ylabel("cumulative fraction", color=C_VAR)
    ax2.set_ylim(0, 1.02)
    ax2.grid(False)
    ax.axvline(10, color=C_GRAY, ls="--", lw=1)
    ax.set_title(f"Mask contamination of lesion boxes (n={len(v)})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_mask_audit.png"))
    plt.close(fig)


def fig8():
    rows = list(csv.DictReader(open(os.path.join(OUT, "active_grid.csv"))))
    de = np.array([float(r["de_med"]) for r in rows])
    vd = np.array([float(r["v_detail"]) for r in rows])
    les = np.array([float(r["lesion_p95"]) for r in rows])
    feasible = (les <= 5) & (vd >= 1.25) & (de >= 1.5) & (de <= 2.4)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(de, vd, c=les, cmap="viridis_r", s=55, edgecolor="k", lw=0.3)
    ax.axvspan(1.5, 2.4, color=C_OK, alpha=0.07)
    ax.axhline(1.25, color=C_VAR, ls="--", lw=1)
    ax.set_xlabel("median ΔE00 (global)")
    ax.set_ylabel("V_detail ratio")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("lesion p95 ΔE00")
    ax.set_title(f"Parameter grid, n={len(rows)}: feasible region is empty ({feasible.sum()}/{len(rows)})")
    ax.text(0.02, 0.96, "feasible box:\n1.5 ≤ ΔE00 ≤ 2.4\nV ≥ 1.25, p95 ≤ 5",
            transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(fc="white", ec=C_GRAY, lw=0.6, alpha=0.9))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_feasible_region.png"))
    plt.close(fig)


def fig9():
    main = {r["cond"]: r["ap50"] for r in B["yolo"]}
    rows = [("S", "S (baseline)", "S"), ("H_v2", "H_v2", None),
            ("H_v2_active", "H_v2_active", None), ("HSV", "HSV_Aug", "S"),
            ("CalibManifold_Aug", "CalibManifold_Aug", "S")]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for m, lab, own in rows:
        diag = main.get(m)
        off = [B["yolo_cross"].get(f"{m}|{c}") for c in CONDS if c != own]
        off = [v for v in off if v is not None]
        if diag is None or not off:
            continue
        y = float(np.mean(off)) / diag
        color = C_VAR if m == "CalibManifold_Aug" else C_MAIN
        ax.scatter(diag, y, s=95, color=color, zorder=3, edgecolor="k", lw=0.4)
        ax.annotate(lab, (diag, y), textcoords="offset points", xytext=(7, -12), fontsize=8.5)
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=1)
    ax.set_xlim(0.425, 0.495)
    ax.set_ylim(0.6, 1.06)
    ax.set_xlabel("in-domain AP50 (own training domain)")
    ax.set_ylabel("retention (off-diagonal mean / in-domain)")
    ax.set_title("In-domain accuracy vs cross-rendering robustness")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig9_tradeoff.png"))
    plt.close(fig)


def fig10():
    d = json.load(open(os.path.join(OUT, "ibd_subgroup.json"), encoding="utf-8"))
    classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
    show = {"yolo": ["S", "H_v2_active", "HSV", "CalibManifold_Aug"],
            "rt": ["S", "O", "L", "X", "H", "E"]}
    colors = ["#3B6EA5", "#B8860B", C_VAR, "#6A4C93", "#2E7D5B", "#8C564B"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), sharey=True)
    for ax, fam in zip(axes, ("yolo", "rt")):
        conds = show[fam]
        x = np.arange(len(classes))
        w = 0.82 / len(conds)
        for i, m in enumerate(conds):
            if m not in d[fam].get(classes[0], {}):
                continue
            vals = [d[fam][c][m]["ap50"] for c in classes]
            ax.bar(x + i * w - 0.41 + w / 2, vals, w, label=m, color=colors[i % len(colors)])
        ax.set_xticks(x)
        ax.set_xticklabels(classes, fontsize=8.5)
        ax.set_ylim(0, 0.85)
        ax.set_title("YOLOv5s (in-domain + augmented)" if fam == "yolo"
                     else "RT-DETR-L (six renderings)")
        ax.set_ylabel("AP50")
        ax.legend(fontsize=7, frameon=False, ncol=2 if fam == "yolo" else 3)
    fig.suptitle("IBD-related lesion classes: per-class AP50", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_ibd_subgroups.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    print("fig1")
    fig2(); print("fig2")
    fig3(); print("fig3")
    fig4(); print("fig4")
    fig5(); print("fig5")
    fig6(); print("fig6")
    fig7(); print("fig7")
    fig8(); print("fig8")
    fig9(); print("fig9")
    fig10(); print("fig10")
