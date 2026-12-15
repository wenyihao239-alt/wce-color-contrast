"""Publication figures (SCIA 2027 revision) — six standalone vector figures."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle, Patch
from matplotlib.gridspec import GridSpec

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GREY = "#7F7F7F"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"

DISPLAY_NAME = {
    "H_v1": "H", "H": "H",
    "H_v2": "D-mild",
    "H_v2_active": "D-FLLF",
    "H_v2_active-nomask": "D-FLLF-nm",
    "HSV": "HSV-Aug", "HSV_Aug": "HSV-Aug",
    "CalibManifold_Aug": "Manifold-Aug",
}
CONDS = ["O", "S", "L", "X", "H", "E"]


def disp(x):
    return DISPLAY_NAME.get(x, x)


def setup():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    })


def save(fig, figdir, name):
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), dpi=600,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def fig1(d, out, figdir):
    import cv2
    from wce3.color import delta_e_2000, rgb_to_lab
    from wce3.ops import clean_weight
    src = os.path.join(out, "fig1_src")
    name = open(os.path.join(src, "name.txt")).read().strip()
    conds = ["O", "S", "L", "X", "H", "H_v2_active", "E"]
    labels = {"O": "O", "S": "S", "L": "L", "X": "X", "H": "H (blend)",
              "H_v2_active": disp("H_v2_active"), "E": "E"}
    ims = {}
    for c in conds:
        ims[c] = cv2.imread(os.path.join(src, c + ".png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    labS = rgb_to_lab(ims["S"])
    de = {c: float(np.median(delta_e_2000(rgb_to_lab(ims[c]), labS))) for c in conds}

    fig = plt.figure(figsize=(4.803, 1.97), constrained_layout=True)
    gs = GridSpec(2, 7, figure=fig, height_ratios=[1.12, 0.88], hspace=0.22, wspace=0.08)
    lab = os.path.join(d.ROOT_, "data", "labels", "O", "test", name + ".txt")
    rows = np.loadtxt(lab, ndmin=2)
    r = rows[np.argmax(rows[:, 3] * rows[:, 4])]
    x, y, w, h = r[1] * 576, r[2] * 576, r[3] * 576, r[4] * 576
    left, right, gap = 0.02, 0.98, 0.008
    wcol = (right - left - 6 * gap) / 7
    for j, c in enumerate(conds):
        ax = fig.add_axes([left + j * (wcol + gap), 0.56, wcol, 0.40])
        ax.imshow(ims[c].astype(np.uint8), aspect="auto")
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec="#F0E442", lw=0.9))
        ax.set_title(f"{labels[c]}\nΔE00={de[c]:.1f}", fontsize=9.0)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.4)
        pad = 0.55 * max(w, h)
        x0 = int(max(0, x - w / 2 - pad)); x1 = int(min(575, x + w / 2 + pad))
        y0 = int(max(0, y - h / 2 - pad)); y1 = int(min(575, y + h / 2 + pad))
        axi = ax.inset_axes([0.03, 0.04, 0.34, 0.34])
        axi.imshow(ims[c][y0:y1, x0:x1].astype(np.uint8), aspect="auto")
        axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
        for s in axi.spines.values():
            s.set_edgecolor("#F0E442"); s.set_linewidth(0.6)
    fig.text(0.012, 0.995, "(a)", ha="left", va="top", fontsize=9, fontweight="bold")

    base = fig.add_subplot(gs[1, 0:3])
    act = ims["H_v2_active"]
    nom = cv2.imread(os.path.join(src, "H_v2_active-nomask.png"), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    diff = np.abs(act - nom).mean(2)
    m = clean_weight(ims["O"])
    im = base.imshow(diff, cmap="magma", vmin=0, vmax=max(1.0, np.percentile(diff, 99)))
    base.contour(m, levels=[0.5], colors=[C_SKY], linewidths=0.6)
    base.set_xticks([]); base.set_yticks([]); base.grid(False)
    base.set_title("(b) " + disp("H_v2_active") + " - " + disp("H_v2_active-nomask"), fontsize=9)
    cb = fig.colorbar(im, ax=base, fraction=0.03, pad=0.01)
    cb.ax.tick_params(labelsize=9)
    base.text(0.985, 0.97, "boundary: with | without mask", transform=base.transAxes,
              ha="right", va="top", fontsize=9,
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

    axh = fig.add_subplot(gs[1, 3:7])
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
    axh.set_title("(c) Lesion mask-occlusion distribution", fontsize=9)
    save(fig, figdir, "fig1_renderings_mask")


def fig2(d, figdir):
    fig = plt.figure(figsize=(7.16, 2.5), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.35, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(CONDS))
    ax.errorbar(x, [d.yolo[c]["ap50"] for c in CONDS], yerr=[d.yolo[c]["sd"] for c in CONDS],
                marker="o", ms=3.2, lw=1.0, capsize=2, color=C_BLUE, label="YOLOv5s")
    ax.errorbar(x, [d.rt[c]["ap50"] for c in CONDS], yerr=[d.rt[c]["sd"] for c in CONDS],
                marker="s", ms=3.2, lw=1.0, capsize=2, color=C_ORANGE, label="RT-DETR-L")
    ax.set_xticks(x); ax.set_xticklabels(CONDS)
    ax.set_ylabel("Test AP50")
    ax.set_ylim(0.42, 0.67)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.545),
              bbox_transform=ax.transData)
    ax.set_title("(a) In-domain (mean ± sd)", fontsize=9)

    sub = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    for k, (rows, mat, title) in enumerate((
            (["O", "S", "H_v2"], np.array([[d.ycross.get(f"{m}|{c}", np.nan) for c in CONDS]
                                           for m in ["O", "S", "H_v2"]]), "YOLOv5s"),
            (["O", "S", "H"], np.array([[d.rcross.get(f"{m}|{c}", np.nan) for c in CONDS]
                                        for m in ["O", "S", "H"]]), "RT-DETR-L"))):
        axh = fig.add_subplot(sub[k])
        im = axh.imshow(mat, cmap="YlGnBu", vmin=0.15, vmax=0.65, aspect="auto")
        axh.set_xticks(range(6)); axh.set_xticklabels(CONDS, fontsize=9)
        axh.set_yticks(range(len(rows))); axh.set_yticklabels([disp(r) for r in rows], fontsize=9)
        axh.grid(False)
        for i in range(len(rows)):
            for j in range(6):
                v = mat[i, j]
                axh.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.0,
                         color="#111111" if v < 0.40 else "white")
            if rows[i] in CONDS:
                jj = CONDS.index(rows[i])
                axh.add_patch(Rectangle((jj - 0.5, i - 0.5), 1, 1, fill=False, ec=C_ORANGE, lw=1.2))
        axh.set_title(("(b) " if k == 0 else "") + title, fontsize=9)
    cb = fig.colorbar(im, ax=fig.axes[-2:], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=9)

    ax = fig.add_subplot(gs[0, 2])
    pr = d.probe
    ax.plot(range(6), [pr["dinov2"][c] for c in CONDS], marker="o", ms=3, color=C_GREEN, lw=1.0,
            label="DINOv2")
    ax.plot(range(6), [pr["endovit"][c] for c in CONDS], marker="^", ms=3, color=C_PURPLE, lw=1.0,
            label="EndoViT")
    ret_y = np.mean([d.ycross.get(f"S|{c}") for c in CONDS if c != "S"]) / d.ycross["S|S"]
    ret_r = np.mean([d.rcross.get(f"S|{c}") for c in CONDS if c != "S"]) / d.rcross["S|S"]
    ax.axhline(ret_y, color=C_BLUE, ls="--", lw=1.0)
    ax.axhline(ret_r, color=C_ORANGE, ls=":", lw=1.0)
    ax.set_xticks(range(6)); ax.set_xticklabels(CONDS)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("AUROC / retention")
    ax.text(0.98, ret_y + 0.012, f"YOLO ret. {ret_y:.2f}", color=C_BLUE, fontsize=9,
            ha="right", transform=ax.get_yaxis_transform())
    ax.text(0.98, ret_r + 0.012, f"RT ret. {ret_r:.2f}", color=C_ORANGE, fontsize=9,
            ha="right", transform=ax.get_yaxis_transform())
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.86))
    ax.set_title("(c) Frozen probes vs detectors", fontsize=9)
    save(fig, figdir, "fig2_decoupling")


def fig3(d, figdir):
    fig = plt.figure(figsize=(7.16, 2.8), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0])

    pairs = [("S", "O"), ("H", "O"), ("O", "S"), ("O", "H"), ("S", "X"), ("H", "X"), ("H", "E")]
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(pairs)); w = 0.36
    bm, bs, am, asd = [], [], [], []
    for m, c in pairs:
        cell = None
        for r in d.rtalign:
            if r["model"] == m:
                cell = r["cells"][c]
        bm.append(cell["b_mean"]); bs.append(cell["b_sd"])
        am.append(cell["a_mean"]); asd.append(cell["a_sd"])
    ax.bar(x - w / 2, bm, w, yerr=bs, capsize=2, color=C_GREY, label="Baseline")
    ax.bar(x + w / 2, am, w, yerr=asd, capsize=2, color=C_GREEN, label="Input Lab alignment")
    for i in range(len(pairs)):
        top = max(bm[i] + bs[i], am[i] + asd[i])
        ax.text(i, top + 0.025, f"{am[i]-bm[i]:+.2f}", ha="center", fontsize=9,
                color=C_ORANGE if am[i] < bm[i] else "#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}|{c}" for m, c in pairs], rotation=30, ha="right", fontsize=9.0)
    ax.set_ylabel("Test AP50")
    ax.set_ylim(0, 0.78)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) RT-DETR-L, four seeds", fontsize=9)
    ax.annotate("CLAHE boundary", xy=(6, 0.44), xytext=(4.2, 0.72),
                ha="center", va="center", fontsize=9, color=C_ORANGE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_ORANGE),
                bbox=dict(fc="white", ec=C_ORANGE, lw=0.6, pad=2))

    ax = fig.add_subplot(gs[0, 1])
    models = ["S", "H_v2", "H_v2_active", "HSV", "CalibManifold_Aug"]
    xs, ys, labs = [], [], []
    for m in models:
        vals, own, _ = d.cross_row(m)
        vals = [v for v in vals.values() if v is not None]
        xs.append(own); ys.append(float(np.mean(vals))); labs.append(disp(m))
    for r in (1.0, 0.8, 0.7):
        xx = np.linspace(0.43, 0.50, 50)
        ax.plot(xx, r * xx, ls="--", lw=0.8, color=C_GREY, alpha=0.7)
        ax.text(0.499, r * 0.499, f"Ret={r:.2f}", fontsize=9.0, color=C_GREY,
                ha="right", va="bottom")
    ax.scatter(xs, ys, s=40, color=C_BLUE, zorder=3)
    for x_, y_, l in zip(xs, ys, labs):
        ax.annotate(l, (x_, y_), textcoords="offset points", xytext=(4, -9), fontsize=9)
    i = labs.index("Manifold-Aug")
    ax.annotate("Manifold-Aug: O 0.225$\\to$0.433\nRet. = 1.00", (xs[i], ys[i]),
                xytext=(-6, -30), textcoords="offset points", fontsize=9.0,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
    ax.set_xlabel("Own in-domain AP50")
    ax.set_ylabel("Off-diagonal mean AP50")
    ax.set_xlim(0.425, 0.502); ax.set_ylim(0.28, 0.46)
    ax.set_title("(b) In-domain vs cross-rendering", fontsize=9)
    save(fig, figdir, "fig3_remedies")


def froc_curve(npz):
    from wce3 import data as D
    from wce3.eval import match
    z = np.load(npz, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    cond = str(np.asarray(z["cond"]).item()) if "cond" in z else "S"
    s, t, norm = [], [], []
    npos = 0
    for i, n in enumerate(names):
        g = D.labels_xyxy(cond, "test", n)
        npos += len(g)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        if len(d) == 0:
            continue
        tp, _ = match(d[:, 1:7], g, 0.5) if len(g) else (np.zeros(len(d), bool), None)
        s.append(d[:, 5]); t.append(tp); norm.append(np.full(len(d), len(g) == 0))
    s = np.concatenate(s); t = np.concatenate(t); norm = np.concatenate(norm)
    o = np.argsort(-s)
    s, t, norm = s[o], t[o], norm[o]
    rec = np.cumsum(t) / max(npos, 1)
    fp = np.cumsum(norm) / 723.0
    return s, rec, fp


def fig4(d, figdir):
    fig = plt.figure(figsize=(4.803, 1.87), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    styles = {"O": "-", "S": "--", "H": ":"}
    for cond in ("O", "S", "H"):
        for prefix, color, arch in (("wave1_", C_BLUE, "YOLO"), ("rt_", C_ORANGE, "RT")):
            p = os.path.join(d.DETS_, f"{prefix}{cond}_s42_test.npz")
            if not os.path.exists(p):
                continue
            s, rec, fp = froc_curve(p)
            ax.plot(np.maximum(fp, 5e-4), rec, styles[cond], color=color, lw=0.9,
                    label=f"{arch} {cond}")
            k = np.searchsorted(-s, -0.24)
            if 0 < k < len(s):
                ax.plot(max(fp[k], 5e-4), rec[k], "o", mfc="none", mec=color, ms=4)
    ax.axhline(0.781, color=C_GREY, ls="--", lw=0.8)
    ax.text(0.0012, 0.79, "recall = 0.781", fontsize=9, color=C_GREY)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xlabel("Mean FPs per normal frame (n = 723)")
    ax.set_ylabel("Lesion recall")
    ax.set_ylim(0.2, 0.9)
    ax.legend(frameon=False, fontsize=9.0, ncol=2, loc="lower right")
    ax.set_title("(a) FROC curves", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    conds = ["O", "S", "H"]; x = np.arange(3); w = 0.2
    ax.bar(x - 1.5 * w, [d.yolo[c]["fp"] for c in conds], w, color=C_BLUE, label="YOLO @0.24")
    ax.bar(x - 0.5 * w, [d.rt[c]["fp"] for c in conds], w, color=C_ORANGE, label="RT @0.24")
    ax.bar(x + 0.5 * w, [d.eq.get(c, np.nan) for c in conds], w, color=C_BLUE, alpha=0.45,
           label="YOLO @eq.")
    ax.bar(x + 1.5 * w, [d.eq.get("RT" + c, np.nan) for c in conds], w, color=C_ORANGE, alpha=0.45,
           label="RT @eq.")
    ax.set_yscale("log"); ax.set_ylim(40, 5000)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("Normal-frame FP")
    ax.legend(frameon=False, fontsize=9.0, ncol=2, loc="upper left")
    ax.set_title("(b) Working point reversal", fontsize=9)
    save(fig, figdir, "fig4_froc_reversal")


def fig5(d, figdir):
    de = np.array([float(r["de_med"]) for r in d.grid])
    vd = np.array([float(r["v_detail"]) for r in d.grid])
    les = np.array([float(r["lesion_p95"]) for r in d.grid])
    ok = (les <= 5.0) & (vd >= 1.25) & (de <= 2.5)
    fig, ax = plt.subplots(figsize=(3.15, 2.49), constrained_layout=True)
    ax.add_patch(Rectangle((0.6, 1.25), 1.9, 0.30, color=C_GREEN, alpha=0.10, lw=0))
    sc = ax.scatter(de[les <= 5], vd[les <= 5], c=les[les <= 5], cmap="viridis", vmin=2.5, vmax=9,
                    s=16, edgecolor="k", lw=0.4)
    ax.scatter(de[les > 5], vd[les > 5], c=les[les > 5], cmap="viridis", vmin=2.5, vmax=9,
               s=16, marker="x", lw=0.7)
    ax.axvline(2.5, color=C_GREY, ls="--", lw=0.7)
    ax.axhline(1.25, color=C_GREY, ls="--", lw=0.7)
    ax.scatter(de[ok], vd[ok], s=70, marker="*", color=C_ORANGE, edgecolor="k",
               lw=0.4, zorder=5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Lesion p95 ΔE00", fontsize=9.0)
    cb.ax.tick_params(labelsize=9)
    ax.set_xlabel("Global median ΔE00")
    ax.set_ylabel("Vdetail ratio")
    ax.text(0.97, 0.96, f"{int(ok.sum())} / {len(ok)} feasible\n"
                        f"max V = {vd[les <= 5].max():.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.0, color=C_ORANGE,
            bbox=dict(fc="white", ec=C_GREY, lw=0.5, alpha=0.95))
    ax.set_xlim(0.6, 2.7); ax.set_ylim(1.0, 1.5)
    save(fig, figdir, "fig5_fllf_frontier")


def fig6(d, figdir):
    classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
    show = ["S", "O", "H", "H_v2_active", "CalibManifold_Aug", "HSV"]
    colors = [C_GREY, C_BLUE, C_GREEN, C_YELLOW, C_PURPLE, C_ORANGE]
    fig, axes = plt.subplots(1, 4, figsize=(4.803, 1.45), constrained_layout=True, sharey=True)
    for k, cls in enumerate(classes):
        ax = axes[k]
        x = np.arange(len(show)); w = 0.38
        yv = [d.ibd["yolo"][cls][m]["ap50"] if m in d.ibd["yolo"][cls] else np.nan for m in show]
        rv = [d.ibd["rt"][cls][m]["ap50"] if m in d.ibd["rt"][cls] else np.nan for m in show]
        ax.bar(x - w / 2, yv, w, color=colors, alpha=0.95)
        ax.bar(x + w / 2, rv, w, color=colors, alpha=0.45)
        ax.set_xticks(x)
        ax.set_xticklabels([disp(m) for m in show], rotation=55, ha="right", fontsize=9.0)
        ax.set_ylim(0, 0.85)
        ax.set_title(f"({chr(97+k)}) {cls}", fontsize=9.0)
        if k == 0:
            ax.set_ylabel("Test AP50")
        if cls == "Bleeding":
            idx = show.index("HSV")
            ax.plot(idx - w / 2, 0.45, marker="*", ms=8, color=C_ORANGE)
            ax.annotate("p < 0.001", (idx - w / 2, 0.48), fontsize=9.0, ha="center",
                        color=C_ORANGE)
    handles = [Patch(facecolor=C_GREY, alpha=0.95, label="YOLOv5s"),
               Patch(facecolor=C_GREY, alpha=0.45, label="RT-DETR-L")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.12))
    save(fig, figdir, "fig6_ibd_subgroups")
