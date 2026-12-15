"""Build publication-ready figures (PDF/PNG 600 dpi) and LaTeX tables.

Reads only the cached results in v3_out (eval JSON, dets NPZ, active_grid.csv,
mask_audit.json, stats_*.json, ibd_subgroup.json, paper_tta.json) and writes
to v3_out/paper_assets/{figures,tables}.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

ROOT = r"E:\wce"
OUT = os.path.join(ROOT, "v3_out")
EVAL = os.path.join(OUT, "eval")
DETS = os.path.join(OUT, "dets")
ASSETS = os.path.join(OUT, "paper_assets")
FIG = os.path.join(ASSETS, "figures")
TAB = os.path.join(ASSETS, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# Okabe-Ito palette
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


def disp(x):
    return DISPLAY_NAME.get(x, x)

CONDS = ["O", "S", "L", "X", "H", "E"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.25,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "figure.dpi": 150,
})


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def pm(mean, sd, nd=3):
    return f"{mean:.{nd}f} $\\pm$ {sd:.{nd}f}"


def panel(ax, letter):
    ax.text(0.0, 1.03, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.ROOT_ = ROOT
        self.DETS_ = DETS
        self.assets = load(os.path.join(OUT, "report_assets.json"))
        self.yolo = {r["cond"]: r for r in self.assets["yolo"]}
        self.rt = {r["cond"]: r for r in self.assets["rt"]}
        self.ycross = self.assets["yolo_cross"]
        self.rcross = self.assets["rt_cross"]
        self.ibd = load(os.path.join(OUT, "ibd_subgroup.json"))
        self.stats = load(os.path.join(OUT, "eval", "stats_report.json")) \
            if os.path.exists(os.path.join(OUT, "eval", "stats_report.json")) \
            else load(os.path.join(OUT, "stats_report.json"))
        self.iut = load(os.path.join(OUT, "stats_iut.json"))
        self.probe = load(os.path.join(OUT, "probe_auroc.json"))
        self.mask = load(os.path.join(OUT, "mask_audit.json"))
        self.rtalign = load(os.path.join(OUT, "rt_align_4seed.json"))
        self.pta = load(os.path.join(OUT, "paper_tta.json")) \
            if os.path.exists(os.path.join(OUT, "paper_tta.json")) else {}
        self.grid = list(csv.DictReader(open(os.path.join(OUT, "active_grid.csv"))))
        self.ap95 = {}
        self.eq = {}
        self._collect_seeds()
        self._collect_eq()
        self.froc = {}

    def _collect_seeds(self):
        for p in os.listdir(EVAL):
            m = re.match(r"^wave1_(.+)_s(\d+)$", p[:-5]) if p.endswith(".json") else None
            if not m:
                continue
            d = load(os.path.join(EVAL, p))
            o = d.get("overall")
            if not o:
                continue
            self.ap95.setdefault(m.group(1), []).append((int(m.group(2)), o["map50_95"]))
        for p in os.listdir(EVAL):
            m = re.match(r"^rt_(.+)_s(\d+)_test$", p[:-5]) if p.endswith(".json") else None
            if not m:
                continue
            d = load(os.path.join(EVAL, p))
            o = d.get("overall")
            if o:
                self.ap95.setdefault("rt_" + m.group(1), []).append(
                    (int(m.group(2)), o["map50_95"]))

    def _collect_eq(self):
        from wce3 import data as D
        from wce3.eval import match
        # YOLOv5: threshold on val at recall 0.781, FP on test normal frames
        for p in os.listdir(DETS):
            if p.startswith("rt_"):
                continue
            m = re.match(r"^(?:wave1_)?(.+)_s42_test\.npz$", p)
            if not m:
                continue
            cond = m.group(1)
            vp = os.path.join(DETS, f"wave1_{cond}_s42_val_val.npz")
            if not os.path.exists(vp):
                vp = os.path.join(DETS, f"{cond}_s42_val_val.npz")
            tp_ = os.path.join(DETS, p)
            if not (os.path.exists(vp) and os.path.exists(tp_)):
                continue
            try:
                z = np.load(vp, allow_pickle=True)
                det, names = z["det"], [str(x) for x in z["names"]]
                s, t, npos = [], [], 0
                for i, n in enumerate(names):
                    g = D.labels_xyxy(cond, "val", n)
                    npos += len(g)
                    dd = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
                    if len(dd) == 0 or len(g) == 0:
                        continue
                    tp, _ = match(dd[:, 1:7], g, 0.5)
                    s.append(dd[:, 5]); t.append(tp)
                if not s:
                    continue
                s = np.concatenate(s); t = np.concatenate(t)
                order = np.argsort(-s)
                rec = np.cumsum(t[order]) / max(npos, 1)
                k = int(np.searchsorted(rec, 0.781))
                tau = float(s[order][min(k, len(s) - 1)])
                z2 = np.load(tp_, allow_pickle=True)
                det2, names2 = z2["det"], [str(x) for x in z2["names"]]
                fp = 0
                for i, n in enumerate(names2):
                    g = D.labels_xyxy(cond, "test", n)
                    if len(g):
                        continue
                    dd = det2[det2[:, 0] == i] if len(det2) else det2.reshape(0, 7)
                    fp += int((dd[:, 5] >= tau).sum()) if len(dd) else 0
                self.eq[cond] = fp
            except Exception as e:
                print("eq fail", cond, e)
        r = load(os.path.join(EVAL, "equal_sensitivity_fp_rt.json"))
        for row in r:
            cond = row["tag"].replace("rt_", "").rsplit("_s", 1)[0]
            self.eq.setdefault("RT" + cond, row["fp_equal_sens"])

    def ap95_pm(self, cond):
        v = [x[1] for x in self.ap95.get(cond, [])]
        if not v:
            return None, None
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    def cross_row(self, model):
        """Return (values dict, own in-domain, is_yolo)."""
        if model in ("O", "S", "H"):
            vals = {c: self.rcross.get(f"{model}|{c}") for c in CONDS}
            own = vals.get(model) or self.rt[model]["ap50"]
            return vals, own, False
        if model in ("HSV", "CalibManifold_Aug"):
            vals = {}
            for c in CONDS:
                p = os.path.join(EVAL, f"xaug_{model}_s42_{c}.json")
                vals[c] = load(p)["overall"]["map50"] if os.path.exists(p) else None
            p42 = os.path.join(EVAL, f"wave1_{model}_s42.json")
            own = load(p42)["overall"]["map50"]
            return vals, own, True
        vals = {c: self.ycross.get(f"{model}|{c}") for c in CONDS}
        own = self.ycross.get(f"{model}|{model}") or self.yolo[model]["ap50"]
        return vals, own, True


# ---------------------------------------------------------------- fig 1
def fig_conditions(d):
    src = os.path.join(OUT, "fig1_src")
    name = open(os.path.join(src, "name.txt")).read().strip()
    import cv2
    from wce3.color import delta_e_2000, rgb_to_lab
    from wce3.ops import clean_weight

    conds = ["O", "S", "L", "X", "H", "H_v2_active", "E"]
    labels = {"O": "O (raw)", "S": "S (calibrated)", "L": "L (tone)",
              "X": "X (chroma)", "H": "H (detail)",
              "H_v2_active": disp("H_v2_active"), "E": "E (CLAHE)"}
    ims = {}
    for c in conds:
        p = os.path.join(src, c + ".png")
        ims[c] = cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    labS = rgb_to_lab(ims["S"])
    de = {c: float(np.median(delta_e_2000(rgb_to_lab(ims[c]), labS))) for c in conds}

    fig = plt.figure(figsize=(7.16, 3.2), constrained_layout=True)
    gs = GridSpec(2, 7, figure=fig, height_ratios=[1.15, 0.85], hspace=0.28, wspace=0.06)
    # lesion box from the label file
    lab = os.path.join(ROOT, "data", "labels", "O", "test", name + ".txt")
    rows = np.loadtxt(lab, ndmin=2)
    r = rows[np.argmax(rows[:, 3] * rows[:, 4])]
    x, y, w, h = r[1] * 576, r[2] * 576, r[3] * 576, r[4] * 576
    for j, c in enumerate(conds):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(ims[c].astype(np.uint8), aspect="auto")
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False,
                               ec="#F0E442", lw=0.9))
        ax.set_title(f"{labels[c]}\n$\\Delta E_{{00}}$={de[c]:.1f}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
        # ROI inset (2.5x) bottom-left
        pad = 0.55 * max(w, h)
        x0 = int(max(0, x - w / 2 - pad)); x1 = int(min(575, x + w / 2 + pad))
        y0 = int(max(0, y - h / 2 - pad)); y1 = int(min(575, y + h / 2 + pad))
        axi = ax.inset_axes([0.03, 0.03, 0.36, 0.36])
        axi.imshow(ims[c][y0:y1, x0:x1].astype(np.uint8), aspect="auto")
        axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
        for s in axi.spines.values():
            s.set_edgecolor("#F0E442"); s.set_linewidth(0.6)

    fig.text(0.012, 0.995, "(a)", ha="left", va="top", fontsize=9, fontweight="bold")

    # bottom-left: mask difference + boundary zoom
    base = fig.add_subplot(gs[1, 0:3])
    act = ims["H_v2_active"]; nom = cv2.imread(os.path.join(src, "H_v2_active-nomask.png"),
                                               cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64)
    diff = np.abs(act - nom).mean(2)
    m = clean_weight(ims["O"])
    im = base.imshow(diff, cmap="magma", vmin=0, vmax=max(1.0, np.percentile(diff, 99)))
    base.contour(m, levels=[0.5], colors=[C_SKY], linewidths=0.6)
    base.set_xticks([]); base.set_yticks([]); base.grid(False)
    base.set_title("(b) " + disp("H_v2_active") + " $-$ " + disp("H_v2_active-nomask")
                   + " (mask release)", fontsize=7)
    cb = fig.colorbar(im, ax=base, fraction=0.03, pad=0.01)
    cb.ax.tick_params(labelsize=6)

    # boundary zoom as an inset of the mask panel
    yy, xx = np.where(m < 0.5)
    if len(xx):
        cx, cy = int(np.median(xx)), int(np.median(yy))
        hw = 40
        axi = base.inset_axes([0.64, 0.05, 0.34, 0.42])
        crop = np.concatenate([act[max(0, cy - hw):cy + hw, max(0, cx - hw):cx + hw],
                               nom[max(0, cy - hw):cy + hw, max(0, cx - hw):cx + hw]], axis=1)
        axi.imshow(crop.astype(np.uint8))
        axi.set_xticks([]); axi.set_yticks([]); axi.grid(False)
        axi.set_title("boundary: with | without mask", fontsize=6, pad=1)

    # bottom-right: mask audit histogram + CDF
    axh = fig.add_subplot(gs[1, 3:7])
    v = np.array(d.mask["values"]) * 100
    axh.hist(v, bins=np.arange(0, 101, 5), color=C_BLUE, alpha=0.85, density=False)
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
    axh.text(0.98, 0.72,
             f"Mean = {s['mean']*100:.1f}%\nMedian = {s['median']*100:.1f}%\n"
             f"p90 = {s['p90']*100:.1f}%",
             transform=axh.transAxes, ha="right", va="top", fontsize=6.5,
             bbox=dict(fc="white", ec="none", alpha=0.8))
    save(fig, "fig1_conditions_mask_audit")


# ---------------------------------------------------------------- fig 2
def fig_overview(d):
    fig = plt.figure(figsize=(7.16, 2.5), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.35, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    yv = [d.yolo[c]["ap50"] for c in CONDS]
    ye = [d.yolo[c]["sd"] for c in CONDS]
    rv = [d.rt[c]["ap50"] for c in CONDS]
    re_ = [d.rt[c]["sd"] for c in CONDS]
    x = np.arange(len(CONDS))
    ax.errorbar(x, yv, yerr=ye, marker="o", ms=3.2, lw=1.0, capsize=2,
                color=C_BLUE, label="YOLOv5s")
    ax.errorbar(x, rv, yerr=re_, marker="s", ms=3.2, lw=1.0, capsize=2,
                color=C_ORANGE, label="RT-DETR-L")
    ax.set_xticks(x); ax.set_xticklabels(CONDS)
    ax.set_ylabel("Test AP$_{50}$")
    ax.set_ylim(0.44, 0.66)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(a) In-domain (mean $\\pm$ sd)", fontsize=8)

    sub = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    yrows = ["O", "S", "H_v2"]
    rrows = ["O", "S", "H"]
    ym = np.array([[d.ycross.get(f"{m}|{c}", np.nan) for c in CONDS] for m in yrows])
    rm = np.array([[d.rcross.get(f"{m}|{c}", np.nan) for c in CONDS] for m in rrows])
    vmin, vmax = 0.15, 0.65
    for k, (mat, rows, title) in enumerate(((ym, yrows, "YOLOv5s"),
                                            (rm, rrows, "RT-DETR-L"))):
        axh = fig.add_subplot(sub[k])
        im = axh.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        axh.set_xticks(range(len(CONDS)))
        axh.set_xticklabels(CONDS, fontsize=6.5)
        axh.set_yticks(range(len(rows)))
        axh.set_yticklabels([disp(r) for r in rows], fontsize=6.5)
        axh.grid(False)
        for i in range(len(rows)):
            for j in range(6):
                axh.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                         color="white" if mat[i, j] < 0.33 else "#222222")
            if rows[i] in CONDS:
                jj = CONDS.index(rows[i])
                axh.add_patch(Rectangle((jj - 0.5, i - 0.5), 1, 1, fill=False,
                                        ec=C_ORANGE, lw=1.2))
        axh.set_title((f"({chr(98+k)}) " if k == 0 else "") + title + " (train $\\times$ test)", fontsize=7)
    cb = fig.colorbar(im, ax=fig.axes[-2:], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)

    ax = fig.add_subplot(gs[0, 2])
    pr = d.probe
    ax.plot(range(6), [pr["dinov2"][c] for c in CONDS], marker="o", ms=3,
            color=C_GREEN, lw=1.0, label="DINOv2 probe")
    ax.plot(range(6), [pr["endovit"][c] for c in CONDS], marker="^", ms=3,
            color=C_PURPLE, lw=1.0, label="EndoViT probe")
    ret_y = np.mean([d.ycross.get(f"S|{c}") for c in CONDS if c != "S"]) / d.ycross["S|S"]
    ret_r = np.mean([d.rcross.get(f"S|{c}") for c in CONDS if c != "S"]) / d.rcross["S|S"]
    ax.axhline(ret_y, color=C_BLUE, ls="--", lw=1.0)
    ax.axhline(ret_r, color=C_ORANGE, ls=":", lw=1.0)
    ax.set_xticks(range(6)); ax.set_xticklabels(CONDS)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("AUROC / retention")
    ax.text(0.5, ret_y - 0.02, f"YOLO ret. {ret_y:.2f}", color=C_BLUE, fontsize=6.5)
    ax.text(0.5, ret_r - 0.02, f"RT ret. {ret_r:.2f}", color=C_ORANGE, fontsize=6.5)
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax.set_title("(c) Frozen probes vs detectors", fontsize=8)
    save(fig, "fig2_decoupling_overview")


# ---------------------------------------------------------------- fig 3
def fig_remedies(d):
    fig = plt.figure(figsize=(7.16, 2.8), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0])

    pairs = [("S", "O"), ("H", "O"), ("O", "S"), ("O", "H"),
             ("S", "X"), ("H", "X"), ("H", "E")]
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(pairs))
    w = 0.36
    bm, bs, am, asd = [], [], [], []
    for m, c in pairs:
        cell = None
        for r in d.rtalign:
            if r["model"] == m:
                cell = r["cells"][c]
        bm.append(cell["b_mean"]); bs.append(cell["b_sd"])
        am.append(cell["a_mean"]); asd.append(cell["a_sd"])
    ax.bar(x - w / 2, bm, w, yerr=bs, capsize=2, color=C_GREY, label="Baseline")
    ax.bar(x + w / 2, am, w, yerr=asd, capsize=2, color=C_GREEN,
           label="Input Lab alignment")
    for i, (m, c) in enumerate(pairs):
        ax.text(i, max(bm[i], am[i]) + 0.03, f"{am[i]-bm[i]:+.2f}",
                ha="center", fontsize=6.2,
                color=C_ORANGE if am[i] < bm[i] else "#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}|{c}" for m, c in pairs], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Test AP$_{50}$")
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) RT-DETR-L, 4 seeds", fontsize=8)
    ax.add_patch(Rectangle((5.6, 0), 0.8, 0.75, color=C_ORANGE, alpha=0.08, lw=0))
    ax.text(6, 0.05, "fails", fontsize=6.2, color=C_ORANGE, ha="center")

    ax = fig.add_subplot(gs[0, 1])
    models = ["S", "H_v2", "H_v2_active", "HSV", "CalibManifold_Aug"]
    xs, ys, labs = [], [], []
    for m in models:
        vals, own, _ = d.cross_row(m)
        vals = [v for v in vals.values() if v is not None]
        off = float(np.mean(vals))
        xs.append(own); ys.append(off)
        labs.append(disp(m))
    for r in (1.0, 0.8, 0.7):
        xx = np.linspace(0.42, 0.50, 50)
        ax.plot(xx, r * xx, ls="--", lw=0.8, color=C_GREY, alpha=0.7)
        ax.text(0.495, r * 0.495, f"Ret={r:.2f}", fontsize=6, color=C_GREY,
                ha="right", va="bottom")
    ax.scatter(xs, ys, s=36, color=C_BLUE, zorder=3)
    for x_, y_, l in zip(xs, ys, labs):
        ax.annotate(l, (x_, y_), textcoords="offset points", xytext=(4, -8), fontsize=6.8)
    ax.annotate("Manifold-Aug: O 0.225$\\to$0.433\nRet. = 1.00",
                (xs[labs.index("Manifold-Aug")], ys[labs.index("Manifold-Aug")]),
                xytext=(-4, -26), textcoords="offset points", fontsize=6.2,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))
    ax.set_xlabel("Own in-domain AP$_{50}$")
    ax.set_ylabel("Off-diagonal mean AP$_{50}$")
    ax.set_xlim(0.42, 0.50); ax.set_ylim(0.28, 0.50)
    ax.set_title("(b) In-domain vs cross-rendering", fontsize=8)
    save(fig, "fig3_remedies_tradeoff")


# ---------------------------------------------------------------- fig 4
def froc_curve(npz):
    from wce3 import data as D
    from wce3.eval import match
    z = np.load(npz, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    cond = str(np.asarray(z["cond"]).item()) if "cond" in z else "S"
    scores, tps, isnorm = [], [], []
    npos = 0
    for i, n in enumerate(names):
        g = D.labels_xyxy(cond, "test", n)
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        npos += len(g)
        if len(d) == 0:
            continue
        tp, _ = match(d[:, 1:7], g, 0.5) if len(g) else (np.zeros(len(d), bool), None)
        scores.append(d[:, 5]); tps.append(tp)
        isnorm.append(np.full(len(d), len(g) == 0))
    s = np.concatenate(scores) if scores else np.zeros(0)
    t = np.concatenate(tps) if tps else np.zeros(0, bool)
    nm = np.concatenate(isnorm) if isnorm else np.zeros(0, bool)
    o = np.argsort(-s)
    s, t, nm = s[o], t[o], nm[o]
    ctp = np.cumsum(t)
    cfp = np.cumsum(nm)
    rec = ctp / max(npos, 1)
    fp = cfp / 723.0
    return s, rec, fp


def fig_froc(d):
    fig = plt.figure(figsize=(7.16, 2.6), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    styles = {"O": "-", "S": "--", "H": ":"}
    for cond in ("O", "S", "H"):
        for arch, prefix, color in (("YOLO", "wave1_", C_BLUE), ("RT", "rt_", C_ORANGE)):
            p = os.path.join(DETS, f"{prefix}{cond}_s42_test.npz")
            if not os.path.exists(p):
                continue
            s, rec, fp = froc_curve(p)
            ax.plot(np.maximum(fp, 1e-3), rec, styles[cond], color=color, lw=0.9,
                    label=f"{arch} {cond}")
            # conf=0.24 working point
            k = np.searchsorted(-s, -0.24)
            if 0 < k < len(s):
                ax.plot(max(fp[k], 1e-3), rec[k], "o", mfc="none", mec=color, ms=4)
    ax.axhline(0.781, color=C_GREY, ls="--", lw=0.8)
    ax.text(1.2e3, 0.79, "recall = 0.781", fontsize=6.5, color=C_GREY)
    ax.set_xscale("log")
    ax.set_xlabel("Normal-frame FPs per 723 frames")
    ax.set_ylabel("Lesion recall")
    ax.set_ylim(0.2, 0.9)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
    ax.set_title("(a) FROC curves", fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    conds = ["O", "S", "H"]
    x = np.arange(len(conds))
    w = 0.2
    yv_fp = [d.yolo[c]["fp"] for c in conds]
    rv_fp = [d.rt[c]["fp"] for c in conds]
    y_eq = [d.eq.get(c, np.nan) for c in conds]
    r_eq = [d.eq.get("RT" + c, np.nan) for c in conds]
    ax.bar(x - 1.5 * w, yv_fp, w, color=C_BLUE, label="YOLO @0.24")
    ax.bar(x - 0.5 * w, rv_fp, w, color=C_ORANGE, label="RT @0.24")
    ax.bar(x + 0.5 * w, y_eq, w, color=C_BLUE, alpha=0.45, label="YOLO @eq.")
    ax.bar(x + 1.5 * w, r_eq, w, color=C_ORANGE, alpha=0.45, label="RT @eq.")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("Normal-frame FP")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    ax.set_title("(b) Working point reversal", fontsize=8)
    save(fig, "fig4_equal_sensitivity_froc")


# ---------------------------------------------------------------- fig 5
def fig_feasible(d):
    de = np.array([float(r["de_med"]) for r in d.grid])
    vd = np.array([float(r["v_detail"]) for r in d.grid])
    les = np.array([float(r["lesion_p95"]) for r in d.grid])
    ok = (les <= 5.0) & (vd >= 1.25) & (de <= 2.5)
    fig, ax = plt.subplots(figsize=(3.5, 2.8), constrained_layout=True)
    ax.add_patch(Rectangle((0.6, 1.25), 1.9, 0.30, color=C_GREEN, alpha=0.10, lw=0))
    sc = ax.scatter(de[les <= 5], vd[les <= 5], c=les[les <= 5], cmap="viridis",
                    vmin=2.5, vmax=9, s=16, edgecolor="k", lw=0.4)
    ax.scatter(de[les > 5], vd[les > 5], c=les[les > 5], cmap="viridis",
               vmin=2.5, vmax=9, s=16, marker="x", lw=0.7)
    ax.axvline(2.5, color=C_GREY, ls="--", lw=0.7)
    ax.axhline(1.25, color=C_GREY, ls="--", lw=0.7)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Lesion p95 $\\Delta E_{00}$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Global median $\\Delta E_{00}$")
    ax.set_ylabel("$V_{\\mathrm{detail}}$ ratio")
    ax.text(0.97, 0.96, f"{int(ok.sum())} / {len(ok)} feasible\nmax V = {vd[les <= 5].max():.3f}",
            transform=ax.transAxes, fontsize=7, color=C_ORANGE, ha="right", va="top",
            bbox=dict(fc="white", ec=C_GREY, lw=0.5, alpha=0.95))
    ax.set_xlim(0.6, 2.7); ax.set_ylim(1.0, 1.5)
    save(fig, "fig5_feasible_frontier")


# ---------------------------------------------------------------- fig 6
def fig_ibd(d):
    classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
    show = ["S", "O", "H", "H_v2_active", "CalibManifold_Aug", "HSV"]
    labels = {m: disp(m) for m in show}
    colors = [C_GREY, C_BLUE, C_GREEN, C_YELLOW, C_PURPLE, C_ORANGE]
    fig = plt.figure(figsize=(7.16, 2.4), constrained_layout=True)
    gs = GridSpec(1, 4, figure=fig)
    for k, cls in enumerate(classes):
        ax = fig.add_subplot(gs[0, k])
        yv = [d.ibd["yolo"][cls][m]["ap50"] if m in d.ibd["yolo"][cls] else np.nan
              for m in show]
        rv = [d.ibd["rt"][cls][m]["ap50"] if m in d.ibd["rt"][cls] else np.nan
              for m in show]
        x = np.arange(len(show))
        w = 0.38
        ax.bar(x - w / 2, yv, w, color=[colors[i] for i in range(len(show))],
               alpha=0.9, label="YOLOv5s")
        ax.bar(x + w / 2, rv, w, color=[colors[i] for i in range(len(show))],
               alpha=0.45, label="RT-DETR")
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(m, m) for m in show], rotation=55, ha="right",
                           fontsize=5.8)
        ax.set_ylim(0, 0.85)
        ax.set_title(f"({chr(97+k)}) {cls}", fontsize=8)
        if k == 0:
            ax.set_ylabel("Test AP$_{50}$")
        if cls == "Bleeding":
            idx = show.index("HSV")
            ax.plot(idx - w / 2, 0.46, marker="*", ms=7, color=C_ORANGE)
            ax.annotate("p<0.001", (idx - w / 2, 0.48), fontsize=6,
                        ha="center", color=C_ORANGE)
    save(fig, "fig6_ibd_subgroups")


# ---------------------------------------------------------------- tables
def tex_escape(s):
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_table(name, caption, header, rows, note=None, star=True, align=None,
                size=r"\small"):
    ncol = len(header)
    align = align or ("l" + "c" * (ncol - 1))
    body = []
    body.append(f"% {caption}")
    body.append(r"\begin{table*}[t]" if star else r"\begin{table}[t]")
    body.append(r"\centering")
    body.append(size)
    body.append(r"\caption{" + caption + "}")
    body.append(r"\label{tab:" + name + "}")
    body.append(r"\begin{adjustbox}{max width=\textwidth}")
    body.append(r"\begin{tabular}{" + align + "}")
    body.append(r"\toprule")
    body.append(" & ".join(r"\textbf{" + h + "}" for h in header) + r" \\")
    body.append(r"\midrule")
    for r in rows:
        if isinstance(r, str):
            body.append(r)
        else:
            body.append(" & ".join(str(c) for c in r) + r" \\")
    body.append(r"\bottomrule")
    body.append(r"\end{tabular}")
    body.append(r"\end{adjustbox}")
    if note:
        body.append(r"\par\smallskip\footnotesize " + note)
    body.append(r"\end{table*}" if star else r"\end{table}")
    open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8").write("\n".join(body) + "\n")

    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * ncol) + "|"]
    for r in rows:
        if isinstance(r, str):
            md.append("| " + r + " |")
        else:
            md.append("| " + " | ".join(str(c) for c in r) + " |")
    if note:
        md.append("")
        md.append(note)
    open(os.path.join(TAB, name + ".md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    with open(os.path.join(TAB, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            if not isinstance(r, str):
                w.writerow([str(c).replace("$", "").replace("\\pm", "+-")
                            .replace("\\textbf{", "").replace("}", "") for c in r])


def tab_main(d):
    rows = []
    order = [("YOLOv5s", "O"), ("YOLOv5s", "S"), ("YOLOv5s", "L"), ("YOLOv5s", "X"),
             ("YOLOv5s", "H"), ("YOLOv5s", "E"), ("YOLOv5s", "HSV"),
             ("YOLOv5s", "H_v2"), ("YOLOv5s", "H_v2_active"),
             ("YOLOv5s", "H_v2_active-nomask"), ("YOLOv5s", "CalibManifold_Aug"),
             ("RT-DETR-L", "O"), ("RT-DETR-L", "S"), ("RT-DETR-L", "L"),
             ("RT-DETR-L", "X"), ("RT-DETR-L", "H"), ("RT-DETR-L", "E")]
    for arch, c in order:
        src = d.rt if arch == "RT-DETR-L" else d.yolo
        if c not in src:
            continue
        r = src[c]
        key = ("rt_" + c) if arch == "RT-DETR-L" else c
        m95, s95 = d.ap95_pm(key)
        eq = d.eq.get(("RT" + c) if arch == "RT-DETR-L" else c)
        rows.append([arch, tex_escape(disp(c)), r["n"], pm(r["ap50"], r["sd"]),
                     pm(m95, s95) if m95 else "--",
                     f"{r['fp']:.0f}", f"{eq:.0f}" if eq is not None else "--"])
    write_table("tab1_main_indomain",
                "In-domain detection results on the held-out test split. "
                "Normal-frame FP are counted on 723 lesion-free frames; the last column "
                "is measured at equal sensitivity (recall = 0.781). "
                "Seeds: 4 (42/1024/2025/3407); HSV-Aug and D-mild have 3.",
                ["Model", "Cond.", "Seeds", "AP$_{50}$", "AP$_{50-95}$",
                 "FP@0.24", "FP@eq."], rows,
                note="Mean $\\pm$ sd over seeds; $\\tau$ locked on val at recall 0.781 for the last column.")


def tab_cross(d):
    rows = []
    specs = [("YOLOv5s", m, True) for m in
             ("S", "H_v2", "H_v2_active", "HSV", "CalibManifold_Aug")]
    specs += [("RT-DETR-L", m, False) for m in ("O", "S", "H")]
    cache = {}
    for arch, m, is_y in specs:
        if is_y:
            vals = {}
            for c in CONDS:
                if m in ("HSV", "CalibManifold_Aug"):
                    p = os.path.join(EVAL, f"xaug_{m}_s42_{c}.json")
                    vals[c] = load(p)["overall"]["map50"] if os.path.exists(p) else None
                else:
                    vals[c] = d.ycross.get(f"{m}|{c}")
            # own in-domain from the same evaluation family as the cross cells
            if m in ("S", "H_v2", "H_v2_active"):
                own = d.ycross.get(f"{m}|{m}")
            elif m == "HSV":
                own = d.ycross.get("HSV|S")
            else:
                p42 = os.path.join(EVAL, f"wave1_{m}_s42.json")
                own = load(p42)["overall"]["map50"] if os.path.exists(p42) else None
            offvals = [vals[c] for c in CONDS if c != "S"] if m in ("S", "HSV", "CalibManifold_Aug") \
                else [vals[c] for c in CONDS]
        else:
            vals = {c: d.rcross.get(f"{m}|{c}") for c in CONDS}
            own = vals.get(m) or d.rt[m]["ap50"]
            offvals = [vals[c] for c in CONDS]
        off = float(np.mean(offvals))
        ret = off / own
        cache[m] = (off, ret)
        rows.append([arch, tex_escape(disp(m))] +
                    [f"{vals[c]:.3f}" if vals[c] is not None else "--" for c in CONDS] +
                    [f"{own:.3f}", f"{off:.3f}", f"{ret:.2f}"])
    write_table("tab2_cross_rendering_fixed",
                "Cross-rendering test AP$_{50}$ and retention. Own in-domain is the model's "
                "AP$_{50}$ on its training rendering; off-diagonal mean excludes that rendering. "
                "For D-mild and D-FLLF models the training rendering is not among the six columns, so all six "
                "cells (including S) are off-diagonal. YOLOv5s rows: seed 42; RT-DETR-L: 4-seed mean.",
                ["Model", "Train", "O", "S", "L", "X", "H", "E",
                 "Own", "Off-diag", "Retention"],
                rows,
                note="Retention = off-diagonal mean / own in-domain AP$_{50}$. "
                     "S column for D-mild and D-FLLF is the true cross-domain value "
                     "(0.452 / 0.393).", star=True,
                align="ll" + "c" * 9)
    return cache


def tab_tta(d):
    pairs = [("O", "O"), ("S", "S"), ("H", "H"), ("O", "S"), ("S", "O"),
             ("S", "X"), ("H", "O"), ("H", "E")]
    methods = [("zero", "Zero-Adapt"), ("ttn", "TTN"), ("adabn_shallow", "Shallow AdaBN"),
               ("aqr", "Global AQR"), ("input", "Input 1D Lab")]
    rows = []
    for m, c in pairs:
        key = f"{m}|{c}"
        r = d.pta.get(key, {})
        own = d.pta.get(f"{m}|{m}", {}).get("zero", {}).get("map50")
        vals = []
        for mk, _ in methods:
            v = r.get(mk, {}).get("map50") if r else None
            vals.append(v)
        z = vals[0]
        cells = []
        for mk, _ in methods:
            v = r.get(mk, {}).get("map50") if r else None
            if v is None:
                cells.append("--")
            elif mk == "zero" or own in (None, 0) or z is None or own == z:
                cells.append(f"{v:.3f}")
            else:
                rec = (v - z) / (own - z)
                cells.append(f"{v:.3f} ({100*rec:+.0f}\\%)")
        rows.append([f"{m}$\\to${c}"] + cells)
    write_table("tab3_tta_comparison",
                "Retraining-free test-time adaptation under one protocol (test split). "
                "Same-domain pairs act as gates; recovery is relative to the unadapted model "
                "and its own-domain AP$_{50}$.",
                ["Pair", "Zero-Adapt", "TTN", "Shallow AdaBN", "Global AQR",
                 "Input 1D Lab"], rows,
                note="TTN uses batch BN statistics on a deterministically shuffled stream "
                     "(gamma 0.2); Shallow AdaBN blends global target statistics (gamma 0.2); "
                     "AQR uses beta 1.0; input alignment maps Lab quantiles.",
                star=True, align="l" + "c" * 5)


def tab_stats(d):
    rows = []
    rows.append(r"\multicolumn{6}{l}{\emph{Panel A: RP \S4 two-endpoint IUT (equal sensitivity)}} \\")
    for k in ("H_v2_active", "H_v2_active-nomask", "H_v2", "HSV",
              "CalibManifold_Aug", "H", "L", "X", "E", "O"):
        r = d.iut.get(k)
        if not r:
            continue
        rows.append([tex_escape(disp(k)), f"{r['tau']:.3f}",
                     f"{r['sens_diff']:+.3f} [{r['sens_diff_ci'][0]:+.3f}, {r['sens_diff_ci'][1]:+.3f}]",
                     f"{r['fp_ratio']:.3f} [{r['fp_ratio_ci'][0]:.3f}, {r['fp_ratio_ci'][1]:.3f}]",
                     f"{r['iut_p']:.3f}", f"{r['iut_holm']:.3f}"])
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{6}{l}{\emph{Panel B: $\Delta$AP$_{50}$ versus S (cluster bootstrap)}} \\")
    for k in ("H_v2_active_vs_S", "H_v2_active-nomask_vs_S", "H_v2_vs_S", "HSV_vs_S",
              "CalibManifold_Aug_vs_S", "H_vs_S", "L_vs_S", "X_vs_S", "E_vs_S", "O_vs_S"):
        r = d.stats.get(k, {})
        t = r.get("test")
        if not t:
            continue
        _a, _b = k.split("_vs_")
        name = disp(_a) + "$-$" + disp(_b)
        rows.append([tex_escape(name), "", "",
                     f"{t['delta_mean']:+.4f} [{t['ci_lo']:+.4f}, {t['ci_hi']:+.4f}]",
                     f"{t['p_two_sided']:.3f}",
                     f"{r.get('holm_test', float('nan')):.3f}"])
    write_table("tab4_stats_iut",
                "Cluster-bootstrap statistics (1,000 resamples, seed-42 checkpoints). "
                "Upper block: RP \\S4 two-endpoint IUT at equal sensitivity (threshold $\\tau$ "
                "locked on val). Lower block: $\\Delta$AP$_{50}$ versus S with Holm correction.",
                ["Condition", "$\\tau$", "$\\Delta$Sens [95\\% CI]",
                 "FP ratio [95\\% CI] / $\\Delta$AP$_{50}$ [95\\% CI]", "$p$", "Holm"],
                rows,
                note="IUT: FP-ratio upper CI $<$ 1.0 and sensitivity lower CI $>$ $-$0.02; "
                     "$p_{IUT}=\\max(p_{FP}, p_{sens})$, then Holm.",
                star=True, align="lcccccc")


def tab_ibd(d):
    classes = ["Angiodysplasia", "Erosion", "Bleeding", "Redness"]
    rows = []
    for arch, fam in (("YOLOv5s", "yolo"), ("RT-DETR-L", "rt")):
        for m in d.ibd[fam][classes[0]]:
            vals = []
            for c in classes:
                r = d.ibd[fam][c].get(m)
                if not r:
                    vals.append("--")
                    continue
                holm = r.get("holm")
                mark = "$^{*}$" if holm is not None and holm < 0.05 else ""
                vals.append(f"{r['ap50']:.3f}{mark}")
            rows.append([arch, tex_escape(disp(m))] + vals)
        rows.append(r"\midrule")
    write_table("tab5_ibd_subgroups",
                "IBD-related lesion classes: per-class test AP$_{50}$. "
                "$^{*}$ marks Holm-corrected significance versus S within the class family.",
                ["Model", "Condition"] + classes, rows,
                note="Class-level subgroups; patient-level IBD stratification is not available "
                     "in the dataset metadata.", star=True, align="llcccc")


# ---------------------------------------------------------------- io
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=600,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def manifest(d, cross_cache):
    lines = ["# Paper assets manifest", ""]
    figs = ["fig1_renderings_mask", "fig2_decoupling", "fig3_remedies",
            "fig4_froc_reversal", "fig5_fllf_frontier", "fig6_ibd_subgroups"]
    tabs = ["tab1_main_indomain", "tab2_cross_rendering_fixed", "tab3_tta_comparison",
            "tab4_stats_iut", "tab5_ibd_subgroups"]
    lines.append("## Files")
    lines.append("")
    lines.append("| File | Size (bytes) |")
    lines.append("|---|---:|")
    ok = True
    for f in figs:
        for ext in ("pdf", "png"):
            p = os.path.join(FIG, f"{f}.{ext}")
            s = os.path.getsize(p) if os.path.exists(p) else 0
            ok &= s > 1000
            lines.append(f"| figures/{f}.{ext} | {s} |")
    for t in tabs:
        for ext in ("tex", "md", "csv"):
            p = os.path.join(TAB, f"{t}.{ext}")
            s = os.path.getsize(p) if os.path.exists(p) else 0
            ok &= s > 50
            lines.append(f"| tables/{t}.{ext} | {s} |")
    lines.append("")
    lines.append(f"All assets present and non-empty: **{ok}**")
    lines.append("")
    lines.append("## Table 2 fix (D-mild / D-FLLF)")
    lines.append("")
    for m, sc in (("H_v2", "0.452"), ("H_v2_active", "0.393")):
        off, ret = cross_cache[m]
        lines.append(f"- `{disp(m)}`: S column = **{sc}** (true cross-domain), "
                     f"off-diagonal mean = **{off:.4f}**, retention = **{ret:.4f}**")
    lines.append("")
    lines.append("## Table 3 sources")
    lines.append("")
    lines.append("- Zero-Adapt / Shallow AdaBN / AQR / Input: cached Exp2B results "
                 "(corrected two-pass protocol) where available.")
    lines.append("- TTN: recomputed locally with batch BN statistics on a shuffled stream.")
    lines.append("- H$_{v1}$ pairs (H|H, H|O, H|E): computed locally with the same pipeline.")
    if d.pta:
        lines.append("")
        lines.append("| Pair | Zero-Adapt | TTN | Shallow AdaBN | Global AQR | Input Lab |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for k, row in d.pta.items():
            vals = [row.get(m, {}).get("map50") for m in
                    ("zero", "ttn", "adabn_shallow", "aqr", "input")]
            lines.append("| " + k.replace("|", "$\\to$") + " | " +
                         " | ".join(f"{v:.3f}" if v is not None else "--" for v in vals) + " |")
    lines.append("")
    lines.append("## Consistency checks")
    lines.append("")
    worst = 0.0
    for c in CONDS:
        vals = [load(os.path.join(EVAL, f"wave1_{c}_s{s}.json"))["overall"]["map50"]
                for s in (42, 1024, 2025, 3407)
                if os.path.exists(os.path.join(EVAL, f"wave1_{c}_s{s}.json"))]
        if vals:
            worst = max(worst, abs(float(np.mean(vals)) - d.yolo[c]["ap50"]))
    for c in CONDS:
        vals = [load(os.path.join(EVAL, f"rt_{c}_s{s}_test.json"))["overall"]["map50"]
                for s in (42, 1024, 2025, 3407)
                if os.path.exists(os.path.join(EVAL, f"rt_{c}_s{s}_test.json"))]
        if vals:
            worst = max(worst, abs(float(np.mean(vals)) - d.rt[c]["ap50"]))
    lines.append(f"- Maximum absolute difference between table means and values recomputed "
                 f"from `eval/*.json`: **{worst:.2e}** (0 when identical).")
    lines.append("- Cross-rendering cells are read from cached JSON without transformation; "
                 "retention is recomputed from those cells.")
    lines.append("- Equal-sensitivity FP are recomputed from `dets/*.npz` at recall 0.781.")
    open(os.path.join(ASSETS, "MANIFEST.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figs", action="store_true")
    ap.add_argument("--skip-tables", action="store_true")
    ap.add_argument("--neurocomputing-export", action="store_true")
    args = ap.parse_args()

    if args.neurocomputing_export:
        import shutil
        import neuro_figs
        neuro_figs.main()
        src_dir = os.path.join(OUT, "neurocomputing_submission", "latex_source")
        dst_dir = os.path.join(OUT, "neurocomputing_submission", "upload_bundle")
        os.makedirs(dst_dir, exist_ok=True)
        for i in range(1, 7):
            for ext in ("pdf", "png"):
                src = os.path.join(src_dir, f"Figure_{i}.{ext}")
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(dst_dir, f"Figure_{i}.{ext}"))
        print("neurocomputing export complete")
        return

    import wce3  # noqa
    d = Data()
    cross_cache = {}
    if not args.skip_figs:
        import paper_figs_v3 as F
        F.setup()
        F.fig1(d, OUT, FIG)
        F.fig2(d, FIG)
        F.fig3(d, FIG)
        F.fig4(d, FIG)
        F.fig5(d, FIG)
        F.fig6(d, FIG)
        print("figures done")
    if not args.skip_tables:
        tab_main(d)
        cross_cache = tab_cross(d)
        tab_tta(d)
        tab_stats(d)
        tab_ibd(d)
        print("tables done")
    if cross_cache:
        manifest(d, cross_cache)
        print("manifest done")


if __name__ == "__main__":
    main()
