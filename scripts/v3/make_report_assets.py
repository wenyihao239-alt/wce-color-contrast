"""Build all report figures and table data from cached evaluations."""
import collections
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"E:\wce\v3_out"
EVAL = os.path.join(OUT, "eval")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

CANON = ["42", "1024", "2025", "3407"]
MAIN = ["O", "S", "L", "X", "H", "E"]
VARIANTS = ["HSV", "H_v2", "H_v2_active", "H_v2_active-nomask", "CalibManifold_Aug"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def collect_yolo():
    g = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(EVAL, "wave1_*_s[0-9]*.json")):
        n = os.path.basename(p)[:-5]
        if n.endswith("_val"):
            continue
        name = n[len("wave1_"):]
        cond, seed = name.rsplit("_s", 1)
        try:
            o = load(p)["overall"]
        except Exception:
            continue
        g[cond][seed] = {"map50": o["map50"], "map50_95": o["map50_95"],
                         "fp": o["fp_normal"], "n": o["n_normal"],
                         "recall": o["recall"], "precision": o["precision"]}
    return g


def summarize(g, conds):
    rows = []
    for c in conds:
        seeds = [s for s in CANON if s in g.get(c, {})]
        if not seeds:
            continue
        a = np.array([g[c][s]["map50"] for s in seeds])
        fp = np.array([g[c][s]["fp"] for s in seeds])
        rows.append({"cond": c, "n": len(seeds), "seeds": seeds,
                     "ap50": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                     "fp": float(fp.mean())})
    return rows


def collect_rt():
    g = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(EVAL, "rt_*_s*_test.json")):
        n = os.path.basename(p)[:-10]
        body = n[len("rt_"):]
        cond, seed = body.rsplit("_s", 1)
        try:
            o = load(p)["overall"]
        except Exception:
            continue
        g[cond][seed] = {"map50": o["map50"], "map50_95": o["map50_95"],
                         "fp": o["fp_normal"], "n": o["n_normal"],
                         "recall": o["recall"]}
    return g


def collect_exp2b(mode="baseline"):
    g = {}
    for p in glob.glob(os.path.join(OUT, "exp2b_*.json")):
        if "smoke" in p or "rest.log" in p:
            continue
        d = load(p)
        for k, v in d.items():
            if "|" not in k or mode not in v:
                continue
            m, c = k.split("|", 1)
            g[(m, c)] = v[mode]["map50"]
    return g


def collect_rt_cross(seed=None):
    g = collections.defaultdict(list)
    for p in glob.glob(os.path.join(EVAL, "rtx_*_*.json")):
        n = os.path.basename(p)[:-5]
        parts = n.split("_")
        if len(parts) != 3:
            continue
        m, c = parts[1], parts[2]
        mm = re.match(r"^([OSH])(42|1024|2025|3407)$", m)
        if not mm:
            continue
        if seed and mm.group(2) != seed:
            continue
        try:
            g[(mm.group(1), c)].append(load(p)["overall"]["map50"])
        except Exception:
            pass
    return {k: float(np.mean(v)) for k, v in g.items()}


def collect_alignment():
    y = {}
    for p in glob.glob(os.path.join(OUT, "exp2b_*.json")):
        d = load(p)
        for k, v in d.items():
            if "|" not in k:
                continue
            m, c = k.split("|", 1)
            if "input" in v:
                y[(m, c)] = (v.get("baseline", {}).get("map50"), v["input"]["map50"])
    r = {}
    for p in glob.glob(os.path.join(EVAL, "rti_*_*.json")):
        n = os.path.basename(p)[:-5]
        parts = n.split("_")
        if len(parts) != 3:
            continue
        try:
            r[(parts[1], parts[2])] = load(p)["overall"]["map50"]
        except Exception:
            pass
    return y, r


def fig_conditions():
    import cv2
    name = None
    names = None
    for c in MAIN:
        d = os.path.join(r"E:\wce\data\v2", c, "test")
        if not os.path.isdir(d):
            continue
        lst = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        if name is None:
            names = lst
            # pick an image with lesions
            for f in lst[:200]:
                lab = os.path.join(r"E:\wce\data\labels", c, "test", f[:-4] + ".txt")
                if os.path.exists(lab) and os.path.getsize(lab) > 0:
                    name = f[:-4]
                    break
    if name is None:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    labels = {"O": "O (original)", "S": "S (calibrated)", "L": "L (tone only)",
              "X": "X (chroma only)", "H": "H_v1 (detail)", "E": "E (CLAHE)"}
    for ax, c in zip(axes.ravel(), MAIN):
        p = os.path.join(r"E:\wce\data\v2", c, "test", name + ".png")
        im = cv2.imread(p, cv2.IMREAD_COLOR) if os.path.exists(p) else None
        if im is None:
            ax.axis("off")
            continue
        ax.imshow(im[:, :, ::-1])
        ax.set_title(labels.get(c, c), fontsize=13)
        ax.axis("off")
    fig.suptitle("Shared rendering set (same frame, six photometric conditions)", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_conditions.png"), dpi=150)
    plt.close(fig)


def fig_main(rows):
    labels = [r["cond"] for r in rows]
    ap = [r["ap50"] for r in rows]
    sd = [r["sd"] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(rows))
    colors = ["#4C72B0"] * 6 + ["#C44E52"] * (len(rows) - 6)
    ax.bar(x, ap, yerr=sd, capsize=4, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.40, 0.52)
    ax.set_ylabel("test AP50 (mean ± sd)")
    ax.axhline(0.4795, color="gray", ls="--", lw=1)
    for i, r in enumerate(rows):
        ax.text(i, r["ap50"] + 0.004, f"{r['ap50']:.3f}\nn={r['n']}",
                ha="center", fontsize=8)
    ax.set_title("YOLOv5s main results (strict protocol, conf=0.24 working point)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_main_results.png"), dpi=150)
    plt.close(fig)


def fig_rt(rt_rows):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(rt_rows))
    ap = [r["ap50"] for r in rt_rows]
    sd = [r["sd"] for r in rt_rows]
    ax.bar(x, ap, yerr=sd, capsize=4, color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['cond']}\n(n={r['n']})" for r in rt_rows])
    ax.set_ylim(0.45, 0.68)
    ax.axhspan(0.4795, 0.4831, color="gray", alpha=0.25, label="YOLOv5s band")
    ax.set_ylabel("test AP50 (mean ± sd)")
    ax.set_title("RT-DETR-L (COCO-pretrained, 640 px, 50 ep) on the same renderings")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_rtdetr_results.png"), dpi=150)
    plt.close(fig)


def heatmap(ax, models, mat, title, vmin=0.1, vmax=0.65):
    im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(MAIN)))
    ax.set_xticklabels(MAIN)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_xlabel("test rendering")
    ax.set_ylabel("training domain")
    ax.set_title(title)
    for i in range(len(models)):
        for j in range(len(MAIN)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="w" if v < 0.42 else "k", fontsize=8)
    return im


def fig_cross(yolo_cross, rt_cross):
    ymodels = ["O", "S", "H_v2", "H_v2_active"]
    rmodels = ["O", "S", "H"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ym = np.array([[yolo_cross.get((m, c), np.nan) for c in MAIN] for m in ymodels])
    rm = np.array([[rt_cross.get((m, c), np.nan) for c in MAIN] for m in rmodels])
    heatmap(axes[0], ymodels, ym, "YOLOv5s: train domain × test rendering")
    im = heatmap(axes[1], rmodels, rm, "RT-DETR-L: train domain × test rendering")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="AP50")
    fig.savefig(os.path.join(FIG, "fig4_cross_rendering.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig_eq(yolo_fp, rt_fp, target=0.781):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    names, vals = [], []
    for row in yolo_fp:
        names.append("YOLO " + row["tag"].replace("wave1_", ""))
        vals.append(row["fp_equal_sens"])
    for row in rt_fp:
        names.append("RT " + row["tag"].replace("rt_", ""))
        vals.append(row["fp_equal_sens"])
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    colors = ["#4C72B0" if n.startswith("YOLO") else "#55A868" for n in names]
    ax.barh(names, vals, color=colors)
    ax.set_xlabel(f"normal-frame FP on test (723 frames) at matched recall {target:.2f}")
    ax.set_title("Equal-sensitivity comparison (lower is better)")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_equal_sensitivity.png"), dpi=150)
    plt.close(fig)


def fig_alignment(yolo_align, rt_align):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ymodels = ["O", "S", "H_v2", "H_v2_active"]
    rmodels = ["O", "S", "H"]
    w = 0.38
    for ax, models, data, title in (
            (axes[0], ymodels, yolo_align, "YOLOv5s"),
            (axes[1], rmodels, rt_align, "RT-DETR-L")):
        x = np.arange(len(MAIN))
        base = [np.nanmean([data.get((m, c), (np.nan, np.nan))[0] for m in models]) for c in MAIN]
        if title.startswith("RT"):
            base = [np.nanmean([data.get((m, c), (np.nan, np.nan))[0] for m in models]) for c in MAIN]
        alig = [np.nanmean([data.get((m, c), (np.nan, np.nan))[1] for m in models]) for c in MAIN]
        ax.bar(x - w / 2, base, w, label="baseline")
        ax.bar(x + w / 2, alig, w, label="input Lab alignment")
        ax.set_xticks(x)
        ax.set_xticklabels(MAIN)
        ax.set_title(title)
        ax.set_ylabel("AP50 (mean over training domains)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_input_alignment.png"), dpi=150)
    plt.close(fig)


def main():
    yolo = collect_yolo()
    rows = summarize(yolo, MAIN + VARIANTS)
    rt = collect_rt()
    rt_rows = summarize(rt, MAIN)
    yolo_cross = collect_exp2b("baseline")
    rt_cross = collect_rt_cross()
    ya, ra = collect_alignment()
    rt_cross42 = collect_rt_cross(seed="42")
    ra = {k: (rt_cross42.get(k, np.nan), v) for k, v in ra.items()}

    fig_conditions()
    fig_main(rows)
    fig_rt(rt_rows)
    fig_cross(yolo_cross, rt_cross)
    fig_alignment(ya, ra)

    if os.path.exists(os.path.join(EVAL, "equal_sensitivity_fp.json")):
        yfp = load(os.path.join(EVAL, "equal_sensitivity_fp.json"))
    else:
        yfp = []
    rfp = load(os.path.join(EVAL, "equal_sensitivity_fp_rt.json"))
    if os.path.exists(os.path.join(EVAL, "yolo_fp_at_rt_recall.json")):
        yfp = load(os.path.join(EVAL, "yolo_fp_at_rt_recall.json"))
    fig_eq(yfp, rfp)

    bundle = {"yolo": rows, "rt": rt_rows,
              "yolo_cross": {f"{k[0]}|{k[1]}": v for k, v in yolo_cross.items()},
              "rt_cross": {f"{k[0]}|{k[1]}": v for k, v in rt_cross.items()},
              "yolo_align": {f"{k[0]}|{k[1]}": v for k, v in ya.items()},
              "rt_align": {f"{k[0]}|{k[1]}": v for k, v in ra.items()},
              "eq_fp_yolo": yfp, "eq_fp_rt": rfp}
    with open(os.path.join(OUT, "report_assets.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    print("figures ->", FIG)
    for r in rows:
        print(f"{r['cond']:24s} n={r['n']} AP50={r['ap50']:.4f} sd={r['sd']:.4f} FP={r['fp']:.0f}")


if __name__ == "__main__":
    main()
