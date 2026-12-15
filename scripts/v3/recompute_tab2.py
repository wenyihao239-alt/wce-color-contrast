"""Recompute Table 2 (cross-rendering) with uniform multi-seed means."""
import glob
import json
import os

import numpy as np

ROOT = os.environ.get("WCE_ROOT", r"E:\wce")
EVAL = os.path.join(ROOT, "v3_out", "eval")
MS = os.path.join(ROOT, "ms_jsons")
OUT = os.path.join(ROOT, "v3_out", "paper_assets", "tables")
CONDS = ["O", "S", "L", "X", "H", "E"]
SEEDS = [42, 1024, 2025, 3407]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ms_cell(model, cond):
    vals = []
    for s in SEEDS:
        p = os.path.join(MS, f"ms_{model}_s{s}_{cond}.json")
        if os.path.exists(p):
            vals.append(load(p)["overall"]["map50"])
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def xaug_cell(model, cond):
    vals = []
    for s in SEEDS:
        p = os.path.join(EVAL, f"xaug_{model}_s{s}_{cond}.json")
        if os.path.exists(p):
            vals.append(load(p)["overall"]["map50"])
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def own_ap(model, cond):
    vals = []
    for s in SEEDS:
        for pat in (f"wave1_{model}_s{s}.json", f"wave1_{model}_s{s}_test.json"):
            p = os.path.join(EVAL, pat)
            if os.path.exists(p):
                vals.append(load(p)["overall"]["map50"])
                break
    if vals:
        return float(np.mean(vals)), len(vals)
    p = os.path.join(EVAL, f"wave1_{model}_s42.json")
    return (load(p)["overall"]["map50"], 1) if os.path.exists(p) else (None, 0)


def main():
    rows = []
    # YOLO models: cross cells from ms (S/H_v2/active) or xaug (HSV/Manifold); own from wave1
    cfg = [("S", "S", "ms"), ("H_v2", "H_v2", "ms"), ("H_v2_active", "H_v2_active", "ms"),
           ("HSV", "S", "xaug"), ("CalibManifold_Aug", "S", "xaug")]
    for model, own_cond, src in cfg:
        cells = {}
        for c in CONDS:
            v, n = (ms_cell(model, c) if src == "ms" else xaug_cell(model, c))
            cells[c] = v
        own, nown = own_ap(model, own_cond)
        if own_cond in cells and own is not None:
            # the matched cell and the own-domain number are the same evaluation
            cells[own_cond] = own
        off = [cells[c] for c in CONDS if c != own_cond] if own_cond in CONDS else list(cells.values())
        off = [v for v in off if v is not None]
        offm = float(np.mean(off))
        rows.append({"arch": "YOLOv5s", "model": model, "cells": cells, "own": own,
                     "off": offm, "ret": offm / own})
    # RT rows
    assets = load(os.path.join(ROOT, "v3_out", "report_assets.json"))
    rc = assets["rt_cross"]
    for m in ("O", "S", "H"):
        cells = {c: rc.get(f"{m}|{c}") for c in CONDS}
        own = cells.get(m)
        off = float(np.mean([cells[c] for c in CONDS if c != m]))
        rows.append({"arch": "RT-DETR-L", "model": m, "cells": cells, "own": own,
                     "off": off, "ret": off / own})

    hdr = ["Model", "Train", "O", "S", "L", "X", "H", "E", "Own", "Off-diag", "Retention"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    csv_rows = [hdr]
    tex = [r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{Cross-rendering test AP$_{50}$ with uniform multi-seed means. "
           r"Own in-domain is the model's AP$_{50}$ on its training rendering; off-diagonal "
           r"mean excludes that rendering. For D-mild/D-FLLF the training rendering is not "
           r"among the six columns, so all six cells are off-diagonal. HSV-Aug, Manifold-Aug, and "
           r"Manifold-Dyn all use S as the matched column, which is excluded from their "
           r"off-diagonal means.}",
           r"\label{tab:cross}", r"\begin{adjustbox}{max width=\textwidth}",
           r"\begin{tabular}{ll" + "c" * 9 + "}", r"\toprule",
           " & ".join(r"\textbf{" + h + "}" for h in hdr) + r" \\", r"\midrule"]
    for r in rows:
        cells = [f"{r['cells'][c]:.3f}" if r["cells"][c] is not None else "--" for c in CONDS]
        line = [r["arch"], r["model"].replace("_", r"\_")] + cells + \
               [f"{r['own']:.3f}", f"{r['off']:.3f}", f"{r['ret']:.2f}"]
        md.append("| " + " | ".join(line) + " |")
        csv_rows.append(line)
        tex.append(" & ".join(line) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "tab2_cross_rendering_fixed.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    open(os.path.join(OUT, "tab2_cross_rendering_fixed.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    import csv as _csv
    with open(os.path.join(OUT, "tab2_cross_rendering_fixed.csv"), "w", newline="", encoding="utf-8") as f:
        _csv.writer(f).writerows(csv_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
