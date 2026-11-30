"""Exp 1: lock the CalibControl-WCE v2 operating point H_v2.

Searches (lam, eta, alpha_1..4, detail_gain, detail_r) under fidelity
constraints.  Two visibility terms are measured on exact lesion/ring masks:
  V_mean   - CAM16-UCS separation between lesion and surrounding ring
  V_detail - band-pass RMS of CAM16 J' inside the lesion (local structure)
Both are reported relative to the calibrated rendering C.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import optuna

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.color import delta_e_2000, rgb_to_cam16ucs, rgb_to_lab
from wce3.ops import clean_weight, guided, render_calibcontrol

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_ccm():
    j = json.load(open(paths.CCM))
    return np.array(j["M"]), np.array(j["b"])


def lowpass(x, sigma=1.6):
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma)


def box_masks(gts, size=576, grow=18, band=2):
    les = np.zeros((size, size), np.uint8)
    dil = np.zeros((size, size), np.uint8)
    for g in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in g[1:5]]
        cv2.rectangle(les, (x1, y1), (x2, y2), 1, -1)
        cv2.rectangle(dil, (x1 - grow, y1 - grow), (x2 + grow, y2 + grow), 1, -1)
    er = cv2.erode(les, np.ones((2 * band + 1,) * 2, np.uint8))
    ring = ((dil == 1) & (les == 0)).astype(np.uint8)
    return er.astype(bool), ring.astype(bool)


def prepare(split, n_les, n_norm, seed=0):
    names = D.split_names("O", split)
    les_names, norm_names = [], []
    for n in names:
        g = D.labels_xyxy("O", split, n)
        if len(g) and len(les_names) < n_les:
            les_names.append(n)
        elif len(g) == 0 and len(norm_names) < n_norm:
            norm_names.append(n)
        if len(les_names) >= n_les and len(norm_names) >= n_norm:
            break
    M, B = load_ccm()
    items = []
    for n in les_names + norm_names:
        o = D.load_rgb("O", split, n)
        c = np.clip(o @ M.T + B, 0, 255)
        g = D.labels_xyxy("O", split, n) if n in set(les_names) else np.zeros((0, 5))
        lm, rm = box_masks(g) if len(g) else (None, None)
        w = clean_weight(o)
        items.append({"o": o, "c": c, "lesion": lm, "ring": rm, "w": w})
    return items


def _mean_rgb(img, mask):
    px = img[mask]
    return px.mean(0) if len(px) else None


def visibility(img, it):
    """(V_mean, V_detail) for one rendering.

    V_detail is measured on a 1/3-resolution CAM16 J' map so the local
    band-pass energy is spatially meaningful and cheap enough for search.
    """
    u1 = rgb_to_cam16ucs(_mean_rgb(img, it["lesion"])[None, :])[0]
    u2 = rgb_to_cam16ucs(_mean_rgb(img, it["ring"])[None, :])[0]
    vmean = float(np.linalg.norm(u1 - u2))
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
    J = rgb_to_cam16ucs(small)[..., 0].astype(np.float32)
    base = guided(J, J, 3, 1e-4)
    m = cv2.resize(it["lesion"].astype(np.uint8), (w // 3, h // 3)) > 0
    d = (J - base)[m]
    vdetail = float(np.sqrt(np.mean(d ** 2))) if len(d) else 0.0
    return vmean, vdetail


def score_item(it, params):
    out = render_calibcontrol(
        it["o"], it["c"], lam=params["lam"], eta=params["eta"],
        alphas=params["alphas"], detail_gain=params["detail_gain"],
        detail_r=params["detail_r"], mask_weight=it["w"])
    d = delta_e_2000(rgb_to_lab(out), rgb_to_lab(it["c"]))
    rec = {"de_med": float(np.median(d)), "de_p95": float(np.percentile(d, 95))}
    if it["lesion"] is not None and it["lesion"].sum() >= 10 and it["ring"].sum() >= 10:
        rec["V"], rec["Vd"] = visibility(out, it)
        rec["de_les_p95"] = float(np.percentile(d[it["lesion"]], 95))
    else:
        rec["de_lp_p95"] = float(np.percentile(
            delta_e_2000(rgb_to_lab(lowpass(out)), rgb_to_lab(lowpass(it["c"]))), 95))
        go = cv2.Laplacian(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        gc = cv2.Laplacian(cv2.cvtColor(it["c"].astype(np.float32), cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        rec["grad_ratio_p95"] = float(np.percentile(np.abs(go), 99)
                                      / (np.percentile(np.abs(gc), 99) + 1e-6))
    return rec


def references(items):
    refs = {}
    for i, it in enumerate(items):
        if it["lesion"] is not None and it["lesion"].sum() >= 10 and it["ring"].sum() >= 10:
            refs[i] = visibility(it["c"], it)
    return refs


def objective(trial, items, refs, workers=8):
    params = {
        "lam": trial.suggest_float("lam", 0.60, 1.0),
        "eta": trial.suggest_float("eta", 0.80, 1.0),
        "alphas": [trial.suggest_float(f"a{i}", -0.35, 0.20) for i in range(4)],
        "detail_gain": trial.suggest_float("detail_gain", 1.0, 2.4),
        "detail_r": trial.suggest_int("detail_r", 4, 16),
    }
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(lambda it: score_item(it, params), items))
    les_idx = [i for i, r in enumerate(recs) if "V" in r]
    nor = [r for r in recs if "V" not in r]
    de_med = float(np.median([r["de_med"] for r in recs]))
    de_les = float(np.percentile([r["de_les_p95"] for r in recs if "V" in r], 95))
    vmean_r = float(np.median([recs[i]["V"] / (refs[i][0] + 1e-6) for i in les_idx]))
    vdet_r = float(np.median([recs[i]["Vd"] / (refs[i][1] + 1e-6) for i in les_idx]))
    art = float(np.median([r["de_lp_p95"] for r in nor])) if nor else 0.0
    grad = float(np.percentile([r["grad_ratio_p95"] for r in nor], 95)) if nor else 1.0
    V = 0.5 * vmean_r + 0.5 * vdet_r
    obj = V
    obj -= 6.0 * max(0.0, de_med - 2.5)
    obj -= 2.0 * max(0.0, de_les - 5.0)
    obj -= 2.0 * max(0.0, art - 3.5)
    obj -= 1.0 * max(0.0, grad - 1.35)
    trial.set_user_attr("metrics", {"V": V, "V_mean_ratio": vmean_r, "V_detail_ratio": vdet_r,
                                    "de_med": de_med, "de_les_p95": de_les,
                                    "artefact_p95": art, "grad_ratio_p95": grad})
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--les", type=int, default=360)
    ap.add_argument("--normal", type=int, default=120)
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(paths.OUT, "exp1_hv2.json"))
    args = ap.parse_args()

    print("preparing dev set", flush=True)
    items = prepare(args.split, args.les, args.normal)
    refs = references(items)
    print("items", len(items), "with masks", len(refs), flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: objective(t, items, refs, args.workers), n_trials=args.trials)

    best = study.best_trial
    out = {"best_value": best.value, "best_params": best.params,
           "best_metrics": best.user_attrs.get("metrics"),
           "n_items": len(items), "n_with_masks": len(refs),
           "trials": [{"number": t.number, "value": t.value, "params": t.params,
                       "metrics": t.user_attrs.get("metrics")} for t in study.trials]}
    json.dump(out, open(args.out, "w"), indent=2)
    print("saved", args.out)
    print(json.dumps({k: out[k] for k in ("best_value", "best_params", "best_metrics")}, indent=2))


if __name__ == "__main__":
    main()
