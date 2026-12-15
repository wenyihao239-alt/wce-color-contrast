"""H_v2_active: FLLF-based CalibControl search with a joint visibility objective.

Renderer (torch, differentiable w.r.t. parameters):
    L_base = (1-lam) L_o + lam L_c
    L_out  = L_base + w_clean * (100 * FLLF(L_base/100) - L_base)
    a,b    = (1-eta) a_o + eta a_c
Constraints: median dE00 in [1.5, 2.4], lesion p95 <= 5, clean-area
gradient ratio <= 1.05.  Objective: V_joint = 0.5 norm(V_mean) + 0.5 norm(V_detail).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import optuna
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.color import delta_e_2000, rgb_to_cam16ucs
from wce3.fllf import fllf
from wce3.ops import clean_weight

optuna.logging.set_verbosity(optuna.logging.WARNING)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"

M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], np.float32)
WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def _t(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEV)


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def rgb_to_lab(x):
    lin = srgb_to_linear(x)
    xyz = lin @ _t(M_RGB2XYZ).T
    xyz = xyz / _t(WHITE)
    eps = 216 / 24389
    f = torch.where(xyz > eps, xyz.clamp_min(1e-8) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], -1)


def lab_to_rgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    eps = 216 / 24389
    def finv(t):
        t3 = t ** 3
        return torch.where(t3 > eps, t3, (116 * t - 16) / (24389 / 27))
    xyz = torch.stack([finv(fx), finv(fy), finv(fz)], -1) * _t(WHITE)
    lin = xyz @ torch.linalg.inv(_t(M_RGB2XYZ)).T
    return linear_to_srgb(lin)


def render(o, c, w, lam, eta, alpha, sigma, levels=5, nref=16):
    o = o.permute(0, 2, 3, 1)
    c = c.permute(0, 2, 3, 1)
    if w.dim() == 4:
        w = w[:, 0]
    # sharpen the soft mask so specular/bile cores receive essentially no gain
    w = w.clamp(0, 1) ** 2
    lab_o, lab_c = rgb_to_lab(o), rgb_to_lab(c)
    Lb = (1 - lam) * lab_o[..., 0] + lam * lab_c[..., 0]
    a_mix = (1 - eta) * lab_o[..., 1] + eta * lab_c[..., 1]
    b_mix = (1 - eta) * lab_o[..., 2] + eta * lab_c[..., 2]
    L01 = (Lb / 100).clamp(0, 1).unsqueeze(1)
    Le = fllf(L01, alpha=alpha, sigma_r=sigma, beta=1.0, levels=levels, nref=nref).squeeze(1) * 100
    # masked release measured from the calibrated S, so contaminated cores keep S
    Lc, ac, bc = lab_c[..., 0], lab_c[..., 1], lab_c[..., 2]
    Lout = Lc + w * (Le - Lc)
    a = ac + w * (a_mix - ac)
    b = bc + w * (b_mix - bc)
    rgb = lab_to_rgb(torch.stack([Lout, a, b], -1)).clamp(0, 1)
    return rgb.permute(0, 3, 1, 2)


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


def prepare(split, n_les, n_norm, seed=0, scale=1.0, randomize=False):
    names = D.split_names("O", split)
    les_names, norm_names = [], []
    if randomize:
        les_all, norm_all = [], []
        for n in names:
            g = D.labels_xyxy("O", split, n)
            (les_all if len(g) else norm_all).append(n)
        rng = np.random.default_rng(seed)
        rng.shuffle(les_all)
        rng.shuffle(norm_all)
        les_names = les_all[:n_les]
        norm_names = norm_all[:n_norm]
    else:
        for n in names:
            g = D.labels_xyxy("O", split, n)
            if len(g) and len(les_names) < n_les:
                les_names.append(n)
            elif len(g) == 0 and len(norm_names) < n_norm:
                norm_names.append(n)
            if len(les_names) >= n_les and len(norm_names) >= n_norm:
                break
    M = np.array(json.load(open(paths.CCM))["M"])
    B = np.array(json.load(open(paths.CCM))["b"])
    items = []
    for n in les_names + norm_names:
        o = D.load_rgb("O", split, n) / 255.0
        s = D.load_rgb("S", split, n) / 255.0
        g = D.labels_xyxy("O", split, n) if n in set(les_names) else np.zeros((0, 5))
        lm, rm = box_masks(g) if len(g) else (None, None)
        w = clean_weight(o * 255.0)
        if scale != 1.0:
            h, wd = o.shape[:2]
            size = (max(32, int(wd * scale)), max(32, int(h * scale)))
            o = cv2.resize(o, size, interpolation=cv2.INTER_AREA)
            s = cv2.resize(s, size, interpolation=cv2.INTER_AREA)
            w = cv2.resize(w, size, interpolation=cv2.INTER_AREA)
            if lm is not None:
                lm = cv2.resize(lm.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                rm = cv2.resize(rm.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        items.append({"o": o.astype(np.float32), "s": s.astype(np.float32),
                      "lesion": lm, "ring": rm, "w": w.astype(np.float32)})
    return items


def vis_metrics(out, ref, it):
    """V_mean (CAM16-UCS), V_detail (band-pass RMS on L*)."""
    def mean_rgb(img, m):
        return img[m].mean(0) * 255.0

    u1 = rgb_to_cam16ucs(mean_rgb(out, it["lesion"])[None])[0]
    u2 = rgb_to_cam16ucs(mean_rgb(out, it["ring"])[None])[0]
    vmean = float(np.linalg.norm(u1 - u2))

    def detail(img):
        L = rgb_to_lab(torch.as_tensor(img, device=DEV)[None])[0, ..., 0].cpu().numpy()
        base = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 2.0)
        d = (L - base)[it["lesion"]]
        return float(np.sqrt(np.mean(d ** 2))) if len(d) else 0.0

    return vmean, detail(out), detail(ref)


def score_item(it, params):
    o = torch.as_tensor(it["o"], device=DEV)[None].permute(0, 3, 1, 2)
    c = torch.as_tensor(it["s"], device=DEV)[None].permute(0, 3, 1, 2)
    w = torch.as_tensor(it["w"], device=DEV)[None, None]
    with torch.no_grad():
        out = render(o, c, w, params["lam"], params["eta"],
                     params["alpha"], params["sigma"])[0].permute(1, 2, 0).cpu().numpy()
    ref = it["s"]
    d = delta_e_2000(rgb_to_lab_np(out * 255), rgb_to_lab_np(ref * 255))
    rec = {"de_med": float(np.median(d)), "de_p95": float(np.percentile(d, 95))}
    if it["lesion"] is not None and it["lesion"].sum() >= 10 and it["ring"].sum() >= 10:
        vm, vd, vd_ref = vis_metrics(out, ref, it)
        rec.update(V=vm, Vd=vd, Vd_ref=vd_ref,
                   de_les=float(np.percentile(d[it["lesion"]], 95)))
        # gradient ratio inside contaminated (specular/bile) regions must stay ~1
        go = cv2.Laplacian(cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        gc = cv2.Laplacian(cv2.cvtColor((ref * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        bad = it["w"] < 0.3
        if bad.sum() > 20:
            den = float(np.percentile(np.abs(gc[bad]), 99))
            rec["grad_bad"] = float(np.percentile(np.abs(go[bad]), 99) / max(den, 1.0))
        good = it["w"] > 0.6
        if good.sum() > 20:
            den = float(np.percentile(np.abs(gc[good]), 99))
            rec["grad_clean"] = float(np.percentile(np.abs(go[good]), 99) / max(den, 1.0))
    return rec


def rgb_to_lab_np(rgb):
    from wce3.color import rgb_to_lab as f
    return f(rgb)


def objective(trial, items, refs, workers=1):
    params = {
        "lam": trial.suggest_float("lam", 0.60, 0.90),
        "eta": trial.suggest_float("eta", 0.85, 1.00),
        "alpha": trial.suggest_float("alpha", 0.45, 0.80),
        "sigma": trial.suggest_float("sigma", 0.06, 0.14),
    }
    recs = [score_item(it, params) for it in items]
    les = [r for r in recs if "V" in r]
    de_med = float(np.median([r["de_med"] for r in recs]))
    de_les = float(np.percentile([r["de_les"] for r in les], 95)) if les else 9.0
    grad_bad = float(np.percentile([r.get("grad_bad", 1.0) for r in les], 95)) if les else 9.0
    grad_clean = float(np.percentile([r.get("grad_clean", 1.0) for r in les], 95)) if les else 9.0
    vmean = float(np.median([r["V"] / (refs[i][0] + 1e-6) for i, r in zip(range(len(recs)), recs) if "V" in r])) if les else 0
    vdet = float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-6) for r in les])) if les else 0
    V = 0.5 * vmean + 0.5 * vdet
    obj = V
    obj -= 8.0 * max(0.0, 1.5 - de_med) + 8.0 * max(0.0, de_med - 2.4)
    obj -= 3.0 * max(0.0, de_les - 5.0)
    obj -= 6.0 * max(0.0, grad_bad - 1.05)
    obj -= 2.0 * max(0.0, grad_clean - 1.35)
    trial.set_user_attr("metrics", {"V_joint": V, "V_mean_ratio": vmean, "V_detail_ratio": vdet,
                                    "de_med": de_med, "de_les_p95": de_les,
                                    "grad_bad_p95": grad_bad, "grad_clean_p95": grad_clean})
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--les", type=int, default=160)
    ap.add_argument("--normal", type=int, default=40)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(paths.OUT, "exp1_active.json"))
    ap.add_argument("--preview", default=os.path.join(paths.OUT, "preview_active"))
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    items = prepare("val", args.les, args.normal, scale=args.scale)
    refs = {}
    for i, it in enumerate(items):
        if it["lesion"] is not None:
            refs[i] = vis_metrics(it["s"], it["s"], it)[:2]
    print("items", len(items), "with masks", len(refs), flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: objective(t, items, refs), n_trials=args.trials)
    best = study.best_trial
    out = {"best_value": best.value, "best_params": best.params,
           "best_metrics": best.user_attrs.get("metrics"),
           "trials": [{"value": t.value, "params": t.params,
                       "metrics": t.user_attrs.get("metrics")} for t in study.trials]}
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps({"params": best.params, "metrics": best.user_attrs.get("metrics")}, indent=2))

    # previews at full resolution: O | S | H_v2_active
    os.makedirs(args.preview, exist_ok=True)
    p = best.params
    full_items = prepare("val", 10, 0, scale=1.0)
    for k, it in enumerate(full_items):
        o = torch.as_tensor(it["o"], device=DEV)[None].permute(0, 3, 1, 2)
        c = torch.as_tensor(it["s"], device=DEV)[None].permute(0, 3, 1, 2)
        w = torch.as_tensor(it["w"], device=DEV)[None, None]
        with torch.no_grad():
            act = render(o, c, w, p["lam"], p["eta"], p["alpha"], p["sigma"])[0].permute(1, 2, 0).cpu().numpy()
        row = np.concatenate([it["o"], it["s"], act], axis=1)
        cv2.imwrite(os.path.join(args.preview, f"cmp_{k:02d}.png"),
                    (row[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8))
    print("saved", args.out, "previews", args.preview)


if __name__ == "__main__":
    main()
