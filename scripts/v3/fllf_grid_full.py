# -*- coding: utf-8 -*-
"""Full-resolution FLLF grid with batched GPU rendering and unified V_detail."""
import csv
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import torch

optuna = types.ModuleType("optuna")
optuna.logging = types.SimpleNamespace(set_verbosity=lambda *a, **k: None, WARNING=0)
optuna.samplers = types.SimpleNamespace(TPESampler=lambda *a, **k: None)
sys.modules["optuna"] = optuna

ROOT = os.environ.get("WCE_ROOT", r"E:\wce")
sys.path.insert(0, os.path.join(ROOT, "wce_v3", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)
import exp1_active as A  # noqa: E402

A.DEV = "cuda:0"
OUT_CSV = os.path.join(ROOT, "v3_out", "active_grid.csv")
OUT_JSON = os.path.join(ROOT, "v3_out", "results", "audit", "fllf_full_meta.json")


def de2000_torch(lab1, lab2):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = torch.hypot(a1, b1)
    C2 = torch.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    G = 0.5 * (1 - torch.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    h1p = torch.rad2deg(torch.atan2(b1, a1p)) % 360.0
    h2p = torch.rad2deg(torch.atan2(b2, a2p)) % 360.0
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > 180, dhp - 360, torch.where(dhp < -180, dhp + 360, dhp))
    dhp = torch.where(C1p * C2p == 0, torch.zeros_like(dhp), dhp)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(torch.deg2rad(dhp / 2.0))
    Lbp, Cbp = (L1 + L2) / 2.0, (C1p + C2p) / 2.0
    hbp = h1p + h2p
    hbp = torch.where(torch.abs(h1p - h2p) > 180, hbp + 360, hbp)
    hbp = torch.where(C1p * C2p == 0, h1p + h2p, hbp) / 2.0
    T = (1 - 0.17 * torch.cos(torch.deg2rad(hbp - 30))
         + 0.24 * torch.cos(torch.deg2rad(2 * hbp))
         + 0.32 * torch.cos(torch.deg2rad(3 * hbp + 6))
         - 0.20 * torch.cos(torch.deg2rad(4 * hbp - 63)))
    dtheta = 30 * torch.exp(-((hbp - 275) / 25.0) ** 2)
    Rc = 2 * torch.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + (0.015 * (Lbp - 50) ** 2) / torch.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -torch.sin(torch.deg2rad(2 * dtheta)) * Rc
    return torch.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                      + Rt * (dCp / Sc) * (dHp / Sh))


@torch.no_grad()
def score_point(items, p, batch=8, device="cuda:0"):
    recs = []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        o = torch.stack([torch.as_tensor(it["o"], device=device) for it in chunk]).permute(0, 3, 1, 2)
        c = torch.stack([torch.as_tensor(it["s"], device=device) for it in chunk]).permute(0, 3, 1, 2)
        w = torch.stack([torch.as_tensor(it["w"], device=device) for it in chunk])[:, None]
        out = A.render(o, c, w, p["lam"], p["eta"], p["alpha"], p["sigma"]).permute(0, 2, 3, 1)
        ref = c.permute(0, 2, 3, 1)
        lab_o = A.rgb_to_lab(out)
        lab_r = A.rgb_to_lab(ref)
        d = de2000_torch(lab_o, lab_r)
        lab_o_cpu = lab_o[..., 0].cpu().numpy()
        lab_r_cpu = lab_r[..., 0].cpu().numpy()
        d_cpu = d.cpu().numpy()
        for i, it in enumerate(chunk):
            de_med = float(np.median(d_cpu[i]))
            m = it["lesion"]
            if m is not None and m.sum() >= 10 and it["ring"] is not None and it["ring"].sum() >= 10:
                base = cv2.GaussianBlur(lab_o_cpu[i].astype(np.float32), (0, 0), 2.0)
                baser = cv2.GaussianBlur(lab_r_cpu[i].astype(np.float32), (0, 0), 2.0)
                vd = float(np.sqrt(np.mean((lab_o_cpu[i] - base)[m] ** 2)))
                vdr = float(np.sqrt(np.mean((lab_r_cpu[i] - baser)[m] ** 2)))
                recs.append({"Vd": vd, "Vd_ref": vdr, "de_med": de_med,
                             "de_les": float(np.percentile(d_cpu[i][m], 95))})
            else:
                recs.append({"de_med": de_med})
    return recs


def aggregate(recs):
    les = [r for r in recs if "Vd" in r]
    vd = float(np.median([r["Vd"] / (r["Vd_ref"] + 1e-9) for r in les]))
    de = float(np.median([r["de_med"] for r in recs]))
    dl = float(np.percentile([r["de_les"] for r in les], 95))
    return de, vd, dl, len(les)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "test":
        items = A.prepare("val", 8, 0, seed=2026, scale=1.0, randomize=True)
        p = {"lam": 0.85, "eta": 0.90, "alpha": 0.45, "sigma": 0.12}
        r = A.score_item(items[0], p)
        recs = score_point(items[:1], p)
        print("single", r["de_med"], r["de_les"], r["Vd"] / r["Vd_ref"], flush=True)
        print("batch ", recs[0]["de_med"], recs[0]["de_les"], recs[0]["Vd"] / recs[0]["Vd_ref"], flush=True)
        return

    n_les = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_norm = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    items = A.prepare("val", n_les, n_norm, seed=2026, scale=1.0, randomize=True)
    print("frames", len(items), "lesions", n_les, "normals", n_norm, flush=True)
    rows = []
    t0 = time.time()
    for lam in np.arange(0.60, 0.91, 0.05):
        for alpha in (0.45, 0.55, 0.65):
            for sigma in (0.10, 0.12, 0.14):
                p = {"lam": float(lam), "eta": 0.90, "alpha": alpha, "sigma": sigma}
                recs = score_point(items, p)
                de, vd, dl, nles = aggregate(recs)
                rows.append((float(lam), alpha, sigma, de, vd, dl))
                print(f"{lam:.2f} {alpha:.2f} {sigma:.2f} de={de:.2f} vd={vd:.3f} les={dl:.2f} ({time.time()-t0:.1f}s)", flush=True)
                with open(OUT_CSV, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["lam", "alpha", "sigma", "de_med", "v_detail", "lesion_p95"])
                    w.writerows(rows)
    meta = {"n_positive": n_les, "n_normal": n_norm, "scale": 1.0,
            "seed": 2026, "v_detail": "median per-frame ROI HF-RMS ratio, Gaussian sigma=2 px",
            "lesion_p95": "95th percentile across lesion frames of per-frame lesion-pixel p95 dE00"}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(meta, open(OUT_JSON, "w", encoding="utf-8"), indent=2)
    print("saved", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
