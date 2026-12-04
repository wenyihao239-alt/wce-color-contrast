"""Cluster-isolated frozen-feature probe with leak-free scaling and stratified sampling."""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = r"E:\wce"
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)
from wce3 import data as D  # noqa: E402

MANIFEST = os.path.join(ROOT, "wce_experiment", "results", "manifest.csv")


def cmap():
    m = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["name"]] = r["cluster"]
    return m


def build_model(name, weights, device):
    import timm
    m = timm.create_model(name, pretrained=False, num_classes=0, img_size=224)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    clean = {}
    for k, v in sd.items():
        for pref in ("module.", "backbone.", "encoder."):
            if k.startswith(pref):
                k = k[len(pref):]
        clean[k] = v
    missing, unexpected = m.load_state_dict(clean, strict=False)
    print(f"loaded {name}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return m.to(device).eval()


def crop_box(img, box, ctx=0.2):
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[1:5]
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = int(max(0, x1 - ctx * bw)), int(max(0, y1 - ctx * bh))
    x2, y2 = int(min(w, x2 + ctx * bw)), int(min(h, y2 + ctx * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)


def gather(cond, split, n_les=300, n_norm=300, seed=0):
    rng = np.random.default_rng(seed)
    names = list(D.split_names(cond, split))
    les_names, norm_names = [], []
    labels = {}
    for n in names:
        g = D.labels_xyxy(cond, split, n)
        labels[n] = g
        if len(g):
            les_names.append(n)
        else:
            norm_names.append(n)
    les_names = [les_names[i] for i in rng.permutation(len(les_names))][:n_les]
    norm_names = [norm_names[i] for i in rng.permutation(len(norm_names))][:n_norm]
    les, nor, g_les, g_nor = [], [], [], []
    for n in les_names:
        g = labels[n]
        b = g[int(rng.integers(len(g)))]
        c = crop_box(D.load_rgb(cond, split, n), b)
        if c is not None:
            les.append(c)
            g_les.append(n)
    for n in norm_names:
        img = D.load_rgb(cond, split, n)
        h, w = img.shape[:2]
        s = 96
        if h > s and w > s:
            y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
            import cv2
            nor.append(cv2.resize(img[y:y + s, x:x + s], (224, 224),
                                  interpolation=cv2.INTER_AREA))
            g_nor.append(n)
    k = min(len(les), len(nor))
    return les[:k], nor[:k], g_les[:k], g_nor[:k]


@torch.no_grad()
def extract(model, crops, device, batch=64):
    out = []
    for s in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack(crops[s:s + batch]).transpose(0, 3, 1, 2)).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear",
                                            align_corners=False)
        out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out, 0)


def probe(f1, f0, g1, g0):
    X = np.concatenate([f1, f0], 0)
    y = np.concatenate([np.ones(len(f1)), np.zeros(len(f0))])
    g = np.asarray(list(g1) + list(g0))
    assert len(X) == len(y) == len(g)
    aucs, f1s = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) > 1:
            aucs.append(roc_auc_score(y[te], p))
        f1s.append(f1_score(y[te], (p > 0.5).astype(int)))
    return float(np.mean(aucs)) if aucs else float("nan"), float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--conds", default="O,S,L,X,H,E")
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--les", type=int, default=300)
    ap.add_argument("--norm", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(args.model, args.weights, device)
    cm = cmap()
    results = {}
    for c in [c for c in args.conds.split(",") if c]:
        les, nor, g_les, g_nor = gather(c, args.split, args.les, args.norm, args.seed)
        if not les or not nor:
            print("skip", c, len(les), len(nor), flush=True)
            continue
        fl = extract(model, les, device)
        fn = extract(model, nor, device)
        gl = [cm.get(n, n) for n in g_les]
        gn = [cm.get(n, n) for n in g_nor]
        auc, f1 = probe(fl, fn, gl, gn)
        results[c] = {"auroc": auc, "f1": f1, "n_lesion": len(les),
                      "n_normal": len(nor), "n_clusters": len(set(gl + gn)),
                      "sampling": f"stratified random, seed={args.seed}"}
        print(c, results[c], flush=True)
        json.dump(results, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
