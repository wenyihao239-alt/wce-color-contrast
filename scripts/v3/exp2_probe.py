"""Exp 2A: frozen foundation-model probe of intrinsic lesion information."""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths


def build_model(name, device, pretrained=True):
    import timm
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        m = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=224)
        print("loaded", name, "+pretrained" if pretrained else "+scratch", flush=True)
    except Exception as e:
        print("fallback resnet50:", type(e).__name__, str(e)[:120], flush=True)
        m = timm.create_model("resnet50", pretrained=True, num_classes=0)
    return m.to(device).eval()


def load_local_weights(model, path):
    import torch
    sd = torch.load(path, map_location="cpu")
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
    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"weights loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model


@torch.no_grad()
def extract(model, crops, device, batch=64):
    feats = []
    for s in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack(crops[s:s + batch]).transpose(0, 3, 1, 2)).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        feats.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(feats, 0)


def crop(img, box, ctx=0.2):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[1:5]
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = int(max(0, x1 - ctx * bw)), int(max(0, y1 - ctx * bh))
    x2, y2 = int(min(w, x2 + ctx * bw)), int(min(h, y2 + ctx * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    import cv2
    return cv2.resize(img[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)


def gather(cond, split, limit_les=400, limit_norm=400, seed=0):
    rng = np.random.default_rng(seed)
    names = D.split_names(cond, split)
    les, nor, g_les, g_nor = [], [], [], []
    for n in names:
        g = D.labels_xyxy(cond, split, n)
        if len(g) and len(les) < limit_les:
            img = D.load_rgb(cond, split, n)
            for b in g[:2]:
                c = crop(img, b)
                if c is not None:
                    les.append(c)
                    g_les.append(n)
        elif len(g) == 0 and len(nor) < limit_norm:
            img = D.load_rgb(cond, split, n)
            S = 96
            if img.shape[0] > S and img.shape[1] > S:
                y, x = rng.integers(0, img.shape[0] - S), rng.integers(0, img.shape[1] - S)
                import cv2
                nor.append(cv2.resize(img[y:y + S, x:x + S], (224, 224),
                                      interpolation=cv2.INTER_AREA))
                g_nor.append(n)
        if len(les) >= limit_les and len(nor) >= limit_norm:
            break
    n = min(len(les), len(nor))
    return les[:n], nor[:n], g_les[:n], g_nor[:n]


def fisher(f1, f0):
    mu1, mu0 = f1.mean(0), f0.mean(0)
    s1 = np.trace(np.cov(f1, rowvar=False))
    s0 = np.trace(np.cov(f0, rowvar=False))
    return float(np.sum((mu1 - mu0) ** 2) / (s1 + s0 + 1e-9))


def probe(f1, f0, g1, g0):
    X = np.concatenate([f1, f0], 0)
    y = np.concatenate([np.ones(len(f1)), np.zeros(len(f0))])
    g = np.asarray(list(g1) + list(g0))
    assert len(X) == len(y) == len(g), (len(X), len(y), len(g))
    X = StandardScaler().fit_transform(X)
    aucs, f1s = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) > 1:
            aucs.append(roc_auc_score(y[te], p))
        f1s.append(f1_score(y[te], (p > 0.5).astype(int)))
    return float(np.mean(aucs)) if aucs else float("nan"), float(np.mean(f1s))


def cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    K = X @ X.T
    L = Y @ Y.T
    Kf, Lf = K.ravel(), L.ravel()
    return float((Kf @ Lf) / (np.linalg.norm(Kf) * np.linalg.norm(Lf) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--conds", default="O,S,L,X,H,E")
    ap.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--les", type=int, default=300)
    ap.add_argument("--norm", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(paths.OUT, "exp2_probe.json"))
    ap.add_argument("--weights", default="")
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(args.model, device, pretrained=not args.weights)
    if args.weights:
        model = load_local_weights(model, args.weights)

    results = {}
    feats = {}
    for c in [c for c in args.conds.split(",") if c]:
        les, nor, g_les, g_nor = gather(c, args.split, args.les, args.norm)
        if not les or not nor:
            print("skip", c, len(les), len(nor), flush=True)
            continue
        fl = extract(model, les, device)
        fn = extract(model, nor, device)
        auc, f1 = probe(fl, fn, g_les, g_nor)
        results[c] = {"fisher": fisher(fl, fn), "auroc": auc, "f1": f1,
                      "n_lesion": len(les), "n_normal": len(nor)}
        feats[c] = fl
        print(c, results[c], flush=True)
        json.dump(results, open(args.out, "w"), indent=2)

    ref = "S" if "S" in feats else list(feats)[0]
    for c, f in feats.items():
        if c != ref and len(f) == len(feats[ref]):
            results[c]["cka_vs_" + ref] = cka(f, feats[ref])
    json.dump(results, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
