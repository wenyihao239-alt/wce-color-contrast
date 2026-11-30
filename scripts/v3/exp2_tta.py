"""Exp 2: zero-retraining decoupling of photometric shift and information loss.

Runs frozen YOLOv5s detectors (trained on O and on S) over all rendered
conditions and measures AP50 / normal-frame FP under:
  tier1  no adaptation
  tier2a TTN  (BN statistics mixture, gamma sweep)
  tier2b AQR  (channel quantile recalibration, beta sweep)
  tier2c input-side inverse photometric alignment

The test images of one condition are cached in RAM (uint8) and reused by every
tier, which removes the disk I/O bottleneck of the original pass.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.eval import ap_from, match
from wce3.tta import (AQR, TTN, apply_input_alignment, collect_source_quantiles,
                      fit_input_alignment)

from models.experimental import attempt_load
from utils.general import non_max_suppression

MODELS = {"O": "runs/v2/O_s42/weights/last.pt", "S": "runs/v2/S_s42/weights/last.pt"}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def load_imgs(cond, split, names):
    return np.stack([D.load_rgb(cond, split, n) for n in names]).astype(np.uint8)


def infer(model, imgs, adapter=None, batch=32, device="cuda:0"):
    model.eval()
    dets = []
    n = len(imgs)
    with torch.no_grad():
        ctx = adapter if adapter is not None else _null()
        with ctx:
            for s in range(0, n, batch):
                x = torch.from_numpy(
                    np.ascontiguousarray(imgs[s:s + batch].transpose(0, 3, 1, 2))
                ).float().to(device) / 255.0
                pred = model(x)[0]
                pred = non_max_suppression(pred, 0.001, 0.6, max_det=300)
                for det in pred:
                    if det is None or len(det) == 0:
                        dets.append(np.zeros((0, 6)))
                    else:
                        dets.append(det.float().cpu().numpy())
    return dets


def score(dets, names, cond, split):
    gts = {n: D.labels_xyxy(cond, split, n) for n in names}
    npos = {c: int(sum((g[:, 0] == c).sum() for g in gts.values())) for c in range(12)}
    by_cls = {c: ([], []) for c in range(12)}
    for n, d in zip(names, dets):
        if len(d) == 0:
            continue
        tp, _ = match(d, gts[n], 0.5)
        for c in range(12):
            di = np.where(d[:, 5] == c)[0]
            by_cls[c][0].extend(d[di, 4].tolist())
            by_cls[c][1].extend(tp[di].tolist())
    aps = [ap_from(by_cls[c][0], by_cls[c][1], npos[c]) for c in range(12)]
    aps = [a for a in aps if a == a]
    fp_n = sum(int((d[:, 4] >= 0.24).sum()) for n, d in zip(names, dets) if len(gts[n]) == 0)
    n_norm = sum(1 for n in names if len(gts[n]) == 0)
    tp = fp = 0
    for n, d in zip(names, dets):
        if len(d) == 0:
            continue
        tpv, _ = match(d, gts[n], 0.5)
        hi = d[:, 4] >= 0.24
        tp += int(tpv[hi].sum())
        fp += int(hi.sum() - tpv[hi].sum())
    return {"map50": float(np.mean(aps)) if aps else float("nan"),
            "fp_normal": int(fp_n), "n_normal": int(n_norm),
            "tp": int(tp), "fp": int(fp),
            "precision": float(tp / max(tp + fp, 1))}


def input_stats(cond, split, names, n=400):
    from wce3.color import rgb_to_lab
    rng = np.random.default_rng(0)
    pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
    L, a, b = [], [], []
    for i in pick:
        lab = rgb_to_lab(D.load_rgb(cond, split, names[i]))
        L.append(lab[..., 0].ravel()[::97])
        a.append(lab[..., 1].ravel()[::97])
        b.append(lab[..., 2].ravel()[::97])
    return {k: np.concatenate(v) for k, v in zip(("L", "a", "b"), (L, a, b))}


class ImgLoader:
    def __init__(self, imgs, batch=32):
        self.imgs, self.batch = imgs, batch

    def __iter__(self):
        for s in range(0, len(self.imgs), self.batch):
            yield torch.from_numpy(
                np.ascontiguousarray(self.imgs[s:s + self.batch].transpose(0, 3, 1, 2))
            ).float() / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tiers", default="baseline,ttn,aqr,input")
    ap.add_argument("--conds", default="O,S,L,X,H,E")
    ap.add_argument("--models", default="O,S")
    ap.add_argument("--out", default=os.path.join(paths.OUT, "exp2_tta.json"))
    args = ap.parse_args()

    device = "cuda:0"
    tiers = [t for t in args.tiers.split(",") if t]
    conds = [c for c in args.conds.split(",") if c and os.path.isdir(os.path.join(paths.DATA, c))]
    names = {c: D.split_names(c, args.split) for c in conds}
    if args.limit:
        names = {c: v[:args.limit] for c, v in names.items()}

    results = {}
    for mkey in [m for m in args.models.split(",") if m]:
        wpath = os.path.join(paths.ROOT, MODELS[mkey])
        print("model", mkey, wpath, flush=True)
        model = attempt_load(wpath, device=device, fuse=False)
        model.eval()
        train_names = D.split_names(mkey, "train")

        src_q = None
        if "aqr" in tiers:
            print("collecting source quantiles", flush=True)
            n = min(192, len(train_names))
            src_q = collect_source_quantiles(model, ImgLoader(load_imgs(mkey, "train", train_names[:n])),
                                             device)
            print("quantile layers", sorted(src_q), flush=True)

        align_base = None
        if "input" in tiers:
            align_base = input_stats(mkey, "train", train_names)

        for c in conds:
            key = f"{mkey}|{c}"
            print("condition", key, flush=True)
            imgs = load_imgs(c, args.split, names[c])
            results[key] = {}
            if "baseline" in tiers:
                r = score(infer(model, imgs), names[c], c, args.split)
                results[key]["baseline"] = r
                print(key, "baseline", r, flush=True)
            if "ttn" in tiers:
                for g in (0.2, 0.5, 0.8, 1.0):
                    r = score(infer(model, imgs, TTN(model, g)), names[c], c, args.split)
                    results[key][f"ttn_{g}"] = r
                    print(key, "ttn", g, round(r["map50"], 3), r["fp_normal"], flush=True)
            if "aqr" in tiers:
                for b in (0.5, 0.8, 1.0):
                    r = score(infer(model, imgs, AQR(model, src_q, b)), names[c], c, args.split)
                    results[key][f"aqr_{b}"] = r
                    print(key, "aqr", b, round(r["map50"], 3), r["fp_normal"], flush=True)
            if "input" in tiers:
                al = fit_input_alignment(align_base, input_stats(c, args.split, names[c], n=200))
                aligned = np.stack([np.clip(apply_input_alignment(im.astype(np.float32), al), 0, 255)
                                    for im in imgs]).astype(np.uint8)
                r = score(infer(model, aligned), names[c], c, args.split)
                results[key]["input_align"] = r
                print(key, "input", round(r["map50"], 3), r["fp_normal"], flush=True)
                del aligned
            del imgs
            json.dump(results, open(args.out, "w"), indent=2)

        del model
        torch.cuda.empty_cache()

    json.dump(results, open(args.out, "w"), indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
