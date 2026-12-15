"""Input-side quantile alignment ablation: colour space, Lab channels, Q, N_ref."""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exp2b_global as E
from wce3 import data as D, paths
from wce3.color import lab_to_rgb, rgb_to_lab
from models.experimental import attempt_load
from utils.general import non_max_suppression


def quant(x, q):
    n = 1024 if q == "full" else int(q)
    return np.quantile(np.asarray(x, dtype=np.float64), np.linspace(0, 1, n))


def channel_samples(names, cond, split, space, per_img=4000, seed=0):
    rng = np.random.default_rng(seed)
    out = [[], [], []]
    for n in names:
        im = D.load_rgb(cond, split, n)
        if space == "hsv":
            hsv = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float64)
            arrs = [hsv[..., 0], hsv[..., 1], hsv[..., 2]]
        elif space == "lab":
            lab = rgb_to_lab(im)
            arrs = [lab[..., 0], lab[..., 1], lab[..., 2]]
        else:
            arrs = [im[..., 0], im[..., 1], im[..., 2]]
        for k in range(3):
            a = arrs[k].ravel()
            if len(a) > per_img:
                a = rng.choice(a, per_img, replace=False)
            out[k].append(a)
    return {k: np.concatenate(v) for k, v in zip(("0", "1", "2"), out)}


def fit(src, tgt, q):
    return {k: (quant(tgt[k], q), quant(src[k], q)) for k in ("0", "1", "2")}


def align(imgs, space, al, channels=(0, 1, 2)):
    x = np.stack(imgs).astype(np.float64)
    if space == "hsv":
        hsv = np.stack([cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2HSV)
                        for im in x]).astype(np.float64)
        for k in channels:
            hsv[..., k] = np.interp(hsv[..., k], al[str(k)][0], al[str(k)][1])
        return np.stack([cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2RGB) for h in hsv])
    if space == "lab":
        lab = rgb_to_lab(x)
        for k in channels:
            lab[..., k] = np.interp(lab[..., k], al[str(k)][0], al[str(k)][1])
        return np.clip(lab_to_rgb(lab, clip=True), 0, 255)
    for k in channels:
        x[..., k] = np.interp(x[..., k], al[str(k)][0], al[str(k)][1])
    return np.clip(x, 0, 255)


def infer_stream(model, cond, split, names, space, al, chans, device, batch=8):
    dets = []
    with torch.no_grad():
        for s0 in range(0, len(names), batch):
            chunk = names[s0:s0 + batch]
            imgs = [align([D.load_rgb(cond, split, n)], space, al, chans)[0] for n in chunk]
            x = torch.from_numpy(np.ascontiguousarray(
                np.stack(imgs).transpose(0, 3, 1, 2))).float().to(device) / 255.0
            pred = non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
            for det in pred:
                dets.append(np.zeros((0, 6)) if det is None or len(det) == 0
                            else det.float().cpu().numpy())
    return dets


def infer_aligned(model, imgs, device, batch=8):
    dets = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            chunk = imgs[s:s + batch]
            x = torch.from_numpy(np.ascontiguousarray(
                np.stack(chunk).transpose(0, 3, 1, 2))).float().to(device) / 255.0
            pred = non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
            for det in pred:
                dets.append(np.zeros((0, 6)) if det is None or len(det) == 0
                            else det.float().cpu().numpy())
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", default="S:S,S:O,S:X,H:H,H:O,H:E")
    ap.add_argument("--spaces", default="rgb,hsv,lab")
    ap.add_argument("--channels", default="full")
    ap.add_argument("--q", default="64")
    ap.add_argument("--nref", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda:0"
    w = os.path.join(paths.ROOT, "runs", "wave1", f"{args.model}_s42", "weights", "last.pt")
    model = attempt_load(w, device=device, fuse=False)
    model.eval()
    src_names = D.split_names(args.model, "train")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(src_names), size=min(args.nref, len(src_names)), replace=False)
    ref_names = [src_names[i] for i in idx]

    rows = []
    for pair in args.pairs.split(","):
        src, tgt = pair.split(":")
        names = D.split_names(tgt, "test")
        if args.limit:
            names = names[:args.limit]
        t0 = time.time()
        base = E.score(E.infer(model, tgt, "test", names, batch=8), names, tgt, "test")
        base_ms = (time.time() - t0) * 1000 / len(names)
        rows.append(dict(model=args.model, pair=pair, space="none", channels="full",
                         q="0", nref=0, ap50=round(base["map50"], 6),
                         delta=0.0, ms_per_img=round(base_ms, 3), n=len(names)))
        for space in args.spaces.split(","):
            src_s = channel_samples(ref_names, src, "train", space)
            tgt_s = channel_samples(names, tgt, "test", space)
            for chname, chans in (("full", (0, 1, 2)), ("L", (0,)), ("ab", (1, 2))):
                if chname != "full" and space != "lab":
                    continue
                if space != "lab" and chname != "full":
                    continue
                try:
                    al = fit(src_s, tgt_s, args.q)
                    t0 = time.time()
                    dets = infer_stream(model, tgt, "test", names, space, al, chans, device)
                    ms = (time.time() - t0) * 1000 / len(names)
                    sc = E.score(dets, names, tgt, "test")
                    rows.append(dict(model=args.model, pair=pair, space=space, channels=chname,
                                     q=args.q, nref=args.nref, ap50=round(sc["map50"], 6),
                                     delta=round(sc["map50"] - base["map50"], 6),
                                     ms_per_img=round(ms, 3), n=len(names)))
                    print(pair, space, chname, round(sc["map50"], 4), flush=True)
                except Exception as ex:
                    print("FAIL", pair, space, chname, str(ex)[:120], flush=True)
                with open(args.out, "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    wr.writeheader()
                    wr.writerows(rows)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()
