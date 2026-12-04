"""Target-sample-size sensitivity for input-side Lab quantile alignment."""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch

ROOT = r"E:\wce"
sys.path.insert(0, os.path.join(ROOT, "wce_v3", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)
import exp2b_global as E  # noqa: E402
from wce3 import data as D, paths  # noqa: E402
from models.experimental import attempt_load  # noqa: E402
from utils.general import non_max_suppression  # noqa: E402


def lab_stats(imgs, per_img=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = [[], [], []]
    for im in imgs:
        lab = cv2.cvtColor(im.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        for k in range(3):
            a = lab[..., k].ravel()
            if len(a) > per_img:
                a = rng.choice(a, per_img, replace=False)
            out[k].append(a.astype(np.float32))
    return [np.concatenate(v) for v in out]


def quantiles(samples, q=64):
    return [np.quantile(s, np.linspace(0, 1, q)).astype(np.float32) for s in samples]


def align_img(im, tq, sq, q=64):
    x = im.astype(np.float32) / 255.0
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2Lab)
    for k in range(3):
        lab[..., k] = np.interp(lab[..., k], tq[k], sq[k])
    out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


@torch.no_grad()
def infer(model, imgs, tq, sq, device, batch=24):
    dets = []
    for s in range(0, len(imgs), batch):
        chunk = [align_img(im, tq, sq) for im in imgs[s:s + batch]]
        x = torch.from_numpy(np.ascontiguousarray(
            np.stack(imgs).transpose(0, 3, 1, 2))).float().to(device) / 255.0
        pred = non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
        for d in pred:
            dets.append(np.zeros((0, 6)) if d is None or len(d) == 0
                        else d.float().cpu().numpy())
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="S:O,S:X,H:O")
    ap.add_argument("--ns", default="30,100,300,1000,2772")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda:0"
    rows = []
    for pair in args.pairs.split(","):
        src, tgt = pair.split(":")
        w = os.path.join(paths.ROOT, "runs", "wave1", f"{src}_s42", "weights", "last.pt")
        if not os.path.exists(w):
            w = os.path.join(paths.ROOT, "weights", f"{src}_s42.pt")
        model = attempt_load(w, device=device, fuse=False)
        model.eval()
        src_names = D.split_names(src, "train")
        rng = np.random.default_rng(0)
        idx = rng.choice(len(src_names), size=min(300, len(src_names)), replace=False)
        src_imgs = [D.load_rgb(src, "train", src_names[i]) for i in idx]
        sq = quantiles(lab_stats(src_imgs))
        names = D.split_names(tgt, "test")
        tgt_imgs = [D.load_rgb(tgt, "test", n) for n in names]
        base = E.score(E.infer(model, tgt, "test", names, batch=24), names, tgt, "test")
        print(pair, "baseline", round(base["map50"], 4), flush=True)
        rows.append({"model": src, "pair": pair, "n": 0, "draw": 0,
                     "ap50": round(base["map50"], 6)})
        for nstr in args.ns.split(","):
            n = min(int(nstr), len(names))
            draws = 1 if n == len(names) else args.draws
            for d in range(draws):
                r = np.random.default_rng(1000 + d)
                pick = r.choice(len(names), size=n, replace=False)
                sub = [tgt_imgs[i] for i in sorted(pick)]
                tq = quantiles(lab_stats(sub, seed=d))
                dets = infer(model, tgt_imgs, tq, sq, device, batch=24)
                sc = E.score(dets, names, tgt, "test")
                rows.append({"model": src, "pair": pair, "n": n, "draw": d,
                             "ap50": round(sc["map50"], 6)})
                print(pair, n, d, round(sc["map50"], 4), flush=True)
                with open(args.out, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["model", "pair", "n", "draw", "ap50"])
                    w.writeheader(); w.writerows(rows)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "pair", "n", "draw", "ap50"])
        w.writeheader(); w.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()
