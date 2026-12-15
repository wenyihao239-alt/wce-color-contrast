"""Target-sample-size sensitivity for input-side Lab quantile alignment.

The alignment protocol is identical to the Table 3/4 ablation:
  * CIE Lab conversion via wce3.color (sRGB -> XYZ -> Lab, D65)
  * 64 quantiles per channel (Q=64)
  * source reference buffer of N_ref=300 training frames
  * 4,000 sampled pixels per channel per frame
  * YOLOv5s seed-42 last.pt weights, strict test AP50
Only the number of unlabeled target frames used to estimate the target
quantiles changes.  AP50 is always evaluated on the full 2,772-frame test set.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.environ.get("WCE_ROOT", r"E:\wce")
sys.path.insert(0, os.path.join(ROOT, "wce_v3", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "wce_v3"))
os.environ.setdefault("WCE_ROOT", ROOT)

import exp2b_global as E  # noqa: E402
import lab_tta_ablation as L  # noqa: E402
from wce3 import data as D, paths  # noqa: E402
from models.experimental import attempt_load  # noqa: E402

DEFAULT_NS = "30,100,300,1000,2772"


@torch.no_grad()
def infer_preloaded(model, imgs, al, device, batch=16):
    """Apply one fixed Lab quantile map to preloaded frames and run NMS."""
    dets = []
    for s in range(0, len(imgs), batch):
        chunk = imgs[s:s + batch]
        aligned = np.stack([L.align([im], "lab", al)[0] for im in chunk])
        x = torch.from_numpy(np.ascontiguousarray(
            aligned.transpose(0, 3, 1, 2))).float().to(device) / 255.0
        pred = L.non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
        for det in pred:
            dets.append(np.zeros((0, 6)) if det is None or len(det) == 0
                        else det.float().cpu().numpy())
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="S:O,S:X,H:O")
    ap.add_argument("--ns", default=DEFAULT_NS)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--q", default="64")
    ap.add_argument("--nref", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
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
        idx = rng.choice(len(src_names), size=min(args.nref, len(src_names)), replace=False)
        ref_names = [src_names[i] for i in idx]
        src_s = L.channel_samples(ref_names, src, "train", "lab")

        names = D.split_names(tgt, "test")
        imgs = [D.load_rgb(tgt, "test", n) for n in names]
        base = E.score(E.infer(model, tgt, "test", names, batch=32), names, tgt, "test")
        print(pair, "baseline", round(base["map50"], 4), flush=True)
        rows.append({"model": src, "pair": pair, "n": 0, "draw": 0,
                     "ap50": round(base["map50"], 6)})

        for nstr in args.ns.split(","):
            n = min(int(nstr), len(names))
            draws = 1 if n == len(names) else args.draws
            for d in range(draws):
                r = np.random.default_rng(1000 + d)
                pick = r.choice(len(names), size=n, replace=False)
                pick = np.sort(pick)
                sub_names = [names[i] for i in pick]
                tgt_s = L.channel_samples(sub_names, tgt, "test", "lab")
                al = L.fit(src_s, tgt_s, args.q)
                dets = infer_preloaded(model, imgs, al, device, args.batch)
                sc = E.score(dets, names, tgt, "test")
                rows.append({"model": src, "pair": pair, "n": n, "draw": d,
                             "ap50": round(sc["map50"], 6)})
                print(pair, n, d, round(sc["map50"], 4), flush=True)
                with open(args.out, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["model", "pair", "n", "draw", "ap50"])
                    w.writeheader()
                    w.writerows(rows)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "pair", "n", "draw", "ap50"])
        w.writeheader()
        w.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()
