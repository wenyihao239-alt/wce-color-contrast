"""Render a static CalibManifold_Aug training set.

Each training image samples one point of the physical manifold:
  lam ~ U(0,1), eta ~ U(0.3,1), plus a light 3x3 CCM perturbation in linear RGB.
Val/test reuse the calibrated S rendering so evaluation stays standard.
"""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.color import (linear_to_srgb, rgb_to_lab, srgb_to_linear)


def ccm(seed):
    rng = np.random.default_rng(seed)
    M = np.eye(3)
    M += np.diag(rng.normal(0, 0.04, 3))
    off = rng.normal(0, 0.02, (3, 3))
    np.fill_diagonal(off, 0)
    M += off
    M = M / M.sum(1, keepdims=True)
    return M.astype(np.float32)


def process(item):
    split, name, seed, dst = item
    rng = np.random.default_rng(seed)
    o = D.load_rgb("O", split, name) / 255.0
    s = D.load_rgb("S", split, name) / 255.0
    lam, eta = rng.uniform(0, 1), rng.uniform(0.3, 1.0)
    lab_o, lab_s = rgb_to_lab(o * 255), rgb_to_lab(s * 255)
    L = (1 - lam) * lab_o[..., 0] + lam * lab_s[..., 0]
    a = (1 - eta) * lab_o[..., 1] + eta * lab_s[..., 1]
    b = (1 - eta) * lab_o[..., 2] + eta * lab_s[..., 2]
    from wce3.color import lab_to_rgb
    rgb = lab_to_rgb(np.stack([L, a, b], -1), clip=True) / 255.0
    lin = srgb_to_linear(rgb * 255)
    lin = lin @ ccm(seed % 100000).T
    out = linear_to_srgb(np.clip(lin, 0, 1)) / 255.0
    p = os.path.join(dst, "images", split, name + ".png")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imwrite(p, (out * 255).round().astype(np.uint8)[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="CalibManifold_Aug")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    dst = os.path.join(paths.DATA, args.cond)

    for split in ("train", "val", "test"):
        names = D.split_names("O", split)
        if args.limit:
            names = names[:args.limit]
        lab_src = os.path.join(paths.DATA, "O", "labels", split)
        lab_dst = os.path.join(dst, "labels", split)
        os.makedirs(lab_dst, exist_ok=True)
        for f in os.listdir(lab_src):
            d = os.path.join(lab_dst, f)
            if not os.path.exists(d):
                try:
                    os.link(os.path.join(lab_src, f), d)
                except OSError:
                    shutil.copy2(os.path.join(lab_src, f), d)
        # val/test: copy the S rendering (standard evaluation condition)
        if split != "train":
            for n in names:
                src = D.image_path("S", split, n)
                p = os.path.join(dst, "images", split, n + ".png")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                shutil.copy2(src, p)
            print(split, len(names), "copied from S", flush=True)
            continue
        print(split, len(names), flush=True)
        items = [(split, n, i + 12345, dst) for i, n in enumerate(names)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, _ in enumerate(ex.map(process, items)):
                if i % 1000 == 0:
                    print(" ", i, flush=True)

    yaml = os.path.join(paths.YAML_DIR, f"yaml_v2_{args.cond}.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 12\nnames:\n")
        for c in paths.CLASS_NAMES:
            f.write(f"- {c}\n")
    flag = os.path.join(paths.ROOT, "data", "flags", args.cond + ".ready")
    os.makedirs(os.path.dirname(flag), exist_ok=True)
    open(flag, "w").close()
    print("done", yaml, flush=True)


if __name__ == "__main__":
    main()
