"""Render the CalibControl-WCE v2 conditions (H_v2 and the no-mask ablation)."""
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
from wce3.ops import clean_weight, render_calibcontrol


def load_ccm():
    j = json.load(open(paths.CCM))
    return np.array(j["M"]), np.array(j["b"])


def save(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.clip(np.round(rgb), 0, 255).astype(np.uint8)[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(paths.OUT, "exp1_hv2.json"))
    ap.add_argument("--cond", default="H_v2")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nomask", action="store_true")
    args = ap.parse_args()

    p = json.load(open(args.params))
    bp = p["best_params"]
    alphas = [bp.get(f"a{i}", 0.0) for i in range(4)]
    gain = bp.get("detail_gain", 1.6)
    r = int(bp.get("detail_r", 8))
    lam = bp.get("lam", 0.85)
    eta = bp.get("eta", 0.95)
    print("params", lam, eta, alphas, gain, r, flush=True)

    M, B = load_ccm()
    dst_root = os.path.join(paths.DATA, args.cond)

    def process(args_):
        split, name = args_
        o = D.load_rgb("O", split, name)
        c = o @ M.T + B
        if args.nomask:
            from wce3.ops import fov_mask
            w = fov_mask(o)
        else:
            w = clean_weight(o)
        out = render_calibcontrol(o, c, lam=lam, eta=eta, alphas=alphas,
                                  detail_gain=gain, detail_r=r, mask_weight=w)
        save(os.path.join(dst_root, "images", split, name + ".png"), out)
        if args.cond.endswith("nomask"):
            pass

    for split in [s for s in args.splits.split(",") if s]:
        names = D.split_names("O", split)
        if args.limit:
            names = names[:args.limit]
        # labels are identical across conditions: link once
        lab_src = os.path.join(paths.DATA, "O", "labels", split)
        lab_dst = os.path.join(dst_root, "labels", split)
        os.makedirs(lab_dst, exist_ok=True)
        for f in os.listdir(lab_src):
            d = os.path.join(lab_dst, f)
            if not os.path.exists(d):
                try:
                    os.link(os.path.join(lab_src, f), d)
                except OSError:
                    shutil.copy2(os.path.join(lab_src, f), d)
        print(split, len(names), flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, _ in enumerate(ex.map(lambda t: process((split, t)), names)):
                if i % 1000 == 0:
                    print(" ", i, flush=True)
    yaml = os.path.join(paths.YAML_DIR, f"yaml_v2_{args.cond}.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {dst_root}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 12\nnames:\n")
        for c in paths.CLASS_NAMES:
            f.write(f"- {c}\n")
    print("yaml", yaml)


if __name__ == "__main__":
    main()
