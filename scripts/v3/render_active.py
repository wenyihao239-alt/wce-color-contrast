"""Render H_v2_active / H_v2_active-nomask with the locked FLLF parameters."""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.ops import clean_weight, fov_mask

sys.path.insert(0, os.path.join(paths.ROOT, "v3", "scripts"))
import exp1_active as A


def save(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="H_v2_active")
    ap.add_argument("--nomask", action="store_true")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--params", default=os.path.join(paths.OUT, "active_candidate.json"))
    args = ap.parse_args()

    p = json.load(open(args.params))["params"]
    print("params", p, flush=True)
    A.DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
    dst = os.path.join(paths.DATA, args.cond)

    for split in [s for s in args.splits.split(",") if s]:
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
        print(split, len(names), flush=True)
        for i, n in enumerate(names):
            o = D.load_rgb("O", split, n) / 255.0
            s = D.load_rgb("S", split, n) / 255.0
            w = fov_mask(o * 255.0) if args.nomask else clean_weight(o * 255.0)
            ot = torch.as_tensor(o, device=A.DEV)[None].permute(0, 3, 1, 2)
            st = torch.as_tensor(s, device=A.DEV)[None].permute(0, 3, 1, 2)
            wt = torch.as_tensor(w, device=A.DEV)[None, None]
            with torch.no_grad():
                out = A.render(ot, st, wt, p["lam"], p["eta"], p["alpha"], p["sigma"])
            save(os.path.join(dst, "images", split, n + ".png"),
                 out[0].permute(1, 2, 0).cpu().numpy())
            if i % 1000 == 0:
                print(" ", i, flush=True)

    yaml = os.path.join(paths.YAML_DIR, f"yaml_v2_{args.cond}.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 12\nnames:\n")
        for c in paths.CLASS_NAMES:
            f.write(f"- {c}\n")
    print("done", yaml, flush=True)
    flag = os.path.join(paths.ROOT, "data", "flags", args.cond.replace("-", "_") + ".ready")
    os.makedirs(os.path.dirname(flag), exist_ok=True)
    open(flag, "w").close()
    print("flag", flag, flush=True)


if __name__ == "__main__":
    main()
