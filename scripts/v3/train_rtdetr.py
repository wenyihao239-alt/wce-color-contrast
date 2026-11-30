"""Train RT-DETR-L (transformer, LayerNorm, NMS-free) as the heterogeneous
second architecture.  Uses ultralytics with photometric augmentation disabled.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import paths

from ultralytics import RTDETR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=72)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--weights", default=os.path.join(paths.ROOT, "weights", "rtdetr-l.pt"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--amp", default="1")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init-npz", default="")
    args = ap.parse_args()
    if args.init_npz:
        args.weights = "rtdetr-l.yaml"

    name = args.name or f"{args.cond}_s{args.seed}"
    data = os.path.join(paths.YAML_DIR, f"yaml_v2_{args.cond}.yaml")
    model = RTDETR(args.weights)
    pretrained = args.weights.endswith(".pt")
    if args.init_npz:
        import numpy as np
        import torch
        print("loading state dict", args.init_npz, flush=True)
        if args.init_npz.endswith(".pkl"):
            import pickle
            sd = pickle.load(open(args.init_npz, "rb"))
        else:
            sd = dict(np.load(args.init_npz, allow_pickle=True))
        target = model.model.state_dict()
        keep = {k: torch.from_numpy(v) for k, v in sd.items()
                if k in target and tuple(target[k].shape) == tuple(v.shape)}
        missing, unexpected = model.model.load_state_dict(keep, strict=False)
        print(f"init: loaded {len(keep)}/{len(sd)}, missing {len(missing)}, unexpected {len(unexpected)}", flush=True)
    model.train(
        data=data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        device=args.gpu, workers=args.workers, seed=args.seed, patience=100000,
        project=os.path.join(paths.RUNS, "wave1_rtdetr"), name=name, exist_ok=True,
        optimizer="AdamW", lr0=args.lr, weight_decay=1e-4, cos_lr=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        degrees=0.0, shear=0.0, perspective=0.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.5, amp=(args.amp == "1"), plots=False, val=not args.no_val, save_period=10,
        pretrained=True, verbose=True,
    )
    print("done", name)


if __name__ == "__main__":
    main()
