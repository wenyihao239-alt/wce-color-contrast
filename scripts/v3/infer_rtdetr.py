"""Strict low-threshold inference for ultralytics RT-DETR checkpoints.

Writes the same npz layout as wce3.eval.infer_npz so all metrics are shared.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths

from ultralytics import RTDETR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    names = D.split_names(args.cond, args.split)
    if args.limit:
        names = names[:args.limit]
    model = RTDETR(args.weights)
    rows = []
    for s in range(0, len(names), args.batch):
        chunk = names[s:s + args.batch]
        # ultralytics expects BGR numpy arrays; D.load_rgb returns RGB
        ims = [D.load_rgb(args.cond, args.split, n)[:, :, ::-1].copy() for n in chunk]
        res = model.predict(ims, imgsz=640, conf=args.conf, iou=args.iou,
                            max_det=args.max_det, verbose=False, device=args.device)[0:]
        # ultralytics may split batches; handle list of results
        idx = 0
        for r in res:
            b = r.boxes
            if b is not None and len(b):
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy()
                cls = b.cls.cpu().numpy()
                for box, c, k in zip(xyxy, conf, cls):
                    rows.append([s + idx, box[0], box[1], box[2], box[3], c, k])
            idx += 1
        if s % (args.batch * 10) == 0:
            print(s, "/", len(names), flush=True)
    det = np.array(rows, float).reshape(-1, 7)
    out = os.path.join(paths.OUT, "dets", f"{args.tag}_{args.split}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, det=det, names=np.array(names), cond=args.cond,
                        split=args.split, weights=args.weights,
                        conf=args.conf, iou=args.iou, max_det=args.max_det)
    print("saved", out, len(det))


if __name__ == "__main__":
    main()
