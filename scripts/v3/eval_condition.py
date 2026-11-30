"""Evaluate one trained checkpoint with the strict protocol."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import paths
from wce3.eval import evaluate_npz, infer_npz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = args.tag or f"{args.cond}_{os.path.basename(os.path.dirname(os.path.dirname(args.weights)))}"
    npz = os.path.join(paths.OUT, "dets", f"{tag}_{args.split}.npz")
    if not os.path.exists(npz):
        infer_npz(args.weights, args.cond, args.split, out=npz, batch=args.batch,
                  device=args.device, limit=args.limit)
    res = evaluate_npz(npz, split=args.split)
    res["weights"] = args.weights
    out = args.out or os.path.join(paths.OUT, "eval", f"{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    o = res["overall"]
    print(f"{tag} AP50={o['map50']:.3f} AP50-95={o['map50_95']:.3f} "
          f"FPnorm={o['fp_normal']}/{o['n_normal']} P={o['precision']:.3f} R={o['recall']:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
