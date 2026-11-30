"""Evaluate every Wave-1 checkpoint on the held-out test split."""
import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(paths.RUNS, "wave1"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    ckpts = sorted(glob.glob(os.path.join(args.runs, "*", "weights", "last.pt")))
    print("checkpoints", len(ckpts), flush=True)
    summary = {}
    out_json = os.path.join(paths.OUT, "eval", "wave1_summary.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    for w in ckpts:
        name = os.path.basename(os.path.dirname(os.path.dirname(w)))
        cond = name.split("_s")[0]
        out = os.path.join(paths.OUT, "eval", f"wave1_{name}.json")
        if os.path.exists(out):
            summary[name] = json.load(open(out))["overall"]
            continue
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "eval_condition.py"),
               "--weights", w, "--cond", cond, "--split", args.split,
               "--tag", f"wave1_{name}", "--device", args.device, "--out", out]
        subprocess.run(cmd, check=False)
        if os.path.exists(out):
            summary[name] = json.load(open(out))["overall"]
            json.dump(summary, open(out_json, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
