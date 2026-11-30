"""Summarise strict evaluation JSONs into a per-condition / per-seed table."""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(paths.OUT, "eval", "wave1_*.json"))
    ap.add_argument("--out", default=os.path.join(paths.OUT, "eval", "summary.md"))
    args = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(args.glob)):
        d = json.load(open(p))
        o = d["overall"]
        tag = os.path.basename(p).replace("wave1_", "").replace(".json", "")
        cond = tag.split("_s")[0]
        seed = tag.split("_s")[1] if "_s" in tag else ""
        rows.append((cond, seed, o["map50"], o["map50_95"], o["fp_normal"], o["n_normal"],
                     o["precision"], o["recall"]))
    if not rows:
        print("no results"); return
    conds = sorted(set(r[0] for r in rows))
    lines = ["| cond | seeds | AP50 (mean ± sd) | AP50-95 | FP/normal | precision | recall |",
             "|---|---|---|---|---|---|---|"]
    for c in conds:
        rs = [r for r in rows if r[0] == c]
        ap = np.array([r[2] for r in rs], float)
        ap95 = np.array([r[3] for r in rs], float)
        fp = np.array([r[4] for r in rs], float) / np.array([r[5] for r in rs], float)
        pr = np.array([r[6] for r in rs], float)
        rc = np.array([r[7] for r in rs], float)
        lines.append(f"| {c} | {len(rs)} | {ap.mean():.3f} ± {ap.std(ddof=1) if len(rs)>1 else 0:.3f} "
                     f"| {ap95.mean():.3f} | {fp.mean():.4f} | {pr.mean():.3f} | {rc.mean():.3f} |")
    txt = "\n".join(lines) + "\n"
    open(args.out, "w").write(txt)
    print(txt)
    print("saved", args.out)


if __name__ == "__main__":
    main()
