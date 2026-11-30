import glob
import json
import os
import re
import sys

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3.eval import evaluate_npz

EVAL = os.path.join(LOCAL, "v3_out", "eval")
DETS = os.path.join(LOCAL, "v3_out", "dets")

for p in sorted(glob.glob(os.path.join(DETS, "rtx_*_*_test.npz"))):
    n = os.path.basename(p)[:-4]
    m = re.match(r"^rtx_([OSH])(3407|2025)_([OSLXHE])_test$", n)
    if not m:
        continue
    tag = n[: -len("_test")]
    out = os.path.join(EVAL, tag + ".json")
    if os.path.exists(out):
        continue
    res = evaluate_npz(p, split="test")
    json.dump(res, open(out, "w"), indent=2)
    print("done", tag, round(res["overall"]["map50"], 4), flush=True)
