"""Evaluate the three RT runs trained on 10.65 (L/E/X s2025)."""
import json
import os
import subprocess
import sys

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3.eval import evaluate_npz

ENV = dict(os.environ, WCE_ROOT=LOCAL, PYTHONPATH=os.path.join(LOCAL, "wce_v3"))
PY = sys.executable
WT = os.path.join(LOCAL, "rtdetr")
OUT = os.path.join(LOCAL, "v3_out")
HOST = "192.168.10.65"
RROOT = "/mnt/data2/wyh/wce"

for cond in ("L", "E", "X"):
    tag = f"{cond}_s2025"
    local_w = os.path.join(WT, f"{tag}_65.pt")
    if not os.path.exists(local_w):
        src = f"{HOST}:{RROOT}/runs/wave1_rtdetr/{tag}/weights/last.pt"
        r = subprocess.run(["scp", "-q", src, local_w])
        if r.returncode != 0:
            print("no weight", tag, flush=True)
            continue
    for split in ("test", "val"):
        js = os.path.join(OUT, "eval", f"rt_{tag}_{split}.json")
        if os.path.exists(js):
            continue
        npz = os.path.join(OUT, "dets", f"rt_{tag}_{split}.npz")
        if not os.path.exists(npz):
            cmd = [PY, os.path.join(LOCAL, "wce_v3", "scripts", "infer_rtdetr.py"),
                   "--weights", local_w, "--cond", cond, "--split", split,
                   "--tag", f"rt_{tag}", "--batch", "8", "--device", "cuda:0"]
            r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
            if r.returncode != 0:
                print("infer fail", tag, split, (r.stderr or "")[-200:], flush=True)
                continue
        res = evaluate_npz(npz, split=split)
        json.dump(res, open(js, "w"), indent=2)
        print("done", tag, split, round(res["overall"]["map50"], 4), flush=True)
