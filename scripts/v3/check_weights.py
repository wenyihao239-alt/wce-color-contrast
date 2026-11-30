"""Inventory + integrity check of trained checkpoints (last.pt)."""
import hashlib
import json
import os
import socket
import sys

import torch

sys.path.insert(0, "/mnt/data2/wyh/wce/WCE2024/Yolov5/yolov5")
ROOT = "/mnt/data2/wyh/wce/runs"
OUT = "/mnt/data2/wyh/wce/v3_out"
HOST = socket.gethostname()


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


rows = []
for tree in ("wave1", "wave1_rtdetr"):
    base = os.path.join(ROOT, tree)
    if not os.path.isdir(base):
        continue
    for run in sorted(os.listdir(base)):
        w = os.path.join(base, run, "weights", "last.pt")
        if not os.path.exists(w):
            continue
        done = os.path.exists(os.path.join(base, run, "train_done"))
        size = os.path.getsize(w)
        magic = open(w, "rb").read(4)
        status, detail = "ok", ""
        try:
            ck = torch.load(w, map_location="cpu", weights_only=False)
            if not isinstance(ck, dict):
                status, detail = "bad", "not a dict"
            else:
                m, e = ck.get("model"), ck.get("ema")
                if m is None and e is None:
                    status, detail = "bad", "model and ema are None"
        except Exception as ex:
            status, detail = "bad", str(ex)[:100]
        rows.append({"host": HOST, "tree": tree, "run": run, "path": w,
                     "size": size, "zip": magic[:2] == b"PK", "md5": md5(w),
                     "done": done, "status": status, "detail": detail})

out = os.path.join(OUT, f"weights_{HOST}.json")
json.dump(rows, open(out, "w"), indent=2)
print("host", HOST, "rows", len(rows), "bad", sum(r["status"] != "ok" for r in rows),
      "GB", round(sum(r["size"] for r in rows) / 1024**3, 2))
for r in rows:
    if r["status"] != "ok":
        print("BAD", r["run"], r["detail"])
