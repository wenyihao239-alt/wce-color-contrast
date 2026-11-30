"""Local RT-DETR evaluation queue (dynamic): pull every finished RT run and evaluate it.

Runs strict low-threshold inference (infer_rtdetr.py) on test and val, then the
shared metric code (wce3.eval.evaluate_npz) so numbers are comparable to YOLOv5.
"""
import json
import os
import subprocess
import sys

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)

sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3.eval import evaluate_npz

WT = os.path.join(LOCAL, "rtdetr")
OUT = os.path.join(LOCAL, "v3_out")
ENV = dict(os.environ, WCE_ROOT=LOCAL, PYTHONPATH=os.path.join(LOCAL, "wce_v3"))
PY = sys.executable
REMOTE = "192.168.10.3"
RROOT = "/mnt/data2/wyh/wce"
os.makedirs(WT, exist_ok=True)
os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
os.makedirs(os.path.join(OUT, "dets"), exist_ok=True)


def remote_runs():
    cmd = f"ls -d {RROOT}/runs/wave1_rtdetr/*/train_done 2>/dev/null"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", REMOTE, cmd],
                       capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        name = line.strip().split("/")[-2]
        if name.endswith("_scratch") or name.endswith("_nan"):
            continue
        cond = name.rsplit("_s", 1)[0]
        out.append((cond, name))
    return out


def remote_mtime(tag):
    p = f"{RROOT}/runs/wave1_rtdetr/{tag}/weights/last.pt"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", REMOTE, f"stat -c %Y {p}"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "0"


def ensure_weight(tag):
    mt = remote_mtime(tag)
    local = os.path.join(WT, f"{tag}_{mt}.pt")
    if os.path.exists(local) and os.path.getsize(local) > 10_000_000:
        return local
    src = f"{REMOTE}:{RROOT}/runs/wave1_rtdetr/{tag}/weights/last.pt"
    r = subprocess.run(["scp", "-q", src, local])
    if r.returncode != 0 or os.path.getsize(local) < 10_000_000:
        return None
    return local


def run_one(cond, tag, split):
    js = os.path.join(OUT, "eval", f"rt_{tag}_{split}.json")
    if os.path.exists(js):
        return False
    npz = os.path.join(OUT, "dets", f"rt_{tag}_{split}.npz")
    if not os.path.exists(npz):
        w = ensure_weight(tag)
        if not w:
            print("no weight", tag, flush=True)
            return False
        cmd = [PY, os.path.join(LOCAL, "wce_v3", "scripts", "infer_rtdetr.py"),
               "--weights", w, "--cond", cond, "--split", split,
               "--tag", f"rt_{tag}", "--batch", "8", "--device", "cuda:0"]
        r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(npz):
            print("infer failed", tag, split, (r.stdout or "")[-300:],
                  (r.stderr or "")[-300:], flush=True)
            return False
    res = evaluate_npz(npz, split=split)
    res["weights"] = "rtdetr"
    json.dump(res, open(js, "w"), indent=2)
    print("evaluated", tag, split, round(res["overall"]["map50"], 4), flush=True)
    return True


def main():
    while True:
        jobs = remote_runs()
        # seed 42 first
        jobs.sort(key=lambda j: (0 if j[1].endswith("_s42") else 1, j[0]))
        did = False
        for cond, tag in jobs:
            for split in ("test", "val"):
                if run_one(cond, tag, split):
                    did = True
        if not did:
            import time
            time.sleep(180)


if __name__ == "__main__":
    main()
