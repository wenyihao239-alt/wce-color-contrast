"""RT-DETR cross-rendering matrix: each trained model scored on all renderings.

Produces the dual-architecture table (O/S/H trained, 6 renderings applied) using
the same strict metric code as YOLOv5 (rtx_<model><seed>_<cond>).
"""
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
CONDS = ("O", "S", "L", "X", "H", "E")


def pick(model, seed):
    pref = f"{model}_s{seed}_"
    cand = sorted(f for f in os.listdir(WT) if f.startswith(pref))
    return os.path.join(WT, cand[-1]) if cand else None


def main():
    for seed in ("42", "1024"):
        for model in ("O", "S", "H"):
            w = pick(model, seed)
            if not w:
                print("missing weight", model, seed, flush=True)
                continue
            for cond in CONDS:
                tag = f"rtx_{model}{seed}_{cond}"
                js = os.path.join(OUT, "eval", f"{tag}.json")
                if os.path.exists(js):
                    continue
                npz = os.path.join(OUT, "dets", f"{tag}_test.npz")
                if not os.path.exists(npz):
                    cmd = [PY, os.path.join(LOCAL, "wce_v3", "scripts", "infer_rtdetr.py"),
                           "--weights", w, "--cond", cond, "--split", "test",
                           "--tag", tag, "--batch", "8", "--device", "cuda:0"]
                    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
                    if r.returncode != 0 or not os.path.exists(npz):
                        print("infer fail", tag, (r.stderr or "")[-200:], flush=True)
                        continue
                res = evaluate_npz(npz, split="test")
                res["weights"] = f"rtdetr:{model}:s{seed}:{cond}"
                json.dump(res, open(js, "w"), indent=2)
                print("done", tag, round(res["overall"]["map50"], 4), flush=True)


if __name__ == "__main__":
    main()
