"""RT-DETR input-side photometric alignment (Exp2B 'input' mode, RT version).

For each RT model and each target rendering, map the target Lab quantiles back
to the model's training-domain quantiles, then run the strict inference and the
shared metric code.  Tag: rti_<model>_<cond>.
"""
import json
import os
import sys

import numpy as np

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3 import data as D, paths
from wce3.eval import evaluate_npz
from wce3.tta import apply_input_alignment, fit_input_alignment

from ultralytics import RTDETR

WT = os.path.join(LOCAL, "rtdetr")
OUT = os.path.join(LOCAL, "v3_out")
CONDS = ("O", "S", "L", "X", "H", "E")
SPLIT = "test"


SEED = sys.argv[1] if len(sys.argv) > 1 else "42"


def pick(model):
    cand = sorted(f for f in os.listdir(WT) if f.startswith(f"{model}_s{SEED}_"))
    return os.path.join(WT, cand[-1]) if cand else None


def input_stats(cond, split, names, n=200, seed=0):
    from wce3.color import rgb_to_lab
    rng = np.random.default_rng(seed)
    pickidx = rng.choice(len(names), size=min(n, len(names)), replace=False)
    L, a, b = [], [], []
    for i in pickidx:
        lab = rgb_to_lab(D.load_rgb(cond, split, names[i]))
        L.append(lab[..., 0].ravel()[::97])
        a.append(lab[..., 1].ravel()[::97])
        b.append(lab[..., 2].ravel()[::97])
    return {k: np.concatenate(v) for k, v in zip(("L", "a", "b"), (L, a, b))}


def main():
    stats_cache = {}
    for model in ("O", "S", "H"):
        w = pick(model)
        if not w:
            continue
        net = RTDETR(w)
        src_names = D.split_names(model, "train")
        base = input_stats(model, "train", src_names)
        for cond in CONDS:
            tag = f"rti{'' if SEED == '42' else SEED}_{model}_{cond}"
            js = os.path.join(OUT, "eval", f"{tag}.json")
            if os.path.exists(js):
                continue
            names = D.split_names(cond, SPLIT)
            if cond not in stats_cache:
                stats_cache[cond] = input_stats(cond, SPLIT, names)
            al = fit_input_alignment(base, stats_cache[cond])
            rows = []
            for s in range(0, len(names), 8):
                chunk = names[s:s + 8]
                ims = [apply_input_alignment(D.load_rgb(cond, SPLIT, n), al)[:, :, ::-1].copy()
                       for n in chunk]
                res = net.predict(ims, imgsz=640, conf=0.001, iou=0.6, max_det=300,
                                  verbose=False, device="cuda:0")
                idx = 0
                for r in res:
                    b = r.boxes
                    if b is not None and len(b):
                        xyxy = b.xyxy.cpu().numpy()
                        conf = b.conf.cpu().numpy()
                        cls = b.cls.cpu().numpy()
                        for box, cf, k in zip(xyxy, conf, cls):
                            rows.append([s + idx, box[0], box[1], box[2], box[3], cf, k])
                    idx += 1
            det = np.array(rows, float).reshape(-1, 7)
            npz = os.path.join(OUT, "dets", f"{tag}_{SPLIT}.npz")
            os.makedirs(os.path.dirname(npz), exist_ok=True)
            np.savez_compressed(npz, det=det, names=np.array(names), cond=cond,
                                split=SPLIT, weights=w)
            res = evaluate_npz(npz, split=SPLIT)
            json.dump(res, open(js, "w"), indent=2)
            print("done", tag, round(res["overall"]["map50"], 4), flush=True)
        del net


if __name__ == "__main__":
    main()
