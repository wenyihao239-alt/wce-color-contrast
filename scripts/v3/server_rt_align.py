"""RT-DETR input-alignment matrix on the server (seeds 2025 / 3407)."""
import json
import os
import sys

import numpy as np

ROOT = "/mnt/data2/wyh/wce"
os.environ["WCE_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "v3"))
from wce3 import data as D
from wce3.eval import evaluate_npz
from wce3.tta import apply_input_alignment, fit_input_alignment

from ultralytics import RTDETR

CONDS = ("O", "S", "L", "X", "H", "E")
SPLIT = "test"
WROOT = os.path.join(ROOT, "runs", "wave1_rtdetr")
OUT = os.path.join(ROOT, "v3_out")


def input_stats(cond, split, names, n=200, seed=0):
    from wce3.color import rgb_to_lab
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
    L, a, b = [], [], []
    for i in pick:
        lab = rgb_to_lab(D.load_rgb(cond, split, names[i]))
        L.append(lab[..., 0].ravel()[::97])
        a.append(lab[..., 1].ravel()[::97])
        b.append(lab[..., 2].ravel()[::97])
    return {k: np.concatenate(v) for k, v in zip(("L", "a", "b"), (L, a, b))}


def align_batch(ims, al):
    from wce3.color import lab_to_rgb, rgb_to_lab
    x = np.stack(ims).astype(np.float64)
    lab = rgb_to_lab(x)
    for j, k in enumerate(("L", "a", "b")):
        tq, sq = al[k]
        lab[..., j] = np.interp(lab[..., j], tq, sq)
    return np.clip(lab_to_rgb(lab, clip=True), 0, 255)


def main():
    model, seed, gpu = sys.argv[1], sys.argv[2], sys.argv[3]
    w = os.path.join(WROOT, f"{model}_s{seed}", "weights", "last.pt")
    if not os.path.exists(w):
        print("no weight", w, flush=True)
        return
    net = RTDETR(w)
    base = input_stats(model, "train", D.split_names(model, "train"))
    cache = {}
    for cond in CONDS:
        tag = f"rti{seed}_{model}_{cond}"
        js = os.path.join(OUT, "eval", f"{tag}.json")
        if os.path.exists(js):
            continue
        names = D.split_names(cond, SPLIT)
        if cond not in cache:
            cache[cond] = input_stats(cond, SPLIT, names)
        al = fit_input_alignment(base, cache[cond])
        rows = []
        for s in range(0, len(names), 8):
            chunk = names[s:s + 8]
            batch = align_batch([D.load_rgb(cond, SPLIT, n) for n in chunk], al)
            ims = [b[:, :, ::-1].copy() for b in batch]
            res = net.predict(ims, imgsz=640, conf=0.001, iou=0.6, max_det=300,
                              verbose=False, device="cuda:0")
            idx = 0
            for r in res:
                b = r.boxes
                if b is not None and len(b):
                    xyxy = b.xyxy.cpu().numpy()
                    cf = b.conf.cpu().numpy()
                    cl = b.cls.cpu().numpy()
                    for box, c_, k in zip(xyxy, cf, cl):
                        rows.append([s + idx, box[0], box[1], box[2], box[3], c_, k])
                idx += 1
        det = np.array(rows, float).reshape(-1, 7)
        npz = os.path.join(OUT, "dets", f"{tag}_{SPLIT}.npz")
        np.savez_compressed(npz, det=det, names=np.array(names), cond=cond,
                            split=SPLIT, weights=w)
        res = evaluate_npz(npz, split=SPLIT)
        json.dump(res, open(js, "w"), indent=2)
        print("done", tag, round(res["overall"]["map50"], 4), flush=True)


if __name__ == "__main__":
    main()
