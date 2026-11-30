"""Strict detector evaluation: low-threshold inference cached to npz, then
AP / AP50-95 / FROC / per-image false positives / cluster bootstrap.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

from . import data as D
from . import paths

if paths.YOLO_REPO not in sys.path:
    sys.path.insert(0, paths.YOLO_REPO)

from models.experimental import attempt_load  # noqa: E402
from utils.general import non_max_suppression  # noqa: E402


def load_model(weights, device="cuda:0", fp16=False):
    model = attempt_load(weights, device=device)
    model.eval()
    if fp16:
        model.half()
    return model


def _prepare(imgs, device, half):
    x = np.stack([im.astype(np.float32) / 255.0 for im in imgs])
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(device)
    return x.half() if half else x


def infer_npz(weights, cond, split="test", out=None, batch=16, device="cuda:0",
              conf=0.001, iou=0.6, max_det=300, fp16=True, limit=0):
    """Run low-threshold inference and cache detections for offline analysis."""
    names = D.split_names(cond, split)
    if limit:
        names = names[:limit]
    model = load_model(weights, device=device, fp16=fp16)
    half = fp16
    rows = []
    with torch.no_grad():
        for s in range(0, len(names), batch):
            chunk = names[s:s + batch]
            imgs = [D.load_rgb(cond, split, n) for n in chunk]
            x = _prepare(imgs, device, half)
            pred = model(x)[0]
            pred = non_max_suppression(pred, conf, iou, max_det=max_det)
            for name, det in zip(chunk, pred):
                if det is None or len(det) == 0:
                    continue
                d = det.float().cpu().numpy()
                d[:, :4] = d[:, :4].clip(0, 575)
                for box in d:
                    rows.append([s + chunk.index(name), box[0], box[1], box[2], box[3],
                                 box[4], box[5]])
            if s % (batch * 20) == 0:
                print(f"  {s}/{len(names)}", flush=True)
    det = np.array(rows, float).reshape(-1, 7)
    out = out or os.path.join(paths.OUT, "dets",
                              f"{os.path.basename(os.path.dirname(os.path.dirname(weights)))}_"
                              f"{cond}_{split}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, det=det, names=np.array(names), cond=cond, split=split,
                        weights=weights, conf=conf, iou=iou, max_det=max_det)
    print("saved", out, "dets", len(det), flush=True)
    return out


# ---------------------------------------------------------------- metrics
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match(dets, gts, iou_thr):
    tp = np.zeros(len(dets), bool)
    mg = -np.ones(len(dets), int)
    for c in range(12):
        di = np.where(dets[:, 5] == c)[0]
        gi = np.where(gts[:, 0] == c)[0]
        if len(di) == 0 or len(gi) == 0:
            continue
        order = di[np.argsort(-dets[di, 4])]
        ious = iou_matrix(dets[order, :4], gts[gi, 1:5])
        used = np.zeros(len(gi), bool)
        for k, idx in enumerate(order):
            if used.all():
                break
            j = int(np.argmax(np.where(used, -1, ious[k])))
            if ious[k, j] >= iou_thr:
                used[j] = True
                tp[idx] = True
                mg[idx] = gi[j]
    return tp, mg


def ap_from(confs, tps, npos, npoints=101):
    if npos == 0:
        return float("nan")
    if len(confs) == 0:
        return 0.0
    order = np.argsort(-np.asarray(confs))
    tps = np.asarray(tps, bool)[order]
    ctp, cfp = np.cumsum(tps), np.cumsum(~tps)
    rec, prec = ctp / npos, ctp / (ctp + cfp + 1e-9)
    return float(np.interp(np.linspace(0, 1, npoints), rec, prec).mean())


def _per_image(det, names, gts, iou_thr=0.5):
    """Returns per-image FP at every detection score (cumulative), and tp flags."""
    out = {}
    for i, n in enumerate(names):
        d = det[det[:, 0] == i] if len(det) else det.reshape(0, 7)
        g = gts[n]
        tp, _ = match(d[:, 1:7], g, iou_thr) if len(d) else (np.zeros(0, bool), None)
        out[n] = {"det": d, "gt": g, "tp": tp}
    return out


def evaluate_npz(npz_path, split="test", conf_work=0.24, iou_thr=0.5, tags=None):
    z = np.load(npz_path, allow_pickle=True)
    det, names = z["det"], [str(x) for x in z["names"]]
    cond = str(z["cond"])
    gts = {n: D.labels_xyxy(cond, split, n) for n in names}
    npos = {c: int(sum((g[:, 0] == c).sum() for g in gts.values())) for c in range(12)}
    per = _per_image(det, names, gts, iou_thr)

    # AP per class, thresholds 0.5:0.95
    ious = np.arange(0.5, 1.0, 0.05)
    ap_by_iou = {float(i): {c: ([], []) for c in range(12)} for i in ious}
    for n in names:
        d, g = per[n]["det"], per[n]["gt"]
        if len(d) == 0:
            continue
        for iou in ious:
            tp, _ = match(d[:, 1:7], g, float(iou))
            for c in range(12):
                di = np.where(d[:, 6] == c)[0]
                ap_by_iou[float(iou)][c][0].extend(d[di, 5].tolist())
                ap_by_iou[float(iou)][c][1].extend(tp[di].tolist())

    classes = {}
    for c, cname in enumerate(paths.CLASS_NAMES):
        aps = {iou: ap_from(ap_by_iou[iou][c][0], ap_by_iou[iou][c][1], npos[c])
               for iou in ap_by_iou}
        classes[cname] = {
            "gt": npos[c],
            "ap50": aps[0.5],
            "ap50_95": float(np.nanmean(list(aps.values()))),
        }

    # working-point totals and per-image FP
    fp_img, tp_tot, fp_tot, fn_tot = {}, 0, 0, 0
    for n in names:
        d, tp = per[n]["det"], per[n]["tp"]
        hi = d[:, 5] >= conf_work
        tpw = int(tp[hi].sum())
        fp = int(hi.sum() - tpw)
        fp_img[n] = fp
        tp_tot += tpw
        fp_tot += fp
        fn_tot += int(len(per[n]["gt"]) - tpw)

    # FROC over thresholds (sensitivity vs FP / normal image)
    normal = [n for n in names if len(per[n]["gt"]) == 0]
    all_scores = np.concatenate([per[n]["det"][:, 5] for n in names]) if len(det) else np.array([0.0])
    thrs = np.unique(np.quantile(all_scores, np.linspace(0, 1, 200)))
    froc = []
    for t in thrs:
        tp_s = fp_n = 0
        for n in names:
            d, tp = per[n]["det"], per[n]["tp"]
            hi = d[:, 5] >= t
            tp_s += int(tp[hi].sum())
            if len(per[n]["gt"]) == 0:
                fp_n += int(hi.sum())
        froc.append([float(t), tp_s / max(sum(npos.values()), 1),
                     fp_n / max(len(normal), 1)])

    aps50 = [v["ap50"] for v in classes.values() if v["ap50"] == v["ap50"]]
    overall = {
        "tp": tp_tot, "fp": fp_tot, "fn": fn_tot,
        "precision": tp_tot / max(tp_tot + fp_tot, 1),
        "recall": tp_tot / max(tp_tot + fn_tot, 1),
        "f1": 2 * tp_tot / max(2 * tp_tot + fp_tot + fn_tot, 1),
        "map50": float(np.mean(aps50)) if aps50 else float("nan"),
        "map50_95": float(np.nanmean([v["ap50_95"] for v in classes.values()])),
        "fp_normal": int(sum(fp_img[n] for n in normal)),
        "n_normal": len(normal),
        "fp_abnormal": int(sum(fp_img[n] for n in names if n not in set(normal))),
        "n_abnormal": len(names) - len(normal),
        "fp_per_normal_image": float(sum(fp_img[n] for n in normal) / max(len(normal), 1)),
    }
    return {"cond": cond, "split": split, "conf_work": conf_work,
            "overall": overall, "classes": classes, "froc": froc,
            "per_image_fp": fp_img}


def cluster_bootstrap(npz_a, npz_b, clusters, metric="map50", B=5000, seed=0):
    """Paired cluster bootstrap of the difference between two cached runs."""
    rng = np.random.default_rng(seed)
    ea = evaluate_npz(npz_a)
    eb = evaluate_npz(npz_b)
    names = sorted(ea["per_image_fp"])
    uniq = sorted(set(clusters[n] for n in names))
    diffs = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        sub = [n for n in names if clusters[n] in set(pick)]
        # fast proxy: AP recomputation on the subset is expensive; use FP difference only
        fa = sum(ea["per_image_fp"][n] for n in sub)
        fb = sum(eb["per_image_fp"][n] for n in sub)
        diffs.append(fb - fa)
    diffs = np.array(diffs)
    return {"delta_fp_mean": float(diffs.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
