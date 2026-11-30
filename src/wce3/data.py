"""Dataset access for the SEE-AI common-source conditions."""
import csv
import os

import cv2
import numpy as np

from . import paths


def read_manifest(path=None):
    path = path or paths.MANIFEST
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["name"]] = {
                "split": r["split"],
                "cluster": int(r.get("cluster") or 0),
                "n_boxes": int(r.get("n_boxes") or 0),
                "source": r.get("source", ""),
            }
    return rows


def _split_dirs(cond, split):
    """Support both layouts: <cond>/images/<split> and <cond>/<split>."""
    a = os.path.join(paths.DATA, cond, "images", split)
    if os.path.isdir(a):
        return a
    return os.path.join(paths.DATA, cond, split)


def split_names(cond, split):
    d = _split_dirs(cond, split)
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d)
                  if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg"))


def image_path(cond, split, name):
    d = _split_dirs(cond, split)
    for ext in (".png", ".jpg"):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError((cond, split, name))


def load_rgb(cond, split, name):
    p = image_path(cond, split, name)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return im[:, :, ::-1].astype(np.float32)


def read_labels(cond, split, name):
    """Labels may live beside images or in a shared LABELS root."""
    candidates = [
        os.path.join(paths.DATA, cond, "labels", split, name + ".txt"),
        os.path.join(paths.LABELS, cond, split, name + ".txt"),
        os.path.join(paths.DATA, "O", "labels", split, name + ".txt"),
        os.path.join(paths.LABELS, "O", split, name + ".txt"),
    ]
    p = next((c for c in candidates if os.path.exists(c)), None)
    out = []
    if p:
        for line in open(p):
            q = line.split()
            if len(q) == 5:
                out.append([int(q[0]), *map(float, q[1:])])
    return np.array(out, float).reshape(-1, 5)


def labels_xyxy(cond, split, name, size=576):
    lab = read_labels(cond, split, name)
    if len(lab) == 0:
        return np.zeros((0, 5))
    c = lab[:, 0]
    cx, cy, w, h = lab[:, 1] * size, lab[:, 2] * size, lab[:, 3] * size, lab[:, 4] * size
    return np.stack([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def stats():
    m = read_manifest()
    from collections import Counter
    return Counter((v["split"], v["n_boxes"] > 0) for v in m.values())
