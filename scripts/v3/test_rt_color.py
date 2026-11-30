import os
import sys

import numpy as np

LOCAL = r"E:\wce"
os.environ.setdefault("WCE_ROOT", LOCAL)
sys.path.insert(0, os.path.join(LOCAL, "wce_v3"))
from wce3 import data as D

from ultralytics import RTDETR

w = sys.argv[1] if len(sys.argv) > 1 else os.path.join(LOCAL, "rtdetr",
                                                        "S_s42_1795846423.pt")
names = D.split_names("S", "val")[:60]
ims = [D.load_rgb("S", "val", n) for n in names]
imgs_bgr = [im[:, :, ::-1].copy() for im in ims]
model = RTDETR(w)
for label, batch in (("rgb", ims), ("bgr", imgs_bgr)):
    confs = []
    counts = 0
    for s in range(0, len(batch), 10):
        res = model.predict(batch[s:s + 10], imgsz=640, conf=0.001, iou=0.6,
                            max_det=300, verbose=False, device="cuda:0")
        for r in res:
            b = r.boxes
            if b is not None and len(b):
                c = b.conf.cpu().numpy()
                confs.append(float(c.max()))
                counts += int((c > 0.25).sum())
    confs = np.array(confs)
    print(label, "images", len(confs), "maxconf med", round(float(np.median(confs)), 3),
          "p90", round(float(np.percentile(confs, 90)), 3), "boxes>0.25", counts)
