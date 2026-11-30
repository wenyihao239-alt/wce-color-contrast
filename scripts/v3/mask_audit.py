import sys

import numpy as np

sys.path.insert(0, "/mnt/data2/wyh/wce/v3")
from wce3 import data as D, paths
from wce3.ops import clean_weight

rows = []
names = D.split_names("O", "val")
count = 0
for n in names:
    g = D.labels_xyxy("O", "val", n)
    if len(g) == 0:
        continue
    o = D.load_rgb("O", "val", n)
    w = clean_weight(o)
    for b in g:
        x1, y1, x2, y2 = [int(round(v)) for v in b[1:5]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(575, x2), min(575, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        patch = w[y1:y2, x1:x2]
        rows.append(float((patch < 0.5).mean()))
    count += 1
    if count >= 300:
        break

rows = np.array(rows)
print("boxes", len(rows))
print("mean contaminated fraction of lesion box", round(float(rows.mean()), 4))
print("median", round(float(np.median(rows)), 4))
print("p90", round(float(np.percentile(rows, 90)), 4))
print("boxes with >10% masked", round(float((rows > 0.10).mean()), 4))
print("boxes with >30% masked", round(float((rows > 0.30).mean()), 4))
