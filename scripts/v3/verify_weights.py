"""Verify the extracted weight package against the manifest and write MANIFEST.csv."""
import csv
import hashlib
import json
import os

RELEASE = r"E:\wce\weight_release"
rows = json.load(open(r"E:\wce\weight_manifest.json"))


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


ok = bad = 0
out = []
for r in rows:
    rel = r["path"].replace("/mnt/data2/wyh/wce/runs/", "")
    p = os.path.join(RELEASE, rel.replace("/", os.sep))
    if not os.path.exists(p):
        print("MISSING", rel)
        bad += 1
        continue
    m = md5(p)
    status = "ok" if m == r["md5"] else "MD5-MISMATCH"
    if status != "ok":
        print(status, rel)
        bad += 1
    else:
        ok += 1
    out.append({"path": rel, "size": os.path.getsize(p), "md5": m, "status": status})

with open(os.path.join(RELEASE, "MANIFEST.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["path", "size", "md5", "status"])
    w.writeheader()
    w.writerows(out)
print("verified ok", ok, "bad", bad)
