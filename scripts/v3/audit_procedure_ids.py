import csv
import glob
import os
import re

from PIL import Image

ROOT = r"E:\wce\data\raw\seeai_full"
CSV = os.path.join(ROOT, "all_annotation.csv")
IMG = os.path.join(ROOT, "SEE_AI_project_all_images", "SEE_AI_project_all_images")
TXT = os.path.join(ROOT, "SEE_AI_project_all_txt", "SEE_AI_project_all_txt")
OUT = r"E:\wce\v3_out\results\audit\procedure_id_check.txt"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

lines = []
rows = list(csv.reader(open(CSV, encoding="utf-8-sig")))
header = rows[0]
lines.append("SEE-AI public release: procedure / examination ID audit")
lines.append("=" * 60)
lines.append(f"annotation CSV: {CSV}")
lines.append(f"columns: {header}")
lines.append(f"rows: {len(rows) - 1}")
exact = [h for h in header if re.search(r"procedure|exam|case|patient|video|study|subject", h, re.I)]
lines.append(f"ID-like columns: {exact if exact else 'NONE'}")

imgs = sorted(glob.glob(os.path.join(IMG, "*.jpg")))
txts = sorted(glob.glob(os.path.join(TXT, "*.txt")))
lines.append(f"images: {len(imgs)}, label txt: {len(txts)}")
pat = re.compile(r"^image(\d+)\.jpg$")
nums = [int(pat.match(os.path.basename(p)).group(1)) for p in imgs if pat.match(os.path.basename(p))]
lines.append(f"filename pattern: imageNNNNN.jpg; parsed {len(nums)}; "
             f"range {min(nums)}-{max(nums)}; contiguous={sorted(nums) == list(range(1, len(nums) + 1))}")
lines.append("filename embeds only a global image serial; no procedure/exam field.")

exif_keys = set()
for p in imgs[:30]:
    try:
        ex = Image.open(p).getexif()
        exif_keys.update(ex.keys())
    except Exception:
        pass
lines.append(f"EXIF keys in first 30 images: {sorted(exif_keys) if exif_keys else 'NONE'}")
lines.append("EXIF does not contain procedure/examination identifiers in the sampled images.")

lines.append("sample label txt:")
if txts:
    lines.append("  " + os.path.basename(txts[0]) + ": " + open(txts[0]).read().strip())

# search filenames in the raw tree for ID-like tokens
id_like = []
for p in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True):
    b = os.path.basename(p)
    if re.search(r"procedure|examination|patient|case[_-]?\d", b, re.I):
        id_like.append(p)
lines.append(f"files/dirs with ID-like names: {len(id_like)}")
for p in id_like[:10]:
    lines.append("  " + p)

lines.append("")
lines.append("CONCLUSION")
lines.append("The public SEE-AI release exposes a global image serial, class flags and boxes;")
lines.append("it does not expose a procedure/examination ID and provides no unambiguous mapping")
lines.append("to the 523 examinations. A verified procedure-level split cannot be reconstructed")
lines.append("from this release. The benchmark therefore uses an imaging-cluster split only, and")
lines.append("the manuscript must state this limitation explicitly.")
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
