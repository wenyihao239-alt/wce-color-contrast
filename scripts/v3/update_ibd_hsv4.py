import json

p = r"E:\wce\v3_out\ibd_subgroup.json"
d = json.load(open(p, encoding="utf-8"))
vals = {"Angiodysplasia": 0.3935, "Erosion": 0.6490, "Bleeding": 0.4269, "Redness": 0.1904}
s = {k: d["yolo"][k]["S"]["ap50"] for k in vals}
for k, v in vals.items():
    d["yolo"][k]["HSV"]["ap50"] = v
    d["yolo"][k]["HSV"]["delta"] = v - s[k]
    d["yolo"][k]["HSV"]["n"] = 4
json.dump(d, open(p, "w", encoding="utf-8"), indent=2)
print("HSV 4-seed AP updated", {k: round(v, 4) for k, v in vals.items()})
print("Bleeding delta", round(vals["Bleeding"] - s["Bleeding"], 4))
