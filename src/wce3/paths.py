"""Central paths for the WCE v3 experiments.

Every script reads WCE_ROOT so the same code runs on the Linux servers
(/mnt/data2/wyh/wce) and on the local Windows box (E:/wce).
"""
import os

ROOT = os.environ.get("WCE_ROOT", "/mnt/data2/wyh/wce").rstrip("/\\")
DATA = os.path.join(ROOT, "data", "v2")
YAML_DIR = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "v3_out")
YOLO_REPO = os.path.join(ROOT, "WCE2024", "Yolov5", "yolov5")
WEIGHTS = os.path.join(ROOT, "WCE2024", "Yolov5", "yolov5s.pt")
HYP = os.path.join(ROOT, "wce_experiment", "data", "hyps", "hyp.controlled.yaml")
MANIFEST = os.path.join(ROOT, "wce_experiment", "results", "manifest.csv")
CCM = os.path.join(ROOT, "wce_experiment", "results", "v2_audit", "ccm_v2.json")
LABELS = os.path.join(ROOT, "data", "labels")
RAW_SEEAI = os.path.join(
    ROOT, "data", "raw", "seeai_full", "SEE_AI_project_all_images",
    "SEE_AI_project_all_images",
)

CLASS_NAMES = [
    "angiodysplasia", "erosion", "stenosis", "lymphangiectasia",
    "lymph-follicle", "SMT", "polyp-like", "bleeding", "diverticulum",
    "erythema", "foreign-body", "vein",
]

for _p in (OUT,):
    os.makedirs(_p, exist_ok=True)
