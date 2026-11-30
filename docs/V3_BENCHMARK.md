# V3 controlled benchmark (post-RP experiments)

This directory documents the V3 experiment stream that followed the research plan:
rendering was treated as a controlled variable and separated from train/deploy
domain mismatch.

## Reports

| File | Language | Content |
|---|---|---|
| `EXPERIMENT_REPORT_CN.md` | Chinese | consolidated experiments after the RP (10 sections, E1–E8, ablations A–F) |
| `EXPERIMENT_REPORT_EN.md` | English | same document, English |
| `REPORT_CN.md` | Chinese | technical report (14 sections) |
| `REPORT_EN.md` | English | technical report, English |

All reports embed the figures in `../figures/fig1–fig10`.

## Code layout

```
src/wce3/
  paths.py   ROOT-relative paths (WCE_ROOT env var)
  color.py   sRGB / CIELAB / CIEDE2000 / CAM16-UCS
  ops.py     CalibControl-WCE v2: tone curve, FLLF detail, soft masks, masked release
  data.py    SEE-AI condition access, labels, manifest, cluster splits
  eval.py    low-threshold detection cache + AP / FROC / per-image FP
  tta.py     input-side Lab alignment, AQR, BN statistics

scripts/v3/
  train_one.sh          one YOLOv5s run (fixed epochs, no early stop)
  train_rtdetr.py       RT-DETR-L training
  infer_rtdetr.py       RT-DETR inference into the shared npz cache
  eval_condition.py     strict evaluation of one checkpoint
  exp2b_global.py       YOLOv5 two-pass global TTA (AdaBN / AQR / input alignment)
  rt_input_align.py     RT-DETR input-side Lab alignment
  render_hv2.py         H_v2 / H_v2-nomask rendering
  render_active.py      H_v2_active / nomask rendering (FLLF)
  render_manifold.py    calibration-manifold augmented training set
  grid_active_save.py   63-point feasible-region grid
  mask_audit.py         mask contamination audit over lesion boxes
  exp2_probe.py         frozen DINOv2 / EndoViT linear probes
  make_report_assets.py table data + figures 1–8
  make_figures_v2.py    publication-style figures 1–10
  stats_fast.py         cluster bootstrap ΔAP50 + Holm
  stats_iut.py          RP §4 two-endpoint IUT (FP ratio, sensitivity)
  ibd_subgroup.py       IBD-related four-class subgroup analysis
  equal_sens_generic.py equal-sensitivity FP matching
```

## Results

`../results/` holds the machine-readable summaries used by the reports:

- `report_assets.json` — main tables, cross-rendering matrices, alignment
- `stats_report.json` — cluster bootstrap ΔAP50, Holm
- `stats_iut.json` — equal-sensitivity IUT
- `ibd_subgroup.json` — per-class AP50 and Holm
- `rt_align_4seed.json` — RT-DETR 4-seed alignment table
- `active_grid.csv` — 63-point feasible grid
- `mask_audit.json` — 600-box mask audit

## Protocol summary

- Data: SEE-AI / PillCam SB3, 12,936 / 2,773 / 2,772 frames (train/val/test),
  23,033 boxes, cluster-isolated splits (2,011 test clusters).
- Renderings: O (original), S (calibrated), L (tone only), X (chroma only),
  H_v1 (linear luma–chroma control points), E (S + CLAHE), plus the H_v2 family
  (soft mask + masked release + FLLF; `active` at the feasible edge; `nomask` ablation).
- Detectors: YOLOv5s (576 px, 100 ep, seeds 42/1024/2025/3407) and
  RT-DETR-L (640 px, 50 ep, COCO-pretrained, same seeds).
- Inference: conf = 0.001, NMS IoU = 0.6, max_det = 300; thresholds applied offline.
- Statistics: imaging-cluster bootstrap, Holm correction, RP §4 IUT.

## Environment

`WCE_ROOT` points at the data/results root (servers: `/mnt/data2/wyh/wce`,
local: `E:/wce`). Scripts import the package via `sys.path` or `PYTHONPATH=src`.

```bash
export WCE_ROOT=/path/to/wce
export PYTHONPATH=$WCE_ROOT/v3
python scripts/v3/eval_condition.py --weights ... --cond S --split test --tag demo
```
