# Reproduction guide - Neurocomputing V3

This guide reproduces the Neurocomputing V3 experiments: the six shared
renderings, the soft-masked FLLF family, the two augmented-training controls
including online **Manifold-Dyn**, YOLOv5s and RT-DETR-L training, strict
evaluation, input-side Lab alignment, target-buffer sensitivity, the 63-point
full-resolution FLLF grid, the mask audit, frozen probes, and statistics.

All paths below are relative to `WCE_ROOT`:

```bash
export WCE_ROOT=/path/to/wce
export PYTHONPATH=$WCE_ROOT/v3
```

Data layout:

```
$WCE_ROOT/data/v2/<COND>/{train,val,test}/*.png
$WCE_ROOT/data/v2/<COND>/labels/<split>/*.txt
$WCE_ROOT/data/labels/<split>/*.txt
$WCE_ROOT/wce_experiment/results/manifest.csv
$WCE_ROOT/wce_experiment/results/v2_audit/ccm_v2.json
```

## 1. Environment

- Python 3.12, PyTorch 2.4.1, torchvision, OpenCV, NumPy, SciPy
- YOLOv5 v7 repository at `$WCE_ROOT/WCE2024/Yolov5/yolov5`
- Ultralytics RT-DETR compatible with the code in `scripts/v3/train_rtdetr.py`
- timm for the DINOv2 probe; EndoViT weights for the second probe

## 2. Splits and leakage control

Splits are made over 13,408 imaging clusters: no cluster crosses train/val/test.
The manifest columns used are `name`, `split`, `cluster`, `n_boxes`.

| split | images | boxes | normal frames |
|---|---:|---:|---:|
| train | 12,936 | 15,322 | 4,661 |
| val | 2,773 | 3,751 | 777 |
| test | 2,772 | 3,960 | 723 |

## 3. The six shared renderings (O / S / L / X / H / E)

**Surrogate S fit.** `S` is fitted **only** on 920 public corrected training
pairs (public corrected-corrected-dataset training split; 1,500 sampled 4x4
block-mean pixels per image, 1,380,000 pixels total). The fit is a global
3x3 affine color-correction matrix plus offset in gamma-encoded sRGB:

```text
(R,G,B)_S = clip((R,G,B)_O @ M.T + b, 0, 255)     # M: 3x3, b: 3-vector
```

`M` and `b` are least-squares estimates from `fit_ccm_v2.py`; validation median
dE00 of S versus the public corrected reference is 0.96. No test pixels and no
nonlinear LCh/Lab regression are used to fit S. Lab/LCh is used for the mixing
equations and perceptual metrics.

With `(L_o,a_o,b_o)` and `(L_c,a_c,b_c)` the CIELAB coordinates of O and S:

```text
L_mix = (1 - lambda) L_o + lambda L_c
a_mix = (1 - eta)    a_o + eta    a_c
b_mix = (1 - eta)    b_o + eta    b_c
```

| Cond | (lambda, eta) | Operation |
|---|---|---|
| O | (0, 0) | original uncorrected frame |
| S | (1, 1) | calibrated surrogate reference |
| L | (1, 0) | calibrated lightness + original chroma |
| X | (0, 1) | original lightness + calibrated chroma |
| H | (0.75, 1.0) | linear lightness-chroma blend, no spatial filter |
| E | - | S followed by CLAHE on L*, clipLimit=1.0, tile 8x8 |

```bash
python scripts/legacy_v2/make_v2_conditions.py
python scripts/legacy_v2/make_v2_extra_local.py
```

## 4. Soft-masked FLLF family

Parameters used in the paper: `active_candidate.json` with
lambda=0.85, eta=0.90, alpha_llf=0.45, sigma_r=0.12.

```bash
python scripts/v3/render_hv2.py --cond H_v2 --params $WCE_ROOT/v3_out/exp1_hv2.json
python scripts/v3/render_hv2.py --cond H_v2-nomask --nomask --params $WCE_ROOT/v3_out/exp1_hv2.json
python scripts/v3/render_active.py --cond H_v2_active --params $WCE_ROOT/v3_out/active_candidate.json
python scripts/v3/render_active.py --cond H_v2_active-nomask --nomask --params $WCE_ROOT/v3_out/active_candidate.json
```

### V_detail definition (unified for grid and D-FLLF)

For a 576x576 image I, let L*_I be its CIELAB lightness, R the union of
annotated lesion bounding boxes eroded by 2 px, and G_sigma=2 a Gaussian filter
with sigma = 2 px:

```text
HF-RMS(I) = sqrt( (1/|R|) * sum_{p in R} [ L*_I(p) - (G_sigma=2 * L*_I)(p) ]^2 )
V_detail  = HF-RMS(enhanced) / HF-RMS(reference S)
```

The reported value is the median of per-frame V_detail over lesion-containing
validation frames. It measures high-frequency L* energy change inside the
annotated box ROI, not clinical subjective detail quality.

## 5. Augmentation controls

- **HSV-Aug (`HSV`)**: standard Ultralytics HSV augmentation during training;
  val/test remain S.
- **Manifold-Aug (`CalibManifold_Aug`)**: static offline sample per training
  image, lambda ~ U(0,1), eta ~ U(0.3,1), row-normalised 3x3 CCM perturbation
  (diagonal sigma=0.04, off-diagonal sigma=0.02) in linear sRGB; val/test S.
  `python scripts/v3/render_manifold.py --workers 10`
- **Manifold-Dyn (`ManifoldDyn`)**: online per-epoch sample inside the YOLOv5
  `LoadImagesAndLabels.__getitem__`. With `WCE_DYNAMIC_MANIFOLD=1` and
  probability **p=0.8** per sample, `patches/dynamic_manifold_dataloader.py`
  reads the matching O frame, draws fresh lambda ~ U(0,1), eta ~ U(0.3,1), and
  a row-normalised 3x3 CCM perturbation (diag sigma=0.04, off-diag sigma=0.02),
  and returns a new blend at load time; otherwise it returns S. Validation and
  test sets stay fixed to S.

Seed control: `train.py --seed SEED` sets Python, NumPy, and PyTorch seeds and
YOLOv5's dataloader worker seeding (`seed_worker`, derived from
`torch.initial_seed()`), so the online draw stream is reproducible per training
seed and continues across epochs (each epoch sees fresh draws). The helper
passes no fixed per-image seed, so repeated epochs do not reuse the same
manifold sample. Use the same `--seed` when reproducing.

## 6. Training

YOLOv5s (100 epochs, no early stop, mosaic/HSV/mixup off via
`hyp.controlled.yaml`):

```bash
bash scripts/v3/train_one.sh <COND> <SEED> <GPU> 100 64 4
```

Manifold-Dyn (YOLOv5s, 100 epochs, batch 64, p=0.8 online sampling):

```bash
bash scripts/v3/train_dyn.sh 42   0 100 64 4
bash scripts/v3/train_dyn.sh 1024 1 100 64 4
bash scripts/v3/train_dyn.sh 2025 2 100 64 4
bash scripts/v3/train_dyn.sh 3407 3 100 64 4
```

RT-DETR-L (640 px, 50 epochs, AMP):

```bash
python scripts/v3/train_rtdetr.py --cond S --seed 42 --epochs 50 --batch 32 \
       --imgsz 640 --workers 6 --gpu 0 --amp 1 --lr 1e-4 \
       --weights $WCE_ROOT/weights/rtdetr-l.pt --name S_s42
```

Seeds: 42, 1024, 2025, 3407. The complete model x rendering x seed completion
matrix is in `docs/seed_completion_matrix.md` and
`results/seed_completion_matrix.csv`. In particular, HSV-Aug has **four
in-domain seeds** (42, 1024, 2025, 3407) but **three cross-rendering seeds**
(42, 1024, 2025); the seed-3407 cross checkpoints were not produced. Table 2
therefore averages three seeds for HSV-Aug cross cells and four for its own
in-domain/Table 1 entry. No values are imputed.

## 7. Strict evaluation

Low-threshold inference (conf=0.001, NMS IoU=0.6, max_det=300), then offline
thresholds. AP50/AP50-95/per-image FP/FROC use the same evaluator.

```bash
python scripts/v3/eval_condition.py --weights runs/wave1/S_s42/weights/last.pt \
       --cond S --split test --tag wave1_S_s42
python scripts/v3/infer_rtdetr.py --weights runs/wave1_rtdetr/S_s42/weights/last.pt \
       --cond S --split test --tag rt_S_s42 --batch 8 --device cuda:0
```

Manifold-Dyn evaluation and aggregation:

```bash
python scripts/v3/eval_condition.py --weights runs/wave1/ManifoldDyn_s42/weights/last.pt \
       --cond S --split test --tag ms_ManifoldDyn_s42_S
python scripts/v3/eval_condition.py --weights runs/wave1/ManifoldDyn_s42/weights/last.pt \
       --cond O --split test --tag ms_ManifoldDyn_s42_O
python scripts/v3/dyn_finalize.py
```

The four-seed Manifold-Dyn cell means and per-seed AP50 values are stored in
`results/manifold_dyn_4seed.json`.

## 8. Input-side Lab alignment and target-buffer sensitivity

Map target-rendering Lab per-channel quantiles to training-domain quantiles,
then run the same strict evaluation. Table 3/4 use wce3 D65 Lab, Q=64,
N_ref=300, 4,000 sampled pixels per channel per frame.

```bash
python scripts/v3/exp2b_global.py --models O,S,H_v2 --conds O,S,L,X,H,E \
       --modes baseline,input --batch 8 --out results/exp2b_input.json
python scripts/v3/lab_tta_ablation.py --model S --pairs S:S,S:O,S:X \
       --spaces lab --channels full --q 64 --nref 300 --out results/lab_ablation.csv
python scripts/v3/lab_ntarget.py --pairs S:O,S:X,H:O --ns 30,100,300,1000,2772 \
       --draws 5 --q 64 --nref 300 --out results/ntarget_full.csv
```

Full-test (2,772 frames) aligned AP50: S->O 0.349, S->X 0.363, H->O 0.421;
the 30-frame buffer reaches 0.348 / 0.360 / 0.423. The buffer is 30 randomly
sampled unlabeled target frames; contiguous video streams are temporally
correlated and require validation on external sequences with examination IDs.

## 9. Full-resolution FLLF grid and mask audit

```bash
# 63 points x 150 frames, scale=1.0, 100 lesion + 50 normal validation frames
python scripts/v3/fllf_grid_full.py full 100 50
python scripts/v3/fllf_feasible_audit.py
python scripts/v3/mask_audit.py
```

Constraints: `V_detail >= 1.25` (also report 1.30), median dE00 <= 2.5, lesion
p95 dE00 <= 5.0. Results on 150 validation frames: **6/63** feasible at 1.25,
**3/63** at 1.30, maximum V_detail under both color constraints **1.382**.
The D-FLLF point (lambda=0.85, alpha=0.45, sigma=0.12) has V_detail = **1.33**
and lesion p95 dE00 = **4.89** under the same definition.

## 10. Frozen-feature probes

```bash
python scripts/v3/exp2_probe_clean.py --split val --conds O,S,L,X,H,E \
       --model vit_base_patch14_dinov2.lvd142m --les 300 --norm 300
```

Cluster GroupKFold, in-pipeline scaling, and stratified sampling; EndoViT
remains nearly invariant (0.990-0.995), DINOv2 spans 0.824-0.899.

## 11. Statistics

```bash
python scripts/v3/stats_iut.py                 # B=2,000 paired cluster bootstrap
python scripts/v3/ibd_subgroup.py
python scripts/v3/equal_sens_generic.py --ref wave1_S_s42 --pattern "wave1_*"
```

All reported IUT/confidence intervals use **B=2,000** paired imaging-cluster
bootstrap replicates and percentile 95% CIs (2.5th and 97.5th percentiles);
p-values use Holm-Bonferroni correction across the 11-condition family.

## 12. Checkpoints and data

- SEE-AI raw data: <https://www.kaggle.com/datasets/capsuleyolo/kyucapsule>
- Derived data/metadata/weights: see [`DATA.md`](DATA.md) and the Google Drive
  archive link there.
- YOLOv5 weights: `wave1/<COND>_s<SEED>/weights/last.pt`;
  RT-DETR-L weights: `wave1_rtdetr/<COND>_s<SEED>/weights/last.pt`.
- The public repository stores results and scripts, not the multi-GB image
  archives or model weights.

## 13. Expected headline values

| Block | Value |
|---|---|
| YOLOv5s S in-domain AP50 | 0.480 |
| RT-DETR-L O/S/H in-domain AP50 | 0.605 / 0.613 / 0.615 |
| RT-DETR-L O/S/H off-diagonal mean | 0.325 / 0.404 / 0.475 |
| RT-DETR-L O/S/H retention | 0.54 / 0.66 / 0.77 |
| YOLOv5s HSV-Aug in-domain | 0.444 (4 seeds) |
| YOLOv5s Manifold-Aug / Manifold-Dyn | 0.446 / 0.468 |
| Input Lab full test S->O / S->X / H->O | 0.349 / 0.363 / 0.421 |
| FLLF feasible points (1.25 / 1.30) | 6/63 / 3/63 |
| FLLF max V_detail under color constraints | 1.382 |
| D-FLLF V_detail / lesion p95 dE00 | 1.33 / 4.89 |
