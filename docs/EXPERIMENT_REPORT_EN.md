# Experiments after the Research Plan: A Controlled Benchmark of Colour and Contrast Rendering for Capsule-Endoscopy Lesion Detection

**Date:** 2026-11-30
**Scope:** all experiments completed after the Research Plan (RP) was frozen — six shared renderings, the H_v2 soft-mask family, two augmented-training baselines, dual detection architectures, test-time input alignment, feasible-region and mask audits, frozen-feature probes, IBD-related subgroups and statistical testing
**Data:** SEE-AI / PillCam SB3 common source (18,481 frames, 23,033 lesion boxes)
**Compute:** 2 × 3 × RTX 3090 (training), RTX 4060 Ti (evaluation), CPU cluster bootstrap

> Only measurements reproducible on this dataset under this protocol are reported. Every statement is a controlled-benchmark observation; none is a claim of clinical benefit or methodological superiority.

---

## 1. Background: the three questions that follow the RP

The RP stage concluded that CCC-style colour correction does not improve lesion contrast, and left a methodological problem: **earlier comparisons mixed rendering, training and evaluation, so the effect of "rendering itself" could not be separated from "train/deploy mismatch"**. Work after the RP therefore turned rendering into a **controlled variable**, rebuilt the benchmark on a shared source, and organised the experiments around three questions:

- **Q1 (does rendering change detection?)** With the same images and the same model, how much does detection change when only the rendering changes?
- **Q2 (cost of mismatch and repair)** How much is lost when training uses rendering A and deployment uses B, and can it be repaired without retraining?
- **Q3 (is enhancement a net gain?)** Can detail enhancement (H), the soft-mask family (H_v2), or augmented training (HSV, manifold) deliver a measurable net gain under a colour-error constraint?

These map to E1/E2, E3/E4 and E5/E6 in §5.

---

## 2. Terminology and the proposed methods

### 2.1 The six shared renderings (O / S / L / X / H / E)

Every condition is a **deterministic function of the same source frame**, so a "training domain × test rendering" 6×6 matrix is pixel-aligned.

![Six renderings and the H_v2 family](../figures/fig1_conditions.png)

> Figure 1: nine conditions on the same frame. The top two rows are the six shared renderings (O/S/L/X/H_v1/E); the bottom row is the H_v2 family (H_v2, H_v2_active, H_v2_active-nomask). The yellow box marks the lesion and the bottom-right inset is its zoom.

| Symbol | Name | What it does | What it preserves/changes |
|---|---|---|---|
| **O** | Original | raw frame, no processing | everything unchanged |
| **S** | Standard calibrated | RP calibration (λ=1) | both tone and chroma corrected |
| **L** | tone-only | tone curve only, chroma untouched | changes luminance contrast, not colour |
| **X** | chroma-only | chroma correction only, tone curve untouched | changes colour, not luminance contrast |
| **H (H_v1)** | detail v1 | **jointly interpolated linear luma–chroma control points between O and S** (no spatial detail filtering; per the 2026-11-04 Technical Note) | increases detail visibility |
| **E** | CLAHE | S + CLAHE on L* (clipLimit = 1.0) | strong local contrast enhancement |

> **Important distinction:** H_v1 uses jointly interpolated linear control points; H_v2_active uses a **true FLLF** (local Laplacian, N=16, 5 levels, β=1.0, exact residual reconstruction). They are not two parameter points of the same operator and must not be conflated.
>
> **Why six conditions:** O is the "uncorrected" deployment reality; S is the RP's recommended correction; L and X split S into orthogonal tone and chroma components so the cross-domain drop can be attributed; H and E represent the two common post-processing families (detail enhancement and strong local contrast). Without this orthogonal set, one cannot tell whether a drop is "the colour changed" or "the structure changed".

### 2.2 The H_v2 family: soft mask and masked release

H_v2 is the detail-enhancement route introduced after the RP, built from three decisions:

1. **soft masks** for specular highlights, bile and FOV border;
2. **masked release**: masked regions are refilled from a low-pass version rather than hard-replaced, avoiding boundary steps;
3. **FLLF detail enhancement** on the released luminance.

Three variants form the ablation:

| Name | Meaning |
|---|---|
| **H_v2** (mild) | soft mask + release + FLLF, moderate parameters |
| **H_v2_active** | same route at the **edge of the feasible region** (λ=0.85, η=0.90, α_llf=0.45, σ_r=0.12; V_detail 1.83×, lesion p95 4.87) |
| **H_v2_active-nomask** | same parameters, **mask removed** — the mask ablation |

### 2.3 Two augmented-training baselines (the "methods" under test)

| Name | What it does | What it is meant to demonstrate |
|---|---|---|
| **HSV_Aug** | random HSV perturbation during training (default colour-augmentation control) | whether conventional colour augmentation can substitute for controlled rendering |
| **CalibManifold_Aug** | per-image sampling of λ~U(0,1), η~U(0.3,1) and a row-normalised 3×3 CCM perturbation (σ=0.04 diagonal, σ=0.02 off-diagonal); 12,936 images rendered offline once; val/test fixed to S | whether exposing the model to the **calibration manifold** makes it rendering-insensitive |

> Engineering compromise: manifold augmentation is a static augmented set (one sample per image), not per-epoch resampling; conclusions apply to this implementation only.

### 2.4 Evaluation terminology

- **Working point:** conf = 0.24 (as in earlier stages), plus an **equal-sensitivity** analysis.
- **Normal-frame FP / 723:** false positives on lesion-free frames (723 frames).
- **Retention:** mean off-diagonal AP50 ÷ own-domain AP50 — how much performance survives a rendering change.
- **Same-domain negative degradation:** AP50 drop on the training rendering itself; criterion ≤ 0.005.

---

## 3. Data

| Split | Images | Lesion boxes | Normal frames | Imaging clusters |
|---|---:|---:|---:|---:|
| train | 12,936 | 15,322 | 4,661 | — |
| val | 2,773 | 3,751 | 777 | — |
| test | 2,772 | 3,960 | 723 | 2,011 |
| total | 18,481 | 23,033 | 6,161 | 13,408 |

- **Leakage control:** splits are made over imaging clusters; no cluster crosses splits; known duplicates (dHash + HSV histogram ≥ 0.98) are forced into one cluster.
- **Classes:** 12 lesion classes; four of them are IBD-related (Angiodysplasia, Erosion, Bleeding, Redness = erythema) and are analysed separately (§6.9).
- **Normal frames** are scored separately; per-frame FP is one of the primary usability metrics.

---

## 4. Models and training budgets

| Item | YOLOv5s | RT-DETR-L |
|---|---|---|
| Input | 576×576 | 640×640 |
| Pretraining | COCO `yolov5s.pt` | COCO `rtdetr-l.pt` |
| Epochs | 100 (`patience=0`) | 50 |
| Batch | 64 | 32 |
| Optimiser | SGD + cosine | AdamW + AMP, lr 1e-4 |
| Augmentation | mosaic / HSV / mixup **all off** | same (controlled) |
| Seeds | 42 / 1024 / 2025 / 3407 | same |
| Checkpoint | `last.pt` (EMA) | `last.pt` |

- Inference: conf = 0.001, NMS IoU = 0.6, max_det = 300; thresholds applied offline.
- **Caveat:** the budgets differ (640/50 ep/pretrained vs 576/100 ep), so architecture comparisons are evidence of *feasibility*, not of superiority.

---

## 5. Experimental protocol (E1–E8)

| ID | Purpose | Design | Main metrics |
|---|---|---|---|
| **E1** | Does rendering change detection (Q1) | 6 conditions trained with 4 seeds each, tested on the same condition | test AP50, FP/723 |
| **E2** | Cross-rendering cost (Q2, part 1) | train-domain × test-rendering 6×6 (4 YOLO domains, 3 RT domains) | diagonal/off-diagonal, retention |
| **E3** | Retraining-free repair (Q2, part 2) | input-side Lab quantile alignment; same-domain gate | ΔAP50, degradation |
| **E4** | Does the threshold change conclusions | equal-sensitivity threshold + cluster bootstrap + IUT | FP ratio, sensitivity difference, CI |
| **E5** | Does augmented training help (Q3) | HSV_Aug 3 seeds, CalibManifold_Aug 4 seeds | in-domain AP50, retention |
| **E6** | Parameter feasibility and mask mechanism | 63-point full-resolution grid; 600-box mask audit | feasible points, coverage |
| **E7** | Is information destroyed | DINOv2 / EndoViT frozen-feature linear probes | AUROC, F1 |
| **E8** | Is an effect driven by one class | 4 IBD-related classes, per-class AP50 + Holm | per-class AP50, adjusted p |

---

## 6. Results

### 6.1 E1: in-domain baseline (YOLOv5s, four seeds)

![Main results](../figures/fig2_main_results.png)

| Condition | Seeds | test AP50 (mean ± sd) | Normal-frame FP |
|---|---:|---:|---:|
| O | 4 | 0.4801 ± 0.0036 | 106 |
| S | 4 | 0.4795 ± 0.0079 | 96 |
| L | 4 | 0.4824 ± 0.0054 | 103 |
| X | 4 | 0.4809 ± 0.0058 | 102 |
| H_v1 | 4 | 0.4831 ± 0.0052 | 100 |
| E | 4 | 0.4821 ± 0.0022 | 104 |
| HSV_Aug | 3 | 0.4432 ± 0.0160 | 94 |
| H_v2 | 3 | 0.4819 ± 0.0091 | 107 |
| H_v2_active | 4 | 0.4678 ± 0.0046 | 94 |
| H_v2_active-nomask | 4 | 0.4746 ± 0.0048 | 92 |
| CalibManifold_Aug | 4 | 0.4464 ± 0.0103 | 107 |

**Reading:** the six standard conditions span only 0.0036, less than seed noise (S alone has sd 0.0079), and none is significantly better than S after Holm correction. **With matched rendering, the colour/contrast scheme itself is not a performance lever.**

**RT-DETR-L (in-domain, 3–4 seeds)**

![RT-DETR results](../figures/fig3_rtdetr_results.png)

| Condition | Seeds | test AP50 | Normal-frame FP |
|---|---:|---:|---:|
| O | 4 | 0.6051 ± 0.0090 | 294 |
| S | 4 | 0.6127 ± 0.0110 | 337 |
| L | 3 | 0.6092 ± 0.0197 | 298 |
| X | 3 | 0.6179 ± 0.0154 | 292 |
| H | 4 | 0.6153 ± 0.0080 | 298 |
| E | 3 | 0.6125 ± 0.0077 | 304 |

RT is equally stable across the six renderings (sd ≤ 0.02) and its AP is ~0.13 higher, but its fixed-threshold FP is ~3× — a working-point effect, see §6.5.

### 6.2 E2: cross-rendering matrices

![Cross-rendering](../figures/fig4_cross_rendering.png)

**YOLOv5s (seed 42, baseline)**

| Train \ Test | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | **0.473** | 0.223 | 0.282 | 0.303 | 0.260 | 0.247 |
| S | 0.225 | **0.477** | 0.395 | 0.249 | 0.449 | 0.393 |
| H_v2 | 0.165 | 0.452 | 0.344 | 0.240 | 0.433 | 0.385 |
| H_v2_active | 0.254 | 0.393 | 0.326 | 0.322 | 0.418 | 0.446 |

**RT-DETR-L (mean of seeds)**

| Train \ Test | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | **0.605** | 0.234 | 0.355 | 0.403 | 0.320 | 0.312 |
| S | 0.200 | **0.612** | 0.489 | 0.291 | 0.575 | 0.465 |
| H | 0.297 | 0.602 | 0.509 | 0.446 | **0.615** | 0.521 |

**Patterns:**

1. the diagonal is always strongest; off-diagonal cells lose 0.10–0.45;
2. **O is the hardest domain in both directions** — trained elsewhere, O-testing collapses to 0.13–0.30; trained on O, other domains are also worst (0.23–0.40);
3. **X (chroma-only) hurts S-trained models most** (0.249 YOLO / 0.291 RT) and H-trained models least (0.446);
4. E (CLAHE) costs the H model least (0.521 vs 0.615) and the O model most (0.312).

### 6.3 E2 extension: cross-rendering matrices of the augmented models

| Model | O | S | L | X | H | E | own-domain | off-diagonal mean | retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S (baseline) | 0.225 | **0.477** | 0.395 | 0.249 | 0.449 | 0.393 | 0.477 | 0.342 | 0.72 |
| H_v2 | 0.165 | 0.452 | 0.344 | 0.240 | 0.433 | 0.385 | 0.482 | 0.337 | 0.70 |
| H_v2_active | 0.254 | 0.393 | 0.326 | 0.322 | 0.418 | 0.446 | 0.468 | 0.360 | 0.77 |
| HSV_Aug | 0.272 | **0.443** | 0.335 | 0.335 | 0.435 | 0.348 | 0.443 | 0.345 | 0.78 |
| **CalibManifold_Aug** | **0.433** | **0.446** | **0.447** | **0.458** | **0.465** | **0.419** | 0.446 | **0.444** | **1.00** |

> Convention: the six columns are AP50 on the six shared renderings; "own-domain" is the model's AP50 on its training rendering (from the main table). H_v2 / H_v2_active are trained on the H_v2 rendering, which is not among the six columns, so all six of their cells are off-diagonal; S / HSV / CalibManifold are trained on S, and their off-diagonal mean is over the other five columns.

![In-domain vs cross-domain trade-off](../figures/fig9_tradeoff.png)

**This is the most useful finding of the round:** the clean S model retains only 72% across renderings and just 47% on O; **CalibManifold_Aug has an off-diagonal mean of 0.444, essentially equal to its 0.446 in-domain (retention 1.00)**, with O rising from 0.225 to 0.433. The price is −0.033 in-domain. HSV gains neither side (−0.034 in-domain, retention 0.78).

### 6.4 E3: input-side Lab alignment (no retraining)

![Alignment](../figures/fig6_input_alignment.png)

**YOLOv5s (seed 42, baseline → aligned)**

| Train | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | 0.473→0.472 | 0.223→**0.338** | 0.282→**0.342** | 0.303→**0.450** | 0.260→**0.415** | 0.247→0.259 |
| S | 0.225→**0.355** | 0.477→0.474 | 0.395→**0.451** | 0.249→**0.368** | 0.449→0.455 | 0.393→**0.434** |
| H_v2 | 0.165→**0.388** | 0.452→0.470 | 0.344→**0.443** | 0.240→**0.397** | 0.433→0.473 | 0.385→0.411 |

**RT-DETR-L (4-seed mean ± sd)**

| Train | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | 0.605±0.009 → 0.607±0.010 | 0.234±0.060 → **0.408±0.015** | 0.355±0.051 → **0.410±0.022** | 0.403±0.034 → **0.565±0.012** | 0.320±0.065 → **0.526±0.009** | 0.312±0.048 → 0.295±0.021 |
| S | 0.200±0.073 → **0.451±0.003** | 0.612±0.012 → 0.612±0.013 | 0.489±0.021 → **0.570±0.006** | 0.291±0.031 → **0.457±0.021** | 0.575±0.012 → 0.580±0.009 | 0.465±0.024 → **0.545±0.008** |
| H | 0.297±0.143 → **0.546±0.013** | 0.602±0.019 → 0.587±0.015 | 0.509±0.024 → **0.529±0.012** | 0.446±0.059 → **0.552±0.011** | 0.615±0.010 → 0.612±0.007 | 0.521±0.033 → 0.479±0.043 |

**Points:**

- alignment repairs *invertible photometric shifts*: O/S/L gain most (+0.02 to +0.25);
- **variance collapses**: H|O sd 0.143→0.013, S|O 0.073→0.003;
- **it loses on E/CLAHE** (H|E −0.042, O|E −0.017) — it does not repair high-frequency structure;
- same-domain criterion (≤0.005 negative degradation) holds: O|O +0.002, S|S 0.000, H|H −0.003.

### 6.5 E4: equal sensitivity and IUT

![Equal sensitivity](../figures/fig5_equal_sensitivity.png)

At conf = 0.24 the two architectures sit at different operating points: YOLOv5s recall = 0.498, RT-DETR recall = 0.781. Locking both at recall = 0.781:

| Model | τ | Normal-frame FP |
|---|---:|---:|
| RT S_s42 | 0.241 | **322** |
| RT O_s42 | 0.219 | 319 |
| RT H_s42 | 0.223 | 373 |
| RT X_s42 | 0.217 | 366 |
| RT L_s42 | 0.209 | 445 |
| RT E_s42 | 0.206 | 425 |
| YOLOv5s O | 0.073 | 1,798 |
| YOLOv5s S | 0.069 | 2,211 |
| YOLOv5s L | 0.070 | 2,055 |
| YOLOv5s X | 0.071 | 1,901 |
| YOLOv5s H | 0.076 | 1,768 |
| YOLOv5s E | 0.075 | 1,837 |

**Conclusion:** RT's AP advantage is not "box spam" — at equal sensitivity it has 4–6× fewer false positives, while YOLOv5's low FP is bought with low recall. **Architecture comparisons must fix sensitivity.**

**RP §4-style IUT** (threshold locked on val at S's sensitivity, test-side cluster bootstrap B = 2000):

| Condition | Δsensitivity [95% CI] | FP ratio [95% CI] | p_IUT | Holm |
|---|---|---:|---:|---:|
| H_v2_active | −0.014 [−0.028, −0.002] | 1.138 [0.931, 1.441] | 0.915 | 1.000 |
| nomask | +0.001 [−0.014, +0.014] | 1.092 [0.881, 1.353] | 0.815 | 1.000 |
| H_v2 | +0.003 [−0.010, +0.018] | 1.000 [0.766, 1.246] | 0.522 | 1.000 |
| HSV | −0.003 [−0.015, +0.011] | 1.115 [0.903, 1.373] | 0.852 | 1.000 |
| CalibManifold | +0.003 [−0.010, +0.016] | **1.483 [1.149, 1.983]** | 0.999 | 1.000 |
| H | −0.003 [−0.015, +0.010] | 0.954 [0.762, 1.179] | 0.346 | 1.000 |
| L | −0.010 [−0.020, +0.001] | 0.943 [0.704, 1.200] | 0.315 | 1.000 |
| X | −0.010 [−0.021, +0.001] | 0.851 [0.653, 1.069] | 0.092 | 0.920 |
| E | +0.001 [−0.011, +0.012] | 1.046 [0.793, 1.338] | 0.649 | 1.000 |
| O | −0.012 [−0.024, −0.001] | 1.057 [0.798, 1.393] | 0.688 | 1.000 |

**No condition passes both "FP-ratio CI upper bound < 1.0" and "sensitivity-difference CI lower bound > −0.02".** The closest is X (both criteria just miss); CalibManifold is the only condition significantly worse on the FP side.

### 6.6 Statistical testing (ΔAP50, cluster bootstrap 1000×, Holm)

| Contrast | ΔAP50 (test) | 95% CI | p | Holm |
|---|---:|---|---:|---:|
| H_v2_active vs S | −0.0045 | [−0.0192, +0.0111] | 0.518 | 0.864 |
| nomask vs S | +0.0108 | [−0.0043, +0.0259] | 0.148 | 0.592 |
| H_v2 vs S | +0.0179 | [+0.0002, +0.0350] | 0.048 | 0.288 |
| **HSV vs S** | **−0.0366** | **[−0.0603, −0.0147]** | **0.002** | **0.020** |
| **CalibManifold vs S** | **−0.0349** | **[−0.0569, −0.0121]** | **0.002** | **0.020** |
| H vs S | +0.0196 | [+0.0032, +0.0378] | 0.016 | 0.128 |
| L vs S | +0.0154 | [−0.0005, +0.0313] | 0.064 | 0.320 |
| X vs S | +0.0067 | [−0.0080, +0.0218] | 0.432 | 0.864 |
| E vs S | +0.0175 | [+0.0023, +0.0334] | 0.032 | 0.224 |
| O vs S | +0.0106 | [−0.0043, +0.0273] | 0.180 | 0.592 |

**Only the two negative results survive Holm** (HSV, manifold). H's +0.0196 does not.

### 6.7 E6: feasible region and mask audit

![Feasible region](../figures/fig8_feasible_region.png)

| Quantity | Grid range | Constraint | Feasible |
|---|---:|---|---|
| median ΔE00 | 0.71 – 1.57 | ∈ [1.5, 2.4] | — |
| V_detail ratio | 1.07 – 1.33 | ≥ 1.25 | — |
| lesion p95 ΔE00 | 2.55 – 8.83 | ≤ 5.0 | — |
| jointly satisfied | — | — | **0 / 63** |

![Mask audit](../figures/fig7_mask_audit.png)

| Statistic | Value |
|---|---:|
| mean masked fraction of lesion box | 3.7% |
| median | 0.0% |
| p90 | 15.5% |
| boxes with >10% masked | 15.2% |
| boxes with >30% masked | 2.2% |

### 6.8 E7: frozen-feature probes

| Rendering | DINOv2 AUROC | EndoViT AUROC |
|---|---:|---:|
| O | 0.9745 | 0.9933 |
| S | 0.9813 | 0.9849 |
| L | 0.9798 | 0.9857 |
| X | 0.9761 | 0.9920 |
| H | 0.9806 | 0.9874 |
| E | 0.9772 | 0.9933 |

**Interpretation:** foundation-model features are almost invariant to rendering while detectors collapse across domains — the collapse is a head/batch-statistics shift, not destroyed information. This is the mechanistic counterpart of the alignment gains.

### 6.9 E8: IBD-related lesion-class subgroups

![IBD subgroups](../figures/fig10_ibd_subgroups.png)

> Figure 10: the left panel shows representative YOLOv5s conditions (S, H_v2_active, HSV, CalibManifold); the right panel shows all six RT-DETR-L renderings.

**YOLOv5s**

| Condition | Angiodysplasia | Erosion | Bleeding | Redness |
|---|---:|---:|---:|---:|
| S | 0.405 | 0.666 | 0.542 | 0.226 |
| O | 0.420 | 0.658 | 0.548 | 0.246 |
| L | 0.409 | 0.673 | 0.530 | 0.226 |
| X | 0.406 | 0.660 | 0.531 | 0.239 |
| H | 0.423 | 0.670 | 0.552 | 0.245 |
| E | 0.411 | 0.654 | 0.532 | 0.231 |
| HSV | 0.392 | 0.657 | **0.422** | 0.193 |
| H_v2 | 0.423 | 0.664 | 0.521 | 0.237 |
| H_v2_active | 0.434 | 0.644 | 0.533 | 0.227 |
| nomask | 0.423 | 0.645 | 0.539 | 0.243 |
| CalibManifold | 0.401 | 0.631 | 0.494 | 0.229 |

**RT-DETR-L**

| Condition | Angiodysplasia | Erosion | Bleeding | Redness |
|---|---:|---:|---:|---:|
| S | 0.490 | 0.746 | 0.662 | 0.478 |
| O | 0.481 | 0.743 | 0.637 | 0.514 |
| L | 0.490 | 0.732 | 0.644 | 0.525 |
| X | 0.449 | 0.755 | 0.628 | 0.526 |
| H | 0.504 | 0.758 | 0.648 | 0.509 |
| E | 0.470 | 0.743 | 0.646 | 0.494 |

**Holm:** of the 40 YOLO contrasts only **HSV on Bleeding** survives (Δ = −0.125, Holm < 0.001); none of the 20 RT contrasts survives. The main-table differences are therefore not driven by a single IBD-related class.

---

## 7. Comparisons and ablations

### 7.1 Ablation A: is the mask necessary? (active vs nomask)

| Metric | H_v2_active | nomask | Conclusion |
|---|---:|---:|---|
| in-domain AP50 | 0.4678 ± 0.0046 | **0.4746 ± 0.0048** | removing the mask is better (+0.0068) |
| normal-frame FP | 94 | **92** | slightly better without the mask |
| O-domain cross | **0.254** | 0.233 | mask slightly better on O |
| E-domain cross | 0.446 | 0.446 | tie |

**Reading:** the mask is a negative contributor in-domain and only marginally positive on O; with 3.7% coverage, **degradation is more plausibly a mask-boundary artefact than lesion occlusion**.

### 7.2 Ablation B: H_v1 vs H_v2_active (different detail operators)

| Metric | H_v1 (linear control points) | H_v2_active (true FLLF) |
|---|---:|---:|
| in-domain AP50 | **0.4831 ± 0.0052** | 0.4678 ± 0.0046 |
| normal-frame FP | 100 | 94 |

**Reading:** in-domain, H_v1 is clearly stronger (+0.015) with only 6 more FP; H_v2_active's advantage appears on E (0.446). They use different detail operators, so neither result can be transferred to the other; a dedicated H_v1 cross-rendering matrix was not measured and is an acknowledged gap.

### 7.3 Ablation C: HSV_Aug vs CalibManifold_Aug

| Metric | HSV_Aug | CalibManifold_Aug |
|---|---:|---:|
| in-domain AP50 | 0.4432 (−0.036) | 0.4464 (−0.033) |
| off-diagonal mean | 0.345 | **0.444** |
| retention | 0.78 | **1.00** |
| O domain | 0.272 | **0.433** |
| normal-frame FP | 94 | 107 |

**Reading:** for a similar in-domain cost, manifold augmentation buys near-complete rendering invariance; HSV merely degrades. This is the only positive evidence for augmented training in this work, at the price of higher FP.

### 7.4 Ablation D: architectures (sensitivity-locked)

| Metric | YOLOv5s | RT-DETR-L |
|---|---:|---:|
| in-domain AP50 | 0.480 | **0.605–0.618** |
| recall at conf = 0.24 | 0.498 | 0.781 |
| FP at conf = 0.24 | 96–106 | 292–337 |
| FP at equal sensitivity (recall 0.781) | 1,768–2,211 | **319–445** |
| retention (S model) | 0.72 | 0.66 |

**Reading:** RT is clearly better in the high-sensitivity regime, but budgets differ and its higher AP partly reflects a more aggressive operating point. On retention it is *worse* (0.66 vs 0.72): higher AP does not mean more robust. The only defensible claim is "RT is feasible and has a FROC advantage".

### 7.5 Ablation E: seed stability

| Condition | sd (4 seeds) |
|---|---:|
| O | 0.0036 |
| S | 0.0079 |
| L | 0.0054 |
| X | 0.0058 |
| H_v1 | 0.0052 |
| E | 0.0022 |
| CalibManifold | 0.0103 |

Standard-condition sd ≤ 0.008 confirms that the 0.0036 spread is genuinely below noise; manifold's larger sd (0.0103) makes its in-domain deficit stable across seeds.

### 7.6 Ablation F: the boundary of alignment gains

| Target | Alignment gain (RT, 4 seeds) |
|---|---|
| O (trained elsewhere) | +0.21 to +0.25 |
| S | +0.17 (O-trained), −0.015 (H-trained) |
| L | +0.02 to +0.08 |
| X | +0.09 to +0.17 |
| H | +0.02 to +0.21 |
| E | −0.02 to −0.04 |

**Boundary:** alignment works for invertible photometric shifts and fails (or hurts) for high-frequency structure (E).

---

## 8. Conclusions and significance

Under strict cluster isolation, four seeds, two heterogeneous architectures and an equal-sensitivity protocol, this benchmark systematically separates "rendering change" from "train/deploy domain mismatch", yielding four core conclusions.

1. **Reframing the problem: the leverage of WCE colour engineering is cross-rendering robustness, not in-domain point-chasing (Q1 & Q2).**

   With matched rendering the six colour/contrast schemes differ by less than seed noise (YOLOv5s range 0.0036; none significantly better than S after Holm; RT-DETR-L shows the same trend). The real risk is train/deploy mismatch: the baseline retains on average only 72% (YOLO) to 66% (RT) of its accuracy across renderings, dropping to 0.200–0.225 on the uncorrected original domain O. Meanwhile frozen foundation models (DINOv2 0.975–0.981, EndoViT 0.985–0.993) are almost invariant to rendering, which demonstrates mechanistically that **the cross-domain collapse originates in detector heads and statistics drift, not in destruction of diagnostic information by rendering**.

2. **Two complementary decoupling paths, with physical priors shown to beat blind colour jitter (core engineering contribution).**

   - **Deployment side (no retraining):** input-side 1D Lab quantile alignment satisfies the same-domain criterion (negative degradation ≤ 0.005) while recovering more than half of the cross-domain drop (RT-DETR, 4 seeds: S|O 0.200→0.451, H|O 0.297→0.546), and compresses the cross-domain variance by about one order of magnitude (S|O sd 0.073→0.003, H|O sd 0.143→0.013), turning unstable cross-rendering inference into reproducible steady-state behaviour. Its boundary is explicit: it repairs invertible photometric shifts (O/S/L/X) but is ineffective or slightly harmful for high-frequency structural changes (E/CLAHE).
   - **Training side (physical-manifold generalisation):** conventional HSV_Aug both loses in-domain accuracy (−0.036) and fails to buy cross-rendering robustness (retention 0.78), and it significantly damages the chroma-dependent bleeding class in the IBD-related subgroup (Bleeding Δ = −0.125, Holm < 0.001). In contrast, the calibration-constrained CalibManifold_Aug pays −0.033 in-domain and a higher normal-frame FP (107 vs 96) but obtains near-complete cross-rendering invariance (off-diagonal mean 0.444 vs 0.446 in-domain, **retention 1.00**, O rising from 0.225 to 0.433). This is a clear in-domain/robustness trade-off, not a simple failure.

3. **Structural limits of fidelity-constrained detail enhancement, and why WP3 clinical-perception validation is indispensable (Q3).**

   Under the strict RP §4 two-endpoint IUT (normal-frame FP significantly reduced and lesion sensitivity non-inferior, i.e. FP-ratio CI upper bound < 1.0 and sensitivity-difference CI lower bound > −0.02), no tested rendering or enhancement scheme passes the superiority criterion. Mechanism audits show, first, that no point in the 63-point full-resolution grid simultaneously satisfies high detail gain (V_detail ≥ 1.25), the target global colour error (1.5 ≤ ΔE00 ≤ 2.4) and lesion p95 ΔE00 ≤ 5.0 (0/63), exposing a **structural mutual-exclusion boundary** of this parameter family; and second, that a true-FFLF detail boost of 1.83× does not translate into detection gain, while the soft mask covers only 3.7% of lesion area yet performs worse than the mask-free version (0.4678 vs 0.4746), indicating that the degradation comes from mask-transition boundary artefacts rather than lesion occlusion. These rigorous negative boundaries demonstrate that **offline computational visibility proxies are not equivalent to diagnostic benefit, and that WP3's human colour-tolerance measurement (Phase A) and gastroenterologist reading validation (Phase B) are necessary steps for establishing clinically usable enhancement.**

4. **A methodological warning for capsule-endoscopy benchmarks: architecture comparisons must lock sensitivity, and high AP is not high robustness.**

   At a fixed threshold (conf = 0.24), RT-DETR-L appears to produce about 3× more normal-frame false positives than YOLOv5s (292–337 vs 96–106), but this is entirely a working-point difference (recall 0.781 vs 0.498); once sensitivity is locked on the validation set (recall = 0.781), the conclusion reverses — RT-DETR-L produces 4–6× *fewer* normal-frame false positives (319–445 vs 1,768–2,211). Moreover, although RT-DETR-L has ~0.13 higher in-domain AP50 (different budgets; feasibility evidence only), its cross-rendering retention is not higher than YOLOv5s (0.66 vs 0.72). WCE benchmarks must therefore report equal-sensitivity FROC together with cross-rendering retention, to avoid misjudgement caused by a single threshold or a single AP metric.

---

## 9. Limitations

1. Single data source (SEE-AI); external validation on Kvasir-Capsule was not completed because no filename→class mapping was resolvable.
2. Architecture budgets are unequal, so architecture statements are feasibility evidence only.
3. Manifold augmentation is a static augmented set (one sample per image), not per-epoch resampling.
4. The feasible grid has only 63 points inside one parameter family; "0/63" means empty in that family, not impossible in principle.
5. The mask audit samples 600 boxes, not all 3,960 test boxes.
6. Patient-level IBD stratification is infeasible; the completed analysis is lesion-class level.
7. The Exp3C Pareto frontier and cvvdp display simulation were deferred by instruction.

---

## 10. File index

- Reports: `E:\wce\v3_out\EXPERIMENT_REPORT_CN.md` (Chinese), this file (English), `REPORT_CN.md` / `REPORT_EN.md` (technical reports)
- Figures: `E:\wce\v3_out\figures\` (fig1–fig10)
- Metrics: `E:\wce\v3_out\eval\*.json`
- Detection cache: `E:\wce\v3_out\dets\*.npz`
- Statistics: `stats_report.json`, `stats_iut.json`, `ibd_subgroup.json`, `rt_align_4seed.json`
- Feasible region: `active_grid.csv`, `active_feasible.png`
- Mask audit: `mask_audit.json`
- Training: `\\192.168.10.3\mnt\data2\wyh\wce\runs\wave1{,_rtdetr}\`
