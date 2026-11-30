# A Strict Benchmark of Colour and Contrast Rendering for Capsule-Endoscopy Lesion Detection

**Date**: 2026-11-29
**Data**: SEE-AI / PillCam SB3 common source (18,481 frames, 23,033 lesion boxes)
**Compute**: NVIDIA RTX 4060 Ti (local evaluation) + 2 × 3 × RTX 3090 (training)
**Scope**: shared rendering conditions O/S/L/X/H/E, H_v2 soft-mask family, augmented-training baselines (HSV_Aug, CalibManifold_Aug), dual detection architectures (YOLOv5s / RT-DETR-L), test-time adaptation and input-side photometric alignment, feasible-region and mask audits, frozen-feature probes

> This report states only measurements that are reproducible on this dataset under this protocol. Everything below is a **controlled-benchmark observation**; it makes no claim of clinical benefit and no claim of methodological superiority.

---

## 0. Executive summary

1. **Within domain, the six renderings differ by less than seed noise**: four-seed YOLOv5s test AP50 spans 0.4795–0.4831 (range 0.0036), normal-frame FP 96–106/723, and no rendering is significantly better than S after Holm correction (§10). Under "same rendering for training and test", the colour/contrast choice itself barely moves detection accuracy.
2. **Both augmented-training variants are negative in-domain, but for different reasons**: HSV_Aug 0.4432 (−0.036, and no cross-domain gain); CalibManifold_Aug 0.4464 (−0.033), but cross-rendering retention rises from **0.72 to 1.00** (O 0.225→0.433). This is a real in-domain-for-robustness trade-off, not a plain failure.
3. **The soft-mask hypothesis is not supported**: H_v2 (mask + soft release) 0.4819 ≈ baseline 0.4795 but with higher FP (107 vs 96); removing the mask is better (nomask 0.4746 vs active 0.4678). The mask audit shows only 3.7% of a lesion box is masked on average, so degradation is more plausibly a mask-boundary artefact than information loss.
4. **The architecture gap dwarfs the rendering gap**: RT-DETR-L reaches test AP50 0.605–0.618, about +0.13 over YOLOv5s, but operates at a more aggressive default point (recall 0.781 vs 0.498 at conf=0.24) and therefore has ~3× the fixed-threshold FP. **At matched sensitivity (recall = 0.781) RT instead has 4–6× fewer false positives** (RT 319–445 vs 1,768–2,211 for the six standard YOLOv5 conditions; 2,462 at the upper end if H_v2_active is included). Any architecture comparison must fix sensitivity, otherwise the conclusion flips with the threshold.
5. **Cross-rendering collapse is the dominant risk and it has a clear direction**: O (low-detail original) is the hardest target; on O an S-trained model drops from 0.61 to 0.20 (RT) or 0.48 to 0.23 (YOLO). Input-side Lab quantile alignment recovers more than half of that drop (RT, 4 seeds: S|O 0.200→0.451, H|O 0.297→0.546) with same-domain negative degradation ≤0.005; it does lose points on high-frequency E/CLAHE (H|E 0.521→0.479).
6. **"High detail + low colour error + lesion fidelity" is empty inside the parameter grid**: none of the 63 full-resolution grid points satisfies V_detail ≥ 1.25, median ΔE00 ∈ [1.5, 2.4] and lesion p95 ≤ 5.0 simultaneously.
7. **Frozen features are almost invariant to rendering**: DINOv2 linear-probe AUROC 0.9745–0.9813, EndoViT 0.9849–0.9933. The detector's cross-domain collapse therefore looks like a head/statistics shift rather than destroyed information.
8. External validation on Kvasir-Capsule could not be performed (no filename→class mapping was resolvable within the 20-minute time box) and is recorded as an open item.

---

## 1. Data and annotation

| Split | Images | Lesion boxes | Normal frames |
|---|---:|---:|---:|
| train | 12,936 | 15,322 | 4,661 |
| val | 2,773 | 3,751 | 777 |
| test | 2,772 | 3,960 | 723 |
| total | 18,481 | 23,033 | 6,161 |

- Leakage control: splits are made over **imaging clusters** (13,408 overall; 2,011 in test); no cluster crosses splits. Known duplicates (dHash + HSV histogram, similarity ≥ 0.98) are forced into the same cluster.
- Normal frames (no lesion box) are scored separately as per-frame false positives, one of the primary usability metrics.
- 12 lesion classes (angiodysplasia, erosion, stenosis, lymphangiectasia, lymph-follicle, SMT, polyp-like, bleeding, diverticulum, erythema, foreign body, vein).

---

## 2. Rendering conditions and methods

### 2.1 Shared rendering set (same frame, six photometric conditions)

![Rendering conditions](../figures/fig1_conditions.png)

> Figure 1: nine conditions on one frame; the top two rows are the six shared renderings, the bottom row is the H_v2 family (including the mask ablation).

| Condition | Meaning |
|---|---|
| O | original frame (uncorrected) |
| S | calibrated colour (RP calibration, λ=1) |
| L | tone curve only (chroma preserved) |
| X | chroma correction only (tone preserved) |
| H (H_v1) | jointly interpolated linear luma–chroma control points between original O and calibrated S (no spatial detail filtering; per the 2026-11-04 Technical Note) |
| E | S + CLAHE (L* channel, clipLimit=1.0) |

> Note: H_v1's detail term uses **jointly fitted linear control points**, whereas H_v2_active uses a **true FLLF** (local Laplacian, N=16, 5 levels, β=1.0). They are different operators and must not be conflated in cross-condition comparisons.

All conditions are deterministic functions of the same source frame, so the 6×6 "training domain × test rendering" matrix is pixel-aligned.

### 2.2 H_v2 family (soft mask and release)

- Specular/bile/FOV masking followed by **masked release**: masked regions are refilled from a low-pass version to avoid hard boundaries.
- H_v2_active uses parameters at the edge of the feasible region (λ=0.85, η=0.90, α_llf=0.45, σ_r=0.12), giving V_detail 1.83× and lesion p95 4.87.
- Difference from H_v1: H_v2_active's detail term is a **true FLLF** (local Laplacian, N=16, 5 levels, β=1.0, exact residual reconstruction), while H_v1 uses jointly fitted linear control points; the two are not two parameter points of one method.
- H_v2_active-nomask is the **mask-free** ablation of the same parameters.

### 2.3 Augmented training

- **HSV_Aug**: random HSV perturbation during training (default colour-augmentation control).
- **CalibManifold_Aug**: per-image sampling of λ~U(0,1), η~U(0.3,1) and a row-normalised 3×3 CCM perturbation (σ=0.04 diagonal, σ=0.02 off-diagonal); 12,936 images rendered offline once; val/test fixed to S for a consistent zero-shot protocol.
  - Engineering compromise: one manifold sample per image (a static augmented set), not per-epoch resampling; this matters when interpreting the result.

### 2.4 Detection and evaluation protocol

- YOLOv5s: img 576, batch 64, 100 epochs, `patience=0`, mosaic/HSV/mixup off, cosine LR, seeds 42/1024/2025/3407.
- RT-DETR-L: COCO-pretrained `rtdetr-l.pt`, img 640, batch 32, 50 epochs, AMP, lr 1e-4, same seed set.
- Inference: conf=0.001, NMS IoU=0.6, max_det=300; thresholds applied offline.
- Primary working point: conf=0.24; an **equal-sensitivity** analysis is reported in §7.
- Metrics: AP50, AP50-95, normal-frame FP/723, FROC.

> Implementation fix worth recording: ultralytics `RTDETR.predict` expects **BGR** numpy input. The early version fed RGB, which collapsed confidences (AP50≈0.05); after the fix the numbers agree with the training logs. All RT numbers here are post-fix.

---

## 3. Main results (YOLOv5s, four seeds)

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
| H_v2 (soft mask) | 3 | 0.4819 ± 0.0091 | 107 |
| H_v2_active | 4 | 0.4678 ± 0.0046 | 94 |
| H_v2_active-nomask | 4 | 0.4746 ± 0.0048 | 92 |
| **CalibManifold_Aug** | 4 | **0.4464 ± 0.0103** | 107 |

**Reading**: the six standard conditions differ by less than seed-to-seed variance, so "which rendering" is not a performance lever in-domain; both augmented-training variants fall clearly below every standard condition — a stable negative result.

---

## 4. Dual architecture: RT-DETR-L

![RT-DETR](../figures/fig3_rtdetr_results.png)

| Condition | Seeds | test AP50 | Normal-frame FP |
|---|---:|---:|---:|
| O | 4 | 0.6051 ± 0.0090 | 294 |
| S | 4 | 0.6127 ± 0.0110 | 337 |
| L | 3 | 0.6092 ± 0.0197 | 298 |
| X | 3 | 0.6179 ± 0.0154 | 292 |
| H_v1 | 4 | 0.6153 ± 0.0080 | 298 |
| E | 3 | 0.6125 ± 0.0077 | 304 |

**Two facts that must be read together**:

1. RT's AP50 is ~0.13 higher than YOLOv5 and stable across all six renderings (sd ≤ 0.02);
2. RT's fixed-threshold FP is ~3× YOLOv5's — not because it is worse, but because it sits at a **different operating point** (§7).

The budgets differ (640 px / 50 ep / COCO-pretrained vs 576 px / 100 ep / COCO-initialised), so the gap cannot be attributed to architecture alone. Here it is evidence of *heterogeneous-architecture feasibility*, nothing stronger.

---

## 5. Cross-rendering matrices

![Cross-rendering](../figures/fig4_cross_rendering.png)

### 5.1 YOLOv5s (baseline, seed 42)

| Train \ Test | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | **0.473** | 0.223 | 0.282 | 0.303 | 0.260 | 0.247 |
| S | 0.225 | **0.477** | 0.395 | 0.249 | 0.449 | 0.393 |
| H_v2 | 0.165 | 0.452 | 0.344 | 0.240 | 0.433 | 0.385 |
| H_v2_active | 0.254 | 0.393 | 0.326 | 0.322 | 0.418 | 0.446 |

### 5.2 RT-DETR-L (mean of seeds)

| Train \ Test | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | **0.605** | 0.234 | 0.355 | 0.403 | 0.320 | 0.312 |
| S | 0.200 | **0.612** | 0.489 | 0.291 | 0.575 | 0.465 |
| H | 0.297 | 0.602 | 0.509 | 0.446 | **0.615** | 0.521 |

### 5.3 Cross-rendering matrices of the augmented models (4 / 3 seeds)

| Model | O | S | L | X | H | E | in-domain (own) | off-diagonal mean | retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S (baseline) | 0.225 | **0.477** | 0.395 | 0.249 | 0.449 | 0.393 | 0.477 | 0.342 | 0.72 |
| H_v2 | 0.165 | 0.452 | 0.344 | 0.240 | 0.433 | 0.385 | 0.482 | 0.337 | 0.70 |
| H_v2_active | 0.254 | 0.393 | 0.326 | 0.322 | 0.418 | 0.446 | 0.468 | 0.360 | 0.77 |
| HSV_Aug | 0.272 | **0.443** | 0.335 | 0.335 | 0.435 | 0.348 | 0.443 | 0.345 | 0.78 |
| **CalibManifold_Aug** | **0.433** | **0.446** | **0.447** | **0.458** | **0.465** | **0.419** | 0.446 | **0.444** | **1.00** |

(Retention = off-diagonal mean / diagonal; entries are seed means of test AP50 per condition, CalibManifold n=4, HSV n=3, others seed 42.)

**This is the most useful finding of the round**:

- the clean S model retains only **72%** of its accuracy when the rendering changes, and just 47% on O (0.477→0.225);
- **CalibManifold_Aug has an off-diagonal mean of 0.444 versus 0.446 in-domain (retention 1.00)**; O rises from 0.225 to 0.433 (+0.21);
- the price is −0.033 in-domain (0.477→0.446);
- HSV_Aug loses in-domain (−0.034) without buying cross-domain robustness (retention 0.78, same as baseline).

The previous section's "manifold is a negative result" must therefore be qualified: **it is negative in-domain, but it is currently the only variant close to rendering-invariant cross-domain**. This is a trade-off, not a plain failure.



- the diagonal is strongest; off-diagonal cells lose 0.10–0.45;
- **O is the hardest domain in both directions**: trained elsewhere, O-testing collapses (0.13–0.30); trained on O, other domains are also worst (0.23–0.40);
- **X (chroma-only) hurts S-trained models** (0.249 YOLO / 0.291 RT) more than H-trained ones (0.379→0.446);
- RT's absolute cross-domain level is higher, but the relative drop is comparable.

---

## 6. Test-time adaptation and input-side alignment

![Alignment](../figures/fig6_input_alignment.png)

Method: map the target rendering's Lab per-channel quantiles back to the model's training-domain quantiles (`fit_input_alignment` + `apply_input_alignment`); no weights are updated. The same-domain criterion is **no negative degradation beyond 0.005**; all three RT same-domain checks pass (O|O +0.002, S|S 0.000, H|H −0.003). Cross-domain behaviour is not monotone — E/CLAHE loses points, see 6.2.

### 6.1 YOLOv5s (baseline → aligned)

| Train | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | 0.473→0.472 | 0.223→**0.338** | 0.282→**0.342** | 0.303→**0.450** | 0.260→**0.415** | 0.247→0.259 |
| S | 0.225→**0.355** | 0.477→0.474 | 0.395→**0.451** | 0.249→**0.368** | 0.449→0.455 | 0.393→**0.434** |
| H_v2 | 0.165→**0.388** | 0.452→0.470 | 0.344→**0.443** | 0.240→**0.397** | 0.433→0.473 | 0.385→0.411 |

### 6.2 RT-DETR-L (4-seed mean ± sd, baseline → aligned)

| Train | O | S | L | X | H | E |
|---|---:|---:|---:|---:|---:|---:|
| O | 0.605±0.009 → 0.607±0.010 | 0.234±0.060 → **0.408±0.015** | 0.355±0.051 → **0.410±0.022** | 0.403±0.034 → **0.565±0.012** | 0.320±0.065 → **0.526±0.009** | 0.312±0.048 → 0.295±0.021 |
| S | 0.200±0.073 → **0.451±0.003** | 0.612±0.012 → 0.612±0.013 | 0.489±0.021 → **0.570±0.006** | 0.291±0.031 → **0.457±0.021** | 0.575±0.012 → 0.580±0.009 | 0.465±0.024 → **0.545±0.008** |
| H | 0.297±0.143 → **0.546±0.013** | 0.602±0.019 → 0.587±0.015 | 0.509±0.024 → **0.529±0.012** | 0.446±0.059 → **0.552±0.011** | 0.615±0.010 → 0.612±0.007 | 0.521±0.033 → 0.479±0.043 |

**Points (4-seed)**:

- alignment mainly repairs *invertible photometric shifts*: O, S and L gain most (+0.02 to +0.25);
- **variance collapses as well**: H|O sd drops from 0.143 to 0.013 and S|O from 0.073 to 0.003 — alignment turns a luck-dependent cross-domain result into a stable one;
- it loses points on the high-frequency condition (E/CLAHE): H|E 0.521→0.479 (−0.042), O|E 0.312→0.295 (−0.017);
- the same-domain criterion (no negative degradation beyond 0.005) holds: O|O +0.002, S|S 0.000, H|H −0.003;
- **RT also improves markedly on X** (S|X 0.291→0.457, H|X 0.446→0.552) while YOLO gains less (0.249→0.368). This architecture difference is reported as an open question, not as an advantage.

---

## 7. Equal-sensitivity comparison

![Equal sensitivity](../figures/fig5_equal_sensitivity.png)

At conf=0.24 the two architectures are not at the same operating point: YOLOv5s recall = 0.498, RT-DETR recall = 0.781. Matching both at **recall = 0.781** (threshold from val, FP on test):

| Model | Matched τ | Normal-frame FP (723 frames) |
|---|---:|---:|
| RT S_s42 | 0.241 | **322** |
| RT O_s42 | 0.219 | **319** |
| RT H_s42 | 0.223 | **373** |
| RT X_s42 | 0.217 | **366** |
| RT L_s42 | 0.209 | **445** |
| RT E_s42 | 0.206 | **425** |
| YOLOv5s O_s42 | 0.073 | 1,798 |
| YOLOv5s S_s42 | 0.069 | 2,211 |
| YOLOv5s L_s42 | 0.070 | 2,055 |
| YOLOv5s X_s42 | 0.071 | 1,901 |
| YOLOv5s H_s42 | 0.076 | 1,768 |
| YOLOv5s E_s42 | 0.075 | 1,837 |

**Conclusion**: RT's AP advantage is not an artefact of "box spam" — at equal sensitivity it has 4–6× fewer false positives. Conversely, YOLOv5's low FP at conf=0.24 is bought with lower recall. All main tables therefore report both operating points.

> Scope note: the six standard YOLOv5 conditions give 1,768–2,211 equal-sensitivity FP; H_v2_active gives 2,462 at the same recall, the highest on the YOLOv5 side. The range quoted in the summary refers to the former; 2,462 is supplementary.

---

## 8. Feasible region and mask audit

### 8.1 Feasible region (63-point full-resolution grid)

![Feasible region](../figures/fig8_feasible_region.png)

| Quantity | Grid range | Constraint |
|---|---:|---|
| median ΔE00 | 0.71 – 1.57 | ∈ [1.5, 2.4] |
| V_detail ratio | 1.07 – 1.33 | ≥ 1.25 |
| lesion p95 ΔE00 | 2.55 – 8.83 | ≤ 5.0 |
| jointly satisfied | **0 / 63** | — |

**Interpretation**: inside this parameter family, "enough detail gain" and "acceptable colour error" cannot hold at once; pushing V_detail up necessarily violates the lesion colour bound. This is a **structural boundary of the family**, not insufficient optimisation.

### 8.2 Mask audit (600 lesion boxes)

![Mask audit](../figures/fig7_mask_audit.png)

| Statistic | Value |
|---|---:|
| mean masked fraction of lesion box | 3.7% |
| median | 0.0% |
| p90 | 15.5% |
| boxes with >10% masked | 15.2% |
| boxes with >30% masked | 2.2% |

**Conclusion**: masking barely covers lesions, so the H_v2 family's behaviour cannot be explained by occluding lesions; boundary artefacts that perturb local texture statistics are the more likely mechanism — consistent with nomask > active.

---

## 9. Frozen-feature probes (Exp2A)

Same lesion/normal patches (300 each), frozen backbone + linear probe:

| Rendering | DINOv2 AUROC | EndoViT AUROC |
|---|---:|---:|
| O | 0.9745 | 0.9933 |
| S | 0.9813 | 0.9849 |
| L | 0.9798 | 0.9857 |
| X | 0.9761 | 0.9920 |
| H | 0.9806 | 0.9874 |
| E | 0.9772 | 0.9933 |

**Interpretation**: foundation-model features are nearly invariant to rendering while detectors collapse across domains — evidence that the collapse is a head/batch-statistics shift rather than destroyed image information. This is the mechanistic counterpart of the alignment gains above.

---

### 9.1 Subgroup analysis over the four IBD-related lesion classes

Using the four IBD-related lesion classes available in the SEE-AI annotations (Angiodysplasia, Erosion, Bleeding, Redness = erythema), the cached detections are re-scored per class; each condition is compared with S via imaging-cluster paired bootstrap (B=400), with Holm applied within each class over the condition family.

**YOLOv5s (test AP50)**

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
| H_v2_active-nomask | 0.423 | 0.645 | 0.539 | 0.243 |
| CalibManifold_Aug | 0.401 | 0.631 | 0.494 | 0.229 |

**RT-DETR-L (test AP50, seed mean)**

| Condition | Angiodysplasia | Erosion | Bleeding | Redness |
|---|---:|---:|---:|---:|
| S | 0.490 | 0.746 | 0.662 | 0.478 |
| O | 0.481 | 0.743 | 0.637 | 0.514 |
| L | 0.490 | 0.732 | 0.644 | 0.525 |
| X | 0.449 | 0.755 | 0.628 | 0.526 |
| H | 0.504 | 0.758 | 0.648 | 0.509 |
| E | 0.470 | 0.743 | 0.646 | 0.494 |

**Holm result**: of the 40 YOLO contrasts only **HSV on Bleeding** survives (Δ=−0.125, p<0.001, Holm<0.001); all others are non-significant, and none of the 20 RT contrasts survives. The main-table differences are therefore not driven by a single IBD-related class — apart from HSV's clear damage to the bleeding class, class-level behaviour follows the overall result.

> Note: this is a **lesion-class subgroup**, not a patient-level IBD disease subgroup. The manifest carries no Crohn/UC diagnosis field, so patient-level IBD stratification remains impossible (see §12).

## 10. Statistical testing

- Unit: **imaging cluster**; paired bootstrap (1,000 resamples) on both val and test;
- Checkpoints: seed-42 models for the paired contrasts (four-seed means are in §3–4);
- Interval: 95% percentile interval of ΔAP50;
- Multiplicity: Holm correction over the family of 10 contrasts;
- IUT: val and test as co-primary endpoints, `p_IUT = max(p_val, p_test)`, then Holm.

| Contrast | ΔAP50 (test) | 95% CI | p | Holm | IUT p (val∩test) | IUT Holm |
|---|---:|---|---:|---:|---:|---:|
| H_v2_active vs S | −0.0045 | [−0.0192, +0.0111] | 0.518 | 0.864 | 0.518 | 1.000 |
| H_v2_active-nomask vs S | +0.0108 | [−0.0043, +0.0259] | 0.148 | 0.592 | 0.918 | 1.000 |
| H_v2 vs S | +0.0179 | [+0.0002, +0.0350] | 0.048 | 0.288 | 0.770 | 1.000 |
| **HSV vs S** | **−0.0366** | **[−0.0603, −0.0147]** | **0.002** | **0.020** | **0.002** | **0.020** |
| **CalibManifold_Aug vs S** | **−0.0349** | **[−0.0569, −0.0121]** | **0.002** | **0.020** | **0.002** | **0.020** |
| H vs S | +0.0196 | [+0.0032, +0.0378] | 0.016 | 0.128 | 0.112 | 0.896 |
| L vs S | +0.0154 | [−0.0005, +0.0313] | 0.064 | 0.320 | 0.528 | 1.000 |
| X vs S | +0.0067 | [−0.0080, +0.0218] | 0.432 | 0.864 | 0.432 | 1.000 |
| E vs S | +0.0175 | [+0.0023, +0.0334] | 0.032 | 0.224 | 0.178 | 1.000 |
| O vs S | +0.0106 | [−0.0043, +0.0273] | 0.180 | 0.592 | 0.302 | 1.000 |

**RP §4 IUT (equal sensitivity, two co-primary endpoints)**

Thresholds are locked on val at S's sensitivity (S val recall = 0.498 at conf=0.24); test-side inference uses imaging-cluster paired bootstrap (B=2000) to test:

- (a) the 95% CI **upper bound of the normal-frame FP ratio (cond/S) < 1.0**;
- (b) the 95% CI **lower bound of the lesion-frame sensitivity difference (cond−S) > −0.02**;
- IUT p = max(p_fp, p_sens), then Holm across the 10 conditions.

| Condition | τ (val-locked) | test sensitivity (cond / S) | Δsensitivity [95% CI] | FP ratio [95% CI] | p_IUT | Holm |
|---|---:|---:|---|---|---:|---:|
| H_v2_active | 0.243 | 0.486 / 0.500 | −0.014 [−0.028, −0.002] | 1.138 [0.931, 1.441] | 0.915 | 1.000 |
| H_v2_active-nomask | 0.236 | 0.501 / 0.500 | +0.001 [−0.014, +0.014] | 1.092 [0.881, 1.353] | 0.815 | 1.000 |
| H_v2 | 0.247 | 0.503 / 0.500 | +0.003 [−0.010, +0.018] | 1.000 [0.766, 1.246] | 0.522 | 1.000 |
| HSV | 0.224 | 0.497 / 0.500 | −0.003 [−0.015, +0.011] | 1.115 [0.903, 1.373] | 0.852 | 1.000 |
| CalibManifold_Aug | 0.222 | 0.503 / 0.500 | +0.003 [−0.010, +0.016] | **1.483 [1.149, 1.983]** | 0.999 | 1.000 |
| H | 0.252 | 0.497 / 0.500 | −0.003 [−0.015, +0.010] | 0.954 [0.762, 1.179] | 0.346 | 1.000 |
| L | 0.252 | 0.490 / 0.500 | −0.010 [−0.020, +0.001] | 0.943 [0.704, 1.200] | 0.315 | 1.000 |
| X | 0.253 | 0.490 / 0.500 | −0.010 [−0.021, +0.001] | 0.851 [0.653, 1.069] | 0.092 | 0.920 |
| E | 0.250 | 0.501 / 0.500 | +0.001 [−0.011, +0.012] | 1.046 [0.793, 1.338] | 0.649 | 1.000 |
| O | 0.249 | 0.488 / 0.500 | −0.012 [−0.024, −0.001] | 1.057 [0.798, 1.393] | 0.688 | 1.000 |

**IUT result**: **no condition passes both criteria**. The closest is X (FP ratio 0.85, sensitivity −0.010), but the FP-ratio upper bound (1.069 > 1.0) and the sensitivity lower bound (−0.021 < −0.02) both just miss. CalibManifold_Aug is the only condition significantly worse on the FP side (ratio 1.483 [1.149, 1.983]). Under this strict two-endpoint criterion, equivalence with S cannot be demonstrated — only "better" can be rejected.

**ΔAP50 result**: after Holm correction, **only the two negative results survive** (HSV −0.0366, manifold −0.0349, p_Holm = 0.020). Every other contrast — including H's +0.0196 — is non-significant under multiplicity control, consistent with "the six renderings differ by less than seed noise" rather than "one rendering is better". H_v2_active differs from S by −0.0045 with a CI crossing zero, reinforcing that the mask route yields no gain.

---

## 11. Negative results (explicit)

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1: soft mask + detail release improves detection at controlled colour error | **not supported** | H_v2 0.4819 ≈ S 0.4795 with higher FP; active 0.4678 worse |
| H2: the soft mask degrades performance by occluding lesions | **not supported** | the mask covers only 3.7% of lesion boxes; together with nomask > active (0.4746 vs 0.4678), degradation more likely comes from mask-boundary artefacts |
| H3: online manifold augmentation improves cross-domain generalisation | **not supported in-domain / supported cross-domain** | in-domain 0.4464 vs S 0.4795; retention 1.00 vs 0.72, O 0.433 vs 0.225 |
| H4: HSV augmentation is an effective control | **not supported** | 0.4432, below all standard conditions |
| H5: high detail + low colour error + lesion fidelity can coexist | **not supported** | 0/63 grid points feasible |
| H6: RT-DETR's AP comes from over-detection | **not supported** | at equal sensitivity RT has 4–6× fewer FP |

---

## 12. Limitations

1. **Unequal training budgets**: RT-DETR 640/50 ep/COCO-pretrained vs YOLOv5 576/100 ep; architecture statements are feasibility evidence only.
2. **Single source**: SEE-AI only; external validation on Kvasir-Capsule was not possible (no filename→class mapping) and is recorded as open.
3. **The manifold augmentation is a static augmented set** (one sample per image), not per-epoch resampling; the negative result does not extend to dynamic manifold augmentation.
4. **The feasible grid has 63 points** inside one parameter family; "0/63" means "empty in this family", not "impossible in principle".
5. **Mask audit sampled 600 boxes**, not all 3,960 test boxes.
6. **Patient-level IBD subgrouping remains infeasible**: the manifest has no Crohn/UC diagnosis field. This report instead performs a class-level subgroup analysis over the four IBD-related lesion classes (Angiodysplasia, Erosion, Bleeding, Redness, §9.1); that is not a substitute for patient-level stratification, and with diagnosis labels the pre-registered four-subgroup Holm correction should be redone.
7. Display simulation (cvvdp) and the Exp3C Pareto frontier were deferred by instruction and are not part of this report.

---

## 13. Conclusions

Under strict cluster isolation, four seeds, two heterogeneous architectures and an equal-sensitivity protocol, this benchmark separates "rendering change" from "train/deploy domain mismatch".

1. **Problem framing**: the leverage of WCE colour engineering is **cross-rendering robustness, not in-domain AP**. With matched rendering, the six schemes differ by less than seed noise (0.0036; none significant after Holm); yet the baseline retains only 72% (YOLO) / 66% (RT) across renderings and drops to 0.200–0.225 on O. Frozen foundation features (DINOv2 0.975–0.981, EndoViT 0.985–0.993) are almost invariant to rendering, so the collapse comes from **head/statistics shift, not destroyed information**.
2. **Two complementary fixes**: deployment-side input Lab alignment needs no retraining, satisfies the same-domain criterion (≤0.005 negative degradation) and recovers more than half of the drop (S|O 0.200→0.451) while compressing the variance by an order of magnitude (sd 0.073→0.003); training-side CalibManifold_Aug pays −0.033 in-domain for a retention of 1.00 (O 0.225→0.433), whereas HSV_Aug loses in-domain (−0.036) with no cross-domain gain (0.78) and significantly damages the bleeding class (Δ=−0.125, Holm<0.001). This is a clear in-domain/robustness trade-off, not a plain failure.
3. **Structural boundary**: no point in the 63-point grid satisfies high detail, target colour error and lesion fidelity together; the soft mask covers only 3.7% of lesions yet performs worse than nomask (0.4678 vs 0.4746), i.e. boundary artefacts; under the strict two-endpoint IUT no scheme passes the superiority criterion. **Offline visibility proxies are not diagnostic benefit; WP3 human tolerance and reader validation are indispensable.**
4. **Methodological warning**: architecture comparison must fix sensitivity. RT-DETR's 3× fixed-threshold FP is a working-point artefact (recall 0.781 vs 0.498); at equal sensitivity it has 4–6× fewer FP (319–445 vs 1,768–2,211). Its AP is +0.13 but its retention is not better (0.66 vs 0.72). WCE benchmarks should report equal-sensitivity FROC together with retention.

---

## 14. Reproduction

- Code: `E:\wce\wce_v3\scripts\` (`train_one.sh`, `train_rtdetr.py`, `infer_rtdetr.py`, `eval_condition.py`, `exp2b_global.py`, `rt_input_align.py`, `make_report_assets.py`, `stats_report.py`)
- Detection cache: `E:\wce\v3_out\dets\*.npz` (conf=0.001)
- Metrics: `E:\wce\v3_out\eval\*.json`
- Figures: `E:\wce\v3_out\figures\` (fig1–fig8)
- Feasible region: `E:\wce\v3_out\active_grid.csv`, `active_feasible.png`
- Mask audit: `E:\wce\v3_out\mask_audit.json`
- Statistics: `E:\wce\v3_out\stats_report.json`
- Servers: `\\192.168.10.3\mnt\data2\wyh\wce\runs\wave1{,_rtdetr}\` (checkpoints and training logs)
