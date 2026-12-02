# Paper assets manifest

## Files

| File | Size (bytes) |
|---|---:|
| figures/fig1_conditions_mask_audit.pdf | 1429460 |
| figures/fig1_conditions_mask_audit.png | 1663563 |
| figures/fig2_decoupling_overview.pdf | 35348 |
| figures/fig2_decoupling_overview.png | 405956 |
| figures/fig3_remedies_tradeoff.pdf | 29385 |
| figures/fig3_remedies_tradeoff.png | 361246 |
| figures/fig4_equal_sensitivity_froc.pdf | 69535 |
| figures/fig4_equal_sensitivity_froc.png | 290370 |
| figures/fig5_feasible_frontier.pdf | 23757 |
| figures/fig5_feasible_frontier.png | 169930 |
| figures/fig6_ibd_subgroups.pdf | 24463 |
| figures/fig6_ibd_subgroups.png | 244518 |
| tables/tab1_main_indomain.tex | 6334 |
| tables/tab1_main_indomain.md | 5601 |
| tables/tab1_main_indomain.csv | 5093 |
| tables/tab2_cross_rendering_fixed.tex | 6060 |
| tables/tab2_cross_rendering_fixed.md | 5104 |
| tables/tab2_cross_rendering_fixed.csv | 4697 |
| tables/tab3_tta_comparison.tex | 5602 |
| tables/tab3_tta_comparison.md | 4975 |
| tables/tab3_tta_comparison.csv | 4608 |
| tables/tab4_stats_iut.tex | 6767 |
| tables/tab4_stats_iut.md | 6074 |
| tables/tab4_stats_iut.csv | 5483 |
| tables/tab5_ibd_subgroups.tex | 5743 |
| tables/tab5_ibd_subgroups.md | 5228 |
| tables/tab5_ibd_subgroups.csv | 4817 |

All assets present and non-empty: **True**

## Table 2 fix (H_v2 / H_v2_active)

- `H_v2`: S column = **0.452** (true cross-domain), off-diagonal mean = **0.3364**, retention = **0.6891**
- `H_v2_active`: S column = **0.393** (true cross-domain), off-diagonal mean = **0.3597**, retention = **0.7746**

## Table 3 sources

- Zero-Adapt / Shallow AdaBN / AQR / Input: cached Exp2B results (corrected two-pass protocol) where available.
- TTN: recomputed locally with batch BN statistics on a shuffled stream.
- H$_{v1}$ pairs (H|H, H|O, H|E): computed locally with the same pipeline.

| Pair | Zero-Adapt | TTN | Shallow AdaBN | Global AQR | Input Lab |
|---|---:|---:|---:|---:|---:|
| O$\to$O | 0.473 | 0.427 | 0.466 | 0.442 | 0.472 |
| S$\to$S | 0.477 | 0.437 | 0.453 | 0.445 | 0.473 |
| H$\to$H | 0.488 | 0.435 | 0.467 | 0.459 | 0.484 |
| O$\to$S | 0.223 | 0.282 | 0.274 | 0.218 | 0.337 |
| S$\to$O | 0.225 | 0.305 | 0.303 | 0.241 | 0.355 |
| S$\to$X | 0.249 | 0.325 | 0.331 | 0.278 | 0.368 |
| H$\to$O | 0.287 | 0.362 | 0.383 | 0.295 | 0.423 |
| H$\to$E | 0.420 | 0.388 | 0.410 | 0.408 | 0.383 |

## Consistency checks

- Maximum absolute difference between table means and values recomputed from `eval/*.json`: **0.00e+00** (0 when identical).
- Cross-rendering cells are read from cached JSON without transformation; retention is recomputed from those cells.
- Equal-sensitivity FP are recomputed from `dets/*.npz` at recall 0.781.
