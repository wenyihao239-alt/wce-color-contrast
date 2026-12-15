# Model x rendering x seed completion matrix

Counts are the number of independent training seeds with a strict-protocol test
evaluation JSON in the V3 audit cache. Seeds are 42, 1024, 2025, 3407.

| Model (code key) | Paper name | O | S | L | X | H | E | Own |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv5s `S` | S | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| YOLOv5s `H_v2` | D-mild | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| YOLOv5s `H_v2_active` | D-FLLF | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| YOLOv5s `H_v2_active-nomask` | D-FLLF-nm | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| YOLOv5s `HSV` | HSV-Aug | 3 | 4 | 3 | 3 | 3 | 3 | 4 |
| YOLOv5s `CalibManifold_Aug` | Manifold-Aug | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| YOLOv5s `ManifoldDyn` | Manifold-Dyn | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| RT-DETR-L `O` | O | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| RT-DETR-L `S` | S | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| RT-DETR-L `H` | H | 4 | 4 | 4 | 4 | 4 | 4 | 4 |

Notes:

- `HSV-Aug` has **four seeds for its in-domain S evaluation** (42, 1024, 2025,
  3407; seed-3407 file `wave1_HSV_s3407_test.json`) and **three seeds for the
  cross-rendering cells** (42, 1024, 2025; `xaug_HSV_s*_*.json`). The seed-3407
  cross-rendering checkpoints were not produced, so Table 2's HSV-Aug
  off-diagonal mean averages three seeds while its own-domain entry/Table 1
  average uses four. No values are imputed.
- `D-mild` (`H_v2`) seed 3407 uses the `wave1_H_v2_s3407_test.json` naming
  convention, matching its in-domain test evaluation.
- `Manifold-Dyn` cross-rendering cells are the `ms_ManifoldDyn_s*_*.json`
  exports; its S column is the matched cell and is excluded from the
  off-diagonal mean.
- `CalibManifold_Aug` (`Manifold-Aug`) uses S as the matched column in Table 2.
