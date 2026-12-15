# Neurocomputing Submission Preflight Check

- Manuscript: `E:\wce\v3_out\neurocomputing_submission\upload_bundle\Manuscript.pdf`
- Source: `E:\wce\v3_out\neurocomputing_submission\latex_source\Manuscript.tex`

## 1. Front matter

- Abstract words: **229** (limit 250) - **PASS**
- Keywords: **6** (Object detection; Domain shift; Test-time adaptation; Capsule endoscopy; Color calibration; Vision foundation models) - **PASS**
- Keywords containing 'and'/'of': **0**
- Abstract citations: **0**

## 2. Highlights

- Count: **5** (required 5)
- 80 chars - `Controlled WCE benchmark separates rendering effects from detector domain shift.`
- 79 chars - `Tested renderings vary within seed noise; mismatch causes 57-67% AP50 collapse.`
- 79 chars - `Frozen EndoViT stays nearly invariant (0.005 spread), isolating detector shift.`
- 70 chars - `Lab quantile TTA beats feature-level TTA, recovering up to +0.25 AP50.`
- 75 chars - `Manifold-Dyn beats HSV jitter by +0.11 off-diagonal AP50 at 0.97 retention.`
- Maximum length: **80** (limit 85)

## 3. American English and LaTeX hygiene

- `colour`: **0**
- `normalisation`: **0**
- `artefact`: **0**
- `summarise`: **0**
- `generalisation`: **0**
- `optimisation`: **0**
- `characterisation`: **0**
- `analyse`: **0**
- Total British-spelling hits in body: **0**
- Spanish inverted question mark `¿`: **0**
- Vertical bars in table column specs: **0**

## 4. Compilation and references

- Pages: **17**
- LaTeX errors: **0**
- Undefined references/citations: **0**
- `[?]` / `??` in PDF: **0**
- Overfull hbox > 10 pt: **0** (max 0.00 pt)
- Bibliography: numeric inline `thebibliography` backup; `elsarticle-num.bst` and `references.bib` supplied.
- N_target full-test AP50: **S->O 0.349, S->X 0.363, H->O 0.421** (aligned with Table 3/4).
- PDF metadata: title, author, subject, keywords set and verified - **PASS**

## 5. Figures and tables

| Figure | Width (mm) | Height (mm) | Min font (pt) | Max font (pt) | Fonts |
|---|---:|---:|---:|---:|---|
| Figure_1 | 164.5 | 87.8 | 9.00 | 9.00 | Arial-BoldMT, ArialMT |
| Figure_2 | 165.0 | 69.0 | 7.70 | 9.00 | ArialMT |
| Figure_3 | 164.0 | 72.6 | 9.00 | 9.00 | ArialMT |
| Figure_4 | 165.1 | 70.0 | 8.50 | 9.00 | ArialMT |
| Figure_5 | 95.4 | 80.2 | 9.00 | 9.00 | ArialMT |
| Figure_6 | 165.0 | 69.9 | 8.50 | 9.00 | ArialMT |

- PDF figure captions: **6/6**
- Figure pages: Figure 1->p.5, Figure 2->p.9, Figure 3->p.10, Figure 4->p.11, Figure 5->p.13, Figure 6->p.13
- Table captions above tabular body: **6/6**
- Separate table-note blocks after tabular body: **0**
- Figure 1 caption includes the deterministic rendering/no-synthesis disclosure.

## 6. 200 dpi page checks

- Rendered page images: 6
- `page_checks/page_01.png`
- `page_checks/page_05.png`
- `page_checks/page_09.png`
- `page_checks/page_11.png`
- `page_checks/page_13.png`
- `page_checks/page_16.png`
- Visual inspection: Page 1, Fig. 1 (p.5), Fig. 2 (p.9), and Fig. 4 (p.11) show 0 clipped labels and 0 overlapping text spans; Fig. 6 (p.13) shows 0 clipped labels; the Data availability URL is verified on p.16.

## 7. Author biographies

- Biographies: **2/2** (Yihao Wen, Jun Zeng)
- Word counts: **54** and **46** (limit 100)
- Portraits: **2/2** embedded, uniform 3:4 crop, 1.5 in height
- Length: **1 page**
- Placeholder text remaining: **0**

## 8. Declarations and data/code

- CRediT: **PASS**
- Competing interest: **PASS**
- Funding: **PASS**
- Generative AI: **PASS**
- Data availability: **PASS** (GitHub URL ends with `wce-color-contrast`; p.16)
- Acknowledgments: **PASS**
- dataset marker: **PASS**
- image disclosure: **PASS**

## Verdict

**PASS** (technical preflight; see the separate manual submission notes for journal-system choices).

- Upload bundle: **26 files**, **0 subdirectories**; package zip rebuilt after Table 2, FLLF, Methods, and figure revisions.
