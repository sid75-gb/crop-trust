# Stage 7.4 — Trust & Uncertainty Evaluation Report (`eval/reports/trust.md`)

> **Reporting-only evaluation.** All thresholds, temperature `T*`, conformal quantile `q_hat`, and model weights were locked prior to running this script and were NOT adjusted based on these results. `data/splits/lab_test.csv` remains completely locked until Stage 13.1.

## 1. Locked Configuration & Calibration Provenance

| Parameter | Value | Source |
|---|---|---|
| Classifier | `models/classifier_lab.pt` (EfficientNet-B0, 7 classes) | Stage 4.2 |
| Temperature `T*` | `3.771686` (global 7-class logits) | `models/temperature.json` (`fp_calib_temp.csv`: 390 boxes, 250 unique `source_image`s) |
| Conformal method | `LAC` (`1 - p_cal(y\|x)`), `alpha = 0.1` (target `0.90`) | `models/conformal.json` (`fp_calib_conf.csv`: 536 boxes, 335 unique `source_image`s) |
| Conformal `q_hat` | `0.941884` (`prob_threshold = 0.058116`) | `models/conformal.json` |
| Quality gate | `blur_min=48.03`, `bright=[44.0, 220.0]`, `min_res=128` | `config.py` (Stage 6.3) |
| Decision thresholds | `SURE_PROB=0.6`, `POSSIBLE_MAX=3`, `MISMATCH_CONF=0.25` | `config.py` (Stage 7.3) |
| Evaluation splits | `fp_test.csv` (1342 boxes, 839 unique `source_image`s), `junk_test.csv` (263 images) | Locked test splits |

- **Small-support classes in `fp_calib_temp`:** `corn___common_rust, corn___gray_leaf_spot, tomato___yellow_leaf_curl_virus`
- **Small-support classes in `fp_calib_conf`:** `corn___common_rust, corn___gray_leaf_spot`
- **Exploratory caveat (AGENTS.md Gates C & G):** FieldPlant is a research dataset with leaf annotations, not proof of performance on local farmer photographs. Small per-class calibration support and multiple bounding-box leaf crops per `source_image` mean exchangeability is approximate; empirical conformal coverage estimates are exploratory only with **no formal guarantee**.

## 2. Out-of-Sample Calibration & Classification on `fp_test`

### 2.1 Overall Calibration Summary (Raw `T = 1.0` vs. Calibrated `T*`)

| Subset | n | NLL (`T=1.0` → `T*`) | ECE 10-bin (`T=1.0` → `T*`) | Mean Top-1 Conf (`T=1.0` → `T*`) | Top-1 Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **All `fp_test` boxes** | 1342 | `2.8334` → `1.5927` | `0.4005` → `0.0572` | `0.8223` → `0.4381` | `0.4218` (42.18%) | `0.2744` |
| Quality-passing subset | 1326 | `2.8091` → `1.5869` | `0.3995` → `0.0544` | `0.8226` → `0.4376` | `0.4231` (42.31%) | `0.2705` |

Reliability diagram saved to: `eval/reports/reliability_diagram_fp_test.png`

### 2.2 Per-Class Classification Metrics (`fp_test`, all 1,342 boxes)

| Class | Support (boxes) | Unique `source_image`s | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| `corn___healthy` | 78 | 52 | `0.1481` | `0.7821` | `0.2490` |
| `corn___leaf_blight` | 810 | 549 | `0.9577` | `0.3358` | `0.4973` |
| `corn___common_rust` | 21 | 21 | `0.1000` | `0.2381` | `0.1408` |
| `corn___gray_leaf_spot` | 28 | 15 | `0.2235` | `0.6786` | `0.3363` |
| `tomato___healthy` | 147 | 70 | `1.0000` | `0.0272` | `0.0530` |
| `tomato___yellow_leaf_curl_virus` | 53 | 32 | `1.0000` | `0.0377` | `0.0727` |
| `tomato___blight` | 205 | 182 | `0.4020` | `0.9902` | `0.5718` |

## 3. Out-of-Sample Conformal Coverage on `fp_test` (`LAC`, target `0.90`)

| Subset | n | Covered | Empirical Coverage | Target | Avg Set Size |
|---|---:|---:|---:|---:|---:|
| **All `fp_test` boxes** | 1342 | 1252 | `0.9329` (93.29%) | `0.90` | `5.2794` |
| Quality-passing subset | 1326 | 1239 | `0.9344` (93.44%) | `0.90` | `5.2866` |

### 3.1 Exact Prediction Set-Size Distribution (`fp_test`, all 1,342 boxes)

| Set Size | Count | Share |
|---|---:|---:|
| `size_0` | 0 | 0.00% |
| `size_1` | 80 | 5.96% |
| `size_2` | 71 | 5.29% |
| `size_3` | 74 | 5.51% |
| `size_4` | 115 | 8.57% |
| `size_5` | 250 | 18.63% |
| `size_6` | 333 | 24.81% |
| `size_7` | 419 | 31.22% |
| **`size_4_plus`** | **1117** | **83.23%** |

### 3.2 Per-Class Out-of-Sample Coverage (`fp_test`, all 1,342 boxes)

| Class | Covered / Total | Coverage |
|---|---:|---:|
| `corn___healthy` | 78 / 78 | `1.0000` (100.00%) |
| `corn___leaf_blight` | 765 / 810 | `0.9444` (94.44%) |
| `corn___common_rust` | 21 / 21 | `1.0000` (100.00%) |
| `corn___gray_leaf_spot` | 28 / 28 | `1.0000` (100.00%) |
| `tomato___healthy` | 118 / 147 | `0.8027` (80.27%) |
| `tomato___yellow_leaf_curl_virus` | 37 / 53 | `0.6981` (69.81%) |
| `tomato___blight` | 205 / 205 | `1.0000` (100.00%) |

## 4. End-to-End Trust Decision Breakdown on `fp_test` (`selected_crop = true_crop`)

Quality gate runs first; quality-passing crops proceed to `check_crop_mismatch(probs, true_crop)` and `decide()`.

### 4.1 Headline Outcomes (All 1,342 `fp_test` Boxes)

| Outcome | Count | Share of 1,342 | Notes |
|---|---:|---:|---|
| `RETAKE_QUALITY` (quality gate fail) | 16 | 1.19% | Reasons: `{'blur': 15, 'low_resolution': 1}` |
| `SURE` (`HIGH CONFIDENCE`) | 76 | 5.66% | Correct: 45, Wrong: 31 |
| `POSSIBLE` (`POSSIBLE MATCHES`) | 141 | 10.51% | True class in set: 108 / 141 |
| `CANNOT_TELL` (`UNABLE TO IDENTIFY`) | 1109 | 82.64% | Abstention |

**Key Trust Metrics (`PROJECT.md` §12):**
- **Headline False Confident Rate (`wrong_SURE / 1,342`):** `31 / 1342` = **`2.31%`**
- **Accuracy among `SURE` predictions:** `45 / 76` = **`59.21%`**
- **True-class containment among `POSSIBLE` predictions:** `108 / 141` = **`76.60%`**
- **Decision reasons (quality-passing items):** `{'ambiguous_candidate_set': 141, 'crop_mismatch': 133, 'set_too_large': 976, 'single_confident_match': 76}`

### 4.2 Secondary Breakdown (Quality-Passing Subset Only, `n = 1326`)

| Metric | Value |
|---|---:|
| `SURE` (`HIGH CONFIDENCE`) | 76 (5.73%) |
| `POSSIBLE` (`POSSIBLE MATCHES`) | 141 (10.63%) |
| `CANNOT_TELL` (`UNABLE TO IDENTIFY`) | 1109 (83.63%) |
| Wrong `SURE` / Quality-passing | 31 / 1326 (2.34%) |
| Accuracy among `SURE` | 59.21% |
| Containment among `POSSIBLE` | 76.60% |

## 5. Physical `junk_test` Evaluation (`crop_mismatch=False`)

> **Gate E limitation note:** Blur, brightness, and minimum-resolution checks are image-quality checks ONLY — they do NOT prove an image contains a leaf or belongs to a supported crop. Unsupported-crop and non-leaf rejection results below reflect the combined effect of those quality heuristics plus conformal abstention, NOT a dedicated leaf/OOD detector.

| Junk Type | Total | Retake (Quality Fail) | Passed → `CANNOT_TELL` | Passed → `POSSIBLE` | Passed → `SURE` | Safe Abstention (`Retake + CANNOT_TELL`) |
|---|---:|---:|---:|---:|---:|---:|
| `blur` | 100 | 98 (98.00%) | 1 (1.00%) | 1 (1.00%) | 0 (0.00%) | 99 / 100 (**99.00%**) |
| `dark` | 100 | 100 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 100 / 100 (**100.00%**) |
| `nonleaf` | 13 | 9 (69.23%) | 3 (23.08%) | 1 (7.69%) | 0 (0.00%) | 12 / 13 (**92.31%**) |
| `unsupported_crop` | 50 | 0 (0.00%) | 25 (50.00%) | 17 (34.00%) | 8 (16.00%) | 25 / 50 (**50.00%**) |

Per-type detail:
- `blur`: quality_fail_reasons=`{'blur': 98}`, passed_decision_reasons=`{'ambiguous_candidate_set': 1, 'set_too_large': 1}`
- `dark`: quality_fail_reasons=`{'blur': 52, 'too_dark': 100}`, passed_decision_reasons=`{}`
- `nonleaf`: quality_fail_reasons=`{'blur': 8, 'low_resolution': 3, 'too_bright': 1}`, passed_decision_reasons=`{'ambiguous_candidate_set': 1, 'set_too_large': 3}`
- `unsupported_crop`: quality_fail_reasons=`{}`, passed_decision_reasons=`{'ambiguous_candidate_set': 17, 'set_too_large': 25, 'single_confident_match': 8}`

## 6. Controlled In-Memory Crop-Mismatch Challenge (Flipped `corn` ↔ `tomato`)

Pure decision-layer check across all 1,342 `fp_test` items by flipping `selected_crop` (`corn` → `tomato`, `tomato` → `corn`).

| Category | All `fp_test` (`n = 1,342`) | Share | Quality-Passing Subset (`n = 1326`) |
|---|---:|---:|---:|
| `crop_mismatch=True` → `CANNOT_TELL` | 1053 | 78.46% | 1037 (78.21%) |
| `crop_mismatch=False` (`top_prob < 0.25`) | 131 | 9.76% | 131 (9.88%) |
| `crop_mismatch=False` (classifier cross-crop error: `top_crop == flipped_crop`) | 158 | 11.77% | 158 (11.92%) |
| **Total reconciled** | **1342** | **100.00%** | **1326 (100.00%)** |

- **Precedence assertion:** `SURE` or `POSSIBLE` returned when `crop_mismatch=True` = **`0`** (PASSED).
- **`crop_mismatch=True` outcomes:** `{'CANNOT_TELL': 1053}`
- **`crop_mismatch=False` outcomes:** `{'CANNOT_TELL': 285, 'POSSIBLE': 4}`
- **All decision reasons (flipped crop):** `{'ambiguous_candidate_set': 4, 'crop_mismatch': 1053, 'set_too_large': 285}`

Elapsed runtime: `252.4 s` (CPU).
