# Stage 6.2 — Image Quality Gate Threshold Tuning (Report-Only)

> **Rule 8 / Test-Lock Notice:** Only `data/splits/fp_calib_quality.csv` (412 leaf crops) and `data/splits/junk_calib.csv` (263 images) were read. `lab_test`, `fp_calib_temp`, `fp_calib_conf`, `fp_test`, and `junk_test` were **NOT** read. `config.py` has **NOT** been modified yet.

> **Gate E Limitation:** `blur`, `brightness`, and `resolution` are image-quality checks ONLY. `nonleaf` (13) and `unsupported_crop` (50) were **NOT** used to tune thresholds and are reported descriptively only. Do not claim reliable leaf or unsupported-crop rejection from these checks.

## 1. Distribution Summary

### Blur (`blur_laplacian_var`, resized grayscale @ 224×224)
| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp_calib_quality` | 412 | 6.37 | 16.55 | 143.67 | 209.38 | 773.11 | 2374.31 | 3143.64 | 3926.70 | 5549.00 |
| `junk_calib[blur]` | 100 | 1.96 | 2.20 | 2.70 | 2.86 | 4.77 | 9.34 | 12.92 | 39.07 | 46.55 |
| `junk_calib[dark]` | 100 | 2.13 | 4.07 | 10.13 | 16.04 | 52.52 | 136.70 | 168.32 | 249.94 | 270.04 |
| `junk_calib[nonleaf]` | 13 | 0.82 | 1.17 | 2.59 | 4.38 | 40.66 | 360.59 | 438.12 | 454.56 | 458.67 |
| `junk_calib[unsupported_crop]` | 50 | 41.48 | 42.70 | 113.70 | 177.56 | 941.61 | 2168.21 | 2358.02 | 2995.65 | 3527.30 |

### Brightness (`brightness_mean`, native grayscale [0–255])
| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp_calib_quality` | 412 | 58.52 | 72.07 | 87.11 | 94.83 | 126.86 | 153.32 | 160.79 | 174.22 | 178.22 |
| `junk_calib[blur]` | 100 | 58.52 | 66.98 | 86.68 | 92.26 | 122.43 | 148.04 | 153.39 | 160.68 | 177.49 |
| `junk_calib[dark]` | 100 | 17.60 | 20.09 | 22.33 | 23.51 | 31.78 | 38.30 | 39.93 | 43.67 | 43.70 |
| `junk_calib[nonleaf]` | 13 | 36.36 | 36.73 | 38.18 | 43.22 | 83.28 | 141.49 | 164.96 | 191.57 | 198.23 |
| `junk_calib[unsupported_crop]` | 50 | 82.04 | 84.22 | 91.38 | 99.59 | 121.49 | 146.07 | 150.03 | 165.08 | 169.72 |

### Native Resolution (`min_dim`, pre-resize)
| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp_calib_quality` | 412 | 172.00 | 231.54 | 360.65 | 476.40 | 1205.00 | 2265.40 | 2639.15 | 3073.12 | 3405.00 |

## 2. Candidate Thresholds (Youden's J Optimization)

| Rule | `QUALITY_BLUR_MIN` | `QUALITY_BRIGHTNESS_MIN` | `QUALITY_BRIGHTNESS_MAX` (sanity) | `QUALITY_MIN_RESOLUTION` (sanity) |
|---|---:|---:|---:|---:|
| Individual `good_pass >= 0.90` | `48.03` | `44.0` | `220.0` | `128` |
| Individual `good_pass >= 0.95` | `48.03` | `44.0` | `220.0` | `128` |

- **Blur @ `good_pass >= 0.90`:** threshold=`48.03`, good_pass=`0.9806`, blur_flag=`1.0000`, J=`0.9806`
- **Blur @ `good_pass >= 0.95`:** threshold=`48.03`, good_pass=`0.9806`, blur_flag=`1.0000`, J=`0.9806`
- **Dark @ `good_pass >= 0.90`:** threshold=`44.0`, good_pass=`1.0000`, dark_flag=`1.0000`, J=`1.0000`
- **Dark @ `good_pass >= 0.95`:** threshold=`44.0`, good_pass=`1.0000`, dark_flag=`1.0000`, J=`1.0000`

### Blur Sweep Sample (`fp_calib_quality` vs. `junk_calib[blur]` ONLY)
| Threshold | Good Pass Rate | Blur Flag Rate | Youden's J |
|---:|---:|---:|---:|
| 1.55 | 1.0000 | 0.0000 | 0.0000 |
| 40.28 | 0.9830 | 0.9900 | 0.9730 |
| 79.02 | 0.9757 | 1.0000 | 0.9757 |
| 117.75 | 0.9709 | 1.0000 | 0.9709 |
| 156.48 | 0.9393 | 1.0000 | 0.9393 |
| 195.22 | 0.9223 | 1.0000 | 0.9223 |
| 233.95 | 0.8859 | 1.0000 | 0.8859 |
| 272.68 | 0.8689 | 1.0000 | 0.8689 |
| 311.41 | 0.8398 | 1.0000 | 0.8398 |
| 350.15 | 0.7985 | 1.0000 | 0.7985 |

### Brightness Sweep Sample (`fp_calib_quality` vs. `junk_calib[dark]` ONLY)
| Threshold | Good Pass Rate | Dark Flag Rate | Youden's J |
|---:|---:|---:|---:|
| 20.00 | 1.0000 | 0.0100 | 0.0100 |
| 28.00 | 1.0000 | 0.2900 | 0.2900 |
| 35.50 | 1.0000 | 0.7900 | 0.7900 |
| 43.50 | 1.0000 | 0.9800 | 0.9800 |
| 51.00 | 1.0000 | 1.0000 | 1.0000 |
| 59.00 | 0.9976 | 1.0000 | 0.9976 |
| 66.50 | 0.9951 | 1.0000 | 0.9951 |
| 74.50 | 0.9854 | 1.0000 | 0.9854 |
| 82.00 | 0.9709 | 1.0000 | 0.9709 |
| 90.00 | 0.9369 | 1.0000 | 0.9369 |

## 3A. Combined 4-Check Gate (`good_pass >= 0.90` per-check candidate)
Thresholds: `blur>=48.03, bright in [44.0, 220.0], min_dim>=128`

- **`fp_calib_quality` combined pass rate:** 0.9806 (404/412)
- **`fp_calib_quality` combined false-reject rate:** 0.0194 (8/412)
- **False-reject counts by reason (may overlap):** `{'blur': 8}`

| `junk_calib` Type | Role | n | Flagged | Flag Rate | Pass Rate | Flag Reasons |
|---|---|---:|---:|---:|---:|---|
| `blur` | Tuned | 100 | 100 | 1.0000 | 0.0000 | `{'blur': 100}` |
| `dark` | Tuned | 100 | 100 | 1.0000 | 0.0000 | `{'blur': 47, 'too_dark': 100}` |
| `nonleaf` | Descriptive only | 13 | 8 | 0.6154 | 0.3846 | `{'blur': 8, 'low_resolution': 2, 'too_dark': 2}` |
| `unsupported_crop` | Descriptive only | 50 | 2 | 0.0400 | 0.9600 | `{'blur': 2}` |

## 3B. Combined 4-Check Gate (`good_pass >= 0.95` per-check candidate)
Thresholds: `blur>=48.03, bright in [44.0, 220.0], min_dim>=128`

- **`fp_calib_quality` combined pass rate:** 0.9806 (404/412)
- **`fp_calib_quality` combined false-reject rate:** 0.0194 (8/412)
- **False-reject counts by reason (may overlap):** `{'blur': 8}`

| `junk_calib` Type | Role | n | Flagged | Flag Rate | Pass Rate | Flag Reasons |
|---|---|---:|---:|---:|---:|---|
| `blur` | Tuned | 100 | 100 | 1.0000 | 0.0000 | `{'blur': 100}` |
| `dark` | Tuned | 100 | 100 | 1.0000 | 0.0000 | `{'blur': 47, 'too_dark': 100}` |
| `nonleaf` | Descriptive only | 13 | 8 | 0.6154 | 0.3846 | `{'blur': 8, 'low_resolution': 2, 'too_dark': 2}` |
| `unsupported_crop` | Descriptive only | 50 | 2 | 0.0400 | 0.9600 | `{'blur': 2}` |

## 4. Plot
- `eval/reports/quality_distributions.png` (vertical dashed lines mark the `>= 0.90` candidate thresholds).
