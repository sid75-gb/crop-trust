# Baseline Classifier Evaluation — `lab_val` Only (Stage 5.1)

> **Rule 8 / Test-Lock Notice:** This report evaluates `models/classifier_lab.pt` on `data/splits/lab_val.csv` **ONLY**. Locked test sets (`lab_test`, `fp_test`, `junk_test`) and reserved FieldPlant calibration subsets (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) were **NOT** read or used for model selection.

- **Model checkpoint:** `models/classifier_lab.pt`
- **Architecture:** `efficientnet_b0` (`img_size=224`)
- **Temperature:** `1.0` (raw uncalibrated softmax; calibration happens in Stage 7)
- **Evaluation split:** `data/splits/lab_val.csv` (2,054 images)
- **Checkpoint metadata:** `{'seed': 42, 'best_epoch': 10, 'best_val_macro_f1': 0.9919953819586128, 'val_acc': 0.997078870496592, 'val_loss': 0.010209390788819264, 'train_rows': 9596, 'val_rows': 2054, 'epochs': 10, 'batch': 32, 'lr': 0.0003, 'class_weights': False, 'debug': False}`

## 1. Overall Metrics (`lab_val`)

| Metric | Value |
|---|---:|
| Accuracy | 0.9971 (2,048/2,054) |
| Macro Precision | 0.9935 |
| Macro Recall | 0.9906 |
| Macro F1 | 0.9920 |
| Weighted F1 | 0.9971 |
| Total Errors | 6 |
| Cross-Crop Errors (`corn` ↔ `tomato`) | 0 |

## 2. Per-Class Metrics (`lab_val`)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `corn___healthy` | 174 | 1.0000 | 1.0000 | 1.0000 |
| `corn___leaf_blight` | 148 | 0.9733 | 0.9865 | 0.9799 |
| `corn___common_rust` | 179 | 0.9944 | 1.0000 | 0.9972 |
| `corn___gray_leaf_spot` | 77 | 0.9865 | 0.9481 | 0.9669 |
| `tomato___healthy` | 238 | 1.0000 | 1.0000 | 1.0000 |
| `tomato___yellow_leaf_curl_virus` | 803 | 1.0000 | 1.0000 | 1.0000 |
| `tomato___blight` | 435 | 1.0000 | 1.0000 | 1.0000 |

## 3. Raw Uncalibrated Confidence Summary (`T = 1.0`)

- **Correct predictions:** n=2,048 | mean=0.9968 | median=1.0000 | min=0.5278
- **Incorrect predictions:** n=6 | mean=0.7962 | median=0.8463 | min=0.5153

## 4. Confusion Matrix (`lab_val`)

Heatmap image: `eval/reports/confusion_matrix_lab_val.png`

| True \ Pred | `corn___healthy` | `corn___leaf_blight` | `corn___common_rust` | `corn___gray_leaf_spot` | `tomato___healthy` | `tomato___yellow_leaf_curl_virus` | `tomato___blight` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `corn___healthy` | 174 | 0 | 0 | 0 | 0 | 0 | 0 |
| `corn___leaf_blight` | 0 | 146 | 1 | 1 | 0 | 0 | 0 |
| `corn___common_rust` | 0 | 0 | 179 | 0 | 0 | 0 | 0 |
| `corn___gray_leaf_spot` | 0 | 4 | 0 | 73 | 0 | 0 | 0 |
| `tomato___healthy` | 0 | 0 | 0 | 0 | 238 | 0 | 0 |
| `tomato___yellow_leaf_curl_virus` | 0 | 0 | 0 | 0 | 0 | 803 | 0 |
| `tomato___blight` | 0 | 0 | 0 | 0 | 0 | 0 | 435 |

## 5. Misclassified `lab_val` Images

| Path | True Class | Predicted Class | Raw Confidence (`T=1.0`) |
|---|---|---|---:|
| `data/raw/plantvillage/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/4baea4d9-8343-4550-838f-86dfb7672591___RS_GLSp 4639 copy.jpg` | `corn___gray_leaf_spot` | `corn___leaf_blight` | 0.9951 |
| `data/raw/plantvillage/color/Corn_(maize)___Northern_Leaf_Blight/8a936e9c-617d-4f4c-834a-6b4cb40db290___RS_NLB 3660.JPG` | `corn___leaf_blight` | `corn___common_rust` | 0.9322 |
| `data/raw/plantvillage/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/f8101df7-db23-4241-9362-a00396806364___RS_GLSp 4336.JPG` | `corn___gray_leaf_spot` | `corn___leaf_blight` | 0.8553 |
| `data/raw/plantvillage/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/8a3603cd-1ffa-42b5-a6d8-f9c957639a45___RS_GLSp 4677.JPG` | `corn___gray_leaf_spot` | `corn___leaf_blight` | 0.8372 |
| `data/raw/plantvillage/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/7599513c-e2f3-4301-a010-6f32b429d047___RS_GLSp 4286.JPG` | `corn___gray_leaf_spot` | `corn___leaf_blight` | 0.6420 |
| `data/raw/plantvillage/color/Corn_(maize)___Northern_Leaf_Blight/f51cd705-475e-4ced-877a-53422d0d2854___RS_NLB 3808.JPG` | `corn___leaf_blight` | `corn___gray_leaf_spot` | 0.5153 |
