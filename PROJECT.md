# PROJECT.md — Trustworthy Crop Health Assistant

> This file says WHAT we are building and WHY.
> WORKFLOW.md says HOW we build it, one step at a time.
> Only the human edits this file. The coding agent only reads it.
> **Last updated: 25 November 2026** — dataset change: PlantDoc dropped, FieldPlant under evaluation. See section 6.
> **Read this ENTIRE file before every task.** The agent's mandatory rules are in WORKFLOW.md Part B. If a prompt conflicts with this file, STOP and ask which one wins. If a fact is not written here, it is NOT KNOWN: ask, do not assume.

---

## 1. One-line summary

A web app where a farmer uploads a leaf photo and gets: the likely disease, how sure the app is (it says `UNABLE TO IDENTIFY` when it is not), and advice taken only from approved sources.

**Core idea:** we do not compete on accuracy. We compete on **trust**.

## 2. Problem (from the hackathon brief)

Farmers may not identify visible crop diseases at an early stage.
Task: build an app that analyses leaf photos, identifies likely diseases, and gives basic advice from an approved information source.

## 3. How we are different from most projects

| Most projects | Our project |
|---|---|
| Trained and tested on clean lab photos only | Trained on PlantVillage. **Planned:** calibrated on reserved FieldPlant calibration subsets and evaluated separately on an independent reserved FieldPlant test subset (`fp_test`), subject to section 6.3 checks. The test subset is accessed only for predetermined Stage 3.2 blur/dark-copy generation and final reporting in Steps 7.4 and 13.1. Results are reported separately. |
| Always give one answer, even for a bad photo | Checks photo quality and global crop mismatch first. Shows `HIGH CONFIDENCE`, `POSSIBLE MATCHES`, or `UNABLE TO IDENTIFY` |
| Show a raw "97%" score | Calibrated confidence. We report the False Confident Rate |
| Advice is generic or AI-written | Advice comes only from approved sources, with source and date shown |
| Disease name only | Disease + simple symptom text + verified advice (numeric severity deferred until validated) |

## 4. User flow

1. Farmer picks the crop.
2. Farmer uploads a leaf photo.
3. **Photo quality check.** Checks blur, brightness, and minimum resolution (image-quality checks only, not reliable leaf detection). If blurry, dark, or too small: "Please retake. Move closer / avoid shadow."
4. App checks global predictions across all supported classes for crop mismatch before filtering to the selected crop. If a crop mismatch is detected, it always returns `UNABLE TO IDENTIFY` (`CANNOT_TELL`) regardless of prediction-set size or top probability. Otherwise, it gives ONE of three results (internal codes: `SURE`, `POSSIBLE`, `CANNOT_TELL`):
   - **HIGH CONFIDENCE** (`SURE`): disease name, advice card + source.
   - **POSSIBLE MATCHES** (`POSSIBLE`): 2–3 possible diseases, how to tell them apart, advice for each, and "check with an expert".
   - **UNABLE TO IDENTIFY** (`CANNOT_TELL`): no disease label. "Please ask a local agriculture expert."
5. Language toggle: English / Hindi / Marathi.
6. Safety note always visible.

## 5. Scope — LOCKED (Stage 1.7)

- **Crops (2):** `corn`, `tomato`
- **Classes (7):** `corn___healthy`, `corn___leaf_blight`, `corn___common_rust`, `corn___gray_leaf_spot`, `tomato___healthy`, `tomato___yellow_leaf_curl_virus`, `tomato___blight`
- **FieldPlant evaluation unit:** Individual bounding-box leaf crops cut at load time from `data/raw/fieldplant/train/_annotations.csv` (never saved as image copies), split strictly by original `source_image`.
- **FieldPlant duplicate policy:** Exclude all 37 cross-class exact duplicate groups (conflicting labels on byte-identical images) and deduplicate same-class exact duplicates (keep 1 canonical image per SHA-256 hash) before splitting.
- **FieldPlant 4-way split proportions (`source_image`-disjoint, stratified by class where possible):** `15% fp_calib_quality` / `15% fp_calib_temp` / `20% fp_calib_conf` / `50% fp_test`. Small-support classes (e.g., `corn___gray_leaf_spot`, `corn___common_rust`) have limited calibration support, so confidence/coverage results are exploratory with no formal conformal guarantee.
- **Tomato blight note:** PlantVillage `Tomato___Early_blight` and `Tomato___Late_blight` are merged into `tomato___blight` to match FieldPlant `Tomato blight leaf`; advice must note that Early vs. Late Blight subtype requires field scouting / KVK confirmation.

**Final scope (locked in Stage 1.7):**

| Crop | Disease class (our name) | PlantVillage folder (verified) | FieldPlant class (verified) | PV image count | FP raw boxes / unique imgs (pre-dedup) | Reliable match? |
|---|---|---|---|---:|---:|---|
| corn | `corn___healthy` | `Corn_(maize)___healthy` | `Corn Healthy` | 1,162 | 152 / 105 | Yes (exact) |
| corn | `corn___leaf_blight` | `Corn_(maize)___Northern_Leaf_Blight` | `Corn leaf blight` | 985 | 1,652 / 1,111 | Yes (FP uses general blight label) |
| corn | `corn___common_rust` | `Corn_(maize)___Common_rust_` | `Corn rust leaf` | 1,192 | 49 / 46 | Yes (modest FP support) |
| corn | `corn___gray_leaf_spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn Gray leaf spot` | 513 | 54 / 30 | Yes (small FP support) |
| tomato | `tomato___healthy` | `Tomato___healthy` | `Tomato healthy` | 1,591 | 279 / 141 | Yes (leaf crops required) |
| tomato | `tomato___yellow_leaf_curl_virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | `Tomato leaf yellow virus` | 5,357 | 115 / 66 | Yes |
| tomato | `tomato___blight` | `Tomato___Early_blight` + `Tomato___Late_blight` | `Tomato blight leaf` | 1,000 + 1,909 | 404 / 359 | Yes (PV Early+Late merged) |

**Excluded classes and reasons:**
- **Potato & Grape (PlantVillage):** Absent from FieldPlant.
- **Cassava (5 classes in FieldPlant):** Absent from PlantVillage.
- **Other Corn classes (12 classes in FieldPlant):** No matching classes in PlantVillage.
- **`Tomato Brown Spots` (FieldPlant, 952 imgs):** Ambiguous across PlantVillage `Septoria_leaf_spot`, `Bacterial_spot`, `Target_Spot`, and `Early_blight`.
- **`Tomato bacterial wilt` (FieldPlant, 1 img):** Absent from PlantVillage and insufficient support.
- **`Tomato leaf mosaic virus` (FieldPlant, 13 imgs pre-dedup):** Too few unique images across 4 disjoint splits after removing cross-class duplicates.
- **All other PlantVillage crops/classes:** Out of scope (eligible only for `unsupported_crop` junk checks where specified in Stage 3).


## 6. Datasets

We have no photos of our own. We use public datasets only.

### 6.1 Verified facts (checked on the local machine, 25 Nov 2026)

**PlantVillage — primary dataset**

| Item | Fact |
|---|---|
| Archive used | `plantvillage_deeplearning_paper_dataset.7z`, downloaded and extracted |
| Local path | `data/raw/plantvillage/color/` |
| Category folders | 38 (counted in an earlier inspection) |
| Image files | **54,305** (confirmed by a PowerShell recursive count of .jpg/.jpeg/.png/.webp) |
| Crops seen | Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper bell, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato |
| Per-class counts | Recorded in Stage 1.3 across all 38 folders (no leaf_grouping metadata file in data/raw/plantvillage/) |
| Image decode check | **Not done yet** |

**FieldPlant — real-world candidate (NOT yet usable)**

| Item | Fact |
|---|---|
| Local path | `data/raw/fieldplant/` containing `train/`, `README.dataset.txt`, `README.roboflow.txt` |
| Local export | "FieldPlant - v11 fieldplant_dataset", exported from Roboflow on 31 Aug 2023 (per `README.roboflow.txt`) |
| What the export README says | 5,156 images; leaves annotated in **TensorFlow Object Detection format**; auto-orientation applied; no augmentation |
| What the research description says | 5,170 images, 8,629 annotated leaves, 27 disease classes (per `README.dataset.txt`). **This does not describe the local folder.** The local folder has 5,156 images |
| Source page named in the README | https://universe.roboflow.com/plant-disease-detection/fieldplant |
| Files in `train/` | 5,157 total; 5,156 .jpg images; 0 .txt files; 1 plain-text CSV (_annotations.csv, 948,635 bytes) |
| Annotation files and format | Verified: data/raw/fieldplant/train/_annotations.csv — plain-text CSV with columns filename,width,height,class,xmin,ymin,xmax,ymax (TensorFlow Object Detection CSV; readable with Python stdlib csv / pandas, no new package needed) |
| Classes in the local export | **NOT verified** |
| Image decode check | **Not done yet** |
| Licence | CC BY 4.0 (per README.dataset.txt) |

**PlantDoc — dropped**

| Item | Fact |
|---|---|
| Intended path | `data/raw/plantdoc/` |
| What happened | `git clone` downloaded the repository data, but the Windows checkout failed. The repository contains a file name with `?` (`test/Bell_pepper leaf/IMG_1629.JPG?1507122477.jpg`), which is invalid on Windows |
| Sparse-checkout attempts | Made, but the expected `train/` folder was still missing at the time of checking. The result of the last attempt is not confirmed |
| Current state | Treat the folder as an **incomplete, failed checkout**. It is NOT extracted and NOT usable. It may contain its own `.git` folder |
| Decision | Not part of the current workflow. Not deleted yet (the project owner decides later). Do not use it unless the owner deliberately reconsiders |

Stage 1.4 check: Test-Path .\data\raw\plantdoc\train -> False; Test-Path .\data\raw\plantdoc\.git -> False.

### 6.2 Intended roles (decisions currently intended)

| Dataset | Intended role |
|---|---|
| **PlantVillage** | **Primary and only classifier training dataset** (`lab_train` for training, `lab_val` for model development and selection, `lab_test` locked until Stage 13) |
| **FieldPlant (calibration subsets)** | **Reserved target-domain calibration and quality tuning** (`fp_calib_quality` for image-quality tuning with `junk_calib` blur/dark items, `fp_calib_temp` for temperature scaling, `fp_calib_conf` for conformal calibration), disjoint by original `source_image`, conditional on section 6.3 checks. **Never used for classifier training or model selection.** |
| **FieldPlant (`fp_test`)** | **Independent reserved external evaluation** only (accessed outside Steps 7.4 and 13.1 solely in Stage 3.2 to create predetermined blur/dark copies for `junk_test` without inspecting labels, evaluating predictions, or tuning parameters). **Never used for classifier training, model selection, quality tuning, or calibration.** |
| **PlantDoc** | Not used (dropped due to Windows checkout/path issues) |

Rules that follow from this:
- PlantVillage internal results and FieldPlant field results are reported **separately**. They are never combined into one accuracy number.
- Only reliably matching disease classes are compared.
- FieldPlant is never used for classifier training or classifier model selection.

### 6.3 Pending verification (nothing here is done yet)

1. Identify FieldPlant's annotation files, their location and their format.
2. Understand whether annotations give a disease class per image, per leaf, or both. (An image may contain several leaves with different classes.)
3. Extract the FieldPlant class names and counts in the local export.
4. Compare FieldPlant classes with PlantVillage classes. Decide which can be matched reliably.
5. Decide how FieldPlant becomes an evaluation set. Candidate approaches (undecided, to be chosen after inspection): (a) use only images whose annotated leaves all share one mapped class; (b) evaluate on individual leaf crops cut from the annotated boxes; (c) another approach if these turn out to be unsuitable.
6. Record per-class PlantVillage image counts.
7. Check that images in BOTH datasets can be opened and decoded. File counts do not prove that every image is readable.
8. Check for exact duplicates (and near-duplicates where feasible) before splitting.
9. Check the FieldPlant and PlantVillage licences before using any image in the demo.
10. Decide what to do with the failed PlantDoc folder (owner's decision, no rush).

If step 4 shows too little reliable overlap, **stop and ask the owner.** Do not pick a replacement dataset or invent mappings.

### 6.4 Where the data lives (never committed to Git)

```
data/raw/plantvillage/color/<38 category folders>     <- present
data/raw/fieldplant/train/                             <- present (images + 1 unidentified file)
data/raw/fieldplant/README.dataset.txt                 <- present
data/raw/fieldplant/README.roboflow.txt                <- present
data/raw/plantdoc/                                     <- failed checkout, unused
```

**Do NOT use** the Kaggle "New Plant Diseases Dataset" (it contains flipped and rotated copies of the same photo, which makes test accuracy look fake-high). Our local PlantVillage copy is the original colour set; the data-prep step still counts and reports any file name ending in `_flipTB`, `_flipLR`, `_90deg` or `_180deg`.

### 6.5 Named sets (planned; made in Stages 2 and 3, after the checks in 6.3)

| Set name | What it is | Used for |
|---|---|---|
| `lab_train / lab_val / lab_test` | PlantVillage in-scope images, grouped by exact duplicates and any available `leaf_grouping` metadata | Training (`lab_train`), model development and selection (`lab_val`), locked internal lab test (`lab_test`, Stage 13 only) |
| `fp_calib_quality` | Reserved FieldPlant subset, disjoint by original `source_image` | Image-quality threshold tuning only (paired with `blur` and `dark` items in `junk_calib`) |
| `fp_calib_temp` | Reserved FieldPlant subset, disjoint by original `source_image` | Temperature scaling only |
| `fp_calib_conf` | Reserved FieldPlant subset, disjoint by original `source_image` | Conformal threshold calculation only |
| `fp_test` | Reserved FieldPlant subset, disjoint by original `source_image` | **LOCKED.** May only be accessed in Stage 3.2 to create predetermined blur/dark copies for `junk_test` (without inspecting labels, evaluating model predictions, or tuning any parameters); otherwise reserved for final reporting in Steps 7.4 and 13.1 (including the in-memory controlled crop-mismatch challenge) |
| `junk_calib` | Physical bad/out-of-scope photos (`blur` and `dark` from `fp_calib_quality` sources; plus `unsupported_crop` and `nonleaf`) | `blur`/`dark` items tune the photo-quality gate against `fp_calib_quality`; `unsupported_crop`/`nonleaf` items are used for descriptive/software checks only (never threshold tuning) |
| `junk_test` | Physical bad/out-of-scope photos (`blur` and `dark` from `fp_test` sources; plus `unsupported_crop` and `nonleaf`) | **LOCKED.** Used only for final reporting in Steps 7.4 and 13.1 |

All FieldPlant subsets must be disjoint at the original `source_image` level. Fixed FieldPlant split proportions are not decided until Stage 1 inspection establishes usable image counts and class support. FieldPlant is never used for classifier training.

## 7. Pipeline

```text
Upload + crop
   -> Photo quality check (blur, brightness, resolution; not reliable leaf detection)
   -> Classifier (EfficientNet-B0) across all supported classes -> global crop-mismatch check -> crop-specific probabilities
   -> Calibration + prediction set -> decision with explicit precedence (crop_mismatch=True always -> CANNOT_TELL):
      internal: SURE / POSSIBLE / CANNOT_TELL -> UI: HIGH CONFIDENCE / POSSIBLE MATCHES / UNABLE TO IDENTIFY
   -> Advice lookup (approved sources only)
   -> Result card (EN / HI / MR)
```

*(Numeric disease-severity estimation is deferred to future work until validated leaf/lesion masks and human/expert comparison annotations are available.)*

## 8. Tech choices (fixed, do not change without asking the human)

- Python 3.10+
- PyTorch + torchvision (EfficientNet-B0, pretrained)
- OpenCV + NumPy + Pillow for image checks, severity and junk generation
- scikit-learn, pandas, matplotlib for evaluation
- Streamlit for the app
- Pytest for tests
- Training runs on Google Colab (human runs it). The agent never trains for long on the local machine.
- Random seed everywhere: 42
- Development machine: Windows (PowerShell). Commands in WORKFLOW.md are written for PowerShell.
- **Open point:** FieldPlant's annotation format may need a reader that is not in the list above (for example, if the annotations are TFRecord). No new package is added until the owner approves. See WORKFLOW.md Stage 1.

## 9. Folder structure

The project root on the owner's machine is `C:\Users\Sid\Desktop\crop-trust`.

```text
crop-trust/
├── PROJECT.md
├── WORKFLOW.md
├── README.md
├── requirements.txt
├── .gitignore
├── config.py                 # ALL constants live here
├── data/                     # NEVER committed (except small csv files in processed/ and splits/)
│   ├── raw/
│   │   ├── plantvillage/
│   │   │   └── color/        # present, 38 category folders
│   │   ├── fieldplant/
│   │   │   ├── train/        # present
│   │   │   ├── README.dataset.txt
│   │   │   └── README.roboflow.txt
│   │   └── plantdoc/         # failed checkout, unused, may contain its own .git folder
│   ├── processed/            # manifests (csv) only, no image copies
│   ├── splits/               # split csv files
│   ├── junk_nonleaf/         # optional non-leaf images added by the human
│   └── junk/                 # generated junk images
├── models/                   # classifier_lab.pt, temperature.json, conformal.json
├── src/
│   ├── inspect_data.py       # planned (Stage 1): read-only dataset inspection
│   ├── data_prep.py
│   ├── make_splits.py
│   ├── make_junk.py
│   ├── train.py
│   ├── predict.py
│   ├── quality.py
│   ├── calibration.py
│   ├── decision.py
│   ├── advice.py
│   ├── severity.py
│   ├── pipeline.py
│   ├── i18n.py
│   └── explain.py            # optional (Grad-CAM)
├── advice_data/
│   ├── advice_schema.md
│   └── advice.json           # filled by HUMAN from approved sources
├── app/
│   └── app.py
├── eval/
│   ├── evaluate.py
│   ├── check_junk.py
│   ├── tune_quality.py
│   ├── eval_trust.py
│   ├── check_severity.py
│   ├── check_advice.py
│   ├── final_report.py
│   └── reports/              # includes data_inspection.md from Stage 1
├── demo/                     # a few small sample images for the demo
└── tests/
```

(Only the data folders under `data/raw/` exist today. Everything else is the planned layout from Stage 0.)

## 10. File ownership (who may change what)

| File / folder | Who edits | Notes |
|---|---|---|
| PROJECT.md, WORKFLOW.md | Human only | Agent must never edit |
| config.py | Stage 1 creates it. Later steps may only ADD constants when the step says so | Never change existing values silently |
| `data/raw/` (plantvillage, fieldplant, plantdoc), `data/junk_nonleaf/` | Human only | Never committed. Agent must not edit, move, delete, or read `plantdoc` |
| advice_data/advice.json content | Human only | Agent only builds the empty structure and loader |
| src/*.py, app/, eval/, tests/ | Agent, only the files named in the current step | |
| models/*.pt | Produced by training (human runs it) | Commit only if under 50 MB |

## 11. Rules about the data (very important)

- **Raw datasets are never committed to Git.** This includes PlantVillage, FieldPlant and PlantDoc.
- **PlantVillage is the only classifier training dataset.** FieldPlant is never merged into classifier training or used for classifier model selection.
- **Understand before you use.** FieldPlant's annotation format, classes and label meaning must be verified (section 6.3) before any code reads its annotations. No guessing.
- **Test lock and split separation:** `lab_test` is completely locked until Stage 13. `fp_test` may only be accessed in Stage 3.2 to create predetermined blur/dark copies for `junk_test`, without inspecting labels, evaluating model predictions, or tuning any parameters. It is otherwise reserved for final reporting in Steps 7.4 and 13.1 (including the in-memory controlled crop-mismatch challenge during final reporting, without altering/persisting images or tuning parameters). `junk_test` is used only for final reporting in Steps 7.4 and 13.1. Never use `lab_test`, `fp_test`, or `junk_test` for training, model selection, quality tuning, temperature scaling, or conformal calibration.
- **Disjoint roles:** Use `lab_val` for model development and model-selection metrics, `fp_calib_quality` and `junk_calib` (`blur` and `dark` items only) for image-quality tuning, `fp_calib_temp` for temperature scaling, and `fp_calib_conf` for conformal threshold calculation.
- Training, validation, calibration, and test splits must not overlap. No file, exact duplicate group, or PlantVillage `leaf_grouping` group (if metadata exists) may appear in two splits, and all FieldPlant subsets (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, `fp_test`) must be disjoint at the original `source_image` level. Scripts must check this.
- Generated junk images must come from the right side: `blur` and `dark` copies made from `fp_calib_quality` go to `junk_calib`; predetermined `blur` and `dark` copies made from `fp_test` go to `junk_test` without inspecting labels, evaluating model predictions, or tuning any parameters. Physical `junk_test` does not include crop-mismatch images.
- Image counts do not prove an image can be decoded. Every image must be opened successfully before it enters a manifest; failures are listed and excluded.
- Manifests and split counts are recorded during data preparation (number of usable images, excluded images and reasons, count per class per split).
- Only reliably matching classes are compared across datasets. Class names are mapped to our `crop___disease` names in `config.py`, and the human checks that mapping in Stage 1.

## 12. What we measure (the proof)

All field numbers below are planned and depend on section 6.3 being completed.

1. **Internal lab result:** accuracy on `lab_test` (unlocked in Stage 13 only). Reported on its own.
2. **External FieldPlant result:** accuracy on `fp_test`, only for the matched classes. Reported on its own, next to the lab result, never averaged with it.
3. **Coverage** of prediction sets on `fp_test` only (compared against the nominal `1 - ALPHA` target; report calibration-size limitations honestly and do not claim formal conformal coverage guarantees without adequate support and justified assumptions).
4. **False Confident Rate:** count of `fp_test` items predicted as `SURE` (`HIGH CONFIDENCE`) and incorrect, divided by the total number of `fp_test` items. Also report accuracy among `SURE` predictions separately.
5. **Physical junk rejection:** share of physical `junk_test` photos that ended as "retake" or `CANNOT_TELL` (`UNABLE TO IDENTIFY`), reported separately by actual physical junk type (`blur`, `dark`, `unsupported_crop`, `nonleaf`).
6. **Controlled crop-mismatch challenge (separate from physical `junk_test`):** in-memory evaluation on eligible `fp_test` items run with a deliberately mismatched supported crop during Steps 7.4 and 13.1 (or reported as unavailable/limited if `fp_test` classes do not support it).
7. **Quality gate:** pass rate on good photos (`fp_calib_quality`) vs flagged rate on `junk_calib`, reported separately by junk type (with only `blur` and `dark` items in `junk_calib` used to tune blur/brightness thresholds).
8. For every dataset: number of usable images, excluded images, class mapping, and limitations.
*(Numeric severity error is deferred to future work until validated leaf/lesion masks and human/expert comparison annotations are available.)*

## 13. Safety wording (show in app, always)

> This app gives preliminary guidance. It is not a final diagnosis. Do not spray pesticides or other treatments based only on this result. Follow product labels and local rules. For serious or unsure cases, contact your local agriculture office or an expert.

## 14. Advice rules

- Advice comes ONLY from `advice.json`, filled by the human from approved sources (ICAR, state agriculture university such as MPKV Rahuri, TNAU, state agriculture department).
- Each entry has: source name, source link, date checked, status `verified`.
- If there is no verified entry: show "No approved advice available. Please contact your local agriculture office."
- No pesticide name or dose unless the source states it for that exact crop. Otherwise give general care steps from the source and the safety note.
- Never let an AI model write or rewrite advice text at runtime.

## 15. Honest limits (say these in the pitch, judges respect it)

- FieldPlant is a research dataset with leaf annotations, not a ready-made classification set, and does not prove performance on local farmer photographs. Deriving classification labels from annotations may reduce usable counts and introduce label noise (pending verification).
- Only matched classes can be evaluated on FieldPlant. Results apply to matched classes only.
- The separate calibration subsets (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) may be small; if so, confidence and coverage numbers are exploratory and carry no formal conformal coverage guarantee.
- Physical junk photos are generated by us (`blur`, `dark`, `unsupported_crop`, `nonleaf`), not collected in the field; crop-mismatch evaluation is an in-memory controlled challenge on eligible `fp_test` items (if supported by available classes), not a real-world user mismatch sample.
- PlantVillage may contain several photos of the same leaf; we inspect exact duplicates and any available `leaf_grouping` metadata before splitting, and record whether leaf IDs are available.
- Image counts can differ between published dataset descriptions and local exports. We report the counts from our verified local manifests and document the source of any published reference counts.
- The MVP does not claim to detect disease before visible symptoms appear; it is intended to help assess visible symptoms only.
- **Future scope:** numeric disease-severity estimation (once validated leaf/lesion masks and human/expert comparison annotations are available), progression tracking (re-scan after a few days), weather alerts, voice, offline mode, and testing on farmer-taken photos.

## 16. Stage tracker (human ticks these)

Status on 25 Nov 2026. Nothing is ticked unless it was confirmed.

- [x] 0 Repo setup — done (pushed to origin/main)
- [x] 1 Datasets, verification and scope — done
  - done: FieldPlant _annotations.csv format & CC BY 4.0 license verified; PlantVillage per-class counts recorded; Stage 1.5 no new package needed.
- [x] 2 Data prep and splits — done
- [x] 3 Junk set — done
- [x] 4 Train the classifier — done
- [x] 5 Baseline evaluation — done
- [x] 6 Image quality gate — done
- [x] 7 Calibration & uncertainty — done
- [ ] 8 Advice knowledge base
- [ ] 9 Severity estimate
- [ ] 10 Pipeline
- [ ] 11 App
- [ ] 12 Hindi / Marathi
- [ ] 13 Final evaluation
- [ ] 14 (Optional) Grad-CAM
- [ ] 15 Demo, docs, release

**Must-have:** Stages 0–13 and 15. **Optional:** 14.
**Next unfinished task:** Stage 0 (repo setup). The human-only dataset checks in Stage 1 (steps 1.2 to 1.4) can be done at any time.

## 17. Out of scope (do not build unless a step says so)

- Adding FieldPlant to training, or using any other dataset (PlantDoc included), unless the owner approves it.
- Diseases or crops outside the final scope chosen in Stage 1, step 1.7.
- Training a leaf-detection model. We classify. FieldPlant's boxes are only used to derive evaluation labels.
- Any claim of pre-symptomatic detection.
- Any treatment, pesticide product or dose that is not copied from an approved source in `advice.json`.
- Any AI-written or AI-rewritten advice text at runtime.
- User accounts, databases, cloud deployment, payments, analytics, any paid API.
- Future-scope items from section 15: progression tracking, weather alerts, voice, offline mode.
- New packages, new folders or new file formats that are not named in a step.
