# Antigravity workspace rules — Trustworthy Crop Health Assistant

Read `PROJECT.md` and `WORKFLOW.md` before making changes. They describe the product and planned stages.

## Working rules

1. Work on exactly one user-approved step at a time. Stop after that step and report what changed.
2. Never edit `PROJECT.md` or `WORKFLOW.md`. They are human-owned planning documents. If a technical issue requires changing either, explain the issue and propose the exact change; wait for the human to edit/approve it.
3. Do not modify, move, delete, rename, or commit anything under `data/raw/` or `data/junk_nonleaf/`.
4. Do not download large datasets, install packages, run long training, use paid services, or make destructive changes without explicit approval. Training is intended for Google Colab; local runs should be small debug runs only.
5. Do not invent labels, image counts, evaluation results, citations, source links, agricultural advice, pesticide names, or dosages.
6. Advice shown in the app must come only from human-reviewed entries in `advice_data/advice.json`. Never generate or rewrite treatment advice at runtime. If no verified matching entry exists, show that verified advice is unavailable and direct the user to an agricultural expert.
7. Do not run Git commit, push, reset, or destructive restore commands. The human controls Git.
8. Do not create extra features, refactor unrelated files, or change the prescribed dependencies without explaining why and asking first.
9. Use seed 42 wherever randomness is used. Keep commands and instructions Windows PowerShell-friendly when possible.
10. Run the checks specified for the current step. Report real command output; never claim a check passed unless it was run.
11. Before finishing, list every created/modified file, tests/checks run, remaining limitations, and the next recommended step. Do not start that next step.

## Methodology issues to audit before implementing affected stages

These are review gates, not permission to rewrite the planning documents. Explain them to the human and ask for approval before implementing a conflicting method.

### A. Verify class overlap before fixing crop scope

- Do not assume all three proposed crops (Tomato, Potato, Grape) have a healthy class and the same disease classes in both datasets.
- First enumerate the actual class folders/annotations, image counts, and usable counts in the downloaded versions.
- Build an explicit, reviewed mapping from PlantVillage labels to FieldPlant labels. Preserve original labels in the manifest.
- Drop classes that are absent, have too few examples, or cannot be mapped with confidence. Do not assume or invent a healthy class for Tomato, Potato, Grape, or any other crop when FieldPlant does not contain one.

### B. Prevent image/leaf leakage

- Do not automatically create a random image-level 70/15/15 split for PlantVillage.
- Inspect PlantVillage for exact duplicates and any available `leaf_grouping` metadata or documented leaf-grouped split. Keep all duplicates and images from the same leaf group in only one split.
- Record the split strategy and verify there is no source/duplicate/leaf-group overlap between `lab_train`, `lab_val`, and `lab_test`.

### C. Keep model selection separate from calibration

- Do not reuse the same subset for model selection, quality threshold tuning, temperature scaling, and conformal threshold calculation.
- Use `lab_val` for model development and model-selection metrics. Never use any reserved FieldPlant calibration subset (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) for classifier model selection, and never use FieldPlant for classifier training.
- Use separate, `source_image`-disjoint FieldPlant subsets strictly for their assigned roles: `fp_calib_quality` and `junk_calib` for image-quality tuning, `fp_calib_temp` for temperature scaling, and `fp_calib_conf` for conformal threshold calculation. Do not decide fixed FieldPlant split proportions until Stage 1 inspection establishes usable counts and class support. If available calibration data is too small, report the limitation explicitly and do not claim formal conformal coverage guarantees.
- **Test lock:** `lab_test` is completely locked until Stage 13. `fp_test` may only be accessed in Stage 3.2 to create predetermined blur/dark copies for `junk_test`, without inspecting labels, evaluating model predictions, or tuning any parameters; it is otherwise reserved for final reporting in Steps 7.4 and 13.1. `junk_test` is used only for final reporting in Steps 7.4 and 13.1. Never use `lab_test`, `fp_test`, or `junk_test` for training, model selection, quality tuning, temperature scaling, or conformal calibration.

### D. Do not hide out-of-scope inputs by crop renormalization

- Do not simply discard other-crop probabilities and renormalize the selected crop's probabilities before checking whether the photo matches the selected crop.
- Always check global predictions across all supported classes for crop mismatch before crop-specific filtering; a prediction belonging to a different supported crop can indicate a mismatch.
- Do not claim that a global-class check alone detects all unsupported diseases or non-leaf images; evaluate unsupported-crop, unsupported-disease, and non-leaf cases separately. Only after the mismatch check should crop-specific candidate diseases be produced.

### E. Separate photo quality from leaf/non-leaf recognition

- Blur, brightness, and minimum-resolution checks are image-quality checks; they do not prove that an image contains a leaf.
- Green/yellow/brown pixel ratios alone are not a reliable leaf detector.
- If no validated leaf/relevance model or suitable test data is available, label this limitation clearly. Do not claim robust non-leaf rejection based only on colour thresholds.

### F. Treat severity as optional until validated

- "All non-green pixels are diseased" is not a valid general disease-severity method. Yellowing, shadows, ageing, variety, and lighting can confound it.
- Numeric disease-severity estimation is deferred from the MVP until validated leaf masks, lesion masks, and comparison against human/expert annotations are available.
- If unvalidated visual estimates are explored later, omit the percentage from MVP outputs or label it explicitly as an experimental visual estimate, not disease severity.

### G. Be precise about field validation

- FieldPlant is a research dataset with leaf annotations; do not describe it as farmer-collected or assume unverified capture conditions. It does not prove performance on local farmer photographs.
- Synthetic blur/dark copies test those artificial corruptions; they do not prove general robustness to all field conditions or all non-leaf images.
- Report per-class support and uncertainty. FieldPlant's matched held-out class counts may be small, meaning individual class metrics can be unstable.
- Do not claim deployment readiness or pre-symptomatic disease detection from visible RGB images.

## First-round implementation priority

Unless the human specifies otherwise, prioritize a small, demonstrable MVP:

1. Dataset/class audit and scope decision.
2. Reproducible baseline classifier and honest evaluation on held-out field-style images.
3. Simple blur/brightness/resolution checks.
4. A conservative uncertain/abstain state with clearly stated limits.
5. Source-linked advisory lookup from reviewed static data.
6. A working Streamlit upload/result screen and saved-image demo mode.

Treat advanced severity segmentation, formal conformal guarantees, extensive multilingual coverage, outbreak mapping, and mobile/offline deployment as later work unless they are specifically approved and validated.
