# WORKFLOW.md — How we build, one small step at a time

> Read PROJECT.md first (what and why). This file is the how.
> Only the human edits this file. The coding agent only reads it.
> **Last updated: 25 November 2026** — dataset change: PlantDoc dropped, FieldPlant under evaluation.
> **No assumptions.** Every prompt must end with the STANDARD FOOTER (Part C). If anything is unclear, the agent must STOP and ask. It must never guess.

Tags used below:
- **[AI]** the coding agent (Antigravity) does it
- **[HUMAN]** you do it (inspection, decisions, Colab, writing advice, review)
- **[DONE]** completed and confirmed
- **[PENDING]** not done yet

---

## WHERE WE ARE (25 Nov 2026)

- Stage 0 (repo setup): **not started.**
- Stage 1 (datasets and scope): **in progress.**
  - PlantVillage downloaded and extracted. 54,305 images counted. **[DONE]**
  - FieldPlant downloaded and extracted. 5,156 images counted. **[DONE]**
  - PlantDoc checkout failed on Windows and it is no longer the selected dataset. **[DONE]**
  - FieldPlant annotation inspection **[PENDING]**
  - Per-class PlantVillage counts **[PENDING]**
  - Image decode / corruption checks **[PENDING]**
  - Class overlap between PlantVillage and FieldPlant **[PENDING]**
  - Final crop and disease scope **[PENDING]**
- **Next task: Part 0 and Stage 0** (Git, virtual environment, project skeleton). Steps 1.2 to 1.4 are human-only PowerShell checks and can be done at any time, even before Stage 0.
- No dataset preparation, splitting, training or evaluation has been done.

---

## PART 0 — Before you start (human, about 30 minutes)

- [ ] Python 3.10+ and Git installed
- [ ] Create an empty GitHub repo (no files in it)
- [ ] Project folder has PROJECT.md and WORKFLOW.md in its root, `git init` run, repo connected (check whether this is already done)
- [ ] Have a Google account for Colab (free GPU)
- [ ] Have a Gemini chat ready with the Prompt Writer text (Part D)
- [ ] Windows users: run all commands in **PowerShell**, from the project root (`C:\Users\Sid\Desktop\crop-trust`)

---

## PART A — The loop (do this for every step)

1. Open WORKFLOW.md, find the next step.
2. Paste that step (plus the Stage goal) into **Gemini** with the Prompt Writer text from Part D. Gemini gives you a ready prompt that ends with the STANDARD FOOTER.
3. Check the prompt before you use it: it names only the allowed files, lists what is NOT KNOWN, and ends with the footer. If it fills a gap with a guess, send it back to Gemini.
4. Paste the prompt into **Antigravity**, in a fresh chat or task for each step. Run only that step.
5. For steps marked **PLAN FIRST**, the agent replies with a plan only (no code). Read it. If it touches files that are not allowed, adds anything you did not ask for, or assumes something, tell it to fix the plan before coding. Then say "Go ahead with the plan."
6. If the agent asks a question instead of working, that is correct behaviour. Answer it by **editing PROJECT.md** (so the answer persists), not only in chat. Then rerun the step.
7. Read the agent's **Report** (Part E). Don't skip this. A report that says "I assumed ..." means the step failed (see the retry pattern below).
8. Run `git status` and `git diff --stat`. Only the allowed files may appear. If others changed: `git restore <file>` (delete new files) and remind the agent of the rules.
9. Run the step's **Check** yourself. Do not trust "it works" in the summary. Look at the **Red flags** line of the stage.
10. When the whole stage is done and checks pass: commit (and push if the stage says PUSH).
11. Tick the stage in PROJECT.md section 16.

**If a step goes wrong:** revert (`git restore .` and delete new files), then re-prompt with the original prompt plus:

`The previous attempt failed because: <what you saw>. Do NOT do <that thing>. Do exactly this instead: <correction>.`

Don't argue in the same thread for more than one round. Don't stack fixes on a bad base.
If a step fails twice, stop. Don't keep looping. Paste the report to Gemini or Claude and ask for a smaller step.

---

## PART B — Rules for the coding agent (non-negotiable; every prompt points here)

1. **One step only.** Do the step given. Then STOP. Never start the next step.
2. **Touch only the files listed under ALLOWED.** No other file may be edited, created, renamed, or deleted. If another file needs a change, stop and ask.
3. **No assumptions. STOP and ask.** If anything is ambiguous, missing or contradictory (a file name, a class name, a data format, a path, a threshold, a number), do NOT pick a default silently and do NOT carry on. List your questions and stop. Writing "I assumed X" in the report is not enough: you must stop before acting on it.
4. **Conflicts.** If the prompt conflicts with PROJECT.md or WORKFLOW.md, STOP and ask which one wins. Do not guess.
5. **Never edit** PROJECT.md or WORKFLOW.md.
6. **No extras.** No refactoring, reformatting, "improvements", or new features outside the step. Never rename or change function names, signatures, CSV column names, config names or file formats unless the step says so.
7. **Don't touch raw data.** Never edit, move, or delete anything in `data/raw/` or `data/junk_nonleaf/`. Never read from `data/raw/plantdoc/` (failed checkout, unused). Never commit data or images.
8. **Test lock and split separation.** `lab_test` is completely locked until Stage 13. `fp_test` may only be accessed in Stage 3.2 to create predetermined blur/dark copies for `junk_test`, without inspecting labels, evaluating model predictions, or tuning any parameters. It is otherwise reserved for final reporting in Steps 7.4 and 13.1. `junk_test` is used only for final reporting in Steps 7.4 and 13.1. Never use `lab_test`, `fp_test`, or `junk_test` for training, model selection, quality tuning, temperature scaling, or conformal calibration. Use `lab_val` for model development and model-selection metrics, `fp_calib_quality` and `junk_calib` for quality tuning, `fp_calib_temp` for temperature scaling, and `fp_calib_conf` for conformal calibration.
9. **Never invent** data, labels, class names, class mappings, counts, metrics, advice text, or source links. Advice text comes only from `advice_data/advice.json` (filled by the human).
10. **No fake data, no stubs.** No placeholder or made-up data in non-test code. No `TODO` or `pass` stubs presented as working code. If something cannot be done, say so plainly.
11. **No silent failures.** Catch specific exceptions, log a warning, and put a human-readable line in the report or the output. Never return a made-up default (for example a "healthy" label, a default confidence or a default damage %) without a visible warning.
12. **Never weaken a check.** Never weaken a test, hand-edit a split CSV or manifest, or change a threshold or constant to make a check pass. Report the failure instead.
13. **Constants go in `config.py`.** No magic numbers in other files. Edit config.py only if the step lists it, and only ADD constants.
14. **Seed = 42** wherever randomness is used.
15. **No new packages** beyond `requirements.txt`. If one is needed, name the package and the reason, then wait for the owner's approval.
16. **No long training locally.** Training is run by the human on Colab. The agent may run a tiny `--debug` run only.
17. **No secrets in code.** No API keys. `.env` is gitignored.
18. **Keep code simple.** Small functions, plain-English comments, clear names, type hints and short docstrings.
19. **Run the checks and show real output.** Never write "passed" or "works" unless you ran it and pasted the real output.
20. **If a check fails:** report it honestly. Do not fix it by changing files outside ALLOWED. After 2 failed tries, stop and report.
21. **Don't run git commands** (commit, push, reset, checkout). The human does git.
22. **Don't leave servers running.** Give the command to start the app instead.
23. **No guessing about datasets.** Use only the dataset facts recorded in PROJECT.md section 6 and in `eval/reports/data_inspection.md`. If the annotation format, class names or labels are not recorded there, stop and ask. FieldPlant is evaluation-only and is never added to training.

---

## PART C — Prompt template (for Antigravity)

Gemini fills this in for each step. The STANDARD FOOTER goes at the end of **every** prompt, unchanged.

```
PROJECT: Trustworthy Crop Health Assistant.
MODE: <PLAN FIRST: reply with a plan only, write no code | DIRECT>

TASK: Stage <N>, Step <N.M> — <step name>
GOAL: <one or two sentences>

ALLOWED TO TOUCH (only these):
- <file 1>
- <file 2>
DO NOT TOUCH: every other file and folder.

CONTEXT / INPUTS (facts you may rely on):
- <what already exists, with file names>
- <dataset facts recorded in PROJECT.md section 6 or in the inspection report>

NOT KNOWN (ask me, do NOT assume):
- <anything the step needs that is not recorded yet, or "none">

WHAT TO BUILD:
1. <small concrete point>
2. <small concrete point>
3. <small concrete point>

CHECKS TO RUN (show the real output):
- <command or test 1 and what a pass looks like>
- <command or test 2 and what a pass looks like>

<STANDARD FOOTER below, pasted unchanged>
```

### STANDARD FOOTER (paste at the end of EVERY prompt)

```
Before anything else, read PROJECT.md fully and WORKFLOW.md Part B and Part E
(the rules are mandatory).
Only touch the files listed under ALLOWED TO TOUCH. Do not add dependencies.
Do NOT assume anything. If anything is ambiguous, missing or contradictory, list
your questions and STOP. Do not pick a default silently and do not carry on.
If this prompt conflicts with PROJECT.md or WORKFLOW.md, STOP and ask which one wins.
Do not run git commands. Do not leave servers running.
When done, reply in the report format from WORKFLOW.md Part E, with the real command
output pasted (not summarized). Write "none" under assumptions/questions only if true.
STOP after this step. Do not start the next step.
```

**What PLAN FIRST means:** the agent replies with (1) the files it will touch, (2) the functions it will write, (3) how it will check the result, (4) any questions. It writes no code until you answer "Go ahead with the plan."

---

## PART D — "Prompt Writer" text to give Gemini

Paste this once at the start of a Gemini chat, then paste each step.

```
You write prompts for a coding agent (Antigravity). I will paste:
(a) PROJECT.md,
(b) WORKFLOW.md Parts B, C and E,
(c) one Stage goal and one Step from WORKFLOW.md.

Write ONE prompt for that step using the Part C template exactly, and end it
with the STANDARD FOOTER from Part C, word for word.

Rules for you:
- Cover only that step. Do not add features, files or extra steps.
- Copy the ALLOWED files exactly from the step. Everything else is forbidden.
- NEVER fill a gap with your own guess. If a detail is missing (a file name, a
  class name, an annotation format, a threshold, a number), put it under
  "NOT KNOWN (ask me, do NOT assume)" in the prompt, or ask me before you write it.
- Only state dataset facts that are written in PROJECT.md section 6 or in the
  inspection report. Never state anything else about FieldPlant or PlantVillage.
- Set MODE to PLAN FIRST if the step is marked PLAN FIRST, otherwise DIRECT.
- Break "WHAT TO BUILD" into 3-6 small, concrete points.
- Include the checks from the step, with commands and what a pass looks like.
- Never remove, shorten or weaken the footer or any rule in Part B.
- Keep the prompt under 350 words, not counting the footer. Plain English.
- If the step needs something from me first (data, advice text, a decision,
  dataset facts), tell me before writing the prompt.
```

---

## PART E — Report format (what the agent must send back)

```
## Report: Stage N, Step N.M
1. Files changed: <created / edited, one line each>
2. What I did: <max 5 bullets>
3. Checks run: <exact command + the REAL output pasted, not summarized>
4. Assumptions / things I could not do / questions: <write "none" only if true; if you had to stop and ask, say what you asked>
5. Suggested commit message: <stage-NN: short text>
```

**Human review checklist (30 seconds):**
- [ ] Only allowed files changed (`git status`)
- [ ] I saw real check output, not just "it works"
- [ ] Item 4 is honest: "none" is believable and nothing was assumed
- [ ] Nothing in `data/` or big model files is staged by mistake

---

## PART F — Git rules

- Work on `main` (solo project).
- **Commit after every stage** (not after every step), once checks pass and you reviewed the report.
- Commit message: `stage-07: calibration and decision levels`
- **Push** only at stages marked **PUSH** below. Also tag them: `git tag stage-07 && git push --tags`.
- Before every commit: `git status` and `git diff --stat`. If a file outside the allowed list shows up, undo it.
- **Raw datasets are never committed:** `data/raw/` (plantvillage, fieldplant, plantdoc), `data/junk`, `data/junk_nonleaf`, `.env`, `.venv`, model files over 50 MB. Small CSVs in `data/splits/` and `data/processed/` are OK.
- `data/raw/plantdoc/` may contain its own `.git` folder from the failed clone. Keep it ignored and never run git commands inside it.
- Something broke badly? `git restore .` (undo uncommitted changes) or `git log` and go back to the last good commit.

---

## PART G — Stages and steps

### Stage 0 — Repo setup  (PUSH)
**Status: not started.** Do these steps first. The `data/raw/` folders already exist; leave them exactly as they are.
**Goal:** empty project skeleton that runs.

- **0.0 [AI] Comprehension check (no code, no files).** Run this first, with the STANDARD FOOTER added:
  ```
  Read PROJECT.md and WORKFLOW.md fully. Do NOT write or edit any files and do NOT run any commands.
  Reply with:
  1. A 10-line summary of what we are building.
  2. The stages you expect, in order.
  3. Every fact about the datasets you are NOT sure of (annotation format, classes,
     labels, licences, counts). Do not guess any of them.
  4. Every ambiguity or contradiction you find in PROJECT.md or WORKFLOW.md.
     Be specific and quote the line.
  5. Any step that would need a new package or a file that is not listed.
  ```
  Check: the summary matches your intent. Item 3 should mention at least: FieldPlant annotation format, FieldPlant classes, class overlap, image decoding, licences. Item 4 should be honest even if short. If it states FieldPlant's format or classes as facts, it is guessing: re-run. Answer its questions by editing PROJECT.md, not only in chat.
- **0.1 [AI] Skeleton.**
  Allowed: all files and folders in PROJECT.md section 9 (empty files with a one-line docstring), `.gitignore`, `README.md` (stub), `requirements.txt`.
  Build: create the folders and files; `.gitignore` for `data/raw`, `data/junk`, `data/junk_nonleaf`, `.venv`, `__pycache__`, `.env`, big model files; requirements: torch, torchvision, numpy, pandas, pillow, opencv-python-headless, scikit-learn, matplotlib, streamlit, tqdm, pytest.
  Check: folder tree matches PROJECT.md section 9. Do not touch the existing `data/raw/` contents.
- **0.2 [AI] Smoke test.**
  Allowed: `tests/test_smoke.py`.
  Build: one test that imports numpy, torch, cv2, streamlit.
  Check: `python -m pytest` passes.

Human: make a venv, `pip install -r requirements.txt`.

**Red flags:** files created outside the skeleton; anything inside `data/raw/` changed; extra packages in requirements.txt; a Prompt 0 reply that claims FieldPlant facts it cannot know.

**Commit:** `stage-00: repo skeleton`. **PUSH** (first push).

---

### Stage 1 — Datasets, verification and scope  (IN PROGRESS)
**Goal:** know exactly what is in both datasets, then lock the scope in one file. Nothing is split, trained or evaluated in this stage.

- **1.1 [DONE] Datasets on disk.**
  - PlantVillage extracted to `data/raw/plantvillage/color/` (54,305 images, 38 category folders).
  - FieldPlant extracted to `data/raw/fieldplant/` (`train/` with 5,157 files, 5,156 of them images, 0 `.txt` files; plus `README.dataset.txt`, `README.roboflow.txt`).
  - PlantDoc: Git checkout failed on Windows (file name with `?`). Not selected. Leave the folder alone.
- **1.2 [HUMAN] [PENDING] Inspect FieldPlant's files.** From the project root in PowerShell:
  ```powershell
  # A. Count FieldPlant files by extension
  Get-ChildItem .\data\raw\fieldplant -File -Recurse |
  Group-Object Extension |
  Select-Object Name, Count |
  Format-Table -AutoSize

  # B. List every non-image file
  Get-ChildItem .\data\raw\fieldplant -File -Recurse |
  Where-Object { $_.Extension -notmatch '^\.(jpg|jpeg|png|webp)$' } |
  Select-Object FullName, Length

  # C. First 20 image names
  Get-ChildItem .\data\raw\fieldplant\train -File |
  Where-Object { $_.Extension -match '^\.(jpg|jpeg|png|webp)$' } |
  Select-Object -First 20 -ExpandProperty Name
  ```
  Then: identify the one non-image file in `train/`, find where the annotations are, and note their format **as observed** (do not assume XML, JSON or TFRecord). If a file is text, open it and copy about 30 lines. Write what you found in PROJECT.md section 6.1 (FieldPlant table).
- **1.3 [HUMAN] [PENDING] PlantVillage per-class counts.**
  ```powershell
  # D. Count PlantVillage images by category
  Get-ChildItem .\data\raw\plantvillage\color -Directory | ForEach-Object {
      [PSCustomObject]@{
          Category = $_.Name
          Images = (Get-ChildItem $_.FullName -File -Recurse |
              Where-Object { $_.Extension -match '^\.(jpg|jpeg|png|webp)$' }).Count
      }
  } | Format-Table -AutoSize
  ```
  Save the output. It is used in step 1.7.
- **1.4 [HUMAN, optional] [PENDING] Record PlantDoc's state only. Do not repair or delete.**
  ```powershell
  Test-Path .\data\raw\plantdoc\train
  Test-Path .\data\raw\plantdoc\.git
  ```
  Write the two answers in PROJECT.md section 6.1 (PlantDoc table).
- **1.5 [HUMAN] [PENDING] Decide how to read the annotations.** Based on 1.2:
  - If the annotations are a plain-text format (for example XML, JSON or CSV), the agent can read them with the Python standard library. No new package is needed.
  - If they are a binary format (for example TFRecord) that needs a package that is not in `requirements.txt`, the owner must decide: approve one small reader package, or check whether the same FieldPlant version can be exported in a plain-text format from the Roboflow page (not verified that this is offered). Do not decide this inside the agent.
  - If no annotation file is found at all, stop and discuss before going further.
- **1.6 [AI] [PENDING] Inspection script (read-only). PLAN FIRST.**
  Allowed: `src/inspect_data.py`, `eval/reports/data_inspection.md` (the script's output).
  Build:
  1. For every image in `data/raw/plantvillage/color` and `data/raw/fieldplant/train`: open it with Pillow (verify, then load), and list every image that fails.
  2. PlantVillage: count per category folder. Count any file name containing `_flipTB`, `_flipLR`, `_90deg`, `_180deg` (expected 0, just report it).
  3. FieldPlant: list non-image files with size. Then parse the annotations **only in the format recorded in 1.2 / 1.5**. Report: class names found, number of annotated boxes per class, number of images with no / one / several different classes. If the format was not recorded, skip this part and say so.
  4. Exact duplicates by file hash inside each dataset (report groups, do not delete anything).
  5. Never write, move or delete any image.
  Check: `eval/reports/data_inspection.md` exists; image totals are shown next to the expected 54,305 and 5,156 with any difference explained; the decode-failure lists are printed.
- **1.7 [HUMAN] [PENDING] Class overlap and scope decision.** Using the inspection report:
  1. Build a table: PlantVillage class ↔ FieldPlant class, only where you are confident they are the same disease on the same crop.
  2. Decide how FieldPlant becomes an evaluation set (PROJECT.md section 6.3, item 5): images with a single mapped class, individual leaf crops, or something else. Record the decision and why.
  3. Choose the crops and diseases (2–3 diseases + healthy per crop where possible). If tomato, potato and grape do not have reliable matches, change the crops. If there is too little reliable overlap, **stop and ask the owner**.
  4. Fill the table in PROJECT.md section 5. List every excluded class and the reason.
- **1.8 [AI] [PENDING] config.py.**
  Allowed: `config.py`.
  Build (give the agent the table from 1.7): `SEED=42, IMG_SIZE=224`, `CROPS`, `CLASSES` (format `crop___disease`), mapping from PlantVillage folder names to our class names, mapping from FieldPlant class names to our class names (only the reliable ones), paths (`data/raw/plantvillage/color`, `data/raw/fieldplant/train`), `ALPHA=0.1`, FieldPlant split proportions (decided only after Stage 1 usable counts and class support are recorded; no fixed proportion assumed beforehand), placeholders for quality and decision thresholds (set later), `AUGMENTED_SUFFIXES=["_flipTB","_flipLR","_90deg","_180deg"]`. No PlantDoc paths.
  Check: `python -c "import config; print(len(config.CLASSES))"` matches the table; every mapped PlantVillage folder exists on disk; every mapped FieldPlant class appears in `data_inspection.md`.

Do not tick Stage 1 until 1.2 to 1.8 are done.

**Red flags:** the agent states FieldPlant's format or classes before you recorded them; an image moved, edited or deleted; `plantdoc` read; a class mapping that is not from your table; a quiet decode failure.

**Commit:** `stage-01: dataset inspection and scope` (script, report, config only).

---

### Stage 2 — Data prep and splits  (PUSH)
**Goal:** clean manifests and named splits. No images are copied. Start only after Stage 1 is complete.

- **2.1 [AI] PlantVillage manifest.**
  Allowed: `src/data_prep.py`.
  Build: read `data/raw/plantvillage/color`, keep only in-scope classes, open every image and exclude any that fail to decode (list them), count files with `AUGMENTED_SUFFIXES` (expected 0) and exclude them, write `data/processed/lab_manifest.csv` (path, class). Write `data/processed/lab_duplicates.csv` (groups of byte-identical files). Print count per class; warn if a class has under 100.
  Check: run it, show counts, excluded numbers and duplicate groups.
- **2.2 [AI] FieldPlant manifest. PLAN FIRST.**
  Allowed: `src/data_prep.py`.
  Build: following the annotation format and evaluation approach recorded in PROJECT.md section 6 (no guessing): keep only images/leaves belonging to mapped classes, open every image to check it decodes, write `data/processed/fp_manifest.csv` with columns path, class, source_image (plus box columns only if leaf crops were chosen; crops are cut when loading, not saved). Write `data/processed/fp_excluded.csv` with each excluded image/leaf and the reason. Print usable and excluded counts, and count per class; warn if a class has under 20.
  Check: counts printed; usable + excluded adds up to the number of inspected items.
- **2.3 [AI] Splits. PLAN FIRST.**
  Allowed: `src/make_splits.py`.
  Build: inspect PlantVillage for exact duplicates (`lab_duplicates.csv`) and any available `leaf_grouping` metadata, then split `lab_train/val/test` (70/15/15) stratified by class keeping every duplicate and leaf group inside one split; split FieldPlant into four **`source_image`-disjoint** subsets—`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, and `fp_test`—using proportions decided after Stage 1 establishes usable counts and class support, stratified by class where possible. Seed 42. FieldPlant is never put into any training split. Save CSVs to `data/splits/`.
  Check: script asserts no path is in two splits and no `source_image` appears in more than one `fp_*` split; prints sizes and per-class counts for every split; warns if any FieldPlant calibration/test subset or class has low support.


**Red flags:** any FieldPlant item in a training split; images copied instead of listed; usable + excluded not adding up; a `source_image` in both `fp_*` splits; a decode failure dropped without being listed.

**Commit:** `stage-02: manifests and splits` (CSVs only). **PUSH.**

---

### Stage 3 — Junk set (for testing `UNABLE TO IDENTIFY`)
**Goal:** physical bad and out-of-scope photos, made without field work.

- **3.1 [HUMAN, optional but good] Non-leaf images.** Put 20–30 non-leaf images in `data/junk_nonleaf/` (a room, a hand, a table, a flower, a random object). Phone gallery or free images.
- **3.2 [AI] Generate junk.**
  Allowed: `src/make_junk.py`.
  Build: write physical junk images into `data/junk/`:
  (a) `unsupported_crop`: up to 100 random PlantVillage images from crops NOT in scope;
  (b) `blur`: Gaussian-blurred copies of up to 100 random `fp_calib_quality` items and up to 100 random `fp_test` items (predetermined transformation on `fp_test` only, without inspecting `fp_test` labels, evaluating model predictions, or tuning any parameters);
  (c) `dark`: darkened copies (brightness × 0.25) of the same kind;
  (d) `nonleaf`: copies from `data/junk_nonleaf/`.
  Rule: `blur` and `dark` copies made from `fp_calib_quality` go to `junk_calib`; predetermined `blur` and `dark` copies made from `fp_test` go to `junk_test` (without inspecting `fp_test` labels, evaluating model predictions, or tuning any parameters); `unsupported_crop` and `nonleaf` files are assigned to `junk_calib` and `junk_test` half and half with no source overlap. Do NOT create crop-mismatch cases from `fp_test` in Stage 3.2. If fewer items exist than asked, use all and report it. Save `data/splits/junk_calib.csv` and `junk_test.csv` with columns `path, junk_type, source`.
  Check: run it, show counts per type per split.
- **3.3 [AI] Junk checker.**
  Allowed: `eval/check_junk.py`.
  Build: print counts; assert no `source` appears in both `junk_calib` and `junk_test`; assert no `junk_test` source appears in `fp_calib_quality`, `fp_calib_temp`, or `fp_calib_conf`; assert no `junk_calib` source appears in `fp_test`.
  Check: all asserts pass.

**Red flags:** junk for `junk_test` made from `fp_calib_*` (or the other way round); `fp_test` labels or predictions inspected, crop-mismatch cases created, or parameters tuned during Stage 3.2; raw files edited in place; fewer junk items than asked without a report.

**Commit:** `stage-03: junk set` (CSVs only).

---

### Stage 4 — Train the classifier
**Goal:** one classifier trained on PlantVillage only.

- **4.1 [AI] Training script. PLAN FIRST.**
  Allowed: `src/train.py`.
  Build: EfficientNet-B0 pretrained, new head for `len(CLASSES)`; augmentations (rotation, flip, colour jitter, random crop, blur); train on `lab_train`, validate on `lab_val`; save best weights to `--out`; log to `eval/reports/train_log_<name>.csv`. Args: `--epochs --batch --lr --out --debug`. Never load `lab_test`, `fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, `fp_test`, or `junk_test`.
  Check: `python src/train.py --debug --out models/debug.pt` runs on CPU with a tiny subset and saves a file.
- **4.2 [HUMAN] Train on Colab (Run A).** The raw datasets are not in Git, so upload what Colab needs (the in-scope PlantVillage folders and the CSVs) through Google Drive. Run A: `models/classifier_lab.pt`. Download it into `models/`. FieldPlant is never used for classifier training.
- **4.3 [AI] Predict helper.**
  Allowed: `src/predict.py`, `config.py` (add `MODEL_PATH` constant only).
  Build: `predict_probs(image, crop, model_path=None)` computes global probabilities/logits across all supported classes first to check whether the global top class belongs to another supported crop (`crop_mismatch`), then produces crop-specific probabilities and logits. Explicitly note that this global check alone does not detect every unsupported disease or non-leaf image (which must be evaluated separately). Default model is `classifier_lab.pt`.
  Check: smoke-test on appropriate `lab_val` examples (including a cross-crop `lab_val` example from another supported crop, where available) and print the output. Do NOT use `fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, or `fp_test` for this smoke test, and do not use it to tune classifier parameters or select a model.

**Red flags:** `lab_test`, `fp_test`, or any `fp_calib_*` split loaded by the training script or prediction-helper smoke test; FieldPlant used for training; long training on the local machine; a different model architecture; extra packages.

**Commit:** `stage-04: classifier and predict helper` (weights only if under 50 MB).

---

### Stage 5 — Baseline evaluation  (PUSH)
**Goal:** evaluate model development and selection on `lab_val` only, without touching `lab_test`, `fp_test`, `junk_test`, or using any FieldPlant calibration subset for classifier model selection.

- **5.1 [AI] Evaluate.**
  Allowed: `eval/evaluate.py`.
  Build: evaluate the model on `lab_val` only (accuracy, per-class precision/recall/F1, confusion matrix image). Write `eval/reports/baseline.md`. Do NOT load `lab_test`, `fp_test`, or `junk_test`, and do NOT use any FieldPlant calibration subset (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) for classifier model selection. Never combine PlantVillage and FieldPlant accuracy into one number.
  Check: report contains the `lab_val` metrics table and confusion matrix; `lab_test`, `fp_test`, `junk_test`, and `fp_calib_*` are not loaded.
- **5.2 [HUMAN] Review `lab_val` results.**
  Use `lab_val` only to judge the model and select between training runs (e.g., Run C on Colab with more epochs or stronger augmentation). Do NOT use `lab_test`, `fp_test`, `junk_test`, or any reserved FieldPlant calibration subset (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) for classifier model selection. FieldPlant is never used for classifier training.

**Red flags:** `lab_test`, `fp_test`, or `junk_test` loaded; any FieldPlant subset used for classifier training or model selection; one combined lab+field accuracy number.

**Commit:** `stage-05: baseline evaluation`. **PUSH.**

---

### Stage 6 — Photo quality gate
**Goal:** reject bad photos before they reach the model.

- **6.1 [AI] Quality checks.**
  Allowed: `src/quality.py`, `config.py` (add constants only).
  Build: `check_quality(image)` returns `{ok, reasons, message_en}`. Checks: blur (Laplacian variance), brightness, and minimum resolution only. State explicitly in docstrings and outputs that these are image-quality checks, not reliable leaf/non-leaf recognition. Specific messages such as "Too dark. Move to better light."
  Check: runs on 4 sample images.
- **6.2 [AI] Tune thresholds.**
  Allowed: `eval/tune_quality.py`, `config.py` (thresholds only).
  Build: run on good items from `fp_calib_quality` vs **only the `blur` and `dark` examples in `junk_calib`** to tune blur/brightness thresholds. `unsupported_crop` and `nonleaf` examples in `junk_calib` may be reported descriptively or used for software checks, but must NOT be used to tune quality thresholds. Report quality-gate pass/flag rates separately by junk type. Do NOT tune on `fp_calib_temp`, `fp_calib_conf`, `fp_test`, or `junk_test`.
  Check: target about 90%+ of good photos pass and 80%+ of `blur`/`dark` junk is flagged. Report the real numbers separately by junk type and state explicitly that reliable non-leaf or unsupported-crop rejection is not claimed from blur, brightness, or resolution thresholds alone.
- **6.3 [AI] Tests.**
  Allowed: `tests/test_quality.py`.
  Build: 4 tests (good, blurry, dark, low-resolution) using small sample images from `demo/`.
  Check: `python -m pytest tests/test_quality.py` passes.

**Red flags:** thresholds loosened to hit the targets without saying so; `unsupported_crop` or `nonleaf` used to tune quality thresholds; tuning on `fp_test` or `junk_test`; claiming reliable leaf detection from image-quality checks.

**Commit:** `stage-06: photo quality gate`.

---

### Stage 7 — Confidence and "not sure"  (PUSH)
**Goal:** calibrated uncertainty and conservative abstention.

- **7.1 [AI] Temperature scaling.**
  Allowed: `src/calibration.py`.
  Build: fit temperature on `fp_calib_temp` only; save `models/temperature.json`. Print the size of `fp_calib_temp` and warn if support is small.
  Check: show before/after calibration error on `fp_calib_temp`.
- **7.2 [AI] Prediction sets. PLAN FIRST.**
  Allowed: `src/calibration.py`.
  Build: conformal threshold at `ALPHA` from `fp_calib_conf` only; `prediction_set(probs)` returns the classes in the set; save `models/conformal.json`. Report the limitation honestly if `fp_calib_conf` support is small, without claiming formal conformal coverage guarantees.
  Check: print the threshold and average set size on `fp_calib_conf`.
- **7.3 [AI] Decision levels.**
  Allowed: `src/decision.py`, `config.py` (thresholds only).
  Build: `decide(probs, crop_mismatch=False)` enforces explicit precedence:
  1. If `crop_mismatch=True`, always return `CANNOT_TELL`, regardless of prediction-set size or top probability.
  2. Otherwise, return `SURE` only when the prediction set has exactly 1 class, the top probability passes the approved threshold, and no mismatch exists.
  3. Otherwise, return `POSSIBLE` when the prediction set contains 2–3 classes.
  4. Otherwise, return `CANNOT_TELL` for a larger set or insufficient confidence.
  Map internal codes to farmer-facing labels: `SURE` → `HIGH CONFIDENCE`, `POSSIBLE` → `POSSIBLE MATCHES`, `CANNOT_TELL` → `UNABLE TO IDENTIFY`. Thresholds live in `config.py`.
  Check: prints for 3 made-up probability vectors plus 1 mismatch case (including a case where set size is 2–3 and `crop_mismatch=True`, verifying it returns `CANNOT_TELL`).
- **7.4 [AI] Trust evaluation (first evaluation/reporting use of `fp_test` and `junk_test`). PLAN FIRST.**
  Allowed: `eval/eval_trust.py`.
  Build:
  - On `fp_test`: report coverage (compared against `1 - ALPHA`, noting calibration-size limitations without claiming formal guarantees), average prediction-set size, share of each decision level, accuracy among `SURE` (`HIGH CONFIDENCE`) predictions, **False Confident Rate** (count of `fp_test` items predicted as `SURE` and incorrect, divided by total `fp_test` items), and reliability diagram image.
  - On physical `junk_test`: report share ending as retake or `CANNOT_TELL` (`UNABLE TO IDENTIFY`) separately by actual physical junk type (`blur`, `dark`, `unsupported_crop`, `nonleaf`; run the quality gate first, then the model).
  - Controlled crop-mismatch challenge (separate from physical `junk_test`): run in memory on eligible `fp_test` items using their verified actual crop label to assign a different supported crop as the user's selected crop, without altering/overwriting images, persisting physical copies, or tuning any parameters. Report as a separate controlled crop-mismatch evaluation condition (or report as unavailable/limited if `fp_test` classes do not support it).
  - Write `eval/reports/trust.md` and note the sizes of `fp_calib_temp` and `fp_calib_conf`.
  Check: the report exists with all numbers separated (never combining coverage, False Confident Rate, and junk rejection). Never change thresholds after seeing Stage 7.4 results. Do NOT load `lab_test`.

**Red flags:** any threshold changed after reading `trust.md`; `fp_test` or `junk_test` used in 7.1 to 7.3; `lab_test` loaded in Stage 7; physical image copies created for crop-mismatch; small calibration support or coverage limitations omitted; False Confident Rate computed with wrong denominator; `crop_mismatch=True` returning `POSSIBLE` or `SURE`.

**Commit:** `stage-07: calibration and decision levels`. **PUSH.**

---

### Stage 8 — Advice knowledge base
**Goal:** source-locked advice.

- **8.1 [AI] Structure and loader.**
  Allowed: `advice_data/advice_schema.md`, `advice_data/advice.json`, `src/advice.py`.
  Build: one empty entry per class with fields: `class_id, symptoms_en, what_to_do_en, source_name, source_url, date_checked, status, hi, mr`. `get_advice(class_id, lang)` returns the card, or "No approved advice available" if status is not `verified` or the source is empty.
  Check: calling it on an empty entry returns the refusal message.
- **8.2 [HUMAN] Fill the advice.** Copy wording closely from ICAR, a state agriculture university (e.g. MPKV Rahuri), TNAU or the state agriculture department. Fill source name, link, date, set status `verified`. No pesticide name or dose unless the source gives it for that crop.
- **8.3 [AI] Advice checker.**
  Allowed: `eval/check_advice.py`.
  Build: list every in-scope class and whether it has a verified entry with a source link.
  Check: all classes verified (healthy classes may have a short "no treatment needed" note).


**Red flags:** the agent writing advice text, pesticide names or doses; an entry marked `verified` by the agent; a missing entry showing made-up text.

**Commit:** `stage-08: advice knowledge base`.

---

### Stage 9 — Severity estimate (DEFERRED — POST-MVP / FUTURE WORK)
**Status: deferred.** Numeric disease-severity estimation is deferred from MVP implementation until validated leaf masks, lesion masks, and human/expert comparison annotations are available. Do not implement or display numeric damage percentages in MVP Stages 10, 11, 13, or 15.

---

### Stage 10 — Pipeline  (PUSH)
**Goal:** one function that runs the full MVP inference flow.

- **10.1 [AI] analyze(). PLAN FIRST.**
  Allowed: `src/pipeline.py`.
  Build: `analyze(image, crop)` in this exact order: quality check -> global prediction and crop-mismatch check -> crop-specific probabilities -> calibration -> decision with explicit precedence (`crop_mismatch=True` always -> `CANNOT_TELL`; returning internal code `SURE` / `POSSIBLE` / `CANNOT_TELL` and farmer-facing label `HIGH CONFIDENCE` / `POSSIBLE MATCHES` / `UNABLE TO IDENTIFY`) -> verified advice lookup. Do not include numeric severity in MVP output. Return one dict with all parts.
  Check: smoke-test using `lab_val` for normal prediction/pipeline checks and existing controlled `demo/` or test fixtures for bad-photo, crop-mismatch, and unsupported-input software tests; print the dicts. Do NOT use `fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, `fp_test`, `junk_calib`, or `junk_test` for general pipeline smoke tests, and do not tune thresholds or model parameters during smoke tests.
- **10.2 [AI] Pipeline tests.**
  Allowed: `tests/test_pipeline.py`.
  Build: software tests using `lab_val` / controlled `demo/` / test fixtures covering: clear leaf gives `SURE` (`HIGH CONFIDENCE`) or `POSSIBLE` (`POSSIBLE MATCHES`); bad photo gives retake; cross-crop mismatch always gives `CANNOT_TELL` (`UNABLE TO IDENTIFY`) regardless of set size; unsupported crop name is rejected cleanly; unsupported-disease and non-leaf limitations are documented.
  Check: `python -m pytest` passes fully.

**Red flags:** swallowed exceptions; made-up default labels; any step of the pipeline order skipped quietly; `crop_mismatch=True` not overriding `POSSIBLE`/`SURE`; numeric severity included in MVP output; `fp_calib_*`, `fp_test`, `junk_calib`, or `junk_test` used for general smoke tests.

**Commit:** `stage-10: pipeline`. **PUSH.**

---

### Stage 11 — App  (PUSH)
**Goal:** a clean demo screen.

- **11.1 [AI] Basic app.**
  Allowed: `app/app.py`.
  Build: crop dropdown, upload, call `pipeline.analyze` (the app must contain no model logic), show a spinner.
  Check: `streamlit run app/app.py` starts; the agent describes what is shown.
- **11.2 [AI] Result cards.**
  Allowed: `app/app.py`.
  Build: a separate card for each result using the farmer-facing labels: retake / `HIGH CONFIDENCE` / `POSSIBLE MATCHES` (with "how to tell apart") / `UNABLE TO IDENTIFY`. Show verified advice with source link and date, and the safety note in the footer. Do not display numeric damage % in the MVP UI.
  Check: test with 4 images, one per case.
- **11.3 [AI] Error handling.**
  Allowed: `app/app.py`.
  Build: friendly messages for no file, wrong file type, huge file, and any crash.
  Check: try a .txt file and an empty upload.
- **11.4 [HUMAN] Try 8 images yourself** (good, bad, junk, each crop). Write down anything confusing.

**Red flags:** model logic inside `app.py`; advice shown without a source; the safety note missing; numeric damage % shown; a crash instead of a friendly message.

**Commit:** `stage-11: streamlit app`. **PUSH.**

---

### Stage 12 — Hindi and Marathi
**Goal:** the farmer can read it.

- **12.1 [AI] UI strings.**
  Allowed: `src/i18n.py`, `app/app.py`.
  Build: a dict of every UI string in en/hi/mr, `t(key, lang)`, a language selector in the sidebar, English fallback if a string is missing.
  Check: switch language and show that every label changes.
- **12.2 [HUMAN] Advice translations.** Add `hi` and `mr` text to `advice.json`. Machine translation is fine as a first draft, but have a Hindi or Marathi speaker read it.
- **12.3 [AI] Wire advice languages.**
  Allowed: `src/advice.py`, `app/app.py`.
  Build: return advice in the chosen language, with an English fallback and a small note when falling back.
  Check: test all three languages on one disease.


**Red flags:** machine-translated advice marked verified; a missing string shown blank instead of falling back to English.

**Commit:** `stage-12: hindi and marathi`.

---

### Stage 13 — Final evaluation  (PUSH)
**Goal:** the numbers for the pitch.

- **13.1 [AI] One report.**
  Allowed: `eval/final_report.py`.
  Build: unlock `lab_test` for the first time and write `eval/reports/FINAL.md` with: for each dataset the usable images, excluded images and reasons, class mapping, and image counts per split; final accuracy on `lab_test` and on reserved independent `fp_test` (matched classes only), reported as two separate results; exploratory coverage on `fp_test` (compared against `1 - ALPHA`, noting `fp_calib_conf` size without claiming formal guarantees); **False Confident Rate** (count of `fp_test` items predicted as `SURE` and incorrect, divided by total `fp_test` items, plus accuracy among `SURE` predictions reported separately); physical `junk_test` rejection/retake rates reported separately by type (`blur`, `dark`, `unsupported_crop`, `nonleaf`); the separate controlled in-memory crop-mismatch challenge result from Stage 7.4 (without altering the procedure, or noting if unavailable/limited); quality-gate rates on `fp_calib_quality` vs `junk_calib` by type; honest limitations (including that FieldPlant is a research dataset with leaf annotations and does not prove performance on local farmer photographs); and 3 charts (PNG) ready for slides. Numbers from `trust.md` must match. Do not combine coverage, False Confident Rate, and junk rejection into one metric, and do not report numeric severity error (deferred to future work).
  Check: file exists; `lab_test` and `fp_test` results are reported separately; spot-check 3 numbers against `trust.md`.
- **13.2 [HUMAN]** Pick 3 headline numbers. Write them in PROJECT.md. Prepare the honest-limits slide from PROJECT.md section 15.

**Red flags:** numbers that differ from `trust.md`; a combined lab+field metric; False Confident Rate using `SURE` count as denominator; numeric severity error reported; limitations left out.

**Commit:** `stage-13: final evaluation`. **PUSH.**

---

### Stage 14 — (Optional) Grad-CAM
Do this only if Stages 0–13 are done.

- **14.1 [AI] Heatmap.**
  Allowed: `src/explain.py`.
  Build: Grad-CAM overlay for the predicted class on EfficientNet-B0.
  Check: saves overlays for 3 images.
- **14.2 [AI] Show in app.**
  Allowed: `app/app.py`.
  Build: an expander "Where the model looked" with the note: "This shows what the model focused on. It is not proof of the diagnosis."
  Check: shows only for a SURE result.


**Red flags:** heatmap shown for results that are not SURE; wording that calls the heatmap proof.

**Commit:** `stage-14: gradcam`.

---

### Stage 15 — Demo, docs, release  (PUSH + tag)
**Goal:** it works for the judges, even if the internet fails.

- **15.1 [AI] README.**
  Allowed: `README.md`.
  Build: what it is, how it differs, setup, how to run, results (from `FINAL.md`), honest limits (describing FieldPlant accurately as a research dataset with leaf annotations and not proof of local farmer-photo performance, noting deferred severity), data and advice sources, and dataset credits.
  Check: a fresh reader can follow the setup steps.
- **15.2 [AI] Demo mode.**
  Allowed: `app/app.py`, `demo/` (small sample images only).
  Build: a sidebar "Demo mode" with 6 preloaded images covering retake, `HIGH CONFIDENCE`, `POSSIBLE MATCHES`, `UNABLE TO IDENTIFY`, plus crop-mismatch and junk examples, without showing numeric severity. Use a few PlantVillage / FieldPlant images only after the human has checked each dataset's licence, and credit them in the README.
  Check: demo mode runs with no uploads.
- **15.3 [HUMAN] Backup and pitch.**
  - Screen-record a full working demo as backup.
  - Slides: problem, gap in other projects, our approach, the 3 numbers, live demo, honest limits.
  - One-line pitch: "An app that tells farmers when it is not sure, and only gives advice it can source."
- **15.4 [HUMAN] Fresh clone test.** Clone the repo into a new folder, install, run. Fix what breaks. (The raw data is not in Git, so note in the README where the datasets must be placed.)

**Red flags:** images used without a licence check; README claims that are not in `FINAL.md`; numeric severity shown; a demo that needs the internet.

**Commit:** `stage-15: demo and docs`. **PUSH** and `git tag v1.0`.

---

## PART H — When things go wrong

| Problem | What to do |
|---|---|
| Agent changed other files | `git restore <file>`; remind it of Part B rule 2; rerun the step |
| Agent skipped checks | Ask it to run them and paste the output |
| Agent guessed or assumed something (format, class names, thresholds, file names) | Revert. Re-prompt with the failure pattern from Part A. Add the missing fact to PROJECT.md so nothing is left to guess |
| Report says "I assumed ..." | Treat the step as failed. The rule is to stop and ask before acting. Revert, answer the question in PROJECT.md, rerun |
| Check fails twice | Stop. Paste the report to Gemini/Claude and ask for a smaller step |
| FieldPlant annotations can't be found or read | Stop at Stage 1.5. Owner decides: approve a small reader package, try another export format, or change the plan. Don't guess the format |
| Too little reliable class overlap between PlantVillage and FieldPlant | Stop at Stage 1.7 and ask the owner. Do not invent mappings or pick another dataset |
| An image fails to open | It is listed in the inspection report and excluded from manifests. Never edit the raw file |
| Windows path error (`?`, `:`, `*` in a file name) | Don't fight it. Skip that file or dataset and report it. This is what stopped PlantDoc |
| Model weak on `lab_val` | More epochs or stronger augmentation, retrain on Colab. Decide with `lab_val`, never `lab_test`, `fp_test`, `junk_test`, or any `fp_calib_*` subset. FieldPlant is never used for classifier training |
| A class has too few images | Drop that disease from scope (redo Stage 1.7 and 1.8) |
| `fp_calib_temp` or `fp_calib_conf` very small | Keep going, report the limitation explicitly, and do not claim formal conformal coverage guarantees |
| `fp_calib_quality` / `junk_calib` quality-gate check weak on `nonleaf` or `unsupported_crop` | Report it honestly; do not tune blur/brightness thresholds on `nonleaf`/`unsupported_crop` and do not claim reliable leaf detection from image-quality checks |
| `data/raw/plantdoc/.git` shows up in `git status` | It must stay ignored. Check `.gitignore` covers `data/raw/`. Never run git inside that folder |
| Agent wants a new package | Allow only if needed and approved; the human adds it to requirements.txt |
| Out of time | Ship Stages 0–13 + 15. Skip 14 |

---

## PART I — Quick reference: what "pass" means at each stage

| Stage | One-line pass condition |
|---|---|
| 0 | Prompt 0 reply lists the FieldPlant unknowns and guesses nothing; skeleton matches PROJECT.md section 9; `python -m pytest` passes; `data/raw/` untouched |
| 1 | Inspection report exists and matches verified local counts (differences explained); overlap table and scope filled in by you; every mapping in `config.py` exists on disk or in the report |
| 2 | Manifests show usable and excluded counts; `lab_*` duplicate/leaf-group checked; `fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`, `fp_test` disjoint by `source_image`; no FieldPlant item in any training split; all overlap asserts pass |
| 3 | Physical junk split from the right side (`fp_calib_quality` `blur`/`dark` -> `junk_calib`; predetermined `blur`/`dark` from `fp_test` -> `junk_test` without inspecting labels, predictions, or tuning parameters; no crop-mismatch created from `fp_test`); counts per type per split printed; asserts pass |
| 4 | Debug run saves a file; Colab model downloaded; predict checks global crop mismatch before crop-specific filtering; smoke-tested on `lab_val` only |
| 5 | Model selection uses `lab_val` only; `lab_test`, `fp_test`, `junk_test`, and `fp_calib_*` are not used for classifier selection |
| 6 | Quality gate (blur/brightness/resolution only) tuned on `fp_calib_quality` vs `blur`/`dark` in `junk_calib` only; pass/flag rates reported separately by junk type; non-leaf limitation stated |
| 7 | Temperature saved from `fp_calib_temp`; conformal threshold saved from `fp_calib_conf` (limitations noted if small); `crop_mismatch=True` overrides set size to `CANNOT_TELL`; coverage and False Confident Rate (total `fp_test` denominator) reported on `fp_test`; rejection/retake rates on `junk_test` reported separately by junk type; controlled crop-mismatch challenge reported separately; thresholds untouched afterwards; `lab_test` not loaded |
| 8 | Every in-scope class has a human-verified entry with a source link; a missing entry shows the refusal message |
| 9 | Deferred post-MVP (until validated leaf/lesion masks and human/expert annotations exist) |
| 10 | Pipeline tests pass using `lab_val` and controlled `demo/`/test fixtures; global crop-mismatch check runs before crop filtering and overrides set size; no numeric severity; internal codes and farmer-facing labels consistent |
| 11 | All four result cards appear (`retake`, `HIGH CONFIDENCE`, `POSSIBLE MATCHES`, `UNABLE TO IDENTIFY`); no numeric damage %; bad files give friendly errors; safety note always visible |
| 12 | Every label changes in Hindi and Marathi; advice falls back to English with a note |
| 13 | `FINAL.md` unlocks `lab_test` for the first time, matches `trust.md`, reports `lab_test` and `fp_test` separately, and omits numeric severity error |
| 14 | Heatmap only for `SURE` (`HIGH CONFIDENCE`); "not proof" note shown |
| 15 | Demo mode works offline (retake, all 3 decision outcomes, mismatch, junk; no numeric severity); README matches `FINAL.md`; licences checked; a fresh clone runs |
