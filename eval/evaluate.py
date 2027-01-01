"""Stage 5.1: Baseline classifier evaluation on lab_val.csv ONLY (Rule 8 compliant)."""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402
from src.predict import load_classifier, predict_batch  # noqa: E402

ALLOWED_SPLIT_NAME = "lab_val.csv"
FORBIDDEN_TOKENS = ("lab_test", "fp_calib", "fp_test", "junk_calib", "junk_test", "fieldplant")


def load_lab_val_rows(csv_path: Path) -> list[tuple[str, str]]:
    """Load (relative_path, class_name) strictly from data/splits/lab_val.csv."""
    if csv_path.name.lower() != ALLOWED_SPLIT_NAME:
        raise ValueError(
            f"Stage 5.1 permits {ALLOWED_SPLIT_NAME} ONLY; refused to open {csv_path}"
        )
    if any(tok in str(csv_path).lower() for tok in FORBIDDEN_TOKENS):
        raise ValueError(f"Refusing to open forbidden split file: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Validation split CSV not found: {csv_path}")

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rel_path = row["path"]
            cls_name = row["class"]
            if "fieldplant" in rel_path.lower():
                raise ValueError(f"FieldPlant path detected inside lab_val.csv: {rel_path}")
            rows.append((rel_path, cls_name))
    return rows


def save_confusion_matrix_plot(
    cm: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> None:
    """Save raw-count confusion matrix heatmap PNG using headless Agg backend."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    short_labels = [c.replace("___", "\n") for c in classes]

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        xlabel="Predicted class",
        ylabel="True class",
        title="Baseline Confusion Matrix — lab_val (PlantVillage, T=1.0)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _conf_stats(vals: list[float]) -> str:
    if not vals:
        return "n=0 (N/A)"
    return (
        f"n={len(vals):,} | mean={statistics.mean(vals):.4f} | "
        f"median={statistics.median(vals):.4f} | min={min(vals):.4f}"
    )


def format_markdown_report(
    model_path: Path,
    ckpt: dict[str, Any],
    classes: list[str],
    y_true: list[str],
    y_pred: list[str],
    confs: list[float],
    paths: list[str],
    cm: np.ndarray,
    cm_plot_rel: str,
) -> str:
    """Build eval/reports/baseline.md content for lab_val ONLY."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="weighted", zero_division=0
    )

    correct_confs: list[float] = []
    wrong_confs: list[float] = []
    errors: list[tuple[str, str, str, float]] = []
    cross_crop_errors = 0

    for rel_path, yt, yp, cf in zip(paths, y_true, y_pred, confs):
        if yt == yp:
            correct_confs.append(cf)
        else:
            wrong_confs.append(cf)
            errors.append((rel_path, yt, yp, cf))
            if yt.split("___")[0] != yp.split("___")[0]:
                cross_crop_errors += 1

    meta = ckpt.get("metadata", {})
    lines = [
        "# Baseline Classifier Evaluation — `lab_val` Only (Stage 5.1)",
        "",
        "> **Rule 8 / Test-Lock Notice:** This report evaluates `models/classifier_lab.pt` on "
        "`data/splits/lab_val.csv` **ONLY**. Locked test sets (`lab_test`, `fp_test`, `junk_test`) "
        "and reserved FieldPlant calibration subsets (`fp_calib_quality`, `fp_calib_temp`, `fp_calib_conf`) "
        "were **NOT** read or used for model selection.",
        "",
        f"- **Model checkpoint:** `{model_path.relative_to(config.PROJECT_ROOT).as_posix()}`",
        f"- **Architecture:** `{ckpt.get('arch', 'efficientnet_b0')}` (`img_size={ckpt.get('img_size', config.IMG_SIZE)}`)",
        f"- **Temperature:** `1.0` (raw uncalibrated softmax; calibration happens in Stage 7)",
        f"- **Evaluation split:** `data/splits/lab_val.csv` ({len(y_true):,} images)",
        f"- **Checkpoint metadata:** `{meta}`",
        "",
        "## 1. Overall Metrics (`lab_val`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Accuracy | {acc:.4f} ({sum(yt == yp for yt, yp in zip(y_true, y_pred)):,}/{len(y_true):,}) |",
        f"| Macro Precision | {float(macro_p):.4f} |",
        f"| Macro Recall | {float(macro_r):.4f} |",
        f"| Macro F1 | {float(macro_f1):.4f} |",
        f"| Weighted F1 | {float(weighted_f1):.4f} |",
        f"| Total Errors | {len(errors):,} |",
        f"| Cross-Crop Errors (`corn` ↔ `tomato`) | {cross_crop_errors:,} |",
        "",
        "## 2. Per-Class Metrics (`lab_val`)",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls_name, s, p, r, f in zip(classes, sup_c, prec_c, rec_c, f1_c):
        lines.append(f"| `{cls_name}` | {int(s):,} | {float(p):.4f} | {float(r):.4f} | {float(f):.4f} |")

    lines.extend(
        [
            "",
            "## 3. Raw Uncalibrated Confidence Summary (`T = 1.0`)",
            "",
            f"- **Correct predictions:** {_conf_stats(correct_confs)}",
            f"- **Incorrect predictions:** {_conf_stats(wrong_confs)}",
            "",
            "## 4. Confusion Matrix (`lab_val`)",
            "",
            f"Heatmap image: `{cm_plot_rel}`",
            "",
            "| True \\ Pred | " + " | ".join(f"`{c}`" for c in classes) + " |",
            "|---|" + "|".join(["---:"] * len(classes)) + "|",
        ]
    )
    for i, cls_name in enumerate(classes):
        row_vals = " | ".join(str(int(cm[i, j])) for j in range(len(classes)))
        lines.append(f"| `{cls_name}` | {row_vals} |")

    lines.extend(
        [
            "",
            "## 5. Misclassified `lab_val` Images",
            "",
        ]
    )
    if not errors:
        lines.append("None (100% accuracy on `lab_val`).")
    else:
        lines.append("| Path | True Class | Predicted Class | Raw Confidence (`T=1.0`) |")
        lines.append("|---|---|---|---:|")
        for rel_path, yt, yp, cf in sorted(errors, key=lambda e: (-e[3], e[0])):
            lines.append(f"| `{rel_path}` | `{yt}` | `{yp}` | {cf:.4f} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Run Stage 5.1 baseline evaluation strictly on data/splits/lab_val.csv."""
    model_path = config.MODELS_DIR / "classifier_lab.pt"
    val_csv = config.SPLITS_DIR / ALLOWED_SPLIT_NAME
    rows = load_lab_val_rows(val_csv)

    model, ckpt = load_classifier(model_path, device="cpu")
    classes = list(ckpt["classes"])

    items = [(config.PROJECT_ROOT / rel_path, None) for rel_path, _ in rows]
    print(f"Evaluating {model_path.name} on {ALLOWED_SPLIT_NAME} ({len(items):,} images, device=cpu, T=1.0)...")
    preds = predict_batch(model, ckpt, items, batch_size=32, temperature=1.0, device="cpu")

    paths = [rel_path for rel_path, _ in rows]
    y_true = [cls_name for _, cls_name in rows]
    y_pred = [p["predicted_class"] for p in preds]
    confs = [float(p["confidence"]) for p in preds]

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_plot_path = config.REPORTS_DIR / "confusion_matrix_lab_val.png"
    save_confusion_matrix_plot(cm, classes, cm_plot_path)

    report_path = config.REPORTS_DIR / "baseline.md"
    cm_plot_rel = cm_plot_path.relative_to(config.PROJECT_ROOT).as_posix()
    report_md = format_markdown_report(
        model_path, ckpt, classes, y_true, y_pred, confs, paths, cm, cm_plot_rel
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    acc = float(accuracy_score(y_true, y_pred))
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    n_errors = sum(yt != yp for yt, yp in zip(y_true, y_pred))
    n_cross = sum(
        1 for yt, yp in zip(y_true, y_pred) if yt != yp and yt.split("___")[0] != yp.split("___")[0]
    )
    print(f"Wrote: {report_path}")
    print(f"Wrote: {cm_plot_path}")
    print(
        f"lab_val summary: acc={acc:.4f} ({len(y_true) - n_errors:,}/{len(y_true):,}) | "
        f"macro_f1={float(macro_f1):.4f} | errors={n_errors} | cross_crop_errors={n_cross}"
    )


if __name__ == "__main__":
    main()
