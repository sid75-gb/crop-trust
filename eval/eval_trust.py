"""Stage 7.4: Reporting-only Trust & Uncertainty Evaluation.

Evaluates the locked Stage 6 + Stage 7 system on:
  - data/splits/fp_test.csv (1,342 leaf-crop boxes across 839 source_images)
  - data/splits/junk_test.csv (263 physical junk images, crop_mismatch=False)
  - Controlled in-memory crop-mismatch challenge (flipped selected_crop on fp_test)

STRICT REPORTING-ONLY & TEST-LOCK RULES:
  - Never modify config.py, models/, src/, or any dataset/split file.
  - Strictly refuse to open lab_test, lab_val, lab_train, fp_calib_*, junk_calib, or plantdoc.
  - Zero logic duplication: imports src.predict, src.quality, src.calibration, src.decision.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402
from src.calibration import (  # noqa: E402
    DEFAULT_ECE_BINS,
    apply_temperature,
    compute_accuracy,
    compute_ece,
    compute_nll,
    load_conformal,
    load_temperature,
    prediction_set,
)
from src.decision import LABEL_MAP, check_crop_mismatch, decide  # noqa: E402
from src.predict import load_classifier, predict_batch  # noqa: E402
from src.quality import check_quality  # noqa: E402

ALLOWED_SPLITS = {"fp_test.csv", "junk_test.csv"}
FORBIDDEN_TOKENS = (
    "lab_test",
    "lab_val",
    "lab_train",
    "fp_calib_quality",
    "fp_calib_temp",
    "fp_calib_conf",
    "junk_calib",
    "plantdoc",
)

REPORT_PATH = config.REPORTS_DIR / "trust.md"
PLOT_PATH = config.REPORTS_DIR / "reliability_diagram_fp_test.png"


def _assert_allowed_split(csv_path: Path) -> None:
    """Strictly enforce Step 7.4 test-lock rules."""
    low = str(csv_path).lower()
    if any(tok in low for tok in FORBIDDEN_TOKENS):
        raise ValueError(f"Step 7.4 test-lock violation: refused to open {csv_path}")
    if csv_path.name.lower() not in ALLOWED_SPLITS:
        raise ValueError(
            f"Step 7.4 permits ONLY {sorted(ALLOWED_SPLITS)}; refused to open {csv_path}"
        )
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")


def _load_fp_test(csv_path: Path) -> list[dict[str, Any]]:
    _assert_allowed_split(csv_path)
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "rel_path": row["path"],
                    "path": config.PROJECT_ROOT / row["path"],
                    "class": row["class"],
                    "crop": row["class"].split("___")[0],
                    "source_image": row["source_image"],
                    "bbox": (
                        int(row["xmin"]),
                        int(row["ymin"]),
                        int(row["xmax"]),
                        int(row["ymax"]),
                    ),
                }
            )
    return rows


def _load_junk_test(csv_path: Path) -> list[dict[str, Any]]:
    _assert_allowed_split(csv_path)
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "rel_path": row["path"],
                    "path": config.PROJECT_ROOT / row["path"],
                    "junk_type": row["junk_type"],
                    "source": row["source"],
                }
            )
    return rows


def _compute_reliability_bins(
    probs: torch.Tensor,
    targets: torch.Tensor,
    n_bins: int = DEFAULT_ECE_BINS,
) -> list[dict[str, Any]]:
    """Compute per-bin mean confidence, accuracy, and count for plotting."""
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(targets).float()
    edges = torch.linspace(0.0, 1.0, n_bins + 1, dtype=probs.dtype)

    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        low = float(edges[i].item())
        high = float(edges[i + 1].item())
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum().item())
        if count > 0:
            mean_conf = float(confidences[mask].mean().item())
            acc = float(accuracies[mask].mean().item())
        else:
            mean_conf = None
            acc = None
        bins.append(
            {
                "bin_idx": i,
                "low": low,
                "high": high,
                "center": 0.5 * (low + high),
                "count": count,
                "mean_conf": mean_conf,
                "accuracy": acc,
            }
        )
    return bins


def _plot_reliability_diagram(
    raw_bins: list[dict[str, Any]],
    cal_bins: list[dict[str, Any]],
    pre_ece: float,
    post_ece: float,
    temperature: float,
    n_samples: int,
    out_path: Path,
) -> None:
    """Save 2-panel reliability diagram (raw T=1.0 vs calibrated T*) with bin counts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.6, 7.2),
        gridspec_kw={"height_ratios": [2.4, 1.1]},
        sharex=True,
    )

    # Top panel: reliability curves
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, label="Perfect calibration")

    raw_x = [b["mean_conf"] for b in raw_bins if b["count"] > 0]
    raw_y = [b["accuracy"] for b in raw_bins if b["count"] > 0]
    cal_x = [b["mean_conf"] for b in cal_bins if b["count"] > 0]
    cal_y = [b["accuracy"] for b in cal_bins if b["count"] > 0]

    ax1.plot(
        raw_x,
        raw_y,
        marker="o",
        linewidth=2.0,
        markersize=6,
        color="#d95f02",
        label=f"Raw (T = 1.00, ECE = {pre_ece:.4f})",
    )
    ax1.plot(
        cal_x,
        cal_y,
        marker="s",
        linewidth=2.0,
        markersize=6,
        color="#1b9e77",
        label=f"Calibrated (T* = {temperature:.2f}, ECE = {post_ece:.4f})",
    )
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylabel("Empirical Top-1 Accuracy")
    ax1.set_title(
        f"LeafSure AI — Out-of-Sample Reliability Diagram (fp_test, n = {n_samples})",
        fontsize=11,
        pad=10,
    )
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    # Bottom panel: bin sample counts
    centers = np.array([b["center"] for b in raw_bins])
    raw_counts = np.array([b["count"] for b in raw_bins])
    cal_counts = np.array([b["count"] for b in cal_bins])
    bar_w = 0.036

    b1 = ax2.bar(
        centers - bar_w / 2,
        raw_counts,
        width=bar_w,
        color="#d95f02",
        alpha=0.85,
        label="Raw (T = 1.00)",
    )
    b2 = ax2.bar(
        centers + bar_w / 2,
        cal_counts,
        width=bar_w,
        color="#1b9e77",
        alpha=0.85,
        label=f"Calibrated (T* = {temperature:.2f})",
    )
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        if h > 0:
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                h + max(raw_counts.max(), cal_counts.max()) * 0.02,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    max_cnt = int(max(raw_counts.max(), cal_counts.max()))
    ax2.set_ylim(0, max_cnt * 1.24 if max_cnt > 0 else 10)
    ax2.set_xlabel("Top-1 Confidence Bin (10 equal-width bins)")
    ax2.set_ylabel("Sample Count")
    ax2.set_xticks(np.linspace(0.0, 1.0, 11))
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_classification_metrics(
    targets: list[int],
    preds: list[int],
    classes: list[str],
) -> tuple[float, list[dict[str, Any]]]:
    """Compute macro-F1 and per-class P/R/F1 without extra dependencies."""
    per_class: list[dict[str, Any]] = []
    f1s: list[float] = []
    for idx, cls_name in enumerate(classes):
        tp = sum(1 for t, p in zip(targets, preds) if t == idx and p == idx)
        fp = sum(1 for t, p in zip(targets, preds) if t != idx and p == idx)
        fn = sum(1 for t, p in zip(targets, preds) if t == idx and p != idx)
        support = sum(1 for t in targets if t == idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append(
            {
                "class": cls_name,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return macro_f1, per_class


def _summarize_conformal(
    rows: list[dict[str, Any]],
    prob_dicts: list[dict[str, float]],
    classes: list[str],
    q_hat: float,
) -> dict[str, Any]:
    size_counts: Counter[int] = Counter()
    covered_total = 0
    cls_total: Counter[str] = Counter()
    cls_cov: Counter[str] = Counter()
    total_size = 0
    psets: list[list[str]] = []

    for r, pdict in zip(rows, prob_dicts):
        pset = prediction_set(pdict, q_hat)
        psets.append(pset)
        sz = len(pset)
        size_counts[sz] += 1
        total_size += sz
        cls_total[r["class"]] += 1
        if r["class"] in pset:
            covered_total += 1
            cls_cov[r["class"]] += 1

    n = len(rows)
    set_size_dist = {f"size_{s}": int(size_counts.get(s, 0)) for s in range(len(classes) + 1)}
    set_size_dist["size_4_plus"] = int(sum(v for k, v in size_counts.items() if k >= 4))

    per_class: list[dict[str, Any]] = []
    for c in classes:
        denom = cls_total.get(c, 0)
        num = cls_cov.get(c, 0)
        per_class.append(
            {
                "class": c,
                "covered": num,
                "total": denom,
                "coverage": (num / denom) if denom > 0 else 0.0,
            }
        )

    return {
        "n": n,
        "covered": covered_total,
        "coverage": (covered_total / n) if n > 0 else 0.0,
        "avg_set_size": (total_size / n) if n > 0 else 0.0,
        "set_size_dist": set_size_dist,
        "per_class": per_class,
        "psets": psets,
    }


def _summarize_decisions(
    rows: list[dict[str, Any]],
    q_results: list[dict[str, Any]],
    prob_dicts: list[dict[str, float]],
    q_hat: float,
    subset_indices: list[int] | None = None,
) -> dict[str, Any]:
    idxs = list(range(len(rows))) if subset_indices is None else subset_indices
    n = len(idxs)
    q_pass = 0
    q_fail = 0
    q_fail_reasons: Counter[str] = Counter()

    # End-to-end outcome counts (quality gate first)
    e2e_outcomes: Counter[str] = Counter()
    e2e_reasons: Counter[str] = Counter()
    e2e_sure_correct = 0
    e2e_sure_wrong = 0
    e2e_possible_covered = 0
    e2e_possible_total = 0

    for i in idxs:
        r = rows[i]
        qr = q_results[i]
        pdict = prob_dicts[i]

        if not qr["ok"]:
            q_fail += 1
            for rr in qr["reasons"]:
                q_fail_reasons[rr] += 1
            e2e_outcomes["RETAKE_QUALITY"] += 1
            continue

        q_pass += 1
        mismatch = check_crop_mismatch(pdict, r["crop"])
        dec = decide(pdict, crop_mismatch=mismatch, q_hat=q_hat)
        code = dec["code"]
        e2e_outcomes[code] += 1
        e2e_reasons[dec["reason"]] += 1

        if code == "SURE":
            if dec["top_class"] == r["class"]:
                e2e_sure_correct += 1
            else:
                e2e_sure_wrong += 1
        elif code == "POSSIBLE":
            e2e_possible_total += 1
            if r["class"] in dec["prediction_set"]:
                e2e_possible_covered += 1

    sure_total = e2e_outcomes["SURE"]
    return {
        "n": n,
        "q_pass": q_pass,
        "q_fail": q_fail,
        "q_fail_reasons": dict(sorted(q_fail_reasons.items())),
        "outcomes": dict(e2e_outcomes),
        "reasons": dict(sorted(e2e_reasons.items())),
        "sure_total": sure_total,
        "sure_correct": e2e_sure_correct,
        "sure_wrong": e2e_sure_wrong,
        "sure_accuracy": (e2e_sure_correct / sure_total) if sure_total > 0 else None,
        "false_confident_rate": (e2e_sure_wrong / n) if n > 0 else 0.0,
        "possible_total": e2e_possible_total,
        "possible_covered": e2e_possible_covered,
        "possible_containment": (
            (e2e_possible_covered / e2e_possible_total) if e2e_possible_total > 0 else None
        ),
    }


def _pct(num: int, denom: int) -> str:
    return f"{(100.0 * num / denom):.2f}%" if denom > 0 else "N/A"


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "N/A"


def main() -> None:
    t_start = time.perf_counter()
    fp_csv = config.SPLITS_DIR / "fp_test.csv"
    junk_csv = config.SPLITS_DIR / "junk_test.csv"
    model_path = config.MODELS_DIR / "classifier_lab.pt"
    temp_json_path = config.MODELS_DIR / "temperature.json"
    conf_json_path = config.MODELS_DIR / "conformal.json"

    temp_meta = json.loads(temp_json_path.read_text(encoding="utf-8"))
    conf_meta = json.loads(conf_json_path.read_text(encoding="utf-8"))
    temperature = load_temperature(temp_json_path)
    conf_data = load_conformal(conf_json_path)
    q_hat = float(conf_data["q_hat"])
    alpha = float(conf_data["alpha"])
    target_cov = 1.0 - alpha

    classes = list(config.CLASSES)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    print("=== Stage 7.4: Reporting-Only Trust & Uncertainty Evaluation ===")
    print(f"Splits: {fp_csv.name}, {junk_csv.name} (lab_test NOT accessed)")
    print(
        f"Locked artifacts: T*={temperature:.6f}, q_hat={q_hat:.6f}, alpha={alpha}, "
        f"SURE_PROB={config.SURE_PROB_THRESHOLD}, POSSIBLE_MAX={config.POSSIBLE_MAX_SET_SIZE}, "
        f"MISMATCH_CONF={config.MISMATCH_CONF_THRESHOLD}"
    )

    fp_rows = _load_fp_test(fp_csv)
    junk_rows = _load_junk_test(junk_csv)
    fp_unique_sources = len({r["source_image"] for r in fp_rows})
    print(f"Loaded fp_test: {len(fp_rows)} boxes ({fp_unique_sources} unique source_images)")
    print(f"Loaded junk_test: {len(junk_rows)} images")

    # 1. Quality checks (locked Stage 6 thresholds)
    print("\nRunning check_quality() on fp_test and junk_test...")
    fp_q_results = [check_quality(r["path"], bbox=r["bbox"]) for r in fp_rows]
    junk_q_results = [check_quality(r["path"]) for r in junk_rows]
    fp_q_pass_idxs = [i for i, qr in enumerate(fp_q_results) if qr["ok"]]

    # 2. Inference with locked EfficientNet-B0 (extract raw logits once)
    model, ckpt = load_classifier(model_path, device="cpu")
    print(f"Running predict_batch() on {len(fp_rows)} fp_test boxes (device=cpu)...")
    fp_items = [(r["path"], r["bbox"]) for r in fp_rows]
    fp_preds_raw = predict_batch(model, ckpt, fp_items, batch_size=32, temperature=1.0, device="cpu")

    print(f"Running predict_batch() on {len(junk_rows)} junk_test images (device=cpu)...")
    junk_items = [(r["path"], None) for r in junk_rows]
    junk_preds_raw = predict_batch(model, ckpt, junk_items, batch_size=32, temperature=1.0, device="cpu")

    # 3. Calibration metrics on fp_test (all 1,342 + quality-passing subset)
    fp_logits = torch.tensor([p["logits"] for p in fp_preds_raw], dtype=torch.float64)
    fp_targets = torch.tensor([class_to_idx[r["class"]] for r in fp_rows], dtype=torch.long)

    raw_probs_t = apply_temperature(fp_logits, 1.0)
    cal_probs_t = apply_temperature(fp_logits, temperature)

    pre_nll = compute_nll(fp_logits, fp_targets, 1.0)
    post_nll = compute_nll(fp_logits, fp_targets, temperature)
    pre_ece = compute_ece(raw_probs_t, fp_targets, n_bins=DEFAULT_ECE_BINS)
    post_ece = compute_ece(cal_probs_t, fp_targets, n_bins=DEFAULT_ECE_BINS)
    pre_acc = compute_accuracy(raw_probs_t, fp_targets)
    post_acc = compute_accuracy(cal_probs_t, fp_targets)
    pre_mean_conf = float(raw_probs_t.max(dim=1).values.mean().item())
    post_mean_conf = float(cal_probs_t.max(dim=1).values.mean().item())
    assert abs(post_acc - pre_acc) < 1e-12, "Accuracy changed after temperature scaling."

    fp_pred_idxs = torch.argmax(cal_probs_t, dim=1).tolist()
    fp_target_idxs = fp_targets.tolist()
    macro_f1, per_class_clf = _compute_classification_metrics(fp_target_idxs, fp_pred_idxs, classes)

    # Secondary quality-passing calibration subset
    qp_t = torch.tensor(fp_q_pass_idxs, dtype=torch.long)
    qp_logits = fp_logits[qp_t]
    qp_targets = fp_targets[qp_t]
    qp_raw_probs = apply_temperature(qp_logits, 1.0)
    qp_cal_probs = apply_temperature(qp_logits, temperature)
    qp_pre_nll = compute_nll(qp_logits, qp_targets, 1.0)
    qp_post_nll = compute_nll(qp_logits, qp_targets, temperature)
    qp_pre_ece = compute_ece(qp_raw_probs, qp_targets, n_bins=DEFAULT_ECE_BINS)
    qp_post_ece = compute_ece(qp_cal_probs, qp_targets, n_bins=DEFAULT_ECE_BINS)
    qp_acc = compute_accuracy(qp_cal_probs, qp_targets)
    qp_pre_conf = float(qp_raw_probs.max(dim=1).values.mean().item())
    qp_post_conf = float(qp_cal_probs.max(dim=1).values.mean().item())

    # Reliability diagram
    raw_bins = _compute_reliability_bins(raw_probs_t, fp_targets, n_bins=DEFAULT_ECE_BINS)
    cal_bins = _compute_reliability_bins(cal_probs_t, fp_targets, n_bins=DEFAULT_ECE_BINS)
    _plot_reliability_diagram(
        raw_bins=raw_bins,
        cal_bins=cal_bins,
        pre_ece=pre_ece,
        post_ece=post_ece,
        temperature=temperature,
        n_samples=len(fp_rows),
        out_path=PLOT_PATH,
    )

    # Unique source_image counts per class in fp_test
    cls_sources: dict[str, set[str]] = defaultdict(set)
    for r in fp_rows:
        cls_sources[r["class"]].add(r["source_image"])

    # 4. Conformal coverage on fp_test (all 1,342 + quality-passing subset)
    fp_cal_prob_dicts = [
        {classes[j]: float(cal_probs_t[i, j].item()) for j in range(len(classes))}
        for i in range(len(fp_rows))
    ]
    conf_all = _summarize_conformal(fp_rows, fp_cal_prob_dicts, classes, q_hat)
    conf_qp = _summarize_conformal(
        [fp_rows[i] for i in fp_q_pass_idxs],
        [fp_cal_prob_dicts[i] for i in fp_q_pass_idxs],
        classes,
        q_hat,
    )

    # 5. End-to-end decision breakdown on fp_test (all 1,342 + quality-passing subset)
    dec_all = _summarize_decisions(fp_rows, fp_q_results, fp_cal_prob_dicts, q_hat)
    dec_qp = _summarize_decisions(
        fp_rows, fp_q_results, fp_cal_prob_dicts, q_hat, subset_indices=fp_q_pass_idxs
    )

    # 6. Physical junk_test evaluation (crop_mismatch=False)
    junk_logits = torch.tensor([p["logits"] for p in junk_preds_raw], dtype=torch.float64)
    junk_cal_probs_t = apply_temperature(junk_logits, temperature)
    junk_types_order = ["blur", "dark", "nonleaf", "unsupported_crop"]
    junk_stats: dict[str, dict[str, Any]] = {}
    for jt in junk_types_order:
        junk_stats[jt] = {
            "total": 0,
            "retake": 0,
            "fail_reasons": Counter(),
            "passed_cannot_tell": 0,
            "passed_possible": 0,
            "passed_sure": 0,
            "passed_reasons": Counter(),
        }

    for i, jr in enumerate(junk_rows):
        jt = jr["junk_type"]
        st = junk_stats[jt]
        st["total"] += 1
        qr = junk_q_results[i]
        if not qr["ok"]:
            st["retake"] += 1
            for rr in qr["reasons"]:
                st["fail_reasons"][rr] += 1
            continue
        pdict = {classes[j]: float(junk_cal_probs_t[i, j].item()) for j in range(len(classes))}
        dec = decide(pdict, crop_mismatch=False, q_hat=q_hat)
        st["passed_reasons"][dec["reason"]] += 1
        if dec["code"] == "CANNOT_TELL":
            st["passed_cannot_tell"] += 1
        elif dec["code"] == "POSSIBLE":
            st["passed_possible"] += 1
        elif dec["code"] == "SURE":
            st["passed_sure"] += 1

    # 7. Controlled in-memory crop-mismatch challenge (flipped selected_crop on ALL 1,342 fp_test)
    mm_total = len(fp_rows)
    mm_flag_true = 0
    mm_flag_false_low_prob = 0
    mm_flag_false_cross_crop_err = 0
    mm_flag_true_outcomes: Counter[str] = Counter()
    mm_flag_false_outcomes: Counter[str] = Counter()
    mm_reasons: Counter[str] = Counter()

    mm_qp_total = len(fp_q_pass_idxs)
    mm_qp_flag_true = 0
    mm_qp_flag_false_low_prob = 0
    mm_qp_flag_false_cross_crop_err = 0

    qp_idx_set = set(fp_q_pass_idxs)
    for i, r in enumerate(fp_rows):
        flipped_crop = "tomato" if r["crop"] == "corn" else "corn"
        pdict = fp_cal_prob_dicts[i]
        mismatch = check_crop_mismatch(pdict, flipped_crop)
        dec = decide(pdict, crop_mismatch=mismatch, q_hat=q_hat)
        mm_reasons[dec["reason"]] += 1

        top_crop = dec["top_class"].split("___")[0]
        if mismatch:
            mm_flag_true += 1
            mm_flag_true_outcomes[dec["code"]] += 1
            if i in qp_idx_set:
                mm_qp_flag_true += 1
            assert dec["code"] == "CANNOT_TELL", (
                f"Crop mismatch precedence violated on row {i}: got {dec}"
            )
        else:
            mm_flag_false_outcomes[dec["code"]] += 1
            if top_crop == flipped_crop:
                mm_flag_false_cross_crop_err += 1
                if i in qp_idx_set:
                    mm_qp_flag_false_cross_crop_err += 1
            else:
                assert dec["top_prob"] < float(config.MISMATCH_CONF_THRESHOLD), (
                    f"Unexpected non-mismatch row {i}: top_crop={top_crop}, top_prob={dec['top_prob']}"
                )
                mm_flag_false_low_prob += 1
                if i in qp_idx_set:
                    mm_qp_flag_false_low_prob += 1

    assert mm_flag_true + mm_flag_false_low_prob + mm_flag_false_cross_crop_err == mm_total
    assert mm_flag_true_outcomes.get("SURE", 0) == 0
    assert mm_flag_true_outcomes.get("POSSIBLE", 0) == 0

    # Build Markdown report
    lines: list[str] = []
    lines.append("# Stage 7.4 — Trust & Uncertainty Evaluation Report (`eval/reports/trust.md`)")
    lines.append("")
    lines.append("> **Reporting-only evaluation.** All thresholds, temperature `T*`, conformal quantile `q_hat`, and model weights were locked prior to running this script and were NOT adjusted based on these results. `data/splits/lab_test.csv` remains completely locked until Stage 13.1.")
    lines.append("")
    lines.append("## 1. Locked Configuration & Calibration Provenance")
    lines.append("")
    lines.append("| Parameter | Value | Source |")
    lines.append("|---|---|---|")
    lines.append(f"| Classifier | `models/classifier_lab.pt` (EfficientNet-B0, 7 classes) | Stage 4.2 |")
    lines.append(f"| Temperature `T*` | `{temperature:.6f}` (global 7-class logits) | `models/temperature.json` (`fp_calib_temp.csv`: {temp_meta['n_samples']} boxes, {temp_meta['n_source_images']} unique `source_image`s) |")
    lines.append(f"| Conformal method | `LAC` (`1 - p_cal(y\\|x)`), `alpha = {alpha}` (target `{target_cov:.2f}`) | `models/conformal.json` (`fp_calib_conf.csv`: {conf_meta['n_samples']} boxes, {conf_meta['n_source_images']} unique `source_image`s) |")
    lines.append(f"| Conformal `q_hat` | `{q_hat:.6f}` (`prob_threshold = {1.0 - q_hat:.6f}`) | `models/conformal.json` |")
    lines.append(f"| Quality gate | `blur_min={config.QUALITY_BLUR_MIN}`, `bright=[{config.QUALITY_BRIGHTNESS_MIN}, {config.QUALITY_BRIGHTNESS_MAX}]`, `min_res={config.QUALITY_MIN_RESOLUTION}` | `config.py` (Stage 6.3) |")
    lines.append(f"| Decision thresholds | `SURE_PROB={config.SURE_PROB_THRESHOLD}`, `POSSIBLE_MAX={config.POSSIBLE_MAX_SET_SIZE}`, `MISMATCH_CONF={config.MISMATCH_CONF_THRESHOLD}` | `config.py` (Stage 7.3) |")
    lines.append(f"| Evaluation splits | `fp_test.csv` ({len(fp_rows)} boxes, {fp_unique_sources} unique `source_image`s), `junk_test.csv` ({len(junk_rows)} images) | Locked test splits |")
    lines.append("")
    lines.append(f"- **Small-support classes in `fp_calib_temp`:** `{', '.join(temp_meta.get('small_support_classes', []))}`")
    lines.append(f"- **Small-support classes in `fp_calib_conf`:** `{', '.join(conf_meta.get('small_support_classes', []))}`")
    lines.append("- **Exploratory caveat (AGENTS.md Gates C & G):** FieldPlant is a research dataset with leaf annotations, not proof of performance on local farmer photographs. Small per-class calibration support and multiple bounding-box leaf crops per `source_image` mean exchangeability is approximate; empirical conformal coverage estimates are exploratory only with **no formal guarantee**.")
    lines.append("")

    # Section 2
    lines.append("## 2. Out-of-Sample Calibration & Classification on `fp_test`")
    lines.append("")
    lines.append("### 2.1 Overall Calibration Summary (Raw `T = 1.0` vs. Calibrated `T*`)")
    lines.append("")
    lines.append("| Subset | n | NLL (`T=1.0` → `T*`) | ECE 10-bin (`T=1.0` → `T*`) | Mean Top-1 Conf (`T=1.0` → `T*`) | Top-1 Accuracy | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **All `fp_test` boxes** | {len(fp_rows)} | `{pre_nll:.4f}` → `{post_nll:.4f}` | `{pre_ece:.4f}` → `{post_ece:.4f}` | `{pre_mean_conf:.4f}` → `{post_mean_conf:.4f}` | `{post_acc:.4f}` ({_pct(int(round(post_acc * len(fp_rows))), len(fp_rows))}) | `{macro_f1:.4f}` |"
    )
    qp_pred_idxs = torch.argmax(qp_cal_probs, dim=1).tolist()
    qp_target_idxs = qp_targets.tolist()
    qp_macro_f1, _ = _compute_classification_metrics(qp_target_idxs, qp_pred_idxs, classes)
    lines.append(
        f"| Quality-passing subset | {len(fp_q_pass_idxs)} | `{qp_pre_nll:.4f}` → `{qp_post_nll:.4f}` | `{qp_pre_ece:.4f}` → `{qp_post_ece:.4f}` | `{qp_pre_conf:.4f}` → `{qp_post_conf:.4f}` | `{qp_acc:.4f}` ({_pct(int(round(qp_acc * len(fp_q_pass_idxs))), len(fp_q_pass_idxs))}) | `{qp_macro_f1:.4f}` |"
    )
    lines.append("")
    lines.append("Reliability diagram saved to: `eval/reports/reliability_diagram_fp_test.png`")
    lines.append("")
    lines.append("### 2.2 Per-Class Classification Metrics (`fp_test`, all 1,342 boxes)")
    lines.append("")
    lines.append("| Class | Support (boxes) | Unique `source_image`s | Precision | Recall | F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in per_class_clf:
        c = row["class"]
        lines.append(
            f"| `{c}` | {row['support']} | {len(cls_sources[c])} | `{row['precision']:.4f}` | `{row['recall']:.4f}` | `{row['f1']:.4f}` |"
        )
    lines.append("")

    # Section 3
    lines.append("## 3. Out-of-Sample Conformal Coverage on `fp_test` (`LAC`, target `0.90`)")
    lines.append("")
    lines.append("| Subset | n | Covered | Empirical Coverage | Target | Avg Set Size |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **All `fp_test` boxes** | {conf_all['n']} | {conf_all['covered']} | `{conf_all['coverage']:.4f}` ({_pct(conf_all['covered'], conf_all['n'])}) | `{target_cov:.2f}` | `{conf_all['avg_set_size']:.4f}` |"
    )
    lines.append(
        f"| Quality-passing subset | {conf_qp['n']} | {conf_qp['covered']} | `{conf_qp['coverage']:.4f}` ({_pct(conf_qp['covered'], conf_qp['n'])}) | `{target_cov:.2f}` | `{conf_qp['avg_set_size']:.4f}` |"
    )
    lines.append("")
    lines.append("### 3.1 Exact Prediction Set-Size Distribution (`fp_test`, all 1,342 boxes)")
    lines.append("")
    lines.append("| Set Size | Count | Share |")
    lines.append("|---|---:|---:|")
    for s in range(len(classes) + 1):
        key = f"size_{s}"
        cnt = conf_all["set_size_dist"][key]
        lines.append(f"| `{key}` | {cnt} | {_pct(cnt, conf_all['n'])} |")
    c4p = conf_all["set_size_dist"]["size_4_plus"]
    lines.append(f"| **`size_4_plus`** | **{c4p}** | **{_pct(c4p, conf_all['n'])}** |")
    lines.append("")
    lines.append("### 3.2 Per-Class Out-of-Sample Coverage (`fp_test`, all 1,342 boxes)")
    lines.append("")
    lines.append("| Class | Covered / Total | Coverage |")
    lines.append("|---|---:|---:|")
    for row in conf_all["per_class"]:
        lines.append(
            f"| `{row['class']}` | {row['covered']} / {row['total']} | `{row['coverage']:.4f}` ({_pct(row['covered'], row['total'])}) |"
        )
    lines.append("")

    # Section 4
    lines.append("## 4. End-to-End Trust Decision Breakdown on `fp_test` (`selected_crop = true_crop`)")
    lines.append("")
    lines.append("Quality gate runs first; quality-passing crops proceed to `check_crop_mismatch(probs, true_crop)` and `decide()`.")
    lines.append("")
    lines.append("### 4.1 Headline Outcomes (All 1,342 `fp_test` Boxes)")
    lines.append("")
    lines.append("| Outcome | Count | Share of 1,342 | Notes |")
    lines.append("|---|---:|---:|---|")
    n_all = dec_all["n"]
    rq = dec_all["outcomes"].get("RETAKE_QUALITY", 0)
    su = dec_all["outcomes"].get("SURE", 0)
    po = dec_all["outcomes"].get("POSSIBLE", 0)
    ct = dec_all["outcomes"].get("CANNOT_TELL", 0)
    lines.append(f"| `RETAKE_QUALITY` (quality gate fail) | {rq} | {_pct(rq, n_all)} | Reasons: `{dec_all['q_fail_reasons']}` |")
    lines.append(f"| `SURE` (`{LABEL_MAP['SURE']}`) | {su} | {_pct(su, n_all)} | Correct: {dec_all['sure_correct']}, Wrong: {dec_all['sure_wrong']} |")
    lines.append(f"| `POSSIBLE` (`{LABEL_MAP['POSSIBLE']}`) | {po} | {_pct(po, n_all)} | True class in set: {dec_all['possible_covered']} / {dec_all['possible_total']} |")
    lines.append(f"| `CANNOT_TELL` (`{LABEL_MAP['CANNOT_TELL']}`) | {ct} | {_pct(ct, n_all)} | Abstention |")
    lines.append("")
    lines.append("**Key Trust Metrics (`PROJECT.md` §12):**")
    lines.append(
        f"- **Headline False Confident Rate (`wrong_SURE / 1,342`):** `{dec_all['sure_wrong']} / {n_all}` = **`{dec_all['false_confident_rate'] * 100.0:.2f}%`**"
    )
    lines.append(
        f"- **Accuracy among `SURE` predictions:** `{dec_all['sure_correct']} / {dec_all['sure_total']}` = **`{_fmt_opt_pct(dec_all['sure_accuracy'])}`**"
    )
    lines.append(
        f"- **True-class containment among `POSSIBLE` predictions:** `{dec_all['possible_covered']} / {dec_all['possible_total']}` = **`{_fmt_opt_pct(dec_all['possible_containment'])}`**"
    )
    lines.append(f"- **Decision reasons (quality-passing items):** `{dec_all['reasons']}`")
    lines.append("")
    lines.append("### 4.2 Secondary Breakdown (Quality-Passing Subset Only, `n = {}`)".format(dec_qp["n"]))
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| `SURE` (`{LABEL_MAP['SURE']}`) | {dec_qp['sure_total']} ({_pct(dec_qp['sure_total'], dec_qp['n'])}) |")
    lines.append(f"| `POSSIBLE` (`{LABEL_MAP['POSSIBLE']}`) | {dec_qp['possible_total']} ({_pct(dec_qp['possible_total'], dec_qp['n'])}) |")
    lines.append(f"| `CANNOT_TELL` (`{LABEL_MAP['CANNOT_TELL']}`) | {dec_qp['outcomes'].get('CANNOT_TELL', 0)} ({_pct(dec_qp['outcomes'].get('CANNOT_TELL', 0), dec_qp['n'])}) |")
    lines.append(f"| Wrong `SURE` / Quality-passing | {dec_qp['sure_wrong']} / {dec_qp['n']} ({dec_qp['false_confident_rate'] * 100.0:.2f}%) |")
    lines.append(f"| Accuracy among `SURE` | {_fmt_opt_pct(dec_qp['sure_accuracy'])} |")
    lines.append(f"| Containment among `POSSIBLE` | {_fmt_opt_pct(dec_qp['possible_containment'])} |")
    lines.append("")

    # Section 5
    lines.append("## 5. Physical `junk_test` Evaluation (`crop_mismatch=False`)")
    lines.append("")
    lines.append("> **Gate E limitation note:** Blur, brightness, and minimum-resolution checks are image-quality checks ONLY — they do NOT prove an image contains a leaf or belongs to a supported crop. Unsupported-crop and non-leaf rejection results below reflect the combined effect of those quality heuristics plus conformal abstention, NOT a dedicated leaf/OOD detector.")
    lines.append("")
    lines.append("| Junk Type | Total | Retake (Quality Fail) | Passed → `CANNOT_TELL` | Passed → `POSSIBLE` | Passed → `SURE` | Safe Abstention (`Retake + CANNOT_TELL`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for jt in junk_types_order:
        st = junk_stats[jt]
        safe = st["retake"] + st["passed_cannot_tell"]
        lines.append(
            f"| `{jt}` | {st['total']} | {st['retake']} ({_pct(st['retake'], st['total'])}) | "
            f"{st['passed_cannot_tell']} ({_pct(st['passed_cannot_tell'], st['total'])}) | "
            f"{st['passed_possible']} ({_pct(st['passed_possible'], st['total'])}) | "
            f"{st['passed_sure']} ({_pct(st['passed_sure'], st['total'])}) | "
            f"{safe} / {st['total']} (**{_pct(safe, st['total'])}**) |"
        )
    lines.append("")
    lines.append("Per-type detail:")
    for jt in junk_types_order:
        st = junk_stats[jt]
        lines.append(
            f"- `{jt}`: quality_fail_reasons=`{dict(sorted(st['fail_reasons'].items()))}`, "
            f"passed_decision_reasons=`{dict(sorted(st['passed_reasons'].items()))}`"
        )
    lines.append("")

    # Section 6
    lines.append("## 6. Controlled In-Memory Crop-Mismatch Challenge (Flipped `corn` ↔ `tomato`)")
    lines.append("")
    lines.append("Pure decision-layer check across all 1,342 `fp_test` items by flipping `selected_crop` (`corn` → `tomato`, `tomato` → `corn`).")
    lines.append("")
    lines.append("| Category | All `fp_test` (`n = 1,342`) | Share | Quality-Passing Subset (`n = {}`) |".format(mm_qp_total))
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| `crop_mismatch=True` → `CANNOT_TELL` | {mm_flag_true} | {_pct(mm_flag_true, mm_total)} | {mm_qp_flag_true} ({_pct(mm_qp_flag_true, mm_qp_total)}) |")
    lines.append(f"| `crop_mismatch=False` (`top_prob < {config.MISMATCH_CONF_THRESHOLD}`) | {mm_flag_false_low_prob} | {_pct(mm_flag_false_low_prob, mm_total)} | {mm_qp_flag_false_low_prob} ({_pct(mm_qp_flag_false_low_prob, mm_qp_total)}) |")
    lines.append(f"| `crop_mismatch=False` (classifier cross-crop error: `top_crop == flipped_crop`) | {mm_flag_false_cross_crop_err} | {_pct(mm_flag_false_cross_crop_err, mm_total)} | {mm_qp_flag_false_cross_crop_err} ({_pct(mm_qp_flag_false_cross_crop_err, mm_qp_total)}) |")
    lines.append(f"| **Total reconciled** | **{mm_total}** | **100.00%** | **{mm_qp_total} (100.00%)** |")
    lines.append("")
    lines.append(f"- **Precedence assertion:** `SURE` or `POSSIBLE` returned when `crop_mismatch=True` = **`0`** (PASSED).")
    lines.append(f"- **`crop_mismatch=True` outcomes:** `{dict(sorted(mm_flag_true_outcomes.items()))}`")
    lines.append(f"- **`crop_mismatch=False` outcomes:** `{dict(sorted(mm_flag_false_outcomes.items()))}`")
    lines.append(f"- **All decision reasons (flipped crop):** `{dict(sorted(mm_reasons.items()))}`")
    lines.append("")
    lines.append(f"Elapsed runtime: `{time.perf_counter() - t_start:.1f} s` (CPU).")
    lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\n=== Step 7.4 Headline Summary ===")
    print(f"fp_test NLL (T=1.0 -> T*):   {pre_nll:.4f} -> {post_nll:.4f}")
    print(f"fp_test ECE (10 bins):       {pre_ece:.4f} -> {post_ece:.4f}")
    print(f"fp_test Top-1 acc / MacroF1: {post_acc:.4f} / {macro_f1:.4f}")
    print(
        f"fp_test Coverage (target {target_cov:.2f}): "
        f"{conf_all['covered']}/{conf_all['n']} ({conf_all['coverage']:.4f}), avg set size={conf_all['avg_set_size']:.4f}"
    )
    print(
        f"Headline False Confident Rate (wrong_SURE / {n_all}): "
        f"{dec_all['sure_wrong']}/{n_all} ({dec_all['false_confident_rate'] * 100.0:.2f}%)"
    )
    print(f"Saved report: {REPORT_PATH}")
    print(f"Saved plot:   {PLOT_PATH}")
    print(f"Done in {time.perf_counter() - t_start:.1f} s.")


if __name__ == "__main__":
    main()
