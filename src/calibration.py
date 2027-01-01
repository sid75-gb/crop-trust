"""Stage 7.1-7.2: Temperature scaling (fp_calib_temp) and LAC conformal calibration (fp_calib_conf)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402
from src.predict import load_classifier, predict_batch  # noqa: E402
from src.quality import check_quality  # noqa: E402

ALLOWED_TEMP_SPLIT = "fp_calib_temp.csv"
FORBIDDEN_TEMP_TOKENS = (
    "lab_test",
    "lab_val",
    "fp_calib_quality",
    "fp_calib_conf",
    "fp_test",
    "junk_calib",
    "junk_test",
)
ALLOWED_CONF_SPLIT = "fp_calib_conf.csv"
FORBIDDEN_CONF_TOKENS = (
    "lab_test",
    "lab_val",
    "fp_calib_quality",
    "fp_calib_temp",
    "fp_test",
    "junk_calib",
    "junk_test",
)
DEFAULT_ECE_BINS = 10
MIN_LOG_T = math.log(0.05)
MAX_LOG_T = math.log(20.0)
SMALL_CLASS_WARN = 10


def _load_fp_calib_temp(csv_path: Path) -> list[dict[str, Any]]:
    """Load leaf-crop rows strictly from data/splits/fp_calib_temp.csv."""
    if csv_path.name.lower() != ALLOWED_TEMP_SPLIT:
        raise ValueError(
            f"Stage 7.1 permits {ALLOWED_TEMP_SPLIT} ONLY; refused to open {csv_path}"
        )
    if any(tok in str(csv_path).lower() for tok in FORBIDDEN_TEMP_TOKENS):
        raise ValueError(f"Refusing to open forbidden split file: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Calibration split CSV not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "path": config.PROJECT_ROOT / row["path"],
                    "class": row["class"],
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


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return softmax probabilities after dividing logits by scalar temperature T > 0."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and > 0, got {temperature}")
    return F.softmax(logits / temperature, dim=-1)


def compute_nll(logits: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> float:
    """Compute mean negative log-likelihood (cross-entropy) at given temperature."""
    return float(F.cross_entropy(logits / temperature, targets).item())


def compute_ece(
    probs: torch.Tensor,
    targets: torch.Tensor,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) over top-1 confidence."""
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(targets).float()
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)

    ece = torch.tensor(0.0, device=probs.device)
    n = float(targets.numel())
    for i in range(n_bins):
        low = bin_boundaries[i]
        high = bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum().item())
        if count > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece += (count / n) * torch.abs(avg_acc - avg_conf)
    return float(ece.item())


def compute_accuracy(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute top-1 accuracy from probabilities."""
    preds = torch.argmax(probs, dim=1)
    return float(preds.eq(targets).float().mean().item())


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    max_iter: int = 100,
) -> float:
    """Fit global scalar temperature T > 0 minimizing NLL via LBFGS (strong_wolfe)."""
    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    logits_f64 = logits.detach().to(dtype=torch.float64)
    targets_long = targets.detach().to(dtype=torch.long)

    optimizer = torch.optim.LBFGS(
        [log_t],
        lr=0.5,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        clamped_log_t = torch.clamp(log_t, MIN_LOG_T, MAX_LOG_T)
        temp = torch.exp(clamped_log_t)
        loss = F.cross_entropy(logits_f64 / temp, targets_long)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted_t = float(torch.exp(torch.clamp(log_t.detach(), MIN_LOG_T, MAX_LOG_T)).item())
    if not math.isfinite(fitted_t) or fitted_t <= 0.0:
        raise RuntimeError(f"Invalid fitted temperature: {fitted_t}")
    return fitted_t


def save_temperature(out_path: Path, payload: dict[str, Any]) -> None:
    """Save temperature calibration artifact as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_temperature(path: Path | str | None = None) -> float:
    """Load fitted scalar temperature from models/temperature.json."""
    json_path = config.MODELS_DIR / "temperature.json" if path is None else Path(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Temperature JSON not found: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    temp = float(data["temperature"])
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Invalid temperature in {json_path}: {temp}")
    return temp


def run_fit_temperature(
    model_path: Path,
    temp_csv: Path,
    out_json: Path,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Fit temperature on all fp_calib_temp.csv boxes and save models/temperature.json."""
    rows = _load_fp_calib_temp(temp_csv)
    classes = list(config.CLASSES)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Per-class counts and descriptive quality-gate stats (do NOT filter out rows)
    cls_boxes: Counter[str] = Counter()
    cls_srcs: dict[str, set[str]] = defaultdict(set)
    q_pass = 0
    q_fail_reasons: Counter[str] = Counter()
    for r in rows:
        cls_boxes[r["class"]] += 1
        cls_srcs[r["class"]].add(r["source_image"])
        qres = check_quality(r["path"], bbox=r["bbox"])
        if qres["ok"]:
            q_pass += 1
        else:
            for reason in qres["reasons"]:
                q_fail_reasons[reason] += 1

    unique_sources = len({r["source_image"] for r in rows})
    print(f"Loaded fp_calib_temp: {len(rows)} boxes | {unique_sources} unique source_images")
    print(
        f"Descriptive check_quality() (NOT used to filter): "
        f"pass={q_pass}/{len(rows)} | fail={len(rows) - q_pass}/{len(rows)} | reasons={dict(sorted(q_fail_reasons.items()))}"
    )
    print("\nPer-class fp_calib_temp support:")
    small_classes: list[str] = []
    for c in classes:
        b = cls_boxes.get(c, 0)
        s = len(cls_srcs.get(c, set()))
        warn = ""
        if b < SMALL_CLASS_WARN or s < SMALL_CLASS_WARN:
            warn = f"  [WARNING: < {SMALL_CLASS_WARN}]"
            small_classes.append(c)
        print(f"  {c}: {b} boxes | {s} unique images{warn}")

    model, ckpt = load_classifier(model_path, device="cpu")
    items = [(r["path"], r["bbox"]) for r in rows]
    print(f"\nExtracting full 7-class global logits from {model_path.name} (device=cpu)...")
    preds = predict_batch(model, ckpt, items, batch_size=32, temperature=1.0, device="cpu")

    logits = torch.tensor([p["logits"] for p in preds], dtype=torch.float64)
    targets = torch.tensor([class_to_idx[r["class"]] for r in rows], dtype=torch.long)

    pre_probs = apply_temperature(logits, 1.0)
    pre_nll = compute_nll(logits, targets, 1.0)
    pre_ece = compute_ece(pre_probs, targets, n_bins=n_bins)
    pre_acc = compute_accuracy(pre_probs, targets)
    pre_mean_conf = float(pre_probs.max(dim=1).values.mean().item())

    fitted_t = fit_temperature(logits, targets)

    post_probs = apply_temperature(logits, fitted_t)
    post_nll = compute_nll(logits, targets, fitted_t)
    post_ece = compute_ece(post_probs, targets, n_bins=n_bins)
    post_acc = compute_accuracy(post_probs, targets)
    post_mean_conf = float(post_probs.max(dim=1).values.mean().item())

    assert math.isfinite(fitted_t) and fitted_t > 0.0, f"Invalid temperature: {fitted_t}"
    assert post_nll <= pre_nll + 1e-7, f"NLL did not improve: post={post_nll} > pre={pre_nll}"
    assert abs(post_acc - pre_acc) < 1e-12, f"Accuracy changed after scaling: {pre_acc} -> {post_acc}"

    payload: dict[str, Any] = {
        "temperature": fitted_t,
        "logit_space": "global_7_class",
        "split_used": "data/splits/fp_calib_temp.csv",
        "n_samples": len(rows),
        "n_source_images": unique_sources,
        "n_bins": n_bins,
        "metrics_scope": "in_sample_calibration_fit_on_fp_calib_temp",
        "in_sample_pre_nll": pre_nll,
        "in_sample_post_nll": post_nll,
        "in_sample_pre_ece": pre_ece,
        "in_sample_post_ece": post_ece,
        "in_sample_pre_mean_conf": pre_mean_conf,
        "in_sample_post_mean_conf": post_mean_conf,
        "in_sample_accuracy": post_acc,
        "descriptive_quality_pass": q_pass,
        "descriptive_quality_fail": len(rows) - q_pass,
        "descriptive_quality_fail_reasons": dict(sorted(q_fail_reasons.items())),
        "small_support_classes": small_classes,
        "model_path": model_path.relative_to(config.PROJECT_ROOT).as_posix(),
        "exploratory_note": (
            "In-sample calibration-fit metrics on fp_calib_temp only (out-of-sample evaluation "
            "occurs on fp_test in Step 7.4). Calibration support is small for some classes; "
            "treat results as exploratory with no formal guarantee."
        ),
    }
    save_temperature(out_json, payload)

    print("\n=== Temperature Scaling Result (in-sample fit on fp_calib_temp) ===")
    print(f"Fitted temperature T*: {fitted_t:.6f}")
    print(f"NLL (T=1.0 -> T*):     {pre_nll:.6f} -> {post_nll:.6f}")
    print(f"ECE ({n_bins} bins):        {pre_ece:.6f} -> {post_ece:.6f}")
    print(f"Mean top-1 confidence: {pre_mean_conf:.6f} -> {post_mean_conf:.6f}")
    print(f"Top-1 accuracy:        {pre_acc:.6f} -> {post_acc:.6f} (unchanged OK)")
    print(f"Saved: {out_json}")
    return payload


def _load_fp_calib_conf(csv_path: Path) -> list[dict[str, Any]]:
    """Load leaf-crop rows strictly from data/splits/fp_calib_conf.csv."""
    if csv_path.name.lower() != ALLOWED_CONF_SPLIT:
        raise ValueError(
            f"Stage 7.2 permits {ALLOWED_CONF_SPLIT} ONLY; refused to open {csv_path}"
        )
    if any(tok in str(csv_path).lower() for tok in FORBIDDEN_CONF_TOKENS):
        raise ValueError(f"Refusing to open forbidden split file: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Conformal calibration split CSV not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "path": config.PROJECT_ROOT / row["path"],
                    "class": row["class"],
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


def compute_lac_scores(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute LAC nonconformity scores s_i = 1.0 - p(y_i | x_i)."""
    idx = targets.to(dtype=torch.long).unsqueeze(1)
    true_probs = probs.gather(1, idx).squeeze(1)
    return 1.0 - true_probs


def fit_conformal_threshold(scores: torch.Tensor, alpha: float) -> tuple[float, int]:
    """Compute finite-sample conformal quantile q_hat and 1-indexed rank k."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = int(scores.numel())
    if n == 0:
        raise ValueError("Cannot fit conformal threshold on empty scores.")

    sorted_scores, _ = torch.sort(scores.detach().to(dtype=torch.float64))
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        print(f"  [WARNING] Finite-sample rank k={k} > n={n}; clamping k to n={n}.")
        k = n
    q_hat = float(sorted_scores[k - 1].item())
    return q_hat, k


def prediction_set(probs: dict[str, float], q_hat: float) -> list[str]:
    """Return classes satisfying LAC inclusion: 1.0 - probs[c] <= q_hat (sorted by prob desc)."""
    if not (0.0 <= q_hat <= 1.0):
        raise ValueError(f"q_hat must be in [0, 1], got {q_hat}")
    included = [cls_name for cls_name, p in probs.items() if (1.0 - float(p)) <= q_hat]
    included.sort(key=lambda c: (-float(probs[c]), c))
    return included


def save_conformal(out_path: Path, payload: dict[str, Any]) -> None:
    """Save conformal calibration artifact as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_conformal(path: Path | str | None = None) -> dict[str, Any]:
    """Load conformal calibration artifact from models/conformal.json."""
    json_path = config.MODELS_DIR / "conformal.json" if path is None else Path(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Conformal JSON not found: {json_path}")
    data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    q_hat = float(data["q_hat"])
    if not (0.0 <= q_hat <= 1.0):
        raise ValueError(f"Invalid q_hat in {json_path}: {q_hat}")
    return data


def run_fit_conformal(
    model_path: Path,
    conf_csv: Path,
    temp_json: Path,
    out_json: Path,
    alpha: float = config.ALPHA,
) -> dict[str, Any]:
    """Fit LAC conformal threshold on all fp_calib_conf.csv boxes and save models/conformal.json."""
    rows = _load_fp_calib_conf(conf_csv)
    classes = list(config.CLASSES)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    temperature = load_temperature(temp_json)

    # Per-class counts and descriptive quality-gate stats (do NOT filter out rows)
    cls_boxes: Counter[str] = Counter()
    cls_srcs: dict[str, set[str]] = defaultdict(set)
    q_pass = 0
    q_fail_reasons: Counter[str] = Counter()
    for r in rows:
        cls_boxes[r["class"]] += 1
        cls_srcs[r["class"]].add(r["source_image"])
        qres = check_quality(r["path"], bbox=r["bbox"])
        if qres["ok"]:
            q_pass += 1
        else:
            for reason in qres["reasons"]:
                q_fail_reasons[reason] += 1

    unique_sources = len({r["source_image"] for r in rows})
    print(f"Loaded fp_calib_conf: {len(rows)} boxes | {unique_sources} unique source_images")
    print(f"Using temperature T*={temperature:.6f} from {temp_json}")
    print(
        f"Descriptive check_quality() (NOT used to filter): "
        f"pass={q_pass}/{len(rows)} | fail={len(rows) - q_pass}/{len(rows)} | reasons={dict(sorted(q_fail_reasons.items()))}"
    )

    small_classes: list[str] = []
    print("\nPer-class fp_calib_conf support:")
    for c in classes:
        b = cls_boxes.get(c, 0)
        s = len(cls_srcs.get(c, set()))
        warn = ""
        if b < SMALL_CLASS_WARN or s < SMALL_CLASS_WARN:
            warn = f"  [WARNING: < {SMALL_CLASS_WARN}]"
            small_classes.append(c)
        print(f"  {c}: {b} boxes | {s} unique images{warn}")

    model, ckpt = load_classifier(model_path, device="cpu")
    items = [(r["path"], r["bbox"]) for r in rows]
    print(f"\nExtracting full 7-class global logits from {model_path.name} (device=cpu)...")
    preds = predict_batch(model, ckpt, items, batch_size=32, temperature=1.0, device="cpu")

    logits = torch.tensor([p["logits"] for p in preds], dtype=torch.float64)
    targets = torch.tensor([class_to_idx[r["class"]] for r in rows], dtype=torch.long)
    probs = apply_temperature(logits, temperature)

    scores = compute_lac_scores(probs, targets)
    q_hat, k = fit_conformal_threshold(scores, alpha=alpha)

    n = len(rows)
    assert 0.0 <= q_hat <= 1.0, f"q_hat out of range [0, 1]: {q_hat}"
    if n == 536 and abs(alpha - 0.1) < 1e-12:
        assert k == 484, f"Expected k=484 for n=536, alpha=0.1; got {k}"

    # Evaluate prediction_set() in-sample on fp_calib_conf
    size_counts: Counter[int] = Counter()
    covered_total = 0
    cls_covered: Counter[str] = Counter()
    total_set_size = 0

    for i, r in enumerate(rows):
        prob_dict = {classes[j]: float(probs[i, j].item()) for j in range(len(classes))}
        pset = prediction_set(prob_dict, q_hat)
        sz = len(pset)
        size_counts[sz] += 1
        total_set_size += sz
        if r["class"] in pset:
            covered_total += 1
            cls_covered[r["class"]] += 1

    emp_cov = covered_total / n
    avg_set_size = total_set_size / n
    assert emp_cov >= (k / n) - 1e-9, f"Empirical coverage {emp_cov} < k/n ({k/n})"

    set_size_dist = {f"size_{s}": int(size_counts.get(s, 0)) for s in range(len(classes) + 1)}
    set_size_dist["size_4_plus"] = int(sum(cnt for sz, cnt in size_counts.items() if sz >= 4))

    per_class_coverage: dict[str, dict[str, Any]] = {}
    print("\nPer-class in-sample coverage on fp_calib_conf:")
    for c in classes:
        denom = cls_boxes.get(c, 0)
        num = cls_covered.get(c, 0)
        rate = (num / denom) if denom > 0 else 0.0
        per_class_coverage[c] = {"covered": num, "total": denom, "coverage": rate}
        print(f"  {c}: {num}/{denom} ({rate:.4f})")

    payload: dict[str, Any] = {
        "method": "LAC",
        "score_formula": "1.0 - p_cal(y | x)",
        "inclusion_rule": "1.0 - p_cal(c | x) <= q_hat",
        "logit_space": "global_7_class",
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "temperature_used": float(temperature),
        "q_hat": float(q_hat),
        "prob_threshold": float(1.0 - q_hat),
        "quantile_index_k": int(k),
        "split_used": "data/splits/fp_calib_conf.csv",
        "n_samples": int(n),
        "n_source_images": int(unique_sources),
        "metrics_scope": "in_sample_calibration_fit_on_fp_calib_conf",
        "in_sample_empirical_coverage": float(emp_cov),
        "in_sample_avg_set_size": float(avg_set_size),
        "in_sample_set_size_distribution": set_size_dist,
        "in_sample_per_class_coverage": per_class_coverage,
        "descriptive_quality_pass": int(q_pass),
        "descriptive_quality_fail": int(n - q_pass),
        "descriptive_quality_fail_reasons": dict(sorted(q_fail_reasons.items())),
        "small_support_classes": small_classes,
        "model_path": model_path.relative_to(config.PROJECT_ROOT).as_posix(),
        "temperature_path": temp_json.relative_to(config.PROJECT_ROOT).as_posix(),
        "exploratory_note": (
            "In-sample calibration-fit metrics on fp_calib_conf only (out-of-sample evaluation "
            "occurs on fp_test in Step 7.4). Small per-class support and multiple bounding-box "
            "leaf crops per source_image mean exchangeability is approximate; treat coverage "
            "estimates as exploratory only with no formal conformal guarantee."
        ),
    }
    save_conformal(out_json, payload)

    print("\n=== Conformal Calibration Result (in-sample fit on fp_calib_conf) ===")
    print(f"alpha={alpha} (target={1.0 - alpha:.2f}) | n={n} | k={k}")
    print(f"Fitted q_hat:          {q_hat:.6f} (prob_threshold = 1 - q_hat = {1.0 - q_hat:.6f})")
    print(f"In-sample coverage:    {emp_cov:.6f} ({covered_total}/{n}) >= k/n={k/n:.6f} (OK)")
    print(f"Average set size:      {avg_set_size:.4f}")
    print(f"Set-size distribution: {set_size_dist}")
    print(f"Saved: {out_json}")
    return payload


def main() -> None:
    """CLI entrypoint for Stage 7.1 temperature scaling and Stage 7.2 conformal calibration."""
    parser = argparse.ArgumentParser(description="LeafSure AI calibration module (Stage 7.1-7.2).")
    parser.add_argument(
        "--fit-temp",
        action="store_true",
        help="Fit scalar temperature on data/splits/fp_calib_temp.csv and save models/temperature.json.",
    )
    parser.add_argument(
        "--fit-conf",
        action="store_true",
        help="Fit LAC conformal threshold on data/splits/fp_calib_conf.csv and save models/conformal.json.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODELS_DIR / "classifier_lab.pt"),
        help="Path to classifier checkpoint (default: models/classifier_lab.pt).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(config.MODELS_DIR / "temperature.json"),
        help="Output JSON path for --fit-temp (default: models/temperature.json).",
    )
    parser.add_argument(
        "--temp-json",
        type=str,
        default=str(config.MODELS_DIR / "temperature.json"),
        help="Input temperature JSON for --fit-conf (default: models/temperature.json).",
    )
    parser.add_argument(
        "--conformal-out",
        type=str,
        default=str(config.MODELS_DIR / "conformal.json"),
        help="Output JSON path for --fit-conf (default: models/conformal.json).",
    )
    args = parser.parse_args()

    if not args.fit_temp and not args.fit_conf:
        parser.error("Provide --fit-temp and/or --fit-conf.")

    if args.fit_temp:
        run_fit_temperature(
            model_path=Path(args.model),
            temp_csv=config.SPLITS_DIR / ALLOWED_TEMP_SPLIT,
            out_json=Path(args.out),
            n_bins=DEFAULT_ECE_BINS,
        )
    if args.fit_conf:
        run_fit_conformal(
            model_path=Path(args.model),
            conf_csv=config.SPLITS_DIR / ALLOWED_CONF_SPLIT,
            temp_json=Path(args.temp_json),
            out_json=Path(args.conformal_out),
            alpha=config.ALPHA,
        )


if __name__ == "__main__":
    main()
