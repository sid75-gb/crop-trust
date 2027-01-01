"""Stage 6.2: Measure quality distributions and recommend thresholds (report-only).

Reads data/splits/fp_calib_quality.csv and data/splits/junk_calib.csv ONLY.
Never reads lab_test, fp_calib_temp, fp_calib_conf, fp_test, or junk_test.
Uses ONLY blur and dark items in junk_calib to tune blur/brightness thresholds;
nonleaf and unsupported_crop are reported descriptively ONLY (AGENTS.md Gate E).
"""

from __future__ import annotations

import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402
from src.quality import check_quality, compute_quality_metrics  # noqa: E402

ALLOWED_SPLIT_FILES = {"fp_calib_quality.csv", "junk_calib.csv"}
FORBIDDEN_TOKENS = ("lab_test", "fp_calib_temp", "fp_calib_conf", "fp_test", "junk_test")


def _guard_split_path(csv_path: Path) -> None:
    if csv_path.name.lower() not in ALLOWED_SPLIT_FILES:
        raise ValueError(f"Stage 6.2 permits {ALLOWED_SPLIT_FILES} ONLY; refused: {csv_path}")
    if any(tok in str(csv_path).lower() for tok in FORBIDDEN_TOKENS):
        raise ValueError(f"Refusing to open forbidden split file: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")


def load_fp_calib_quality(csv_path: Path) -> list[tuple[Path, tuple[int, int, int, int]]]:
    """Load (image_path, bbox) rows from fp_calib_quality.csv."""
    _guard_split_path(csv_path)
    items: list[tuple[Path, tuple[int, int, int, int]]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            full_path = config.PROJECT_ROOT / row["path"]
            bbox = (int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"]))
            items.append((full_path, bbox))
    return items


def load_junk_calib(csv_path: Path) -> dict[str, list[Path]]:
    """Load junk_calib.csv grouped by junk_type."""
    _guard_split_path(csv_path)
    grouped: dict[str, list[Path]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            grouped[row["junk_type"]].append(config.PROJECT_ROOT / row["path"])
    return dict(grouped)


def summarize_values(vals: list[float]) -> dict[str, float | int]:
    """Compute distribution summary statistics."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p1": float(np.percentile(arr, 1)),
        "p5": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def sweep_min_threshold(
    good_vals: list[float],
    bad_vals: list[float],
    grid: np.ndarray,
) -> tuple[list[dict[str, float]], dict[str, float] | None, dict[str, float] | None]:
    """Sweep lower-bound thresholds (value < threshold => flagged).

    Returns (full_curve, best_at_90, best_at_95) maximizing Youden's J.
    """
    good_arr = np.asarray(good_vals, dtype=np.float64)
    bad_arr = np.asarray(bad_vals, dtype=np.float64)

    curve: list[dict[str, float]] = []
    for thr in grid:
        t = float(thr)
        good_pass = float(np.mean(good_arr >= t))
        bad_flag = float(np.mean(bad_arr < t))
        youden_j = good_pass + bad_flag - 1.0
        curve.append(
            {
                "threshold": t,
                "good_pass_rate": good_pass,
                "bad_flag_rate": bad_flag,
                "youden_j": youden_j,
            }
        )

    def pick_best(min_good_pass: float) -> dict[str, float] | None:
        eligible = [r for r in curve if r["good_pass_rate"] >= min_good_pass]
        if not eligible:
            return None
        return max(eligible, key=lambda r: (r["youden_j"], r["bad_flag_rate"], -r["threshold"]))

    return curve, pick_best(0.90), pick_best(0.95)


def pick_sample_sweep(curve: list[dict[str, float]], targets: list[float]) -> list[dict[str, float]]:
    """Select nearest sweep points to representative good_pass/threshold values."""
    picked: list[dict[str, float]] = []
    seen: set[float] = set()
    for t in targets:
        row = min(curve, key=lambda r: abs(r["threshold"] - t))
        key = round(row["threshold"], 4)
        if key not in seen:
            picked.append(row)
            seen.add(key)
    return picked


def evaluate_combined_gate(
    good_metrics: list[dict[str, float | int]],
    junk_metrics: dict[str, list[dict[str, float | int]]],
    blur_min: float,
    brightness_min: float,
    brightness_max: float,
    min_resolution: int,
) -> dict[str, Any]:
    """Evaluate all 4 quality checks using thresholds on precomputed metrics."""
    def check_metrics(m: dict[str, float | int]) -> list[str]:
        reasons: list[str] = []
        if int(m["min_dim"]) < min_resolution:
            reasons.append("low_resolution")
        if float(m["blur_laplacian_var"]) < blur_min:
            reasons.append("blur")
        if float(m["brightness_mean"]) < brightness_min:
            reasons.append("too_dark")
        if float(m["brightness_mean"]) > brightness_max:
            reasons.append("too_bright")
        return reasons

    good_pass = 0
    good_reason_counts: Counter[str] = Counter()
    for m in good_metrics:
        rs = check_metrics(m)
        if not rs:
            good_pass += 1
        else:
            for r in rs:
                good_reason_counts[r] += 1

    junk_summary: dict[str, dict[str, Any]] = {}
    for jt, mlist in sorted(junk_metrics.items()):
        flagged = 0
        rc: Counter[str] = Counter()
        for m in mlist:
            rs = check_metrics(m)
            if rs:
                flagged += 1
                for r in rs:
                    rc[r] += 1
        n = len(mlist)
        junk_summary[jt] = {
            "n": n,
            "flagged": flagged,
            "flag_rate": flagged / max(n, 1),
            "pass_rate": (n - flagged) / max(n, 1),
            "reasons": dict(sorted(rc.items())),
        }

    n_good = len(good_metrics)
    return {
        "good_n": n_good,
        "good_pass": good_pass,
        "good_pass_rate": good_pass / max(n_good, 1),
        "good_reject": n_good - good_pass,
        "good_reject_rate": (n_good - good_pass) / max(n_good, 1),
        "good_reasons": dict(sorted(good_reason_counts.items())),
        "junk": junk_summary,
    }


def save_distribution_plot(
    good_metrics: list[dict[str, float | int]],
    junk_metrics: dict[str, list[dict[str, float | int]]],
    blur_thr: float,
    dark_thr: float,
    bright_max: float,
    min_res: int,
    out_path: Path,
) -> None:
    """Save histograms with dashed lines for recommended candidate thresholds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Blur Laplacian variance (log1p scale for readability)
    ax = axes[0]
    good_blur = [float(m["blur_laplacian_var"]) for m in good_metrics]
    bad_blur = [float(m["blur_laplacian_var"]) for m in junk_metrics.get("blur", [])]
    max_b = max(np.percentile(good_blur, 99), max(bad_blur, default=1.0), blur_thr * 2.0)
    bins_b = np.linspace(0, max_b, 40)
    ax.hist(np.clip(good_blur, 0, max_b), bins=bins_b, alpha=0.6, label="fp_calib_quality (good)", color="#2ca02c")
    ax.hist(np.clip(bad_blur, 0, max_b), bins=bins_b, alpha=0.6, label="junk_calib[blur]", color="#d62728")
    ax.axvline(blur_thr, color="black", linestyle="--", linewidth=1.8, label=f"blur_min={blur_thr:.1f}")
    ax.set_title("Blur (Laplacian var @ 224x224)")
    ax.set_xlabel("Laplacian variance (clipped @ p99)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    # 2. Brightness mean
    ax = axes[1]
    good_br = [float(m["brightness_mean"]) for m in good_metrics]
    bad_dark = [float(m["brightness_mean"]) for m in junk_metrics.get("dark", [])]
    bins_d = np.linspace(0, 255, 40)
    ax.hist(good_br, bins=bins_d, alpha=0.6, label="fp_calib_quality (good)", color="#2ca02c")
    ax.hist(bad_dark, bins=bins_d, alpha=0.6, label="junk_calib[dark]", color="#1f77b4")
    ax.axvline(dark_thr, color="black", linestyle="--", linewidth=1.8, label=f"bright_min={dark_thr:.1f}")
    ax.axvline(bright_max, color="#ff7f0e", linestyle="--", linewidth=1.8, label=f"bright_max={bright_max:.1f}")
    ax.set_title("Brightness (mean grayscale)")
    ax.set_xlabel("Mean intensity [0-255]")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    # 3. Native min_dim (fp_calib_quality only)
    ax = axes[2]
    good_res = [int(m["min_dim"]) for m in good_metrics]
    max_r = max(int(np.percentile(good_res, 99)), min_res * 2)
    bins_r = np.linspace(0, max_r, 35)
    ax.hist(np.clip(good_res, 0, max_r), bins=bins_r, alpha=0.75, label="fp_calib_quality (good)", color="#2ca02c")
    ax.axvline(min_res, color="black", linestyle="--", linewidth=1.8, label=f"min_res={min_res}px")
    ax.set_title("Native Resolution (min_dim)")
    ax.set_xlabel("min(width, height) px (clipped @ p99)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    fig.suptitle("Stage 6.2 Quality Metric Distributions (fp_calib_quality vs. junk_calib)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_dist_row(label: str, s: dict[str, float | int]) -> str:
    return (
        f"| `{label}` | {s['n']} | {s['min']:.2f} | {s['p1']:.2f} | {s['p5']:.2f} | "
        f"{s['p10']:.2f} | {s['median']:.2f} | {s['p90']:.2f} | {s['p95']:.2f} | "
        f"{s['p99']:.2f} | {s['max']:.2f} |"
    )


def main() -> None:
    """Measure quality distributions and write eval/reports/quality_tuning.md + plot."""
    fp_items = load_fp_calib_quality(config.SPLITS_DIR / "fp_calib_quality.csv")
    junk_grouped = load_junk_calib(config.SPLITS_DIR / "junk_calib.csv")

    print(f"Measuring fp_calib_quality ({len(fp_items)} leaf crops)...")
    good_metrics = [
        compute_quality_metrics(img_path, bbox=bbox)
        for img_path, bbox in tqdm(fp_items, desc="fp_calib_quality", unit="crop")
    ]

    junk_metrics: dict[str, list[dict[str, float | int]]] = {}
    for jt in sorted(junk_grouped.keys()):
        paths = junk_grouped[jt]
        print(f"Measuring junk_calib[{jt}] ({len(paths)} images)...")
        junk_metrics[jt] = [
            compute_quality_metrics(p) for p in tqdm(paths, desc=f"junk[{jt}]", unit="img")
        ]

    # Distributions
    good_blur = [float(m["blur_laplacian_var"]) for m in good_metrics]
    good_bright = [float(m["brightness_mean"]) for m in good_metrics]
    good_res = [float(m["min_dim"]) for m in good_metrics]

    bad_blur = [float(m["blur_laplacian_var"]) for m in junk_metrics["blur"]]
    bad_dark = [float(m["brightness_mean"]) for m in junk_metrics["dark"]]

    # Threshold sweeps (strictly on fp_calib_quality vs blur / dark ONLY)
    blur_grid = np.linspace(0.0, max(np.percentile(good_blur, 50), max(bad_blur)), 500)
    dark_grid = np.linspace(0.0, 140.0, 281)  # step 0.5

    blur_curve, blur_90, blur_95 = sweep_min_threshold(good_blur, bad_blur, blur_grid)
    dark_curve, dark_90, dark_95 = sweep_min_threshold(good_bright, bad_dark, dark_grid)

    # Sanity-bound proposals for bright_max and min_res (no bright/low-res junk exists)
    br_stats = summarize_values(good_bright)
    res_stats = summarize_values(good_res)
    cand_bright_max = float(min(250.0, max(220.0, math.ceil(float(br_stats["p99"]) / 5.0) * 5.0 + 10.0)))
    cand_min_res = int(min(128, max(32, (int(res_stats["p1"]) // 16) * 16)))

    # Primary recommendation uses best @ >=90% individual good pass; also show >=95%
    rec_blur_90 = round(float(blur_90["threshold"]), 2) if blur_90 else 0.0
    rec_dark_90 = round(float(dark_90["threshold"]), 2) if dark_90 else 0.0
    rec_blur_95 = round(float(blur_95["threshold"]), 2) if blur_95 else 0.0
    rec_dark_95 = round(float(dark_95["threshold"]), 2) if dark_95 else 0.0

    comb_90 = evaluate_combined_gate(
        good_metrics, junk_metrics, rec_blur_90, rec_dark_90, cand_bright_max, cand_min_res
    )
    comb_95 = evaluate_combined_gate(
        good_metrics, junk_metrics, rec_blur_95, rec_dark_95, cand_bright_max, cand_min_res
    )

    # Sanity check check_quality() directly on one sample with candidate thresholds
    _ = check_quality(
        fp_items[0][0],
        bbox=fp_items[0][1],
        blur_min=rec_blur_90,
        brightness_min=rec_dark_90,
        brightness_max=cand_bright_max,
        min_resolution=cand_min_res,
    )

    plot_path = config.REPORTS_DIR / "quality_distributions.png"
    save_distribution_plot(
        good_metrics, junk_metrics, rec_blur_90, rec_dark_90, cand_bright_max, cand_min_res, plot_path
    )

    # Build Markdown report
    blur_targets = list(np.linspace(min(bad_blur), np.percentile(good_blur, 20), 10))
    dark_targets = list(np.linspace(20.0, 90.0, 10))
    blur_samples = pick_sample_sweep(blur_curve, blur_targets)
    dark_samples = pick_sample_sweep(dark_curve, dark_targets)

    lines = [
        "# Stage 6.2 — Image Quality Gate Threshold Tuning (Report-Only)",
        "",
        "> **Rule 8 / Test-Lock Notice:** Only `data/splits/fp_calib_quality.csv` (412 leaf crops) and "
        "`data/splits/junk_calib.csv` (263 images) were read. `lab_test`, `fp_calib_temp`, `fp_calib_conf`, "
        "`fp_test`, and `junk_test` were **NOT** read. `config.py` has **NOT** been modified yet.",
        "",
        "> **Gate E Limitation:** `blur`, `brightness`, and `resolution` are image-quality checks ONLY. "
        "`nonleaf` (13) and `unsupported_crop` (50) were **NOT** used to tune thresholds and are reported "
        "descriptively only. Do not claim reliable leaf or unsupported-crop rejection from these checks.",
        "",
        "## 1. Distribution Summary",
        "",
        "### Blur (`blur_laplacian_var`, resized grayscale @ 224×224)",
        "| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _fmt_dist_row("fp_calib_quality", summarize_values(good_blur)),
    ]
    for jt in sorted(junk_metrics.keys()):
        vals = [float(m["blur_laplacian_var"]) for m in junk_metrics[jt]]
        lines.append(_fmt_dist_row(f"junk_calib[{jt}]", summarize_values(vals)))

    lines.extend(
        [
            "",
            "### Brightness (`brightness_mean`, native grayscale [0–255])",
            "| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            _fmt_dist_row("fp_calib_quality", br_stats),
        ]
    )
    for jt in sorted(junk_metrics.keys()):
        vals = [float(m["brightness_mean"]) for m in junk_metrics[jt]]
        lines.append(_fmt_dist_row(f"junk_calib[{jt}]", summarize_values(vals)))

    lines.extend(
        [
            "",
            "### Native Resolution (`min_dim`, pre-resize)",
            "| Split / Type | n | min | p1 | p5 | p10 | median | p90 | p95 | p99 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            _fmt_dist_row("fp_calib_quality", res_stats),
            "",
            "## 2. Candidate Thresholds (Youden's J Optimization)",
            "",
            "| Rule | `QUALITY_BLUR_MIN` | `QUALITY_BRIGHTNESS_MIN` | `QUALITY_BRIGHTNESS_MAX` (sanity) | `QUALITY_MIN_RESOLUTION` (sanity) |",
            "|---|---:|---:|---:|---:|",
            f"| Individual `good_pass >= 0.90` | `{rec_blur_90}` | `{rec_dark_90}` | `{cand_bright_max}` | `{cand_min_res}` |",
            f"| Individual `good_pass >= 0.95` | `{rec_blur_95}` | `{rec_dark_95}` | `{cand_bright_max}` | `{cand_min_res}` |",
            "",
            f"- **Blur @ `good_pass >= 0.90`:** threshold=`{rec_blur_90}`, good_pass=`{blur_90['good_pass_rate']:.4f}`, blur_flag=`{blur_90['bad_flag_rate']:.4f}`, J=`{blur_90['youden_j']:.4f}`" if blur_90 else "- Blur @ 90%: none found",
            f"- **Blur @ `good_pass >= 0.95`:** threshold=`{rec_blur_95}`, good_pass=`{blur_95['good_pass_rate']:.4f}`, blur_flag=`{blur_95['bad_flag_rate']:.4f}`, J=`{blur_95['youden_j']:.4f}`" if blur_95 else "- Blur @ 95%: none found",
            f"- **Dark @ `good_pass >= 0.90`:** threshold=`{rec_dark_90}`, good_pass=`{dark_90['good_pass_rate']:.4f}`, dark_flag=`{dark_90['bad_flag_rate']:.4f}`, J=`{dark_90['youden_j']:.4f}`" if dark_90 else "- Dark @ 90%: none found",
            f"- **Dark @ `good_pass >= 0.95`:** threshold=`{rec_dark_95}`, good_pass=`{dark_95['good_pass_rate']:.4f}`, dark_flag=`{dark_95['bad_flag_rate']:.4f}`, J=`{dark_95['youden_j']:.4f}`" if dark_95 else "- Dark @ 95%: none found",
            "",
            "### Blur Sweep Sample (`fp_calib_quality` vs. `junk_calib[blur]` ONLY)",
            "| Threshold | Good Pass Rate | Blur Flag Rate | Youden's J |",
            "|---:|---:|---:|---:|",
        ]
    )
    for r in blur_samples:
        lines.append(f"| {r['threshold']:.2f} | {r['good_pass_rate']:.4f} | {r['bad_flag_rate']:.4f} | {r['youden_j']:.4f} |")

    lines.extend(
        [
            "",
            "### Brightness Sweep Sample (`fp_calib_quality` vs. `junk_calib[dark]` ONLY)",
            "| Threshold | Good Pass Rate | Dark Flag Rate | Youden's J |",
            "|---:|---:|---:|---:|",
        ]
    )
    for r in dark_samples:
        lines.append(f"| {r['threshold']:.2f} | {r['good_pass_rate']:.4f} | {r['bad_flag_rate']:.4f} | {r['youden_j']:.4f} |")

    for heading, comb, thr_label in [
        ("3A. Combined 4-Check Gate (`good_pass >= 0.90` per-check candidate)", comb_90, f"blur>={rec_blur_90}, bright in [{rec_dark_90}, {cand_bright_max}], min_dim>={cand_min_res}"),
        ("3B. Combined 4-Check Gate (`good_pass >= 0.95` per-check candidate)", comb_95, f"blur>={rec_blur_95}, bright in [{rec_dark_95}, {cand_bright_max}], min_dim>={cand_min_res}"),
    ]:
        lines.extend(
            [
                "",
                f"## {heading}",
                f"Thresholds: `{thr_label}`",
                "",
                f"- **`fp_calib_quality` combined pass rate:** {comb['good_pass_rate']:.4f} ({comb['good_pass']}/{comb['good_n']})",
                f"- **`fp_calib_quality` combined false-reject rate:** {comb['good_reject_rate']:.4f} ({comb['good_reject']}/{comb['good_n']})",
                f"- **False-reject counts by reason (may overlap):** `{comb['good_reasons']}`",
                "",
                "| `junk_calib` Type | Role | n | Flagged | Flag Rate | Pass Rate | Flag Reasons |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for jt, stats in comb["junk"].items():
            role = "Tuned" if jt in ("blur", "dark") else "Descriptive only"
            lines.append(
                f"| `{jt}` | {role} | {stats['n']} | {stats['flagged']} | {stats['flag_rate']:.4f} | "
                f"{stats['pass_rate']:.4f} | `{stats['reasons']}` |"
            )

    lines.extend(
        [
            "",
            "## 4. Plot",
            "- `eval/reports/quality_distributions.png` (vertical dashed lines mark the `>= 0.90` candidate thresholds).",
            "",
        ]
    )

    report_path = config.REPORTS_DIR / "quality_tuning.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nWrote: {report_path}")
    print(f"Wrote: {plot_path}")
    print(f"\nRecommended (>=0.90 per check): blur_min={rec_blur_90}, bright_min={rec_dark_90}, bright_max={cand_bright_max}, min_res={cand_min_res}")
    print(f"  Combined fp_calib_quality pass: {comb_90['good_pass_rate']:.4f} ({comb_90['good_pass']}/{comb_90['good_n']}) | reasons={comb_90['good_reasons']}")
    for jt, st in comb_90["junk"].items():
        print(f"  junk_calib[{jt}] flag rate: {st['flag_rate']:.4f} ({st['flagged']}/{st['n']})")
    print(f"\nAlternative (>=0.95 per check): blur_min={rec_blur_95}, bright_min={rec_dark_95}, bright_max={cand_bright_max}, min_res={cand_min_res}")
    print(f"  Combined fp_calib_quality pass: {comb_95['good_pass_rate']:.4f} ({comb_95['good_pass']}/{comb_95['good_n']}) | reasons={comb_95['good_reasons']}")
    for jt, st in comb_95["junk"].items():
        print(f"  junk_calib[{jt}] flag rate: {st['flag_rate']:.4f} ({st['flagged']}/{st['n']})")


if __name__ == "__main__":
    main()
