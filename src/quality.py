"""Stage 6.1: Image-quality checks (blur, brightness, minimum resolution).

NOTE: These are image-quality checks ONLY. They do NOT perform reliable
leaf/non-leaf recognition or unsupported-crop detection (see AGENTS.md Gate E).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

REASON_MESSAGES_EN: dict[str, str] = {
    "low_resolution": "Image resolution is too low. Move closer or upload a clearer photo.",
    "blur": "Too blurry. Hold the camera steady and retake.",
    "too_dark": "Too dark. Move to better light.",
    "too_bright": "Too bright or overexposed. Avoid harsh direct glare.",
}


def _load_rgb_image(
    image_or_path: Path | str | Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Load via Pillow .convert('RGB') and optionally apply bounds-validated bbox crop."""
    if isinstance(image_or_path, Image.Image):
        img = image_or_path.copy().convert("RGB")
    else:
        with Image.open(Path(image_or_path)) as raw:
            img = raw.convert("RGB")

    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        w, h = img.size
        if not (0 <= xmin < xmax <= w and 0 <= ymin < ymax <= h):
            raise ValueError(
                f"Invalid bbox {bbox} for image size (width={w}, height={h})."
            )
        img = img.crop((xmin, ymin, xmax, ymax))

    return img


def compute_quality_metrics(
    image_or_path: Path | str | Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
) -> dict[str, float | int]:
    """Compute native resolution, brightness, and scale-consistent blur metrics.

    - `width`, `height`, `min_dim` are measured on the native (cropped) image.
    - `blur_laplacian_var` is computed after resizing grayscale to
      `(config.IMG_SIZE, config.IMG_SIZE)` using `cv2.INTER_AREA` when
      downscaling and `cv2.INTER_LINEAR` when upscaling.
    """
    img = _load_rgb_image(image_or_path, bbox=bbox)
    width, height = img.size
    min_dim = min(width, height)

    rgb_arr = np.asarray(img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    brightness_mean = float(gray.mean())

    target = config.IMG_SIZE
    if width == target and height == target:
        gray_resized = gray
    elif width > target or height > target:
        gray_resized = cv2.resize(gray, (target, target), interpolation=cv2.INTER_AREA)
    else:
        gray_resized = cv2.resize(gray, (target, target), interpolation=cv2.INTER_LINEAR)

    blur_laplacian_var = float(cv2.Laplacian(gray_resized, cv2.CV_64F).var())

    return {
        "width": int(width),
        "height": int(height),
        "min_dim": int(min_dim),
        "blur_laplacian_var": blur_laplacian_var,
        "brightness_mean": brightness_mean,
    }


def check_quality(
    image_or_path: Path | str | Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
    blur_min: float | None = None,
    brightness_min: float | None = None,
    brightness_max: float | None = None,
    min_resolution: int | None = None,
) -> dict[str, Any]:
    """Run blur, brightness, and resolution checks against configured thresholds.

    This is an image-quality check only, NOT a reliable leaf/non-leaf detector.
    Raises ValueError if any of the 4 required thresholds is None.
    """
    eff_blur_min = config.QUALITY_BLUR_MIN if blur_min is None else blur_min
    eff_bright_min = config.QUALITY_BRIGHTNESS_MIN if brightness_min is None else brightness_min
    eff_bright_max = config.QUALITY_BRIGHTNESS_MAX if brightness_max is None else brightness_max
    eff_min_res = config.QUALITY_MIN_RESOLUTION if min_resolution is None else min_resolution

    missing = [
        name
        for name, val in [
            ("QUALITY_BLUR_MIN", eff_blur_min),
            ("QUALITY_BRIGHTNESS_MIN", eff_bright_min),
            ("QUALITY_BRIGHTNESS_MAX", eff_bright_max),
            ("QUALITY_MIN_RESOLUTION", eff_min_res),
        ]
        if val is None
    ]
    if missing:
        raise ValueError(
            f"Missing required quality-gate threshold(s): {', '.join(missing)}. "
            "Tune them in Stage 6.2 or pass explicit values."
        )

    assert eff_blur_min is not None
    assert eff_bright_min is not None
    assert eff_bright_max is not None
    assert eff_min_res is not None

    metrics = compute_quality_metrics(image_or_path, bbox=bbox)
    reasons: list[str] = []

    if int(metrics["min_dim"]) < int(eff_min_res):
        reasons.append("low_resolution")
    if float(metrics["blur_laplacian_var"]) < float(eff_blur_min):
        reasons.append("blur")
    if float(metrics["brightness_mean"]) < float(eff_bright_min):
        reasons.append("too_dark")
    if float(metrics["brightness_mean"]) > float(eff_bright_max):
        reasons.append("too_bright")

    message_en = " ".join(REASON_MESSAGES_EN[r] for r in reasons)
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "message_en": message_en,
        "metrics": metrics,
    }


def _run_smoke_test() -> None:
    """Exercise all 5 outcomes using lab_val.csv ONLY (temporary test-only thresholds)."""
    val_csv = config.SPLITS_DIR / "lab_val.csv"
    if not val_csv.is_file():
        raise FileNotFoundError(f"Validation split CSV not found: {val_csv}")

    with val_csv.open("r", encoding="utf-8", newline="") as fh:
        first_row = next(csv.DictReader(fh))
    sample_path = config.PROJECT_ROOT / first_row["path"]
    base_img = _load_rgb_image(sample_path)
    base_arr = np.asarray(base_img, dtype=np.uint8)

    blurred_img = Image.fromarray(cv2.GaussianBlur(base_arr, (0, 0), sigmaX=7.0, sigmaY=7.0))
    dark_img = Image.fromarray(np.clip(base_arr.astype(np.float32) * 0.15, 0, 255).astype(np.uint8))
    bright_img = Image.fromarray(np.clip(base_arr.astype(np.float32) + 180.0, 0, 255).astype(np.uint8))
    small_img = base_img.resize((64, 64), Image.Resampling.BILINEAR)

    # Temporary smoke-test-only thresholds (config.py stays None until Stage 6.2 tuning)
    test_kwargs = {
        "blur_min": 50.0,
        "brightness_min": 40.0,
        "brightness_max": 220.0,
        "min_resolution": 128,
    }

    print(f"Smoke test source (lab_val.csv): {first_row['path']}")
    print(f"Temporary test-only thresholds: {test_kwargs}\n")

    cases = [
        ("ok", base_img, None),
        ("blur", blurred_img, "blur"),
        ("too_dark", dark_img, "too_dark"),
        ("too_bright", bright_img, "too_bright"),
        ("low_resolution", small_img, "low_resolution"),
    ]
    for label, img, expected_reason in cases:
        res = check_quality(img, **test_kwargs)
        m = res["metrics"]
        if expected_reason is None:
            assert res["ok"] is True, f"Expected ok for {label}, got {res}"
        else:
            assert expected_reason in res["reasons"], f"Expected {expected_reason} in {res}"
        print(
            f"  [{label:<14}] ok={str(res['ok']):<5} reasons={res['reasons']} | "
            f"dim={m['width']}x{m['height']} blur={m['blur_laplacian_var']:.2f} "
            f"bright={m['brightness_mean']:.2f} | msg='{res['message_en']}'"
        )

    print("\nAll 5 smoke-test outcomes PASSED.")


def main() -> None:
    """CLI entrypoint for single-image quality inspection or smoke test."""
    parser = argparse.ArgumentParser(description="LeafSure AI image-quality gate (Stage 6.1).")
    parser.add_argument("--image", type=str, default=None, help="Optional single image path.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 5-case smoke test on lab_val.")
    args = parser.parse_args()

    if args.smoke_test:
        _run_smoke_test()
    elif args.image:
        print(check_quality(args.image))
    else:
        parser.error("Provide --smoke-test or --image <path>.")


if __name__ == "__main__":
    main()
