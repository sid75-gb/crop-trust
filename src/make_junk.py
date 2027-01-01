"""Stage 3.2: Generate physical junk images (unsupported_crop, blur, dark, nonleaf)."""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
JPEG_QUALITY = 92
EXCLUDED_PV_CROP_PREFIXES = tuple(f"{c.lower()}___" for c in config.CROPS) + ("corn_(maize)___",)


def save_rgb_jpeg(img: Image.Image, out_path: Path) -> None:
    """Save a PIL Image as an RGB JPEG file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, format="JPEG", quality=JPEG_QUALITY)


def load_decoded_rgb(path: Path) -> Image.Image:
    """Open, verify, decode, and convert an image to RGB."""
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        img.load()
        return img.convert("RGB")


def apply_blur(img: Image.Image) -> Image.Image:
    """Apply predetermined Gaussian blur using config constants."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    sigma = max(config.JUNK_BLUR_MIN_SIGMA, min(h, w) * config.JUNK_BLUR_SIGMA_FRAC)
    blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(blurred, mode="RGB")


def apply_dark(img: Image.Image) -> Image.Image:
    """Apply predetermined brightness darkening using config constants."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    darkened = np.clip(arr * config.JUNK_DARK_FACTOR, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(darkened, mode="RGB")


def read_fp_boxes_blind(csv_path: Path) -> dict[str, list[tuple[str, int, int, int, int]]]:
    """Read ONLY path,source_image,xmin,ymin,xmax,ymax from a FieldPlant split CSV.

    Never reads or inspects class or original_label (preserves fp_test lock).
    """
    by_source: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            src = row["source_image"]
            rel_path = row["path"]
            xmin = int(row["xmin"])
            ymin = int(row["ymin"])
            xmax = int(row["xmax"])
            ymax = int(row["ymax"])
            by_source[src].append((rel_path, xmin, ymin, xmax, ymax))

    for src in by_source:
        by_source[src].sort(key=lambda b: (b[1], b[2], b[3], b[4], b[0]))
    return by_source


def generate_fp_blur_dark(
    split_csv: Path,
    split_label: str,
    rng: random.Random,
) -> list[tuple[str, str, str]]:
    """Sample disjoint source_images for blur and dark leaf-crop copies."""
    by_source = read_fp_boxes_blind(split_csv)
    all_sources = sorted(by_source.keys())
    rng.shuffle(all_sources)

    n_target = config.JUNK_MAX_PER_TYPE
    blur_sources = all_sources[:n_target]
    dark_sources = all_sources[n_target : 2 * n_target]

    if len(blur_sources) < n_target:
        print(f"  [INFO] {split_label}/blur: requested {n_target}, got {len(blur_sources)}")
    if len(dark_sources) < n_target:
        print(f"  [INFO] {split_label}/dark: requested {n_target}, got {len(dark_sources)}")

    rows: list[tuple[str, str, str]] = []
    for junk_type, sources, transform in [
        ("blur", blur_sources, apply_blur),
        ("dark", dark_sources, apply_dark),
    ]:
        out_dir = config.JUNK_DIR / split_label / junk_type
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, src in enumerate(
            tqdm(sources, desc=f"Generating {split_label}/{junk_type}", unit="img"),
            start=1,
        ):
            rel_path, xmin, ymin, xmax, ymax = by_source[src][0]
            full_path = config.PROJECT_ROOT / rel_path
            with load_decoded_rgb(full_path) as img:
                crop = img.crop((xmin, ymin, xmax, ymax))
                transformed = transform(crop)
                out_path = out_dir / f"{junk_type}_{split_label}_{idx:03d}.jpg"
                save_rgb_jpeg(transformed, out_path)
                out_rel = out_path.relative_to(config.PROJECT_ROOT).as_posix()
                rows.append((out_rel, junk_type, src))

    return rows


def generate_unsupported_crop(
    rng: random.Random,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Sample up to JUNK_MAX_PER_TYPE non-corn/non-tomato PlantVillage images, split 50/50."""
    pv_root = config.PLANTVILLAGE_COLOR_DIR
    candidates: list[Path] = []
    for folder in sorted(pv_root.iterdir()):
        if not folder.is_dir():
            continue
        lname = folder.name.lower()
        if lname.startswith("corn") or lname.startswith("tomato"):
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                candidates.append(p)

    candidates.sort(key=lambda p: p.relative_to(config.PROJECT_ROOT).as_posix())
    rng.shuffle(candidates)
    selected = candidates[: config.JUNK_MAX_PER_TYPE]

    if len(selected) < config.JUNK_MAX_PER_TYPE:
        print(f"  [INFO] unsupported_crop: requested {config.JUNK_MAX_PER_TYPE}, got {len(selected)}")

    half = len(selected) // 2
    calib_src = selected[:half]
    test_src = selected[half:]

    calib_rows: list[tuple[str, str, str]] = []
    test_rows: list[tuple[str, str, str]] = []
    for split_label, src_list, dest_rows in [
        ("calib", calib_src, calib_rows),
        ("test", test_src, test_rows),
    ]:
        out_dir = config.JUNK_DIR / split_label / "unsupported_crop"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(
            tqdm(src_list, desc=f"Generating {split_label}/unsupported_crop", unit="img"),
            start=1,
        ):
            src_rel = img_path.relative_to(config.PROJECT_ROOT).as_posix()
            with load_decoded_rgb(img_path) as img:
                out_path = out_dir / f"unsupported_crop_{split_label}_{idx:03d}.jpg"
                save_rgb_jpeg(img, out_path)
                out_rel = out_path.relative_to(config.PROJECT_ROOT).as_posix()
                dest_rows.append((out_rel, "unsupported_crop", src_rel))

    return calib_rows, test_rows


def generate_nonleaf(
    rng: random.Random,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Decode-verify data/junk_nonleaf/ images and split RGB .jpg copies 50/50."""
    nonleaf_dir = config.JUNK_NONLEAF_DIR
    candidates = sorted(
        [p for p in nonleaf_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.relative_to(config.PROJECT_ROOT).as_posix(),
    )

    valid: list[Path] = []
    failures: list[tuple[str, str]] = []
    for p in candidates:
        rel = p.relative_to(config.PROJECT_ROOT).as_posix()
        try:
            with load_decoded_rgb(p):
                valid.append(p)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            failures.append((rel, f"{type(exc).__name__}: {exc}"))

    print(f"Non-leaf scanned: {len(candidates)} | valid: {len(valid)} | decode failures: {len(failures)}")
    for rel, err in failures:
        print(f"  WARNING nonleaf decode failure: {rel} -> {err}")

    rng.shuffle(valid)
    selected = valid[: config.JUNK_MAX_PER_TYPE]
    if len(selected) < config.JUNK_MAX_PER_TYPE:
        print(f"  [INFO] nonleaf: requested {config.JUNK_MAX_PER_TYPE}, using all {len(selected)} valid images")

    half = len(selected) // 2
    calib_src = selected[:half]
    test_src = selected[half:]

    calib_rows: list[tuple[str, str, str]] = []
    test_rows: list[tuple[str, str, str]] = []
    for split_label, src_list, dest_rows in [
        ("calib", calib_src, calib_rows),
        ("test", test_src, test_rows),
    ]:
        out_dir = config.JUNK_DIR / split_label / "nonleaf"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(
            tqdm(src_list, desc=f"Generating {split_label}/nonleaf", unit="img"),
            start=1,
        ):
            src_rel = img_path.relative_to(config.PROJECT_ROOT).as_posix()
            with load_decoded_rgb(img_path) as img:
                out_path = out_dir / f"nonleaf_{split_label}_{idx:03d}.jpg"
                save_rgb_jpeg(img, out_path)
                out_rel = out_path.relative_to(config.PROJECT_ROOT).as_posix()
                dest_rows.append((out_rel, "nonleaf", src_rel))

    return calib_rows, test_rows


def write_junk_csv(out_path: Path, rows: list[tuple[str, str, str]]) -> None:
    """Write junk split CSV sorted deterministically by (junk_type, path)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: (r[1], r[0]))
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "junk_type", "source"])
        writer.writerows(sorted_rows)


def main() -> None:
    """Generate physical junk images and write junk_calib.csv and junk_test.csv."""
    rng = random.Random(config.SEED)

    calib_rows: list[tuple[str, str, str]] = []
    test_rows: list[tuple[str, str, str]] = []

    uc_calib, uc_test = generate_unsupported_crop(rng)
    calib_rows.extend(uc_calib)
    test_rows.extend(uc_test)

    nl_calib, nl_test = generate_nonleaf(rng)
    calib_rows.extend(nl_calib)
    test_rows.extend(nl_test)

    calib_rows.extend(
        generate_fp_blur_dark(config.SPLITS_DIR / "fp_calib_quality.csv", "calib", rng)
    )
    test_rows.extend(
        generate_fp_blur_dark(config.SPLITS_DIR / "fp_test.csv", "test", rng)
    )

    calib_csv = config.SPLITS_DIR / "junk_calib.csv"
    test_csv = config.SPLITS_DIR / "junk_test.csv"
    write_junk_csv(calib_csv, calib_rows)
    write_junk_csv(test_csv, test_rows)

    print("\n=== Junk Set Summary ===")
    for label, rows, out_csv in [
        ("junk_calib", calib_rows, calib_csv),
        ("junk_test", test_rows, test_csv),
    ]:
        counts = Counter(r[1] for r in rows)
        print(f"\n{label} ({len(rows)} total) -> {out_csv}")
        for jt in ["blur", "dark", "nonleaf", "unsupported_crop"]:
            c = counts.get(jt, 0)
            note = f"  [FEWER THAN {config.JUNK_MAX_PER_TYPE}]" if c < config.JUNK_MAX_PER_TYPE else ""
            print(f"  {jt}: {c}{note}")


if __name__ == "__main__":
    main()
