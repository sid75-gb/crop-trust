"""Stage 2.1-2.2: Dataset manifest preparation (PlantVillage and FieldPlant)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HASH_CHUNK_SIZE = 1024 * 1024
LOW_CLASS_WARN_THRESHOLD = 100
LOW_FP_CLASS_WARN_THRESHOLD = 20


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file by streaming bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def can_decode_image(path: Path) -> tuple[bool, str | None, tuple[int, int] | None]:
    """Verify and fully decode an image with Pillow without modifying it."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            size = img.size
        return True, None, size
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        return False, f"{type(exc).__name__}: {exc}", None


def build_plantvillage_manifest() -> tuple[Path, Path]:
    """Build lab_manifest.csv and lab_duplicates.csv for in-scope PlantVillage classes."""
    pv_root = config.PLANTVILLAGE_COLOR_DIR
    if not pv_root.is_dir():
        raise FileNotFoundError(f"PlantVillage color directory not found: {pv_root}")

    candidates: list[tuple[str, str, Path]] = []
    for folder_name, canonical_class in sorted(config.PV_TO_CLASS.items()):
        folder_path = pv_root / folder_name
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Mapped PlantVillage folder not found: {folder_path}")
        for img_path in sorted(folder_path.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                candidates.append((folder_name, canonical_class, img_path))

    manifest_rows: list[tuple[str, str, str]] = []
    excluded_augmented: list[str] = []
    excluded_decode: list[tuple[str, str]] = []
    hash_to_items: dict[str, list[tuple[str, str]]] = defaultdict(list)
    class_counts: Counter[str] = Counter()

    for folder_name, canonical_class, img_path in tqdm(
        candidates, desc="Preparing PlantVillage manifest", unit="img"
    ):
        rel_posix = img_path.relative_to(config.PROJECT_ROOT).as_posix()

        if any(suffix in img_path.name for suffix in config.AUGMENTED_SUFFIXES):
            excluded_augmented.append(rel_posix)
            continue

        ok, err, _ = can_decode_image(img_path)
        if not ok:
            excluded_decode.append((rel_posix, err or "Unknown decode error"))
            continue

        manifest_rows.append((rel_posix, canonical_class, folder_name))
        class_counts[canonical_class] += 1
        digest = sha256_file(img_path)
        hash_to_items[digest].append((rel_posix, canonical_class))

    manifest_rows.sort(key=lambda r: r[0])

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = config.PROCESSED_DIR / "lab_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "class", "original_label"])
        writer.writerows(manifest_rows)

    dup_groups = [
        (digest, sorted(items, key=lambda x: x[0]))
        for digest, items in hash_to_items.items()
        if len(items) > 1
    ]
    dup_groups.sort(key=lambda g: g[1][0][0])

    duplicates_path = config.PROCESSED_DIR / "lab_duplicates.csv"
    with duplicates_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group_id", "sha256", "path", "class"])
        for group_idx, (digest, items) in enumerate(dup_groups, start=1):
            for rel_posix, canonical_class in items:
                writer.writerow([f"pv_dup_{group_idx:03d}", digest, rel_posix, canonical_class])

    cross_class_groups = sum(
        1 for _, items in dup_groups if len({cls for _, cls in items}) > 1
    )
    redundant_files = sum(len(items) - 1 for _, items in dup_groups)

    print("=== PlantVillage Manifest Summary ===")
    print(f"Scanned in-scope images: {len(candidates):,}")
    print(f"Usable images written:   {len(manifest_rows):,}")
    print(f"Excluded (augmented):    {len(excluded_augmented):,}")
    print(f"Excluded (decode fail):  {len(excluded_decode):,}")
    if excluded_decode:
        for rel_posix, err in excluded_decode:
            print(f"  WARNING decode failure: {rel_posix} -> {err}")

    print("\nPer-class usable counts:")
    for cls_name in config.CLASSES:
        count = class_counts.get(cls_name, 0)
        warn = "  [WARNING: < 100]" if count < LOW_CLASS_WARN_THRESHOLD else ""
        print(f"  {cls_name}: {count:,}{warn}")

    print(
        f"\nExact duplicate groups: {len(dup_groups)} "
        f"(redundant files={redundant_files}, cross-class groups={cross_class_groups})"
    )
    print(f"Wrote: {manifest_path}")
    print(f"Wrote: {duplicates_path}")

    return manifest_path, duplicates_path


def build_fieldplant_manifest() -> tuple[Path, Path]:
    """Build fp_manifest.csv and fp_excluded.csv for FieldPlant load-time leaf crops."""
    fp_dir = config.FIELDPLANT_TRAIN_DIR
    csv_path = config.FIELDPLANT_ANNOTATIONS_CSV
    if not fp_dir.is_dir():
        raise FileNotFoundError(f"FieldPlant train directory not found: {fp_dir}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"FieldPlant annotations CSV not found: {csv_path}")

    # Load all CSV rows (across all 27 raw classes)
    all_rows: list[dict[str, str]] = []
    image_to_classes: dict[str, set[str]] = defaultdict(set)
    image_to_boxes: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cleaned = {k: (v.strip() if v is not None else "") for k, v in row.items()}
            all_rows.append(cleaned)
            fname = cleaned.get("filename", "")
            cls_raw = cleaned.get("class", "")
            image_to_classes[fname].add(cls_raw)
            image_to_boxes[fname].append(
                (
                    cls_raw,
                    cleaned.get("xmin", ""),
                    cleaned.get("ymin", ""),
                    cleaned.get("xmax", ""),
                    cleaned.get("ymax", ""),
                )
            )

    # Hash every image globally in FieldPlant train/
    image_paths = sorted(
        [p for p in fp_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name,
    )
    hash_to_files: dict[str, list[str]] = defaultdict(list)
    for img_path in tqdm(image_paths, desc="Hashing FieldPlant images", unit="img"):
        hash_to_files[sha256_file(img_path)].append(img_path.name)

    cross_class_dup_files: set[str] = set()
    same_class_dup_files: set[str] = set()
    same_class_diff_box_groups: list[tuple[str, list[str], bool]] = []

    for digest, files in sorted(hash_to_files.items(), key=lambda item: sorted(item[1])[0]):
        if len(files) <= 1:
            continue
        sorted_files = sorted(files)
        class_sets = {tuple(sorted(image_to_classes.get(f, set()))) for f in sorted_files}
        if len(class_sets) > 1:
            cross_class_dup_files.update(sorted_files)
        else:
            # Keep sorted_files[0] as canonical; mark the rest as same_class_duplicate
            same_class_dup_files.update(sorted_files[1:])
            box_sigs = {tuple(sorted(image_to_boxes.get(f, []))) for f in sorted_files}
            if len(box_sigs) > 1:
                in_scope = any(
                    c in config.FP_TO_CLASS for f in sorted_files for c in image_to_classes.get(f, set())
                )
                same_class_diff_box_groups.append((digest, sorted_files, in_scope))

    # Decode-check canonical images that have at least one in-scope annotation row
    candidate_decode_files = sorted(
        {
            r["filename"]
            for r in all_rows
            if r["filename"] not in cross_class_dup_files
            and r["filename"] not in same_class_dup_files
            and r["class"] in config.FP_TO_CLASS
        }
    )
    decode_results: dict[str, tuple[bool, str | None, tuple[int, int] | None]] = {}
    for fname in tqdm(candidate_decode_files, desc="Decoding candidate FieldPlant images", unit="img"):
        img_path = fp_dir / fname
        if not img_path.is_file():
            decode_results[fname] = (False, "File not found on disk", None)
        else:
            decode_results[fname] = can_decode_image(img_path)

    manifest_rows: list[tuple[str, str, str, str, int, int, int, int, int, int]] = []
    excluded_rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
    excluded_reasons: Counter[str] = Counter()
    usable_box_counts: Counter[str] = Counter()
    usable_source_images: dict[str, set[str]] = defaultdict(set)
    dim_mismatches: list[tuple[str, str, str, int, int]] = []

    for r in all_rows:
        fname = r["filename"]
        orig_label = r["class"]
        w_str, h_str = r["width"], r["height"]
        xmin_s, ymin_s, xmax_s, ymax_s = r["xmin"], r["ymin"], r["xmax"], r["ymax"]
        rel_posix = (fp_dir / fname).relative_to(config.PROJECT_ROOT).as_posix()

        if fname in cross_class_dup_files:
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "cross_class_duplicate")
            )
            excluded_reasons["cross_class_duplicate"] += 1
            continue

        if fname in same_class_dup_files:
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "same_class_duplicate")
            )
            excluded_reasons["same_class_duplicate"] += 1
            continue

        if orig_label not in config.FP_TO_CLASS:
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "out_of_scope_class")
            )
            excluded_reasons["out_of_scope_class"] += 1
            continue

        ok, _err, actual_size = decode_results.get(fname, (False, "Decode check missing", None))
        if not ok or actual_size is None:
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "decode_fail")
            )
            excluded_reasons["decode_fail"] += 1
            continue

        actual_w, actual_h = actual_size
        try:
            csv_w = int(float(w_str))
            csv_h = int(float(h_str))
            xmin = int(float(xmin_s))
            ymin = int(float(ymin_s))
            xmax = int(float(xmax_s))
            ymax = int(float(ymax_s))
        except ValueError:
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "invalid_box")
            )
            excluded_reasons["invalid_box"] += 1
            continue

        if csv_w != actual_w or csv_h != actual_h:
            dim_mismatches.append((fname, w_str, h_str, actual_w, actual_h))

        if not (0 <= xmin < xmax <= actual_w and 0 <= ymin < ymax <= actual_h):
            excluded_rows.append(
                (rel_posix, orig_label, fname, xmin_s, ymin_s, xmax_s, ymax_s, w_str, h_str, "invalid_box")
            )
            excluded_reasons["invalid_box"] += 1
            continue

        canonical_class = config.FP_TO_CLASS[orig_label]
        manifest_rows.append(
            (rel_posix, canonical_class, orig_label, fname, xmin, ymin, xmax, ymax, actual_w, actual_h)
        )
        usable_box_counts[canonical_class] += 1
        usable_source_images[canonical_class].add(fname)

    # Sort deterministically before writing
    manifest_rows.sort(key=lambda t: (t[3], t[1], t[4], t[5], t[6], t[7]))
    excluded_rows.sort(key=lambda t: (t[2], t[1], t[9], t[3], t[4], t[5], t[6]))

    assert len(manifest_rows) + len(excluded_rows) == len(all_rows), (
        f"Row count mismatch: {len(manifest_rows)} + {len(excluded_rows)} != {len(all_rows)}"
    )

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fp_manifest_path = config.PROCESSED_DIR / "fp_manifest.csv"
    with fp_manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["path", "class", "original_label", "source_image", "xmin", "ymin", "xmax", "ymax", "width", "height"]
        )
        writer.writerows(manifest_rows)

    fp_excluded_path = config.PROCESSED_DIR / "fp_excluded.csv"
    with fp_excluded_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["path", "original_label", "source_image", "xmin", "ymin", "xmax", "ymax", "width", "height", "reason"]
        )
        writer.writerows(excluded_rows)

    print("=== FieldPlant Manifest Summary ===")
    print(f"Total CSV rows:          {len(all_rows):,}")
    print(f"Usable box rows:         {len(manifest_rows):,}")
    print(f"Excluded box rows:       {len(excluded_rows):,}")
    print(f"Check usable + excluded: {len(manifest_rows) + len(excluded_rows):,} == {len(all_rows):,} (OK)")
    print(f"CSV vs decoded dim mismatches: {len(dim_mismatches)}")
    if dim_mismatches:
        for fname, cw, ch, aw, ah in dim_mismatches[:10]:
            print(f"  DIM MISMATCH: {fname} CSV=({cw}x{ch}) actual=({aw}x{ah})")

    print("\nExcluded counts by reason:")
    for reason, cnt in sorted(excluded_reasons.items()):
        print(f"  {reason}: {cnt:,}")

    print("\nUsable counts per class (boxes | unique source_images):")
    for cls_name in config.CLASSES:
        boxes = usable_box_counts.get(cls_name, 0)
        uniq_imgs = len(usable_source_images.get(cls_name, set()))
        warn = "  [WARNING: < 20]" if (boxes < LOW_FP_CLASS_WARN_THRESHOLD or uniq_imgs < LOW_FP_CLASS_WARN_THRESHOLD) else ""
        print(f"  {cls_name}: {boxes:,} boxes | {uniq_imgs:,} unique images{warn}")

    in_scope_diff_groups = [g for g in same_class_diff_box_groups if g[2]]
    print(
        f"\nSame-class duplicate groups with differing boxes: {len(same_class_diff_box_groups)} "
        f"(in-scope: {len(in_scope_diff_groups)})"
    )
    for digest, files, _ in in_scope_diff_groups:
        details = ", ".join(f"{f} ({len(image_to_boxes.get(f, []))} boxes)" for f in files)
        print(f"  [IN-SCOPE DIFF BOXES] canonical={files[0]} | {details}")

    print(f"Wrote: {fp_manifest_path}")
    print(f"Wrote: {fp_excluded_path}")
    return fp_manifest_path, fp_excluded_path


def main() -> None:
    """Entry point for dataset manifest generation (Stage 2.1 and Stage 2.2)."""
    parser = argparse.ArgumentParser(description="Build PlantVillage and/or FieldPlant manifests.")
    parser.add_argument(
        "--dataset",
        choices=["pv", "fp", "all"],
        default="all",
        help="Which dataset manifest to build (default: all).",
    )
    args = parser.parse_args()

    if args.dataset in ("pv", "all"):
        build_plantvillage_manifest()
    if args.dataset in ("fp", "all"):
        build_fieldplant_manifest()


if __name__ == "__main__":
    main()
