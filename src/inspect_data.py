"""Stage 1.6: Read-only dataset inspection script for PlantVillage and FieldPlant."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PV_ROOT = PROJECT_ROOT / "data" / "raw" / "plantvillage" / "color"
FP_ROOT = PROJECT_ROOT / "data" / "raw" / "fieldplant"
FP_TRAIN_DIR = FP_ROOT / "train"
FP_ANNOTATIONS_CSV = FP_TRAIN_DIR / "_annotations.csv"
REPORT_PATH = PROJECT_ROOT / "eval" / "reports" / "data_inspection.md"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
AUGMENTED_SUFFIXES = ["_flipTB", "_flipLR", "_90deg", "_180deg"]
EXPECTED_PV_IMAGES = 54_305
EXPECTED_FP_IMAGES = 5_156
REQUIRED_CSV_COLUMNS = [
    "filename",
    "width",
    "height",
    "class",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute exact SHA-256 hex digest by streaming file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def check_image_decode(
    path: Path,
) -> tuple[bool, str | None, tuple[int, int] | None, str | None]:
    """Verify and fully decode an image with Pillow without modifying it."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            size = img.size
            mode = img.mode
        return True, None, size, mode
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        return False, f"{type(exc).__name__}: {exc}", None, None


def find_duplicate_groups(hash_to_paths: dict[str, list[str]]) -> list[list[str]]:
    """Return sorted duplicate groups (2+ files sharing the same SHA-256 hash)."""
    groups = [sorted(paths) for paths in hash_to_paths.values() if len(paths) > 1]
    groups.sort(key=lambda g: g[0])
    return groups


def inspect_plantvillage(pv_root: Path) -> dict[str, Any]:
    """Run read-only inspection on PlantVillage color/."""
    if not pv_root.exists():
        raise FileNotFoundError(f"PlantVillage directory not found: {pv_root}")

    category_dirs = sorted([d for d in pv_root.iterdir() if d.is_dir()])
    category_counts: dict[str, int] = {}
    non_image_files: list[dict[str, Any]] = []
    image_items: list[tuple[str, Path]] = []

    for c_dir in category_dirs:
        c_images = 0
        for p in sorted(c_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in IMAGE_EXTS:
                c_images += 1
                image_items.append((c_dir.name, p))
            else:
                non_image_files.append(
                    {
                        "path": str(p.relative_to(pv_root)),
                        "size_bytes": p.stat().st_size,
                    }
                )
        category_counts[c_dir.name] = c_images

    # Also check any stray files directly under pv_root
    top_level_files = [
        {"path": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(pv_root.iterdir())
        if p.is_file()
    ]

    decode_failures: list[dict[str, str]] = []
    ext_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    res_counts: Counter[tuple[int, int]] = Counter()
    aug_matches: list[str] = []
    hash_to_paths: dict[str, list[str]] = defaultdict(list)
    path_to_class: dict[str, str] = {}

    for cat_name, img_path in tqdm(image_items, desc="Inspecting PlantVillage", unit="img"):
        rel_path = str(img_path.relative_to(pv_root)).replace("\\", "/")
        path_to_class[rel_path] = cat_name
        ext_counts[img_path.suffix.lower()] += 1

        if any(sfx in img_path.name for sfx in AUGMENTED_SUFFIXES):
            aug_matches.append(rel_path)

        ok, err, size, mode = check_image_decode(img_path)
        if not ok:
            decode_failures.append({"path": rel_path, "error": err or "Unknown error"})
        else:
            if size is not None:
                res_counts[size] += 1
            if mode is not None:
                mode_counts[mode] += 1

        file_hash = sha256_file(img_path)
        hash_to_paths[file_hash].append(rel_path)

    dup_groups = find_duplicate_groups(hash_to_paths)
    cross_class_dup_groups = [
        g for g in dup_groups if len({path_to_class[p] for p in g}) > 1
    ]
    redundant_files = sum(len(g) - 1 for g in dup_groups)

    return {
        "root": str(pv_root),
        "category_count": len(category_dirs),
        "category_counts": category_counts,
        "total_images": len(image_items),
        "expected_images": EXPECTED_PV_IMAGES,
        "non_image_files": non_image_files,
        "top_level_files": top_level_files,
        "ext_counts": dict(ext_counts),
        "mode_counts": dict(mode_counts),
        "res_counts": res_counts.most_common(10),
        "unique_resolutions": len(res_counts),
        "augmented_matches": aug_matches,
        "decode_failures": decode_failures,
        "dup_groups": dup_groups,
        "cross_class_dup_groups": cross_class_dup_groups,
        "redundant_files": redundant_files,
        "path_to_class": path_to_class,
    }


def parse_fieldplant_annotations(
    csv_path: Path, disk_images: set[str]
) -> dict[str, Any]:
    """Parse FieldPlant _annotations.csv and report full annotation diagnostics."""
    if not csv_path.exists():
        return {"exists": False, "error": f"Annotation CSV not found: {csv_path}"}

    total_rows = 0
    malformed_rows: list[dict[str, Any]] = []
    invalid_box_rows: list[dict[str, Any]] = []
    box_counts: Counter[str] = Counter()
    image_to_classes: dict[str, set[str]] = defaultdict(set)
    image_to_box_count: Counter[str] = Counter()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in header]
        if missing_cols:
            return {
                "exists": True,
                "header": header,
                "error": f"Missing required CSV columns: {missing_cols}",
            }

        for line_no, row in enumerate(reader, start=2):
            total_rows += 1
            if any(row.get(c) is None or str(row.get(c)).strip() == "" for c in REQUIRED_CSV_COLUMNS):
                malformed_rows.append({"line": line_no, "reason": "Missing/empty required field", "row": dict(row)})
                continue

            fname = row["filename"].strip()
            cls_name = row["class"].strip()

            try:
                width = int(float(row["width"]))
                height = int(float(row["height"]))
                xmin = int(float(row["xmin"]))
                ymin = int(float(row["ymin"]))
                xmax = int(float(row["xmax"]))
                ymax = int(float(row["ymax"]))
            except ValueError as exc:
                malformed_rows.append({"line": line_no, "reason": f"Non-numeric field: {exc}", "row": dict(row)})
                continue

            box_issues: list[str] = []
            if width <= 0 or height <= 0:
                box_issues.append(f"non-positive dims ({width}x{height})")
            if xmin >= xmax or ymin >= ymax:
                box_issues.append(f"degenerate box ({xmin},{ymin},{xmax},{ymax})")
            if xmin < 0 or ymin < 0 or xmax > width or ymax > height:
                box_issues.append(f"out-of-bounds box ({xmin},{ymin},{xmax},{ymax}) for {width}x{height}")
            if box_issues:
                invalid_box_rows.append(
                    {
                        "line": line_no,
                        "filename": fname,
                        "class": cls_name,
                        "reason": "; ".join(box_issues),
                    }
                )

            box_counts[cls_name] += 1
            image_to_classes[fname].add(cls_name)
            image_to_box_count[fname] += 1

    csv_filenames = set(image_to_classes.keys())
    orphan_annotations = sorted(csv_filenames - disk_images)
    unannotated_images = sorted(disk_images - csv_filenames)

    # Compute per-class unique image and single-class image counts (on-disk images)
    unique_images_per_class: Counter[str] = Counter()
    single_class_images_per_class: Counter[str] = Counter()
    images_with_0_classes = len(unannotated_images)
    images_with_1_class = 0
    images_with_multi_classes = 0
    multi_class_samples: list[dict[str, Any]] = []

    for fname in sorted(disk_images):
        classes = image_to_classes.get(fname, set())
        if not classes:
            continue
        for c in classes:
            unique_images_per_class[c] += 1
        if len(classes) == 1:
            images_with_1_class += 1
            only_cls = next(iter(classes))
            single_class_images_per_class[only_cls] += 1
        else:
            images_with_multi_classes += 1
            if len(multi_class_samples) < 15:
                multi_class_samples.append(
                    {
                        "filename": fname,
                        "classes": sorted(classes),
                        "boxes": image_to_box_count[fname],
                    }
                )

    per_class_table = []
    for cls_name in sorted(box_counts.keys()):
        per_class_table.append(
            {
                "class": cls_name,
                "box_count": box_counts[cls_name],
                "unique_images": unique_images_per_class[cls_name],
                "single_class_images": single_class_images_per_class[cls_name],
            }
        )

    return {
        "exists": True,
        "header": header,
        "total_rows": total_rows,
        "class_count": len(box_counts),
        "per_class_table": per_class_table,
        "malformed_rows": malformed_rows,
        "invalid_box_rows": invalid_box_rows,
        "orphan_annotations": orphan_annotations,
        "unannotated_images": unannotated_images,
        "images_with_0_classes": images_with_0_classes,
        "images_with_1_class": images_with_1_class,
        "images_with_multi_classes": images_with_multi_classes,
        "multi_class_samples": multi_class_samples,
        "image_to_classes": {k: sorted(v) for k, v in image_to_classes.items()},
    }


def inspect_fieldplant(fp_root: Path, fp_train_dir: Path, csv_path: Path) -> dict[str, Any]:
    """Run read-only inspection on FieldPlant train/ and _annotations.csv."""
    if not fp_train_dir.exists():
        raise FileNotFoundError(f"FieldPlant train directory not found: {fp_train_dir}")

    non_image_files: list[dict[str, Any]] = []
    for p in sorted(fp_root.rglob("*")):
        if p.is_file() and p.suffix.lower() not in IMAGE_EXTS:
            non_image_files.append(
                {
                    "path": str(p.relative_to(fp_root)).replace("\\", "/"),
                    "size_bytes": p.stat().st_size,
                }
            )

    image_paths = sorted(
        [p for p in fp_train_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    disk_images = {p.name for p in image_paths}

    decode_failures: list[dict[str, str]] = []
    ext_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    res_counts: Counter[tuple[int, int]] = Counter()
    hash_to_paths: dict[str, list[str]] = defaultdict(list)

    for img_path in tqdm(image_paths, desc="Inspecting FieldPlant", unit="img"):
        ext_counts[img_path.suffix.lower()] += 1
        ok, err, size, mode = check_image_decode(img_path)
        if not ok:
            decode_failures.append({"path": img_path.name, "error": err or "Unknown error"})
        else:
            if size is not None:
                res_counts[size] += 1
            if mode is not None:
                mode_counts[mode] += 1

        file_hash = sha256_file(img_path)
        hash_to_paths[file_hash].append(img_path.name)

    ann = parse_fieldplant_annotations(csv_path, disk_images)
    dup_groups = find_duplicate_groups(hash_to_paths)
    redundant_files = sum(len(g) - 1 for g in dup_groups)

    img_to_classes = ann.get("image_to_classes", {})
    cross_class_dup_groups = [
        g
        for g in dup_groups
        if len({tuple(img_to_classes.get(p, [])) for p in g}) > 1
    ]

    return {
        "root": str(fp_root),
        "train_dir": str(fp_train_dir),
        "total_images": len(image_paths),
        "expected_images": EXPECTED_FP_IMAGES,
        "non_image_files": non_image_files,
        "ext_counts": dict(ext_counts),
        "mode_counts": dict(mode_counts),
        "res_counts": res_counts.most_common(10),
        "unique_resolutions": len(res_counts),
        "decode_failures": decode_failures,
        "dup_groups": dup_groups,
        "cross_class_dup_groups": cross_class_dup_groups,
        "redundant_files": redundant_files,
        "annotations": ann,
    }


def format_duplicate_section(
    dup_groups: list[list[str]],
    cross_class_groups: list[list[str]],
    redundant_files: int,
    label_fn: Any,
) -> list[str]:
    """Format duplicate summary obeying display cap (all if <=50, else first 20) + all cross-class."""
    lines = [
        f"- **Duplicate groups:** {len(dup_groups)}",
        f"- **Total redundant files:** {redundant_files}",
        f"- **Cross-class duplicate groups:** {len(cross_class_groups)}",
    ]

    if not dup_groups:
        lines.append("- No exact SHA-256 duplicates found.")
        return lines

    if len(dup_groups) <= 50:
        lines.append("")
        lines.append(f"**All {len(dup_groups)} duplicate groups:**")
        for idx, g in enumerate(dup_groups, start=1):
            lines.append(f"  {idx}. " + " | ".join(f"`{p}`" for p in g))
    else:
        lines.append("")
        lines.append(f"**First 20 sample duplicate groups (of {len(dup_groups)}):**")
        for idx, g in enumerate(dup_groups[:20], start=1):
            lines.append(f"  {idx}. " + " | ".join(f"`{p}`" for p in g))

    if cross_class_groups:
        lines.append("")
        lines.append(f"**All {len(cross_class_groups)} cross-class duplicate groups:**")
        for idx, g in enumerate(cross_class_groups, start=1):
            labeled = [f"`{p}` ({label_fn(p)})" for p in g]
            lines.append(f"  {idx}. " + " | ".join(labeled))

    return lines


def format_report(pv: dict[str, Any], fp: dict[str, Any]) -> str:
    """Build Markdown report for eval/reports/data_inspection.md."""
    pv_diff = pv["total_images"] - pv["expected_images"]
    fp_diff = fp["total_images"] - fp["expected_images"]
    ann = fp["annotations"]

    lines: list[str] = [
        "# Dataset Inspection Report (Stage 1.6 — Read-Only)",
        "",
        "Generated by `src/inspect_data.py`. Zero dataset files were edited, moved, or deleted.",
        "",
        "---",
        "",
        "## 1. Summary Totals vs Expected",
        "",
        "| Dataset | Path | Total Images | Expected | Difference | Decode Failures | Exact Dup Groups |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| PlantVillage | `data/raw/plantvillage/color/` | {pv['total_images']:,} | {pv['expected_images']:,} | {pv_diff:+,} | {len(pv['decode_failures'])} | {len(pv['dup_groups'])} |",
        f"| FieldPlant | `data/raw/fieldplant/train/` | {fp['total_images']:,} | {fp['expected_images']:,} | {fp_diff:+,} | {len(fp['decode_failures'])} | {len(fp['dup_groups'])} |",
        "",
        "---",
        "",
        "## 2. PlantVillage (`data/raw/plantvillage/color/`)",
        "",
        f"- **Category folders:** {pv['category_count']}",
        f"- **Total image files:** {pv['total_images']:,} (expected {pv['expected_images']:,}, diff {pv_diff:+,})",
        f"- **Non-image files inside category folders:** {len(pv['non_image_files'])}",
        f"- **Top-level files under `color/`:** {len(pv['top_level_files'])}",
        f"- **Extensions:** {pv['ext_counts']}",
        f"- **Image modes:** {pv['mode_counts']}",
        f"- **Unique resolutions:** {pv['unique_resolutions']} (top: {pv['res_counts'][:5]})",
        f"- **Augmented suffix matches (`_flipTB`, `_flipLR`, `_90deg`, `_180deg`):** {len(pv['augmented_matches'])}",
        "",
    ]

    if pv["non_image_files"]:
        lines.append("**Non-image files inside PlantVillage category folders:**")
        for item in pv["non_image_files"][:20]:
            lines.append(f"- `{item['path']}` ({item['size_bytes']:,} bytes)")
        lines.append("")

    if pv["augmented_matches"]:
        lines.append("**Sample augmented-suffix filenames:**")
        for name in pv["augmented_matches"][:20]:
            lines.append(f"- `{name}`")
        lines.append("")

    lines.append("### 2.1 PlantVillage Decode Failures")
    lines.append("")
    if not pv["decode_failures"]:
        lines.append("None (all images passed Pillow `verify()` + `load()`).")
    else:
        for fail in pv["decode_failures"]:
            lines.append(f"- `{fail['path']}` — {fail['error']}")
    lines.append("")

    lines.append("### 2.2 PlantVillage Exact Duplicates (SHA-256)")
    lines.append("")
    lines.extend(
        format_duplicate_section(
            pv["dup_groups"],
            pv["cross_class_dup_groups"],
            pv["redundant_files"],
            lambda p: pv["path_to_class"].get(p, "unknown"),
        )
    )
    lines.append("")

    lines.append("### 2.3 PlantVillage Per-Category Counts")
    lines.append("")
    lines.append("| Category | Images |")
    lines.append("|---|---:|")
    for cat, cnt in pv["category_counts"].items():
        lines.append(f"| `{cat}` | {cnt:,} |")
    lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. FieldPlant (`data/raw/fieldplant/`)",
            "",
            f"- **Total image files in `train/`:** {fp['total_images']:,} (expected {fp['expected_images']:,}, diff {fp_diff:+,})",
            f"- **Extensions:** {fp['ext_counts']}",
            f"- **Image modes:** {fp['mode_counts']}",
            f"- **Unique resolutions:** {fp['unique_resolutions']} (top: {fp['res_counts'][:5]})",
            "",
            "### 3.1 Non-Image Files in `data/raw/fieldplant/`",
            "",
            "| Path | Size (bytes) |",
            "|---|---:|",
        ]
    )
    for nf in fp["non_image_files"]:
        lines.append(f"| `{nf['path']}` | {nf['size_bytes']:,} |")
    lines.append("")

    lines.append("### 3.2 FieldPlant Decode Failures")
    lines.append("")
    if not fp["decode_failures"]:
        lines.append("None (all images passed Pillow `verify()` + `load()`).")
    else:
        for fail in fp["decode_failures"]:
            lines.append(f"- `{fail['path']}` — {fail['error']}")
    lines.append("")

    lines.append("### 3.3 FieldPlant Exact Duplicates (SHA-256)")
    lines.append("")
    img_to_classes = ann.get("image_to_classes", {})
    lines.extend(
        format_duplicate_section(
            fp["dup_groups"],
            fp["cross_class_dup_groups"],
            fp["redundant_files"],
            lambda p: ", ".join(img_to_classes.get(p, [])) or "unannotated",
        )
    )
    lines.append("")

    lines.append("### 3.4 FieldPlant Annotations (`train/_annotations.csv`)")
    lines.append("")
    if not ann.get("exists") or "error" in ann:
        lines.append(f"ERROR: {ann.get('error', 'Unable to parse CSV.')}")
    else:
        lines.extend(
            [
                f"- **CSV header:** `{', '.join(ann['header'])}`",
                f"- **Total annotation rows:** {ann['total_rows']:,}",
                f"- **Distinct classes found:** {ann['class_count']}",
                f"- **Malformed / missing-field rows:** {len(ann['malformed_rows'])}",
                f"- **Invalid / out-of-bounds box rows:** {len(ann['invalid_box_rows'])}",
                f"- **Orphan annotations (in CSV, missing from `train/`):** {len(ann['orphan_annotations'])}",
                f"- **Unannotated images (in `train/`, missing from CSV):** {len(ann['unannotated_images'])}",
                f"- **On-disk images with 0 classes:** {ann['images_with_0_classes']:,}",
                f"- **On-disk images with exactly 1 distinct class:** {ann['images_with_1_class']:,}",
                f"- **On-disk images with multiple distinct classes:** {ann['images_with_multi_classes']:,}",
                "",
                "#### FieldPlant Per-Class Breakdown",
                "",
                "| Class | Box Count | Unique Images | Single-Class Images |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in ann["per_class_table"]:
            lines.append(
                f"| `{row['class']}` | {row['box_count']:,} | {row['unique_images']:,} | {row['single_class_images']:,} |"
            )

        if ann["malformed_rows"]:
            lines.append("")
            lines.append("#### Sample Malformed Rows (first 20)")
            for item in ann["malformed_rows"][:20]:
                lines.append(f"- Line {item['line']}: {item['reason']}")

        if ann["invalid_box_rows"]:
            lines.append("")
            lines.append(f"#### Invalid / Out-of-Bounds Box Rows (total {len(ann['invalid_box_rows'])}, first 20)")
            for item in ann["invalid_box_rows"][:20]:
                lines.append(
                    f"- Line {item['line']} (`{item['filename']}`, `{item['class']}`): {item['reason']}"
                )

        if ann["orphan_annotations"]:
            lines.append("")
            lines.append(f"#### Orphan Annotations (total {len(ann['orphan_annotations'])}, first 20)")
            for fname in ann["orphan_annotations"][:20]:
                lines.append(f"- `{fname}`")

        if ann["unannotated_images"]:
            lines.append("")
            lines.append(f"#### Unannotated Images (total {len(ann['unannotated_images'])}, first 20)")
            for fname in ann["unannotated_images"][:20]:
                lines.append(f"- `{fname}`")

        if ann["multi_class_samples"]:
            lines.append("")
            lines.append("#### Sample Multi-Class Images (first 15)")
            for item in ann["multi_class_samples"]:
                lines.append(
                    f"- `{item['filename']}` — {item['boxes']} boxes, classes: `{', '.join(item['classes'])}`"
                )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Run read-only dataset inspection and write eval/reports/data_inspection.md."""
    pv_stats = inspect_plantvillage(PV_ROOT)
    fp_stats = inspect_fieldplant(FP_ROOT, FP_TRAIN_DIR, FP_ANNOTATIONS_CSV)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = format_report(pv_stats, fp_stats)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    ann = fp_stats["annotations"]
    print(f"Report written to: {REPORT_PATH}")
    print(
        f"PlantVillage: {pv_stats['total_images']:,} images (expected {pv_stats['expected_images']:,}), "
        f"decode failures={len(pv_stats['decode_failures'])}, "
        f"dup groups={len(pv_stats['dup_groups'])} (redundant={pv_stats['redundant_files']}, cross-class={len(pv_stats['cross_class_dup_groups'])}), "
        f"aug suffixes={len(pv_stats['augmented_matches'])}"
    )
    print(
        f"FieldPlant: {fp_stats['total_images']:,} images (expected {fp_stats['expected_images']:,}), "
        f"decode failures={len(fp_stats['decode_failures'])}, "
        f"dup groups={len(fp_stats['dup_groups'])} (redundant={fp_stats['redundant_files']}, cross-class={len(fp_stats['cross_class_dup_groups'])})"
    )
    if ann.get("exists") and "error" not in ann:
        print(
            f"FieldPlant CSV: {ann['total_rows']:,} rows, {ann['class_count']} classes, "
            f"0-class={ann['images_with_0_classes']}, 1-class={ann['images_with_1_class']}, "
            f"multi-class={ann['images_with_multi_classes']}, "
            f"orphans={len(ann['orphan_annotations'])}, unannotated={len(ann['unannotated_images'])}, "
            f"malformed={len(ann['malformed_rows'])}, invalid_boxes={len(ann['invalid_box_rows'])}"
        )


if __name__ == "__main__":
    main()
