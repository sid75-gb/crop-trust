"""Stage 2.1-2.2: Dataset manifest preparation (PlantVillage and FieldPlant)."""

from __future__ import annotations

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


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file by streaming bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def can_decode_image(path: Path) -> tuple[bool, str | None]:
    """Verify and fully decode an image with Pillow without modifying it."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True, None
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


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

        ok, err = can_decode_image(img_path)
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


def main() -> None:
    """Entry point for dataset manifest generation (Stage 2.1; extended in Stage 2.2)."""
    build_plantvillage_manifest()


if __name__ == "__main__":
    main()
