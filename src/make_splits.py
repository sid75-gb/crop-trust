"""Stage 2.3: Leak-free, group-aware split generation for PlantVillage and FieldPlant."""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

LAB_SPLIT_FILES = {
    "train": "lab_train.csv",
    "val": "lab_val.csv",
    "test": "lab_test.csv",
}
FP_SPLIT_FILES = {
    "fp_calib_quality": "fp_calib_quality.csv",
    "fp_calib_temp": "fp_calib_temp.csv",
    "fp_calib_conf": "fp_calib_conf.csv",
    "fp_test": "fp_test.csv",
}
SMALL_CALIB_WARN_BOXES = 200
SMALL_CLASS_WARN_COUNT = 10


def allocate_group_counts(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """Allocate n groups across splits using largest-remainder rounding."""
    if n < 0:
        raise ValueError(f"Group count cannot be negative: {n}")

    raw = {name: n * ratio for name, ratio in ratios.items()}
    counts = {name: int(val) for name, val in raw.items()}
    remainder = n - sum(counts.values())

    # Distribute remaining groups to splits with largest fractional parts
    by_frac = sorted(ratios.keys(), key=lambda k: (-(raw[k] - counts[k]), k))
    for name in by_frac[:remainder]:
        counts[name] += 1

    # Ensure at least 1 group per positive-ratio split when n is large enough
    positive_splits = [name for name, r in ratios.items() if r > 0]
    if n >= len(positive_splits):
        for name in positive_splits:
            if counts[name] == 0:
                donor = max(
                    (k for k in positive_splits if counts[k] > 1),
                    key=lambda k: counts[k],
                )
                counts[donor] -= 1
                counts[name] += 1

    assert sum(counts.values()) == n
    return counts


def stratified_group_split(
    groups: list[tuple[str, str]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, set[str]]:
    """Split (group_id, strata_label) pairs deterministically while keeping groups intact."""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for gid, label in groups:
        by_stratum[label].append(gid)

    rng = random.Random(seed)
    assigned: dict[str, set[str]] = {name: set() for name in ratios}

    for label in sorted(by_stratum.keys()):
        gids = sorted(by_stratum[label])
        rng.shuffle(gids)
        alloc = allocate_group_counts(len(gids), ratios)
        cursor = 0
        for split_name in ratios:
            k = alloc[split_name]
            assigned[split_name].update(gids[cursor : cursor + k])
            cursor += k
        assert cursor == len(gids)

    return assigned


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Write rows to CSV with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read CSV header and rows."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def build_lab_splits(
    lab_manifest_path: Path,
    lab_dup_path: Path,
    splits_dir: Path,
) -> dict[str, set[str]]:
    """Create duplicate-group-aware stratified PlantVillage splits."""
    fieldnames, rows = read_csv(lab_manifest_path)
    _, dup_rows = read_csv(lab_dup_path)

    path_to_group: dict[str, str] = {}
    group_to_classes: dict[str, set[str]] = defaultdict(set)
    for dr in dup_rows:
        gid = dr["group_id"]
        rel_path = dr["path"]
        cls_name = dr["class"]
        path_to_group[rel_path] = gid
        group_to_classes[gid].add(cls_name)

    for gid, clss in group_to_classes.items():
        assert len(clss) == 1, f"Cross-class PlantVillage duplicate group detected: {gid} -> {clss}"

    # Assign singleton group for non-duplicate images
    group_label_map: dict[str, str] = {}
    row_groups: list[tuple[str, dict[str, str]]] = []
    for r in rows:
        rel_path = r["path"]
        cls_name = r["class"]
        gid = path_to_group.get(rel_path, f"pv_single::{rel_path}")
        if gid in group_label_map:
            assert group_label_map[gid] == cls_name
        else:
            group_label_map[gid] = cls_name
        row_groups.append((gid, r))

    print("=== PlantVillage Split Summary ===")
    print("Note: No external PlantVillage leaf_grouping metadata file is present under data/raw/plantvillage/; grouping uses exact SHA-256 duplicates from lab_duplicates.csv.")
    print(f"Input rows: {len(rows):,} | Unique groups: {len(group_label_map):,} (duplicate groups: {len(group_to_classes)})")

    assigned_groups = stratified_group_split(
        list(group_label_map.items()), config.LAB_SPLIT_RATIOS, config.SEED
    )

    split_rows: dict[str, list[dict[str, str]]] = {k: [] for k in config.LAB_SPLIT_RATIOS}
    group_to_split: dict[str, str] = {}
    for split_name, gids in assigned_groups.items():
        for gid in gids:
            assert gid not in group_to_split, f"Duplicate group {gid} assigned to multiple splits!"
            group_to_split[gid] = split_name

    for gid, r in row_groups:
        split_rows[group_to_split[gid]].append(r)

    split_paths: dict[str, set[str]] = {}
    total_written = 0
    for split_name, fname in LAB_SPLIT_FILES.items():
        out_rows = sorted(split_rows[split_name], key=lambda r: r["path"])
        out_path = splits_dir / fname
        write_csv(out_path, fieldnames, out_rows)
        total_written += len(out_rows)

        paths = {r["path"] for r in out_rows}
        split_paths[fname] = paths
        assert all("fieldplant" not in p.lower() for p in paths), f"FieldPlant row leaked into {fname}!"

        cls_counts = Counter(r["class"] for r in out_rows)
        print(f"\n  {fname}: {len(out_rows):,} rows")
        for cls_name in config.CLASSES:
            cnt = cls_counts.get(cls_name, 0)
            assert cnt >= 1, f"Class {cls_name} has 0 rows in {fname}!"
            print(f"    {cls_name}: {cnt:,}")

    assert total_written == len(rows), f"Lab row conservation failed: {total_written} != {len(rows)}"

    # Verify zero group and path overlap across lab_* splits
    lab_keys = list(config.LAB_SPLIT_RATIOS.keys())
    for i in range(len(lab_keys)):
        for j in range(i + 1, len(lab_keys)):
            a, b = lab_keys[i], lab_keys[j]
            assert not (assigned_groups[a] & assigned_groups[b]), f"Group overlap: {a} & {b}"
            fa, fb = LAB_SPLIT_FILES[a], LAB_SPLIT_FILES[b]
            assert not (split_paths[fa] & split_paths[fb]), f"Path overlap: {fa} & {fb}"

    return split_paths


def build_fp_splits(
    fp_manifest_path: Path,
    splits_dir: Path,
) -> dict[str, set[str]]:
    """Create source_image-disjoint 4-way stratified FieldPlant splits."""
    fieldnames, rows = read_csv(fp_manifest_path)

    src_to_classes: dict[str, set[str]] = defaultdict(set)
    class_to_sources: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        src = r["source_image"]
        cls_name = r["class"]
        src_to_classes[src].add(cls_name)
        class_to_sources[cls_name].add(src)

    multi_class_sources = [s for s, clss in src_to_classes.items() if len(clss) > 1]
    class_order = {c: idx for idx, c in enumerate(config.CLASSES)}

    # Stratify each source_image by its rarest in-scope class
    groups: list[tuple[str, str]] = []
    for src in sorted(src_to_classes.keys()):
        rarest_cls = min(
            src_to_classes[src],
            key=lambda c: (len(class_to_sources[c]), class_order.get(c, 999)),
        )
        groups.append((src, rarest_cls))

    print("\n=== FieldPlant Split Summary ===")
    print(
        f"Input box rows: {len(rows):,} | Unique source_images: {len(src_to_classes):,} | "
        f"Multi-class in-scope source_images: {len(multi_class_sources):,}"
    )

    assigned_sources = stratified_group_split(groups, config.FP_SPLIT_RATIOS, config.SEED)
    source_to_split: dict[str, str] = {}
    for split_name, srcs in assigned_sources.items():
        for src in srcs:
            assert src not in source_to_split, f"source_image {src} assigned to multiple splits!"
            source_to_split[src] = split_name

    split_rows: dict[str, list[dict[str, str]]] = {k: [] for k in config.FP_SPLIT_RATIOS}
    for r in rows:
        split_rows[source_to_split[r["source_image"]]].append(r)

    split_paths: dict[str, set[str]] = {}
    total_written = 0
    for split_name, fname in FP_SPLIT_FILES.items():
        out_rows = sorted(
            split_rows[split_name],
            key=lambda r: (
                r["source_image"],
                r["class"],
                int(r["xmin"]),
                int(r["ymin"]),
                int(r["xmax"]),
                int(r["ymax"]),
            ),
        )
        out_path = splits_dir / fname
        write_csv(out_path, fieldnames, out_rows)
        total_written += len(out_rows)

        split_paths[fname] = {r["path"] for r in out_rows}
        uniq_srcs = {r["source_image"] for r in out_rows}
        cls_boxes = Counter(r["class"] for r in out_rows)
        cls_srcs: dict[str, set[str]] = defaultdict(set)
        for r in out_rows:
            cls_srcs[r["class"]].add(r["source_image"])

        calib_warn = ""
        if split_name.startswith("fp_calib_") and len(out_rows) < SMALL_CALIB_WARN_BOXES:
            calib_warn = f"  [WARNING: < {SMALL_CALIB_WARN_BOXES} boxes — exploratory only]"
        print(f"\n  {fname}: {len(out_rows):,} boxes | {len(uniq_srcs):,} unique source_images{calib_warn}")
        for cls_name in config.CLASSES:
            b = cls_boxes.get(cls_name, 0)
            s = len(cls_srcs.get(cls_name, set()))
            assert b >= 1, f"Class {cls_name} has 0 rows in {fname}!"
            warn = ""
            if b < SMALL_CLASS_WARN_COUNT or s < SMALL_CLASS_WARN_COUNT:
                warn = f"  [WARNING: < {SMALL_CLASS_WARN_COUNT}]"
            print(f"    {cls_name}: {b:,} boxes | {s:,} unique source_images{warn}")

    assert total_written == len(rows), f"FieldPlant row conservation failed: {total_written} != {len(rows)}"

    # Verify zero source_image and path overlap across fp_* splits
    fp_keys = list(config.FP_SPLIT_RATIOS.keys())
    for i in range(len(fp_keys)):
        for j in range(i + 1, len(fp_keys)):
            a, b = fp_keys[i], fp_keys[j]
            assert not (assigned_sources[a] & assigned_sources[b]), f"source_image overlap: {a} & {b}"
            fa, fb = FP_SPLIT_FILES[a], FP_SPLIT_FILES[b]
            assert not (split_paths[fa] & split_paths[fb]), f"Path overlap: {fa} & {fb}"

    return split_paths


def main() -> None:
    """Build all 7 split CSVs and verify cross-split disjointness and class coverage."""
    lab_manifest = config.PROCESSED_DIR / "lab_manifest.csv"
    lab_dups = config.PROCESSED_DIR / "lab_duplicates.csv"
    fp_manifest = config.PROCESSED_DIR / "fp_manifest.csv"

    lab_paths = build_lab_splits(lab_manifest, lab_dups, config.SPLITS_DIR)
    fp_paths = build_fp_splits(fp_manifest, config.SPLITS_DIR)

    # Assert zero path overlap across ALL 7 split CSVs combined
    all_split_paths = {**lab_paths, **fp_paths}
    all_names = sorted(all_split_paths.keys())
    for i in range(len(all_names)):
        for j in range(i + 1, len(all_names)):
            a, b = all_names[i], all_names[j]
            overlap = all_split_paths[a] & all_split_paths[b]
            assert not overlap, f"Cross-split path overlap between {a} and {b}: {len(overlap)} paths"

    print("\n=== Final Verification ===")
    print("All assertions PASSED:")
    print("  - Zero path overlap across all 7 split CSVs combined")
    print("  - Zero duplicate-group overlap across lab_* splits")
    print("  - Zero source_image overlap across fp_* splits")
    print("  - Exact row conservation (lab and fp)")
    print("  - Zero FieldPlant rows in lab_* splits")
    print("  - Every class in config.CLASSES has >= 1 row in every split")
    print(f"Wrote 7 CSVs to: {config.SPLITS_DIR}")


if __name__ == "__main__":
    main()
