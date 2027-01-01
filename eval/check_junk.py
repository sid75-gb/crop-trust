"""Stage 3.3: Verify physical junk counts, file existence, and strict split separation."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

ALLOWED_JUNK_TYPES = {"blur", "dark", "nonleaf", "unsupported_crop"}
FP_DERIVED_TYPES = {"blur", "dark"}


def read_junk_csv(path: Path) -> list[dict[str, str]]:
    """Read a junk split CSV with columns path, junk_type, source."""
    if not path.is_file():
        raise FileNotFoundError(f"Junk split CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    return rows


def read_source_images_only(path: Path) -> set[str]:
    """Read ONLY the source_image column from a FieldPlant split CSV.

    Never reads or inspects class or original_label (preserves fp_test lock).
    """
    if not path.is_file():
        raise FileNotFoundError(f"FieldPlant split CSV not found: {path}")
    sources: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sources.add(row["source_image"])
    return sources


def main() -> None:
    """Validate junk_calib.csv and junk_test.csv counts, integrity, and disjointness."""
    calib_rows = read_junk_csv(config.SPLITS_DIR / "junk_calib.csv")
    test_rows = read_junk_csv(config.SPLITS_DIR / "junk_test.csv")

    fp_q_sources = read_source_images_only(config.SPLITS_DIR / "fp_calib_quality.csv")
    fp_t_sources = read_source_images_only(config.SPLITS_DIR / "fp_calib_temp.csv")
    fp_c_sources = read_source_images_only(config.SPLITS_DIR / "fp_calib_conf.csv")
    fp_test_sources = read_source_images_only(config.SPLITS_DIR / "fp_test.csv")
    fp_all_calib_sources = fp_q_sources | fp_t_sources | fp_c_sources

    print("=== Junk Set Counts ===")
    for label, rows in [("junk_calib", calib_rows), ("junk_test", test_rows)]:
        counts = Counter(r["junk_type"] for r in rows)
        print(f"\n{label}: {len(rows)} total")
        for jt in sorted(ALLOWED_JUNK_TYPES):
            print(f"  {jt}: {counts.get(jt, 0)}")

    # 1. Allowed junk types only
    calib_types = {r["junk_type"] for r in calib_rows}
    test_types = {r["junk_type"] for r in test_rows}
    assert calib_types <= ALLOWED_JUNK_TYPES, f"Disallowed types in junk_calib: {calib_types - ALLOWED_JUNK_TYPES}"
    assert test_types <= ALLOWED_JUNK_TYPES, f"Disallowed types in junk_test: {test_types - ALLOWED_JUNK_TYPES}"

    # 2. Every path exists on disk and zero path overlap across junk CSVs
    calib_paths = {r["path"] for r in calib_rows}
    test_paths = {r["path"] for r in test_rows}
    missing_calib = [p for p in sorted(calib_paths) if not (config.PROJECT_ROOT / p).is_file()]
    missing_test = [p for p in sorted(test_paths) if not (config.PROJECT_ROOT / p).is_file()]
    assert not missing_calib, f"Missing junk_calib files: {missing_calib[:5]}"
    assert not missing_test, f"Missing junk_test files: {missing_test[:5]}"
    assert not (calib_paths & test_paths), f"Path overlap between junk_calib and junk_test: {calib_paths & test_paths}"

    # 3. Zero source overlap between junk_calib and junk_test
    calib_sources = {r["source"] for r in calib_rows}
    test_sources = {r["source"] for r in test_rows}
    source_overlap = calib_sources & test_sources
    assert not source_overlap, f"Source overlap between junk_calib and junk_test: {source_overlap}"

    # 4. junk_test sources disjoint from all fp_calib_* splits; blur/dark subset of fp_test
    leak_test_to_calib = test_sources & fp_all_calib_sources
    assert not leak_test_to_calib, f"junk_test source leaked into fp_calib_*: {leak_test_to_calib}"
    test_fp_derived = {r["source"] for r in test_rows if r["junk_type"] in FP_DERIVED_TYPES}
    assert test_fp_derived <= fp_test_sources, (
        f"junk_test blur/dark sources not in fp_test: {test_fp_derived - fp_test_sources}"
    )

    # 5. junk_calib sources disjoint from fp_test; blur/dark subset of fp_calib_quality
    leak_calib_to_test = calib_sources & fp_test_sources
    assert not leak_calib_to_test, f"junk_calib source leaked into fp_test: {leak_calib_to_test}"
    calib_fp_derived = {r["source"] for r in calib_rows if r["junk_type"] in FP_DERIVED_TYPES}
    assert calib_fp_derived <= fp_q_sources, (
        f"junk_calib blur/dark sources not in fp_calib_quality: {calib_fp_derived - fp_q_sources}"
    )

    # 6. No unsupported_crop source comes from a Corn or Tomato PlantVillage folder
    for label, rows in [("junk_calib", calib_rows), ("junk_test", test_rows)]:
        for r in rows:
            if r["junk_type"] == "unsupported_crop":
                folder_name = Path(r["source"]).parent.name.lower()
                assert not folder_name.startswith("corn") and not folder_name.startswith("tomato"), (
                    f"In-scope crop found in {label} unsupported_crop: {r['source']}"
                )

    print("\n=== Junk Checker Result ===")
    print("All assertions PASSED:")
    print("  - Only allowed physical junk types present (blur, dark, nonleaf, unsupported_crop)")
    print("  - All generated junk files exist on disk with zero path overlap")
    print("  - Zero source overlap between junk_calib and junk_test")
    print("  - Zero junk_test source in fp_calib_quality, fp_calib_temp, or fp_calib_conf")
    print("  - All junk_test blur/dark sources are a subset of fp_test source_images")
    print("  - Zero junk_calib source in fp_test")
    print("  - All junk_calib blur/dark sources are a subset of fp_calib_quality source_images")
    print("  - Zero Corn or Tomato sources in unsupported_crop")


if __name__ == "__main__":
    main()
