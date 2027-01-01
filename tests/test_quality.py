"""Stage 6.3: Unit tests for locked config quality thresholds and src/quality.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from src.quality import check_quality


def _make_sharp_image(size: int = 256, mean_level: int = 128) -> Image.Image:
    """Create a deterministic high-frequency checkerboard RGB image centered at mean_level."""
    yy, xx = np.indices((size, size))
    pattern = ((yy // 4 + xx // 4) % 2) * 2 - 1  # -1 or +1
    arr = np.clip(mean_level + pattern * 40, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_locked_config_thresholds() -> None:
    assert config.QUALITY_BLUR_MIN == 48.03
    assert config.QUALITY_BRIGHTNESS_MIN == 44.0
    assert config.QUALITY_BRIGHTNESS_MAX == 220.0
    assert config.QUALITY_MIN_RESOLUTION == 128


def test_sharp_image_passes_pil_and_file(tmp_path: Path) -> None:
    img = _make_sharp_image(size=256, mean_level=128)
    res_pil = check_quality(img)
    assert res_pil["ok"] is True
    assert res_pil["reasons"] == []
    assert res_pil["message_en"] == ""

    file_path = tmp_path / "sharp.png"
    img.save(file_path)
    res_file = check_quality(file_path)
    assert res_file["ok"] is True
    assert res_file["reasons"] == []
    assert res_file["message_en"] == ""


def test_blurry_image_flagged() -> None:
    # Uniform mid-gray image has zero Laplacian variance
    arr = np.full((256, 256, 3), 128, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    res = check_quality(img)
    assert res["ok"] is False
    assert "blur" in res["reasons"]
    assert res["message_en"] != ""


def test_dark_image_flagged() -> None:
    img = _make_sharp_image(size=256, mean_level=20)
    res = check_quality(img)
    assert res["ok"] is False
    assert "too_dark" in res["reasons"]
    assert res["message_en"] != ""


def test_bright_image_flagged() -> None:
    img = _make_sharp_image(size=256, mean_level=240)
    res = check_quality(img)
    assert res["ok"] is False
    assert "too_bright" in res["reasons"]
    assert res["message_en"] != ""


def test_low_resolution_image_flagged() -> None:
    img = _make_sharp_image(size=96, mean_level=128)
    res = check_quality(img)
    assert res["ok"] is False
    assert "low_resolution" in res["reasons"]
    assert res["message_en"] != ""


def test_bbox_crop_and_invalid_bbox() -> None:
    img = _make_sharp_image(size=300, mean_level=128)
    res = check_quality(img, bbox=(20, 30, 220, 190))
    assert res["metrics"]["width"] == 200
    assert res["metrics"]["height"] == 160
    assert res["metrics"]["min_dim"] == 160

    with pytest.raises(ValueError):
        check_quality(img, bbox=(0, 0, 350, 200))

    with pytest.raises(ValueError):
        check_quality(img, bbox=(100, 100, 100, 200))


def test_rgba_image_converts_cleanly() -> None:
    rgb = _make_sharp_image(size=256, mean_level=128)
    rgba = rgb.convert("RGBA")
    res = check_quality(rgba)
    assert res["ok"] is True
    assert res["reasons"] == []


@pytest.mark.parametrize(
    "attr",
    [
        "QUALITY_BLUR_MIN",
        "QUALITY_BRIGHTNESS_MIN",
        "QUALITY_BRIGHTNESS_MAX",
        "QUALITY_MIN_RESOLUTION",
    ],
)
def test_missing_threshold_raises_value_error(
    monkeypatch: pytest.MonkeyPatch, attr: str
) -> None:
    monkeypatch.setattr(config, attr, None)
    img = _make_sharp_image(size=256, mean_level=128)
    with pytest.raises(ValueError):
        check_quality(img)
