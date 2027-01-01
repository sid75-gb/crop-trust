"""Stage 4.3: Offline-safe EfficientNet-B0 inference wrapper (single, crop, and batch)."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def get_eval_transform(img_size: int = config.IMG_SIZE) -> transforms.Compose:
    """Return deterministic eval transform matching src/train.py validation preprocessing."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_classifier(
    model_path: Path | str,
    device: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained EfficientNet-B0 checkpoint offline-safely with weights_only=True."""
    ckpt_path = Path(model_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    torch_device = _resolve_device(device)
    ckpt: dict[str, Any] = torch.load(
        ckpt_path, map_location=torch_device, weights_only=True
    )

    classes = list(ckpt["classes"])
    if classes != config.CLASSES:
        raise ValueError(
            f"Checkpoint classes {classes} do not match config.CLASSES {config.CLASSES}."
        )

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(torch_device)
    model.eval()
    return model, ckpt


def load_and_preprocess(
    image_or_path: Path | str | Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
    img_size: int = config.IMG_SIZE,
) -> torch.Tensor:
    """Load image (or PIL Image), convert to RGB, optionally crop bbox, and apply eval transform."""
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

    tf = get_eval_transform(img_size)
    return tf(img)


def _format_logits_result(
    logits_1d: torch.Tensor,
    classes: list[str],
    temperature: float,
) -> dict[str, Any]:
    scaled = logits_1d / temperature
    probs_tensor = F.softmax(scaled, dim=0)
    probs_list = probs_tensor.cpu().tolist()
    logits_list = logits_1d.cpu().tolist()
    pred_idx = int(torch.argmax(probs_tensor).item())
    return {
        "predicted_class": classes[pred_idx],
        "confidence": float(probs_list[pred_idx]),
        "probs": {cls_name: float(p) for cls_name, p in zip(classes, probs_list)},
        "logits": [float(v) for v in logits_list],
        "classes": list(classes),
        "temperature": float(temperature),
    }


def predict_image(
    model: nn.Module,
    ckpt: dict[str, Any],
    image_or_path: Path | str | Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
    temperature: float = 1.0,
    device: str | None = None,
) -> dict[str, Any]:
    """Run deterministic single-image (or bounding-box crop) inference."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    torch_device = (
        _resolve_device(device)
        if device is not None
        else next(model.parameters()).device
    )
    img_size = int(ckpt.get("img_size", config.IMG_SIZE))
    classes = list(ckpt["classes"])

    tensor = load_and_preprocess(image_or_path, bbox=bbox, img_size=img_size)
    batch = tensor.unsqueeze(0).to(torch_device)

    model.eval()
    with torch.inference_mode():
        logits = model(batch)[0]

    return _format_logits_result(logits, classes, temperature)


def predict_batch(
    model: nn.Module,
    ckpt: dict[str, Any],
    items: list[tuple[Path | str | Image.Image, tuple[int, int, int, int] | None]],
    batch_size: int = 32,
    temperature: float = 1.0,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run batched inference over (image_or_path, bbox) pairs."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if not items:
        return []

    torch_device = (
        _resolve_device(device)
        if device is not None
        else next(model.parameters()).device
    )
    img_size = int(ckpt.get("img_size", config.IMG_SIZE))
    classes = list(ckpt["classes"])

    results: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            tensors = [
                load_and_preprocess(img_or_path, bbox=bbox, img_size=img_size)
                for img_or_path, bbox in chunk
            ]
            batch = torch.stack(tensors, dim=0).to(torch_device)
            logits_batch = model(batch)
            for i in range(logits_batch.size(0)):
                results.append(
                    _format_logits_result(logits_batch[i], classes, temperature)
                )
    return results


def _run_smoke_test(model_path: Path) -> None:
    """Smoke-test on 7 deterministic images (1 per class) from data/splits/lab_val.csv ONLY."""
    val_csv = config.SPLITS_DIR / "lab_val.csv"
    if not val_csv.is_file():
        raise FileNotFoundError(f"Validation split CSV not found: {val_csv}")

    picked: dict[str, str] = {}
    with val_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cls_name = row["class"]
            if cls_name not in picked:
                picked[cls_name] = row["path"]
            if len(picked) == len(config.CLASSES):
                break

    model, ckpt = load_classifier(model_path, device="cpu")
    print(f"Loaded checkpoint: {model_path} | classes={len(ckpt['classes'])} | device=cpu")
    if "metadata" in ckpt:
        print(f"Metadata: {ckpt['metadata']}")

    correct = 0
    total_ms = 0.0
    for cls_name in config.CLASSES:
        rel_path = picked[cls_name]
        full_path = config.PROJECT_ROOT / rel_path
        t0 = time.perf_counter()
        res = predict_image(model, ckpt, full_path, temperature=1.0, device="cpu")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms

        prob_sum = sum(res["probs"].values())
        assert abs(prob_sum - 1.0) < 1e-5, f"Probabilities do not sum to 1: {prob_sum}"
        assert len(res["logits"]) == len(config.CLASSES)

        is_ok = res["predicted_class"] == cls_name
        if is_ok:
            correct += 1
        status = "OK" if is_ok else "MISS"
        print(
            f"  [{status}] true={cls_name:<31} pred={res['predicted_class']:<31} "
            f"conf={res['confidence']:.4f} sum={prob_sum:.6f} logits={len(res['logits'])} "
            f"({elapsed_ms:.1f} ms)"
        )

    n = len(config.CLASSES)
    print(f"\nSmoke-test accuracy: {correct}/{n} ({correct / n:.2%}) | Avg CPU latency: {total_ms / n:.1f} ms/img")


def main() -> None:
    """CLI entrypoint for single-image inference or lab_val smoke test."""
    parser = argparse.ArgumentParser(description="LeafSure AI EfficientNet-B0 inference wrapper.")
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODELS_DIR / "classifier_lab.pt"),
        help="Path to trained checkpoint (default: models/classifier_lab.pt).",
    )
    parser.add_argument("--image", type=str, default=None, help="Optional single image path.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run smoke test on 7 deterministic lab_val images (1 per class).",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if args.smoke_test:
        _run_smoke_test(model_path)
    elif args.image:
        model, ckpt = load_classifier(model_path)
        res = predict_image(model, ckpt, args.image)
        print(res)
    else:
        parser.error("Provide --smoke-test or --image <path>.")


if __name__ == "__main__":
    main()
