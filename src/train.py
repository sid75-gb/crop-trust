"""Stage 4.1: EfficientNet-B0 classifier training script (PlantVillage lab_train/lab_val only)."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEBUG_TRAIN_PER_CLASS = 4
DEBUG_VAL_PER_CLASS = 2
DEBUG_EPOCHS = 1
DEBUG_BATCH_SIZE = 7
FORBIDDEN_SPLIT_TOKENS = (
    "fieldplant",
    "lab_test",
    "fp_calib",
    "fp_test",
    "junk_calib",
    "junk_test",
)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split_rows(csv_path: Path) -> list[tuple[str, str]]:
    """Load (relative_path, class_name) rows from lab_train.csv or lab_val.csv."""
    lower_name = csv_path.name.lower()
    if any(tok in lower_name for tok in FORBIDDEN_SPLIT_TOKENS):
        raise ValueError(f"Refusing to load forbidden split file for training: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rel_path = row["path"]
            cls_name = row["class"]
            if "fieldplant" in rel_path.lower():
                raise ValueError(f"Refusing to load FieldPlant image in training: {rel_path}")
            rows.append((rel_path, cls_name))
    return rows


def take_debug_subset(
    rows: list[tuple[str, str]],
    per_class: int,
    seed: int,
) -> list[tuple[str, str]]:
    """Sample a tiny deterministic stratified subset for --debug CPU runs."""
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in rows:
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    subset: list[tuple[str, str]] = []
    for cls_name in config.CLASSES:
        items = sorted(by_class[cls_name], key=lambda x: x[0])
        rng.shuffle(items)
        subset.extend(items[:per_class])
    return subset


class SplitDataset(Dataset[tuple[torch.Tensor, int]]):
    """PlantVillage image dataset backed by a split CSV."""

    def __init__(
        self,
        rows: list[tuple[str, str]],
        data_root: Path,
        classes: list[str],
        transform: transforms.Compose,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rel_path, cls_name = self.rows[idx]
        img_path = self.data_root / rel_path
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb)
        label = self.class_to_idx[cls_name]
        return tensor, label


def build_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training augmentation pipeline and deterministic validation transform."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def build_model(num_classes: int) -> nn.Module:
    """Create pretrained EfficientNet-B0 with a classification head for num_classes."""
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def compute_class_weights(
    train_rows: list[tuple[str, str]],
    classes: list[str],
    device: torch.device,
) -> torch.Tensor:
    """Compute inverse-frequency class weights strictly from lab_train."""
    counts = Counter(cls_name for _, cls_name in train_rows)
    total = len(train_rows)
    num_classes = len(classes)
    weights = []
    for cls_name in classes:
        cnt = counts.get(cls_name, 0)
        if cnt == 0:
            raise ValueError(f"Class {cls_name} has 0 rows in lab_train.")
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    """Run one training epoch and return (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> tuple[float, float, float]:
    """Evaluate model on lab_val and return (avg_loss, accuracy, macro_f1)."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for inputs, targets in tqdm(loader, desc=f"Epoch {epoch} [val]", leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    total = len(all_targets)
    avg_loss = running_loss / max(total, 1)
    acc = sum(p == t for p, t in zip(all_preds, all_targets)) / max(total, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, float(acc), macro_f1


def save_checkpoint(
    out_path: Path,
    model: nn.Module,
    classes: list[str],
    metadata: dict[str, Any],
) -> None:
    """Save checkpoint using only tensors and plain Python primitives (weights_only=True safe)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "classes": [str(c) for c in classes],
        "img_size": int(config.IMG_SIZE),
        "arch": "efficientnet_b0",
        "metadata": metadata,
    }
    torch.save(payload, out_path)


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on PlantVillage lab_train.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10).")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4).")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count (default: 0).")
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="Use inverse-frequency class weights computed strictly from lab_train.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(config.MODELS_DIR / "classifier_lab.pt"),
        help="Output checkpoint path (default: models/classifier_lab.pt).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(config.PROJECT_ROOT),
        help="Root directory prepended to relative paths in split CSVs (default: config.PROJECT_ROOT).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run a tiny 1-epoch CPU subset debug run.",
    )
    return parser.parse_args()


def main() -> None:
    """Run training on lab_train and select best checkpoint by val_macro_f1 on lab_val."""
    args = parse_args()
    set_seed(config.SEED)

    out_path = Path(args.out)
    data_root = Path(args.data_root)
    device = torch.device("cpu" if args.debug else ("cuda" if torch.cuda.is_available() else "cpu"))

    splits_dir = data_root / "data" / "splits" if not (config.SPLITS_DIR / "lab_train.csv").is_file() else config.SPLITS_DIR
    train_rows = load_split_rows(splits_dir / "lab_train.csv")
    val_rows = load_split_rows(splits_dir / "lab_val.csv")

    epochs = args.epochs
    batch_size = args.batch
    if args.debug:
        train_rows = take_debug_subset(train_rows, DEBUG_TRAIN_PER_CLASS, config.SEED)
        val_rows = take_debug_subset(val_rows, DEBUG_VAL_PER_CLASS, config.SEED)
        epochs = DEBUG_EPOCHS
        batch_size = DEBUG_BATCH_SIZE

    print(f"Device: {device} | Debug: {bool(args.debug)}")
    print(f"Train rows: {len(train_rows):,} | Val rows: {len(val_rows):,}")
    print(f"Epochs: {epochs} | Batch: {batch_size} | LR: {args.lr} | Class weights: {bool(args.class_weights)}")

    train_tf, val_tf = build_transforms(config.IMG_SIZE)
    train_ds = SplitDataset(train_rows, data_root, config.CLASSES, train_tf)
    val_ds = SplitDataset(val_rows, data_root, config.CLASSES, val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(len(config.CLASSES)).to(device)
    if args.class_weights:
        weights = compute_class_weights(train_rows, config.CLASSES, device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.REPORTS_DIR / f"train_log_{out_path.stem}.csv"
    log_rows: list[dict[str, Any]] = []

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc, val_macro_f1 = evaluate(model, val_loader, criterion, device, epoch)
        scheduler.step()

        is_best = val_macro_f1 > best_f1
        if is_best:
            best_f1 = val_macro_f1
            metadata = {
                "seed": int(config.SEED),
                "best_epoch": int(epoch),
                "best_val_macro_f1": float(val_macro_f1),
                "val_acc": float(val_acc),
                "val_loss": float(val_loss),
                "train_rows": int(len(train_rows)),
                "val_rows": int(len(val_rows)),
                "epochs": int(epochs),
                "batch": int(batch_size),
                "lr": float(args.lr),
                "class_weights": bool(args.class_weights),
                "debug": bool(args.debug),
            }
            save_checkpoint(out_path, model, config.CLASSES, metadata)

        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc": f"{train_acc:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_acc": f"{val_acc:.6f}",
                "val_macro_f1": f"{val_macro_f1:.6f}",
                "lr": f"{current_lr:.8f}",
                "is_best": bool(is_best),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f} "
            f"{'*BEST*' if is_best else ''}"
        )

    with log_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_macro_f1",
                "lr",
                "is_best",
            ],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"Saved best checkpoint: {out_path} (best val_macro_f1={best_f1:.4f})")
    print(f"Saved training log:    {log_path}")


if __name__ == "__main__":
    main()
