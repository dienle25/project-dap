"""
src/data_loader.py
Dataset classes and DataLoader factory for all three training conditions:
  - baseline   : resize + normalize only
  - trad_aug   : classical augmentation (flip, rotation, jitter)
  - proposed   : trad_aug + 500 LDM synthetic Fetal Abdomen images
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

# Canonical class order (alphabetical, matching paper Table I ordering)
CLASS_NAMES: List[str] = [
    "Fetal Abdomen",
    "Fetal Brain",
    "Fetal Femur",
    "Fetal Thorax",
    "Maternal Cervix",
    "Other",
]

LABEL_MAP: Dict[str, int] = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}

# ImageNet normalisation constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Dataset implementations
# ---------------------------------------------------------------------------

class FetalPlanesDataset(Dataset):
    """Dataset for FETAL PLANES DB.

    Args:
        csv_path:   Path to ``FETAL_PLANES_DB_data.csv``.
        images_dir: Directory containing all PNG images.
        split:      ``"train"`` or ``"test"``.
        transform:  torchvision transform pipeline (optional).
    """

    def __init__(
        self,
        csv_path: str | Path,
        images_dir: str | Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir)
        self.transform = transform

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]

        # Resolve column names robustly
        plane_col = self._find_col(df, "plane")
        train_col = self._find_col(df, "train")
        name_col  = self._find_col(df, "image_name")

        flag = 1 if split == "train" else 0
        df = df[df[train_col] == flag].reset_index(drop=True)

        # Keep only rows whose class is in our canonical list
        df = df[df[plane_col].isin(CLASS_NAMES)].reset_index(drop=True)

        self.image_names: List[str] = df[name_col].tolist()
        self.labels: List[int] = [LABEL_MAP[c] for c in df[plane_col]]

        logger.info(
            "FetalPlanesDataset | split=%s | %d images", split, len(self.image_names)
        )

    # ------------------------------------------------------------------
    def _find_col(self, df: pd.DataFrame, target: str) -> str:
        """Case-insensitive column lookup."""
        for col in df.columns:
            if col.strip().lower() == target.lower():
                return col
        raise KeyError(f"Column '{target}' not found. Available: {df.columns.tolist()}")

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.images_dir / f"{self.image_names[idx]}.png"
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as exc:
            logger.warning("Cannot load %s: %s — returning zeros", img_path, exc)
            img = Image.new("RGB", (224, 224), color=0)

        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class SyntheticDataset(Dataset):
    """Dataset of LDM-generated synthetic Fetal Abdomen images.

    Args:
        synthetic_dir: Directory containing PNG synthetic images.
        transform:     torchvision transform pipeline (optional).
    """

    def __init__(
        self,
        synthetic_dir: str | Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.synthetic_dir = Path(synthetic_dir)
        self.transform = transform
        self.label = LABEL_MAP["Fetal Abdomen"]

        self.image_paths: List[Path] = sorted(self.synthetic_dir.glob("*.png"))
        if not self.image_paths:
            logger.warning("SyntheticDataset: no PNG files found in %s", synthetic_dir)
        else:
            logger.info("SyntheticDataset: %d images from %s", len(self.image_paths), synthetic_dir)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        try:
            img = Image.open(self.image_paths[idx]).convert("RGB")
        except Exception as exc:
            logger.warning("Cannot load %s: %s — returning zeros", self.image_paths[idx], exc)
            img = Image.new("RGB", (224, 224), color=0)

        if self.transform is not None:
            img = self.transform(img)
        return img, self.label


# ---------------------------------------------------------------------------
# Transform factories
# ---------------------------------------------------------------------------

def _base_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _aug_transform(image_size: int, flip_prob: float, rotation: int, brightness: float) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=flip_prob),
        transforms.RandomRotation(degrees=rotation),
        transforms.ColorJitter(brightness=brightness),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    config: object,
    condition: str,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build DataLoaders for one of three experimental conditions.

    Args:
        config:    Config namespace (from ``src.config.load_config``).
        condition: One of ``"baseline"``, ``"trad_aug"``, or ``"proposed"``.

    Returns:
        Tuple of (train_loader, test_loader, class_names).

    Raises:
        ValueError: If *condition* is not recognised.
    """
    if condition not in ("baseline", "trad_aug", "proposed"):
        raise ValueError(f"Unknown condition '{condition}'. Choose from baseline/trad_aug/proposed.")

    img_size   = config.classifier.image_size
    flip_prob  = config.augmentation.flip_prob
    rotation   = config.augmentation.rotation_degrees
    brightness = config.augmentation.brightness_jitter
    batch_size = config.classifier.batch_size
    num_workers = config.classifier.num_workers

    test_transform  = _base_transform(img_size)
    train_transform = (
        _base_transform(img_size)
        if condition == "baseline"
        else _aug_transform(img_size, flip_prob, rotation, brightness)
    )

    train_dataset: Dataset = FetalPlanesDataset(
        csv_path=config.paths.csv_path,
        images_dir=config.paths.images_dir,
        split="train",
        transform=train_transform,
    )
    test_dataset: Dataset = FetalPlanesDataset(
        csv_path=config.paths.csv_path,
        images_dir=config.paths.images_dir,
        split="test",
        transform=test_transform,
    )

    if condition == "proposed":
        synthetic_dataset = SyntheticDataset(
            synthetic_dir=config.paths.synthetic_dir,
            transform=train_transform,
        )
        if len(synthetic_dataset) > 0:
            train_dataset = ConcatDataset([train_dataset, synthetic_dataset])
            logger.info(
                "Proposed: added %d synthetic images → total train=%d",
                len(synthetic_dataset), len(train_dataset),
            )
        else:
            logger.warning("No synthetic images found; falling back to trad_aug only.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    logger.info(
        "DataLoaders ready | condition=%s | train_batches=%d | test_batches=%d",
        condition, len(train_loader), len(test_loader),
    )
    return train_loader, test_loader, CLASS_NAMES
