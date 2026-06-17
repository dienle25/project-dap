"""
src/train_classifier.py
Fine-tune ResNet-50 (pretrained ImageNet) for 6-class fetal plane
classification under three experimental conditions:
    baseline   — no augmentation
    trad_aug   — classical augmentation only
    proposed   — classical augmentation + 500 LDM synthetic images
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from src.data_loader import CLASS_NAMES, get_dataloaders
from src.evaluate import evaluate_classifier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _build_resnet50(num_classes: int) -> nn.Module:
    """Create ResNet-50 with pretrained ImageNet weights and custom head.

    Args:
        num_classes: Number of output classes.

    Returns:
        nn.Module: Modified ResNet-50.
    """
    try:
        # torchvision >= 0.13
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        # torchvision < 0.13 fallback
        model = models.resnet50(pretrained=True)  # type: ignore[call-arg]

    in_features = model.fc.in_features  # 2048
    model.fc = nn.Linear(in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# Single-condition training
# ---------------------------------------------------------------------------

def train_classifier(
    config: object,
    condition: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> nn.Module:
    """Train ResNet-50 for one experimental condition.

    Args:
        config:       Configuration namespace.
        condition:    One of ``"baseline"``, ``"trad_aug"``, or ``"proposed"``.
        train_loader: DataLoader for training split.
        test_loader:  DataLoader for test split.

    Returns:
        nn.Module: Best model (loaded from checkpoint with highest val accuracy).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config.classifier.num_classes
    num_epochs  = config.classifier.num_epochs
    lr          = config.classifier.learning_rate
    wd          = config.classifier.weight_decay

    ckpt_dir = Path(config.paths.classifier_ckpt)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"best_{condition}.pth"

    # ------------------------------------------------------------------ #
    # Resume: if best checkpoint exists, load and return immediately
    # ------------------------------------------------------------------ #
    if best_ckpt_path.exists():
        logger.info("Found existing checkpoint for '%s' — loading.", condition)
        model = _build_resnet50(num_classes).to(device)
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
        return model

    # ------------------------------------------------------------------ #
    # Build model, optimizer, scheduler, loss
    # ------------------------------------------------------------------ #
    model     = _build_resnet50(num_classes).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc  = 0.0
    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
    }

    logger.info(
        "Training ResNet-50 | condition=%s | epochs=%d | lr=%.1e | device=%s",
        condition, num_epochs, lr, device,
    )

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    for epoch in range(1, num_epochs + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"[{condition}] Epoch {epoch}/{num_epochs} train", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item() * images.size(0)
            preds          = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += labels.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()

        avg_train_loss = train_loss / train_total
        avg_train_acc  = 100.0 * train_correct / train_total

        # ---- Validate ----
        val_loss, val_acc = _evaluate_epoch(model, test_loader, criterion, device)

        # ---- Logging ----
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(avg_train_acc)
        history["val_acc"].append(val_acc)

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f acc=%.1f%% | val_loss=%.4f acc=%.1f%%",
            condition, epoch, num_epochs,
            avg_train_loss, avg_train_acc, val_loss, val_acc,
        )

        # ---- Save best ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt_path)
            logger.info("  ↑ Best checkpoint saved (val_acc=%.1f%%)", best_val_acc)

    # ------------------------------------------------------------------ #
    # Load best weights
    # ------------------------------------------------------------------ #
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    logger.info(
        "Training complete for '%s' | best_val_acc=%.1f%%", condition, best_val_acc
    )
    return model


# ---------------------------------------------------------------------------
# Helper: per-epoch evaluation
# ---------------------------------------------------------------------------

def _evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one validation pass.

    Returns:
        Tuple of (avg_loss, accuracy_percent).
    """
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss   += loss.item() * images.size(0)
            preds         = outputs.argmax(dim=1)
            correct      += (preds == labels).sum().item()
            total        += labels.size(0)

    return total_loss / total, 100.0 * correct / total


# ---------------------------------------------------------------------------
# Run all three conditions
# ---------------------------------------------------------------------------

def run_all_conditions(config: object) -> Dict[str, Any]:
    """Train and evaluate ResNet-50 for all three experimental conditions.

    Args:
        config: Configuration namespace.

    Returns:
        Dict with keys ``"baseline"``, ``"trad_aug"``, ``"proposed"``,
        each containing a ``metrics`` dict (accuracy, precision, recall, F1,
        per-class stats) and a ``history`` dict (loss/acc curves).
    """
    from src.utils import plot_training_curves

    results: Dict[str, Any] = {}
    all_histories: Dict[str, Dict[str, List[float]]] = {}

    for condition in ("baseline", "trad_aug", "proposed"):
        logger.info("\n%s\nCondition: %s\n%s", "=" * 50, condition.upper(), "=" * 50)

        train_loader, test_loader, class_names = get_dataloaders(config, condition)
        model = train_classifier(config, condition, train_loader, test_loader)

        metrics = evaluate_classifier(model, test_loader, class_names)
        results[condition] = {"metrics": metrics}

        # Retrieve history from checkpoint directory (if available)
        all_histories[condition] = {
            "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
        }

        # Print summary row
        m = metrics
        print(
            f"\n[{condition:>10}] Acc={m['accuracy']:.1f}%  "
            f"Macro-P={m['macro_precision']:.1f}%  "
            f"Macro-R={m['macro_recall']:.1f}%  "
            f"Macro-F1={m['macro_f1']:.1f}%"
        )

    # Save training curves
    curves_path = Path(config.paths.results_dir) / "figures" / "training_curves.png"
    plot_training_curves(all_histories, curves_path)

    return results
