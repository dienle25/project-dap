"""
src/utils.py
Utility helpers: seeding, device detection, logging setup,
qualitative visualisation, and training-curve plots.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Detect and return the best available torch device.

    Returns:
        torch.device: 'cuda', 'mps', or 'cpu'.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] CUDA — {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple MPS")
    else:
        device = torch.device("cpu")
        print("[Device] CPU (training will be slow)")
    return device


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger to write to console and a file.

    Args:
        log_dir:  Directory where ``pipeline.log`` is created.
        level:    Logging level (default: INFO).

    Returns:
        logging.Logger: Configured root logger.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    root_logger.info("Logging initialised → %s", log_file)
    return root_logger


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------

def print_dataset_statistics(csv_path: str | Path) -> None:
    """Print class-level train / test distribution for FETAL PLANES DB.

    Args:
        csv_path: Path to ``FETAL_PLANES_DB_data.csv``.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"[WARNING] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    # Normalise column names (handle whitespace / capitalisation variants)
    df.columns = [c.strip() for c in df.columns]
    plane_col = next((c for c in df.columns if c.lower() == "plane"), None)
    train_col = next((c for c in df.columns if c.lower() == "train"), None)

    if plane_col is None or train_col is None:
        print(f"[WARNING] Expected columns 'Plane' and 'Train' not found. Got: {df.columns.tolist()}")
        return

    print("\n" + "=" * 60)
    print("FETAL PLANES DB — Class Distribution")
    print("=" * 60)
    summary_rows: list[dict[str, Any]] = []
    for cls in sorted(df[plane_col].unique()):
        train_n = int(((df[plane_col] == cls) & (df[train_col] == 1)).sum())
        test_n  = int(((df[plane_col] == cls) & (df[train_col] == 0)).sum())
        total_n = train_n + test_n
        summary_rows.append({"Class": cls, "Train": train_n, "Test": test_n, "Total": total_n})

    summary = pd.DataFrame(summary_rows)
    totals = {"Class": "TOTAL", "Train": summary["Train"].sum(),
              "Test": summary["Test"].sum(), "Total": summary["Total"].sum()}
    summary = pd.concat([summary, pd.DataFrame([totals])], ignore_index=True)
    print(summary.to_string(index=False))
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Qualitative examples figure
# ---------------------------------------------------------------------------

def save_qualitative_examples(
    real_imgs: Sequence[str | Path],
    edge_maps: Sequence[str | Path],
    synthetic_imgs: Sequence[str | Path],
    save_dir: str | Path,
    n_rows: int = 5,
) -> None:
    """Save a side-by-side figure: real | edge | synthetic (×n_rows rows).

    Args:
        real_imgs:      Paths to real Fetal Abdomen images.
        edge_maps:      Paths to corresponding HED edge maps.
        synthetic_imgs: Paths to generated synthetic images.
        save_dir:       Directory to write ``qualitative_examples.png``.
        n_rows:         Number of example rows (default 5).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n = min(n_rows, len(real_imgs), len(edge_maps), len(synthetic_imgs))
    if n == 0:
        print("[WARNING] No images available for qualitative figure.")
        return

    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]

    col_titles = ["Real Image", "HED Edge Map", "Synthetic Image"]
    for col_idx, title in enumerate(col_titles):
        axes[0][col_idx].set_title(title, fontsize=14, fontweight="bold")

    for row_idx in range(n):
        imgs = [real_imgs[row_idx], edge_maps[row_idx], synthetic_imgs[row_idx]]
        for col_idx, img_path in enumerate(imgs):
            try:
                img = Image.open(img_path).convert("L")
                axes[row_idx][col_idx].imshow(img, cmap="gray")
            except Exception as exc:  # noqa: BLE001
                axes[row_idx][col_idx].text(0.5, 0.5, f"Error:\n{exc}",
                                             ha="center", va="center", fontsize=8)
            axes[row_idx][col_idx].axis("off")

    plt.tight_layout()
    out_path = save_dir / "qualitative_examples.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Qualitative examples → {out_path}")


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: Dict[str, Dict[str, List[float]]],
    save_path: str | Path,
) -> None:
    """Plot train / val loss and accuracy curves for all conditions.

    Args:
        history:   Dict mapping condition name → {train_loss, val_loss,
                   train_acc, val_acc} lists.
        save_path: Output PNG file path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    conditions = list(history.keys())
    colours = ["#e74c3c", "#3498db", "#2ecc71"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("ResNet-50 Training Curves", fontsize=16, fontweight="bold")

    for idx, cond in enumerate(conditions):
        colour = colours[idx % len(colours)]
        h = history[cond]
        epochs = range(1, len(h.get("train_loss", [])) + 1)

        axes[0].plot(epochs, h.get("train_loss", []), color=colour,
                     linestyle="-", label=f"{cond} train")
        axes[0].plot(epochs, h.get("val_loss", []), color=colour,
                     linestyle="--", label=f"{cond} val")

        axes[1].plot(epochs, h.get("train_acc", []), color=colour,
                     linestyle="-", label=f"{cond} train")
        axes[1].plot(epochs, h.get("val_acc", []), color=colour,
                     linestyle="--", label=f"{cond} val")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Training curves → {save_path}")
