"""
src/hed_extraction.py
Extract HED (Holistically-nested Edge Detection) edge maps for every
training image of class "Fetal Abdomen" and save them to data/edge_maps/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


def extract_all_hed_edges(config: object) -> List[Path]:
    """Extract HED edge maps for all Fetal Abdomen training images.

    Saves each edge map as a 512×512 grayscale PNG under
    ``config.paths.edge_maps_dir``.  Skips images whose edge map already
    exists (resume-friendly).

    Args:
        config: Configuration namespace from ``src.config.load_config``.

    Returns:
        List[Path]: Paths of all saved (or already existing) edge maps.
    """
    # Lazy import to avoid loading models at import time
    try:
        from controlnet_aux import HEDdetector
    except ImportError as exc:
        raise ImportError(
            "controlnet-aux is required: pip install controlnet-aux>=0.0.7"
        ) from exc

    edge_dir = Path(config.paths.edge_maps_dir)
    edge_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(config.paths.images_dir)

    # ------------------------------------------------------------------ #
    # Load CSV and filter Fetal Abdomen train images
    # ------------------------------------------------------------------ #
    csv_path = Path(config.paths.csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    plane_col = _find_col(df, "plane")
    train_col = _find_col(df, "train")
    name_col  = _find_col(df, "image_name")

    abdomen_df = df[
        (df[plane_col] == "Fetal Abdomen") & (df[train_col] == 1)
    ].reset_index(drop=True)

    total = len(abdomen_df)
    logger.info("HED extraction: %d Fetal Abdomen training images found.", total)

    # ------------------------------------------------------------------ #
    # Load HED detector (downloads weights on first run)
    # ------------------------------------------------------------------ #
    logger.info("Loading HED detector …")
    hed = HEDdetector.from_pretrained("lllyasviel/Annotators")

    target_size = config.ldm.image_size  # 512

    saved_paths: List[Path] = []
    n_skipped = 0
    n_errors = 0

    for _, row in tqdm(abdomen_df.iterrows(), total=total, desc="HED extraction"):
        img_name: str = str(row[name_col]).strip()
        src_path = images_dir / f"{img_name}.png"
        dst_path = edge_dir / f"{img_name}.png"

        # Resume: skip if edge map already exists
        if dst_path.exists():
            saved_paths.append(dst_path)
            n_skipped += 1
            continue

        # Load source image
        try:
            img = Image.open(src_path).convert("RGB").resize(
                (target_size, target_size), Image.LANCZOS
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot load %s: %s — skipping.", src_path, exc)
            n_errors += 1
            continue

        # Run HED detector
        try:
            edge_img = hed(img)  # returns PIL Image (RGB or L)
            if not isinstance(edge_img, Image.Image):
                edge_img = Image.fromarray(edge_img)
            edge_img = edge_img.convert("L").resize(
                (target_size, target_size), Image.LANCZOS
            )
            edge_img.save(dst_path)
            saved_paths.append(dst_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HED failed for %s: %s — skipping.", img_name, exc)
            n_errors += 1

    logger.info(
        "HED extraction complete: %d saved, %d skipped (cached), %d errors.",
        len(saved_paths) - n_skipped, n_skipped, n_errors,
    )
    return saved_paths


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_col(df: pd.DataFrame, target: str) -> str:
    """Case-insensitive column lookup."""
    for col in df.columns:
        if col.strip().lower() == target.lower():
            return col
    raise KeyError(f"Column '{target}' not found. Available: {df.columns.tolist()}")
