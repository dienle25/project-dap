"""
src/generate_synthetic.py
Generate 500 synthetic Fetal Abdomen images using the fine-tuned
LDM + ControlNet pipeline with a per-image SSIM quality gate (≥ 0.70).
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_synthetic_images(
    config: object,
    real_images_dir: str | Path,
) -> List[Path]:
    """Generate synthetic Fetal Abdomen images with SSIM quality gate.

    Algorithm:
        1. Load fine-tuned ControlNet + SD v1.5 pipeline.
        2. For each candidate:
           a. Pick a random HED edge map from training set.
           b. Run inference (50 steps, guidance=7.5).
           c. Compute SSIM vs. a random real Fetal Abdomen image.
           d. Accept if SSIM ≥ threshold; discard otherwise.
        3. Repeat until ``target_count`` accepted images collected.

    Args:
        config:          Configuration namespace.
        real_images_dir: Directory containing all real PNG images.

    Returns:
        List[Path]: Paths of all accepted synthetic images.
    """
    try:
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
        from diffusers.utils import load_image
    except ImportError as exc:
        raise ImportError("diffusers>=0.21.0 is required.") from exc

    real_images_dir = Path(real_images_dir)
    edge_dir        = Path(config.paths.edge_maps_dir)
    out_dir         = Path(config.paths.synthetic_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Check for existing synthetic images (resume support)
    # ------------------------------------------------------------------ #
    existing = sorted(out_dir.glob("synthetic_*.png"))
    target_count = config.generation.target_count
    if len(existing) >= target_count:
        logger.info(
            "Found %d existing synthetic images (target=%d) — skipping generation.",
            len(existing), target_count,
        )
        return existing

    start_count = len(existing)
    logger.info(
        "Resuming generation: %d/%d already done.", start_count, target_count
    )

    # ------------------------------------------------------------------ #
    # Collect edge maps and real images
    # ------------------------------------------------------------------ #
    edge_paths = sorted(edge_dir.glob("*.png"))
    if not edge_paths:
        raise RuntimeError(
            f"No HED edge maps found in {edge_dir}. Run HED extraction first."
        )

    real_abdomen_paths = _load_real_abdomen_paths(config, real_images_dir)
    if not real_abdomen_paths:
        raise RuntimeError("No real Fetal Abdomen images found for SSIM comparison.")

    logger.info(
        "Edge maps: %d | Real Fetal Abdomen images: %d",
        len(edge_paths), len(real_abdomen_paths),
    )

    # ------------------------------------------------------------------ #
    # Load pipeline
    # ------------------------------------------------------------------ #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controlnet_dir = Path(config.paths.controlnet_ckpt)

    logger.info("Loading ControlNet from %s …", controlnet_dir)
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    if not (controlnet_dir / "config.json").exists():
        # Fall back to pretrained HED ControlNet if checkpoint not found
        logger.warning(
            "Fine-tuned checkpoint not found at %s. "
            "Falling back to lllyasviel/sd-controlnet-hed.",
            controlnet_dir,
        )
        cn_path = "lllyasviel/sd-controlnet-hed"
    else:
        cn_path = str(controlnet_dir)

    controlnet = ControlNetModel.from_pretrained(cn_path, torch_dtype=torch_dtype)

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        config.ldm.base_model,
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        logger.info("xformers memory-efficient attention enabled.")
    except Exception:
        logger.info("xformers not available — using default attention.")

    # ------------------------------------------------------------------ #
    # Generation loop
    # ------------------------------------------------------------------ #
    prompt          = config.generation.prompt
    neg_prompt      = config.generation.negative_prompt
    num_steps       = config.generation.num_inference_steps
    guidance        = config.generation.guidance_scale
    ssim_threshold  = config.generation.ssim_threshold

    accepted_paths: List[Path] = list(existing)
    attempts = 0
    max_attempts = target_count * 20  # safety cap

    pbar = tqdm(total=target_count - start_count, desc="Generating synthetic images", unit="img")

    while len(accepted_paths) < target_count and attempts < max_attempts:
        attempts += 1

        # Pick random edge map
        edge_path = random.choice(edge_paths)
        try:
            edge_img = Image.open(edge_path).convert("RGB")
        except Exception as exc:
            logger.debug("Cannot open edge map %s: %s", edge_path, exc)
            continue

        # Generate
        try:
            with torch.inference_mode():
                result = pipe(
                    prompt,
                    negative_prompt=neg_prompt,
                    image=edge_img,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance,
                ).images[0]
        except Exception as exc:
            logger.warning("Generation failed (attempt %d): %s", attempts, exc)
            continue

        # SSIM quality gate
        real_ref_path = random.choice(real_abdomen_paths)
        cur_ssim = _compute_ssim(result, real_ref_path)

        if cur_ssim >= ssim_threshold:
            count = len(accepted_paths)
            save_path = out_dir / f"synthetic_{count:04d}.png"
            result.save(save_path)
            accepted_paths.append(save_path)
            pbar.update(1)
            pbar.set_postfix({"SSIM": f"{cur_ssim:.3f}", "attempts": attempts})
            logger.debug(
                "Accepted %d/%d | SSIM=%.3f | edge=%s",
                len(accepted_paths), target_count, cur_ssim, edge_path.name,
            )
        else:
            logger.debug(
                "Rejected (SSIM=%.3f < %.2f) | attempt %d",
                cur_ssim, ssim_threshold, attempts,
            )

    pbar.close()

    if len(accepted_paths) < target_count:
        logger.warning(
            "Only %d/%d images accepted after %d attempts. "
            "Consider lowering ssim_threshold or increasing max_attempts.",
            len(accepted_paths), target_count, attempts,
        )
    else:
        logger.info(
            "Generation complete: %d images saved → %s (total attempts: %d)",
            len(accepted_paths), out_dir, attempts,
        )

    return accepted_paths


# ---------------------------------------------------------------------------
# SSIM utilities
# ---------------------------------------------------------------------------

def compute_ssim_batch(
    synthetic_imgs: List[Image.Image],
    real_imgs: List[Image.Image],
    win_size: int = 11,
) -> float:
    """Compute mean SSIM between two lists of PIL Images.

    Args:
        synthetic_imgs: List of synthetic PIL Images.
        real_imgs:      List of real PIL Images (same length or sampled).
        win_size:       Sliding window size for SSIM (default 11).

    Returns:
        float: Mean SSIM value.
    """
    scores: List[float] = []
    n = min(len(synthetic_imgs), len(real_imgs))
    for i in range(n):
        score = _compute_ssim_arrays(
            np.array(synthetic_imgs[i].convert("L").resize((224, 224))),
            np.array(real_imgs[i].convert("L").resize((224, 224))),
            win_size=win_size,
        )
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_ssim(synthetic_img: Image.Image, real_path: Path, target_size: int = 224) -> float:
    """Compute SSIM between one synthetic image and one real image file."""
    try:
        real_img = Image.open(real_path).convert("L").resize((target_size, target_size))
        syn_img  = synthetic_img.convert("L").resize((target_size, target_size))
        return _compute_ssim_arrays(np.array(syn_img), np.array(real_img))
    except Exception as exc:
        logger.debug("SSIM computation failed: %s", exc)
        return 0.0


def _compute_ssim_arrays(
    a: np.ndarray,
    b: np.ndarray,
    win_size: int = 11,
) -> float:
    """Low-level SSIM on two grayscale uint8 numpy arrays."""
    # Ensure odd win_size ≤ min image dimension
    min_dim = min(a.shape[0], a.shape[1])
    ws = min(win_size, min_dim)
    if ws % 2 == 0:
        ws -= 1
    ws = max(ws, 3)
    return float(ssim_fn(a, b, win_size=ws, data_range=255))


def _load_real_abdomen_paths(config: object, images_dir: Path) -> List[Path]:
    """Load paths of real Fetal Abdomen training images."""
    import pandas as pd

    csv_path = Path(config.paths.csv_path)
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    plane_col = next((c for c in df.columns if c.lower() == "plane"), None)
    train_col = next((c for c in df.columns if c.lower() == "train"), None)
    name_col  = next((c for c in df.columns if c.lower() == "image_name"), None)

    if any(v is None for v in [plane_col, train_col, name_col]):
        return []

    abdomen = df[
        (df[plane_col] == "Fetal Abdomen") & (df[train_col] == 1)
    ][name_col].tolist()

    paths = [images_dir / f"{n}.png" for n in abdomen if (images_dir / f"{n}.png").exists()]
    return paths
