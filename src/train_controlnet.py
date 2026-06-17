"""
src/train_controlnet.py
Fine-tune ControlNet (initialised from lllyasviel/sd-controlnet-hed) on
FETAL PLANES DB Fetal Abdomen images, conditioned on HED edge maps.

Frozen:  VAE, CLIPTextEncoder, UNet2DConditionModel
Trained: ControlNetModel only

Loss: MSE between predicted noise and actual noise (LDM objective).
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal dataset for paired (edge_map, real_image) training
# ---------------------------------------------------------------------------

class _ControlNetPairDataset(Dataset):
    """Paired (HED edge map, real Fetal Abdomen image) dataset for ControlNet training.

    Args:
        image_paths:    List of real image paths.
        edge_paths:     List of corresponding HED edge map paths.
        image_size:     Target resolution (default 512).
        prompt:         Text caption applied to all samples.
    """

    def __init__(
        self,
        image_paths: List[Path],
        edge_paths: List[Path],
        image_size: int = 512,
        prompt: str = "ultrasound image of fetal abdomen, medical imaging, high quality",
    ) -> None:
        assert len(image_paths) == len(edge_paths), (
            f"Mismatch: {len(image_paths)} images vs {len(edge_paths)} edge maps"
        )
        self.image_paths = image_paths
        self.edge_paths = edge_paths
        self.prompt = prompt

        self.img_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),   # [-1, 1] for SD VAE
        ])
        self.edge_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),                 # [0, 1] for ControlNet conditioning
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        try:
            img = Image.open(self.image_paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (512, 512), 0)

        try:
            edge = Image.open(self.edge_paths[idx]).convert("RGB")
        except Exception:
            edge = Image.new("RGB", (512, 512), 0)

        return {
            "pixel_values": self.img_transform(img),
            "conditioning_pixel_values": self.edge_transform(edge),
            "input_ids": self.prompt,
        }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_controlnet(config: object) -> None:
    """Fine-tune ControlNet on Fetal Abdomen images with HED conditioning.

    Args:
        config: Configuration namespace (from ``src.config.load_config``).
    """
    # Lazy imports to avoid slowing down CLI when GPU not needed
    try:
        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            DDPMScheduler,
            UNet2DConditionModel,
        )
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise ImportError("diffusers and transformers are required.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda") and (config.controlnet_training.mixed_precision == "fp16")
    dtype = torch.float16 if use_fp16 else torch.float32

    # ------------------------------------------------------------------ #
    # Resolve paths
    # ------------------------------------------------------------------ #
    edge_dir   = Path(config.paths.edge_maps_dir)
    images_dir = Path(config.paths.images_dir)
    csv_path   = Path(config.paths.csv_path)
    ckpt_dir   = Path(config.paths.controlnet_ckpt)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    final_model_path = ckpt_dir / "model_index.json"
    if final_model_path.exists():
        logger.info("ControlNet checkpoint already exists at %s — skipping training.", ckpt_dir)
        return

    # ------------------------------------------------------------------ #
    # Build paired dataset
    # ------------------------------------------------------------------ #
    image_paths, edge_paths = _collect_pairs(csv_path, images_dir, edge_dir)
    if not image_paths:
        raise RuntimeError(
            "No paired (image, edge_map) found. Run HED extraction first."
        )
    logger.info("ControlNet training pairs: %d", len(image_paths))

    train_dataset = _ControlNetPairDataset(
        image_paths=image_paths,
        edge_paths=edge_paths,
        image_size=config.ldm.image_size,
        prompt=config.generation.prompt,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.controlnet_training.train_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # ------------------------------------------------------------------ #
    # Load model components
    # ------------------------------------------------------------------ #
    base_model      = config.ldm.base_model
    controlnet_base = config.ldm.controlnet_base

    logger.info("Loading tokenizer and text encoder from %s …", base_model)
    tokenizer    = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").to(device)

    logger.info("Loading VAE …")
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae").to(device, dtype=dtype)

    logger.info("Loading UNet …")
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet").to(device, dtype=dtype)

    logger.info("Loading ControlNet from %s …", controlnet_base)
    controlnet = ControlNetModel.from_pretrained(controlnet_base, torch_dtype=dtype).to(device)

    logger.info("Loading noise scheduler …")
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    # ------------------------------------------------------------------ #
    # Freeze everything except ControlNet
    # ------------------------------------------------------------------ #
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.train()
    controlnet.requires_grad_(True)

    # ------------------------------------------------------------------ #
    # Optimizer
    # ------------------------------------------------------------------ #
    lr = config.controlnet_training.learning_rate
    gradient_accumulation_steps = config.controlnet_training.gradient_accumulation_steps
    optimizer = AdamW(controlnet.parameters(), lr=lr, weight_decay=1e-2)

    num_epochs = config.controlnet_training.num_train_epochs
    checkpointing_steps = config.controlnet_training.checkpointing_steps
    total_steps = math.ceil(len(train_loader) / gradient_accumulation_steps) * num_epochs

    logger.info(
        "ControlNet training: %d epochs | %d total optimiser steps | device=%s | fp16=%s",
        num_epochs, total_steps, device, use_fp16,
    )

    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    global_step = 0

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}", leave=False)
        for step, batch in enumerate(pbar):
            pixel_values      = batch["pixel_values"].to(device, dtype=dtype)
            conditioning_imgs = batch["conditioning_pixel_values"].to(device, dtype=dtype)
            prompts           = batch["input_ids"]   # list of strings

            # --- Encode text ---
            text_inputs = tokenizer(
                prompts,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                encoder_hidden_states = text_encoder(
                    text_inputs.input_ids.to(device)
                ).last_hidden_state

            # --- Encode image to latent space ---
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # --- Sample noise and timestep ---
            noise = torch.randn_like(latents)
            bsz   = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (bsz,), device=device
            ).long()

            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # --- Forward pass through ControlNet + UNet ---
            autocast_ctx = (
                torch.cuda.amp.autocast() if use_fp16 else _null_ctx()
            )
            with autocast_ctx:
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=conditioning_imgs,
                    return_dict=False,
                )
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

                loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                loss = loss / gradient_accumulation_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.item() * gradient_accumulation_steps

            # Gradient accumulation
            if (step + 1) % gradient_accumulation_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0:
                    avg = epoch_loss / (step + 1)
                    pbar.set_postfix({"loss": f"{avg:.4f}", "step": global_step})
                    logger.info("Step %d | loss=%.4f", global_step, avg)

                # Intermediate checkpoint
                if global_step % checkpointing_steps == 0:
                    step_ckpt = ckpt_dir / f"checkpoint-{global_step}"
                    step_ckpt.mkdir(parents=True, exist_ok=True)
                    controlnet.save_pretrained(str(step_ckpt))
                    logger.info("Checkpoint saved → %s", step_ckpt)

        avg_epoch_loss = epoch_loss / len(train_loader)
        logger.info("Epoch %d/%d | avg_loss=%.4f", epoch + 1, num_epochs, avg_epoch_loss)

    # ------------------------------------------------------------------ #
    # Save final model
    # ------------------------------------------------------------------ #
    controlnet.save_pretrained(str(ckpt_dir))
    logger.info("ControlNet fine-tuning complete. Model saved → %s", ckpt_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_pairs(
    csv_path: Path,
    images_dir: Path,
    edge_dir: Path,
) -> Tuple[List[Path], List[Path]]:
    """Collect (image_path, edge_path) pairs for training images that have
    both a source image and an extracted edge map.

    Returns:
        Tuple of (image_paths, edge_paths).
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    plane_col = next(c for c in df.columns if c.lower() == "plane")
    train_col = next(c for c in df.columns if c.lower() == "train")
    name_col  = next(c for c in df.columns if c.lower() == "image_name")

    abdomen_train = df[
        (df[plane_col] == "Fetal Abdomen") & (df[train_col] == 1)
    ][name_col].tolist()

    image_paths: List[Path] = []
    edge_paths:  List[Path] = []

    for name in abdomen_train:
        img_p  = images_dir / f"{name}.png"
        edge_p = edge_dir   / f"{name}.png"
        if img_p.exists() and edge_p.exists():
            image_paths.append(img_p)
            edge_paths.append(edge_p)
        else:
            logger.debug("Skipping %s (img=%s, edge=%s)", name, img_p.exists(), edge_p.exists())

    return image_paths, edge_paths


class _null_ctx:
    """No-op context manager (replaces autocast on CPU)."""
    def __enter__(self): return self
    def __exit__(self, *_): pass
