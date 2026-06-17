"""
main.py — Full pipeline for:
"Conditional Generative Data Augmentation for Fetal Ultrasound
 Plane Classification Using Latent Diffusion Models and ControlNet"

Usage:
    python main.py                      # full pipeline
    python main.py --skip-controlnet    # skip ControlNet fine-tuning
    python main.py --skip-generate      # skip synthetic generation
    python main.py --skip-train         # skip classifier training
    python main.py --help               # show this help
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in sys.path regardless of CWD
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "LDM + ControlNet conditional augmentation pipeline for "
            "fetal ultrasound plane classification (ResNet-50)."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML config file (default: configs/config.yaml)",
    )
    p.add_argument(
        "--skip-controlnet",
        action="store_true",
        help="Skip ControlNet fine-tuning (use existing checkpoint in checkpoints/controlnet/)",
    )
    p.add_argument(
        "--skip-generate",
        action="store_true",
        help="Skip synthetic image generation (use existing images in synthetic/fetal_abdomen/)",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip classifier training; load results from results/tables/results.json",
    )
    p.add_argument(
        "--skip-hed",
        action="store_true",
        help="Skip HED extraction (edge maps already in data/edge_maps/)",
    )
    return p


def main() -> None:  # noqa: C901
    args = _build_parser().parse_args()

    # ------------------------------------------------------------------
    # Imports (deferred so --help is instant)
    # ------------------------------------------------------------------
    from src.config import load_config, get_device
    from src.utils import set_seed, setup_logging, print_dataset_statistics
    from src.hed_extraction import extract_all_hed_edges
    from src.train_controlnet import train_controlnet
    from src.generate_synthetic import generate_synthetic_images
    from src.train_classifier import run_all_conditions
    from src.evaluate import (
        compute_fid,
        compute_mean_ssim,
        print_results_tables,
        save_results,
    )

    # ------------------------------------------------------------------
    # 0. Setup
    # ------------------------------------------------------------------
    config = load_config(args.config)
    set_seed(config.project.seed)
    device = get_device()

    log_dir = Path(config.paths.results_dir) / "logs"
    logger  = setup_logging(log_dir)

    logger.info("=" * 60)
    logger.info("Pipeline: %s", config.project.name)
    logger.info("Device  : %s", device)
    logger.info("Seed    : %d", config.project.seed)
    logger.info("=" * 60)

    # Dataset statistics
    print_dataset_statistics(config.paths.csv_path)

    # ------------------------------------------------------------------
    # 1. HED Edge Extraction
    # ------------------------------------------------------------------
    if not args.skip_hed:
        print("\n" + "=" * 60)
        print("STEP 1: HED Edge Extraction")
        print("=" * 60)
        extract_all_hed_edges(config)
    else:
        logger.info("STEP 1: Skipped (--skip-hed)")

    # ------------------------------------------------------------------
    # 2. ControlNet Fine-tuning
    # ------------------------------------------------------------------
    if not args.skip_controlnet:
        print("\n" + "=" * 60)
        print("STEP 2: ControlNet Fine-tuning")
        print("=" * 60)
        train_controlnet(config)
    else:
        logger.info("STEP 2: Skipped (--skip-controlnet)")

    # ------------------------------------------------------------------
    # 3. Synthetic Image Generation
    # ------------------------------------------------------------------
    if not args.skip_generate:
        print("\n" + "=" * 60)
        print("STEP 3: Synthetic Image Generation (target=500, SSIM≥0.70)")
        print("=" * 60)
        generate_synthetic_images(config, config.paths.images_dir)
    else:
        logger.info("STEP 3: Skipped (--skip-generate)")

    # ------------------------------------------------------------------
    # 4. Image Quality Metrics
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: Image Quality Evaluation")
    print("=" * 60)

    synthetic_dir = Path(config.paths.synthetic_dir)
    syn_count = len(list(synthetic_dir.glob("*.png")))
    logger.info("Synthetic images found: %d", syn_count)

    if syn_count > 0:
        ssim_score = compute_mean_ssim(
            config.paths.synthetic_dir,
            config.paths.images_dir,
            config,
        )
        fid_score = compute_fid(
            config.paths.images_dir,
            config.paths.synthetic_dir,
            config,
        )
        print(f"  Mean SSIM : {ssim_score:.4f}  (paper target ≥ 0.821)")
        print(f"  FID Score : {fid_score:.2f}   (paper target ≈ 28.4)")
    else:
        logger.warning("No synthetic images found — skipping SSIM/FID computation.")
        ssim_score = float("nan")
        fid_score  = float("nan")

    # ------------------------------------------------------------------
    # 5. Classifier Training (3 conditions)
    # ------------------------------------------------------------------
    if not args.skip_train:
        print("\n" + "=" * 60)
        print("STEP 5: ResNet-50 Classifier Training (3 conditions)")
        print("=" * 60)
        all_results = run_all_conditions(config)
    else:
        logger.info("STEP 5: Skipped (--skip-train) — loading from results/tables/results.json")
        results_path = Path(config.paths.results_dir) / "tables" / "results.json"
        if results_path.exists():
            with results_path.open(encoding="utf-8") as fh:
                all_results = json.load(fh)
        else:
            logger.error("results.json not found at %s", results_path)
            all_results = {}

    # ------------------------------------------------------------------
    # 6. Final Results
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Final Results")
    print("=" * 60)

    all_results["image_quality"] = {"ssim": ssim_score, "fid": fid_score}
    print_results_tables(all_results)
    save_results(all_results, config)

    print("\n✅  Pipeline complete!  Results → results/tables/")
    print("    Figures            → results/figures/")
    print("    Logs               → results/logs/pipeline.log")


if __name__ == "__main__":
    main()
