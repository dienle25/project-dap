"""
src/evaluate.py
Evaluation utilities:
  - evaluate_classifier    : sklearn classification report → metrics dict
  - compute_fid            : FID via pytorch_fid
  - compute_mean_ssim      : mean SSIM between synthetic and real images
  - print_results_tables   : console-formatted Table II and III
  - save_results           : write results.json and results.csv
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Classifier evaluation
# ---------------------------------------------------------------------------

def evaluate_classifier(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
) -> Dict[str, Any]:
    """Run inference on the full test set and compute all classification metrics.

    Args:
        model:        Trained PyTorch model.
        test_loader:  DataLoader for the test split.
        class_names:  Ordered list of class name strings.

    Returns:
        Dict with keys:
          accuracy, macro_precision, macro_recall, macro_f1,
          per_class (dict per class → precision/recall/f1/support),
          report_str (full sklearn text report).
    """
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    all_preds:  List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            images  = images.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_str = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0,
    )

    accuracy   = 100.0 * accuracy_score(all_labels, all_preds)
    macro_p    = 100.0 * report["macro avg"]["precision"]
    macro_r    = 100.0 * report["macro avg"]["recall"]
    macro_f1   = 100.0 * report["macro avg"]["f1-score"]

    per_class: Dict[str, Dict[str, float]] = {}
    for cls in class_names:
        if cls in report:
            per_class[cls] = {
                "precision": 100.0 * report[cls]["precision"],
                "recall":    100.0 * report[cls]["recall"],
                "f1":        100.0 * report[cls]["f1-score"],
                "support":   int(report[cls]["support"]),
            }

    logger.info(
        "Eval complete | Acc=%.1f%% | Macro-P=%.1f%% | Macro-R=%.1f%% | Macro-F1=%.1f%%",
        accuracy, macro_p, macro_r, macro_f1,
    )

    return {
        "accuracy":         accuracy,
        "macro_precision":  macro_p,
        "macro_recall":     macro_r,
        "macro_f1":         macro_f1,
        "per_class":        per_class,
        "report_str":       report_str,
    }


# ---------------------------------------------------------------------------
# FID
# ---------------------------------------------------------------------------

def compute_fid(
    real_dir: str | Path,
    synthetic_dir: str | Path,
    config: object,
) -> float:
    """Compute Fréchet Inception Distance between real and synthetic image sets.

    Args:
        real_dir:       Directory of real Fetal Abdomen PNG images.
        synthetic_dir:  Directory of synthetic PNG images.
        config:         Config namespace (for fid_batch_size).

    Returns:
        float: FID score (lower is better).
    """
    try:
        from pytorch_fid.fid_score import calculate_fid_given_paths
    except ImportError as exc:
        raise ImportError("pytorch-fid is required: pip install pytorch-fid") from exc

    real_dir      = str(real_dir)
    synthetic_dir = str(synthetic_dir)
    batch_size    = getattr(config.evaluation, "fid_batch_size", 64)
    device        = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers   = 4

    # pytorch-fid needs directories with images only
    logger.info("Computing FID: real=%s | synthetic=%s", real_dir, synthetic_dir)
    try:
        fid = calculate_fid_given_paths(
            [real_dir, synthetic_dir],
            batch_size=batch_size,
            device=device,
            dims=2048,
            num_workers=num_workers,
        )
    except Exception as exc:
        logger.error("FID computation failed: %s", exc)
        return float("nan")

    logger.info("FID = %.2f", fid)
    return float(fid)


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def compute_mean_ssim(
    synthetic_dir: str | Path,
    real_dir: str | Path,
    config: object,
    n_samples: int = 200,
) -> float:
    """Compute mean SSIM between synthetic and real Fetal Abdomen images.

    For each synthetic image, compare against a randomly sampled real image.

    Args:
        synthetic_dir: Directory of synthetic PNG images.
        real_dir:      Directory of real PNG images (will filter Fetal Abdomen).
        config:        Config namespace.
        n_samples:     Max number of pairs to evaluate.

    Returns:
        float: Mean SSIM value.
    """
    from skimage.metrics import structural_similarity as ssim_fn

    synthetic_dir = Path(synthetic_dir)
    real_dir_path = Path(real_dir)

    syn_paths  = sorted(synthetic_dir.glob("*.png"))
    real_paths = _get_real_abdomen_paths(config, real_dir_path)

    if not syn_paths:
        logger.warning("No synthetic images found in %s for SSIM.", synthetic_dir)
        return 0.0
    if not real_paths:
        logger.warning("No real Fetal Abdomen images found in %s.", real_dir_path)
        return 0.0

    n = min(n_samples, len(syn_paths))
    sampled_syn  = random.sample(syn_paths, n)

    scores: List[float] = []
    for syn_path in tqdm(sampled_syn, desc="Computing SSIM", leave=False):
        real_path = random.choice(real_paths)
        try:
            syn_arr  = np.array(Image.open(syn_path).convert("L").resize((224, 224)))
            real_arr = np.array(Image.open(real_path).convert("L").resize((224, 224)))
            min_dim  = min(syn_arr.shape)
            win_size = min(11, min_dim)
            if win_size % 2 == 0:
                win_size -= 1
            win_size = max(win_size, 3)
            score = ssim_fn(syn_arr, real_arr, win_size=win_size, data_range=255)
            scores.append(float(score))
        except Exception as exc:
            logger.debug("SSIM pair failed: %s", exc)

    mean_ssim = float(np.mean(scores)) if scores else 0.0
    logger.info("Mean SSIM over %d pairs = %.4f", len(scores), mean_ssim)
    return mean_ssim


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------

def print_results_tables(all_results: Dict[str, Any]) -> None:
    """Print formatted Table II (classification) and Table III (Fetal Abdomen + quality).

    Args:
        all_results: Dict with keys 'baseline', 'trad_aug', 'proposed',
                     each having a 'metrics' sub-dict.
                     Optionally 'image_quality' with 'ssim' and 'fid'.
    """
    label_map = {
        "baseline":  "Baseline",
        "trad_aug":  "Trad. Aug.",
        "proposed":  "Proposed",
    }

    # ---- Table II ----
    print("\n" + "=" * 70)
    print("TABLE II — Classification Performance on FETAL PLANES DB Test Set (%)")
    print("=" * 70)
    header = f"{'Method':<14} {'Acc':>6} {'Macro-P':>9} {'Macro-R':>9} {'Macro-F1':>10}"
    print(header)
    print("-" * 70)

    for cond in ("baseline", "trad_aug", "proposed"):
        m = all_results.get(cond, {}).get("metrics", {})
        if not m:
            continue
        print(
            f"{label_map[cond]:<14} "
            f"{m.get('accuracy', 0.0):>6.1f} "
            f"{m.get('macro_precision', 0.0):>9.1f} "
            f"{m.get('macro_recall', 0.0):>9.1f} "
            f"{m.get('macro_f1', 0.0):>10.1f}"
        )
    print("=" * 70)

    # ---- Paper reference ----
    print("\n  Paper reference (Table II):")
    print("  Baseline  : Acc=83.6  Macro-P=79.4  Macro-R=72.4  Macro-F1=75.8")
    print("  Trad. Aug.: Acc=86.2  Macro-P=82.1  Macro-R=76.5  Macro-F1=79.3")
    print("  Proposed  : Acc=89.1  Macro-P=85.0  Macro-R=81.6  Macro-F1=83.2")

    # ---- Table III ----
    iq = all_results.get("image_quality", {})
    ssim_val = iq.get("ssim", None)
    fid_val  = iq.get("fid",  None)

    print("\n" + "=" * 70)
    print("TABLE III — Fetal Abdomen Per-Class Metrics and Synthesis Quality")
    print("=" * 70)
    h2 = f"{'Method':<14} {'P':>6} {'R':>6} {'F1':>6} {'SSIM':>8} {'FID':>8}"
    print(h2)
    print("-" * 70)

    for cond in ("baseline", "trad_aug", "proposed"):
        m   = all_results.get(cond, {}).get("metrics", {})
        pc  = m.get("per_class", {}).get("Fetal Abdomen", {})
        p   = pc.get("precision", 0.0)
        r   = pc.get("recall",    0.0)
        f1  = pc.get("f1",        0.0)

        ssim_str = f"{ssim_val:.3f}" if (cond == "proposed" and ssim_val is not None) else "  —  "
        fid_str  = f"{fid_val:.1f}"  if (cond == "proposed" and fid_val  is not None) else "  —  "

        print(
            f"{label_map[cond]:<14} "
            f"{p:>6.1f} {r:>6.1f} {f1:>6.1f} "
            f"{ssim_str:>8} {fid_str:>8}"
        )
    print("=" * 70)
    print("\n  Paper reference (Table III):")
    print("  Baseline  : P=68.4  R=55.2  F1=61.1")
    print("  Trad. Aug.: P=72.8  R=62.1  F1=67.0")
    print("  Proposed  : P=77.9  R=71.4  F1=74.5  SSIM=0.821  FID=28.4")
    print()


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(all_results: Dict[str, Any], config: object) -> None:
    """Persist results as JSON and CSV.

    Args:
        all_results: Results dict (as returned by ``run_all_conditions``).
        config:      Config namespace (for results_dir).
    """
    tables_dir = Path(config.paths.results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = tables_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2, default=str)
    logger.info("Results saved → %s", json_path)

    # CSV — Table II style
    rows: List[Dict[str, Any]] = []
    for cond in ("baseline", "trad_aug", "proposed"):
        m  = all_results.get(cond, {}).get("metrics", {})
        pc = m.get("per_class", {}).get("Fetal Abdomen", {})
        iq = all_results.get("image_quality", {})
        rows.append({
            "method":          cond,
            "accuracy":        m.get("accuracy",        None),
            "macro_precision": m.get("macro_precision", None),
            "macro_recall":    m.get("macro_recall",    None),
            "macro_f1":        m.get("macro_f1",        None),
            "abdomen_p":       pc.get("precision",      None),
            "abdomen_r":       pc.get("recall",         None),
            "abdomen_f1":      pc.get("f1",             None),
            "ssim":            iq.get("ssim",           None) if cond == "proposed" else None,
            "fid":             iq.get("fid",            None) if cond == "proposed" else None,
        })

    csv_path = tables_dir / "results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Results CSV → %s", csv_path)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_real_abdomen_paths(config: object, images_dir: Path) -> List[Path]:
    """Return paths of real Fetal Abdomen training images."""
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
    names = df[(df[plane_col] == "Fetal Abdomen") & (df[train_col] == 1)][name_col].tolist()
    return [images_dir / f"{n}.png" for n in names if (images_dir / f"{n}.png").exists()]
