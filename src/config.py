"""
src/config.py
Loads configs/config.yaml and exposes all settings as nested attributes.
Also handles device detection and global random seed.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


class _Namespace:
    """Recursively converts a nested dict into an attribute-accessible object."""

    def __init__(self, mapping: dict[str, Any]) -> None:
        for key, value in mapping.items():
            if isinstance(value, dict):
                setattr(self, key, _Namespace(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Namespace({self.__dict__})"


def load_config(config_path: str | Path) -> _Namespace:
    """Load a YAML configuration file and return a Namespace object.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        _Namespace: Nested attribute-accessible configuration object.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    cfg = _Namespace(raw)
    _set_seed(cfg.project.seed)
    return cfg


def _set_seed(seed: int) -> None:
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


def get_device() -> torch.device:
    """Detect and return the best available torch device.

    Returns:
        torch.device: 'cuda', 'mps', or 'cpu'.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("[Device] Using CPU (training will be slow)")
    return device
