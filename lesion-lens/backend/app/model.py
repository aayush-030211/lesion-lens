"""
Model module for Lesion Lens.

Builds EfficientNet-B0 with timm, handles checkpoint serialization,
device selection, and backbone freezing.
"""

import hashlib
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import timm
import torch
import torch.nn as nn
from torch import Tensor

from app.constants import CLASSES, NUM_CLASSES, DEFAULT_CAM_LAYER
from app.config import settings

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Model building
# ──────────────────────────────────────────────────────────────────────────────

def build_model(
    pretrained: bool = True,
    drop_rate: float = 0.3,
    drop_path_rate: float = 0.1,
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """
    Build EfficientNet-B0 model with timm.
    Returns model and the pretrained tag actually loaded.
    """
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
        global_pool="avg",
    )

    # Get the pretrained tag from timm's config
    pretrained_tag = getattr(model, "pretrained_cfg", {}).get("tag", "unknown")
    logger.info(f"Built EfficientNet-B0 with pretrained tag: {pretrained_tag}")

    return model


def get_device(device_spec: str = "auto") -> torch.device:
    """
    Select device in order: CUDA → MPS → CPU.
    Logs the fallback reason.
    """
    if device_spec == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but not available, falling back to CPU")
        return torch.device("cpu")

    if device_spec == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but not available, falling back to CPU")
        return torch.device("cpu")

    if device_spec == "cpu":
        return torch.device("cpu")

    # Auto
    if torch.cuda.is_available():
        logger.info("Using CUDA device")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        logger.info("Using MPS device")
        return torch.device("mps")
    logger.info("Using CPU device")
    return torch.device("cpu")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """
    Freeze or unfreeze backbone parameters.
    When frozen, BatchNorm layers stay in eval mode.
    """
    # EfficientNet-B0 structure: model.conv_stem, model.bn1, model.blocks, model.conv_head, model.bn2, model.classifier
    for name, param in model.named_parameters():
        if "classifier" not in name and "bn2" not in name and "conv_head" not in name:
            param.requires_grad = trainable

    # Handle BatchNorm modes
    if not trainable:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
    else:
        model.train()


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint format
# ──────────────────────────────────────────────────────────────────────────────

CHECKPOINT_SCHEMA_VERSION = 1

def get_git_hash() -> str:
    """Get current git commit hash (short)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path.cwd()
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_framework_versions() -> Dict[str, str]:
    """Get versions of key frameworks."""
    import torchvision
    import timm as timm_pkg
    import numpy
    import pandas
    import sklearn
    import PIL
    import cv2

    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm_pkg.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "pillow": PIL.__version__,
        "opencv": cv2.__version__,
    }


def make_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_val_macro_f1: float,
    temperature: float,
    thresholds: Dict[str, float],
    seed: int,
    data_hash: str,
    config: Dict[str, Any],
    classes: List[str] = CLASSES,
) -> Dict[str, Any]:
    """Create a complete checkpoint dictionary."""
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "classes": classes,
        "mean": list(settings.IMAGENET_MEAN) if hasattr(settings, 'IMAGENET_MEAN') else [0.485, 0.456, 0.406],
        "std": list(settings.IMAGENET_STD) if hasattr(settings, 'IMAGENET_STD') else [0.229, 0.224, 0.225],
        "image_size": 224,
        "pretrained_tag": getattr(model, "pretrained_cfg", {}).get("tag", "unknown"),
        "temperature": temperature,
        "thresholds": thresholds,
        "seed": seed,
        "git_hash": get_git_hash(),
        "data_hash": data_hash,
        "config": config,
        "framework_versions": get_framework_versions(),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }


def save_checkpoint(checkpoint: Dict[str, Any], path: Path) -> None:
    """Save checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(path: Path, model: Optional[nn.Module] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load checkpoint and validate against current constants.
    Returns (model, checkpoint_dict).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    # Validate schema version
    if checkpoint.get("schema_version", 0) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema version mismatch: expected {CHECKPOINT_SCHEMA_VERSION}")

    # Validate class order
    ckpt_classes = checkpoint.get("classes", [])
    if ckpt_classes != CLASSES:
        raise ValueError(f"Class order mismatch: checkpoint has {ckpt_classes}, expected {CLASSES}")

    # Validate normalization constants
    ckpt_mean = checkpoint.get("mean", [])
    ckpt_std = checkpoint.get("std", [])
    expected_mean = [0.485, 0.456, 0.406]
    expected_std = [0.229, 0.224, 0.225]
    if ckpt_mean != expected_mean or ckpt_std != expected_std:
        raise ValueError(
            f"Normalization mismatch: checkpoint mean={ckpt_mean}, std={ckpt_std}; "
            f"expected mean={expected_mean}, std={expected_std}"
        )

    # Build model if not provided
    if model is None:
        model = build_model(pretrained=False)
    
    # Load state dict
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    logger.info(f"Loaded checkpoint from {path} (epoch {checkpoint.get('epoch')}, "
                f"val_macro_f1={checkpoint.get('best_val_macro_f1'):.4f})")

    return model, checkpoint


def validate_checkpoint_for_inference(checkpoint: Dict[str, Any]) -> None:
    """Validate checkpoint has all required fields for inference."""
    required = ["state_dict", "classes", "temperature", "thresholds", "pretrained_tag"]
    for field in required:
        if field not in checkpoint:
            raise ValueError(f"Checkpoint missing required field: {field}")

    # Check thresholds
    required_thresholds = ["review_threshold", "low_conf_floor", "ood_ceiling"]
    for t in required_thresholds:
        if t not in checkpoint.get("thresholds", {}):
            raise ValueError(f"Checkpoint thresholds missing: {t}")


# ──────────────────────────────────────────────────────────────────────────────
# Target layer resolution for Grad-CAM
# ──────────────────────────────────────────────────────────────────────────────

def get_target_layer(model: nn.Module, layer_name: str = DEFAULT_CAM_LAYER) -> nn.Module:
    """
    Get the target layer for Grad-CAM by name.
    Supports 'bn2' (default, 7x7) and 'blocks.N' (higher resolution).
    """
    if layer_name == "bn2":
        return model.bn2
    elif layer_name.startswith("blocks."):
        idx = int(layer_name.split(".")[1])
        return model.blocks[idx]
    else:
        raise ValueError(f"Unknown target layer: {layer_name}")


def get_feature_map_shape(model: nn.Module, layer_name: str = DEFAULT_CAM_LAYER) -> Tuple[int, int]:
    """Get the spatial shape of the feature map at the target layer."""
    if layer_name == "bn2":
        return (7, 7)  # EfficientNet-B0 at 224x224 input
    elif layer_name.startswith("blocks."):
        idx = int(layer_name.split(".")[1])
        # Approximate: blocks[5] gives 14x14
        if idx <= 3:
            return (28, 28)
        elif idx <= 5:
            return (14, 14)
        else:
            return (7, 7)
    return (7, 7)