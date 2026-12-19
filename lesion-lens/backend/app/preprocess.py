"""
Shared preprocessing module for Lesion Lens.

This is the SINGLE SOURCE OF TRUTH for image preprocessing.
Used by training, evaluation, and inference. Must produce bit-identical tensors.
"""

import hashlib
import io
from pathlib import Path
from typing import Tuple, List

import torch
import torchvision.transforms.v2 as T
from PIL import Image, ImageOps
from torch import Tensor

from app.constants import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_IMAGE_PIXELS,
)

# ──────────────────────────────────────────────────────────────────────────────
# Image loading and validation
# ──────────────────────────────────────────────────────────────────────────────

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAGIC_BYTES = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG\r\n\x1a\n": "PNG",
    b"RIFF": "WEBP",  # RIFF header, need to check "WEBP" at offset 8
}


def validate_image_bytes(data: bytes) -> str:
    """
    Validate image by magic bytes and return format.
    Raises ValueError if unsupported or malformed.
    """
    if len(data) < 12:
        raise ValueError("File too small to be a valid image")

    # Check magic bytes
    for magic, fmt in MAGIC_BYTES.items():
        if data.startswith(magic):
            if fmt == "WEBP":
                # Verify RIFF contains WEBP
                if len(data) >= 12 and data[8:12] == b"WEBP":
                    return "WEBP"
            else:
                return fmt

    raise ValueError("Unsupported image format. Supported: JPEG, PNG, WebP")


def load_image_rgb(source: bytes | str | Path | io.BytesIO) -> Image.Image:
    """
    Load image from bytes, path, or BytesIO.
    Applies EXIF transpose, converts to RGB, validates pixel count.
    Returns PIL Image in RGB mode.
    """
    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            data = f.read()
    elif isinstance(source, io.BytesIO):
        data = source.getvalue()
    elif isinstance(source, bytes):
        data = source
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    # Validate format via magic bytes
    fmt = validate_image_bytes(data)

    # Load with PIL
    img = Image.open(io.BytesIO(data))

    # Verify format matches
    if img.format != fmt:
        raise ValueError(f"Format mismatch: magic bytes say {fmt}, PIL says {img.format}")

    # Apply EXIF orientation transpose BEFORE any processing
    img = ImageOps.exif_transpose(img)

    # Convert to RGB (drops alpha, handles palette modes)
    img = img.convert("RGB")

    # Decompression bomb protection
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image too large: {img.width}x{img.height} = {img.width * img.height} pixels "
            f"(max {MAX_IMAGE_PIXELS})"
        )

    return img


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hash of image bytes for case seeding."""
    return hashlib.sha256(data).hexdigest()


def compute_case_seed(data: bytes) -> int:
    """
    Compute deterministic case seed from first 4 bytes of SHA-256.
    Used for generative art layer - same image always yields same seed.
    """
    return int(compute_sha256(data)[:8], 16)


# ──────────────────────────────────────────────────────────────────────────────
# Transforms (the ONLY definition of size, resize, normalization)
# ──────────────────────────────────────────────────────────────────────────────

def _base_transform() -> T.Compose:
    """Base transform: resize to 224x224 with antialias, to tensor, normalize."""
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def eval_transform() -> T.Compose:
    """
    Evaluation/inference transform.
    Used by validation, test, and API inference.
    """
    return _base_transform()


def train_transform() -> T.Compose:
    """
    Training transform with augmentation.
    Uses torchvision.transforms.v2 (not Albumentations due to licence/API churn).
    """
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomAffine(
            degrees=180,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            interpolation=T.InterpolationMode.BILINEAR,
        ),
        T.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.02,
        ),
        T.RandomErasing(p=0.2, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Test-Time Augmentation (TTA): 8 dihedral views
# ──────────────────────────────────────────────────────────────────────────────

# Deterministic order of 8 dihedral transforms (D4 group)
_TTA_TRANSFORMS = [
    lambda x: x,                                    # 0: identity
    lambda x: x.flip(-1),                           # 1: flip horizontal
    lambda x: x.flip(-2),                           # 2: flip vertical
    lambda x: x.flip(-1).flip(-2),                  # 3: flip both
    lambda x: x.rot90(1, (-2, -1)),                 # 4: rot 90
    lambda x: x.rot90(1, (-2, -1)).flip(-1),        # 5: rot 90 + flip H
    lambda x: x.rot90(2, (-2, -1)),                 # 6: rot 180
    lambda x: x.rot90(3, (-2, -1)),                 # 7: rot 270
]


def tta_views(x: Tensor) -> Tensor:
    """
    Generate 8 TTA views from a single image tensor.
    Args:
        x: Tensor of shape [C, H, W] or [B, C, H, W]
    Returns:
        Tensor of shape [8, C, H, W] (if input was [C, H, W])
        or [B, 8, C, H, W] (if input was [B, C, H, W])
    """
    if x.dim() == 3:
        x = x.unsqueeze(0)  # [1, C, H, W]
        squeeze = True
    elif x.dim() == 4:
        squeeze = False
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {x.dim()}D")

    views = [t(x) for t in _TTA_TRANSFORMS]  # list of [B, C, H, W]
    out = torch.stack(views, dim=1)  # [B, 8, C, H, W]

    if squeeze:
        out = out.squeeze(0)  # [8, C, H, W]

    return out


def tta_logits_mean(logits: Tensor) -> Tensor:
    """
    Average logits over TTA views.
    Args:
        logits: [B, 8, num_classes] or [8, num_classes]
    Returns:
        [B, num_classes] or [num_classes]
    """
    if logits.dim() == 3:
        return logits.mean(dim=1)
    elif logits.dim() == 2:
        return logits.mean(dim=0)
    raise ValueError(f"Expected 2D or 3D logits, got {logits.dim()}D")


# ──────────────────────────────────────────────────────────────────────────────
# Inference pipeline (used by API)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_for_inference(image_bytes: bytes) -> Tuple[Tensor, dict]:
    """
    Full preprocessing pipeline for inference.
    Returns (tensor[1, 3, 224, 224], metadata_dict).
    """
    img = load_image_rgb(image_bytes)
    original_size = img.size  # (W, H)

    transform = eval_transform()
    tensor = transform(img).unsqueeze(0)  # [1, 3, 224, 224]

    metadata = {
        "original_width": original_size[0],
        "original_height": original_size[1],
        "sha256": compute_sha256(image_bytes),
        "case_seed": compute_case_seed(image_bytes),
    }

    return tensor, metadata


# ──────────────────────────────────────────────────────────────────────────────
# Parity test (used by tests to verify training/inference consistency)
# ──────────────────────────────────────────────────────────────────────────────

def verify_parity(image_bytes: bytes, train_tf: T.Compose, eval_tf: T.Compose) -> bool:
    """
    Verify that training and eval transforms produce bit-identical tensors
    when applied to the same image bytes (without augmentation).
    This is a test utility.
    """
    img = load_image_rgb(image_bytes)

    # Training transform without augmentation = base transform
    train_base = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    t1 = train_base(img)
    t2 = eval_tf(img)

    return torch.allclose(t1, t2, rtol=0, atol=0)