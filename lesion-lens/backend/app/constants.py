"""
Constants for Lesion Lens - Educational skin lesion classifier.

This module defines all fixed values used across the project.
Never modify these at runtime; they are part of the contract.
"""

from enum import Enum

# ──────────────────────────────────────────────────────────────────────────────
# Class definitions (fixed order, stored in every checkpoint)
# ──────────────────────────────────────────────────────────────────────────────
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES = len(CLASSES)

CLASS_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma (Bowen's disease)",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

# Review group: classes that trigger dermatologist review
REVIEW_GROUP = ("mel", "bcc", "akiec")
REVIEW_GROUP_INDICES = tuple(CLASSES.index(c) for c in REVIEW_GROUP)

# ──────────────────────────────────────────────────────────────────────────────
# Image preprocessing constants
# ──────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Maximum image pixels (decompression bomb protection)
MAX_IMAGE_PIXELS = 33_554_432  # 32 MP

# ──────────────────────────────────────────────────────────────────────────────
# Risk tier definitions
# ──────────────────────────────────────────────────────────────────────────────
class RiskTier(str, Enum):
    BENIGN_APPEARING = "benign_appearing"
    DERMATOLOGIST_REVIEW = "dermatologist_review"
    INCONCLUSIVE = "inconclusive"

RISK_TIER_LABELS = {
    RiskTier.BENIGN_APPEARING: "Benign-appearing pattern",
    RiskTier.DERMATOLOGIST_REVIEW: "Requires dermatologist review",
    RiskTier.INCONCLUSIVE: "Inconclusive — retake recommended",
}

# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM defaults
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_CAM_LAYER = "bn2"  # EfficientNet-B0 final feature map
CAM_LAYER_ALTERNATIVE = "blocks.5"  # Higher resolution (14x14)

# ──────────────────────────────────────────────────────────────────────────────
# Disclaimer text (visible in every UI state and API response)
# ──────────────────────────────────────────────────────────────────────────────
DISCLAIMER = (
    "Educational and research prototype. Not a medical device. "
    "Not a diagnosis. It cannot rule disease in or out. "
    "See a qualified clinician about any lesion that changes, bleeds, itches or worries you."
)

# ──────────────────────────────────────────────────────────────────────────────
# API error codes
# ──────────────────────────────────────────────────────────────────────────────
class ErrorCode(str, Enum):
    FILE_TOO_LARGE = "file_too_large"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    INVALID_IMAGE = "invalid_image"
    RATE_LIMITED = "rate_limited"
    MODEL_UNAVAILABLE = "model_unavailable"
    INTERNAL_ERROR = "internal_error"