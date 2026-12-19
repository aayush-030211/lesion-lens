"""
Calibration module for Lesion Lens.

Implements temperature scaling (Guo et al., 2017) and threshold tuning
for risk tier classification on validation serving logits (TTA-averaged).
"""

import logging
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss
from torch.utils.data import DataLoader

from app.constants import CLASSES, REVIEW_GROUP_INDICES
from app.preprocess import tta_views, tta_logits_mean

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Temperature scaling
# ──────────────────────────────────────────────────────────────────────────────

class TemperatureScaler(nn.Module):
    """Temperature scaling module (single scalar parameter)."""
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def collect_serving_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect serving logits (TTA-averaged) and labels from validation set.
    Returns (logits[N, C], labels[N]).
    """
    model.eval()
    all_logits = []
    all_labels = []

    with torch.inference_mode():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if tta:
                views = tta_views(images)  # [B, 8, C, H, W]
                batch_size = views.size(0)
                views = views.view(-1, *views.shape[2:])
                view_logits = model(views)
                view_logits = view_logits.view(batch_size, 8, -1)
                logits = tta_logits_mean(view_logits)
            else:
                logits = model(images)

            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    return np.concatenate(all_logits), np.concatenate(all_labels)


def fit_temperature(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = True,
    max_iter: int = 50,
    lr: float = 0.01,
) -> float:
    """
    Fit temperature scaling on validation serving logits using LBFGS.
    Returns the optimal temperature value.
    """
    logits, labels = collect_serving_logits(model, loader, device, tta)
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()

    scaler = TemperatureScaler().to(device)
    logits_t = logits_t.to(device)
    labels_t = labels_t.to(device)

    optimizer = torch.optim.LBFGS([scaler.temperature], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        scaled_logits = scaler(logits_t)
        loss = F.cross_entropy(scaled_logits, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)

    temperature = scaler.temperature.item()
    logger.info(f"Fitted temperature: {temperature:.4f}")
    return temperature


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to logits."""
    return logits / temperature


# ──────────────────────────────────────────────────────────────────────────────
# Calibration metrics
# ──────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    Args:
        probs: [N, C] predicted probabilities
        labels: [N] true labels
        n_bins: number of bins
    Returns:
        ECE value
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += prop_in_bin * abs(avg_confidence_in_bin - accuracy_in_bin)

    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score."""
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def reliability_diagram_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> List[Dict]:
    """Generate data for reliability diagram."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    data = []
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        if in_bin.any():
            data.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "bin_center": float((bin_lower + bin_upper) / 2),
                "accuracy": float(accuracies[in_bin].mean()),
                "confidence": float(confidences[in_bin].mean()),
                "count": int(in_bin.sum()),
            })
        else:
            data.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "bin_center": float((bin_lower + bin_upper) / 2),
                "accuracy": 0.0,
                "confidence": 0.0,
                "count": 0,
            })
    return data


# ──────────────────────────────────────────────────────────────────────────────
# Threshold tuning
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Thresholds:
    review_threshold: float
    low_conf_floor: float
    ood_ceiling: float


def compute_ood_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ood_loader: Optional[DataLoader] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute OOD scores (entropy) for in-distribution and OOD data.
    Returns (in_dist_scores, ood_scores).
    """
    model.eval()
    
    def get_scores(loader):
        scores = []
        with torch.inference_mode():
            for images, _, _ in loader:
                images = images.to(device, non_blocking=True)
                views = tta_views(images)
                batch_size = views.size(0)
                views = views.view(-1, *views.shape[2:])
                view_logits = model(views)
                view_logits = view_logits.view(batch_size, 8, -1)
                logits = tta_logits_mean(view_logits)
                probs = F.softmax(logits, dim=1)
                entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=1)
                scores.append(entropy.cpu().numpy())
        return np.concatenate(scores)

    in_scores = get_scores(loader)
    if ood_loader:
        ood_scores = get_scores(ood_loader)
    else:
        # Synthetic OOD: random noise
        ood_scores = np.random.uniform(0, np.log(len(CLASSES)), size=1000)
    
    return in_scores, ood_scores


def tune_thresholds(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
    ood_loader: Optional[DataLoader] = None,
    target_review_sensitivity: float = 0.95,
    max_in_dist_ood_rate: float = 0.05,
) -> Dict[str, float]:
    """
    Tune operating thresholds on validation set.
    
    Returns dict with:
    - review_threshold: on P(mel)+P(bcc)+P(akiec)
    - low_conf_floor: on max probability
    - ood_ceiling: on entropy (higher = more OOD)
    """
    logger.info("Tuning thresholds on validation set...")

    # Get calibrated probabilities on val
    logits, labels = collect_serving_logits(model, val_loader, device)
    logits = apply_temperature(logits, temperature)
    probs = F.softmax(torch.from_numpy(logits), dim=1).numpy()

    # Review group probability
    review_probs = probs[:, REVIEW_GROUP_INDICES].sum(axis=1)
    max_probs = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels)

    # OOD scores (entropy)
    in_entropy, ood_entropy = compute_ood_scores(model, val_loader, device, ood_loader)

    # 1. Review threshold: target sensitivity on review group
    review_labels = np.isin(labels, REVIEW_GROUP_INDICES)
    
    # Sort by review_prob descending
    sorted_idx = np.argsort(-review_probs)
    review_probs_sorted = review_probs[sorted_idx]
    review_labels_sorted = review_labels[sorted_idx]
    
    # Cumulative sensitivity
    cum_tp = np.cumsum(review_labels_sorted)
    total_review = review_labels.sum()
    
    if total_review > 0:
        sensitivities = cum_tp / total_review
        # Find threshold achieving target sensitivity
        idx = np.searchsorted(sensitivities, target_review_sensitivity)
        if idx < len(review_probs_sorted):
            review_threshold = float(review_probs_sorted[idx])
            achieved_sens = float(sensitivities[idx])
        else:
            review_threshold = float(review_probs_sorted[-1])
            achieved_sens = float(sensitivities[-1])
            logger.warning(f"Could not achieve {target_review_sensitivity} review sensitivity; "
                           f"best: {achieved_sens:.3f} at threshold {review_threshold:.3f}")
    else:
        review_threshold = 0.5
        achieved_sens = 0.0

    logger.info(f"Review threshold: {review_threshold:.4f} (sensitivity: {achieved_sens:.3f})")

    # 2. Low confidence floor: based on incorrect predictions' max prob
    incorrect_max_probs = max_probs[~correct]
    if len(incorrect_max_probs) > 0:
        # Set floor at 5th percentile of incorrect max_probs (aggressive)
        low_conf_floor = float(np.percentile(incorrect_max_probs, 5))
    else:
        low_conf_floor = 0.3
    
    logger.info(f"Low confidence floor: {low_conf_floor:.4f}")

    # 3. OOD ceiling: max in-dist false OOD rate
    # We want at most max_in_dist_ood_rate of in-dist samples to be flagged as OOD
    sorted_entropy = np.sort(in_entropy)
    idx = int((1 - max_in_dist_ood_rate) * len(sorted_entropy))
    ood_ceiling = float(sorted_entropy[idx]) if idx < len(sorted_entropy) else float(sorted_entropy[-1])
    
    # Also check separation from OOD
    if len(ood_entropy) > 0:
        ood_detected = (ood_entropy > ood_ceiling).mean()
        logger.info(f"OOD ceiling: {ood_ceiling:.4f} (in-dist false OOD: {max_in_dist_ood_rate:.1%}, "
                    f"OOD detected: {ood_detected:.1%})")
    else:
        logger.info(f"OOD ceiling: {ood_ceiling:.4f} (in-dist false OOD: {max_in_dist_ood_rate:.1%})")

    return {
        "review_threshold": review_threshold,
        "low_conf_floor": low_conf_floor,
        "ood_ceiling": ood_ceiling,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Risk tier classification
# ──────────────────────────────────────────────────────────────────────────────

from app.constants import RiskTier

def classify_risk(
    probs: np.ndarray,
    entropy: float,
    thresholds: Dict[str, float],
) -> Tuple[RiskTier, str, float]:
    """
    Classify risk tier based on probabilities, entropy, and thresholds.
    Returns (tier, rationale, review_probability).
    """
    review_prob = float(probs[REVIEW_GROUP_INDICES].sum())
    max_prob = float(probs.max())

    # Precedence order:
    # 1. OOD flag → inconclusive
    # 2. Review prob >= threshold → dermatologist_review
    # 3. Max prob < low_conf_floor → inconclusive
    # 4. Otherwise → benign_appearing

    if entropy > thresholds["ood_ceiling"]:
        return RiskTier.INCONCLUSIVE, "Out-of-distribution input detected", review_prob

    if review_prob >= thresholds["review_threshold"]:
        return RiskTier.DERMATOLOGIST_REVIEW, (
            f"Combined probability of review group ({review_prob:.1%}) "
            f"exceeds threshold ({thresholds['review_threshold']:.1%})"
        ), review_prob

    if max_prob < thresholds["low_conf_floor"]:
        return RiskTier.INCONCLUSIVE, (
            f"Maximum confidence ({max_prob:.1%}) below floor "
            f"({thresholds['low_conf_floor']:.1%})"
        ), review_prob

    return RiskTier.BENIGN_APPEARING, (
        f"Combined probability of review group ({review_prob:.1%}) "
        f"below threshold ({thresholds['review_threshold']:.1%})"
    ), review_prob