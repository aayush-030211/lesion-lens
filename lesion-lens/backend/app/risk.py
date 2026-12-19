"""
Risk classification module for Lesion Lens.

Implements the risk tier logic with conservative thresholds.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from app.constants import CLASSES, REVIEW_GROUP_INDICES, RiskTier, RISK_TIER_LABELS


@dataclass
class RiskResult:
    tier: RiskTier
    label: str
    review_probability: float
    rationale: str


def classify_risk(
    probs: np.ndarray,
    entropy: float,
    thresholds: Dict[str, float],
) -> RiskResult:
    """
    Classify risk tier based on probabilities, entropy, and thresholds.
    
    Precedence order:
    1. OOD flag (entropy > ood_ceiling) → inconclusive
    2. Review probability >= review_threshold → dermatologist_review
    3. Max probability < low_conf_floor → inconclusive
    4. Otherwise → benign_appearing
    """
    review_prob = float(probs[REVIEW_GROUP_INDICES].sum())
    max_prob = float(probs.max())

    # 1. OOD check
    if entropy > thresholds["ood_ceiling"]:
        return RiskResult(
            tier=RiskTier.INCONCLUSIVE,
            label=RISK_TIER_LABELS[RiskTier.INCONCLUSIVE],
            review_probability=review_prob,
            rationale="Out-of-distribution input detected (high entropy)",
        )

    # 2. Review group check
    if review_prob >= thresholds["review_threshold"]:
        return RiskResult(
            tier=RiskTier.DERMATOLOGIST_REVIEW,
            label=RISK_TIER_LABELS[RiskTier.DERMATOLOGIST_REVIEW],
            review_probability=review_prob,
            rationale=(
                f"Combined probability of review group ({review_prob:.1%}) "
                f"exceeds threshold ({thresholds['review_threshold']:.1%})"
            ),
        )

    # 3. Low confidence check
    if max_prob < thresholds["low_conf_floor"]:
        return RiskResult(
            tier=RiskTier.INCONCLUSIVE,
            label=RISK_TIER_LABELS[RiskTier.INCONCLUSIVE],
            review_probability=review_prob,
            rationale=(
                f"Maximum confidence ({max_prob:.1%}) below floor "
                f"({thresholds['low_conf_floor']:.1%})"
            ),
        )

    # 4. Benign-appearing
    return RiskResult(
        tier=RiskTier.BENIGN_APPEARING,
        label=RISK_TIER_LABELS[RiskTier.BENIGN_APPEARING],
        review_probability=review_prob,
        rationale=(
            f"Combined probability of review group ({review_prob:.1%}) "
            f"below threshold ({thresholds['review_threshold']:.1%})"
        ),
    )


def compute_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy of probability distribution."""
    return float(-(probs * np.log(probs + 1e-10)).sum())


def get_top3(probs: np.ndarray) -> list:
    """Get top-3 predictions with class names."""
    from app.constants import CLASS_NAMES
    
    top3_indices = np.argsort(probs)[::-1][:3]
    return [
        {
            "code": CLASSES[i],
            "name": CLASS_NAMES[CLASSES[i]],
            "confidence": float(probs[i]),
        }
        for i in top3_indices
    ]