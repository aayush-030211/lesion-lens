"""
Evaluation module for Lesion Lens.

Runs one-time test-set evaluation with comprehensive metrics,
bootstrap confidence intervals, and slice analysis.
"""

import argparse
import hashlib
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import bootstrap
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, brier_score_loss
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.constants import CLASSES, NUM_CLASSES, REVIEW_GROUP_INDICES, CLASS_NAMES
from app.dataset import HamDataset, make_datasets, load_splits, verify_splits, load_metadata
from app.model import load_checkpoint, get_device, validate_checkpoint_for_inference
from app.preprocess import eval_transform, tta_views, tta_logits_mean
from app.calibration import (
    apply_temperature, classify_risk, expected_calibration_error,
    brier_score, reliability_diagram_data
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Test-set lock (prevents double-reading)
# ──────────────────────────────────────────────────────────────────────────────

TEST_READ_LOCK = Path("backend/runs/.test_read_lock")


def check_test_lock(checkpoint_path: Path) -> bool:
    """Check if test set was already read for this checkpoint."""
    if not TEST_READ_LOCK.exists():
        return False
    with open(TEST_READ_LOCK) as f:
        data = json.load(f)
    return data.get("checkpoint_hash") == _checkpoint_hash(checkpoint_path)


def set_test_lock(checkpoint_path: Path) -> None:
    """Record that test set was read for this checkpoint."""
    TEST_READ_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_READ_LOCK, "w") as f:
        json.dump({
            "checkpoint_hash": _checkpoint_hash(checkpoint_path),
            "read_at": datetime.utcnow().isoformat() + "Z",
        }, f)


def _checkpoint_hash(path: Path) -> str:
    """Compute hash of checkpoint file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# ──────────────────────────────────────────────────────────────────────────────
# Metrics computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    logits: np.ndarray,
) -> Dict:
    """Compute comprehensive metrics dictionary."""
    preds = probs.argmax(axis=1)
    n_classes = len(CLASSES)

    # Per-class metrics
    per_class = {}
    for i, cls in enumerate(CLASSES):
        mask = labels == i
        n_samples = mask.sum()
        
        per_class[cls] = {
            "support": int(n_samples),
            "precision": float(precision_score(labels, preds, labels=[i], average="macro", zero_division=0)),
            "recall": float(recall_score(labels, preds, labels=[i], average="macro", zero_division=0)),
            "specificity": float(_specificity(labels, preds, i)),
            "f1": float(f1_score(labels, preds, labels=[i], average="macro", zero_division=0)),
        }

        # OvR ROC-AUC and PR-AUC
        if n_samples > 0 and len(np.unique(labels)) > 1:
            y_true_bin = (labels == i).astype(int)
            y_score = probs[:, i]
            try:
                per_class[cls]["roc_auc"] = float(roc_auc_score(y_true_bin, y_score))
                per_class[cls]["pr_auc"] = float(average_precision_score(y_true_bin, y_score))
            except ValueError:
                per_class[cls]["roc_auc"] = None
                per_class[cls]["pr_auc"] = None
        else:
            per_class[cls]["roc_auc"] = None
            per_class[cls]["pr_auc"] = None

    # Aggregate metrics
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    balanced_acc = float(balanced_accuracy_score(labels, preds))
    
    # Macro ROC-AUC (OvR)
    try:
        y_true_bin = label_binarize(labels, classes=range(n_classes))
        macro_roc_auc = float(roc_auc_score(y_true_bin, probs, average="macro"))
    except ValueError:
        macro_roc_auc = None

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=range(n_classes))
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)

    # Melanoma sensitivity at fixed specificity
    mel_idx = CLASSES.index("mel")
    mel_sens_at_spec = _sensitivity_at_specificity(probs[:, mel_idx], labels == mel_idx, [0.90, 0.95])

    # Calibration
    ece = expected_calibration_error(probs, labels)
    brier = brier_score(probs, labels)
    reliability = reliability_diagram_data(probs, labels)

    # Risk tier distribution
    from app.calibration import classify_risk
    # We need thresholds from checkpoint - will be passed separately

    return {
        "per_class": per_class,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
        "macro_roc_auc": macro_roc_auc,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "melanoma_sensitivity_at_specificity": mel_sens_at_spec,
        "calibration": {
            "ece": ece,
            "brier_score": brier,
            "reliability_diagram": reliability,
        },
    }


def _specificity(y_true: np.ndarray, y_pred: np.ndarray, class_idx: int) -> float:
    """Specificity for one class (TN / (TN + FP))."""
    tn = np.sum((y_true != class_idx) & (y_pred != class_idx))
    fp = np.sum((y_true != class_idx) & (y_pred == class_idx))
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def _sensitivity_at_specificity(
    scores: np.ndarray,
    y_true: np.ndarray,
    specificities: List[float],
) -> Dict[str, Optional[float]]:
    """Compute sensitivity at fixed specificity levels."""
    from sklearn.metrics import roc_curve
    
    try:
        fpr, tpr, thresholds = roc_curve(y_true, scores)
        result = {}
        for spec in specificities:
            target_fpr = 1 - spec
            idx = np.searchsorted(fpr, target_fpr)
            if idx < len(tpr):
                result[f"sens_at_{int(spec*100)}%_spec"] = float(tpr[idx])
            else:
                result[f"sens_at_{int(spec*100)}%_spec"] = None
        return result
    except ValueError:
        return {f"sens_at_{int(s*100)}%_spec": None for s in specificities}


# ──────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence intervals (clustered by lesion_id)
# ──────────────────────────────────────────────────────────────────────────────

def bootstrap_ci_clustered(
    metric_fn,
    probs: np.ndarray,
    labels: np.ndarray,
    lesion_ids: np.ndarray,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    min_samples: int = 30,
) -> Dict[str, Tuple[float, float]]:
    """
    Cluster bootstrap CI over lesion_id.
    Returns dict of metric -> (lower, upper).
    """
    unique_lesions = np.unique(lesion_ids)
    n_lesions = len(unique_lesions)
    
    if n_lesions < min_samples:
        logger.warning(f"Only {n_lesions} unique lesions, bootstrap CI may be unreliable")
    
    def statistic(indices):
        # indices are indices into unique_lesions
        selected_lesions = unique_lesions[indices]
        mask = np.isin(lesion_ids, selected_lesions)
        return metric_fn(probs[mask], labels[mask])
    
    # We'll bootstrap key metrics
    metrics = {}
    
    # Macro F1
    def macro_f1_fn(p, l):
        return f1_score(l, p.argmax(axis=1), average="macro", zero_division=0)
    
    # Balanced accuracy
    def bal_acc_fn(p, l):
        return balanced_accuracy_score(l, p.argmax(axis=1))
    
    # Per-class recall for classes with enough samples
    for cls in CLASSES:
        cls_idx = CLASSES.index(cls)
        cls_mask = labels == cls_idx
        if cls_mask.sum() >= min_samples:
            def recall_fn(p, l, idx=cls_idx):
                return recall_score(l, p.argmax(axis=1), labels=[idx], average="macro", zero_division=0)
            # Can't easily do per-class with this interface, skip for now
            pass
    
    try:
        # Use scipy's bootstrap
        rng = np.random.default_rng(42)
        
        # Macro F1 CI
        res = bootstrap(
            (np.arange(n_lesions),), 
            lambda idx: statistic(idx),
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            random_state=rng,
            method="percentile",
        )
        metrics["macro_f1"] = (float(res.confidence_interval.low), float(res.confidence_interval.high))
        
        # Balanced accuracy CI
        res = bootstrap(
            (np.arange(n_lesions),),
            lambda idx: bal_acc_fn(probs[np.isin(lesion_ids, unique_lesions[idx])], labels[np.isin(lesion_ids, unique_lesions[idx])]),
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            random_state=rng,
            method="percentile",
        )
        metrics["balanced_accuracy"] = (float(res.confidence_interval.low), float(res.confidence_interval.high))
        
    except Exception as e:
        logger.warning(f"Bootstrap failed: {e}")
        metrics["macro_f1"] = (None, None)
        metrics["balanced_accuracy"] = (None, None)
    
    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Slice analysis
# ──────────────────────────────────────────────────────────────────────────────

def slice_analysis(
    probs: np.ndarray,
    labels: np.ndarray,
    df: pd.DataFrame,
    min_samples: int = 30,
) -> Dict:
    """Analyze performance across metadata slices."""
    preds = probs.argmax(axis=1)
    slices = {}
    
    # By dx_type
    if "dx_type" in df.columns:
        for dx_type in df["dx_type"].dropna().unique():
            mask = df["dx_type"] == dx_type
            if mask.sum() >= min_samples:
                slices[f"dx_type_{dx_type}"] = {
                    "n": int(mask.sum()),
                    "macro_f1": float(f1_score(labels[mask], preds[mask], average="macro", zero_division=0)),
                    "balanced_acc": float(balanced_accuracy_score(labels[mask], preds[mask])),
                }
    
    # By localization
    if "localization" in df.columns:
        for loc in df["localization"].dropna().unique():
            mask = df["localization"] == loc
            if mask.sum() >= min_samples:
                slices[f"localization_{loc}"] = {
                    "n": int(mask.sum()),
                    "macro_f1": float(f1_score(labels[mask], preds[mask], average="macro", zero_division=0)),
                    "balanced_acc": float(balanced_accuracy_score(labels[mask], preds[mask])),
                }
    
    # By sex
    if "sex" in df.columns:
        for sex in df["sex"].dropna().unique():
            mask = df["sex"] == sex
            if mask.sum() >= min_samples:
                slices[f"sex_{sex}"] = {
                    "n": int(mask.sum()),
                    "macro_f1": float(f1_score(labels[mask], preds[mask], average="macro", zero_division=0)),
                    "balanced_acc": float(balanced_accuracy_score(labels[mask], preds[mask])),
                }
    
    # By age bin
    if "age" in df.columns:
        age_bins = pd.cut(df["age"], bins=[0, 30, 50, 70, 100], labels=["0-30", "30-50", "50-70", "70+"])
        for bin_name in age_bins.cat.categories:
            mask = age_bins == bin_name
            if mask.sum() >= min_samples:
                slices[f"age_{bin_name}"] = {
                    "n": int(mask.sum()),
                    "macro_f1": float(f1_score(labels[mask], preds[mask], average="macro", zero_division=0)),
                    "balanced_acc": float(balanced_accuracy_score(labels[mask], preds[mask])),
                }
    
    return slices


# ──────────────────────────────────────────────────────────────────────────────
# Baseline comparison
# ──────────────────────────────────────────────────────────────────────────────

def baseline_metrics(labels: np.ndarray) -> Dict:
    """Majority class and linear probe baselines."""
    # Majority class
    majority_class = np.bincount(labels).argmax()
    majority_preds = np.full_like(labels, majority_class)
    
    return {
        "majority_class": {
            "class": CLASSES[majority_class],
            "accuracy": float(accuracy_score(labels, majority_preds)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, majority_preds)),
            "macro_f1": float(f1_score(labels, majority_preds, average="macro", zero_division=0)),
        },
        # Linear probe would require features - skip for now
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, cm_norm: np.ndarray, output_path: Path) -> None:
    """Plot confusion matrix (raw and normalized)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Raw
    im0 = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Confusion Matrix (Raw Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_xticks(range(NUM_CLASSES))
    axes[0].set_xticklabels(CLASSES, rotation=45, ha="right")
    axes[0].set_yticks(range(NUM_CLASSES))
    axes[0].set_yticklabels(CLASSES)
    plt.colorbar(im0, ax=axes[0])
    
    # Annotate raw
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", 
                        color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=8)
    
    # Normalized
    im1 = axes[1].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (Row-Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].set_xticks(range(NUM_CLASSES))
    axes[1].set_xticklabels(CLASSES, rotation=45, ha="right")
    axes[1].set_yticks(range(NUM_CLASSES))
    axes[1].set_yticklabels(CLASSES)
    plt.colorbar(im1, ax=axes[1])
    
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            axes[1].text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_reliability_diagram(reliability_data: List[Dict], output_path: Path) -> None:
    """Plot reliability diagram."""
    df = pd.DataFrame(reliability_data)
    df = df[df["count"] > 0]
    
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    plt.bar(df["bin_center"], df["accuracy"], width=1/15, alpha=0.7, 
            edgecolor="black", label="Model", align="center")
    plt.plot(df["bin_center"], df["confidence"], "ro-", label="Confidence", markersize=4)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_metrics(per_class: Dict, output_path: Path) -> None:
    """Plot per-class precision, recall, F1."""
    classes = list(per_class.keys())
    metrics = ["precision", "recall", "f1"]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(classes))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [per_class[c][metric] for c in classes]
        ax.bar(x + i * width - width, values, width, label=metric.capitalize())
    
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Metrics")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(
    checkpoint_path: Path,
    data_dir: Path,
    split: str = "test",
    out_dir: Path = Path("backend/runs/eval"),
    force: bool = False,
) -> Dict:
    """Run full evaluation on test split."""
    
    # Check lock
    if not force and check_test_lock(checkpoint_path):
        raise RuntimeError(
            f"Test split already evaluated for this checkpoint. "
            f"Use --force to re-run (not recommended)."
        )
    
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Evaluating {checkpoint_path} on {split} split...")

    # Load checkpoint
    model, checkpoint = load_checkpoint(checkpoint_path)
    validate_checkpoint_for_inference(checkpoint)
    
    device = get_device(str(checkpoint.get("config", {}).get("device", "auto")))
    model = model.to(device)
    model.eval()

    # Load data
    splits = load_splits(data_dir / "splits.json")
    df = load_metadata(data_dir / "metadata.csv", [data_dir / "images"])
    verify_splits(splits, df)

    # Get test data
    if split == "test":
        image_ids = splits.test_image_ids
    elif split == "val":
        image_ids = splits.val_image_ids
    else:
        raise ValueError(f"Unknown split: {split}")

    test_df = df[df["image_id"].isin(image_ids)].reset_index(drop=True)
    logger.info(f"Test set: {len(test_df)} images, {test_df['lesion_id'].nunique()} lesions")

    # Dataset and loader
    test_ds = HamDataset(test_df, transform=eval_transform(), is_train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4)

    # Inference with TTA
    all_logits = []
    all_labels = []
    all_image_ids = []

    with torch.inference_mode():
        for images, labels, image_ids in tqdm(test_loader, desc="Inference"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            views = tta_views(images)
            batch_size = views.size(0)
            views = views.view(-1, *views.shape[2:])
            view_logits = model(views)
            view_logits = view_logits.view(batch_size, 8, -1)
            logits = tta_logits_mean(view_logits)
            
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_image_ids.extend(image_ids)

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)

    # Apply temperature
    temperature = checkpoint["temperature"]
    logits = apply_temperature(logits, temperature)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    # Compute metrics
    metrics = compute_all_metrics(probs, labels, logits)

    # Risk tier distribution
    thresholds = checkpoint["thresholds"]
    risk_tiers = []
    review_probs = []
    for i in range(len(probs)):
        entropy = -(probs[i] * np.log(probs[i] + 1e-10)).sum()
        tier, _, rp = classify_risk(probs[i], entropy, thresholds)
        risk_tiers.append(tier.value)
        review_probs.append(rp)

    metrics["risk_distribution"] = pd.Series(risk_tiers).value_counts().to_dict()
    metrics["avg_review_probability"] = float(np.mean(review_probs))

    # Bootstrap CIs
    lesion_ids = test_df["lesion_id"].values
    ci = bootstrap_ci_clustered(
        lambda p, l: f1_score(l, p.argmax(axis=1), average="macro", zero_division=0),
        probs, labels, lesion_ids
    )
    metrics["bootstrap_ci"] = ci

    # Slice analysis
    metrics["slice_analysis"] = slice_analysis(probs, labels, test_df)

    # Baselines
    metrics["baselines"] = baseline_metrics(labels)

    # Save metrics JSON
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Saved metrics to {metrics_path}")

    # Generate plots
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        np.array(metrics["confusion_matrix_normalized"]),
        out_dir / "confusion_matrix.png"
    )
    plot_reliability_diagram(
        metrics["calibration"]["reliability_diagram"],
        out_dir / "reliability_diagram.png"
    )
    plot_per_class_metrics(
        metrics["per_class"],
        out_dir / "per_class_metrics.png"
    )

    # Generate eval report markdown
    generate_eval_report(metrics, checkpoint, out_dir / "eval_report.md", split)

    # Set lock
    set_test_lock(checkpoint_path)

    return metrics


def generate_eval_report(
    metrics: Dict,
    checkpoint: Dict,
    output_path: Path,
    split: str,
) -> None:
    """Generate markdown evaluation report."""
    lines = []
    lines.append(f"# Evaluation Report: {split.upper()} Split")
    lines.append("")
    lines.append(f"**Checkpoint:** `{checkpoint.get('git_hash', 'unknown')}` @ {checkpoint.get('created_at', 'unknown')}")
    lines.append(f"**Model:** EfficientNet-B0 (pretrained: {checkpoint.get('pretrained_tag', 'unknown')})")
    lines.append(f"**Best Val Macro-F1:** {checkpoint.get('best_val_macro_f1', 'N/A'):.4f}")
    lines.append(f"**Temperature:** {checkpoint.get('temperature', 'N/A'):.4f}")
    lines.append(f"**Thresholds:** {checkpoint.get('thresholds', {})}")
    lines.append("")
    
    # Aggregate metrics
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(f"- **Macro F1:** {metrics['macro_f1']:.4f}")
    lines.append(f"- **Weighted F1:** {metrics['weighted_f1']:.4f}")
    lines.append(f"- **Balanced Accuracy:** {metrics['balanced_accuracy']:.4f}")
    if metrics['macro_roc_auc']:
        lines.append(f"- **Macro ROC-AUC:** {metrics['macro_roc_auc']:.4f}")
    lines.append("")
    
    # Bootstrap CI
    if "bootstrap_ci" in metrics:
        lines.append("## Bootstrap Confidence Intervals (Clustered by Lesion, 2000 resamples)")
        lines.append("")
        for metric, (low, high) in metrics["bootstrap_ci"].items():
            if low is not None:
                lines.append(f"- **{metric}:** [{low:.4f}, {high:.4f}]")
            else:
                lines.append(f"- **{metric}:** Insufficient samples")
        lines.append("")
    
    # Per-class metrics
    lines.append("## Per-Class Metrics")
    lines.append("")
    lines.append("| Class | Support | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |")
    lines.append("|-------|---------|-----------|--------|-------------|-----|---------|--------|")
    for cls in CLASSES:
        pc = metrics["per_class"][cls]
        roc = pc.get("roc_auc")
        pr = pc.get("pr_auc")
        lines.append(f"| {cls} | {pc['support']} | {pc['precision']:.3f} | {pc['recall']:.3f} | "
                    f"{pc['specificity']:.3f} | {pc['f1']:.3f} | "
                    f"{roc:.3f if roc else 'N/A'} | {pr:.3f if pr else 'N/A'} |")
    lines.append("")
    
    # Confusion matrix
    lines.append("## Confusion Matrix")
    lines.append("")
    lines.append("![Confusion Matrix](confusion_matrix.png)")
    lines.append("")
    
    # Calibration
    lines.append("## Calibration")
    lines.append("")
    lines.append(f"- **ECE (15 bins):** {metrics['calibration']['ece']:.4f}")
    lines.append(f"- **Brier Score:** {metrics['calibration']['brier_score']:.4f}")
    lines.append("")
    lines.append("![Reliability Diagram](reliability_diagram.png)")
    lines.append("")
    
    # Melanoma sensitivity at specificity
    lines.append("## Melanoma Sensitivity at Fixed Specificity")
    lines.append("")
    for k, v in metrics["melanoma_sensitivity_at_specificity"].items():
        if v is not None:
            lines.append(f"- **{k.replace('_', ' ').title()}:** {v:.3f}")
        else:
            lines.append(f"- **{k.replace('_', ' ').title()}:** N/A")
    lines.append("")
    
    # Risk distribution
    lines.append("## Risk Tier Distribution")
    lines.append("")
    for tier, count in metrics.get("risk_distribution", {}).items():
        lines.append(f"- **{tier}:** {count}")
    lines.append("")
    
    # Slice analysis
    if "slice_analysis" in metrics and metrics["slice_analysis"]:
        lines.append("## Slice Analysis (min 30 samples)")
        lines.append("")
        lines.append("| Slice | N | Macro F1 | Balanced Acc |")
        lines.append("|-------|---|----------|--------------|")
        for slice_name, vals in metrics["slice_analysis"].items():
            lines.append(f"| {slice_name} | {vals['n']} | {vals['macro_f1']:.3f} | {vals['balanced_acc']:.3f} |")
        lines.append("")
    
    # Baselines
    lines.append("## Baselines")
    lines.append("")
    for name, vals in metrics.get("baselines", {}).items():
        lines.append(f"### {name.replace('_', ' ').title()}")
        for k, v in vals.items():
            lines.append(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}")
        lines.append("")
    
    # Limitations
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Educational prototype only. Not a medical device.")
    lines.append("- Trained on HAM10000 (dermoscopic images from two sites, limited skin-tone diversity).")
    lines.append("- No patient-level split (residual leakage possible via same patient across sites).")
    lines.append("- Rare classes (df, vasc) have limited test samples (~16-20), metrics are indicative only.")
    lines.append("- Phone photos and non-dermoscopic images are out of distribution.")
    lines.append("")
    
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    
    logger.info(f"Saved evaluation report to {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate Lesion Lens model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--out", type=Path, default=Path("backend/runs/eval"))
    parser.add_argument("--force", action="store_true", help="Re-run evaluation even if already done")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    evaluate(args.checkpoint, args.data, args.split, args.out, args.force)


if __name__ == "__main__":
    main()