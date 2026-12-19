"""
Training module for Lesion Lens.

Implements two-phase training: head-only then full fine-tune,
with AMP, gradient clipping, early stopping on val macro-F1.
"""

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.constants import CLASSES, REVIEW_GROUP_INDICES
from app.dataset import HamDataset, make_datasets, class_weights, load_splits, verify_splits
from app.model import (
    build_model, get_device, set_backbone_trainable,
    make_checkpoint, save_checkpoint, load_checkpoint, get_framework_versions
)
from app.preprocess import train_transform, eval_transform

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    data_dir: Path
    epochs: int = 40
    head_epochs: int = 3
    lr_head: float = 1e-3
    lr_backbone: float = 2e-4
    weight_decay: float = 1e-2
    batch_size: int = 32
    seed: int = 42
    weights_scheme: str = "effective_number"
    deterministic: bool = False
    smoke: bool = False
    out_path: Path = Path("backend/checkpoints/best.pt")
    resume_path: Optional[Path] = None
    search_trials: int = 0
    final_seeds: int = 3


# ──────────────────────────────────────────────────────────────────────────────
# Seeding
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """Worker init function for DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute macro-F1, per-class recall, etc."""
    preds = logits.argmax(axis=1)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    per_class_recall = {}
    for i, cls in enumerate(CLASSES):
        mask = labels == i
        if mask.sum() > 0:
            per_class_recall[cls] = (preds[mask] == i).mean()
        else:
            per_class_recall[cls] = 0.0
    return {
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Training / Validation loops
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[float, Dict[str, float]]:
    """One training epoch with AMP."""
    model.train()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    for images, labels, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type != "cpu"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    metrics = compute_metrics(logits, labels)
    return avg_loss, metrics


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float16,
    tta: bool = True,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """Validation with optional TTA. Returns loss, metrics, logits, labels."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    from app.preprocess import tta_views, tta_logits_mean

    for images, labels, _ in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type != "cpu"):
            if tta:
                # TTA: 8 views per image
                batch_size = images.size(0)
                views = tta_views(images)  # [B, 8, C, H, W]
                views = views.view(-1, *views.shape[2:])  # [B*8, C, H, W]
                view_logits = model(views)  # [B*8, num_classes]
                view_logits = view_logits.view(batch_size, 8, -1)  # [B, 8, num_classes]
                logits = tta_logits_mean(view_logits)  # [B, num_classes]
            else:
                logits = model(images)

            loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    metrics = compute_metrics(logits, labels)
    return avg_loss, metrics, logits, labels


# ──────────────────────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────────────────────

def train(config: TrainConfig) -> Dict[str, Any]:
    """Run training with the given config."""
    set_seed(config.seed, config.deterministic)

    device = get_device(str(settings.device))
    logger.info(f"Device: {device}")

    # Load splits
    splits_path = config.data_dir / "splits.json"
    splits = load_splits(splits_path)

    # Verify splits match current data
    from app.dataset import load_metadata
    df = load_metadata(config.data_dir / "metadata.csv", [config.data_dir / "images"])
    verify_splits(splits, df)

    # Create datasets
    train_df = df[df["image_id"].isin(splits.train_image_ids)].reset_index(drop=True)
    val_df = df[df["image_id"].isin(splits.val_image_ids)].reset_index(drop=True)

    if config.smoke:
        # Use small subset for smoke test
        train_df = train_df.sample(n=min(200, len(train_df)), random_state=config.seed)
        val_df = val_df.sample(n=min(50, len(val_df)), random_state=config.seed)

    train_ds, val_ds, _ = make_datasets(train_df, val_df, val_df)

    # DataLoaders
    g = torch.Generator()
    g.manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # Model
    model = build_model(pretrained=True).to(device)
    model = model.to(memory_format=torch.channels_last)

    # Class weights
    weights = class_weights(train_df, scheme=config.weights_scheme).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    # Phase A: Head only
    logger.info("=== Phase A: Head only (3 epochs) ===")
    set_backbone_trainable(model, False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(head_params, lr=config.lr_head, weight_decay=config.weight_decay)

    for epoch in range(config.head_epochs):
        train_loss, train_metrics = train_epoch(model, train_loader, optimizer, criterion, 
                                                 torch.amp.GradScaler(), device)
        val_loss, val_metrics, _, _ = validate(model, val_loader, criterion, device)
        logger.info(f"Epoch {epoch+1}/{config.head_epochs} | "
                    f"Train loss: {train_loss:.4f} macro-F1: {train_metrics['macro_f1']:.4f} | "
                    f"Val loss: {val_loss:.4f} macro-F1: {val_metrics['macro_f1']:.4f}")

    # Phase B: Full fine-tune
    logger.info("=== Phase B: Full fine-tune ===")
    set_backbone_trainable(model, True)
    
    # Param groups with different LRs
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "classifier" in name or "bn2" in name or "conv_head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = AdamW([
        {"params": backbone_params, "lr": config.lr_backbone, "weight_decay": config.weight_decay},
        {"params": head_params, "lr": config.lr_head, "weight_decay": config.weight_decay},
    ])

    # Scheduler: warmup + cosine
    total_steps = len(train_loader) * (config.epochs - config.head_epochs)
    warmup_steps = len(train_loader) * 2
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

    scaler = torch.amp.GradScaler()
    best_val_f1 = 0.0
    patience = 8
    patience_counter = 0
    best_state = None
    best_epoch = 0

    run_dir = Path("backend/runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(config.head_epochs, config.epochs):
        epoch_start = time.time()
        
        train_loss, train_metrics = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_metrics, _, _ = validate(model, val_loader, criterion, device)
        
        scheduler.step()

        val_f1 = val_metrics["macro_f1"]
        logger.info(f"Epoch {epoch+1}/{config.epochs} | "
                    f"Train loss: {train_loss:.4f} macro-F1: {train_metrics['macro_f1']:.4f} | "
                    f"Val loss: {val_loss:.4f} macro-F1: {val_f1:.4f} | "
                    f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                    f"Time: {time.time() - epoch_start:.1f}s")

        # Log to file
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "lr_head": optimizer.param_groups[1]["lr"],
            }) + "\n")

        # Checkpoint on best val macro-F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"  → New best val macro-F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1} (patience {patience})")
                break

    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibration and threshold tuning on validation set
    logger.info("Fitting temperature and tuning thresholds on validation set...")
    from app.calibration import fit_temperature, tune_thresholds, collect_serving_logits
    temperature = fit_temperature(model, val_loader, device)
    thresholds = tune_thresholds(model, val_loader, device)

    # Final checkpoint
    config_dict = {
        "epochs": config.epochs,
        "head_epochs": config.head_epochs,
        "lr_head": config.lr_head,
        "lr_backbone": config.lr_backbone,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "weights_scheme": config.weights_scheme,
        "deterministic": config.deterministic,
    }

    checkpoint = make_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=best_epoch,
        best_val_macro_f1=best_val_f1,
        temperature=temperature,
        thresholds=thresholds,
        seed=config.seed,
        data_hash=splits.metadata_sha256,
        config=config_dict,
    )

    save_checkpoint(checkpoint, config.out_path)

    return {
        "best_val_macro_f1": best_val_f1,
        "best_epoch": best_epoch,
        "checkpoint_path": str(config.out_path),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Hyperparameter search
# ──────────────────────────────────────────────────────────────────────────────

def random_search(config: TrainConfig, n_trials: int) -> Dict[str, Any]:
    """Random hyperparameter search."""
    import random
    
    param_space = {
        "lr_head": (5e-4, 5e-3),
        "lr_backbone": (5e-5, 5e-4),
        "weight_decay": (1e-3, 1e-1),
        "weights_scheme": ["effective_number", "inverse_sqrt"],
    }

    best_trial = None
    best_f1 = 0.0

    for trial in range(n_trials):
        trial_seed = config.seed + trial + 1000
        set_seed(trial_seed, config.deterministic)

        trial_config = TrainConfig(
            data_dir=config.data_dir,
            epochs=min(config.epochs, 20),  # Shorter for search
            head_epochs=config.head_epochs,
            lr_head=10**random.uniform(np.log10(param_space["lr_head"][0]), np.log10(param_space["lr_head"][1])),
            lr_backbone=10**random.uniform(np.log10(param_space["lr_backbone"][0]), np.log10(param_space["lr_backbone"][1])),
            weight_decay=10**random.uniform(np.log10(param_space["weight_decay"][0]), np.log10(param_space["weight_decay"][1])),
            batch_size=config.batch_size,
            seed=trial_seed,
            weights_scheme=random.choice(param_space["weights_scheme"]),
            deterministic=config.deterministic,
            smoke=config.smoke,
            out_path=config.out_path.parent / f"search_trial_{trial}.pt",
        )

        logger.info(f"Trial {trial+1}/{n_trials}: lr_head={trial_config.lr_head:.2e}, "
                    f"lr_backbone={trial_config.lr_backbone:.2e}, "
                    f"wd={trial_config.weight_decay:.2e}, scheme={trial_config.weights_scheme}")

        result = train(trial_config)
        
        if result["best_val_macro_f1"] > best_f1:
            best_f1 = result["best_val_macro_f1"]
            best_trial = trial_config
            logger.info(f"  → New best: {best_f1:.4f}")

    logger.info(f"Best trial: {best_trial}")
    return {"best_config": asdict(best_trial), "best_val_macro_f1": best_f1}


def train_multiple_seeds(config: TrainConfig, n_seeds: int) -> Dict[str, Any]:
    """Retrain best config with multiple seeds and report mean/std."""
    results = []
    for i in range(n_seeds):
        seed = config.seed + i * 100
        logger.info(f"=== Seed {seed} ({i+1}/{n_seeds}) ===")
        trial_config = TrainConfig(**{**asdict(config), "seed": seed})
        result = train(trial_config)
        results.append(result["best_val_macro_f1"])

    mean_f1 = np.mean(results)
    std_f1 = np.std(results)
    logger.info(f"Multi-seed results: {results}")
    logger.info(f"Mean: {mean_f1:.4f} ± {std_f1:.4f}")

    return {
        "seeds_results": results,
        "mean_val_macro_f1": float(mean_f1),
        "std_val_macro_f1": float(std_f1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Lesion Lens model")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=2e-4)
    parser.add_argument("--wd", "--weight-decay", type=float, default=1e-2, dest="weight_decay")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights-scheme", choices=["effective_number", "inverse_sqrt"], default="effective_number")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("backend/checkpoints/best.pt"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--search", type=int, default=0, help="Number of random search trials")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds for final training")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    config = TrainConfig(
        data_dir=args.data,
        epochs=args.epochs,
        head_epochs=args.head_epochs,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        seed=args.seed,
        weights_scheme=args.weights_scheme,
        deterministic=args.deterministic,
        smoke=args.smoke,
        out_path=args.out,
        resume_path=args.resume,
        search_trials=args.search,
        final_seeds=args.seeds,
    )

    if args.search > 0:
        random_search(config, args.search)
    elif args.seeds > 1:
        train_multiple_seeds(config, args.seeds)
    else:
        train(config)


if __name__ == "__main__":
    main()