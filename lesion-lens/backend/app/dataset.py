"""
Dataset module for Lesion Lens.

Handles HAM10000 metadata loading, lesion-level stratified splits,
leakage detection, and PyTorch Dataset classes.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from app.constants import CLASSES, CLASS_NAMES
from app.preprocess import load_image_rgb, eval_transform, train_transform

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SplitInfo:
    seed: int
    metadata_sha256: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    train_image_ids: List[str]
    val_image_ids: List[str]
    test_image_ids: List[str]
    train_class_counts: Dict[str, int]
    val_class_counts: Dict[str, int]
    test_class_counts: Dict[str, int]
    created_at: str


@dataclass
class LeakageReport:
    lesion_overlap_train_val: int
    lesion_overlap_train_test: int
    lesion_overlap_val_test: int
    image_overlap_train_val: int
    image_overlap_train_test: int
    image_overlap_val_test: int
    near_duplicate_pairs: List[Dict]
    class_presence: Dict[str, Dict[str, bool]]
    min_counts_ok: bool


# ──────────────────────────────────────────────────────────────────────────────
# Metadata loading and validation
# ──────────────────────────────────────────────────────────────────────────────

REQUIRED_COLUMNS = ["lesion_id", "image_id", "dx", "dx_type", "age", "sex", "localization"]

VALID_CLASSES = set(CLASSES)
VALID_DX_TYPES = {"histo", "follow_up", "consensus", "confocal"}

def load_metadata(csv_path: Path, image_dirs: List[Path]) -> pd.DataFrame:
    """
    Load and validate HAM10000 metadata.
    Validates that each image_id resolves to exactly one file
    and each lesion_id maps to exactly one dx.
    """
    df = pd.read_csv(csv_path)

    # Check required columns
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Validate classes
    invalid_dx = set(df["dx"].unique()) - VALID_CLASSES
    if invalid_dx:
        raise ValueError(f"Invalid dx values: {invalid_dx}")

    # Validate dx_type
    invalid_dx_type = set(df["dx_type"].dropna().unique()) - VALID_DX_TYPES
    if invalid_dx_type:
        logger.warning(f"Unexpected dx_type values: {invalid_dx_type}")

    # Resolve image paths
    def resolve_path(image_id: str) -> Optional[Path]:
        for img_dir in image_dirs:
            for ext in (".jpg", ".jpeg", ".png"):
                path = img_dir / f"{image_id}{ext}"
                if path.exists():
                    return path
        return None

    df["image_path"] = df["image_id"].apply(resolve_path)
    missing_images = df[df["image_path"].isna()]
    if len(missing_images) > 0:
        raise ValueError(f"{len(missing_images)} image_ids not found in image directories")

    # Verify each image_id resolves to exactly one file
    # (already guaranteed by our resolution logic, but double-check)
    dup_check = df.groupby("image_id")["image_path"].nunique()
    if (dup_check > 1).any():
        raise ValueError("Some image_ids resolve to multiple files")

    # Verify each lesion_id has exactly one dx
    lesion_dx = df.groupby("lesion_id")["dx"].nunique()
    if (lesion_dx > 1).any():
        bad_lesions = lesion_dx[lesion_dx > 1].index.tolist()
        raise ValueError(f"Lesions with multiple dx: {bad_lesions}")

    # Log counts
    logger.info(f"Loaded {len(df)} images, {df['lesion_id'].nunique()} unique lesions")
    logger.info(f"Class distribution:\n{df['dx'].value_counts()}")
    logger.info(f"dx_type distribution:\n{df['dx_type'].value_counts()}")

    return df


def compute_metadata_sha256(df: pd.DataFrame) -> str:
    """Compute SHA-256 of metadata relevant to splits."""
    # Hash the sorted lesion_id, image_id, dx triples
    relevant = df[["lesion_id", "image_id", "dx"]].sort_values(["lesion_id", "image_id"])
    content = relevant.to_csv(index=False).encode()
    return hashlib.sha256(content).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# Lesion-level stratified splitting
# ──────────────────────────────────────────────────────────────────────────────

def split_by_lesion(df: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Two-stage StratifiedGroupKFold split on lesion_id.
    Stage 1: 7 folds → 1 test (≈14.3%)
    Stage 2: 6 folds on remainder → 1 val (≈14.3% of total), rest train (≈71.4%)
    Returns (train_df, val_df, test_df) with reset indices.
    """
    # Stage 1: test split
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, df["dx"], groups=df["lesion_id"]))
    trainval = df.iloc[trainval_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    # Stage 2: val split from trainval
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train_idx, val_idx = next(inner.split(trainval, trainval["dx"], groups=trainval["lesion_id"]))
    train = trainval.iloc[train_idx].reset_index(drop=True)
    val = trainval.iloc[val_idx].reset_index(drop=True)

    # Log realized ratios
    total = len(df)
    logger.info(f"Split ratios - Train: {len(train)/total:.3f}, Val: {len(val)/total:.3f}, Test: {len(test)/total:.3f}")
    logger.info(f"Train classes:\n{train['dx'].value_counts()}")
    logger.info(f"Val classes:\n{val['dx'].value_counts()}")
    logger.info(f"Test classes:\n{test['dx'].value_counts()}")

    return train, val, test


def score_split_seed(df: pd.DataFrame, seed: int) -> float:
    """
    Score a seed by maximum relative deviation of per-class share from global share.
    Lower is better. Evaluates at both image and lesion level.
    """
    train, val, test = split_by_lesion(df, seed)

    global_share_img = df["dx"].value_counts(normalize=True)
    global_share_lesion = df.drop_duplicates("lesion_id")["dx"].value_counts(normalize=True)

    max_dev = 0.0
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        share_img = split_df["dx"].value_counts(normalize=True)
        share_lesion = split_df.drop_duplicates("lesion_id")["dx"].value_counts(normalize=True)

        for cls in CLASSES:
            g_img = global_share_img.get(cls, 0)
            g_les = global_share_lesion.get(cls, 0)
            s_img = share_img.get(cls, 0)
            s_les = share_lesion.get(cls, 0)

            if g_img > 0:
                dev_img = abs(s_img - g_img) / g_img
                max_dev = max(max_dev, dev_img)
            if g_les > 0:
                dev_les = abs(s_les - g_les) / g_les
                max_dev = max(max_dev, dev_les)

    return max_dev


def search_split_seed(df: pd.DataFrame, seeds: range = range(50)) -> int:
    """Find the best seed among the given range."""
    best_seed = None
    best_score = float("inf")

    for seed in seeds:
        score = score_split_seed(df, seed)
        logger.debug(f"Seed {seed}: max relative deviation = {score:.4f}")
        if score < best_score:
            best_score = score
            best_seed = seed

    logger.info(f"Best seed: {best_seed} (score: {best_score:.4f})")
    return best_seed


# ──────────────────────────────────────────────────────────────────────────────
# Split serialization and verification
# ──────────────────────────────────────────────────────────────────────────────

def write_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    metadata_sha256: str,
    seed: int,
    output_path: Path,
) -> SplitInfo:
    """Write splits.json with all verification info."""
    info = SplitInfo(
        seed=seed,
        metadata_sha256=metadata_sha256,
        train_ratio=len(train) / (len(train) + len(val) + len(test)),
        val_ratio=len(val) / (len(train) + len(val) + len(test)),
        test_ratio=len(test) / (len(train) + len(val) + len(test)),
        train_image_ids=train["image_id"].tolist(),
        val_image_ids=val["image_id"].tolist(),
        test_image_ids=test["image_id"].tolist(),
        train_class_counts=train["dx"].value_counts().to_dict(),
        val_class_counts=val["dx"].value_counts().to_dict(),
        test_class_counts=test["dx"].value_counts().to_dict(),
        created_at=datetime.utcnow().isoformat() + "Z",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(asdict(info), f, indent=2)

    logger.info(f"Wrote splits to {output_path}")
    return info


def load_splits(path: Path) -> SplitInfo:
    """Load and validate splits.json."""
    with open(path) as f:
        data = json.load(f)
    return SplitInfo(**data)


def verify_splits(splits: SplitInfo, df: pd.DataFrame) -> LeakageReport:
    """
    Comprehensive leakage and quality verification.
    Returns LeakageReport with all checks.
    """
    # Check metadata hash
    current_hash = compute_metadata_sha256(df)
    if current_hash != splits.metadata_sha256:
        raise ValueError(
            f"Metadata hash mismatch! Expected {splits.metadata_sha256}, got {current_hash}. "
            "Data has changed since splits were created."
        )

    # Build sets
    train_lesions = set(df[df["image_id"].isin(splits.train_image_ids)]["lesion_id"])
    val_lesions = set(df[df["image_id"].isin(splits.val_image_ids)]["lesion_id"])
    test_lesions = set(df[df["image_id"].isin(splits.test_image_ids)]["lesion_id"])

    train_images = set(splits.train_image_ids)
    val_images = set(splits.val_image_ids)
    test_images = set(splits.test_image_ids)

    # Lesion overlap
    lesion_overlap_train_val = len(train_lesions & val_lesions)
    lesion_overlap_train_test = len(train_lesions & test_lesions)
    lesion_overlap_val_test = len(val_lesions & test_lesions)

    # Image overlap
    image_overlap_train_val = len(train_images & val_images)
    image_overlap_train_test = len(train_images & test_images)
    image_overlap_val_test = len(val_images & test_images)

    # Class presence
    class_presence = {}
    for cls in CLASSES:
        class_presence[cls] = {
            "train": cls in splits.train_class_counts,
            "val": cls in splits.val_class_counts,
            "test": cls in splits.test_class_counts,
        }

    # Minimum counts for rare classes (df, vasc)
    min_counts_ok = all(
        splits.val_class_counts.get(cls, 0) >= 15 and splits.test_class_counts.get(cls, 0) >= 15
        for cls in ["df", "vasc"]
    )

    # Near-duplicate scan (dHash)
    near_duplicate_pairs = find_near_duplicates(df, splits)

    return LeakageReport(
        lesion_overlap_train_val=lesion_overlap_train_val,
        lesion_overlap_train_test=lesion_overlap_train_test,
        lesion_overlap_val_test=lesion_overlap_val_test,
        image_overlap_train_val=image_overlap_train_val,
        image_overlap_train_test=image_overlap_train_test,
        image_overlap_val_test=image_overlap_val_test,
        near_duplicate_pairs=near_duplicate_pairs,
        class_presence=class_presence,
        min_counts_ok=min_counts_ok,
    )


def find_near_duplicates(df: pd.DataFrame, splits: SplitInfo, threshold: int = 4) -> List[Dict]:
    """
    Find near-duplicate images across splits using perceptual hash (dHash).
    Returns list of pairs with Hamming distance <= threshold.
    """
    try:
        import imagehash
    except ImportError:
        logger.warning("imagehash not available, skipping near-duplicate scan")
        return []

    # Compute hashes for all images
    hashes = {}
    for _, row in df.iterrows():
        try:
            img = load_image_rgb(row["image_path"])
            # Resize to 9x8 for dHash
            img_small = img.resize((9, 8), Image.Resampling.LANCZOS).convert("L")
            h = imagehash.dhash(img_small)
            hashes[row["image_id"]] = h
        except Exception as e:
            logger.warning(f"Failed to hash {row['image_id']}: {e}")

    # Compare across splits
    split_map = {}
    for img_id in splits.train_image_ids:
        split_map[img_id] = "train"
    for img_id in splits.val_image_ids:
        split_map[img_id] = "val"
    for img_id in splits.test_image_ids:
        split_map[img_id] = "test"

    pairs = []
    img_ids = list(hashes.keys())
    for i, id1 in enumerate(img_ids):
        for id2 in img_ids[i+1:]:
            if split_map.get(id1) != split_map.get(id2):
                dist = hashes[id1] - hashes[id2]
                if dist <= threshold:
                    pairs.append({
                        "image_id_1": id1,
                        "split_1": split_map[id1],
                        "image_id_2": id2,
                        "split_2": split_map[id2],
                        "hamming_distance": int(dist),
                    })

    logger.info(f"Found {len(pairs)} near-duplicate pairs across splits (threshold={threshold})")
    return pairs


# ──────────────────────────────────────────────────────────────────────────────
# Class weights
# ──────────────────────────────────────────────────────────────────────────────

def class_weights(
    train_df: pd.DataFrame,
    scheme: Literal["effective_number", "inverse_sqrt"] = "effective_number",
    beta: float = 0.999,
) -> torch.Tensor:
    """
    Compute class weights from training set only.
    Args:
        train_df: Training DataFrame
        scheme: "effective_number" (class-balanced loss) or "inverse_sqrt"
        beta: for effective_number scheme
    Returns:
        Tensor of shape [num_classes] with weights normalized to mean 1
    """
    counts = train_df["dx"].value_counts()
    # Ensure all classes present
    for cls in CLASSES:
        if cls not in counts:
            counts[cls] = 0

    counts = torch.tensor([counts[cls] for cls in CLASSES], dtype=torch.float32)

    if scheme == "effective_number":
        # Class-balanced loss: (1 - beta) / (1 - beta^n)
        effective_num = 1.0 - torch.pow(beta, counts)
        weights = (1.0 - beta) / effective_num
    elif scheme == "inverse_sqrt":
        weights = 1.0 / torch.sqrt(counts.clamp(min=1))
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    # Normalize to mean 1
    weights = weights / weights.mean()
    return weights


# ──────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ──────────────────────────────────────────────────────────────────────────────

class HamDataset(Dataset):
    """HAM10000 dataset with lesion-level indexing."""

    def __init__(self, df: pd.DataFrame, transform=None, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_train = is_train

        # Map class to index
        self.class_to_idx = {cls: i for i, cls in enumerate(CLASSES)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img = load_image_rgb(row["image_path"])
        label = self.class_to_idx[row["dx"]]
        image_id = row["image_id"]

        if self.transform:
            img = self.transform(img)

        return img, label, image_id


def make_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[HamDataset, HamDataset, HamDataset]:
    """Create train/val/test datasets with appropriate transforms."""
    train_ds = HamDataset(train_df, transform=train_transform(), is_train=True)
    val_ds = HamDataset(val_df, transform=eval_transform(), is_train=False)
    test_ds = HamDataset(test_df, transform=eval_transform(), is_train=False)
    return train_ds, val_ds, test_ds


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare HAM10000 splits")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--search-seeds", type=int, default=50)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = load_metadata(args.metadata, args.images)

    if args.seed is None:
        logger.info(f"Searching best seed among {args.search_seeds} seeds...")
        seed = search_split_seed(df, range(args.search_seeds))
    else:
        seed = args.seed

    train, val, test = split_by_lesion(df, seed)
    metadata_hash = compute_metadata_sha256(df)
    splits = write_splits(train, val, test, metadata_hash, seed, args.out)

    # Verify
    report = verify_splits(splits, df)
    if report.lesion_overlap_train_val > 0 or report.lesion_overlap_train_test > 0 or report.lesion_overlap_val_test > 0:
        logger.error("LEAKAGE DETECTED: lesion_id overlap across splits!")
        raise SystemExit(1)

    if not report.min_counts_ok:
        logger.warning("Rare classes (df, vasc) have fewer than 15 samples in val or test")

    if report.near_duplicate_pairs:
        logger.warning(f"Found {len(report.near_duplicate_pairs)} near-duplicate pairs across splits")

    logger.info("Splits verified successfully")


if __name__ == "__main__":
    main()