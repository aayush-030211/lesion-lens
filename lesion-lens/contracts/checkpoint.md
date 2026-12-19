# Checkpoint Format Specification

## Overview
The checkpoint is a PyTorch `.pt` file containing a dictionary with all information needed for inference, reproducibility, and auditing.

## Schema Version
Current: **1**

## Fields

| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | int | Checkpoint format version |
| `state_dict` | dict | Model weights (PyTorch state_dict) |
| `optimizer_state_dict` | dict \| null | Optimizer state (for resume) |
| `epoch` | int | Epoch when checkpoint was saved (1-indexed) |
| `best_val_macro_f1` | float | Best validation macro-F1 achieved |
| `classes` | list[str] | Class codes in fixed order: `["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]` |
| `mean` | list[float] | ImageNet mean: `[0.485, 0.456, 0.406]` |
| `std` | list[float] | ImageNet std: `[0.229, 0.224, 0.225]` |
| `image_size` | int | Input image size (224) |
| `pretrained_tag` | str | TIMM pretrained tag actually loaded |
| `temperature` | float | Temperature scaling parameter |
| `thresholds` | dict | Risk tier thresholds |
| `thresholds.review_threshold` | float | P(review group) threshold |
| `thresholds.low_conf_floor` | float | Max probability floor |
| `thresholds.ood_ceiling` | float | Entropy ceiling for OOD |
| `seed` | int | Training seed |
| `git_hash` | str | Git commit hash (short) |
| `data_hash` | str | SHA-256 of metadata (lesion_id, image_id, dx) |
| `config` | dict | Training configuration |
| `framework_versions` | dict | Key framework versions |
| `created_at` | str | ISO 8601 timestamp |

## Validation Rules
1. `classes` must exactly match `["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]`
2. `mean` and `std` must match ImageNet values
3. `data_hash` must match current metadata for training/eval to proceed
4. `thresholds` must contain all three keys

## Version String Format
`effb0-ham10000-YYYYMMDD-seed{SEED}-{GIT_HASH}`

Example: `effb0-ham10000-20240115-seed42-a1b2c3d`