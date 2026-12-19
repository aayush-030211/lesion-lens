#!/usr/bin/env python3
"""
Generate synthetic fixture data for smoke testing.

Creates ~200 images across 7 classes with 1-3 images per lesion,
plus a matching metadata CSV. Used when HAM10000 is not available.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.constants import CLASSES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Class-specific visual characteristics for synthetic images
CLASS_PROPERTIES = {
    "akiec": {"base_color": (180, 120, 100), "pattern": "rough", "border": "irregular"},
    "bcc": {"base_color": (200, 150, 130), "pattern": "pearly", "border": "rolled"},
    "bkl": {"base_color": (160, 140, 120), "pattern": "stuck-on", "border": "sharp"},
    "df": {"base_color": (140, 100, 80), "pattern": "central-scar", "border": "smooth"},
    "mel": {"base_color": (100, 60, 40), "pattern": "asymmetric", "border": "irregular"},
    "nv": {"base_color": (120, 90, 70), "pattern": "reticular", "border": "regular"},
    "vasc": {"base_color": (180, 80, 80), "pattern": "lacunar", "border": "diffuse"},
}


def generate_lesion_image(
    class_name: str,
    size: Tuple[int, int] = (400, 300),
    seed: int = 0,
) -> Image.Image:
    """Generate a synthetic dermoscopic-like image for a given class."""
    np.random.seed(seed)
    props = CLASS_PROPERTIES[class_name]
    base_color = np.array(props["base_color"], dtype=np.float32)
    
    # Create base image with noise
    img_array = np.random.normal(base_color, 25, (*size[::-1], 3)).astype(np.uint8)
    
    # Add class-specific patterns
    center = (size[0] // 2, size[1] // 2)
    
    if props["pattern"] == "reticular":
        # Reticular network (nv)
        for i in range(10):
            angle = np.random.uniform(0, 2*np.pi)
            length = np.random.randint(50, 150)
            end = (int(center[0] + length * np.cos(angle)), int(center[1] + length * np.sin(angle)))
            color = tuple(np.clip(base_color + np.random.randint(-30, 30, 3), 0, 255).astype(int))
            cv2.line(img_array, center, end, color, 1)
    
    elif props["pattern"] == "asymmetric":
        # Asymmetric blotches (mel)
        for i in range(5):
            cx = np.random.randint(50, size[0]-50)
            cy = np.random.randint(50, size[1]-50)
            radius = np.random.randint(20, 60)
            color = tuple(np.clip(base_color + np.random.randint(-40, 20, 3), 0, 255).astype(int))
            cv2.circle(img_array, (cx, cy), radius, color, -1)
    
    elif props["pattern"] == "rough":
        # Rough texture (akiec)
        noise = np.random.randint(-30, 30, img_array.shape)
        img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    elif props["pattern"] == "pearly":
        # Pearly appearance (bcc)
        for i in range(8):
            cx = np.random.randint(80, size[0]-80)
            cy = np.random.randint(80, size[1]-80)
            radius = np.random.randint(10, 30)
            color = tuple(np.clip(base_color + np.random.randint(0, 40, 3), 0, 255).astype(int))
            cv2.circle(img_array, (cx, cy), radius, color, -1)
    
    elif props["pattern"] == "stuck-on":
        # Stuck-on appearance (bkl)
        cx, cy = center
        radius = min(size) // 3
        color = tuple(np.clip(base_color + np.random.randint(-20, 20, 3), 0, 255).astype(int))
        cv2.circle(img_array, (cx, cy), radius, color, -1)
        # Add "horn cysts"
        for i in range(6):
            cx2 = np.random.randint(cx - radius//2, cx + radius//2)
            cy2 = np.random.randint(cy - radius//2, cy + radius//2)
            cv2.circle(img_array, (cx2, cy2), np.random.randint(3, 8), 
                      tuple(np.clip(base_color - 30, 0, 255).astype(int)), -1)
    
    elif props["pattern"] == "central-scar":
        # Central scar (df)
        cx, cy = center
        cv2.circle(img_array, (cx, cy), min(size)//4, 
                  tuple(np.clip(base_color - 40, 0, 255).astype(int)), -1)
        # Peripheral pigment
        for angle in np.linspace(0, 2*np.pi, 12):
            cx2 = int(cx + (min(size)//3) * 0.8 * np.cos(angle))
            cy2 = int(cy + (min(size)//3) * 0.8 * np.sin(angle))
            cv2.circle(img_array, (cx2, cy2), np.random.randint(5, 15),
                      tuple(np.clip(base_color + np.random.randint(-20, 20, 3), 0, 255).astype(int)), -1)
    
    elif props["pattern"] == "lacunar":
        # Lacunar pattern (vasc)
        for i in range(15):
            cx = np.random.randint(50, size[0]-50)
            cy = np.random.randint(50, size[1]-50)
            radius = np.random.randint(5, 20)
            color = tuple(np.clip(base_color + np.random.randint(-30, 30, 3), 0, 255).astype(int))
            cv2.circle(img_array, (cx, cy), radius, color, -1)
    
    # Add vignette (common in dermoscopy)
    y, x = np.ogrid[:size[1], :size[0]]
    center_y, center_x = size[1]//2, size[0]//2
    dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    vignette = 1 - 0.3 * (dist / max_dist)
    img_array = (img_array * vignette[..., np.newaxis]).astype(np.uint8)
    
    # Add some gel bubbles / artifacts
    for i in range(np.random.randint(0, 4)):
        bx = np.random.randint(20, size[0]-20)
        by = np.random.randint(20, size[1]-20)
        br = np.random.randint(3, 12)
        cv2.circle(img_array, (bx, by), br, (255, 255, 255), 1)
    
    return Image.fromarray(img_array, "RGB")


def generate_fixture(
    output_dir: Path,
    n_images: int = 200,
    n_classes: int = 7,
    seed: int = 42,
) -> None:
    """Generate synthetic fixture dataset."""
    np.random.seed(seed)
    
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine images per class (roughly matching HAM10000 distribution)
    class_ratios = {
        "nv": 0.67,
        "mel": 0.11,
        "bkl": 0.11,
        "bcc": 0.05,
        "akiec": 0.03,
        "vasc": 0.014,
        "df": 0.011,
    }
    
    # Normalize to selected classes
    selected_classes = CLASSES[:n_classes]
    total_ratio = sum(class_ratios[c] for c in selected_classes)
    class_counts = {}
    for cls in selected_classes:
        class_counts[cls] = max(1, int(n_images * class_ratios[cls] / total_ratio))
    
    # Adjust to match n_images
    while sum(class_counts.values()) < n_images:
        for cls in selected_classes:
            if sum(class_counts.values()) >= n_images:
                break
            class_counts[cls] += 1
    
    logger.info(f"Generating {sum(class_counts.values())} images across {len(selected_classes)} classes")
    for cls, count in class_counts.items():
        logger.info(f"  {cls}: {count}")
    
    # Generate lesions (1-3 images per lesion)
    metadata_rows = []
    image_id = 0
    lesion_id = 0
    
    for cls in selected_classes:
        n_cls_images = class_counts[cls]
        # Create lesions with 1-3 images each
        remaining = n_cls_images
        while remaining > 0:
            n_imgs_this_lesion = min(np.random.randint(1, 4), remaining)
            lesion_id_str = f"lesion_{lesion_id:04d}"
            
            for img_idx in range(n_imgs_this_lesion):
                image_id_str = f"img_{image_id:04d}"
                file_name = f"{lesion_id_str}_{image_id_str}.jpg"
                file_path = images_dir / file_name
                
                # Generate image with unique seed per image
                img_seed = seed + image_id * 1000 + lesion_id * 100
                img = generate_lesion_image(cls, seed=img_seed)
                img.save(file_path, "JPEG", quality=90)
                
                metadata_rows.append({
                    "lesion_id": lesion_id_str,
                    "image_id": image_id_str,
                    "dx": cls,
                    "dx_type": np.random.choice(["histo", "follow_up", "consensus", "confocal"], 
                                                 p=[0.53, 0.2, 0.2, 0.07]),
                    "age": np.random.randint(20, 90),
                    "sex": np.random.choice(["male", "female"]),
                    "localization": np.random.choice([
                        "back", "chest", "abdomen", "upper extremity", 
                        "lower extremity", "face", "scalp", "neck"
                    ]),
                })
                
                image_id += 1
                remaining -= 1
            
            lesion_id += 1
    
    # Write metadata CSV
    import pandas as pd
    df = pd.DataFrame(metadata_rows)
    metadata_path = output_dir / "metadata.csv"
    df.to_csv(metadata_path, index=False)
    
    logger.info(f"Generated {len(df)} images, {df['lesion_id'].nunique()} lesions")
    logger.info(f"Metadata saved to {metadata_path}")
    logger.info(f"Images saved to {images_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic fixture data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--classes", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_fixture(args.out, args.images, args.classes, args.seed)


if __name__ == "__main__":
    import cv2
    main()