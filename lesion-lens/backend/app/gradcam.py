"""
Grad-CAM module for Lesion Lens.

Implements Grad-CAM and Grad-CAM++ with sanity checks:
- Model parameter randomization test
- Label randomization test
- Deletion/Insertion curves
- Border ring audit
- Hook leak test
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from app.constants import CLASSES, DEFAULT_CAM_LAYER, CAM_LAYER_ALTERNATIVE
from app.model import get_target_layer, get_feature_map_shape
from app.preprocess import load_image_rgb, eval_transform, compute_sha256

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM Engine
# ──────────────────────────────────────────────────────────────────────────────

class GradCAMEngine:
    """
    Grad-CAM engine with forward/backward hooks.
    Handles hook registration, CAM computation, and cleanup.
    """
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[Tensor] = None
        self.gradients: Optional[Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.activations = None
        self.gradients = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()

    def generate_cam(
        self,
        input_tensor: Tensor,
        target_class: Optional[int] = None,
        use_gradcam_pp: bool = False,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate Grad-CAM or Grad-CAM++ heatmap.
        
        Args:
            input_tensor: [1, 3, H, W] input tensor (requires_grad=True)
            target_class: class index to explain (default: top-1 prediction)
            use_gradcam_pp: whether to use Grad-CAM++ weighting
            
        Returns:
            (cam [H, W] normalized to [0, 1], target_class)
        """
        self.model.eval()
        
        # Forward pass to get activations
        with torch.enable_grad():
            input_tensor.requires_grad_(True)
            output = self.model(input_tensor)
            
            if target_class is None:
                target_class = output.argmax(dim=1).item()
            
            # Zero gradients
            self.model.zero_grad()
            
            # Backward pass for target class
            target_score = output[0, target_class]
            target_score.backward(retain_graph=True)
        
        # Get activations and gradients
        activations = self.activations  # [1, C, H, W]
        gradients = self.gradients      # [1, C, H, W]
        
        if activations is None or gradients is None:
            raise RuntimeError("Hooks did not capture activations/gradients")
        
        # Compute weights
        if use_gradcam_pp:
            # Grad-CAM++: weighted combination with second/third order derivatives
            # Simplified: use alpha weights from Chattopadhyay et al.
            grads = gradients[0]  # [C, H, W]
            acts = activations[0]  # [C, H, W]
            
            # Compute alpha weights
            grads_pow2 = grads ** 2
            grads_pow3 = grads ** 3
            sum_acts = acts.sum(dim=(1, 2), keepdim=True)  # [C, 1, 1]
            eps = 1e-8
            alpha = grads_pow2 / (2 * grads_pow2 + sum_acts * grads_pow3 + eps)
            alpha = alpha / (alpha.sum(dim=(1, 2), keepdim=True) + eps)
            weights = (alpha * F.relu(grads)).sum(dim=(1, 2))  # [C]
        else:
            # Standard Grad-CAM: global average pooling of gradients
            weights = gradients[0].mean(dim=(1, 2))  # [C]
        
        # Weighted combination
        cam = (weights[:, None, None] * activations[0]).sum(dim=0)  # [H, W]
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        
        return cam.cpu().numpy(), target_class


# ──────────────────────────────────────────────────────────────────────────────
# High-level CAM generation
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CAMResult:
    heatmap: np.ndarray          # [H, W] in [0, 1]
    overlay_rgba: np.ndarray     # [H, W, 4] RGBA overlay
    target_class: int
    target_class_name: str
    layer: str
    original_size: Tuple[int, int]


def generate_gradcam(
    model: nn.Module,
    image_bytes: bytes,
    target_class: Optional[int] = None,
    layer_name: str = DEFAULT_CAM_LAYER,
    use_gradcam_pp: bool = False,
    overlay_max_side: int = 1024,
    colormap: int = cv2.COLORMAP_JET,
) -> CAMResult:
    """
    Generate Grad-CAM heatmap and overlay for an image.
    
    Args:
        model: Trained model in eval mode
        image_bytes: Raw image bytes
        target_class: Class to explain (None = top-1)
        layer_name: Target layer name
        use_gradcam_pp: Use Grad-CAM++ variant
        overlay_max_side: Max dimension for overlay
        colormap: OpenCV colormap for heatmap
        
    Returns:
        CAMResult with heatmap, overlay, and metadata
    """
    # Load and preprocess image
    img_pil = load_image_rgb(image_bytes)
    original_size = img_pil.size  # (W, H)
    
    transform = eval_transform()
    input_tensor = transform(img_pil).unsqueeze(0)  # [1, 3, 224, 224]
    input_tensor.requires_grad_(True)
    
    # Get target layer
    target_layer = get_target_layer(model, layer_name)
    
    # Generate CAM
    with GradCAMEngine(model, target_layer) as engine:
        cam, target_class = engine.generate_cam(
            input_tensor, target_class, use_gradcam_pp
        )
    
    # Upsample to original image size (capped)
    cam_h, cam_w = cam.shape
    scale = min(overlay_max_side / max(original_size), 1.0)
    target_w = int(original_size[0] * scale)
    target_h = int(original_size[1] * scale)
    
    cam_resized = cv2.resize(cam, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    
    # Colorize heatmap
    heatmap_uint8 = (cam_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    # Create RGBA overlay (alpha follows activation)
    overlay_rgba = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    overlay_rgba[:, :, :3] = heatmap_color
    overlay_rgba[:, :, 3] = (cam_resized * 255).astype(np.uint8)
    
    return CAMResult(
        heatmap=cam_resized,
        overlay_rgba=overlay_rgba,
        target_class=target_class,
        target_class_name=CLASSES[target_class],
        layer=layer_name,
        original_size=original_size,
    )


def cam_to_png_base64(overlay_rgba: np.ndarray) -> str:
    """Convert RGBA overlay to base64 PNG string."""
    import base64
    import io
    
    img = Image.fromarray(overlay_rgba, mode="RGBA")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# ──────────────────────────────────────────────────────────────────────────────
# Sanity Checks
# ──────────────────────────────────────────────────────────────────────────────

def model_parameter_randomization_test(
    model: nn.Module,
    image_bytes: bytes,
    layer_name: str = DEFAULT_CAM_LAYER,
    n_randomizations: int = 5,
) -> Dict[str, float]:
    """
    Sanity check: Randomize model parameters and verify CAM decorrelates.
    Trained vs randomized weights must produce decorrelated maps.
    """
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    
    # Generate reference CAM
    ref_result = generate_gradcam(model, image_bytes, layer_name=layer_name)
    ref_cam = ref_result.heatmap.flatten()
    
    correlations = []
    for i in range(n_randomizations):
        # Randomize weights
        with torch.no_grad():
            for param in model.parameters():
                if param.dim() > 1:
                    nn.init.xavier_normal_(param)
                else:
                    nn.init.zeros_(param)
        
        # Generate CAM with randomized model
        rand_result = generate_gradcam(model, image_bytes, layer_name=layer_name)
        rand_cam = rand_result.heatmap.flatten()
        
        # Compute correlation
        corr = np.corrcoef(ref_cam, rand_cam)[0, 1]
        correlations.append(float(corr) if not np.isnan(corr) else 0.0)
    
    # Restore original weights
    model.load_state_dict(original_state)
    
    mean_corr = np.mean(correlations)
    logger.info(f"Parameter randomization test: mean correlation = {mean_corr:.4f}")
    
    return {
        "mean_correlation": float(mean_corr),
        "correlations": correlations,
        "passed": mean_corr < 0.3,  # Should be low correlation
    }


def label_randomization_test(
    model: nn.Module,
    image_bytes: bytes,
    layer_name: str = DEFAULT_CAM_LAYER,
    n_randomizations: int = 5,
) -> Dict[str, float]:
    """
    Sanity check: Randomize target class and verify CAM changes.
    """
    # Get original prediction
    transform = eval_transform()
    img = load_image_rgb(image_bytes)
    input_tensor = transform(img).unsqueeze(0)
    
    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor)
    original_class = logits.argmax(dim=1).item()
    
    # Generate reference CAM for true class
    ref_result = generate_gradcam(model, image_bytes, target_class=original_class, layer_name=layer_name)
    ref_cam = ref_result.heatmap.flatten()
    
    correlations = []
    other_classes = [i for i in range(len(CLASSES)) if i != original_class]
    
    for i in range(min(n_randomizations, len(other_classes))):
        rand_class = other_classes[i]
        rand_result = generate_gradcam(model, image_bytes, target_class=rand_class, layer_name=layer_name)
        rand_cam = rand_result.heatmap.flatten()
        
        corr = np.corrcoef(ref_cam, rand_cam)[0, 1]
        correlations.append(float(corr) if not np.isnan(corr) else 0.0)
    
    mean_corr = np.mean(correlations) if correlations else 0.0
    logger.info(f"Label randomization test: mean correlation = {mean_corr:.4f}")
    
    return {
        "mean_correlation": float(mean_corr),
        "correlations": correlations,
        "passed": mean_corr < 0.5,  # Should be different from true class
    }


def deletion_insertion_curves(
    model: nn.Module,
    image_bytes: bytes,
    target_class: int,
    layer_name: str = DEFAULT_CAM_LAYER,
    n_steps: int = 20,
) -> Dict[str, List[float]]:
    """
    Compute deletion and insertion curves for faithfulness evaluation.
    Deletion: progressively remove important regions (score should drop)
    Insertion: progressively add important regions (score should rise)
    """
    transform = eval_transform()
    img = load_image_rgb(image_bytes)
    input_tensor = transform(img).unsqueeze(0)
    
    # Get CAM
    cam_result = generate_gradcam(model, image_bytes, target_class=target_class, layer_name=layer_name)
    cam = cam_result.heatmap  # [H, W] normalized
    
    # Resize CAM to input tensor size (224x224)
    cam_resized = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    # Get baseline prediction
    model.eval()
    with torch.inference_mode():
        baseline_logits = model(input_tensor)
        baseline_prob = F.softmax(baseline_logits, dim=1)[0, target_class].item()
    
    # Deletion curve: mask out high-activation regions progressively
    deletion_probs = [baseline_prob]
    for step in range(1, n_steps + 1):
        threshold = np.percentile(cam_resized, 100 * (1 - step / n_steps))
        mask = (cam_resized > threshold).astype(np.float32)
        masked_input = input_tensor.clone()
        masked_input[0] = masked_input[0] * (1 - mask)  # Zero out important regions
        
        with torch.inference_mode():
            logits = model(masked_input)
            prob = F.softmax(logits, dim=1)[0, target_class].item()
        deletion_probs.append(prob)
    
    # Insertion curve: start from blurred, add high-activation regions
    blurred = cv2.GaussianBlur(np.array(img.resize((224, 224))), (51, 51), 0)
    blurred_tensor = transform(Image.fromarray(blurred)).unsqueeze(0)
    
    insertion_probs = []
    for step in range(n_steps + 1):
        threshold = np.percentile(cam_resized, 100 * (1 - step / n_steps))
        mask = (cam_resized > threshold).astype(np.float32)
        mixed = blurred_tensor[0] * (1 - mask) + input_tensor[0] * mask
        mixed_input = mixed.unsqueeze(0)
        
        with torch.inference_mode():
            logits = model(mixed_input)
            prob = F.softmax(logits, dim=1)[0, target_class].item()
        insertion_probs.append(prob)
    
    # AUC
    deletion_auc = np.trapz(deletion_probs) / n_steps
    insertion_auc = np.trapz(insertion_probs) / n_steps
    
    return {
        "deletion_curve": deletion_probs,
        "insertion_curve": insertion_probs,
        "deletion_auc": float(deletion_auc),
        "insertion_auc": float(insertion_auc),
        "baseline_prob": baseline_prob,
    }


def border_ring_audit(
    model: nn.Module,
    image_bytes: bytes,
    target_class: int,
    layer_name: str = DEFAULT_CAM_LAYER,
    ring_fraction: float = 0.1,
) -> Dict[str, float]:
    """
    Audit CAM mass in the outer ring (border artifacts).
    High border mass suggests the model is using image border artifacts.
    """
    cam_result = generate_gradcam(model, image_bytes, target_class=target_class, layer_name=layer_name)
    cam = cam_result.heatmap  # [H, W]
    
    h, w = cam.shape
    ring_h = int(h * ring_fraction)
    ring_w = int(w * ring_fraction)
    
    # Border ring mask
    border_mask = np.zeros_like(cam, dtype=bool)
    border_mask[:ring_h, :] = True  # Top
    border_mask[-ring_h:, :] = True  # Bottom
    border_mask[:, :ring_w] = True  # Left
    border_mask[:, -ring_w:] = True  # Right
    
    total_mass = cam.sum()
    border_mass = cam[border_mask].sum()
    border_fraction = border_mass / total_mass if total_mass > 0 else 0.0
    
    logger.info(f"Border ring audit: {border_fraction:.1%} of CAM mass in outer {ring_fraction:.0%} ring")
    
    return {
        "border_fraction": float(border_fraction),
        "total_mass": float(total_mass),
        "border_mass": float(border_mass),
        "passed": border_fraction < 0.3,  # Should be low
    }


def hook_leak_test(
    model: nn.Module,
    image_bytes: bytes,
    layer_name: str = DEFAULT_CAM_LAYER,
    n_calls: int = 1000,
) -> Dict[str, float]:
    """
    Test for hook memory leaks by calling CAM generation many times.
    """
    import gc
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    gc.collect()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    for i in range(n_calls):
        generate_gradcam(model, image_bytes, layer_name=layer_name)
        if i % 200 == 0:
            gc.collect()
    
    gc.collect()
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_growth = final_memory - initial_memory
    
    logger.info(f"Hook leak test: {n_calls} calls, memory growth = {memory_growth:.1f} MB")
    
    return {
        "initial_memory_mb": initial_memory,
        "final_memory_mb": final_memory,
        "growth_mb": memory_growth,
        "passed": memory_growth < 50,  # Should not grow significantly
    }


def run_all_sanity_checks(
    model: nn.Module,
    image_bytes: bytes,
    layer_name: str = DEFAULT_CAM_LAYER,
) -> Dict:
    """Run all sanity checks and return combined results."""
    logger.info("Running Grad-CAM sanity checks...")
    
    # Get target class (top-1)
    transform = eval_transform()
    img = load_image_rgb(image_bytes)
    input_tensor = transform(img).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor)
    target_class = logits.argmax(dim=1).item()
    
    results = {
        "parameter_randomization": model_parameter_randomization_test(model, image_bytes, layer_name),
        "label_randomization": label_randomization_test(model, image_bytes, layer_name),
        "deletion_insertion": deletion_insertion_curves(model, image_bytes, target_class, layer_name),
        "border_ring": border_ring_audit(model, image_bytes, target_class, layer_name),
        "hook_leak": hook_leak_test(model, image_bytes, layer_name),
    }
    
    all_passed = all(r.get("passed", False) for r in results.values())
    results["all_passed"] = all_passed
    
    logger.info(f"All sanity checks passed: {all_passed}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    import base64
    
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for an image")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=str, default=DEFAULT_CAM_LAYER)
    parser.add_argument("--class", type=int, default=None, dest="target_class")
    parser.add_argument("--gradcam-pp", action="store_true")
    parser.add_argument("--sanity", action="store_true", help="Run sanity checks")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    # Load model
    from app.model import load_checkpoint, get_device
    model, checkpoint = load_checkpoint(args.checkpoint)
    device = get_device()
    model = model.to(device)

    # Read image
    with open(args.image, "rb") as f:
        image_bytes = f.read()

    if args.sanity:
        results = run_all_sanity_checks(model, image_bytes, args.layer)
        print(json.dumps(results, indent=2))
    else:
        result = generate_gradcam(
            model, image_bytes,
            target_class=args.target_class,
            layer_name=args.layer,
            use_gradcam_pp=args.gradcam_pp,
        )
        
        # Save overlay PNG
        overlay_img = Image.fromarray(result.overlay_rgba, mode="RGBA")
        overlay_img.save(args.out)
        logger.info(f"Saved Grad-CAM overlay to {args.out}")
        
        # Also save base64 for API use
        b64 = cam_to_png_base64(result.overlay_rgba)
        with open(args.out.with_suffix(".b64"), "w") as f:
            f.write(b64)


if __name__ == "__main__":
    import json
    main()