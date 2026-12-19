"""
Tests for preprocessing parity between training and inference.
"""

import pytest
import torch
from PIL import Image
import io

from app.preprocess import (
    load_image_rgb, eval_transform, train_transform,
    verify_parity, compute_sha256, compute_case_seed
)


def create_test_image() -> bytes:
    """Create a simple test image."""
    img = Image.new('RGB', (300, 200), color=(120, 90, 70))
    # Add some variation
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    for i in range(10):
        draw.ellipse([50+i*20, 50+i*10, 100+i*20, 100+i*10], fill=(100+i*10, 80, 60))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return buf.getvalue()


def test_load_image_rgb():
    """Test image loading with EXIF transpose."""
    img_bytes = create_test_image()
    img = load_image_rgb(img_bytes)
    assert img.mode == 'RGB'
    assert img.size == (300, 200)


def test_load_image_rgb_from_path(tmp_path):
    """Test loading from file path."""
    img_bytes = create_test_image()
    img_path = tmp_path / "test.jpg"
    img_path.write_bytes(img_bytes)
    
    img = load_image_rgb(img_path)
    assert img.mode == 'RGB'


def test_validate_magic_bytes():
    """Test magic byte validation."""
    from app.preprocess import validate_image_bytes
    
    # JPEG
    jpeg = b'\xff\xd8\xff\xe0\x00\x10JFIF'
    assert validate_image_bytes(jpeg) == 'JPEG'
    
    # PNG
    png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
    assert validate_image_bytes(png) == 'PNG'
    
    # WebP
    webp = b'RIFF\x00\x00\x00\x00WEBP'
    assert validate_image_bytes(webp) == 'WEBP'
    
    # Invalid
    with pytest.raises(ValueError):
        validate_image_bytes(b'invalid')


def test_transform_parity():
    """Verify training and eval transforms produce identical tensors for same image."""
    img_bytes = create_test_image()
    
    train_tf = train_transform()
    eval_tf = eval_transform()
    
    # The training transform includes augmentation, so we test the base transform
    # which is the same as eval_transform
    assert verify_parity(img_bytes, train_tf, eval_tf)


def test_tta_views_shape():
    """Test TTA produces 8 views."""
    from app.preprocess import tta_views
    
    img_bytes = create_test_image()
    img = load_image_rgb(img_bytes)
    tensor = eval_transform()(img)  # [3, 224, 224]
    
    views = tta_views(tensor)
    assert views.shape == (8, 3, 224, 224)


def test_tta_logits_mean():
    """Test TTA logit averaging."""
    from app.preprocess import tta_logits_mean
    
    logits_3d = torch.randn(2, 8, 7)  # [B, 8, C]
    mean_3d = tta_logits_mean(logits_3d)
    assert mean_3d.shape == (2, 7)
    
    logits_2d = torch.randn(8, 7)  # [8, C]
    mean_2d = tta_logits_mean(logits_2d)
    assert mean_2d.shape == (7,)


def test_sha256_deterministic():
    """Test SHA-256 is deterministic."""
    img_bytes = create_test_image()
    hash1 = compute_sha256(img_bytes)
    hash2 = compute_sha256(img_bytes)
    assert hash1 == hash2
    assert len(hash1) == 64  # hex string


def test_case_seed_deterministic():
    """Test case seed is deterministic."""
    img_bytes = create_test_image()
    seed1 = compute_case_seed(img_bytes)
    seed2 = compute_case_seed(img_bytes)
    assert seed1 == seed2
    assert 0 <= seed1 < 2**32


def test_max_image_pixels():
    """Test decompression bomb protection."""
    from app.constants import MAX_IMAGE_PIXELS
    from app.preprocess import load_image_rgb
    from PIL import Image
    import io
    
    # Create image at limit
    large_img = Image.new('RGB', (int(MAX_IMAGE_PIXELS**0.5), int(MAX_IMAGE_PIXELS**0.5)))
    buf = io.BytesIO()
    large_img.save(buf, format='PNG')
    large_bytes = buf.getvalue()
    
    # Should work at limit
    img = load_image_rgb(large_bytes)
    assert img.width * img.height <= MAX_IMAGE_PIXELS
    
    # Create image over limit
    over_img = Image.new('RGB', (int(MAX_IMAGE_PIXELS**0.5) + 100, int(MAX_IMAGE_PIXELS**0.5) + 100))
    buf2 = io.BytesIO()
    over_img.save(buf2, format='PNG')
    over_bytes = buf2.getvalue()
    
    with pytest.raises(ValueError, match="too large"):
        load_image_rgb(over_bytes)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])