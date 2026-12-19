"""
Configuration management for Lesion Lens using Pydantic Settings.

All environment variables are defined here with validation and defaults.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Lesion Lens"

    # CORS
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    # Upload limits
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    max_image_pixels: int = Field(default=33_554_432, ge=1_000_000)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    # Model
    model_path: str = "backend/checkpoints/best.pt"
    device: str = Field(default="auto", pattern="^(auto|cuda|mps|cpu)$")
    cam_layer: str = Field(default="bn2", pattern="^(bn2|blocks\\.\\d+)$")
    overlay_max_side: int = Field(default=1024, ge=256, le=4096)

    # Concurrency & rate limiting
    max_concurrency: int = Field(default=2, ge=1, le=16)
    rate_limit: str = "20/minute"

    # Frontend (passed via Vite env)
    vite_api_url: str = "http://localhost:8000"
    vite_max_upload_mb: int = 10

    # Derived paths
    @property
    def model_path_resolved(self) -> Path:
        path = Path(self.model_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Convenience access
settings = get_settings()