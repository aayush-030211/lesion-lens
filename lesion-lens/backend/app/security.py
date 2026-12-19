"""
Security module for Lesion Lens API.

Implements upload validation, rate limiting, request ID tracking,
and secure headers.
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, Response, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings
from app.constants import ErrorCode, MAX_IMAGE_PIXELS
from app.preprocess import validate_image_bytes, load_image_rgb
from app.schemas import ErrorDetail

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Rate limiter
# ──────────────────────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])


# ──────────────────────────────────────────────────────────────────────────────
# Request ID middleware
# ──────────────────────────────────────────────────────────────────────────────

class RequestIDMiddleware(BaseHTTPMiddleware):
    """Add request ID to all requests and responses."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
        request.state.request_id = request_id
        
        start_time = time.perf_counter()
        response = await call_next(request)
        process_time = (time.perf_counter() - start_time) * 1000
        
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-MS"] = f"{process_time:.1f}"
        return response


# ──────────────────────────────────────────────────────────────────────────────
# Security headers middleware
# ──────────────────────────────────────────────────────────────────────────────

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        
        # Prevent MIME sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"
        
        # Referrer policy
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        
        # Content Security Policy (strict for API)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'none'; "
            "form-action 'none'"
        )
        
        # Permissions policy
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), "
            "payment=(), usb=(), magnetometer=(), gyroscope=()"
        )
        
        return response


# ──────────────────────────────────────────────────────────────────────────────
# Upload validation
# ──────────────────────────────────────────────────────────────────────────────

async def validate_upload(file_bytes: bytes, content_type: Optional[str]) -> None:
    """
    Validate uploaded file.
    Raises HTTPException with appropriate error code if invalid.
    """
    # Check file size
    if len(file_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=ErrorDetail(
                code=ErrorCode.FILE_TOO_LARGE,
                message=f"File size exceeds {settings.max_upload_mb} MB limit",
                request_id="",  # Will be filled by middleware
            ).model_dump(),
        )

    # Check magic bytes (more reliable than content-type)
    try:
        fmt = validate_image_bytes(file_bytes)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=ErrorDetail(
                code=ErrorCode.UNSUPPORTED_MEDIA_TYPE,
                message=str(e),
                request_id="",
            ).model_dump(),
        )

    # Verify content-type matches (if provided)
    expected_types = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    if content_type and content_type != expected_types.get(fmt):
        logger.warning(f"Content-Type mismatch: header={content_type}, detected={fmt}")

    # Additional validation: try to load and check pixel count
    try:
        img = load_image_rgb(file_bytes)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=ErrorDetail(
                code=ErrorCode.INVALID_IMAGE,
                message=str(e),
                request_id="",
            ).model_dump(),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Error handlers
# ──────────────────────────────────────────────────────────────────────────────

async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """Custom rate limit exceeded handler."""
    request_id = getattr(request.state, "request_id", "unknown")
    return Response(
        content=ErrorDetail(
            code=ErrorCode.RATE_LIMITED,
            message="Rate limit exceeded. Please slow down.",
            request_id=request_id,
        ).model_dump_json(),
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        media_type="application/json",
    )


async def validation_exception_handler(request: Request, exc: HTTPException) -> Response:
    """Ensure all HTTPExceptions include request_id."""
    request_id = getattr(request.state, "request_id", "unknown")
    if isinstance(exc.detail, dict) and "request_id" in exc.detail:
        exc.detail["request_id"] = request_id
    return Response(
        content=ErrorDetail(
            code=exc.detail.get("code", ErrorCode.INTERNAL_ERROR) if isinstance(exc.detail, dict) else ErrorCode.INTERNAL_ERROR,
            message=exc.detail.get("message", str(exc.detail)) if isinstance(exc.detail, dict) else str(exc.detail),
            request_id=request_id,
        ).model_dump_json(),
        status_code=exc.status_code,
        media_type="application/json",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Concurrency control
# ──────────────────────────────────────────────────────────────────────────────

class ConcurrencyLimiter:
    """Semaphore-based concurrency limiter for inference."""
    
    def __init__(self, max_concurrent: int):
        self.semaphore = None
        self.max_concurrent = max_concurrent
    
    async def __aenter__(self):
        if self.semaphore is None:
            import asyncio
            self.semaphore = asyncio.Semaphore(self.max_concurrent)
        await self.semaphore.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.semaphore:
            self.semaphore.release()


# ──────────────────────────────────────────────────────────────────────────────
# Lifespan for model loading
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model on startup, cleanup on shutdown."""
    from app.api import load_model
    
    # Startup
    logger.info("Starting up Lesion Lens API...")
    try:
        await load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Don't raise - let /health report degraded status
    
    yield
    
    # Shutdown
    logger.info("Shutting down Lesion Lens API...")


# ──────────────────────────────────────────────────────────────────────────────
# Create FastAPI app with all middleware
# ──────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Lesion Lens API",
        version="0.1.0",
        description="Educational dermoscopy classifier with Grad-CAM explanations. Not a medical device.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Add middleware (order matters - outer to inner)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        max_age=3600,
    )

    # Rate limiter
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_handler)
    app.add_exception_handler(HTTPException, validation_exception_handler)

    return app