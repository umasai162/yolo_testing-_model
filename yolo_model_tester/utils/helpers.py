"""Utility helpers for file handling, formatting, and directory setup."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
CUSTOM_DIR = MODELS_DIR / "custom"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUT_IMAGES_DIR = OUTPUTS_DIR / "images"
OUTPUT_VIDEOS_DIR = OUTPUTS_DIR / "videos"
CONFIG_PATH = PROJECT_ROOT / "config" / "models.yaml"

SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        PRETRAINED_DIR,
        CUSTOM_DIR,
        UPLOADS_DIR,
        OUTPUT_IMAGES_DIR,
        OUTPUT_VIDEOS_DIR,
        CONFIG_PATH.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename."""
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def validate_extension(filename: str, allowed_extensions: Iterable[str]) -> bool:
    """Check whether a filename has one of the allowed extensions (case-insensitive)."""
    ext = Path(filename).suffix.lower()
    return ext in {e.lower() for e in allowed_extensions}


def save_uploaded_file_to_dir(uploaded_file, target_dir: Path, prefix: str = "") -> Path:
    """Persist a Streamlit UploadedFile to target_dir without loading it all twice."""
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(uploaded_file.name)
    if prefix:
        safe_name = f"{prefix}_{safe_name}"
    dest_path = target_dir / safe_name
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


def create_temp_file(suffix: str) -> Path:
    """Create a named temporary file and return its Path (caller is responsible for cleanup)."""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return Path(tmp_path)


def format_seconds(seconds: float) -> str:
    """Format a duration in seconds for display."""
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"
