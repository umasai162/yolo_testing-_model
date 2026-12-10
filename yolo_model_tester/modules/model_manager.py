"""Model registry, loading, caching, and metadata management."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import yaml
from ultralytics import YOLO

from utils.helpers import (
    CONFIG_PATH,
    CUSTOM_DIR,
    PRETRAINED_DIR,
    ensure_directories,
    sanitize_filename,
)


@dataclass
class ModelEntry:
    """Metadata for a registered YOLO model."""

    name: str
    weights_path: str
    model_type: str  # "pretrained" or "custom"
    description: str = ""


def load_registry() -> Dict[str, ModelEntry]:
    """Load pretrained and custom models from config/models.yaml."""
    ensure_directories()
    if not CONFIG_PATH.exists():
        return {}

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    registry: Dict[str, ModelEntry] = {}

    for name, info in (data.get("pretrained_models") or {}).items():
        weights = info.get("weights", "")
        # Store pretrained weights inside models/pretrained/ when referenced by filename
        local_pretrained = PRETRAINED_DIR / weights
        resolved = str(local_pretrained) if local_pretrained.exists() else weights
        registry[name] = ModelEntry(
            name=name,
            weights_path=resolved,
            model_type="pretrained",
            description=info.get("description", ""),
        )

    for name, info in (data.get("custom_models") or {}).items():
        registry[name] = ModelEntry(
            name=name,
            weights_path=info.get("weights", ""),
            model_type="custom",
            description=info.get("description", "Custom-trained YOLO model"),
        )

    return registry


def save_custom_model_to_registry(name: str, weights_path: str, description: str = "") -> None:
    """Persist a custom model entry to config/models.yaml."""
    ensure_directories()
    data: Dict[str, Any] = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    custom_models = data.setdefault("custom_models", {})
    custom_models[name] = {
        "weights": str(weights_path),
        "description": description or "Custom-trained YOLO model",
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def remove_custom_model_from_registry(name: str) -> bool:
    """Remove a custom model from config/models.yaml."""
    if not CONFIG_PATH.exists():
        return False
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    custom_models = data.get("custom_models") or {}
    if name not in custom_models:
        return False

    del custom_models[name]
    data["custom_models"] = custom_models
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return True


def save_uploaded_custom_weights(uploaded_file) -> Path:
    """Save an uploaded .pt file into models/custom/ and return its path."""
    ensure_directories()
    safe_name = sanitize_filename(uploaded_file.name)
    dest = CUSTOM_DIR / safe_name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


@st.cache_resource(show_spinner=False)
def _load_yolo_cached(weights_path: str) -> Tuple[YOLO, float]:
    """Load and cache a YOLO model instance on CPU, returning (model, load_time_s)."""
    start = time.perf_counter()
    model = YOLO(weights_path)
    # Force CPU-compatible inference by default
    try:
        model.to("cpu")
    except Exception:
        pass
    elapsed = time.perf_counter() - start
    return model, elapsed


def get_model(
    model_name: str, registry: Optional[Dict[str, ModelEntry]] = None
) -> Tuple[Optional[YOLO], float, Optional[str]]:
    """
    Retrieve a cached YOLO model by registered name.

    Returns:
        (model_or_None, load_time_seconds, error_message_or_None)
    """
    if registry is None:
        registry = load_registry()

    entry = registry.get(model_name)
    if entry is None:
        return None, 0.0, f"Model '{model_name}' is not registered."

    weights_path = entry.weights_path
    if entry.model_type == "custom":
        p = Path(weights_path)
        if not p.exists() or not p.is_file():
            return None, 0.0, f"Custom weights file not found: {weights_path}"
        if p.suffix.lower() != ".pt":
            return None, 0.0, f"Invalid weights format (expected .pt): {weights_path}"

    try:
        model, load_time = _load_yolo_cached(weights_path)
        return model, load_time, None
    except Exception as exc:
        return None, 0.0, f"Failed to load model '{model_name}': {exc}"


def get_model_classes(model: YOLO) -> List[str]:
    """Extract class names directly from the loaded YOLO model."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys())]
    if isinstance(names, (list, tuple)):
        return [str(x) for x in names]
    return []
