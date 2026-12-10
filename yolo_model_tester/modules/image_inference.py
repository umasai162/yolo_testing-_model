"""Image object detection inference using Ultralytics YOLO on CPU."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from modules.performance_monitor import InferencePerformance
from utils.helpers import OUTPUT_IMAGES_DIR, ensure_directories, sanitize_filename


@dataclass
class ImageInferenceResult:
    """Container for image detection outputs and performance metrics."""

    annotated_image: Image.Image
    output_path: Path
    detections: List[Dict[str, Any]]
    performance: InferencePerformance


def run_image_inference(
    model: YOLO,
    model_name: str,
    model_load_time_s: float,
    image: Image.Image,
    filename: str,
    conf_threshold: float = 0.25,
    imgsz: int = 640,
) -> ImageInferenceResult:
    """Run YOLO object detection on a single PIL image using CPU."""
    ensure_directories()
    total_start = time.perf_counter()

    # Convert PIL RGB -> numpy RGB
    rgb_image = np.array(image.convert("RGB"))

    # Pure model inference
    inf_start = time.perf_counter()
    results = model.predict(
        source=rgb_image,
        conf=conf_threshold,
        imgsz=imgsz,
        device="cpu",
        verbose=False,
    )
    inf_time = time.perf_counter() - inf_start

    result = results[0]
    names = result.names if hasattr(result, "names") else getattr(model, "names", {})

    detections: List[Dict[str, Any]] = []
    class_counter: Counter[str] = Counter()

    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for bbox, conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
            cls_name = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
            class_counter[cls_name] += 1
            detections.append(
                {
                    "class_id": int(cls_id),
                    "class_name": cls_name,
                    "confidence": float(conf),
                    "bbox": [float(v) for v in bbox],
                }
            )

    # Render annotated image (result.plot() returns BGR)
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(annotated_rgb)

    safe_stem = sanitize_filename(Path(filename).stem)
    safe_model = sanitize_filename(model_name)
    out_path = OUTPUT_IMAGES_DIR / f"{safe_stem}_{safe_model}.png"
    annotated_pil.save(out_path, format="PNG")

    total_time = time.perf_counter() - total_start
    overhead_time = max(0.0, total_time - inf_time)

    perf = InferencePerformance(
        model_name=model_name,
        input_type="image",
        model_load_time_s=model_load_time_s,
        total_inference_time_s=inf_time,
        decode_preprocess_write_time_s=overhead_time,
        total_processing_time_s=total_time,
        total_frames_processed=1,
        total_detections=len(detections),
        class_counts=dict(class_counter),
    )

    return ImageInferenceResult(
        annotated_image=annotated_pil,
        output_path=out_path,
        detections=detections,
        performance=perf,
    )
