"""Side-by-side image and sequential video model comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image

from modules.image_inference import ImageInferenceResult, run_image_inference
from modules.model_manager import ModelEntry, get_model
from modules.video_inference import VideoInferenceResult, run_video_inference


def compare_models_on_image(
    model_names: List[str],
    registry: Dict[str, ModelEntry],
    image: Image.Image,
    filename: str,
    conf_threshold: float,
    imgsz: int,
) -> Tuple[List[ImageInferenceResult], List[str]]:
    """Run multiple models on the same image with identical settings."""
    results: List[ImageInferenceResult] = []
    errors: List[str] = []

    for name in model_names:
        model, load_time, err = get_model(name, registry)
        if err or model is None:
            errors.append(err or f"Unable to load {name}")
            continue
        res = run_image_inference(
            model=model,
            model_name=name,
            model_load_time_s=load_time,
            image=image,
            filename=filename,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
        )
        results.append(res)

    return results, errors


def build_image_comparison_table(results: List[ImageInferenceResult]) -> pd.DataFrame:
    """Build a comparison DataFrame for image inference results."""
    rows = []
    for res in results:
        confs = [d["confidence"] for d in res.detections]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        perf = res.performance
        rows.append(
            {
                "Model": perf.model_name,
                "Load Time (s)": round(perf.model_load_time_s, 3),
                "Inference Time (ms)": round(perf.avg_inference_time_ms, 1),
                "Detections": perf.total_detections,
                "Avg Confidence": round(avg_conf, 4),
                "Classes Detected": ", ".join(
                    f"{k} ({v})" for k, v in sorted(perf.class_counts.items())
                )
                or "None",
            }
        )
    return pd.DataFrame(rows)


def compare_models_on_video(
    model_names: List[str],
    registry: Dict[str, ModelEntry],
    video_path: Path,
    original_filename: str,
    conf_threshold: float,
    imgsz: int,
    frame_skip: int,
    status_callback=None,
) -> Tuple[List[VideoInferenceResult], List[str]]:
    """Run multiple models sequentially on the same video with identical settings."""
    results: List[VideoInferenceResult] = []
    errors: List[str] = []

    for idx, name in enumerate(model_names, start=1):
        if status_callback is not None:
            status_callback(f"Running {name} ({idx}/{len(model_names)})...")
        model, load_time, err = get_model(name, registry)
        if err or model is None:
            errors.append(err or f"Unable to load {name}")
            continue
        res = run_video_inference(
            model=model,
            model_name=name,
            model_load_time_s=load_time,
            video_path=video_path,
            original_filename=original_filename,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            frame_skip=frame_skip,
        )
        results.append(res)

    return results, errors


def build_video_comparison_table(results: List[VideoInferenceResult]) -> pd.DataFrame:
    """Build a comparison DataFrame for sequential video inference results."""
    rows = []
    for res in results:
        perf = res.performance
        rows.append(
            {
                "Model": perf.model_name,
                "Load Time (s)": round(perf.model_load_time_s, 3),
                "Avg Inf / Frame (ms)": round(perf.avg_inference_time_ms, 1),
                "Inference FPS": round(perf.inference_fps, 2),
                "Total Time (s)": round(perf.total_processing_time_s, 2),
                "Frames Processed": perf.total_frames_processed,
                "Total Detections": perf.total_detections,
            }
        )
    return pd.DataFrame(rows)
