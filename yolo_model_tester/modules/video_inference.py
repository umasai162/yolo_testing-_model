"""Sequential frame-by-frame video object detection using OpenCV and YOLO."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
from ultralytics import YOLO

from modules.performance_monitor import InferencePerformance
from utils.helpers import OUTPUT_VIDEOS_DIR, ensure_directories, sanitize_filename


@dataclass
class VideoInferenceResult:
    """Container for video detection output path and performance metrics."""

    output_path: Path
    performance: InferencePerformance
    total_source_frames: int
    source_fps: float


def run_video_inference(
    model: YOLO,
    model_name: str,
    model_load_time_s: float,
    video_path: Path,
    original_filename: str,
    conf_threshold: float = 0.25,
    imgsz: int = 640,
    frame_skip: int = 1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> VideoInferenceResult:
    """
    Process a video sequentially frame-by-frame without loading it into RAM.

    Args:
        frame_skip: Process every Nth frame (1 = every frame, 2 = every 2nd frame, etc.).
    """
    ensure_directories()
    frame_skip = max(1, int(frame_skip))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {original_filename}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    safe_stem = sanitize_filename(Path(original_filename).stem)
    safe_model = sanitize_filename(model_name)
    out_path = OUTPUT_VIDEOS_DIR / f"{safe_stem}_{safe_model}.mp4"

    out_fps = max(1.0, src_fps / frame_skip)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize VideoWriter for {out_path}")

    names = getattr(model, "names", {})
    class_counter: Counter[str] = Counter()
    total_detections = 0
    frames_processed = 0
    pure_inference_time = 0.0

    total_start = time.perf_counter()
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                inf_start = time.perf_counter()
                results = model.predict(
                    source=frame,
                    conf=conf_threshold,
                    imgsz=imgsz,
                    device="cpu",
                    verbose=False,
                )
                pure_inference_time += time.perf_counter() - inf_start

                result = results[0]
                res_names = result.names if hasattr(result, "names") else names

                if result.boxes is not None and len(result.boxes) > 0:
                    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
                    for cls_id in cls_ids:
                        cls_name = (
                            str(res_names.get(cls_id, cls_id))
                            if isinstance(res_names, dict)
                            else str(res_names[cls_id])
                        )
                        class_counter[cls_name] += 1
                        total_detections += 1

                annotated_frame = result.plot()
                writer.write(annotated_frame)
                frames_processed += 1

            frame_idx += 1
            if progress_callback is not None and total_frames > 0:
                progress_callback(min(frame_idx, total_frames), total_frames)
    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - total_start
    overhead_time = max(0.0, total_time - pure_inference_time)

    perf = InferencePerformance(
        model_name=model_name,
        input_type="video",
        model_load_time_s=model_load_time_s,
        total_inference_time_s=pure_inference_time,
        decode_preprocess_write_time_s=overhead_time,
        total_processing_time_s=total_time,
        total_frames_processed=frames_processed,
        total_detections=total_detections,
        class_counts=dict(class_counter),
    )

    return VideoInferenceResult(
        output_path=out_path,
        performance=perf,
        total_source_frames=total_frames,
        source_fps=src_fps,
    )
