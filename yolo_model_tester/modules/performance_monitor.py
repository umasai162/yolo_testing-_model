"""Performance monitoring data structures and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class InferencePerformance:
    """Stores timing and detection metrics for an image or video inference session."""

    model_name: str
    input_type: str  # "image" or "video"
    model_load_time_s: float = 0.0
    total_inference_time_s: float = 0.0
    decode_preprocess_write_time_s: float = 0.0
    total_processing_time_s: float = 0.0
    total_frames_processed: int = 0
    total_detections: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def avg_inference_time_ms(self) -> float:
        """Average pure model inference time per frame/image in milliseconds."""
        if self.total_frames_processed <= 0:
            return 0.0
        return (self.total_inference_time_s / self.total_frames_processed) * 1000.0

    @property
    def inference_fps(self) -> float:
        """Throughput in frames per second based on pure model inference time."""
        if self.total_inference_time_s <= 0:
            return 0.0
        return self.total_frames_processed / self.total_inference_time_s

    @property
    def overall_fps(self) -> float:
        """End-to-end throughput including decoding, preprocessing, and writing."""
        if self.total_processing_time_s <= 0:
            return 0.0
        return self.total_frames_processed / self.total_processing_time_s
