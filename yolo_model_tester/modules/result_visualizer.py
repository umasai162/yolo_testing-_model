"""Visualization helpers for detections, class counts, and performance metrics."""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.performance_monitor import InferencePerformance


def detections_to_dataframe(detections: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of detection dictionaries into a formatted DataFrame."""
    if not detections:
        return pd.DataFrame(columns=["Class", "Confidence", "BBox (x1, y1, x2, y2)"])
    rows = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        rows.append(
            {
                "Class": det["class_name"],
                "Confidence": round(float(det["confidence"]), 4),
                "BBox (x1, y1, x2, y2)": f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})",
            }
        )
    return pd.DataFrame(rows)


def class_counts_to_dataframe(class_counts: Dict[str, int]) -> pd.DataFrame:
    """Convert class-wise counts dictionary to a sorted DataFrame."""
    if not class_counts:
        return pd.DataFrame(columns=["Class", "Count"])
    df = pd.DataFrame(
        [{"Class": cls, "Count": count} for cls, count in class_counts.items()]
    )
    return df.sort_values(by="Count", ascending=False).reset_index(drop=True)


def render_performance_metrics(perf: InferencePerformance) -> None:
    """Display a structured metrics dashboard for an inference session."""
    st.subheader("Inference Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Load Time", f"{perf.model_load_time_s:.3f} s")
    col2.metric("Avg Inference / Frame", f"{perf.avg_inference_time_ms:.1f} ms")
    col3.metric("Inference FPS", f"{perf.inference_fps:.2f}")
    col4.metric("Total Detections", str(perf.total_detections))

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Frames Processed", str(perf.total_frames_processed))
    col6.metric("Pure Inference Time", f"{perf.total_inference_time_s:.3f} s")
    col7.metric("Decode / Prep / Write", f"{perf.decode_preprocess_write_time_s:.3f} s")
    col8.metric("Total Processing Time", f"{perf.total_processing_time_s:.3f} s")


def render_class_distribution(class_counts: Dict[str, int], title: str = "Class-Wise Detections") -> None:
    """Render a table and bar chart of detected object counts per class."""
    st.subheader(title)
    if not class_counts:
        st.info("No objects detected above the configured confidence threshold.")
        return

    df = class_counts_to_dataframe(class_counts)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with c2:
        fig, ax = plt.subplots(figsize=(6, max(2.5, len(df) * 0.4)))
        ax.barh(df["Class"][::-1], df["Count"][::-1], color="#2E86AB")
        ax.set_xlabel("Count")
        ax.set_title(title)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
