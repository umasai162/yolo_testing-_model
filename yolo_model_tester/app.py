"""Streamlit-Based YOLO Model Testing and Evaluation Application."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from modules.image_inference import run_image_inference
from modules.model_comparison import (
    build_image_comparison_table,
    build_video_comparison_table,
    compare_models_on_image,
    compare_models_on_video,
)
from modules.model_manager import (
    get_model,
    get_model_classes,
    load_registry,
    remove_custom_model_from_registry,
    save_custom_model_to_registry,
    save_uploaded_custom_weights,
)
from modules.performance_monitor import InferencePerformance
from modules.result_visualizer import (
    detections_to_dataframe,
    render_class_distribution,
    render_performance_metrics,
)
from modules.video_inference import run_video_inference
from utils.helpers import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    UPLOADS_DIR,
    create_temp_file,
    ensure_directories,
    save_uploaded_file_to_dir,
    validate_extension,
)

st.set_page_config(
    page_title="YOLO Model Testing & Evaluation",
    page_icon="🎯",
    layout="wide",
)

ensure_directories()

if "history" not in st.session_state:
    st.session_state["history"] = []
if "last_status" not in st.session_state:
    st.session_state["last_status"] = "No inference run yet."


def _record_history(perf: InferencePerformance) -> None:
    st.session_state["last_status"] = (
        f"Completed {perf.input_type} inference with **{perf.model_name}** "
        f"({perf.total_detections} detections, {perf.avg_inference_time_ms:.1f} ms/frame)."
    )
    st.session_state["history"].insert(
        0,
        {
            "Model": perf.model_name,
            "Input Type": perf.input_type.capitalize(),
            "Frames": perf.total_frames_processed,
            "Detections": perf.total_detections,
            "Avg Inf (ms)": round(perf.avg_inference_time_ms, 1),
            "Inference FPS": round(perf.inference_fps, 2),
            "Total Time (s)": round(perf.total_processing_time_s, 2),
        },
    )


def render_dashboard(registry) -> None:
    st.title("YOLO Model Testing & Evaluation Dashboard")
    st.caption("CPU-compatible local testing suite for pretrained and custom-trained Ultralytics YOLO models.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Registered Models", len(registry))
    pretrained_count = sum(1 for m in registry.values() if m.model_type == "pretrained")
    custom_count = sum(1 for m in registry.values() if m.model_type == "custom")
    col2.metric("Pretrained / Custom", f"{pretrained_count} / {custom_count}")
    col3.metric("Sessions Run", len(st.session_state["history"]))

    st.info(f"**Last Inference Status:** {st.session_state['last_status']}")

    st.subheader("Available Models")
    model_rows = [
        {
            "Model Name": m.name,
            "Type": m.model_type.capitalize(),
            "Weights Path": m.weights_path,
            "Description": m.description,
        }
        for m in registry.values()
    ]
    st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    st.subheader("Recent Testing Statistics")
    if st.session_state["history"]:
        st.dataframe(pd.DataFrame(st.session_state["history"][:10]), use_container_width=True, hide_index=True)
    else:
        st.write("Run an image or video inference session to see statistics here.")


def render_image_testing(registry) -> None:
    st.header("Image Testing")

    model_names = list(registry.keys())
    if not model_names:
        st.warning("No models registered. Add a model in Model Management.")
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected_model = st.selectbox("Select YOLO Model", model_names, key="img_model")
    with c2:
        conf_threshold = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05, key="img_conf")
    with c3:
        imgsz = st.selectbox("Image Size (px)", [320, 480, 640, 800, 1024], index=2, key="img_size")

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=[ext.lstrip(".") for ext in SUPPORTED_IMAGE_EXTENSIONS],
        key="img_uploader",
    )

    if uploaded_file is not None:
        if not validate_extension(uploaded_file.name, SUPPORTED_IMAGE_EXTENSIONS):
            st.error("Unsupported image format.")
            return

        # Preserve original uploaded image
        save_uploaded_file_to_dir(uploaded_file, UPLOADS_DIR)
        original_image = Image.open(uploaded_file)

        if st.button("Run Inference", type="primary", key="run_img_btn"):
            with st.spinner(f"Loading {selected_model} and running inference on CPU..."):
                model, load_time, err = get_model(selected_model, registry)
                if err or model is None:
                    st.error(err or "Failed to load model.")
                    return

                res = run_image_inference(
                    model=model,
                    model_name=selected_model,
                    model_load_time_s=load_time,
                    image=original_image,
                    filename=uploaded_file.name,
                    conf_threshold=conf_threshold,
                    imgsz=imgsz,
                )
                _record_history(res.performance)
                st.session_state["last_img_res"] = (original_image, res)

        if "last_img_res" in st.session_state:
            orig_img, res = st.session_state["last_img_res"]
            col_orig, col_pred = st.columns(2)
            with col_orig:
                st.subheader("Original Image")
                st.image(orig_img, use_container_width=True)
            with col_pred:
                st.subheader("Annotated Prediction")
                st.image(res.annotated_image, use_container_width=True)

            with open(res.output_path, "rb") as f:
                st.download_button(
                    label="Download Annotated Image",
                    data=f.read(),
                    file_name=res.output_path.name,
                    mime="image/png",
                )

            render_performance_metrics(res.performance)
            render_class_distribution(res.performance.class_counts)

            st.subheader("Detection Results Table")
            st.dataframe(detections_to_dataframe(res.detections), use_container_width=True, hide_index=True)


def render_video_testing(registry) -> None:
    st.header("Video Testing")

    model_names = list(registry.keys())
    if not model_names:
        st.warning("No models registered. Add a model in Model Management.")
        return

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        selected_model = st.selectbox("Select YOLO Model", model_names, key="vid_model")
    with c2:
        conf_threshold = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05, key="vid_conf")
    with c3:
        imgsz = st.selectbox("Image Size (px)", [320, 480, 640, 800], index=2, key="vid_size")
    with c4:
        frame_skip = st.number_input("Frame Skip (1 = all)", min_value=1, max_value=30, value=1, step=1, key="vid_skip")

    uploaded_video = st.file_uploader(
        "Upload a Video",
        type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
        key="vid_uploader",
    )

    if uploaded_video is not None:
        if not validate_extension(uploaded_video.name, SUPPORTED_VIDEO_EXTENSIONS):
            st.error("Unsupported video format.")
            return

        if st.button("Run Video Inference", type="primary", key="run_vid_btn"):
            # Preserve original upload and use a temp file for OpenCV
            save_uploaded_file_to_dir(uploaded_video, UPLOADS_DIR)
            suffix = "." + uploaded_video.name.split(".")[-1].lower()
            tmp_video_path = create_temp_file(suffix=suffix)

            try:
                with open(tmp_video_path, "wb") as f:
                    f.write(uploaded_video.getbuffer())

                with st.spinner(f"Loading {selected_model}..."):
                    model, load_time, err = get_model(selected_model, registry)
                    if err or model is None:
                        st.error(err or "Failed to load model.")
                        return

                progress_bar = st.progress(0, text="Processing video frames...")

                def _on_progress(current: int, total: int) -> None:
                    pct = int((current / total) * 100) if total > 0 else 0
                    progress_bar.progress(min(pct, 100), text=f"Processing frame {current}/{total}...")

                res = run_video_inference(
                    model=model,
                    model_name=selected_model,
                    model_load_time_s=load_time,
                    video_path=tmp_video_path,
                    original_filename=uploaded_video.name,
                    conf_threshold=conf_threshold,
                    imgsz=imgsz,
                    frame_skip=int(frame_skip),
                    progress_callback=_on_progress,
                )
                progress_bar.empty()
                _record_history(res.performance)
                st.session_state["last_vid_res"] = res
            finally:
                if tmp_video_path.exists():
                    tmp_video_path.unlink(missing_ok=True)

        if "last_vid_res" in st.session_state:
            res = st.session_state["last_vid_res"]
            st.subheader("Processed Video Preview")
            with open(res.output_path, "rb") as vf:
                video_bytes = vf.read()
            st.video(video_bytes)

            st.download_button(
                label="Download Annotated Video",
                data=video_bytes,
                file_name=res.output_path.name,
                mime="video/mp4",
            )

            render_performance_metrics(res.performance)
            render_class_distribution(res.performance.class_counts)


def render_model_comparison(registry) -> None:
    st.header("Model Comparison")
    model_names = list(registry.keys())
    if len(model_names) < 2:
        st.info("Register at least 2 models to compare them.")
        return

    selected_models = st.multiselect(
        "Select Models to Compare (2 or more)",
        model_names,
        default=model_names[:2],
        key="cmp_models",
    )
    c1, c2 = st.columns(2)
    with c1:
        conf_threshold = st.slider("Shared Confidence Threshold", 0.05, 0.95, 0.25, 0.05, key="cmp_conf")
    with c2:
        imgsz = st.selectbox("Shared Image Size (px)", [320, 480, 640, 800], index=2, key="cmp_size")

    tab_img, tab_vid = st.tabs(["Image Comparison", "Video Comparison"])

    with tab_img:
        cmp_img = st.file_uploader(
            "Upload Image for Comparison",
            type=[ext.lstrip(".") for ext in SUPPORTED_IMAGE_EXTENSIONS],
            key="cmp_img_uploader",
        )
        if cmp_img is not None and st.button("Compare on Image", type="primary", key="cmp_img_btn"):
            if len(selected_models) < 2:
                st.warning("Please select at least 2 models.")
            else:
                image = Image.open(cmp_img)
                with st.spinner("Running models on image..."):
                    results, errors = compare_models_on_image(
                        selected_models, registry, image, cmp_img.name, conf_threshold, imgsz
                    )
                for err in errors:
                    st.error(err)
                if results:
                    st.subheader("Side-by-Side Predictions")
                    cols = st.columns(len(results))
                    for col, res in zip(cols, results):
                        with col:
                            st.markdown(f"**{res.performance.model_name}**")
                            st.image(res.annotated_image, use_container_width=True)
                    st.subheader("Performance & Detection Comparison")
                    st.dataframe(build_image_comparison_table(results), use_container_width=True, hide_index=True)

    with tab_vid:
        frame_skip = st.number_input("Shared Frame Skip", min_value=1, max_value=30, value=2, step=1, key="cmp_vid_skip")
        cmp_vid = st.file_uploader(
            "Upload Video for Sequential Comparison",
            type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
            key="cmp_vid_uploader",
        )
        if cmp_vid is not None and st.button("Compare on Video", type="primary", key="cmp_vid_btn"):
            if len(selected_models) < 2:
                st.warning("Please select at least 2 models.")
            else:
                suffix = "." + cmp_vid.name.split(".")[-1].lower()
                tmp_path = create_temp_file(suffix=suffix)
                try:
                    with open(tmp_path, "wb") as f:
                        f.write(cmp_vid.getbuffer())
                    status_box = st.empty()
                    results, errors = compare_models_on_video(
                        selected_models,
                        registry,
                        tmp_path,
                        cmp_vid.name,
                        conf_threshold,
                        imgsz,
                        int(frame_skip),
                        status_callback=lambda msg: status_box.info(msg),
                    )
                    status_box.empty()
                    for err in errors:
                        st.error(err)
                    if results:
                        st.subheader("Sequential Video Performance Comparison")
                        st.dataframe(build_video_comparison_table(results), use_container_width=True, hide_index=True)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)


def render_model_management(registry) -> None:
    st.header("Model Management")

    tab_upload, tab_path = st.tabs(["Upload Custom .pt File", "Register Local .pt Path"])

    with tab_upload:
        with st.form("upload_custom_model_form"):
            custom_name = st.text_input("Model Display Name", placeholder="e.g., Custom-Defect-v1")
            custom_desc = st.text_input("Description (optional)", placeholder="Trained on defect dataset")
            pt_file = st.file_uploader("Upload .pt Weights", type=["pt"])
            submitted = st.form_submit_button("Save & Register Model")
            if submitted:
                if not custom_name.strip():
                    st.error("Please provide a model display name.")
                elif pt_file is None:
                    st.error("Please upload a .pt file.")
                else:
                    dest = save_uploaded_custom_weights(pt_file)
                    save_custom_model_to_registry(custom_name.strip(), str(dest), custom_desc.strip())
                    st.success(f"Registered '{custom_name.strip()}' at {dest}")
                    st.rerun()

    with tab_path:
        with st.form("register_local_path_form"):
            local_name = st.text_input("Model Display Name", placeholder="e.g., Local-YOLO-Model")
            local_path = st.text_input("Local .pt File Path", placeholder=r"C:\models\best.pt")
            local_desc = st.text_input("Description (optional)")
            submitted_path = st.form_submit_button("Register Local Path")
            if submitted_path:
                if not local_name.strip() or not local_path.strip():
                    st.error("Both model name and local path are required.")
                else:
                    save_custom_model_to_registry(local_name.strip(), local_path.strip(), local_desc.strip())
                    st.success(f"Registered '{local_name.strip()}'")
                    st.rerun()

    st.subheader("Registered Models & Inspection")
    for name, entry in registry.items():
        with st.expander(f"{name} ({entry.model_type})"):
            st.write(f"**Weights Path:** `{entry.weights_path}`")
            st.write(f"**Description:** {entry.description}")
            c1, c2 = st.columns([1, 1])
            with c1:
                if st.button(f"Load & Inspect Classes", key=f"inspect_{name}"):
                    with st.spinner(f"Loading {name}..."):
                        model, load_time, err = get_model(name, registry)
                    if err or model is None:
                        st.error(f"Status: Failed ({err})")
                    else:
                        classes = get_model_classes(model)
                        st.success(f"Status: Loaded on CPU in {load_time:.3f} s ({len(classes)} classes)")
                        st.write(", ".join(classes) if classes else "No class names found.")
            with c2:
                if entry.model_type == "custom":
                    if st.button(f"Remove '{name}'", key=f"remove_{name}"):
                        remove_custom_model_from_registry(name)
                        st.rerun()


def main() -> None:
    registry = load_registry()

    with st.sidebar:
        st.title("🎯 YOLO Tester")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Image Testing", "Video Testing", "Model Comparison", "Model Management"],
        )
        st.divider()
        st.caption("Device: CPU (Intel Core i5 / no CUDA)")

    if page == "Dashboard":
        render_dashboard(registry)
    elif page == "Image Testing":
        render_image_testing(registry)
    elif page == "Video Testing":
        render_video_testing(registry)
    elif page == "Model Comparison":
        render_model_comparison(registry)
    elif page == "Model Management":
        render_model_management(registry)


if __name__ == "__main__":
    main()
