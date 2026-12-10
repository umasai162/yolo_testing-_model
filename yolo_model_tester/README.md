# YOLO Model Testing & Evaluation Application

A modular Streamlit application for testing, benchmarking, and comparing pretrained and custom-trained Ultralytics YOLO models on **CPU** (Windows, no NVIDIA CUDA required).

## Features

- **Dashboard**: Overview of registered models, last inference status, and recent session statistics.
- **Image Testing**: Upload JPG/JPEG/PNG/BMP images, configure confidence threshold & image size, view side-by-side results, inspect detections, and download annotated images.
- **Video Testing**: Sequential frame-by-frame OpenCV processing (low RAM usage) for MP4/AVI/MOV/MKV videos with frame skipping, progress tracking, preview, and download.
- **Performance Monitoring**: Tracks model load time, pure inference time, decode/prep/write overhead, FPS, and class-wise detection counts.
- **Model Comparison**: Side-by-side image comparison and sequential video comparison across 2+ models using identical settings.
- **Model Management**: Pretrained YOLO11n, YOLO11s, YOLOv8n, YOLOv8s plus custom `.pt` file upload or local path registration.

## Windows Installation & Execution

1. Open PowerShell in `c:\yolo model\yolo_model_tester`:
   ```powershell
   cd "c:\yolo model\yolo_model_tester"
   ```

2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:
   ```powershell
   streamlit run app.py
   ```
