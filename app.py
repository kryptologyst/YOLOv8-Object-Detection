"""Streamlit dashboard for YOLOv8 object detection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.data import COCO_CLASSES, generate_sample_image
from src.model import ObjectDetector
from src.visualizer import plot_class_distribution, plot_confidence_histogram

st.set_page_config(page_title="YOLOv8 Object Detection", layout="wide")
st.title("YOLOv8 Object Detection")

MODEL_OPTIONS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"]

tab1, tab2, tab3 = st.tabs(["Image Detection", "Webcam", "Sample Demo"])

with tab1:
    st.header("Detect Objects in Images")
    col1, col2 = st.columns(2)
    with col1:
        model_choice = st.selectbox("Model", MODEL_OPTIONS, index=0)
        conf_threshold = st.slider("Confidence Threshold", 0.05, 1.0, 0.25, 0.05)
        device = st.selectbox("Device", ["cpu", "mps"], index=0)
    with col2:
        uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded:
        detector = ObjectDetector(model_name=model_choice, device=device)
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        annotated, detections = detector.detect_image(img, conf=conf_threshold)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        st.image(annotated_rgb, caption=f"Detected {len(detections)} objects", use_container_width=True)
        if detections:
            st.subheader("Detections")
            st.dataframe(
                [
                    {"Class": d["class"], "Confidence": f"{d['confidence']:.3f}", "BBox": d["bbox"]}
                    for d in detections
                ],
                use_container_width=True,
            )

with tab2:
    st.header("Live Webcam Detection")
    st.info("Webcam detection runs via CLI: `python -m src.main webcam`")
    st.code("python -m src.main webcam --model yolov8n.pt --camera 0 --conf 0.25", language="bash")

with tab3:
    st.header("Sample Demo")
    if st.button("Run Sample Detection"):
        detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
        sample = generate_sample_image()
        annotated, detections = detector.detect_image(sample, conf=0.1)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Sample Detection", use_container_width=True)
        st.info("Sample image contains synthetic shapes. Use a real image for meaningful results.")
