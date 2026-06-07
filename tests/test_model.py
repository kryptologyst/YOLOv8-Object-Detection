"""Tests for YOLOv8 object detection model."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import COCO_CLASSES, generate_sample_image, load_image
from src.model import ObjectDetector


class TestObjectDetector:
    def test_init_loads_model(self) -> None:
        detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
        assert detector.model is not None

    def test_detect_image_returns_annotated_and_detections(self) -> None:
        detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
        sample = generate_sample_image()
        annotated, detections = detector.detect_image(sample, conf=0.01)
        assert isinstance(annotated, np.ndarray)
        assert isinstance(detections, list)

    def test_detect_image_with_high_confidence_returns_empty(self) -> None:
        detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
        sample = generate_sample_image()
        _, detections = detector.detect_image(sample, conf=0.99)
        assert len(detections) == 0

    def test_detection_structure(self) -> None:
        detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
        sample = generate_sample_image()
        _, detections = detector.detect_image(sample, conf=0.01)
        for d in detections:
            assert "class" in d
            assert "confidence" in d
            assert "bbox" in d
            assert len(d["bbox"]) == 4

    def test_model_name_property(self) -> None:
        detector = ObjectDetector(model_name="yolov8n.pt")
        assert detector.model_name == "yolov8n.pt"

    def test_generate_sample_image(self) -> None:
        img = generate_sample_image()
        assert img.shape == (480, 640, 3)
        assert img.dtype == np.uint8

    def test_coco_classes_count(self) -> None:
        assert len(COCO_CLASSES) == 80
