"""YOLOv8 object detection model with training, inference, and evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class ObjectDetector:
    """YOLOv8-based object detector supporting training and inference."""

    def __init__(self, model_name: str = "yolov8n.pt", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self.model: YOLO | None = None
        self._load_model()

    def _load_model(self) -> None:
        logger.info("Loading YOLO model: %s on %s", self.model_name, self.device)
        self.model = YOLO(self.model_name)
        self.model.to(self.device)

    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 16,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        logger.info("Training YOLOv8 for %d epochs", epochs)
        results = self.model.train(
            data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, **kwargs
        )
        return results

    def predict(
        self,
        source: str | np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        save: bool = False,
    ) -> list[Any]:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        results = self.model.predict(source=source, conf=conf, iou=iou, save=save)
        return results

    def detect_webcam(self, camera_id: int = 0, conf: float = 0.25) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        cap = cv2.VideoCapture(camera_id)
        logger.info("Starting webcam detection. Press 'q' to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model.predict(frame, conf=conf, verbose=False)
            annotated = results[0].plot()
            cv2.imshow("YOLOv8 Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    def detect_image(
        self, image_path: str, conf: float = 0.25
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        results = self.model.predict(image_path, conf=conf, verbose=False)
        annotated = results[0].plot()
        detections = []
        boxes = results[0].boxes
        if boxes is not None:
            for i in range(len(boxes)):
                detections.append({
                    "class": self.model.names[int(boxes.cls[i])],
                    "confidence": float(boxes.conf[i]),
                    "bbox": boxes.xyxy[i].tolist(),
                })
        return annotated, detections

    def evaluate(self, data_yaml: str) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        metrics = self.model.val(data=data_yaml)
        return metrics

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        self.model.save(path)
        logger.info("Model saved to %s", path)

    def load_custom(self, path: str) -> None:
        self.model = YOLO(path)
        self.model.to(self.device)
        logger.info("Custom model loaded from %s", path)
