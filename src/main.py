"""CLI for YOLOv8 object detection."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from src.data import generate_sample_image
from src.model import ObjectDetector
from src.visualizer import plot_class_distribution, plot_confidence_histogram, plot_detections

app = typer.Typer(help="YOLOv8 Object Detection CLI")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@app.command()
def detect(
    source: str = typer.Option(..., help="Path to image or video file"),
    model: str = typer.Option("yolov8n.pt", help="Model name or path"),
    conf: float = typer.Option(0.25, help="Confidence threshold"),
    device: str = typer.Option("cpu", help="Device: cpu, cuda, mps"),
    save_plot: str | None = typer.Option(None, help="Save annotated result plot"),
) -> None:
    detector = ObjectDetector(model_name=model, device=device)
    annotated, detections = detector.detect_image(source, conf=conf)
    logger.info("Found %d objects", len(detections))
    for d in detections:
        logger.info("  %s: %.3f", d["class"], d["confidence"])
    if save_plot:
        plot_detections(annotated, detections, save_path=save_plot)


@app.command()
def webcam(
    model: str = typer.Option("yolov8n.pt", help="Model name or path"),
    camera: int = typer.Option(0, help="Camera device ID"),
    conf: float = typer.Option(0.25, help="Confidence threshold"),
    device: str = typer.Option("cpu", help="Device: cpu, cuda, mps"),
) -> None:
    detector = ObjectDetector(model_name=model, device=device)
    detector.detect_webcam(camera_id=camera, conf=conf)


@app.command()
def train(
    data_yaml: str = typer.Option(..., help="Path to dataset YAML"),
    model: str = typer.Option("yolov8n.pt", help="Pretrained model"),
    epochs: int = typer.Option(50, help="Training epochs"),
    device: str = typer.Option("cpu", help="Device: cpu, cuda, mps"),
) -> None:
    detector = ObjectDetector(model_name=model, device=device)
    detector.train(data_yaml=data_yaml, epochs=epochs)


@app.command()
def evaluate(
    data_yaml: str = typer.Option(..., help="Path to dataset YAML"),
    model: str = typer.Option("yolov8n.pt", help="Trained model path"),
    device: str = typer.Option("cpu", help="Device: cpu, cuda, mps"),
) -> None:
    detector = ObjectDetector(model_name=model, device=device)
    metrics = detector.evaluate(data_yaml=data_yaml)
    logger.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    app()
