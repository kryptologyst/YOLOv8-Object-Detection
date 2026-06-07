"""Visualization utilities for object detection results."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def plot_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    save_path: str | None = None,
) -> None:
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_rgb)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, color="lime", linewidth=2,
        )
        ax.add_patch(rect)
        label = f"{det['class']}: {det['confidence']:.2f}"
        ax.text(x1, y1 - 5, label, color="lime", fontsize=10, weight="bold")
    ax.axis("off")
    ax.set_title(f"Detections: {len(detections)} objects")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Detection plot saved to %s", save_path)
    plt.close(fig)


def plot_class_distribution(
    detections: list[dict[str, Any]],
    save_path: str | None = None,
) -> None:
    from collections import Counter

    counts = Counter(d["class"] for d in detections)
    classes = list(counts.keys())
    values = list(counts.values())

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(classes, values, color="steelblue")
    ax.set_xlabel("Count")
    ax.set_title("Detected Object Class Distribution")
    ax.bar_label(bars, padding=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Class distribution plot saved to %s", save_path)
    plt.close(fig)


def plot_confidence_histogram(
    detections: list[dict[str, Any]],
    save_path: str | None = None,
) -> None:
    confidences = [d["confidence"] for d in detections]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(confidences, bins=20, color="coral", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.set_title("Detection Confidence Distribution")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confidence histogram saved to %s", save_path)
    plt.close(fig)
