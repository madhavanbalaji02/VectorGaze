"""
Detection Layer — YOLOv8n person bounding boxes + temporal deduplication.

YOLO runs only on frames that already passed the CLIP similarity threshold,
keeping compute cost low on edge hardware.
"""

import cv2
import numpy as np
import time
from typing import List, Dict, Tuple
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2


class PersonDetector:
    """Lazy-loaded YOLOv8n wrapper. Call detect() only on CLIP-filtered frames."""

    def __init__(self):
        self._model = None
        self.available = False
        self._try_load()

    def _try_load(self) -> None:
        try:
            from ultralytics import YOLO  # noqa: F401
            self.available = True
        except ImportError:
            self.available = False

    def _ensure_loaded(self) -> bool:
        if not self.available:
            return False
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO("yolov8n.pt")
        return True

    def detect(self, image_rgb: np.ndarray) -> List[Detection]:
        """Run person detection on an HxWx3 RGB image."""
        if not self._ensure_loaded():
            return []
        results = self._model(image_rgb, verbose=False, classes=[0])
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append(Detection("person", conf, (x1, y1, x2, y2)))
        return detections

    def draw_boxes(
        self,
        image_rgb: np.ndarray,
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 100),
    ) -> np.ndarray:
        annotated = image_rgb.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"Person {det.confidence:.0%}"
            cv2.putText(
                annotated, label, (x1, max(y1 - 6, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
            )
        return annotated


class TemporalDeduplicator:
    """
    Suppresses duplicate alerts for the same (video_id, query) pair within a
    sliding cooldown window (default 10 s).
    """

    def __init__(self, cooldown: float = 10.0):
        self.cooldown = cooldown
        self._last: Dict[str, float] = defaultdict(float)

    def should_alert(self, video_id: str, query: str, timestamp: float) -> bool:
        key = f"{video_id}::{query}"
        if timestamp - self._last[key] >= self.cooldown:
            self._last[key] = timestamp
            return True
        return False

    def reset(self) -> None:
        self._last.clear()
