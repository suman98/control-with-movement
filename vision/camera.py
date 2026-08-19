"""Webcam capture: a thin, configurable wrapper around ``cv2.VideoCapture``.

Design notes
------------
* The camera owns *only* frame acquisition. No detection, no drawing.
* Frames are handed out as BGR ``numpy`` arrays. Exactly one copy happens
  (the horizontal flip); the caller converts to RGB once for MediaPipe.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


def _backend_id(name: str) -> int:
    name = (name or "auto").strip().lower()
    table = {
        "auto": cv2.CAP_ANY,
        "any": cv2.CAP_ANY,
        "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "gstreamer": getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY),
    }
    return table.get(name, cv2.CAP_ANY)


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 960
    height: int = 540
    fps: int = 30
    flip_horizontal: bool = True
    buffer_size: int = 1
    backend: str = "auto"


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or produces no frames."""


class Camera:
    """Context-manager friendly webcam source."""

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self._capture: Optional[cv2.VideoCapture] = None
        self._resolution: Tuple[int, int] = (0, 0)

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> "Camera":
        cap = cv2.VideoCapture(self.config.index, _backend_id(self.config.backend))
        if not cap.isOpened():
            raise CameraError(
                f"Could not open camera index {self.config.index}. "
                "Check that no other application is using it and that camera "
                "permissions are granted."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        if self.config.fps:
            cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))
        try:
            # Small buffer keeps latency low: we always want the newest frame.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(max(1, self.config.buffer_size)))
        except cv2.error:  # pragma: no cover - backend dependent
            pass

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise CameraError("Camera opened but returned no frames.")
        self._resolution = (frame.shape[1], frame.shape[0])
        self._capture = cap
        return self

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- frames ------------------------------------------------------------
    @property
    def resolution(self) -> Tuple[int, int]:
        """(width, height) actually delivered by the device."""
        return self._resolution

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._capture is None:
            raise CameraError("Camera is not open. Call open() first.")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        if self.config.flip_horizontal:
            frame = cv2.flip(frame, 1)
        self._resolution = (frame.shape[1], frame.shape[0])
        return True, frame


class FPSCounter:
    """Rolling FPS estimate over a short window (stable, no long-run drift)."""

    def __init__(self, window: int = 30) -> None:
        self._stamps: deque = deque(maxlen=max(2, window))
        self.fps: float = 0.0

    def tick(self, now: Optional[float] = None) -> float:
        now = time.perf_counter() if now is None else now
        self._stamps.append(now)
        if len(self._stamps) >= 2:
            span = self._stamps[-1] - self._stamps[0]
            if span > 1e-6:
                self.fps = (len(self._stamps) - 1) / span
        return self.fps
