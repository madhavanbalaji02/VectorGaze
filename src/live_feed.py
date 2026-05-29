"""
Live Feed Manager — background-thread frame capture for webcam / RTSP / loop mode.
Frames are pushed onto a queue.Queue so the Streamlit main thread can consume them
without blocking the UI.
"""

import cv2
import threading
import queue
import time
from typing import Optional, Tuple
import numpy as np


class LiveFeedCapture:
    """Thread-safe video capture supporting webcam, RTSP URLs, and looped files."""

    def __init__(self, max_queue: int = 60):
        self.frame_queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self.loop_count = 0
        self.fps: float = 30.0
        self.error: Optional[str] = None
        self._frame_count = 0
        self._last_fps_ts = time.time()
        self.live_fps: float = 0.0

    # ------------------------------------------------------------------
    def start(self, source, loop: bool = False, speed: float = 1.0) -> bool:
        """
        Start capture in a daemon thread.

        Args:
            source: int (webcam index), str (file path or RTSP URL)
            loop: restart file from frame 0 on EOF
            speed: playback multiplier (0.5–4.0)
        """
        self._stop_event.clear()
        self.error = None
        self.loop_count = 0
        self._frame_count = 0

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.error = f"Cannot open source: {source}"
            return False
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = raw_fps if raw_fps > 0 else 30.0
        cap.release()

        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(source, loop, speed),
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_frame(self, timeout: float = 0.05) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_running(self) -> bool:
        return self._running and not self._stop_event.is_set()

    def queue_size(self) -> int:
        return self.frame_queue.qsize()

    # ------------------------------------------------------------------
    def _capture_loop(self, source, loop: bool, speed: float) -> None:
        cap = cv2.VideoCapture(source)
        frame_delay = 1.0 / (self.fps * max(speed, 0.1))

        while not self._stop_event.is_set():
            ret, frame = cap.read()

            if not ret:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.loop_count += 1
                    continue
                break

            # Drop stale frames rather than buffer unboundedly
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            self.frame_queue.put(frame)

            # Rolling FPS estimate
            self._frame_count += 1
            now = time.time()
            elapsed = now - self._last_fps_ts
            if elapsed >= 1.0:
                self.live_fps = self._frame_count / elapsed
                self._frame_count = 0
                self._last_fps_ts = now

            time.sleep(frame_delay)

        cap.release()
        self._running = False


# ------------------------------------------------------------------
def validate_rtsp(url: str, timeout: float = 5.0) -> Tuple[bool, str]:
    """Attempt to read one frame from an RTSP/file URL. Returns (ok, error)."""
    cap = cv2.VideoCapture(url)
    deadline = time.time() + timeout
    while time.time() < deadline:
        ret, _ = cap.read()
        if ret:
            cap.release()
            return True, ""
        time.sleep(0.2)
    cap.release()
    return False, f"No frame received within {timeout}s from: {url}"
