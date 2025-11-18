"""Performance metrics tracking for the sign language translator."""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import numpy as np
from collections import deque


@dataclass
class PerformanceMetrics:
    """Track and compute performance metrics."""

    window_size: int = 100
    fps_history: deque = field(default_factory=lambda: deque(maxlen=100))
    inference_times: deque = field(default_factory=lambda: deque(maxlen=100))
    detection_times: deque = field(default_factory=lambda: deque(maxlen=100))
    last_frame_time: Optional[float] = None

    def update_fps(self) -> float:
        """
        Update FPS measurement.

        Returns:
            Current FPS
        """
        current_time = time.time()
        if self.last_frame_time is not None:
            fps = 1.0 / (current_time - self.last_frame_time)
            self.fps_history.append(fps)
        self.last_frame_time = current_time
        return self.get_average_fps()

    def add_inference_time(self, inference_time: float) -> None:
        """
        Add inference time measurement.

        Args:
            inference_time: Time taken for inference in seconds
        """
        self.inference_times.append(inference_time)

    def add_detection_time(self, detection_time: float) -> None:
        """
        Add detection time measurement.

        Args:
            detection_time: Time taken for detection in seconds
        """
        self.detection_times.append(detection_time)

    def get_average_fps(self) -> float:
        """Get average FPS over the window."""
        if not self.fps_history:
            return 0.0
        return float(np.mean(self.fps_history))

    def get_average_inference_time(self) -> float:
        """Get average inference time in milliseconds."""
        if not self.inference_times:
            return 0.0
        return float(np.mean(self.inference_times) * 1000)

    def get_average_detection_time(self) -> float:
        """Get average detection time in milliseconds."""
        if not self.detection_times:
            return 0.0
        return float(np.mean(self.detection_times) * 1000)

    def get_metrics_summary(self) -> Dict[str, float]:
        """
        Get summary of all metrics.

        Returns:
            Dictionary containing all metric summaries
        """
        return {
            "avg_fps": round(self.get_average_fps(), 2),
            "avg_inference_ms": round(self.get_average_inference_time(), 2),
            "avg_detection_ms": round(self.get_average_detection_time(), 2),
            "total_latency_ms": round(
                self.get_average_inference_time() + self.get_average_detection_time(),
                2
            ),
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self.fps_history.clear()
        self.inference_times.clear()
        self.detection_times.clear()
        self.last_frame_time = None


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self):
        self.start_time: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start_time

    def get_elapsed(self) -> float:
        """Get elapsed time in seconds."""
        return self.elapsed

    def get_elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self.elapsed * 1000
