#!/usr/bin/env python3
"""Script to collect sign language training data."""

import sys
import cv2
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.detection.landmark_detector import LandmarkDetector
from src.detection.feature_extractor import FeatureExtractor
from src.utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


class DataCollector:
    """Collect sign language gesture data."""

    def __init__(self):
        """Initialize the data collector."""
        self.settings = get_settings()
        self.detector = LandmarkDetector(draw_landmarks=True)
        self.feature_extractor = FeatureExtractor()

        self.current_sign = None
        self.current_sample = 0
        self.recording = False
        self.frame_buffer = []

    def collect_sign_data(
        self,
        sign_name: str,
        num_samples: int,
        frames_per_sample: int,
    ):
        """
        Collect data for a specific sign.

        Args:
            sign_name: Name of the sign to collect
            num_samples: Number of samples to collect
            frames_per_sample: Number of frames per sample
        """
        logger.info(f"Collecting data for sign: {sign_name}")

        # Create directory for this sign
        sign_dir = self.settings.get_data_path(sign_name)
        sign_dir.mkdir(parents=True, exist_ok=True)

        # Open webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            logger.error("Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.VIDEO_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.VIDEO_HEIGHT)

        self.current_sign = sign_name
        self.current_sample = 0

        logger.info(f"Press SPACE to start/stop recording")
        logger.info(f"Press 'q' to quit")

        while self.current_sample < num_samples:
            ret, frame = cap.read()

            if not ret:
                logger.error("Failed to read frame")
                break

            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)

            # Process frame
            result = self.detector.process_frame(frame)
            features = self.feature_extractor.extract_features(result)

            # Add to buffer if recording
            if self.recording:
                self.frame_buffer.append(features)

                # Save when we have enough frames
                if len(self.frame_buffer) >= frames_per_sample:
                    self._save_sample(sign_dir, frames_per_sample)
                    self.recording = False
                    self.frame_buffer = []

            # Display info
            output = result.frame
            self._draw_info(output, num_samples, frames_per_sample)

            cv2.imshow('Data Collection', output)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                logger.info("Quitting...")
                break
            elif key == ord(' '):
                if not self.recording:
                    self.recording = True
                    self.frame_buffer = []
                    logger.info(f"Recording sample {self.current_sample + 1}...")

        cap.release()
        cv2.destroyAllWindows()
        self.detector.release()

        logger.info(f"Data collection completed. Collected {self.current_sample} samples")

    def _save_sample(self, sign_dir: Path, target_length: int):
        """Save the recorded sample."""
        # Pad or truncate to target length
        sequence = self.feature_extractor.pad_sequence(
            np.array(self.frame_buffer),
            target_length,
        )

        # Save to file
        sample_path = sign_dir / f"sample_{self.current_sample:03d}.npy"
        np.save(sample_path, sequence)

        self.current_sample += 1
        logger.info(f"Saved sample {self.current_sample} to {sample_path}")

    def _draw_info(self, frame: np.ndarray, num_samples: int, frames_per_sample: int):
        """Draw information overlay on frame."""
        height, width = frame.shape[:2]

        # Draw semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (width - 10, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Draw text
        y_offset = 35
        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(
            frame,
            f"Sign: {self.current_sign}",
            (20, y_offset),
            font, 0.7, (255, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"Sample: {self.current_sample}/{num_samples}",
            (20, y_offset + 30),
            font, 0.7, (255, 255, 255), 2
        )

        status = "RECORDING" if self.recording else "READY"
        color = (0, 0, 255) if self.recording else (0, 255, 0)

        cv2.putText(
            frame,
            f"Status: {status}",
            (20, y_offset + 60),
            font, 0.7, color, 2
        )

        if self.recording:
            cv2.putText(
                frame,
                f"Frames: {len(self.frame_buffer)}/{frames_per_sample}",
                (20, y_offset + 90),
                font, 0.7, (255, 255, 0), 2
            )


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description="Collect sign language training data")
    parser.add_argument(
        '--sign',
        type=str,
        help='Name of the sign to collect (e.g., "hello")'
    )
    parser.add_argument(
        '--samples',
        type=int,
        default=30,
        help='Number of samples to collect'
    )
    parser.add_argument(
        '--frames',
        type=int,
        default=30,
        help='Number of frames per sample'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Collect data for all default signs'
    )

    args = parser.parse_args()

    collector = DataCollector()

    if args.all:
        settings = get_settings()
        logger.info(f"Collecting data for {len(settings.SIGNS)} signs")

        for sign in settings.SIGNS:
            logger.info(f"\n{'='*50}")
            logger.info(f"Sign: {sign}")
            logger.info(f"{'='*50}\n")

            input(f"Press ENTER to start collecting data for '{sign}'...")

            collector.collect_sign_data(
                sign_name=sign,
                num_samples=args.samples,
                frames_per_sample=args.frames,
            )

            logger.info(f"Completed data collection for '{sign}'")

    elif args.sign:
        collector.collect_sign_data(
            sign_name=args.sign,
            num_samples=args.samples,
            frames_per_sample=args.frames,
        )
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python collect_data.py --sign hello --samples 30")
        print("  python collect_data.py --all")


if __name__ == "__main__":
    main()
