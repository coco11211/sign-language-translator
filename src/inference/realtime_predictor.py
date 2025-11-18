"""Real-time sign language prediction from video."""

from typing import Optional, List, Tuple, Dict
import numpy as np
import json
from collections import deque

from ..config.settings import get_settings
from ..detection.landmark_detector import LandmarkDetector, DetectionResult
from ..detection.feature_extractor import FeatureExtractor
from ..models.cnn_lstm import SignLanguageModel
from ..utils.logging_config import get_logger
from ..utils.metrics import PerformanceMetrics, Timer

logger = get_logger(__name__)


class RealtimePredictor:
    """Real-time sign language prediction."""

    def __init__(
        self,
        model_path: str,
        class_names_path: Optional[str] = None,
        sequence_length: int = 30,
        confidence_threshold: float = 0.7,
    ):
        """
        Initialize the real-time predictor.

        Args:
            model_path: Path to trained model
            class_names_path: Path to class names JSON file
            sequence_length: Length of sequence for prediction
            confidence_threshold: Minimum confidence for predictions
        """
        self.settings = get_settings()
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold

        # Initialize components
        self.detector = LandmarkDetector(
            min_detection_confidence=self.settings.MEDIAPIPE_CONFIDENCE,
            min_tracking_confidence=self.settings.MEDIAPIPE_TRACKING_CONFIDENCE,
            draw_landmarks=True,
        )

        self.feature_extractor = FeatureExtractor()

        # Load model
        logger.info(f"Loading model from {model_path}")
        self.model = SignLanguageModel(
            num_classes=len(self.settings.SIGNS),
            model_path=model_path,
        )

        # Load class names
        self.class_names = self._load_class_names(class_names_path)

        # Sequence buffer
        self.sequence_buffer = deque(maxlen=sequence_length)

        # Performance metrics
        self.metrics = PerformanceMetrics()

        # Prediction smoothing
        self.prediction_history = deque(maxlen=self.settings.SMOOTHING_WINDOW)

        logger.info("RealtimePredictor initialized")

    def _load_class_names(self, class_names_path: Optional[str] = None) -> List[str]:
        """
        Load class names from file.

        Args:
            class_names_path: Path to class names JSON file

        Returns:
            List of class names
        """
        if class_names_path is None:
            class_names_path = str(self.settings.MODELS_DIR / "class_names.json")

        try:
            with open(class_names_path, 'r') as f:
                data = json.load(f)
            class_names = data['classes']
            logger.info(f"Loaded {len(class_names)} class names")
            return class_names
        except Exception as e:
            logger.warning(f"Could not load class names: {e}, using default")
            return self.settings.SIGNS

    def process_frame(
        self,
        frame: np.ndarray,
        auto_predict: bool = True,
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        """
        Process a single frame.

        Args:
            frame: Input frame from video
            auto_predict: Whether to automatically predict when buffer is full

        Returns:
            Tuple of (processed_frame, prediction_result)
        """
        # Detect landmarks
        with Timer() as detection_timer:
            detection_result = self.detector.process_frame(frame)

        self.metrics.add_detection_time(detection_timer.get_elapsed())

        # Extract features
        features = self.feature_extractor.extract_features(detection_result)

        # Add to sequence buffer
        self.sequence_buffer.append(features)

        # Prepare output frame
        output_frame = detection_result.frame

        # Make prediction if buffer is full
        prediction_result = None
        if auto_predict and len(self.sequence_buffer) == self.sequence_length:
            prediction_result = self.predict_from_buffer()

        # Update FPS
        self.metrics.update_fps()

        return output_frame, prediction_result

    def predict_from_buffer(self) -> Optional[Dict]:
        """
        Make prediction from current sequence buffer.

        Returns:
            Dictionary containing prediction results or None
        """
        if len(self.sequence_buffer) < self.sequence_length:
            return None

        # Convert buffer to numpy array
        sequence = np.array(list(self.sequence_buffer))

        # Pad if necessary
        sequence = self.feature_extractor.pad_sequence(
            sequence,
            self.sequence_length,
        )

        # Make prediction
        with Timer() as inference_timer:
            predicted_class, confidence = self.model.predict_single(sequence)

        self.metrics.add_inference_time(inference_timer.get_elapsed())

        # Add to prediction history for smoothing
        self.prediction_history.append((predicted_class, confidence))

        # Get smoothed prediction
        smoothed_class, smoothed_confidence = self._smooth_predictions()

        # Check confidence threshold
        if smoothed_confidence < self.confidence_threshold:
            return None

        result = {
            'class': smoothed_class,
            'label': self.class_names[smoothed_class],
            'confidence': smoothed_confidence,
            'raw_confidence': confidence,
        }

        return result

    def _smooth_predictions(self) -> Tuple[int, float]:
        """
        Smooth predictions over recent history.

        Returns:
            Tuple of (smoothed_class, smoothed_confidence)
        """
        if not self.prediction_history:
            return 0, 0.0

        # Count occurrences of each class
        class_counts = {}
        confidence_sums = {}

        for pred_class, confidence in self.prediction_history:
            if pred_class not in class_counts:
                class_counts[pred_class] = 0
                confidence_sums[pred_class] = 0.0

            class_counts[pred_class] += 1
            confidence_sums[pred_class] += confidence

        # Find most common class
        most_common_class = max(class_counts, key=class_counts.get)

        # Average confidence for that class
        avg_confidence = confidence_sums[most_common_class] / class_counts[most_common_class]

        return most_common_class, avg_confidence

    def clear_buffer(self):
        """Clear the sequence buffer."""
        self.sequence_buffer.clear()
        self.prediction_history.clear()

    def get_metrics(self) -> Dict:
        """
        Get current performance metrics.

        Returns:
            Dictionary of metrics
        """
        return self.metrics.get_metrics_summary()

    def release(self):
        """Release resources."""
        self.detector.release()
        logger.info("RealtimePredictor resources released")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
