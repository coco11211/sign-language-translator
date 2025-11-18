"""Feature extraction from detected landmarks."""

from typing import Optional, List
import numpy as np

from ..config.settings import get_settings
from ..utils.logging_config import get_logger
from .landmark_detector import DetectionResult

logger = get_logger(__name__)


class FeatureExtractor:
    """Extract and normalize features from landmark detections."""

    def __init__(self):
        """Initialize the feature extractor."""
        self.settings = get_settings()
        self.feature_dim = self._calculate_feature_dimension()
        logger.info(f"FeatureExtractor initialized with feature dimension: {self.feature_dim}")

    def _calculate_feature_dimension(self) -> int:
        """Calculate the total feature dimension."""
        # Each hand: 21 landmarks * 3 coordinates = 63
        # Pose: 33 landmarks * 3 coordinates = 99
        # Face: 468 landmarks * 3 coordinates = 1404
        # Total: 63 + 63 + 99 + 1404 = 1629
        hand_features = self.settings.HAND_LANDMARKS * 3 * 2  # both hands
        pose_features = self.settings.POSE_LANDMARKS * 3
        face_features = self.settings.FACE_LANDMARKS * 3
        return hand_features + pose_features + face_features

    def extract_features(self, result: DetectionResult) -> np.ndarray:
        """
        Extract feature vector from detection result.

        Args:
            result: Detection result containing landmarks

        Returns:
            Normalized feature vector
        """
        features = []

        # Left hand features (63 dimensions)
        if result.left_hand is not None:
            features.extend(result.left_hand)
        else:
            features.extend(np.zeros(self.settings.HAND_LANDMARKS * 3))

        # Right hand features (63 dimensions)
        if result.right_hand is not None:
            features.extend(result.right_hand)
        else:
            features.extend(np.zeros(self.settings.HAND_LANDMARKS * 3))

        # Pose features (99 dimensions)
        if result.pose is not None:
            features.extend(result.pose)
        else:
            features.extend(np.zeros(self.settings.POSE_LANDMARKS * 3))

        # Face features (1404 dimensions)
        if result.face is not None:
            features.extend(result.face)
        else:
            features.extend(np.zeros(self.settings.FACE_LANDMARKS * 3))

        feature_array = np.array(features, dtype=np.float32)

        # Normalize features
        feature_array = self._normalize_features(feature_array)

        return feature_array

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize feature vector.

        Args:
            features: Raw feature vector

        Returns:
            Normalized feature vector
        """
        # Replace NaN and Inf values
        features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

        # Clip values to reasonable range
        features = np.clip(features, -10.0, 10.0)

        return features

    def extract_sequence_features(
        self,
        detection_results: List[DetectionResult],
    ) -> np.ndarray:
        """
        Extract features from a sequence of detections.

        Args:
            detection_results: List of detection results

        Returns:
            Feature matrix of shape (sequence_length, feature_dim)
        """
        features_list = []

        for result in detection_results:
            features = self.extract_features(result)
            features_list.append(features)

        # Convert to numpy array
        sequence_features = np.array(features_list, dtype=np.float32)

        return sequence_features

    def pad_sequence(
        self,
        sequence: np.ndarray,
        target_length: int,
        padding_value: float = 0.0,
    ) -> np.ndarray:
        """
        Pad or truncate sequence to target length.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)
            target_length: Target sequence length
            padding_value: Value to use for padding

        Returns:
            Padded/truncated sequence of shape (target_length, feature_dim)
        """
        current_length = len(sequence)

        if current_length == target_length:
            return sequence
        elif current_length > target_length:
            # Truncate - take the most recent frames
            return sequence[-target_length:]
        else:
            # Pad with zeros at the beginning
            padding_length = target_length - current_length
            padding = np.full(
                (padding_length, sequence.shape[1]),
                padding_value,
                dtype=np.float32,
            )
            return np.vstack([padding, sequence])

    def compute_velocity_features(self, sequence: np.ndarray) -> np.ndarray:
        """
        Compute velocity (first derivative) features.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Velocity features of same shape
        """
        if len(sequence) < 2:
            return np.zeros_like(sequence)

        # Compute differences between consecutive frames
        velocities = np.diff(sequence, axis=0)

        # Pad with zeros at the beginning to maintain shape
        velocities = np.vstack([np.zeros((1, sequence.shape[1])), velocities])

        return velocities

    def compute_acceleration_features(self, sequence: np.ndarray) -> np.ndarray:
        """
        Compute acceleration (second derivative) features.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Acceleration features of same shape
        """
        velocities = self.compute_velocity_features(sequence)
        accelerations = self.compute_velocity_features(velocities)
        return accelerations

    def extract_enhanced_features(
        self,
        detection_results: List[DetectionResult],
        include_velocity: bool = True,
        include_acceleration: bool = False,
    ) -> np.ndarray:
        """
        Extract enhanced features including position, velocity, and acceleration.

        Args:
            detection_results: List of detection results
            include_velocity: Whether to include velocity features
            include_acceleration: Whether to include acceleration features

        Returns:
            Enhanced feature matrix
        """
        # Extract base position features
        position_features = self.extract_sequence_features(detection_results)

        features = [position_features]

        if include_velocity:
            velocity_features = self.compute_velocity_features(position_features)
            features.append(velocity_features)

        if include_acceleration:
            acceleration_features = self.compute_acceleration_features(position_features)
            features.append(acceleration_features)

        # Concatenate all features along the feature dimension
        enhanced_features = np.concatenate(features, axis=1)

        return enhanced_features
