"""Tests for detection modules."""

import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detection.landmark_detector import LandmarkDetector, DetectionResult
from src.detection.feature_extractor import FeatureExtractor


class TestLandmarkDetector:
    """Tests for LandmarkDetector class."""

    @pytest.fixture
    def detector(self):
        """Create a detector instance."""
        return LandmarkDetector(draw_landmarks=False)

    @pytest.fixture
    def sample_frame(self):
        """Create a sample frame."""
        # Create a blank frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return frame

    def test_detector_initialization(self, detector):
        """Test detector initialization."""
        assert detector is not None
        assert detector.hands is not None
        assert detector.pose is not None
        assert detector.face_mesh is not None

    def test_process_frame(self, detector, sample_frame):
        """Test frame processing."""
        result = detector.process_frame(sample_frame)

        assert isinstance(result, DetectionResult)
        assert result.frame is not None

    def test_detection_result_has_detections(self):
        """Test DetectionResult.has_detections method."""
        # No detections
        result = DetectionResult()
        assert not result.has_detections()

        # With detection
        result = DetectionResult(left_hand=np.zeros(63))
        assert result.has_detections()

    def test_detector_context_manager(self, sample_frame):
        """Test context manager functionality."""
        with LandmarkDetector() as detector:
            result = detector.process_frame(sample_frame)
            assert result is not None


class TestFeatureExtractor:
    """Tests for FeatureExtractor class."""

    @pytest.fixture
    def extractor(self):
        """Create a feature extractor instance."""
        return FeatureExtractor()

    @pytest.fixture
    def sample_detection_result(self):
        """Create a sample detection result."""
        return DetectionResult(
            left_hand=np.random.randn(63),
            right_hand=np.random.randn(63),
            pose=np.random.randn(99),
            face=np.random.randn(1404),
        )

    def test_extractor_initialization(self, extractor):
        """Test extractor initialization."""
        assert extractor is not None
        assert extractor.feature_dim == 1629  # 63 + 63 + 99 + 1404

    def test_extract_features(self, extractor, sample_detection_result):
        """Test feature extraction."""
        features = extractor.extract_features(sample_detection_result)

        assert features is not None
        assert features.shape == (1629,)
        assert features.dtype == np.float32

    def test_extract_features_missing_landmarks(self, extractor):
        """Test feature extraction with missing landmarks."""
        result = DetectionResult()  # No landmarks
        features = extractor.extract_features(result)

        assert features is not None
        assert features.shape == (1629,)
        # Should be filled with zeros
        assert np.all(features == 0.0)

    def test_pad_sequence(self, extractor):
        """Test sequence padding."""
        # Create short sequence
        sequence = np.random.randn(10, 1629)

        # Pad to 30
        padded = extractor.pad_sequence(sequence, 30)

        assert padded.shape == (30, 1629)

    def test_truncate_sequence(self, extractor):
        """Test sequence truncation."""
        # Create long sequence
        sequence = np.random.randn(50, 1629)

        # Truncate to 30
        truncated = extractor.pad_sequence(sequence, 30)

        assert truncated.shape == (30, 1629)

    def test_velocity_features(self, extractor):
        """Test velocity feature computation."""
        sequence = np.random.randn(30, 1629)
        velocities = extractor.compute_velocity_features(sequence)

        assert velocities.shape == sequence.shape

    def test_acceleration_features(self, extractor):
        """Test acceleration feature computation."""
        sequence = np.random.randn(30, 1629)
        accelerations = extractor.compute_acceleration_features(sequence)

        assert accelerations.shape == sequence.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
