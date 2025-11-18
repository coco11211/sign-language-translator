"""Tests for training modules."""

import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.augmentation import DataAugmentor


class TestDataAugmentor:
    """Tests for DataAugmentor class."""

    @pytest.fixture
    def augmentor(self):
        """Create an augmentor instance."""
        return DataAugmentor()

    @pytest.fixture
    def sample_sequence(self):
        """Create a sample sequence."""
        return np.random.randn(30, 1629).astype(np.float32)

    def test_augmentor_initialization(self, augmentor):
        """Test augmentor initialization."""
        assert augmentor is not None
        assert augmentor.rotation_range > 0
        assert augmentor.scale_range > 0

    def test_add_noise(self, augmentor, sample_sequence):
        """Test noise addition."""
        augmented = augmentor.add_noise(sample_sequence)

        assert augmented.shape == sample_sequence.shape
        # Should be different from original
        assert not np.allclose(augmented, sample_sequence)

    def test_scale_sequence(self, augmentor, sample_sequence):
        """Test sequence scaling."""
        augmented = augmentor.scale_sequence(sample_sequence)

        assert augmented.shape == sample_sequence.shape

    def test_translate_sequence(self, augmentor, sample_sequence):
        """Test sequence translation."""
        augmented = augmentor.translate_sequence(sample_sequence)

        assert augmented.shape == sample_sequence.shape

    def test_rotate_landmarks(self, augmentor, sample_sequence):
        """Test landmark rotation."""
        augmented = augmentor.rotate_landmarks(sample_sequence, rotation_angle=10.0)

        assert augmented.shape == sample_sequence.shape

    def test_time_warp(self, augmentor, sample_sequence):
        """Test time warping."""
        augmented = augmentor.time_warp(sample_sequence)

        assert augmented.shape == sample_sequence.shape

    def test_flip_horizontal(self, augmentor, sample_sequence):
        """Test horizontal flip."""
        augmented = augmentor.flip_horizontal(sample_sequence)

        assert augmented.shape == sample_sequence.shape

    def test_augment_sequence(self, augmentor, sample_sequence):
        """Test full augmentation pipeline."""
        augmented = augmentor.augment_sequence(sample_sequence)

        assert augmented.shape == sample_sequence.shape
        assert augmented.dtype == np.float32

    def test_augment_batch(self, augmentor, sample_sequence):
        """Test batch augmentation."""
        sequences = [sample_sequence for _ in range(5)]

        augmented = augmentor.augment_batch(sequences, num_augmentations=2)

        # Original 5 + 5*2 augmented = 15
        assert len(augmented) == 15


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
