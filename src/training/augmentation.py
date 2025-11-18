"""Data augmentation for sign language sequences."""

from typing import List
import numpy as np
from scipy.ndimage import rotate, shift

from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class DataAugmentor:
    """Augment sign language sequence data."""

    def __init__(
        self,
        rotation_range: float = 10.0,
        scale_range: float = 0.1,
        translation_range: float = 0.05,
        noise_factor: float = 0.01,
        time_warp_factor: float = 0.2,
    ):
        """
        Initialize the data augmentor.

        Args:
            rotation_range: Maximum rotation angle in degrees
            scale_range: Maximum scaling factor
            translation_range: Maximum translation factor
            noise_factor: Standard deviation of Gaussian noise
            time_warp_factor: Factor for time warping
        """
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translation_range = translation_range
        self.noise_factor = noise_factor
        self.time_warp_factor = time_warp_factor

        logger.info("DataAugmentor initialized")

    def add_noise(self, sequence: np.ndarray) -> np.ndarray:
        """
        Add Gaussian noise to sequence.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Augmented sequence
        """
        noise = np.random.normal(0, self.noise_factor, sequence.shape)
        return sequence + noise

    def scale_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Randomly scale the sequence.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Scaled sequence
        """
        scale_factor = 1.0 + np.random.uniform(-self.scale_range, self.scale_range)
        return sequence * scale_factor

    def translate_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Randomly translate the sequence.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Translated sequence
        """
        translation = np.random.uniform(
            -self.translation_range,
            self.translation_range,
            size=(1, sequence.shape[1])
        )
        return sequence + translation

    def rotate_landmarks(self, sequence: np.ndarray, rotation_angle: float = None) -> np.ndarray:
        """
        Rotate landmark coordinates.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)
            rotation_angle: Rotation angle in degrees (random if None)

        Returns:
            Rotated sequence
        """
        if rotation_angle is None:
            rotation_angle = np.random.uniform(-self.rotation_range, self.rotation_range)

        # Convert to radians
        theta = np.radians(rotation_angle)

        # Rotation matrix for 2D (x, y coordinates)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        # Process the sequence
        augmented_sequence = sequence.copy()

        # Reshape to process x, y, z coordinates
        # Each landmark has 3 coordinates (x, y, z)
        num_landmarks = sequence.shape[1] // 3

        for i in range(num_landmarks):
            idx_x = i * 3
            idx_y = i * 3 + 1

            # Apply rotation to x, y coordinates
            x = sequence[:, idx_x]
            y = sequence[:, idx_y]

            augmented_sequence[:, idx_x] = x * cos_theta - y * sin_theta
            augmented_sequence[:, idx_y] = x * sin_theta + y * cos_theta
            # z coordinate remains unchanged

        return augmented_sequence

    def time_warp(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply time warping to the sequence.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Time-warped sequence
        """
        seq_len = len(sequence)

        # Create random time warping
        warp_factor = 1.0 + np.random.uniform(-self.time_warp_factor, self.time_warp_factor)
        new_len = int(seq_len * warp_factor)

        if new_len < 2:
            return sequence

        # Resample sequence
        indices = np.linspace(0, seq_len - 1, new_len)
        warped_sequence = np.zeros((new_len, sequence.shape[1]))

        for i, idx in enumerate(indices):
            idx_floor = int(np.floor(idx))
            idx_ceil = min(int(np.ceil(idx)), seq_len - 1)

            if idx_floor == idx_ceil:
                warped_sequence[i] = sequence[idx_floor]
            else:
                # Linear interpolation
                alpha = idx - idx_floor
                warped_sequence[i] = (1 - alpha) * sequence[idx_floor] + alpha * sequence[idx_ceil]

        # Resize back to original length
        final_indices = np.linspace(0, new_len - 1, seq_len).astype(int)
        return warped_sequence[final_indices]

    def flip_horizontal(self, sequence: np.ndarray) -> np.ndarray:
        """
        Flip landmarks horizontally (mirror).

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)

        Returns:
            Flipped sequence
        """
        augmented_sequence = sequence.copy()

        # Flip x coordinates (assuming normalized coordinates)
        num_landmarks = sequence.shape[1] // 3

        for i in range(num_landmarks):
            idx_x = i * 3
            augmented_sequence[:, idx_x] = 1.0 - sequence[:, idx_x]

        return augmented_sequence

    def augment_sequence(
        self,
        sequence: np.ndarray,
        apply_rotation: bool = True,
        apply_scaling: bool = True,
        apply_translation: bool = True,
        apply_noise: bool = True,
        apply_time_warp: bool = False,
        apply_flip: bool = False,
    ) -> np.ndarray:
        """
        Apply multiple augmentations to a sequence.

        Args:
            sequence: Input sequence of shape (seq_len, feature_dim)
            apply_rotation: Whether to apply rotation
            apply_scaling: Whether to apply scaling
            apply_translation: Whether to apply translation
            apply_noise: Whether to apply noise
            apply_time_warp: Whether to apply time warping
            apply_flip: Whether to apply horizontal flip

        Returns:
            Augmented sequence
        """
        augmented = sequence.copy()

        if apply_time_warp and np.random.rand() < 0.5:
            augmented = self.time_warp(augmented)

        if apply_rotation and np.random.rand() < 0.5:
            augmented = self.rotate_landmarks(augmented)

        if apply_scaling and np.random.rand() < 0.5:
            augmented = self.scale_sequence(augmented)

        if apply_translation and np.random.rand() < 0.5:
            augmented = self.translate_sequence(augmented)

        if apply_noise and np.random.rand() < 0.5:
            augmented = self.add_noise(augmented)

        if apply_flip and np.random.rand() < 0.3:  # Lower probability for flip
            augmented = self.flip_horizontal(augmented)

        return augmented

    def augment_batch(
        self,
        sequences: List[np.ndarray],
        num_augmentations: int = 1,
    ) -> List[np.ndarray]:
        """
        Augment a batch of sequences.

        Args:
            sequences: List of sequences
            num_augmentations: Number of augmented versions per sequence

        Returns:
            List of augmented sequences
        """
        augmented_sequences = []

        for sequence in sequences:
            # Keep original
            augmented_sequences.append(sequence)

            # Create augmented versions
            for _ in range(num_augmentations):
                aug_seq = self.augment_sequence(sequence)
                augmented_sequences.append(aug_seq)

        logger.info(f"Augmented {len(sequences)} sequences to {len(augmented_sequences)}")

        return augmented_sequences
