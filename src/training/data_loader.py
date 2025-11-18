"""Data loading and preprocessing for sign language datasets."""

from pathlib import Path
from typing import Tuple, List, Dict, Optional
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

from ..config.settings import get_settings
from ..utils.logging_config import get_logger
from .augmentation import DataAugmentor

logger = get_logger(__name__)


class SignLanguageDataset:
    """Dataset loader for sign language recognition."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        use_augmentation: bool = True,
        augmentation_factor: int = 2,
    ):
        """
        Initialize the dataset loader.

        Args:
            data_dir: Directory containing the dataset
            use_augmentation: Whether to use data augmentation
            augmentation_factor: Number of augmented samples per original sample
        """
        self.settings = get_settings()
        self.data_dir = data_dir or self.settings.PROCESSED_DATA_DIR
        self.use_augmentation = use_augmentation
        self.augmentation_factor = augmentation_factor

        self.augmentor = DataAugmentor() if use_augmentation else None
        self.label_encoder = LabelEncoder()

        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None

        logger.info(f"SignLanguageDataset initialized with data_dir: {self.data_dir}")

    def load_dataset(
        self,
        dataset_file: str = "sign_language_dataset.pkl",
    ) -> bool:
        """
        Load dataset from pickle file.

        Args:
            dataset_file: Name of the dataset file

        Returns:
            True if successful, False otherwise
        """
        dataset_path = self.data_dir / dataset_file

        if not dataset_path.exists():
            logger.error(f"Dataset file not found: {dataset_path}")
            return False

        try:
            with open(dataset_path, 'rb') as f:
                data = pickle.load(f)

            sequences = data['sequences']  # List of sequences
            labels = data['labels']  # List of labels
            self.label_encoder.classes_ = np.array(data.get('classes', []))

            logger.info(f"Loaded {len(sequences)} sequences with {len(set(labels))} unique labels")

            # Convert to numpy arrays
            X = np.array(sequences)
            y = np.array(labels)

            # Split dataset
            self._split_dataset(X, y)

            return True

        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return False

    def load_from_directory(
        self,
        raw_data_dir: Optional[Path] = None,
    ) -> bool:
        """
        Load dataset from directory structure.
        Expected structure:
            raw_data_dir/
                sign_1/
                    sample_0.npy
                    sample_1.npy
                    ...
                sign_2/
                    ...

        Args:
            raw_data_dir: Directory containing raw data

        Returns:
            True if successful, False otherwise
        """
        data_dir = raw_data_dir or self.settings.RAW_DATA_DIR

        if not data_dir.exists():
            logger.error(f"Data directory not found: {data_dir}")
            return False

        sequences = []
        labels = []

        # Iterate through sign directories
        sign_dirs = [d for d in data_dir.iterdir() if d.is_dir()]

        if not sign_dirs:
            logger.error(f"No sign directories found in {data_dir}")
            return False

        for sign_dir in sorted(sign_dirs):
            sign_name = sign_dir.name
            sample_files = list(sign_dir.glob("*.npy"))

            logger.info(f"Loading {len(sample_files)} samples for sign '{sign_name}'")

            for sample_file in sample_files:
                try:
                    sequence = np.load(sample_file)
                    sequences.append(sequence)
                    labels.append(sign_name)
                except Exception as e:
                    logger.warning(f"Error loading {sample_file}: {e}")

        if not sequences:
            logger.error("No sequences loaded")
            return False

        logger.info(f"Loaded {len(sequences)} total sequences")

        # Encode labels
        y = self.label_encoder.fit_transform(labels)
        X = np.array(sequences)

        # Split dataset
        self._split_dataset(X, y)

        # Save processed dataset
        self.save_dataset()

        return True

    def _split_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        """
        Split dataset into train, validation, and test sets.

        Args:
            X: Input sequences
            y: Labels
        """
        # First split: separate test set
        X_temp, self.X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.settings.TEST_SPLIT,
            random_state=42,
            stratify=y,
        )

        # Second split: separate train and validation
        val_size = self.settings.VAL_SPLIT / (1 - self.settings.TEST_SPLIT)
        self.X_train, self.X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size,
            random_state=42,
            stratify=y_temp,
        )

        # Apply augmentation to training data
        if self.use_augmentation and self.augmentor:
            logger.info("Applying data augmentation to training set")
            X_train_list = [seq for seq in self.X_train]
            y_train_list = list(y_train)

            augmented_X = []
            augmented_y = []

            for seq, label in zip(X_train_list, y_train_list):
                # Add original
                augmented_X.append(seq)
                augmented_y.append(label)

                # Add augmented versions
                for _ in range(self.augmentation_factor):
                    aug_seq = self.augmentor.augment_sequence(seq)
                    augmented_X.append(aug_seq)
                    augmented_y.append(label)

            self.X_train = np.array(augmented_X)
            y_train = np.array(augmented_y)

        # Convert labels to categorical
        num_classes = len(self.label_encoder.classes_)
        self.y_train = to_categorical(y_train, num_classes)
        self.y_val = to_categorical(y_val, num_classes)
        self.y_test = to_categorical(y_test, num_classes)

        logger.info(f"Dataset split - Train: {len(self.X_train)}, Val: {len(self.X_val)}, Test: {len(self.X_test)}")
        logger.info(f"Number of classes: {num_classes}")

    def save_dataset(self, filename: str = "sign_language_dataset.pkl"):
        """
        Save processed dataset to pickle file.

        Args:
            filename: Name of the file to save
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.data_dir / filename

        # Prepare data to save
        data = {
            'sequences': np.vstack([self.X_train, self.X_val, self.X_test]),
            'labels': np.concatenate([
                np.argmax(self.y_train, axis=1),
                np.argmax(self.y_val, axis=1),
                np.argmax(self.y_test, axis=1),
            ]),
            'classes': self.label_encoder.classes_.tolist(),
        }

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        logger.info(f"Dataset saved to {filepath}")

    def get_train_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get training data."""
        return self.X_train, self.y_train

    def get_val_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get validation data."""
        return self.X_val, self.y_val

    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get test data."""
        return self.X_test, self.y_test

    def get_num_classes(self) -> int:
        """Get number of classes."""
        return len(self.label_encoder.classes_)

    def get_class_names(self) -> List[str]:
        """Get list of class names."""
        return self.label_encoder.classes_.tolist()

    def label_to_text(self, label: int) -> str:
        """
        Convert numeric label to text.

        Args:
            label: Numeric label

        Returns:
            Text label
        """
        return self.label_encoder.classes_[label]

    def text_to_label(self, text: str) -> int:
        """
        Convert text label to numeric.

        Args:
            text: Text label

        Returns:
            Numeric label
        """
        return self.label_encoder.transform([text])[0]
