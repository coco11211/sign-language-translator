"""Tests for model modules."""

import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.cnn_lstm import SignLanguageModel, create_cnn_lstm_model


class TestSignLanguageModel:
    """Tests for SignLanguageModel class."""

    @pytest.fixture
    def model(self):
        """Create a model instance."""
        return SignLanguageModel(
            num_classes=10,
            sequence_length=30,
            feature_dim=1629,
        )

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X = np.random.randn(100, 30, 1629).astype(np.float32)
        y = np.eye(10)[np.random.randint(0, 10, 100)]  # One-hot encoded
        return X, y

    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model is not None
        assert model.model is not None
        assert model.num_classes == 10

    def test_model_build(self, model):
        """Test model architecture."""
        # Check input shape
        assert model.model.input_shape == (None, 30, 1629)

        # Check output shape
        assert model.model.output_shape == (None, 10)

    def test_model_predict_single(self, model):
        """Test single prediction."""
        X = np.random.randn(30, 1629).astype(np.float32)

        predicted_class, confidence = model.predict_single(X)

        assert isinstance(predicted_class, (int, np.integer))
        assert 0 <= predicted_class < 10
        assert 0.0 <= confidence <= 1.0

    def test_model_predict_batch(self, model):
        """Test batch prediction."""
        X = np.random.randn(10, 30, 1629).astype(np.float32)

        predictions = model.predict(X)

        assert predictions.shape == (10, 10)
        # Check probabilities sum to 1
        assert np.allclose(predictions.sum(axis=1), 1.0)

    def test_create_cnn_lstm_model(self):
        """Test model factory function."""
        model = create_cnn_lstm_model(
            num_classes=5,
            sequence_length=20,
            feature_dim=100,
        )

        assert model is not None
        assert model.num_classes == 5
        assert model.sequence_length == 20
        assert model.feature_dim == 100


class TestModelTraining:
    """Tests for model training."""

    @pytest.fixture
    def small_model(self):
        """Create a small model for quick training tests."""
        return SignLanguageModel(
            num_classes=3,
            sequence_length=10,
            feature_dim=100,
        )

    @pytest.fixture
    def small_dataset(self):
        """Create a small dataset."""
        X_train = np.random.randn(30, 10, 100).astype(np.float32)
        y_train = np.eye(3)[np.random.randint(0, 3, 30)]

        X_val = np.random.randn(10, 10, 100).astype(np.float32)
        y_val = np.eye(3)[np.random.randint(0, 3, 10)]

        return X_train, y_train, X_val, y_val

    def test_model_train(self, small_model, small_dataset):
        """Test model training."""
        X_train, y_train, X_val, y_val = small_dataset

        history = small_model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=2,
            batch_size=10,
        )

        assert history is not None
        assert 'loss' in history.history
        assert 'accuracy' in history.history


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
