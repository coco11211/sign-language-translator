"""CNN-LSTM model architecture for sign language recognition."""

from typing import Tuple, List, Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from ..config.settings import get_settings
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class SignLanguageModel:
    """Sign language recognition model using CNN-LSTM architecture."""

    def __init__(
        self,
        num_classes: int,
        sequence_length: int = 30,
        feature_dim: int = 1629,
        model_path: Optional[str] = None,
    ):
        """
        Initialize the sign language model.

        Args:
            num_classes: Number of sign language classes
            sequence_length: Length of input sequences
            feature_dim: Dimension of feature vectors
            model_path: Path to pre-trained model (optional)
        """
        self.settings = get_settings()
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        if model_path and tf.io.gfile.exists(model_path):
            logger.info(f"Loading model from {model_path}")
            self.model = keras.models.load_model(model_path)
        else:
            logger.info("Creating new CNN-LSTM model")
            self.model = self._build_model()

        self.history = None

    def _build_model(self) -> keras.Model:
        """
        Build the CNN-LSTM model architecture.

        Returns:
            Keras model
        """
        inputs = layers.Input(shape=(self.sequence_length, self.feature_dim))

        # Reshape for 1D CNN
        x = layers.Reshape((self.sequence_length, self.feature_dim, 1))(inputs)

        # 1D Convolutional layers for spatial feature extraction
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        # Reshape for LSTM
        shape = x.shape
        x = layers.Reshape((shape[1], shape[2] * shape[3]))(x)

        # LSTM layers for temporal feature extraction
        x = layers.LSTM(128, return_sequences=True)(x)
        x = layers.Dropout(0.4)(x)

        x = layers.LSTM(64, return_sequences=False)(x)
        x = layers.Dropout(0.4)(x)

        # Dense layers for classification
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)

        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs)

        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.settings.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')],
        )

        logger.info(f"Model built with {model.count_params():,} parameters")

        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        callbacks: Optional[List] = None,
    ):
        """
        Train the model.

        Args:
            X_train: Training data of shape (num_samples, sequence_length, feature_dim)
            y_train: Training labels (one-hot encoded)
            X_val: Validation data
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: Optional list of callbacks

        Returns:
            Training history
        """
        if callbacks is None:
            callbacks = self._get_default_callbacks()

        logger.info(f"Starting training for {epochs} epochs with batch size {batch_size}")
        logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        logger.info("Training completed")

        return self.history

    def _get_default_callbacks(self) -> List:
        """
        Get default training callbacks.

        Returns:
            List of Keras callbacks
        """
        checkpoint_path = str(self.settings.get_model_path("best_model.h5"))

        callbacks = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1,
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=self.settings.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1,
            ),
        ]

        return callbacks

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input data of shape (num_samples, sequence_length, feature_dim)

        Returns:
            Predictions (probabilities)
        """
        return self.model.predict(X, verbose=0)

    def predict_single(self, X: np.ndarray) -> Tuple[int, float]:
        """
        Make prediction for a single sample.

        Args:
            X: Input data of shape (sequence_length, feature_dim)

        Returns:
            Tuple of (predicted_class, confidence)
        """
        # Add batch dimension
        X_batch = np.expand_dims(X, axis=0)

        # Get predictions
        predictions = self.predict(X_batch)[0]

        # Get class with highest probability
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class]

        return predicted_class, float(confidence)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate the model.

        Args:
            X_test: Test data
            y_test: Test labels (one-hot encoded)

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating model on {len(X_test)} test samples")

        results = self.model.evaluate(X_test, y_test, verbose=0)

        metrics = {
            'test_loss': results[0],
            'test_accuracy': results[1],
            'test_top_3_accuracy': results[2],
        }

        logger.info(f"Evaluation results: {metrics}")

        return metrics

    def save(self, path: Optional[str] = None):
        """
        Save the model.

        Args:
            path: Path to save the model
        """
        if path is None:
            path = str(self.settings.get_model_path("sign_language_model.h5"))

        self.model.save(path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        """
        Load a pre-trained model.

        Args:
            path: Path to the model file
        """
        self.model = keras.models.load_model(path)
        logger.info(f"Model loaded from {path}")

    def summary(self):
        """Print model summary."""
        return self.model.summary()


def create_cnn_lstm_model(
    num_classes: int,
    sequence_length: int = 30,
    feature_dim: int = 1629,
) -> SignLanguageModel:
    """
    Factory function to create a CNN-LSTM model.

    Args:
        num_classes: Number of sign language classes
        sequence_length: Length of input sequences
        feature_dim: Dimension of feature vectors

    Returns:
        SignLanguageModel instance
    """
    return SignLanguageModel(
        num_classes=num_classes,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
    )
