"""Model training orchestration."""

from typing import Optional, Dict
from pathlib import Path
import json

from ..config.settings import get_settings
from ..models.cnn_lstm import SignLanguageModel
from ..utils.logging_config import get_logger
from .data_loader import SignLanguageDataset

logger = get_logger(__name__)


class ModelTrainer:
    """Orchestrate model training process."""

    def __init__(
        self,
        dataset: SignLanguageDataset,
        model: Optional[SignLanguageModel] = None,
    ):
        """
        Initialize the trainer.

        Args:
            dataset: SignLanguageDataset instance
            model: Optional pre-initialized model
        """
        self.settings = get_settings()
        self.dataset = dataset
        self.model = model

        if self.model is None:
            # Create new model
            num_classes = dataset.get_num_classes()
            self.model = SignLanguageModel(
                num_classes=num_classes,
                sequence_length=self.settings.SEQUENCE_LENGTH,
                feature_dim=self.settings.TOTAL_LANDMARKS,
            )

        logger.info("ModelTrainer initialized")

    def train(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Dict:
        """
        Train the model.

        Args:
            epochs: Number of training epochs (uses config default if None)
            batch_size: Batch size (uses config default if None)

        Returns:
            Training history dictionary
        """
        epochs = epochs or self.settings.EPOCHS
        batch_size = batch_size or self.settings.BATCH_SIZE

        # Get training and validation data
        X_train, y_train = self.dataset.get_train_data()
        X_val, y_val = self.dataset.get_val_data()

        logger.info(f"Starting training with {epochs} epochs and batch size {batch_size}")
        logger.info(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")

        # Train the model
        history = self.model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
        )

        # Save training history
        self._save_training_history(history.history)

        return history.history

    def evaluate(self) -> Dict:
        """
        Evaluate the model on test data.

        Returns:
            Dictionary of evaluation metrics
        """
        X_test, y_test = self.dataset.get_test_data()

        logger.info(f"Evaluating model on {len(X_test)} test samples")

        metrics = self.model.evaluate(X_test, y_test)

        # Save evaluation results
        self._save_evaluation_results(metrics)

        return metrics

    def save_model(self, model_name: str = "sign_language_model.h5"):
        """
        Save the trained model.

        Args:
            model_name: Name of the model file
        """
        model_path = str(self.settings.get_model_path(model_name))
        self.model.save(model_path)

        # Save class names mapping
        class_names = self.dataset.get_class_names()
        mapping_path = self.settings.MODELS_DIR / "class_names.json"

        with open(mapping_path, 'w') as f:
            json.dump({'classes': class_names}, f, indent=2)

        logger.info(f"Model and class mapping saved")

    def _save_training_history(self, history: Dict):
        """
        Save training history to file.

        Args:
            history: Training history dictionary
        """
        history_path = self.settings.MODELS_DIR / "training_history.json"

        # Convert numpy values to Python types
        history_json = {}
        for key, values in history.items():
            history_json[key] = [float(v) for v in values]

        with open(history_path, 'w') as f:
            json.dump(history_json, f, indent=2)

        logger.info(f"Training history saved to {history_path}")

    def _save_evaluation_results(self, metrics: Dict):
        """
        Save evaluation results to file.

        Args:
            metrics: Evaluation metrics dictionary
        """
        results_path = self.settings.MODELS_DIR / "evaluation_results.json"

        with open(results_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Evaluation results saved to {results_path}")

    def print_model_summary(self):
        """Print model architecture summary."""
        self.model.summary()
