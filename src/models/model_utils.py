"""Utility functions and callbacks for model training."""

from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow.keras.callbacks import Callback

from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class TrainingHistory:
    """Utility class for managing and visualizing training history."""

    def __init__(self, history: Dict):
        """
        Initialize with training history.

        Args:
            history: Keras training history dictionary
        """
        self.history = history

    def plot_metrics(
        self,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (15, 5),
    ):
        """
        Plot training metrics.

        Args:
            save_path: Path to save the plot
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Plot accuracy
        axes[0].plot(self.history['accuracy'], label='Train Accuracy')
        axes[0].plot(self.history['val_accuracy'], label='Val Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)

        # Plot loss
        axes[1].plot(self.history['loss'], label='Train Loss')
        axes[1].plot(self.history['val_loss'], label='Val Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training plots saved to {save_path}")

        return fig

    def get_best_epoch(self, metric: str = 'val_accuracy') -> int:
        """
        Get the epoch with best validation metric.

        Args:
            metric: Metric to use for determining best epoch

        Returns:
            Best epoch number
        """
        if metric.startswith('val_loss'):
            best_epoch = np.argmin(self.history[metric])
        else:
            best_epoch = np.argmax(self.history[metric])

        return best_epoch + 1  # +1 because epochs are 1-indexed

    def get_summary(self) -> Dict:
        """
        Get training summary statistics.

        Returns:
            Dictionary of summary statistics
        """
        return {
            'final_train_acc': self.history['accuracy'][-1],
            'final_val_acc': self.history['val_accuracy'][-1],
            'best_val_acc': max(self.history['val_accuracy']),
            'best_epoch': self.get_best_epoch('val_accuracy'),
            'final_train_loss': self.history['loss'][-1],
            'final_val_loss': self.history['val_loss'][-1],
            'total_epochs': len(self.history['accuracy']),
        }


class ModelCheckpoint(Callback):
    """Custom model checkpoint callback with additional logging."""

    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_accuracy',
        save_best_only: bool = True,
        mode: str = 'max',
    ):
        """
        Initialize checkpoint callback.

        Args:
            filepath: Path to save model
            monitor: Metric to monitor
            save_best_only: Whether to save only the best model
            mode: 'min' or 'max'
        """
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.best_value = float('-inf') if mode == 'max' else float('inf')

    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        logs = logs or {}
        current_value = logs.get(self.monitor)

        if current_value is None:
            logger.warning(f"Metric {self.monitor} not found in logs")
            return

        # Check if this is the best model
        is_best = False
        if self.mode == 'max':
            if current_value > self.best_value:
                is_best = True
                self.best_value = current_value
        else:
            if current_value < self.best_value:
                is_best = True
                self.best_value = current_value

        if is_best or not self.save_best_only:
            self.model.save(self.filepath)
            logger.info(
                f"Epoch {epoch + 1}: {self.monitor} improved to {current_value:.4f}, "
                f"saving model to {self.filepath}"
            )


class EarlyStoppingCallback(Callback):
    """Custom early stopping callback with additional logging."""

    def __init__(
        self,
        monitor: str = 'val_loss',
        patience: int = 10,
        restore_best_weights: bool = True,
    ):
        """
        Initialize early stopping callback.

        Args:
            monitor: Metric to monitor
            patience: Number of epochs to wait before stopping
            restore_best_weights: Whether to restore best weights
        """
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.restore_best_weights = restore_best_weights
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None
        self.best_value = float('inf') if 'loss' in monitor else float('-inf')

    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        logs = logs or {}
        current_value = logs.get(self.monitor)

        if current_value is None:
            return

        # Check if improvement
        improved = False
        if 'loss' in self.monitor:
            if current_value < self.best_value:
                improved = True
        else:
            if current_value > self.best_value:
                improved = True

        if improved:
            self.best_value = current_value
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.model.stop_training = True
                if self.restore_best_weights and self.best_weights is not None:
                    logger.info("Restoring best weights")
                    self.model.set_weights(self.best_weights)

    def on_train_end(self, logs=None):
        """Called at the end of training."""
        if self.stopped_epoch > 0:
            logger.info(
                f"Early stopping triggered at epoch {self.stopped_epoch + 1}. "
                f"Best {self.monitor}: {self.best_value:.4f}"
            )
