#!/usr/bin/env python3
"""Script to train the sign language recognition model."""

import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.training.data_loader import SignLanguageDataset
from src.training.trainer import ModelTrainer
from src.utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train sign language recognition model")
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of training epochs (default: from config)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size (default: from config)'
    )
    parser.add_argument(
        '--no-augmentation',
        action='store_true',
        help='Disable data augmentation'
    )
    parser.add_argument(
        '--load-dataset',
        type=str,
        default=None,
        help='Load dataset from pickle file'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='sign_language_model.h5',
        help='Name for the saved model'
    )

    args = parser.parse_args()

    settings = get_settings()

    logger.info("="*60)
    logger.info("Sign Language Recognition Model Training")
    logger.info("="*60)

    # Load dataset
    logger.info("\nLoading dataset...")
    dataset = SignLanguageDataset(
        use_augmentation=not args.no_augmentation,
        augmentation_factor=2,
    )

    if args.load_dataset:
        success = dataset.load_dataset(args.load_dataset)
    else:
        success = dataset.load_from_directory()

    if not success:
        logger.error("Failed to load dataset. Please collect data first using collect_data.py")
        return

    # Display dataset info
    logger.info(f"\nDataset Information:")
    logger.info(f"  Number of classes: {dataset.get_num_classes()}")
    logger.info(f"  Class names: {', '.join(dataset.get_class_names())}")
    logger.info(f"  Training samples: {len(dataset.X_train)}")
    logger.info(f"  Validation samples: {len(dataset.X_val)}")
    logger.info(f"  Test samples: {len(dataset.X_test)}")

    # Create trainer
    logger.info("\nInitializing model...")
    trainer = ModelTrainer(dataset=dataset)

    # Print model summary
    logger.info("\nModel Architecture:")
    trainer.print_model_summary()

    # Train model
    logger.info("\nStarting training...")
    history = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    # Evaluate model
    logger.info("\nEvaluating model on test set...")
    metrics = trainer.evaluate()

    logger.info("\nTest Results:")
    logger.info(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
    logger.info(f"  Test Loss: {metrics['test_loss']:.4f}")
    logger.info(f"  Test Top-3 Accuracy: {metrics['test_top_3_accuracy']:.4f}")

    # Save model
    logger.info(f"\nSaving model as '{args.model_name}'...")
    trainer.save_model(args.model_name)

    logger.info("\n" + "="*60)
    logger.info("Training completed successfully!")
    logger.info("="*60)

    logger.info("\nNext steps:")
    logger.info("  1. Test the model using: python scripts/inference_demo.py")
    logger.info("  2. Run the web app using: streamlit run web/app.py")


if __name__ == "__main__":
    main()
