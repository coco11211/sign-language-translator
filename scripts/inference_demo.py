#!/usr/bin/env python3
"""Real-time sign language recognition demo."""

import sys
import cv2
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.inference.realtime_predictor import RealtimePredictor
from src.inference.sequence_recognizer import SequenceRecognizer, SentenceBuilder
from src.tts.text_to_speech import TextToSpeech
from src.utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Real-time sign language recognition demo")
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to trained model'
    )
    parser.add_argument(
        '--no-tts',
        action='store_true',
        help='Disable text-to-speech'
    )
    parser.add_argument(
        '--tts-engine',
        type=str,
        choices=['pyttsx3', 'gtts'],
        default='pyttsx3',
        help='TTS engine to use'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.7,
        help='Confidence threshold for predictions'
    )

    args = parser.parse_args()

    settings = get_settings()

    # Get model path
    if args.model:
        model_path = args.model
    else:
        model_path = str(settings.get_model_path("sign_language_model.h5"))

    if not Path(model_path).exists():
        logger.error(f"Model not found: {model_path}")
        logger.error("Please train a model first using: python scripts/train_model.py")
        return

    logger.info("Initializing sign language recognition demo...")

    # Initialize predictor
    predictor = RealtimePredictor(
        model_path=model_path,
        confidence_threshold=args.confidence,
    )

    # Initialize sequence recognizer
    sequence_recognizer = SequenceRecognizer()
    sentence_builder = SentenceBuilder()

    # Initialize TTS
    tts = None
    if not args.no_tts:
        try:
            tts = TextToSpeech(engine=args.tts_engine)
            logger.info(f"Text-to-speech enabled (engine: {args.tts_engine})")
        except Exception as e:
            logger.warning(f"Could not initialize TTS: {e}")

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        logger.error("Could not open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.VIDEO_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.VIDEO_HEIGHT)

    logger.info("\n" + "="*60)
    logger.info("Controls:")
    logger.info("  SPACE - Clear sequence")
    logger.info("  BACKSPACE - Undo last sign")
    logger.info("  ENTER - Speak current sequence")
    logger.info("  'q' - Quit")
    logger.info("="*60 + "\n")

    last_spoken_sequence = []

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                logger.error("Failed to read frame")
                break

            # Flip frame for mirror view
            frame = cv2.flip(frame, 1)

            # Process frame
            output_frame, prediction = predictor.process_frame(frame)

            # Process sequence recognition
            new_sign, detected_sign = sequence_recognizer.process_prediction(prediction)

            # Auto-speak on new sign detection
            if new_sign and tts:
                current_sequence = sequence_recognizer.get_sequence()
                # Only speak if sequence changed
                if current_sequence != last_spoken_sequence:
                    text = sentence_builder.build_sentence(current_sequence)
                    tts.speak_async(detected_sign.replace('_', ' '))
                    last_spoken_sequence = current_sequence.copy()

            # Get current state
            state = sequence_recognizer.get_state()
            metrics = predictor.get_metrics()

            # Draw UI
            output_frame = draw_ui(
                output_frame,
                prediction,
                state,
                metrics,
                sentence_builder,
            )

            cv2.imshow('Sign Language Recognition', output_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):  # Space - clear sequence
                sequence_recognizer.clear_sequence()
                last_spoken_sequence = []
                logger.info("Sequence cleared")
            elif key == 8:  # Backspace - undo last
                sequence_recognizer.undo_last_sign()
                last_spoken_sequence = []
            elif key == 13:  # Enter - speak sequence
                if tts:
                    current_sequence = sequence_recognizer.get_sequence()
                    if current_sequence:
                        text = sentence_builder.build_sentence(current_sequence)
                        logger.info(f"Speaking: {text}")
                        tts.speak_sync(text)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        predictor.release()
        if tts:
            tts.stop()

    logger.info("Demo ended")


def draw_ui(frame, prediction, state, metrics, sentence_builder):
    """Draw user interface on frame."""
    height, width = frame.shape[:2]

    # Draw top panel - current prediction
    draw_top_panel(frame, prediction, metrics)

    # Draw bottom panel - sequence
    draw_bottom_panel(frame, state, sentence_builder)

    return frame


def draw_top_panel(frame, prediction, metrics):
    """Draw top panel with current prediction and metrics."""
    height, width = frame.shape[:2]

    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (width - 10, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Current prediction
    if prediction:
        label = prediction['label'].replace('_', ' ').upper()
        confidence = prediction['confidence']

        cv2.putText(
            frame,
            f"Sign: {label}",
            (20, 40),
            font, 0.9, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2%}",
            (20, 70),
            font, 0.6, (0, 255, 0), 2
        )
    else:
        cv2.putText(
            frame,
            "No sign detected",
            (20, 50),
            font, 0.8, (128, 128, 128), 2
        )

    # Metrics
    fps = metrics['avg_fps']
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (width - 150, 40),
        font, 0.6, (255, 255, 255), 2
    )


def draw_bottom_panel(frame, state, sentence_builder):
    """Draw bottom panel with recognized sequence."""
    height, width = frame.shape[:2]

    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, height - 120), (width - 10, height - 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Title
    cv2.putText(
        frame,
        "Recognized Sequence:",
        (20, height - 90),
        font, 0.6, (255, 255, 255), 2
    )

    # Sequence
    sequence = state['sequence']
    if sequence:
        text = sentence_builder.format_continuous_output(sequence, max_display=10)
        cv2.putText(
            frame,
            text,
            (20, height - 55),
            font, 0.7, (0, 255, 255), 2
        )

        # Count
        cv2.putText(
            frame,
            f"({len(sequence)} signs)",
            (20, height - 25),
            font, 0.5, (200, 200, 200), 1
        )
    else:
        cv2.putText(
            frame,
            "[No signs recognized yet]",
            (20, height - 55),
            font, 0.6, (128, 128, 128), 2
        )


if __name__ == "__main__":
    main()
