"""Continuous sign language sequence recognition."""

from typing import List, Optional, Dict, Tuple
import numpy as np
from collections import deque
import time

from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class SequenceRecognizer:
    """Recognize continuous sequences of sign language gestures."""

    def __init__(
        self,
        min_confidence: float = 0.7,
        min_stable_frames: int = 10,
        cooldown_frames: int = 15,
        max_sequence_length: int = 50,
    ):
        """
        Initialize the sequence recognizer.

        Args:
            min_confidence: Minimum confidence for accepting a sign
            min_stable_frames: Minimum frames a sign must be stable
            cooldown_frames: Frames to wait before accepting next sign
            max_sequence_length: Maximum length of recognized sequence
        """
        self.min_confidence = min_confidence
        self.min_stable_frames = min_stable_frames
        self.cooldown_frames = cooldown_frames
        self.max_sequence_length = max_sequence_length

        # State tracking
        self.recognized_sequence: List[str] = []
        self.current_sign: Optional[str] = None
        self.current_sign_count: int = 0
        self.cooldown_counter: int = 0

        # History for stability checking
        self.recent_predictions: deque = deque(maxlen=min_stable_frames)

        logger.info("SequenceRecognizer initialized")

    def process_prediction(
        self,
        prediction: Optional[Dict],
    ) -> Tuple[bool, Optional[str]]:
        """
        Process a single prediction and update sequence.

        Args:
            prediction: Prediction dictionary from RealtimePredictor

        Returns:
            Tuple of (new_sign_detected, detected_sign)
        """
        # Handle cooldown period
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return False, None

        # No prediction or low confidence
        if prediction is None or prediction['confidence'] < self.min_confidence:
            self._reset_current_sign()
            return False, None

        predicted_label = prediction['label']

        # Add to recent predictions
        self.recent_predictions.append(predicted_label)

        # Check if we have enough stable predictions
        if len(self.recent_predictions) < self.min_stable_frames:
            return False, None

        # Check stability - all recent predictions should be the same
        if len(set(self.recent_predictions)) == 1:
            stable_sign = self.recent_predictions[0]

            # Check if this is a new sign
            if stable_sign != self.current_sign:
                # New stable sign detected
                self.current_sign = stable_sign
                self.current_sign_count = 1

                # Add to sequence
                self._add_to_sequence(stable_sign)

                # Start cooldown
                self.cooldown_counter = self.cooldown_frames

                # Clear recent predictions
                self.recent_predictions.clear()

                logger.info(f"New sign detected: {stable_sign}")

                return True, stable_sign
            else:
                # Same sign continuing
                self.current_sign_count += 1

        return False, None

    def _add_to_sequence(self, sign: str):
        """
        Add a sign to the recognized sequence.

        Args:
            sign: Sign label to add
        """
        self.recognized_sequence.append(sign)

        # Trim sequence if too long
        if len(self.recognized_sequence) > self.max_sequence_length:
            self.recognized_sequence = self.recognized_sequence[-self.max_sequence_length:]

    def _reset_current_sign(self):
        """Reset current sign tracking."""
        self.current_sign = None
        self.current_sign_count = 0

    def get_sequence(self) -> List[str]:
        """
        Get the recognized sequence.

        Returns:
            List of recognized signs
        """
        return self.recognized_sequence.copy()

    def get_sequence_text(self, separator: str = " ") -> str:
        """
        Get the recognized sequence as text.

        Args:
            separator: Separator between signs

        Returns:
            Sequence as string
        """
        return separator.join(self.recognized_sequence)

    def clear_sequence(self):
        """Clear the recognized sequence."""
        self.recognized_sequence.clear()
        self._reset_current_sign()
        self.recent_predictions.clear()
        self.cooldown_counter = 0
        logger.info("Sequence cleared")

    def undo_last_sign(self) -> Optional[str]:
        """
        Remove the last recognized sign.

        Returns:
            The removed sign or None
        """
        if self.recognized_sequence:
            removed_sign = self.recognized_sequence.pop()
            logger.info(f"Removed sign: {removed_sign}")
            return removed_sign
        return None

    def get_state(self) -> Dict:
        """
        Get current state of the recognizer.

        Returns:
            Dictionary containing current state
        """
        return {
            'sequence': self.get_sequence(),
            'sequence_length': len(self.recognized_sequence),
            'current_sign': self.current_sign,
            'current_sign_count': self.current_sign_count,
            'in_cooldown': self.cooldown_counter > 0,
            'cooldown_remaining': self.cooldown_counter,
        }


class SentenceBuilder:
    """Build proper sentences from recognized sign sequences."""

    def __init__(self):
        """Initialize the sentence builder."""
        # Common sign language grammar patterns
        self.grammar_rules = {
            # Add grammar rules for proper sentence formation
            'question_words': {'where', 'when', 'what', 'who', 'why', 'how'},
            'punctuation': {
                'question_words': '?',
            }
        }

        logger.info("SentenceBuilder initialized")

    def build_sentence(self, signs: List[str]) -> str:
        """
        Build a proper sentence from sign sequence.

        Args:
            signs: List of recognized signs

        Returns:
            Formatted sentence
        """
        if not signs:
            return ""

        # Convert signs to words (replace underscores with spaces)
        words = [sign.replace('_', ' ') for sign in signs]

        # Capitalize first word
        if words:
            words[0] = words[0].capitalize()

        # Join words
        sentence = ' '.join(words)

        # Add punctuation
        sentence = self._add_punctuation(sentence, signs)

        return sentence

    def _add_punctuation(self, sentence: str, signs: List[str]) -> str:
        """
        Add appropriate punctuation to sentence.

        Args:
            sentence: Input sentence
            signs: Original sign sequence

        Returns:
            Sentence with punctuation
        """
        # Check if it's a question
        first_sign = signs[0].lower() if signs else ""

        if first_sign in self.grammar_rules['question_words']:
            if not sentence.endswith('?'):
                sentence += '?'
        else:
            if not sentence.endswith('.'):
                sentence += '.'

        return sentence

    def format_continuous_output(
        self,
        sequence: List[str],
        max_display: int = 10,
    ) -> str:
        """
        Format sequence for continuous display.

        Args:
            sequence: Sign sequence
            max_display: Maximum number of signs to display

        Returns:
            Formatted output string
        """
        if not sequence:
            return "[Empty sequence]"

        # Show last N signs
        display_sequence = sequence[-max_display:]

        # Build partial sentence
        partial_sentence = self.build_sentence(display_sequence)

        # Add indicator if sequence was truncated
        if len(sequence) > max_display:
            partial_sentence = "... " + partial_sentence

        return partial_sentence
